//! Conservation diagnostics, interaction counts, and the live comparison with direct summation.
//! Everything reaches the CPU through asynchronous readbacks, so watching costs no stalls.

use std::collections::VecDeque;

use glam::DVec3;

use crate::bodies::{Bindings, Bodies, Epoch};
use crate::clock::Clock;
use crate::direct::{ErrorStats, relative_error};
use crate::gpu::{Bind, Gpu, Kernel, Profiler, Readback};
use crate::rng::Rng;
use crate::scenario::cosmology::RADIUS;
use crate::solver::Tally;

const SUMS: usize = 16;
const BLOCK: u32 = 4096;
const TALLY_BYTES: u64 = size_of::<Tally>() as u64;
/// Bodies checked against direct summation.
pub const VERIFY_TARGETS: usize = 512;
/// Partial sums per checked body, which the CPU adds up in f64.
const VERIFY_CHUNKS: u32 = 256;
/// Interactions per stage of direct summation, at most; keeps each dispatch short.
const VERIFY_BATCH: u32 = 1 << 26;
/// Steps between measurements.
pub const MEASURE_EVERY: u64 = 4;
/// How many measurements back the choice of the time step may look. It also wants the two before.
pub const MOST_NOTICE: usize = 4;
/// Measurements that can be on their way from the GPU at once.
const IN_FLIGHT: usize = MOST_NOTICE + 1;
/// Results kept.
const REMEMBERED: usize = MOST_NOTICE + 3;
/// The history is thinned out beyond this many entries.
const MAX_HISTORY: usize = 8192;

/// Global sums at one instant.
#[derive(Clone, Copy, Debug)]
pub struct Diagnostics {
    pub step: u64,
    /// Time, or the scale factor of a comoving run.
    pub time: f64,
    pub kinetic: f64,
    pub potential: f64,
    pub momentum: DVec3,
    pub angular_momentum: DVec3,
    /// Total force over total mass; Newton's third law demands zero.
    pub net_acceleration: DVec3,
    pub centre: DVec3,
    /// Conserved energy. In comoving runs, the Layzer-Irvine integral `a (T + W) + int T da`.
    pub energy: f64,
    /// Root-mean-square of the integrated velocities (canonical momenta if comoving).
    pub rms_speed: f64,
    /// Sum of `m |a|^2` over all bodies.
    pub pull2: f64,
}

impl Diagnostics {
    /// `2T / |W|`, unity in virial equilibrium.
    pub fn virial_ratio(&self) -> f64 {
        2.0 * self.kinetic / self.potential.abs()
    }
}

/// Outcome of a comparison against direct summation.
#[derive(Clone, Debug)]
pub struct Verification {
    pub step: u64,
    pub stats: ErrorStats,
    /// Relative acceleration errors, ascending.
    pub errors: Vec<f64>,
}

pub struct Monitor {
    n: u32,
    mass: f64,
    measure: Kernel,
    direct: Kernel,
    measure_bind: Bindings,
    direct_bind: Bindings,
    sums: wgpu::Buffer,
    targets: wgpu::Buffer,
    exact: wgpu::Buffer,
    /// Take turns, so that a measurement need not wait for the one before to arrive.
    measure_back: [Readback; IN_FLIGHT],
    verify_back: Readback,
    /// Step and time of the measurements in flight, oldest first.
    measuring: VecDeque<(u64, f64)>,
    /// Number of measurements begun.
    begun: usize,
    /// The latest results.
    recent: VecDeque<Diagnostics>,
    verifying: Option<u64>,
    verify_requested: bool,
    /// `(scale factor, T, integral of T da)` for the Layzer-Irvine equation.
    cosmic_work: Option<(f64, f64, f64)>,

    pub history: Vec<Diagnostics>,
    /// Interaction counts of the last measured step.
    pub tally: Tally,
    /// Measured steps whose interaction lists did not fit, meaning incomplete forces.
    pub overflows: u32,
    pub verification: Option<Verification>,
}

impl Monitor {
    pub fn new(gpu: &Gpu, bodies: &Bodies, mass: f64) -> Self {
        use Bind::{Read, Write};
        let module = gpu.shader("measure", include_str!("../shaders/measure.wgsl"));
        let measure = Kernel::new(gpu, "measure", &module, "measure", &[Read, Read, Read, Write]);
        let sums_size = u64::from(bodies.n.div_ceil(BLOCK)) * SUMS as u64 * 4;
        let sums = gpu.storage("sums", sums_size);
        let measure_bind =
            bodies.bind(gpu, &measure, |e| [bodies.pos(e), bodies.vel(e), bodies.acc(e), &sums]);

        let batches = VERIFY_TARGETS / 32;
        let source = format!(
            "const BATCHES = {batches}u;\nconst CHUNKS = {VERIFY_CHUNKS}u;\n{}",
            include_str!("../shaders/verify.wgsl")
        );
        let module = gpu.shader("verify", &source);
        let direct = Kernel::new(gpu, "verify", &module, "direct", &[Read, Read, Read, Write]);
        let targets = gpu.storage("verify targets", VERIFY_TARGETS as u64 * 4);
        let exact_size = (u64::from(VERIFY_CHUNKS) + 1) * VERIFY_TARGETS as u64 * 16;
        let exact = gpu.storage("exact forces", exact_size);
        let direct_bind =
            bodies.bind(gpu, &direct, |e| [bodies.pos(e), bodies.acc(e), &targets, &exact]);

        Self {
            n: bodies.n,
            mass,
            measure,
            direct,
            measure_bind,
            direct_bind,
            sums,
            targets,
            exact,
            measure_back: std::array::from_fn(|_| {
                Readback::new(gpu, "sums readback", sums_size + TALLY_BYTES)
            }),
            verify_back: Readback::new(gpu, "verify readback", exact_size),
            measuring: VecDeque::new(),
            begun: 0,
            recent: VecDeque::new(),
            verifying: None,
            verify_requested: false,
            cosmic_work: None,
            history: Vec::new(),
            tally: Tally::default(),
            overflows: 0,
            verification: None,
        }
    }

    /// Queues a comparison of the next complete force evaluation against direct summation.
    pub fn request_verification(&mut self) {
        self.verify_requested = true;
    }

    pub fn verification_pending(&self) -> bool {
        self.verify_requested || self.verifying.is_some()
    }

    /// What energy errors are relative to: the initial energy, unless its kinetic and potential
    /// parts happen to cancel. Comoving runs start from next to nothing, so they are compared with
    /// their present binding energy `a |W|` instead. Zero if no body with a mass pulls another.
    pub fn energy_scale(&self) -> f64 {
        let (Some(first), Some(last)) = (self.history.first(), self.history.last()) else {
            return 0.0;
        };
        if self.cosmic_work.is_some() {
            (last.time * last.potential).abs()
        } else if first.potential == 0.0 {
            0.0
        } else {
            first.energy.abs().max(0.01 * (first.kinetic + first.potential.abs()))
        }
    }

    /// Energy error of a measurement, relative to `energy_scale`.
    pub fn energy_error(&self, d: &Diagnostics) -> f64 {
        match (self.history.first(), self.energy_scale()) {
            (Some(first), scale) if scale > 0.0 => (d.energy - first.energy) / scale,
            _ => 0.0,
        }
    }

    pub fn can_measure(&self) -> bool {
        self.measuring.len() < IN_FLIGHT
    }

    /// What was measured at a recent `step`, if it has arrived.
    pub fn recall(&self, step: u64) -> Option<&Diagnostics> {
        self.recent.iter().find(|d| d.step == step)
    }

    pub fn wants_verification(&self) -> bool {
        self.verify_requested && self.verifying.is_none()
    }

    /// Number of stages a comparison is split into. A power of two.
    pub fn verify_stages(&self) -> u32 {
        let interactions = u64::from(self.n) * VERIFY_TARGETS as u64;
        let stages = interactions.div_ceil(VERIFY_BATCH.into()) as u32;
        stages.next_power_of_two().min(VERIFY_CHUNKS)
    }

    /// Sums energies and momenta over all bodies. `kick` brings the staggered velocities to the
    /// time of the positions.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_measure(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        prof: &mut Profiler,
        epoch: Epoch,
        tally: &wgpu::Buffer,
        kick: f64,
        clock: &Clock,
        at: (u64, f64),
    ) {
        let background = clock.background() as f32;
        let imm = [self.n, (kick as f32).to_bits(), 0, background.to_bits()];
        {
            let mut pass = prof.compute_pass(enc, "measure", 1);
            let blocks = self.n.div_ceil(BLOCK);
            self.measure.dispatch(&mut pass, &self.measure_bind[epoch], imm, blocks);
        }
        let out = &self.measure_back[self.begun % IN_FLIGHT].staging;
        enc.copy_buffer_to_buffer(&self.sums, 0, out, 0, self.sums.size());
        enc.copy_buffer_to_buffer(tally, 0, out, self.sums.size(), TALLY_BYTES);
        self.begun += 1;
        self.measuring.push_back(at);
    }

    /// Computes a share of the exact forces on a random sample of bodies.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_verify(
        &mut self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        prof: &mut Profiler,
        epoch: Epoch,
        eps: f32,
        step: u64,
        stage: u32,
    ) {
        if stage == 0 {
            let mut rng = Rng::new(step, 0x5EED);
            let picks: Vec<u32> =
                (0..VERIFY_TARGETS).map(|_| (rng.uniform() * f64::from(self.n)) as u32).collect();
            gpu.queue.write_buffer(&self.targets, 0, bytemuck::cast_slice(&picks));
            self.verify_requested = false;
        }
        let stages = self.verify_stages();
        let chunks = VERIFY_CHUNKS / stages;
        let leaves = self.n / 4;
        let chunk_leaves = leaves.div_ceil(VERIFY_CHUNKS);
        let imm = [stage * chunks, chunk_leaves, (eps * eps).to_bits(), leaves];
        {
            let mut pass = prof.compute_pass(enc, "verify", 1);
            let groups = chunks * (VERIFY_TARGETS / 32) as u32;
            self.direct.dispatch(&mut pass, &self.direct_bind[epoch], imm, groups);
        }
        if stage + 1 == stages {
            let size = self.exact.size();
            enc.copy_buffer_to_buffer(&self.exact, 0, &self.verify_back.staging, 0, size);
            self.verifying = Some(step);
        }
    }

    /// Starts the readbacks of whatever the submission just made contains.
    pub fn submitted(&mut self) {
        for k in 0..self.measuring.len() {
            self.measure_back[(self.begun - 1 - k) % IN_FLIGHT].request();
        }
        if self.verifying.is_some() {
            self.verify_back.request();
        }
    }

    /// Collects finished readbacks. Returns true if there is a new measurement.
    pub fn poll(&mut self, clock: &Clock) -> bool {
        let mut fresh = false;
        while let Some(&at) = self.measuring.front() {
            let oldest = (self.begun - self.measuring.len()) % IN_FLIGHT;
            let Some(data) = self.measure_back[oldest].take() else { break };
            self.measuring.pop_front();
            let (sums, tally) = data.split_at(data.len() - TALLY_BYTES as usize / 4);
            self.tally = *bytemuck::from_bytes(bytemuck::cast_slice(tally));
            if self.tally.overflowed() {
                self.overflows += 1;
                log::error!("interaction lists overflowed at step {}: {:?}", at.0, self.tally);
            }
            self.record(clock, at, sums);
            fresh = true;
        }
        if let (Some(step), Some(data)) = (self.verifying, self.verify_back.take()) {
            self.verifying = None;
            self.verification = Some(compare(step, &data));
        }
        fresh
    }

    fn record(&mut self, clock: &Clock, (step, time): (u64, f64), data: &[f32]) {
        let mut s = [0.0f64; SUMS];
        for block in data.as_chunks::<SUMS>().0 {
            for (s, v) in s.iter_mut().zip(block) {
                *s += f64::from(*v);
            }
        }
        let v3 = |i: usize| DVec3::new(s[i], s[i + 1], s[i + 2]);
        let (mut kinetic, mut potential) = (s[0], s[1]);
        let energy;
        if let Clock::Comoving { cosmo } = clock {
            // Peculiar energies. The background term makes a uniform sphere's W vanish.
            let a = time;
            kinetic /= a * a;
            let w = potential - 0.25 * cosmo.omega_m * s[15] + 0.9 * self.mass * self.mass / RADIUS;
            potential = w / a;
            let work = match self.cosmic_work {
                Some((a0, t0, work)) => work + 0.5 * (kinetic + t0) * (a - a0),
                None => 0.0,
            };
            self.cosmic_work = Some((a, kinetic, work));
            energy = a * (kinetic + potential) + work;
        } else {
            energy = kinetic + potential;
        }
        if self.history.len() == MAX_HISTORY {
            let mut keep = false;
            self.history.retain(|_| {
                keep = !keep;
                keep
            });
        }
        let diagnostics = Diagnostics {
            step,
            time,
            kinetic,
            potential,
            momentum: v3(2),
            angular_momentum: v3(5),
            net_acceleration: v3(8) / self.mass,
            centre: v3(11) / self.mass,
            energy,
            rms_speed: (2.0 * s[0] / self.mass).sqrt(),
            pull2: s[14],
        };
        self.history.push(diagnostics);
        self.recent.push_back(diagnostics);
        if self.recent.len() > REMEMBERED {
            self.recent.pop_front();
        }
    }
}

/// `data` holds partial exact forces, `[chunk][target]`, followed by the tree's.
fn compare(step: u64, data: &[f32]) -> Verification {
    let (exact, tree) = data.split_at(VERIFY_CHUNKS as usize * VERIFY_TARGETS * 4);
    let mut errors: Vec<f64> = (0..VERIFY_TARGETS)
        .map(|t| {
            let sum = |k: usize| -> f64 {
                let chunks = exact.as_chunks::<{ VERIFY_TARGETS * 4 }>().0;
                chunks.iter().map(|c| f64::from(c[t * 4 + k])).sum()
            };
            let a = DVec3::new(sum(0), sum(1), sum(2));
            let b = DVec3::from_array([0, 1, 2].map(|k| f64::from(tree[t * 4 + k])));
            relative_error(b, a)
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    Verification { step, stats: ErrorStats::new(errors.clone()), errors }
}
