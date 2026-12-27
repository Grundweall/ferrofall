//! The simulation driver: leapfrog integration and scheduling.
//!
//! A step is a sequence of [`Stage`]s. [`Simulation::advance`] encodes as many as fit the GPU
//! time it is given, so one expensive step spreads over several frames while a cheap one repeats
//! within a frame. In between, [`Simulation::view_drift`] tells the renderer how far back along
//! their velocities to draw the bodies. Leapfrog trajectories are piecewise linear, so those
//! in-between positions are the integrator's own, not an approximation.

use crate::bodies::{Bindings, Bodies, Epoch};
use crate::clock::Clock;
use crate::gpu::{Bind, Gpu, Kernel, Profiler, Timing};
use crate::monitor::{Diagnostics, MEASURE_EVERY, MOST_NOTICE, Monitor};
use crate::rng::Rng;
use crate::scenario::cosmology::Cosmology;
use crate::scenario::{SPACING_PER_RADIUS, Setup, TAG_SPACING_SHIFT};
use crate::solver::{Accuracy, GROUP, Masses, Solver};
use crate::sort::Sorter;

/// Upper bound on whole steps per `advance`, to keep submissions and input latency short.
const MAX_STEPS: u32 = 16;

/// The time step answers to accelerations measured this many steps earlier. Results usually arrive
/// from the GPU sooner than that; the fixed delay keeps runs reproducible. Small systems take many
/// steps per frame, so they need to look further back.
fn notice(n: u32) -> u64 {
    MEASURE_EVERY * if n > 1 << 16 { 2 } else { MOST_NOTICE as u64 }
}
/// Error of the energy, relative to its initial value, at which the time step is halved. In phases
/// violent enough for that to matter, the errors of the forces spoil the energy more than this.
const TOLERANCE: f64 = 1e-3;
const MAX_HALVINGS: u32 = 8;

/// The order is rebuilt every step. Keeping the same groups and cells for several steps would
/// save a sixth of the time, but it lets force errors stay correlated with the motion, which
/// heats the system measurably (relative energy drift of 5e-5 per time unit instead of < 1e-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Sort(u32),
    Tree,
    Walk(u32),
    Far(u32),
    Near(u32),
    Strays,
    Measure,
    Verify(u32),
    Integrate,
}

/// GPU milliseconds spent on each kind of stage, from timestamps.
#[derive(Clone, Copy, Debug, Default)]
pub struct Costs {
    pub sort: f64,
    pub tree: f64,
    pub walk: f64,
    pub far: f64,
    pub near: f64,
    pub strays: f64,
    pub integrate: f64,
    pub measure: f64,
    pub verify: f64,
}

impl Costs {
    /// Order-of-magnitude guess from the body count, used until measurements arrive.
    fn guess(n: u32) -> Self {
        let m = f64::from(n) / 1e6;
        Self {
            sort: 6.0 * m,
            tree: 3.0 * m,
            walk: 10.0 * m,
            far: 13.0 * m,
            near: 11.0 * m,
            strays: 0.3,
            integrate: m,
            measure: m,
            verify: 3.0,
        }
    }

    pub fn force(&self) -> f64 {
        self.walk + self.far + self.near + self.strays
    }

    fn of(&mut self, label: &str) -> Option<&mut f64> {
        Some(match label {
            "sort" => &mut self.sort,
            "tree" => &mut self.tree,
            "walk" => &mut self.walk,
            "far" => &mut self.far,
            "near" => &mut self.near,
            "strays" => &mut self.strays,
            "integrate" => &mut self.integrate,
            "measure" => &mut self.measure,
            "verify" => &mut self.verify,
            _ => return None,
        })
    }
}

pub struct Simulation {
    pub bodies: Bodies,
    epoch: Epoch,
    solver: Solver,
    sorter: Sorter,
    integrate: Kernel,
    integrate_bind: Bindings,
    pub monitor: Monitor,

    clock: Clock,
    /// Time of the current positions, and of the staggered velocities.
    now: f64,
    now_vel: f64,
    /// Start of the step that produced the current positions, and its drift factor.
    before: f64,
    last_drift: f64,
    stage: Stage,
    steps: u64,

    pub accuracy: Accuracy,
    applied: Option<Accuracy>,
    /// Multiplies the time step that would otherwise be chosen.
    pub dt_scale: f64,
    /// How many times the scenario's time step is halved at present.
    halvings: u32,
    /// Number of steps whose length has been settled.
    settled: u64,
    /// Rounding error of the potential energy, times the softening length. It stems from the
    /// potential of each body at its own place, which is added and then taken off again if all
    /// masses are similar, and otherwise left out from the start.
    grain: f64,
    /// True when the interaction counts are news to the solver.
    refit: bool,
    /// Running estimate per step. It follows the latest slices of work, so it wanders with the part
    /// of the system they belong to.
    pub costs: Costs,
    /// Totals of everything measured so far.
    pub spent: Costs,
}

impl Simulation {
    pub fn new(gpu: &Gpu, setup: &Setup) -> Self {
        let bodies = Bodies::new(gpu, &setup.pos, &setup.vel);
        let solver = Solver::new(gpu, &bodies, setup.masses);
        let sorter = Sorter::new(gpu, &bodies);
        let monitor = Monitor::new(gpu, &bodies, setup.mass);

        let source = format!(
            "const GROUP = {GROUP}u;\nconst TAG_SPACING_SHIFT = {TAG_SPACING_SHIFT}u;\n\
             const SPACING_PER_RADIUS = {SPACING_PER_RADIUS:?};\n{}",
            include_str!("../shaders/integrate.wgsl"),
        );
        let module = gpu.shader("integrate", &source);
        let layout = [Bind::Read, Bind::Write, Bind::Write, Bind::Read];
        let integrate = Kernel::new(gpu, "integrate", &module, "kick_drift", &layout);
        let integrate_bind = bodies.bind(gpu, &integrate, |e| {
            [bodies.acc(e), bodies.pos(e), bodies.vel(e), &solver.spheres]
        });

        let (clock, now) = match setup.cosmology {
            Some((cosmo, a)) => (Clock::Comoving { cosmo }, a),
            None => (Clock::Newton { dt: setup.dt }, 0.0),
        };
        Self {
            costs: Costs::guess(bodies.n),
            spent: Costs::default(),
            bodies,
            epoch: Epoch::default(),
            solver,
            sorter,
            integrate,
            integrate_bind,
            monitor,
            clock,
            now,
            now_vel: now,
            before: now,
            last_drift: 0.0,
            stage: Stage::Tree, // setups arrive already sorted
            steps: 0,
            accuracy: Accuracy { tolerance: setup.tolerance, eps: setup.eps },
            applied: None,
            dt_scale: 1.0,
            halvings: 0,
            settled: 0,
            grain: match setup.masses {
                Masses::Similar => setup.pos.iter().map(|p| f64::from(p[3]).powi(2)).sum::<f64>(),
                Masses::Any(_) => 0.0,
            } * f64::from(f32::EPSILON),
            refit: false,
        }
    }

    pub fn n(&self) -> u32 {
        self.bodies.n
    }

    /// Which buffers currently hold positions and velocities.
    pub fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// Current time, or scale factor for a comoving run.
    pub fn time(&self) -> f64 {
        self.now
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn cosmology(&self) -> Option<Cosmology> {
        match self.clock {
            Clock::Comoving { cosmo } => Some(cosmo),
            Clock::Newton { .. } => None,
        }
    }

    /// Length of the next step.
    pub fn dt(&self) -> f64 {
        self.next_time() - self.now
    }

    fn next_time(&self) -> f64 {
        self.clock.next(self.now, self.dt_scale * 0.5f64.powi(self.halvings as i32))
    }

    /// The factor by which the time step is shortened at present, because gravity is strong.
    pub fn shortening(&self) -> u32 {
        1 << self.halvings
    }

    /// Halves the time step if it has become too long, or doubles it when that will do. Returns
    /// false if the measurements to judge by have yet to arrive.
    ///
    /// Leapfrog conserves an energy of its own. It differs from the true one by
    /// `dt^2 (W" / 12 + sum(m a^2) / 24)`, where `W"` is the second time derivative of the
    /// potential energy. Keeping that small makes for short steps when everything falls together,
    /// and leaves alone systems in which few bodies feel strong forces. Changes are rare, and in
    /// between the integration is as symplectic as ever.
    fn adapt(&mut self) -> bool {
        let Clock::Newton { dt } = self.clock else { return true };
        let scale = self.monitor.energy_scale();
        if scale == 0.0 && !self.monitor.history.is_empty() {
            return true;
        }
        let notice = notice(self.n());
        let due = self.steps >= notice && self.steps.is_multiple_of(MEASURE_EVERY);
        if !due || self.settled > self.steps {
            return true;
        }
        let recall = |delay| self.steps.checked_sub(delay).and_then(|s| self.monitor.recall(s));
        let Some(c) = recall(notice) else { return false };
        let mut offset = c.pull2 / 24.0;
        let earlier = (recall(notice + 2 * MEASURE_EVERY), recall(notice + MEASURE_EVERY));
        if let (Some(a), Some(b)) = earlier {
            let slope =
                |p: &Diagnostics, q: &Diagnostics| (q.potential - p.potential) / (q.time - p.time);
            let bend = 2.0 * (slope(b, c) - slope(a, b)) / (c.time - a.time);
            let noise = 2.0 * self.grain / f64::from(self.accuracy.eps);
            let noise = noise / ((b.time - a.time) * (c.time - b.time));
            // What was growing then has gone on to do so.
            let growth = ((c.pull2 / b.pull2).ln() / (c.time - b.time)).max(0.0);
            let ahead = self.now + MEASURE_EVERY as f64 * self.dt() - c.time;
            offset += (bend.abs() - noise).max(0.0) / 12.0;
            offset *= (growth * ahead).exp().min(16.0);
        }
        let error = dt * dt * offset / (TOLERANCE * scale);
        // Every halving makes the error four times smaller.
        let needed =
            |error: f64| (0.5 * error.log2()).ceil().clamp(0.0, MAX_HALVINGS.into()) as u32;
        if needed(error) > self.halvings {
            self.halvings = needed(error);
        } else if needed(2.0 * error) < self.halvings {
            self.halvings -= 1;
        }
        self.settled = self.steps + 1;
        true
    }

    /// Expected GPU milliseconds of one stage.
    fn cost(&self, stage: Stage) -> f64 {
        let c = &self.costs;
        let share = |k| f64::from(self.solver.slice_len(k)) / f64::from(self.n() / GROUP);
        match stage {
            Stage::Sort(_) => c.sort / f64::from(self.sorter.parts()),
            Stage::Tree => c.tree,
            Stage::Walk(k) => c.walk * share(k),
            Stage::Far(k) => c.far * share(k),
            Stage::Near(k) => c.near * share(k),
            Stage::Strays => c.strays,
            Stage::Measure => c.measure,
            Stage::Verify(_) => c.verify,
            Stage::Integrate => c.integrate,
        }
    }

    /// Expected GPU milliseconds per complete step, amortising the periodic work.
    pub fn step_cost(&self) -> f64 {
        let c = &self.costs;
        c.sort + c.tree + c.force() + c.integrate + c.measure / MEASURE_EVERY as f64
    }

    /// Fraction of the current step's work already encoded.
    fn progress(&self) -> f64 {
        let c = &self.costs;
        let slices = f64::from(self.solver.slices());
        let slice = c.walk + c.far + c.near;
        let forces = match self.stage {
            Stage::Sort(k) => {
                c.sort * (f64::from(k) / f64::from(self.sorter.parts()) - 1.0) - c.tree
            }
            Stage::Tree => -c.tree,
            Stage::Walk(k) => f64::from(k) * slice / slices,
            Stage::Far(k) => (f64::from(k) * slice + c.walk) / slices,
            Stage::Near(k) => (f64::from(k) * slice + c.walk + c.far) / slices,
            Stage::Strays | Stage::Measure | Stage::Verify(_) | Stage::Integrate => return 1.0,
        };
        let start = c.sort + c.tree;
        (start + forces) / (start + slice)
    }

    /// The moment, counted in steps, that would be fair to display given the work done so far.
    /// Runs smoothly from the previous step to the current one while the next is computed.
    pub fn view_step(&self) -> f64 {
        self.steps as f64 - 1.0 + self.progress()
    }

    /// Factor `s` such that `pos + s * vel` puts the bodies where their trajectories were at the
    /// moment `view_step`: exact within the last completed step, a linear extrapolation beyond.
    pub fn view_drift(&self, view_step: f64) -> f32 {
        ((view_step - self.steps as f64).max(-1.0) * self.last_drift) as f32
    }

    /// Time, or scale factor, at the moment `view_step`.
    pub fn view_time(&self, view_step: f64) -> f64 {
        self.now + (view_step - self.steps as f64).max(-1.0) * (self.now - self.before)
    }

    fn after(&self, stage: Stage) -> Stage {
        let measure = self.steps.is_multiple_of(MEASURE_EVERY) && self.monitor.can_measure();
        let verify = self.monitor.wants_verification();
        match stage {
            Stage::Sort(k) if k + 1 < self.sorter.parts() => Stage::Sort(k + 1),
            Stage::Sort(_) => Stage::Tree,
            Stage::Tree => Stage::Walk(0),
            Stage::Walk(k) => Stage::Far(k),
            Stage::Far(k) => Stage::Near(k),
            Stage::Near(k) if k + 1 < self.solver.slices() => Stage::Walk(k + 1),
            Stage::Near(_) => Stage::Strays,
            Stage::Strays if measure => Stage::Measure,
            Stage::Strays | Stage::Measure if verify => Stage::Verify(0),
            Stage::Verify(k) if k + 1 < self.monitor.verify_stages() => Stage::Verify(k + 1),
            Stage::Strays | Stage::Measure | Stage::Verify(_) => Stage::Integrate,
            Stage::Integrate => Stage::Sort(0),
        }
    }

    fn encode(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, prof: &mut Profiler) {
        let e = self.epoch;
        match self.stage {
            Stage::Sort(k) => {
                // Shift the curve's origin at random, so that tree boundaries and the force errors
                // around them never persist in the same places. Total momentum then does a tiny
                // random walk instead of growing steadily.
                let offset = Rng::new(self.steps, 0x0FF5E7).uniform() * f64::from(1 << 24);
                self.sorter.encode(enc, prof, &mut self.epoch, offset as u32, k);
            }
            Stage::Tree => self.solver.encode_tree(enc, prof, e),
            Stage::Walk(k) => self.solver.encode_walk(enc, prof, k),
            Stage::Far(k) => self.solver.encode_far(enc, prof, k),
            Stage::Near(k) => self.solver.encode_near(enc, prof, e, k),
            Stage::Strays => self.solver.encode_strays(enc, prof, e),
            Stage::Measure => {
                let half = self.clock.kick(self.now_vel, self.now);
                let at = (self.steps, self.now);
                let tally = &self.solver.tally;
                self.monitor.encode_measure(enc, prof, e, tally, half, &self.clock, at);
            }
            Stage::Verify(k) => {
                let eps = self.accuracy.eps;
                self.monitor.encode_verify(gpu, enc, prof, e, eps, self.steps, k);
            }
            Stage::Integrate => {
                let next = self.next_time();
                let half = 0.5 * (self.now + next);
                let kick = self.clock.kick(self.now_vel, half) as f32;
                self.last_drift = self.clock.drift(self.now, next);
                let background = self.clock.background() as f32;
                let n = self.n();
                let imm =
                    [n, kick.to_bits(), (self.last_drift as f32).to_bits(), background.to_bits()];
                let mut pass = prof.compute_pass(enc, "integrate", 1);
                self.integrate.dispatch(&mut pass, &self.integrate_bind[e], imm, n.div_ceil(1024));
                self.now_vel = half;
                self.before = self.now;
                self.now = next;
                self.steps += 1;
            }
        }
    }

    /// The slice layout must not change during a force evaluation.
    fn between_steps(&self) -> bool {
        matches!(self.stage, Stage::Sort(0) | Stage::Tree)
    }

    /// Applies changed settings and keeps the slices sized for the interaction lists.
    fn configure(&mut self, gpu: &Gpu) {
        let peak = self.monitor.tally.peak_chunks;
        if self.applied != Some(self.accuracy) {
            self.solver.set_accuracy(gpu, self.accuracy);
            match self.applied {
                None => self.solver.calibrate(gpu, self.epoch),
                Some(old) => {
                    // Lists grow no faster than this; the fifth root would be typical.
                    let growth = (old.tolerance / self.accuracy.tolerance).sqrt().max(1.0);
                    self.solver.fit_slices(peak, growth);
                }
            }
            self.applied = Some(self.accuracy);
        } else if self.refit {
            self.solver.fit_slices(peak, 1.0);
        }
        self.refit = false;
    }

    /// Encodes and submits up to `budget_ms` of GPU work, but at least one stage unless results
    /// are pending. Stops after `max_steps` completed steps. Returns the expected cost of what was
    /// submitted.
    pub fn advance(
        &mut self,
        gpu: &Gpu,
        prof: &mut Profiler,
        budget_ms: f64,
        max_steps: u32,
    ) -> f64 {
        self.refit |= self.monitor.poll(&self.clock);
        if self.between_steps() {
            self.configure(gpu);
        }
        if self.stage == Stage::Integrate && !self.adapt() {
            return 0.0;
        }
        let mut enc = gpu.encoder("simulation");
        prof.begin();
        let mut spent = 0.0;
        let stop = self.steps + u64::from(max_steps.min(MAX_STEPS));
        while self.steps < stop {
            let reconfigure = self.refit || self.applied != Some(self.accuracy);
            let cost = self.cost(self.stage);
            let wait = spent + cost > budget_ms || reconfigure && self.between_steps();
            if spent > 0.0 && wait || self.stage == Stage::Integrate && !self.adapt() {
                break;
            }
            self.encode(gpu, &mut enc, prof);
            spent += cost;
            let today = self.stage == Stage::Integrate && self.now == 1.0;
            self.stage = self.after(self.stage);
            if today && self.cosmology().is_some() {
                break; // and let the caller decide whether to go on into the future
            }
        }
        prof.resolve(&mut enc);
        gpu.queue.submit([enc.finish()]);
        prof.submitted();
        self.monitor.submitted();
        spent
    }

    /// Feeds measured pass durations back into the scheduler.
    pub fn learn(&mut self, passes: &[Timing]) {
        let groups = f64::from(self.n() / GROUP);
        for p in passes {
            let ms = match p.label {
                "walk" | "far" | "near" => p.ms * groups / f64::from(p.work),
                "sort" => p.ms * f64::from(self.sorter.parts()),
                _ => p.ms,
            };
            if let (Some(cost), Some(spent)) = (self.costs.of(p.label), self.spent.of(p.label)) {
                *cost += 0.15 * (ms - *cost);
                *spent += p.ms;
            }
        }
    }

    /// Runs whole steps synchronously, for tests and tools.
    pub fn run(&mut self, gpu: &Gpu, prof: &mut Profiler, steps: u64) {
        let stop = self.steps + steps;
        while self.steps < stop {
            self.advance(gpu, prof, 40.0, (stop - self.steps).min(8) as u32);
            gpu.wait();
            for passes in prof.collect() {
                self.learn(&passes);
            }
        }
        self.refit |= self.monitor.poll(&self.clock);
    }

    /// Reads positions (and masses) back in their current order, for tests and tools.
    pub fn read_positions(&self, gpu: &Gpu) -> Vec<[f32; 4]> {
        gpu.read_back(self.bodies.pos(self.epoch), self.n() as usize)
    }
}
