//! GPU reordering of the bodies along a Hilbert curve.

use crate::bodies::{Bindings, Bodies, Epoch};
use crate::gpu::{Bind, Gpu, Kernel, Profiler};
use crate::hilbert::{BITS, COARSEST, EVEN, ROOM};

const RADIX: u64 = 256;
const PASSES: u32 = 5;
const KEYS_PER_LANE: u32 = 16;
/// Up to this many bodies a sort is quick enough to do in one go.
const UNDIVIDED: u32 = 1 << 20;

/// Largest number of bodies whose indices fit beside the key bits.
pub const MAX_BODIES: u32 = 1 << 24;

pub struct Sorter {
    n: u32,
    lanes: u32,
    clear_bounds: Kernel,
    find_bounds: Kernel,
    make_keys: Kernel,
    count: Kernel,
    scan_blocks: Kernel,
    scan_digits: Kernel,
    scatter: Kernel,
    gather: Kernel,
    key_bind: Bindings,
    /// Radix pass bindings for even and odd passes.
    pass_bind: [wgpu::BindGroup; 2],
    gather_pos: Bindings,
    gather_vel: Bindings,
    /// Sorted order after `encode`: `(key bits << 24) | previous index`.
    pub order: wgpu::Buffer,
}

impl Sorter {
    pub fn new(gpu: &Gpu, bodies: &Bodies) -> Self {
        let n = bodies.n;
        assert!(n <= MAX_BODIES);
        use Bind::{Read, Write};
        // Cap the subgroup count per workgroup at 32 to bound shared memory.
        let min_sg = gpu.info.subgroup_min_size.max(4);
        let lanes = (32 * min_sg).min(256);
        let src = format!(
            "const LANES = {lanes}u;\nconst MAX_SUBGROUPS = {}u;\n\
             const BITS = {BITS}u;\nconst ROOM = {ROOM:?};\n\
             const COARSEST = {COARSEST:?};\nconst EVEN = {EVEN:?};\n{}",
            lanes / min_sg,
            include_str!("../shaders/sort.wgsl"),
        );
        let module = gpu.shader("sort", &src);
        let k = |entry, binds: &[Bind]| Kernel::new(gpu, entry, &module, entry, binds);
        let key_layout = [Read, Write, Write, Write];
        let radix_layout = [Read, Read, Write, Write, Write, Write];
        let clear_bounds = k("clear_bounds", &key_layout);
        let find_bounds = k("find_bounds", &key_layout);
        let make_keys = k("make_keys", &key_layout);
        let count = k("count", &radix_layout);
        let scan_blocks = k("scan_blocks", &radix_layout);
        let scan_digits = k("scan_digits", &radix_layout);
        let scatter = k("scatter", &radix_layout);
        let gather = k("gather", &[Read, Read, Write]);

        let word = u64::from(n) * 4;
        let blocks = u64::from(n.div_ceil(lanes * KEYS_PER_LANE));
        let bounds = gpu.storage("bounds", 28);
        let lo = [gpu.storage("key lo a", word), gpu.storage("key lo b", word)];
        let hi = [gpu.storage("key hi a", word), gpu.storage("key hi b", word)];
        let counts = gpu.storage("radix counts", RADIX * blocks * 4);
        let totals = gpu.storage("radix totals", RADIX * 4);

        let key_bind = bodies.bind(gpu, &make_keys, |e| [bodies.pos(e), &bounds, &lo[0], &hi[0]]);
        let pass_bind = [0, 1].map(|p| {
            let q = 1 - p;
            count.bind(gpu, &[&lo[p], &hi[p], &lo[q], &hi[q], &counts, &totals])
        });
        let order = hi[PASSES as usize % 2].clone();
        let gather_pos =
            bodies.bind(gpu, &gather, |e| [&order, bodies.pos(e), bodies.pos(e.next())]);
        let gather_vel =
            bodies.bind(gpu, &gather, |e| [&order, bodies.vel(e), bodies.vel(e.next())]);
        Self {
            n,
            lanes,
            clear_bounds,
            find_bounds,
            make_keys,
            count,
            scan_blocks,
            scan_digits,
            scatter,
            gather,
            key_bind,
            pass_bind,
            gather_pos,
            gather_vel,
            order,
        }
    }

    /// Number of calls to `encode` that make up a sort.
    pub fn parts(&self) -> u32 {
        if self.n > UNDIVIDED { PASSES } else { 1 }
    }

    /// Records one part of the sort. The last one moves on to the next epoch; accelerations are
    /// lost. The three low bytes of `offset` slide the curve's cube relative to the bodies, one
    /// byte per axis.
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        prof: &mut Profiler,
        epoch: &mut Epoch,
        offset: u32,
        part: u32,
    ) {
        let blocks = self.n.div_ceil(self.lanes * KEYS_PER_LANE);
        let quads = self.n.div_ceil(4 * self.lanes);
        let digits = PASSES / self.parts();
        let mut pass = prof.compute_pass(enc, "sort", 1);

        if part == 0 {
            let keys = &self.key_bind[*epoch];
            let imm = [self.n, blocks, 0, offset];
            self.clear_bounds.dispatch(&mut pass, keys, imm, 1);
            self.find_bounds.dispatch(&mut pass, keys, imm, blocks);
            self.make_keys.dispatch(&mut pass, keys, imm, quads);
        }
        for digit in part * digits..(part + 1) * digits {
            let bind = &self.pass_bind[digit as usize % 2];
            let imm = [self.n, blocks, digit, 0];
            self.count.dispatch(&mut pass, bind, imm, blocks);
            self.scan_blocks.dispatch(&mut pass, bind, imm, RADIX as u32);
            self.scan_digits.dispatch(&mut pass, bind, imm, 1);
            self.scatter.dispatch(&mut pass, bind, imm, blocks);
        }
        if part + 1 == self.parts() {
            // Positions first: velocities move into the buffer they vacate.
            for bind in [&self.gather_pos, &self.gather_vel] {
                self.gather.dispatch(&mut pass, &bind[*epoch], [self.n, 0, 0, 0], quads);
            }
            *epoch = epoch.next();
        }
    }
}
