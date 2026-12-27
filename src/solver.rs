//! The gravity solver: an implicit Hilbert-ordered binary tree with asymmetric fast-multipole
//! operators, evaluated entirely on the GPU. See `shaders/` for the kernels and the README for
//! the derivation and measured accuracy.

use crate::bodies::{Bindings, Bodies, Epoch};
use crate::gpu::{Bind, Gpu, Kernel, Profiler};

/// Particles per leaf. Small source leaves shrink the near field dramatically.
pub const LEAF: u32 = 4;
/// Particles per target group; also the near-field workgroup size.
pub const GROUP: u32 = 32;
/// Interaction list storage: chunks of 128 words shared by all groups of a slice.
const POOL_CHUNKS: u32 = 1 << 17;
const CHUNK_BYTES: u64 = 512;
/// Near-field nodes and leaves per group, at the default tolerance, beyond which it is cheaper for
/// the particles to go their own ways. About ten times the average.
const NEAR_LIMIT: f32 = 1024.0;
/// Leaves a median error of about 0.1 % in galaxies: hardly any contribution comes close to its
/// worst case, and hundreds of them with random signs mostly cancel.
pub const DEFAULT_TOLERANCE: f32 = 0.5;
/// Largest node span built straight from particles rather than from child moments.
const P2M_SPAN: u32 = 32;

/// First heap index given an exact bounding radius; the few nodes above are always opened.
const COARSEST_REFINED: u32 = 8;

/// Groups per force slice at most. Fewer would leave an integrated GPU's threads idle during the
/// latency-bound traversal; more would hold up the display.
const MAX_SLICE_GROUPS: u32 = 8192;
const CELL_BYTES: u64 = 64;
const LOCAL_BYTES: u64 = 45 * 4;

/// How the masses of the bodies compare.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Masses {
    /// The heaviest have a few times the average. The tree then need not look masses up.
    #[default]
    Similar,
    /// Anything goes, including none at all. Holds the sum.
    Any(f64),
}

/// Accuracy controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Accuracy {
    /// Error that a single interaction may cause in the worst case, relative to the local pull; see
    /// `far_enough` in `shaders/common.wgsl`.
    pub tolerance: f32,
    /// Plummer softening length.
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    leaf_base: u32,
    leaf_end: u32,
    height: u32,
    eps2: f32,
    inv_eps: f32,
    tolerance: f32,
    near_limit: u32,
}

/// What one force evaluation did, as counted by the traversal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Tally {
    /// Nodes expanded into groups' local expansions.
    pub far: u32,
    /// Leaves summed directly over groups.
    pub leaves: u32,
    /// Nodes evaluated at every particle of a group.
    pub nodes: u32,
    /// Groups so spread out that their particles traverse the tree individually.
    pub strays: u32,
    /// Most list chunks any slice asked for.
    pub peak_chunks: u32,
}

impl Tally {
    /// True if the interaction lists did not fit, so that some forces are incomplete.
    pub fn overflowed(&self) -> bool {
        self.peak_chunks > POOL_CHUNKS
    }
}

struct Kernels {
    p2m: Kernel,
    m2m: Kernel,
    groups: Kernel,
    radii: Kernel,
    pulls: Kernel,
    walk: Kernel,
    far: Kernel,
    near: Kernel,
    stray: Kernel,
}

pub struct Solver {
    pub n: u32,
    kernels: Kernels,
    params: wgpu::Buffer,
    pub list_len: wgpu::Buffer,
    tree_bind: Bindings,
    walk_bind: wgpu::BindGroup,
    far_bind: wgpu::BindGroup,
    near_bind: Bindings,
    stray_bind: Bindings,
    /// Groups evaluated per slice; bounds both scratch memory and single-dispatch latency.
    slice_groups: u32,
    /// Centre and bounding radius of every target group.
    pub spheres: wgpu::Buffer,
    /// Holds a [`Tally`] of the current force evaluation, followed by per-slice counters.
    pub tally: wgpu::Buffer,
}

/// Prepends the generated constants and shared declarations to a shader.
fn with_common(source: &str, masses: Masses) -> String {
    let (weighed, total) = match masses {
        Masses::Similar => (false, 1.0),
        Masses::Any(total) => (true, total as f32),
    };
    format!(
        "const NS = {LEAF}u;\nconst NT = {GROUP}u;\nconst SUB_SHIFT = {}u;\n\
         const POOL_CHUNKS = {POOL_CHUNKS}u;\nconst WEIGHED = {weighed};\n\
         const TOTAL_MASS = f32({total:e});\n{}\n{source}",
        (GROUP / LEAF / 4).trailing_zeros(),
        include_str!("../shaders/common.wgsl"),
    )
}

impl Solver {
    pub fn new(gpu: &Gpu, bodies: &Bodies, masses: Masses) -> Self {
        let n = bodies.n;
        assert!(n >= GROUP && n.is_multiple_of(GROUP), "body count must be a multiple of {GROUP}");
        use Bind::{Read, Uniform, Write};
        let with_common = |source: &str| with_common(source, masses);
        let tree = gpu.shader("tree", &with_common(include_str!("../shaders/tree.wgsl")));
        let walk = gpu.shader("walk", &with_common(include_str!("../shaders/walk.wgsl")));
        let far = gpu.shader("far", &with_common(include_str!("../shaders/far.wgsl")));
        let interact = include_str!("../shaders/interact.wgsl");
        let near = [interact, include_str!("../shaders/near.wgsl")].concat();
        let near = gpu.shader("near", &with_common(&near));
        let stray = [interact, include_str!("../shaders/stray.wgsl")].concat();
        let stray = gpu.shader("stray", &with_common(&stray));
        let tree_layout = [Uniform, Read, Write, Write, Write, Write, Write];
        let kernels = Kernels {
            p2m: Kernel::new(gpu, "p2m", &tree, "p2m", &tree_layout),
            m2m: Kernel::new(gpu, "m2m", &tree, "m2m_level", &tree_layout),
            groups: Kernel::new(gpu, "groups", &tree, "groups", &tree_layout),
            radii: Kernel::new(gpu, "radii", &tree, "radii", &tree_layout),
            pulls: Kernel::new(gpu, "pulls", &tree, "pulls", &tree_layout),
            walk: Kernel::new(
                gpu,
                "walk",
                &walk,
                "walk",
                &[Uniform, Read, Read, Write, Write, Write, Write, Read, Read],
            ),
            far: Kernel::new(gpu, "far", &far, "far", &[Uniform, Read, Read, Read, Read, Write]),
            near: Kernel::new(
                gpu,
                "near",
                &near,
                "near",
                &[Uniform, Read, Read, Read, Read, Read, Read, Write],
            ),
            stray: Kernel::new(
                gpu,
                "stray",
                &stray,
                "stray",
                &[Uniform, Read, Read, Read, Write, Read, Write, Read],
            ),
        };

        let nodes = u64::from((n / LEAF).next_power_of_two()) * 2;
        let slots = u64::from(MAX_SLICE_GROUPS.min(n / GROUP));
        let params = gpu.uniform("solver params", size_of::<Params>() as u64);
        let node = gpu.storage("nodes", nodes * 16);
        let cell = gpu.storage("cells", nodes * CELL_BYTES);
        let spheres = gpu.storage("group spheres", u64::from(n / GROUP) * 16);
        let locals = gpu.storage("locals", slots * LOCAL_BYTES);
        let list_len = gpu.storage("list lengths", slots * 8);
        // One spare chunk swallows whatever does not fit.
        let pool = gpu.storage("interaction lists", u64::from(POOL_CHUNKS + 1) * CHUNK_BYTES);
        let tally =
            gpu.storage("tally", size_of::<Tally>() as u64 + u64::from(n / GROUP) / 64 * 4 + 4);
        let strays = gpu.storage("strays", u64::from(n / GROUP) * 4);
        let reach2 = gpu.storage("squared radii", nodes / 8 * 4);
        let pull = gpu.storage("local pulls", u64::from(n / GROUP) * 4);
        let tree_bind = bodies.bind(gpu, &kernels.p2m, |e| {
            [&params, bodies.pos(e), &node, &cell, &spheres, &reach2, &pull]
        });
        let walk_bind = kernels.walk.bind(
            gpu,
            &[&params, &node, &spheres, &list_len, &pool, &tally, &strays, &pull, &cell],
        );
        let far_bind =
            kernels.far.bind(gpu, &[&params, &cell, &spheres, &list_len, &pool, &locals]);
        let near_bind = bodies.bind(gpu, &kernels.near, |e| {
            let (pos, acc) = (bodies.pos(e), bodies.acc(e));
            [&params, pos, &cell, &spheres, &locals, &list_len, &pool, acc]
        });
        let stray_bind = bodies.bind(gpu, &kernels.stray, |e| {
            [&params, bodies.pos(e), &node, &cell, &tally, &strays, bodies.acc(e), &pull]
        });
        Self {
            n,
            kernels,
            params,
            list_len,
            tree_bind,
            walk_bind,
            far_bind,
            near_bind,
            stray_bind,
            slice_groups: MAX_SLICE_GROUPS.min(n / GROUP),
            spheres,
            tally,
        }
    }

    /// Chunks per group implied by a measured peak.
    fn chunks_per_group(&self, peak: u32) -> f32 {
        peak as f32 / self.slice_groups as f32
    }

    /// Size of the fewest equal slices whose lists should fit the pool with a quarter to spare. A
    /// small remainder would take longer than its share and mislead the scheduler.
    fn fitting_slice(&self, chunks_per_group: f32) -> u32 {
        let groups = self.n / GROUP;
        let fit = (0.75 * POOL_CHUNKS as f32 / chunks_per_group) as u32;
        let slices = groups.div_ceil((fit / 64 * 64).clamp(64, MAX_SLICE_GROUPS));
        groups.div_ceil(slices).next_multiple_of(64).min(groups)
    }

    /// Adapts the slice size to the list storage a force evaluation needed, or will need after
    /// scaling by `growth`. Returns true if it changed, so call this only between evaluations.
    pub fn fit_slices(&mut self, peak_chunks: u32, growth: f32) -> bool {
        let wanted = self.fitting_slice(self.chunks_per_group(peak_chunks) * growth);
        // Ignore small improvements: every change disturbs the scheduler's cost estimates.
        let change = wanted < self.slice_groups || wanted > self.slice_groups * 5 / 4;
        if change {
            self.slice_groups = wanted;
        }
        change
    }

    pub fn set_accuracy(&self, gpu: &Gpu, a: Accuracy) {
        let leaves = self.n / LEAF;
        let leaf_base = leaves.next_power_of_two();
        let params = Params {
            n: self.n,
            leaf_base,
            leaf_end: leaf_base + leaves,
            height: leaf_base.trailing_zeros(),
            eps2: a.eps * a.eps,
            inv_eps: 1.0 / a.eps,
            tolerance: a.tolerance,
            near_limit: (NEAR_LIMIT * (DEFAULT_TOLERANCE / a.tolerance).sqrt().max(1.0)) as u32,
        };
        gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    pub fn slices(&self) -> u32 {
        (self.n / GROUP).div_ceil(self.slice_groups)
    }

    /// Recomputes node centres, radii and moments for the current particle positions.
    pub fn encode_tree(&self, enc: &mut wgpu::CommandEncoder, prof: &mut Profiler, epoch: Epoch) {
        let leaves = self.n / LEAF;
        let leaf_base = leaves.next_power_of_two();
        let height = leaf_base.trailing_zeros();
        let p2m_top = height.min((P2M_SPAN / LEAF).trailing_zeros());

        enc.clear_buffer(&self.tally, 0, None);
        let mut pass = prof.compute_pass(enc, "tree", 1);
        let k = &self.kernels;
        let bind = &self.tree_bind[epoch];
        for lv in 0..=p2m_top {
            let count = leaves.div_ceil(1 << lv);
            let imm = [leaf_base >> lv, count, LEAF << lv, 0];
            k.p2m.dispatch(&mut pass, bind, imm, count.div_ceil(128));
        }
        for lv in p2m_top + 1..=height {
            let count = leaves.div_ceil(1 << lv);
            let child_end = (leaf_base >> (lv - 1)) + leaves.div_ceil(1 << (lv - 1));
            let imm = [leaf_base >> lv, count, child_end, 0];
            k.m2m.dispatch(&mut pass, bind, imm, count.div_ceil(64));
        }
        // Heap indices of the groups' own nodes start here; everything below it is an ancestor.
        let group_base = leaf_base >> (GROUP / LEAF).trailing_zeros();
        let groups = self.n / GROUP;
        let imm = [group_base, groups, COARSEST_REFINED, 0];
        k.groups.dispatch(&mut pass, bind, imm, groups.div_ceil(64));
        let refined = group_base.saturating_sub(COARSEST_REFINED);
        let imm = [COARSEST_REFINED, group_base, 0, 0];
        k.radii.dispatch(&mut pass, bind, imm, refined.div_ceil(64));
        k.pulls.dispatch(&mut pass, bind, [group_base, groups, 0, 0], groups.div_ceil(64));
    }

    /// Traverses the tree once, blocking, to find a slice size that suits the current bodies.
    pub fn calibrate(&mut self, gpu: &Gpu, epoch: Epoch) {
        let mut enc = gpu.encoder("calibrate");
        let mut prof = Profiler::disabled();
        self.encode_tree(&mut enc, &mut prof, epoch);
        for slice in 0..self.slices() {
            self.encode_walk(&mut enc, &mut prof, slice);
        }
        gpu.queue.submit([enc.finish()]);
        let tally: Tally = gpu.read_back(&self.tally, 1)[0];
        self.fit_slices(tally.peak_chunks, 1.0);
    }

    /// Target groups in a slice.
    pub fn slice_len(&self, slice: u32) -> u32 {
        self.slice_groups.min(self.n / GROUP - slice * self.slice_groups)
    }

    fn slice_immediates(&self, slice: u32) -> [u32; 4] {
        [slice * self.slice_groups, self.slice_len(slice), slice, 0]
    }

    /// Builds the interaction lists of a slice. Must be followed by its far and near passes, in
    /// that order, before the next slice starts: slices share their scratch buffers.
    pub fn encode_walk(&self, enc: &mut wgpu::CommandEncoder, prof: &mut Profiler, slice: u32) {
        let imm = self.slice_immediates(slice);
        let mut pass = prof.compute_pass(enc, "walk", imm[1]);
        self.kernels.walk.dispatch(&mut pass, &self.walk_bind, imm, imm[1].div_ceil(64));
    }

    /// Accumulates the slice's far-field expansions.
    pub fn encode_far(&self, enc: &mut wgpu::CommandEncoder, prof: &mut Profiler, slice: u32) {
        let imm = self.slice_immediates(slice);
        let mut pass = prof.compute_pass(enc, "far", imm[1]);
        self.kernels.far.dispatch(&mut pass, &self.far_bind, imm, imm[1]);
    }

    /// Adds the near field and writes the slice's accelerations.
    pub fn encode_near(
        &self,
        enc: &mut wgpu::CommandEncoder,
        prof: &mut Profiler,
        epoch: Epoch,
        slice: u32,
    ) {
        let imm = self.slice_immediates(slice);
        let mut pass = prof.compute_pass(enc, "near", imm[1]);
        self.kernels.near.dispatch(&mut pass, &self.near_bind[epoch], imm, imm[1]);
    }

    /// Redoes the groups that the walks of this evaluation declared strays. Runs last.
    pub fn encode_strays(&self, enc: &mut wgpu::CommandEncoder, prof: &mut Profiler, epoch: Epoch) {
        let mut pass = prof.compute_pass(enc, "strays", 1);
        self.kernels.stray.dispatch(&mut pass, &self.stray_bind[epoch], [0; 4], 256);
    }
}
