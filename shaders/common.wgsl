// Shared declarations. A generated header defines, ahead of this file:
//   NS          particles per leaf (power of two)
//   NT          particles per target group (power of two, >= NS)
//   SUB_SHIFT   levels from a leaf up to the quarter-group nodes
//   WEIGHED     true if masses may differ by any factor and may be zero, false if they are similar
//   TOTAL_MASS  their sum
//
// Tree layout: an implicit binary heap over the Hilbert-sorted particle array. Node 1 is the
// root, node h has children 2h and 2h+1, and leaf k is node `leaf_base + k` holding particles
// [k*NS, (k+1)*NS). There are no pointers and nothing is allocated while building.

struct Params {
    n: u32,             // particle count, a multiple of NT
    leaf_base: u32,     // heap index of leaf 0 (a power of two >= number of leaves)
    leaf_end: u32,      // one past the heap index of the last leaf
    height: u32,        // log2(leaf_base)
    eps2: f32,          // Plummer softening squared
    inv_eps: f32,
    tolerance: f32,     // error that one interaction may cause, relative to the local pull
    near_limit: u32,    // near-field size beyond which a group's particles walk the tree alone
};

// Decides whether a node may act on particles through its expansion. `reach` is its radius, plus
// that of the target group if the particles share an expansion too, and `d2` the squared distance
// between the centres.
//
// Cutting the expansions off leaves an error of about M (reach / d)^4 / (d - reach)^2 in the
// worst place, where the two come closest. It must stay below `limit`, the tolerance times the
// local pull: the cheapest way to a given accuracy is to let all interactions contribute equally
// to the error. Masses are in units of the total, and `rarity` is one over the node's share. Every
// node of a level holds the same number of particles, so with similar masses the share is known
// without looking it up.
//
// That works because errors come with random signs. They do not where a whole galaxy is seen from
// one side through expansions that barely converge, so `reach / d` has a limit of its own.
fn far_enough(reach: f32, d2: f32, rarity: f32, limit: f32) -> bool {
    let d = sqrt(d2);
    let gap = d - reach;
    let r2 = reach * reach;
    return reach < 0.9 * d && r2 * r2 < limit * rarity * d2 * d2 * gap * gap;
}

// Multipole moments about the centre of mass (the dipole vanishes there). Raw second and third
// moments, not traceless ones: the softened kernel is not harmonic, so traces contribute.
struct Moments {
    m: f32,
    xx: f32, xy: f32, xz: f32, yy: f32, yz: f32, zz: f32,
    xxx: f32, xxy: f32, xxz: f32, xyy: f32, xyz: f32, xzz: f32,
    yyy: f32, yyz: f32, yzz: f32, zzz: f32,
};

// The same, packed with the centre into exactly one 64-byte cache line. Higher moments are half
// floats in units of m*r^2 and m*r^3, which keeps them within [-1, 1].
struct Cell {
    x: f32, y: f32, z: f32, m: f32,
    a: vec4u,       // xx xy | xz yy | yz zz | xxx xxy
    b: vec4u,       // xxz xyy | xyz xzz | yyy yyz | yzz zzz
    mr2: f32, mr3: f32, pad0: f32, pad1: f32,
};

fn pack_cell(c: vec3f, r: f32, s: Moments) -> Cell {
    let mr2 = s.m * r * r;
    let mr3 = mr2 * r;
    let q = select(0.0, 1.0 / mr2, mr2 > 0.0);
    let o = select(0.0, 1.0 / mr3, mr3 > 0.0);
    return Cell(c.x, c.y, c.z, s.m,
        vec4u(pack2x16float(q * vec2f(s.xx, s.xy)), pack2x16float(q * vec2f(s.xz, s.yy)),
              pack2x16float(q * vec2f(s.yz, s.zz)), pack2x16float(o * vec2f(s.xxx, s.xxy))),
        vec4u(pack2x16float(o * vec2f(s.xxz, s.xyy)), pack2x16float(o * vec2f(s.xyz, s.xzz)),
              pack2x16float(o * vec2f(s.yyy, s.yyz)), pack2x16float(o * vec2f(s.yzz, s.zzz))),
        mr2, mr3, 0.0, 0.0);
}

fn unpack_cell(c: Cell) -> Moments {
    let a0 = c.mr2 * unpack2x16float(c.a.x);
    let a1 = c.mr2 * unpack2x16float(c.a.y);
    let a2 = c.mr2 * unpack2x16float(c.a.z);
    let a3 = c.mr3 * unpack2x16float(c.a.w);
    let b0 = c.mr3 * unpack2x16float(c.b.x);
    let b1 = c.mr3 * unpack2x16float(c.b.y);
    let b2 = c.mr3 * unpack2x16float(c.b.z);
    let b3 = c.mr3 * unpack2x16float(c.b.w);
    return Moments(c.m, a0.x, a0.y, a1.x, a1.y, a2.x, a2.y,
                   a3.x, a3.y, b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y);
}

// Fourth-order Taylor expansion of the far-field potential about a target group's centre.
// Terms proportional to Kronecker deltas are stored apart (v: a^2 a.v, w: a^2 a.w.a, k: a^4):
// accumulating them separately saves a third of the arithmetic per interaction.
struct Local {
    c: f32,
    x: f32, y: f32, z: f32,
    xx: f32, yy: f32, zz: f32, xy: f32, xz: f32, yz: f32,
    xxx: f32, xxy: f32, xxz: f32, xyy: f32, xyz: f32, xzz: f32,
    yyy: f32, yyz: f32, yzz: f32, zzz: f32,
    xxxx: f32, xxxy: f32, xxxz: f32, xxyy: f32, xxyz: f32, xxzz: f32, xyyy: f32, xyyz: f32,
    xyzz: f32, xzzz: f32, yyyy: f32, yyyz: f32, yyzz: f32, yzzz: f32, zzzz: f32,
    vx: f32, vy: f32, vz: f32,
    wxx: f32, wyy: f32, wzz: f32, wxy: f32, wxz: f32, wyz: f32,
    k: f32,
};
const LOCAL_TERMS = 45u;

// Interaction lists are chains of chunks from one shared pool, because list lengths vary wildly:
// a group straddling a void can need fifty times the average. Group `slot` of a slice owns chunk
// 2*slot for its far list and 2*slot+1 for its near list; further chunks are allocated on the
// fly, and the last word of each chunk holds the number of the next.
const CHUNK = 128u;
const CHUNK_ENTRIES = 127u;

// Counters for one force evaluation, cleared before it starts.
struct Tally {
    far: atomic<u32>,       // totals over all groups: far-field nodes,
    leaves: atomic<u32>,    // near-field leaves,
    nodes: atomic<u32>,     // and nodes evaluated per particle
    strays: atomic<u32>,    // groups whose particles walk the tree alone
    peak: atomic<u32>,      // most list chunks any slice asked for
    chunks: array<atomic<u32>>,  // list chunks handed out, per slice
};

const LIST_IS_NODE: u32 = 0x80000000u;  // list entry is a heap node, not a run of leaves
const LIST_RUN_SHIFT: u32 = 24u;        // leaf runs: length in bits 24..30, first leaf below
const LIST_RUN_MAX: u32 = 127u;
