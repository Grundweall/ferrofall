// Hilbert-curve reordering: bounding cube -> 39-bit keys -> LSD radix sort -> gather.
//
// Each element is two words: `lo` holds the low 32 key bits, `hi` the top 7 key bits above a
// 24-bit particle index. Five 8-bit passes sort them, moving only 8 bytes per element per pass.
//
// Generated constants: LANES (workgroup size), MAX_SUBGROUPS (most subgroups per workgroup), and
// BITS, ROOM, COARSEST and EVEN from src/hilbert.rs.

const KEYS_PER_LANE = 16u;
const BLOCK = LANES * KEYS_PER_LANE;
const RADIX = 256u;

struct Imm { n: u32, blocks: u32, digit: u32, offset: u32 };  // digit: which byte of the key
var<immediate> imm: Imm;

// ---- Bounding cube ---------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> bounds: Bounds;
@group(0) @binding(2) var<storage, read_write> key_lo: array<u32>;
@group(0) @binding(3) var<storage, read_write> key_hi: array<u32>;

struct Bounds {
    lo: array<atomic<u32>, 3>,
    hi: array<atomic<u32>, 3>,
    logs: atomic<u32>,  // sum of log2(r^2) + 64 over all bodies
};

// Order-preserving map from floats to unsigned integers, so integer atomics can take min/max.
fn ordered(v: vec3f) -> vec3u {
    let b = bitcast<vec3u>(v);
    return select(b ^ vec3u(0x80000000u), ~b, (b >> vec3u(31u)) == vec3u(1u));
}

fn unordered(u: u32) -> f32 {
    return bitcast<f32>(select(~u, u ^ 0x80000000u, (u >> 31u) == 1u));
}

@compute @workgroup_size(LANES)
fn find_bounds(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
    var lo = vec3f(0.0);  // the centre of mass always counts
    var hi = vec3f(0.0);
    var logs = 0.0;
    for (var i = wid.x * BLOCK + lane; i < min((wid.x + 1u) * BLOCK, imm.n); i += LANES) {
        let p = pos[i].xyz;
        lo = min(lo, p);
        hi = max(hi, p);
        logs += log2(dot(p, p) + 1e-18) + 64.0;
    }
    let ulo = ordered(subgroupMin(lo));
    let uhi = ordered(subgroupMax(hi));
    let sum = subgroupAdd(u32(logs + 0.5));
    if subgroupElect_() {
        for (var d = 0u; d < 3u; d++) {
            atomicMin(&bounds.lo[d], ulo[d]);
            atomicMax(&bounds.hi[d], uhi[d]);
        }
        atomicAdd(&bounds.logs, sum);
    }
}

fn subgroupElect_() -> bool {
    return subgroupExclusiveAdd(1u) == 0u;
}

@compute @workgroup_size(1)
fn clear_bounds() {
    for (var d = 0u; d < 3u; d++) {
        atomicStore(&bounds.lo[d], 0xffffffffu);
        atomicStore(&bounds.hi[d], 0u);
    }
    atomicStore(&bounds.logs, 0u);
}

// Skilling's transposed Hilbert index; mirrors src/hilbert.rs.
fn hilbert(cell: vec3u) -> vec2u {
    var x = cell;
    for (var q = 1u << (BITS - 1u); q > 1u; q >>= 1u) {
        let p = q - 1u;
        for (var i = 0u; i < 3u; i++) {
            if (x[i] & q) != 0u {
                x.x ^= p;
            } else {
                let t = (x.x ^ x[i]) & p;
                x.x ^= t;
                x[i] ^= t;
            }
        }
    }
    x.y ^= x.x;
    x.z ^= x.y;
    var t = 0u;
    for (var q = 1u << (BITS - 1u); q > 1u; q >>= 1u) {
        if (x.z & q) != 0u { t ^= q - 1u; }
    }
    x ^= vec3u(t);
    // Interleave into 39 bits: 7 high, 32 low.
    var hi = 0u;
    var lo = 0u;
    for (var b = BITS; b > 0u; b--) {
        let bits = (x >> vec3u(b - 1u)) & vec3u(1u);
        hi = (hi << 3u) | (lo >> 29u);
        lo = (lo << 3u) | (bits.x << 2u) | (bits.y << 1u) | bits.z;
    }
    return vec2u(hi, lo);
}

// Mirrors `Grid` in src/hilbert.rs, which says why distant bodies are pulled in.
@compute @workgroup_size(LANES)
fn make_keys(@builtin(global_invocation_id) id: vec3u) {
    var lo = vec3f(unordered(atomicLoad(&bounds.lo[0])), unordered(atomicLoad(&bounds.lo[1])),
                   unordered(atomicLoad(&bounds.lo[2])));
    var hi = vec3f(unordered(atomicLoad(&bounds.hi[0])), unordered(atomicLoad(&bounds.hi[1])),
                   unordered(atomicLoad(&bounds.hi[2])));
    let n = f32(imm.n);
    let cells = f32(1u << BITS);
    let typical = exp2(0.5 * f32(atomicLoad(&bounds.logs)) / n - 32.0);
    let widest = 0.5 * cells * COARSEST * typical / (pow(n, 1.0 / 3.0) * (1.0 + ROOM));
    let reach = max(max(max(hi.x, -lo.x), max(hi.y, -lo.y)), max(max(hi.z, -lo.z), 1e-20));
    let onset = 1.0 / pow(EVEN * typical, 2.0);
    let pull = max(log2(reach / widest), 0.0) / log2(1.0 + onset * reach * reach);
    lo *= pow(1.0 + onset * lo * lo, vec3f(-pull));
    hi *= pow(1.0 + onset * hi * hi, vec3f(-pull));

    let size = max(max(hi.x - lo.x, hi.y - lo.y), max(hi.z - lo.z, 1e-20));
    let slide = ROOM * size * unpack4x8unorm(imm.offset).xyz;
    let origin = 0.5 * (lo + hi) - 0.5 * size - slide;
    let scale = cells / ((1.0 + ROOM) * size);
    for (var k = 0u; k < 4u; k++) {
        let i = id.x * 4u + k;
        if i >= imm.n { return; }
        let p = pos[i].xyz;
        let near = p * pow(1.0 + onset * dot(p, p), -pull);
        let key = hilbert(vec3u(clamp(scale * (near - origin), vec3f(0.0), vec3f(cells - 1.0))));
        key_lo[i] = key.y;
        key_hi[i] = (key.x << 24u) | i;
    }
}

// ---- Radix sort ------------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> in_lo: array<u32>;
@group(0) @binding(1) var<storage, read> in_hi: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_lo: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_hi: array<u32>;
@group(0) @binding(4) var<storage, read_write> counts: array<u32>;  // [digit][block]
@group(0) @binding(5) var<storage, read_write> totals: array<u32>;  // [digit]

fn digit_at(i: u32) -> u32 {
    if imm.digit == 4u { return in_hi[i] >> 24u; }
    return (in_lo[i] >> (imm.digit * 8u)) & 0xffu;
}

var<workgroup> hist: array<atomic<u32>, RADIX>;

@compute @workgroup_size(LANES)
fn count(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
    for (var d = lane; d < RADIX; d += LANES) { atomicStore(&hist[d], 0u); }
    workgroupBarrier();
    for (var i = wid.x * BLOCK + lane; i < min((wid.x + 1u) * BLOCK, imm.n); i += LANES) {
        atomicAdd(&hist[digit_at(i)], 1u);
    }
    workgroupBarrier();
    for (var d = lane; d < RADIX; d += LANES) {
        counts[d * imm.blocks + wid.x] = atomicLoad(&hist[d]);
    }
}

// Lanes are renumbered by subgroup below: the mapping from invocation index to subgroup is
// unspecified, but (subgroup, lane in subgroup) always enumerates the workgroup exactly once.
var<workgroup> sums: array<u32, MAX_SUBGROUPS>;

// Exclusive prefix sum of `v` over all lanes of the workgroup.
fn workgroup_exclusive_add(v: u32, sg: u32) -> u32 {
    let total = subgroupAdd(v);
    if subgroupElect_() { sums[sg] = total; }
    var before = subgroupExclusiveAdd(v);
    workgroupBarrier();
    for (var s = 0u; s < sg; s++) { before += sums[s]; }
    return before;
}

// One workgroup per digit: prefix-sum its row of per-block counts.
@compute @workgroup_size(LANES)
fn scan_blocks(@builtin(workgroup_id) wid: vec3u, @builtin(subgroup_id) sg: u32,
               @builtin(subgroup_size) sg_size: u32, @builtin(subgroup_invocation_id) sg_lane: u32) {
    let lane = sg * sg_size + sg_lane;
    let row = wid.x * imm.blocks;
    let chunk = (imm.blocks + LANES - 1u) / LANES;
    let first = min(lane * chunk, imm.blocks);
    let last = min(first + chunk, imm.blocks);
    var sum = 0u;
    for (var b = first; b < last; b++) { sum += counts[row + b]; }
    var running = workgroup_exclusive_add(sum, sg);
    for (var b = first; b < last; b++) {
        let c = counts[row + b];
        counts[row + b] = running;
        running += c;
    }
    if lane == LANES - 1u { totals[wid.x] = running; }
}

// Turns per-digit totals into starting offsets.
@compute @workgroup_size(LANES)
fn scan_digits(@builtin(subgroup_id) sg: u32, @builtin(subgroup_size) sg_size: u32,
               @builtin(subgroup_invocation_id) sg_lane: u32) {
    let lane = sg * sg_size + sg_lane;
    let chunk = RADIX / LANES;
    var sum = 0u;
    for (var k = 0u; k < chunk; k++) { sum += totals[lane * chunk + k]; }
    var running = workgroup_exclusive_add(sum, sg);
    for (var k = 0u; k < chunk; k++) {
        let c = totals[lane * chunk + k];
        totals[lane * chunk + k] = running;
        running += c;
    }
}

var<workgroup> sg_hist: array<atomic<u32>, RADIX * MAX_SUBGROUPS>;  // [subgroup][digit]

@compute @workgroup_size(LANES)
fn scatter(@builtin(workgroup_id) wid: vec3u, @builtin(subgroup_id) sg: u32,
           @builtin(num_subgroups) num_sg: u32, @builtin(subgroup_size) sg_size: u32,
           @builtin(subgroup_invocation_id) sg_lane: u32) {
    let lane = sg * sg_size + sg_lane;
    for (var d = lane; d < RADIX * num_sg; d += LANES) { atomicStore(&sg_hist[d], 0u); }
    workgroupBarrier();

    // Rank every key among equal digits seen earlier by its own subgroup. Lanes holding the same
    // digit find each other with one ballot per digit bit; the first of them bumps the counter.
    let words = vec4u(sg_lane) >= vec4u(32u, 64u, 96u, 128u);
    let earlier = select(select(vec4u(0u), vec4u((1u << (sg_lane & 31u)) - 1u),
                                (vec4u(sg_lane) >> vec4u(5u)) == vec4u(0u, 1u, 2u, 3u)),
                         vec4u(0xffffffffu), words);
    let first = wid.x * BLOCK + sg * sg_size * KEYS_PER_LANE + sg_lane;
    let mine = sg * RADIX;
    var rank: array<u32, KEYS_PER_LANE>;
    for (var k = 0u; k < KEYS_PER_LANE; k++) {
        let i = first + k * sg_size;
        let valid = i < imm.n;
        var d = 0u;
        if valid { d = digit_at(i); }
        var peers = subgroupBallot(valid);
        for (var b = 0u; b < 8u; b++) {
            let bit = ((d >> b) & 1u) != 0u;
            let ones = subgroupBallot(bit);
            peers &= select(~ones, ones, bit);
        }
        let before = count_bits(peers & earlier);
        var prior = 0u;
        if valid && before == 0u {
            prior = atomicAdd(&sg_hist[mine + d], count_bits(peers));
        }
        rank[k] = subgroupShuffle(prior, first_bit(peers)) + before;
    }
    workgroupBarrier();

    // Convert counts to destinations: digit start + earlier blocks + earlier subgroups.
    for (var d = lane; d < RADIX; d += LANES) {
        var offset = totals[d] + counts[d * imm.blocks + wid.x];
        for (var s = 0u; s < num_sg; s++) {
            let c = atomicLoad(&sg_hist[s * RADIX + d]);
            atomicStore(&sg_hist[s * RADIX + d], offset);
            offset += c;
        }
    }
    workgroupBarrier();

    for (var k = 0u; k < KEYS_PER_LANE; k++) {
        let i = first + k * sg_size;
        if i >= imm.n { break; }
        let to = atomicLoad(&sg_hist[mine + digit_at(i)]) + rank[k];
        out_lo[to] = in_lo[i];
        out_hi[to] = in_hi[i];
    }
}

fn count_bits(m: vec4u) -> u32 {
    let c = countOneBits(m);
    return c.x + c.y + c.z + c.w;
}

fn first_bit(m: vec4u) -> u32 {
    if m.x != 0u { return countTrailingZeros(m.x); }
    if m.y != 0u { return 32u + countTrailingZeros(m.y); }
    if m.z != 0u { return 64u + countTrailingZeros(m.z); }
    return 96u + (countTrailingZeros(m.w) & 31u);
}

// ---- Gather ----------------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> order: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;

@compute @workgroup_size(LANES)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    for (var k = 0u; k < 4u; k++) {
        let i = id.x * 4u + k;
        if i >= imm.n { return; }
        dst[i] = src[order[i] & 0xffffffu];
    }
}
