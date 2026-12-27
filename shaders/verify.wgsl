// Ground truth on demand: exact forces on a random sample of particles by direct summation
// over every body, evaluated in chunks of sources that the CPU adds up in f64.

@group(0) @binding(0) var<storage, read> leaf: array<mat4x4f>;  // four particles per leaf
@group(0) @binding(1) var<storage, read> acc: array<vec4f>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4f>;  // [chunk][target]; tree last

struct Imm { first_chunk: u32, chunk_leaves: u32, eps2: f32, leaves: u32 };
var<immediate> imm: Imm;

const LANES = 32u;

fn pull(s: vec4f, x: vec3f) -> vec4f {
    let d = s.xyz - x;
    let inv = inverseSqrt(dot(d, d) + imm.eps2);
    let phi = s.w * inv;
    return vec4f(d * (phi * inv * inv), phi);
}

@compute @workgroup_size(LANES)
fn direct(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let chunk = imm.first_chunk + wid.x / BATCHES;
    let t = (wid.x % BATCHES) * LANES + lane;
    let x = leaf[targets[t] / 4u][targets[t] % 4u].xyz;
    var f = vec4f(0.0);
    let first = chunk * imm.chunk_leaves;
    let end = min(first + imm.chunk_leaves, imm.leaves);
    for (var j = first; j < end; j++) {
        // Four sources in one load, shared by all targets of the workgroup.
        let s = leaf[j];
        f += pull(s[0], x) + pull(s[1], x) + pull(s[2], x) + pull(s[3], x);
    }
    out[chunk * BATCHES * LANES + t] = f;
    out[CHUNKS * BATCHES * LANES + t] = acc[targets[t]];
}
