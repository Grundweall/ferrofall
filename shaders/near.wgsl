// Near field. One workgroup per target group, one invocation per particle. Everything indexed
// by the list is uniform across the workgroup, so source data is fetched once and broadcast.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> leaf: array<mat4x4f>;  // four particles per leaf
@group(0) @binding(2) var<storage, read> cell: array<Cell>;
@group(0) @binding(3) var<storage, read> group_sphere: array<vec4f>;
@group(0) @binding(4) var<storage, read> locals: array<Local>;
@group(0) @binding(5) var<storage, read> list_len: array<vec2u>;
@group(0) @binding(6) var<storage, read> pool: array<u32>;
@group(0) @binding(7) var<storage, read_write> acc: array<vec4f>;  // acceleration, potential

struct Slice { first: u32, count: u32, index: u32, pad: u32 };
var<immediate> slice: Slice;

// Gradient and value of the local expansion at offset `a`. Each homogeneous term's value
// follows from its gradient by Euler's theorem.
fn l2p(a: vec3f, l: Local) -> vec4f {
    let xx = a.x * a.x; let xy = a.x * a.y; let xz = a.x * a.z;
    let yy = a.y * a.y; let yz = a.y * a.z; let zz = a.z * a.z;
    let f1 = vec3f(l.x, l.y, l.z);
    let f2 = vec3f(l.xx * a.x + l.xy * a.y + l.xz * a.z,
                   l.xy * a.x + l.yy * a.y + l.yz * a.z,
                   l.xz * a.x + l.yz * a.y + l.zz * a.z);
    let f3 = 0.5 * vec3f(
        l.xxx * xx + l.xyy * yy + l.xzz * zz + 2.0 * (l.xxy * xy + l.xxz * xz + l.xyz * yz),
        l.xxy * xx + l.yyy * yy + l.yzz * zz + 2.0 * (l.xyy * xy + l.xyz * xz + l.yyz * yz),
        l.xxz * xx + l.yyz * yy + l.zzz * zz + 2.0 * (l.xyz * xy + l.xzz * xz + l.yzz * yz));
    let xxx = xx * a.x; let xxy = xx * a.y; let xxz = xx * a.z; let xyy = xy * a.y;
    let xyz = xy * a.z; let xzz = xz * a.z; let yyy = yy * a.y; let yyz = yy * a.z;
    let yzz = yz * a.z; let zzz = zz * a.z;
    let f4 = (1.0 / 6.0) * vec3f(
        l.xxxx * xxx + l.xyyy * yyy + l.xzzz * zzz
            + 3.0 * (l.xxxy * xxy + l.xxxz * xxz + l.xxyy * xyy + l.xxzz * xzz + l.xyyz * yyz + l.xyzz * yzz)
            + 6.0 * l.xxyz * xyz,
        l.xxxy * xxx + l.yyyy * yyy + l.yzzz * zzz
            + 3.0 * (l.xxyy * xxy + l.xxyz * xxz + l.xyyy * xyy + l.xyzz * xzz + l.yyyz * yyz + l.yyzz * yzz)
            + 6.0 * l.xyyz * xyz,
        l.xxxz * xxx + l.yyyz * yyy + l.zzzz * zzz
            + 3.0 * (l.xxyz * xxy + l.xxzz * xxz + l.xyyz * xyy + l.xzzz * xzz + l.yyzz * yyz + l.yzzz * yzz)
            + 6.0 * l.xyzz * xyz);
    // Isotropic remainders of the third- and fourth-order terms.
    let a2 = xx + yy + zz;
    let v = vec3f(l.vx, l.vy, l.vz);
    let w = vec3f(l.wxx * a.x + l.wxy * a.y + l.wxz * a.z,
                  l.wxy * a.x + l.wyy * a.y + l.wyz * a.z,
                  l.wxz * a.x + l.wyz * a.y + l.wzz * a.z);
    let g3 = f3 + 0.5 * a2 * v + dot(v, a) * a;
    let g4 = f4 - 0.5 * (dot(w, a) * a + a2 * w) + 0.5 * l.k * a2 * a;
    return vec4f(f1 + f2 + g3 + g4,
                 l.c + dot(a, f1 + 0.5 * f2 + (1.0 / 3.0) * g3 + 0.25 * g4));
}

@compute @workgroup_size(NT)
fn near(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let slot = wid.x;
    let g = slice.first + slot;
    let i = g * NT + lane;
    let x = leaf[i / 4u][i % 4u];

    var f = l2p(x.xyz - group_sphere[g].xyz, locals[slot]);
    f.w -= x.w * P.inv_eps;  // the direct sum below includes the particle's own softened potential

    var left = list_len[slot].y;
    var chunk = 2u * slot + 1u;
    loop {
        for (var k = 0u; k < min(left, CHUNK_ENTRIES); k++) {
            let e = pool[chunk * CHUNK + k];
            if (e & LIST_IS_NODE) != 0u {
                let c = cell[e & ~LIST_IS_NODE];
                f += m2p(x.xyz - vec3f(c.x, c.y, c.z), unpack_cell(c));
            } else {
                let first = e & 0xffffffu;
                let last = first + (e >> LIST_RUN_SHIFT);
                for (var j = first; j < last; j++) {
                    let s = leaf[j];
                    f += p2p(x.xyz, s[0]);
                    f += p2p(x.xyz, s[1]);
                    f += p2p(x.xyz, s[2]);
                    f += p2p(x.xyz, s[3]);
                }
            }
        }
        if left <= CHUNK_ENTRIES { break; }
        left -= CHUNK_ENTRIES;
        chunk = pool[chunk * CHUNK + CHUNK_ENTRIES];
        if chunk >= POOL_CHUNKS { break; }
    }
    acc[i] = f;
}
