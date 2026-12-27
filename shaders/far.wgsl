// Far field: folds every node on a group's far list into its local expansion (M2L).
//
// One workgroup per target group with the list dealt out across lanes, so all lanes stay busy;
// the per-lane partial expansions are summed at the end.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> cell: array<Cell>;
@group(0) @binding(2) var<storage, read> group_sphere: array<vec4f>;
@group(0) @binding(3) var<storage, read> list_len: array<vec2u>;
@group(0) @binding(4) var<storage, read> pool: array<u32>;
@group(0) @binding(5) var<storage, read_write> locals: array<f32>;

struct Slice { first: u32, count: u32, index: u32, pad: u32 };
var<immediate> slice: Slice;

const LANES = 32u;
var<workgroup> partial: array<array<f32, LANES>, LOCAL_TERMS>;

@compute @workgroup_size(LANES)
fn far(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let slot = wid.x;
    let centre = group_sphere[slice.first + slot].xyz;
    var left = list_len[slot].x;
    var chunk = 2u * slot;

    // Accumulators. Isotropic (delta) parts are kept apart and folded in once at the end, which
    // saves about a third of the multiply-adds per interaction.
    var c0 = 0.0;
    var l1 = vec3f(0.0);
    var l2d = vec3f(0.0);  // xx yy zz
    var l2o = vec3f(0.0);  // xy xz yz
    var l3_xxx = 0.0; var l3_xxy = 0.0; var l3_xxz = 0.0; var l3_xyy = 0.0; var l3_xyz = 0.0;
    var l3_xzz = 0.0; var l3_yyy = 0.0; var l3_yyz = 0.0; var l3_yzz = 0.0; var l3_zzz = 0.0;
    var l3v = vec3f(0.0);
    var l4_xxxx = 0.0; var l4_xxxy = 0.0; var l4_xxxz = 0.0; var l4_xxyy = 0.0; var l4_xxyz = 0.0;
    var l4_xxzz = 0.0; var l4_xyyy = 0.0; var l4_xyyz = 0.0; var l4_xyzz = 0.0; var l4_xzzz = 0.0;
    var l4_yyyy = 0.0; var l4_yyyz = 0.0; var l4_yyzz = 0.0; var l4_yzzz = 0.0; var l4_zzzz = 0.0;
    var l4d = vec3f(0.0);
    var l4o = vec3f(0.0);
    var l4s = 0.0;

    loop {
        for (var k = chunk * CHUNK + lane; k < chunk * CHUNK + min(left, CHUNK_ENTRIES); k += LANES) {
            let h = pool[k];
            let packed = cell[h];
            let r = centre - vec3f(packed.x, packed.y, packed.z);

            // Kernel derivatives: g_n = (2n-1)!! / (r^2 + eps^2)^(n+1/2).
            let s = unpack_cell(packed);
            let g0 = inverseSqrt(dot(r, r) + P.eps2);
            let w = g0 * g0;
            let g1 = g0 * w;
            let g2 = 3.0 * w * g1;
            let g3 = 5.0 * w * g2;
            let g4 = 7.0 * w * g3;
            let g5 = 9.0 * w * g4;

            // Quadrupole contractions with r.
            let q = vec3f(s.xx * r.x + s.xy * r.y + s.xz * r.z,
                          s.xy * r.x + s.yy * r.y + s.yz * r.z,
                          s.xz * r.x + s.yz * r.y + s.zz * r.z);
            let rq = 0.5 * dot(r, q);
            let tq = 0.5 * (s.xx + s.yy + s.zz);

            // Octupole contractions with r.
            let pd = vec3f(s.xxx * r.x + s.xxy * r.y + s.xxz * r.z,
                           s.xyy * r.x + s.yyy * r.y + s.yyz * r.z,
                           s.xzz * r.x + s.yzz * r.y + s.zzz * r.z);
            let po = vec3f(s.xxy * r.x + s.xyy * r.y + s.xyz * r.z,
                           s.xxz * r.x + s.xyz * r.y + s.xzz * r.z,
                           s.xyz * r.x + s.yyz * r.y + s.yzz * r.z);
            let o = 0.5 * vec3f(pd.x * r.x + po.x * r.y + po.y * r.z,
                                po.x * r.x + pd.y * r.y + po.z * r.z,
                                po.y * r.x + po.z * r.y + pd.z * r.z);
            let ro = dot(r, o) * (1.0 / 3.0);
            let tv = 0.5 * vec3f(s.xxx + s.xyy + s.xzz, s.xxy + s.yyy + s.yzz, s.xxz + s.yyz + s.zzz);
            let to = 0.5 * (pd.x + pd.y + pd.z);

            c0 += s.m * g0 + g2 * (rq - to) - g1 * tq + g3 * ro;

            let b2 = -s.m * g1 - g3 * (rq - to) + g2 * tq - g4 * ro;
            l1 += b2 * r + g2 * (q - tv) + g3 * o;

            let b3 = s.m * g2 + g4 * rq - g3 * tq;
            let a2 = b3 - g4 * to + g5 * ro;
            let u = 0.5 * a2 * r - g3 * (q - tv) - g4 * o;
            l2d += 2.0 * u * r + g2 * vec3f(s.xx, s.yy, s.zz) + g3 * pd + b2;
            l2o += vec3f(u.x * r.y + u.y * r.x, u.x * r.z + u.z * r.x, u.y * r.z + u.z * r.y)
                 + g2 * vec3f(s.xy, s.xz, s.yz) + g3 * po;

            let a3 = -s.m * g3 - g5 * rq + g4 * tq;
            let y = g4 * q + (a3 * (1.0 / 3.0)) * r;
            let rd = r * r;
            let rxy = r.x * r.y; let rxz = r.x * r.z; let ryz = r.y * r.z;
            let e = -g3 * r;
            l3_xxx += 3.0 * (rd.x * y.x + s.xx * e.x);
            l3_yyy += 3.0 * (rd.y * y.y + s.yy * e.y);
            l3_zzz += 3.0 * (rd.z * y.z + s.zz * e.z);
            l3_xxy += rd.x * y.y + s.xx * e.y + 2.0 * (rxy * y.x + s.xy * e.x);
            l3_xxz += rd.x * y.z + s.xx * e.z + 2.0 * (rxz * y.x + s.xz * e.x);
            l3_xyy += rd.y * y.x + s.yy * e.x + 2.0 * (rxy * y.y + s.xy * e.y);
            l3_yyz += rd.y * y.z + s.yy * e.z + 2.0 * (ryz * y.y + s.yz * e.y);
            l3_xzz += rd.z * y.x + s.zz * e.x + 2.0 * (rxz * y.z + s.xz * e.z);
            l3_yzz += rd.z * y.y + s.zz * e.y + 2.0 * (ryz * y.z + s.yz * e.z);
            l3_xyz += rxy * y.z + rxz * y.y + ryz * y.x + s.xy * e.z + s.xz * e.y + s.yz * e.x;
            l3v += b3 * r - g3 * q;

            let mg3 = s.m * g3;
            l4d += mg3 * rd;
            l4o += mg3 * vec3f(rxy, rxz, ryz);
            l4s += s.m * g2;
            let mg4 = s.m * g4;
            let kx = mg4 * rd.x; let ky = mg4 * rd.y; let kz = mg4 * rd.z;
            l4_xxxx += kx * rd.x; l4_xxxy += kx * rxy; l4_xxxz += kx * rxz;
            l4_xxyy += kx * rd.y; l4_xxyz += kx * ryz; l4_xxzz += kx * rd.z;
            l4_xyyy += ky * rxy;  l4_xyyz += ky * rxz; l4_xyzz += kz * rxy; l4_xzzz += kz * rxz;
            l4_yyyy += ky * rd.y; l4_yyyz += ky * ryz; l4_yyzz += ky * rd.z;
            l4_yzzz += kz * ryz;  l4_zzzz += kz * rd.z;
        }
        if left <= CHUNK_ENTRIES { break; }
        left -= CHUNK_ENTRIES;
        chunk = pool[chunk * CHUNK + CHUNK_ENTRIES];
        if chunk >= POOL_CHUNKS { break; }
    }

    partial[0][lane] = c0;
    partial[1][lane] = l1.x;
    partial[2][lane] = l1.y;
    partial[3][lane] = l1.z;
    partial[4][lane] = l2d.x;
    partial[5][lane] = l2d.y;
    partial[6][lane] = l2d.z;
    partial[7][lane] = l2o.x;
    partial[8][lane] = l2o.y;
    partial[9][lane] = l2o.z;
    partial[10][lane] = l3_xxx;
    partial[11][lane] = l3_xxy;
    partial[12][lane] = l3_xxz;
    partial[13][lane] = l3_xyy;
    partial[14][lane] = l3_xyz;
    partial[15][lane] = l3_xzz;
    partial[16][lane] = l3_yyy;
    partial[17][lane] = l3_yyz;
    partial[18][lane] = l3_yzz;
    partial[19][lane] = l3_zzz;
    partial[20][lane] = l4_xxxx;
    partial[21][lane] = l4_xxxy;
    partial[22][lane] = l4_xxxz;
    partial[23][lane] = l4_xxyy;
    partial[24][lane] = l4_xxyz;
    partial[25][lane] = l4_xxzz;
    partial[26][lane] = l4_xyyy;
    partial[27][lane] = l4_xyyz;
    partial[28][lane] = l4_xyzz;
    partial[29][lane] = l4_xzzz;
    partial[30][lane] = l4_yyyy;
    partial[31][lane] = l4_yyyz;
    partial[32][lane] = l4_yyzz;
    partial[33][lane] = l4_yzzz;
    partial[34][lane] = l4_zzzz;
    partial[35][lane] = l3v.x;
    partial[36][lane] = l3v.y;
    partial[37][lane] = l3v.z;
    partial[38][lane] = l4d.x;
    partial[39][lane] = l4d.y;
    partial[40][lane] = l4d.z;
    partial[41][lane] = l4o.x;
    partial[42][lane] = l4o.y;
    partial[43][lane] = l4o.z;
    partial[44][lane] = l4s;
    workgroupBarrier();
    // Each lane sums a couple of the terms over all lanes, in the order of `Local`.
    for (var t = lane; t < LOCAL_TERMS; t += LANES) {
        var sum = 0.0;
        for (var k = 0u; k < LANES; k++) { sum += partial[t][k]; }
        locals[slot * LOCAL_TERMS + t] = sum;
    }
}
