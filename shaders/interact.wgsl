// Forces of a body or a node on a single particle, shared by the near-field kernels. Returned as
// (acceleration, potential), with the potential positive.

fn p2p(x: vec3f, s: vec4f) -> vec4f {
    let d = s.xyz - x;
    let d2 = dot(d, d);
    let inv = inverseSqrt(d2 + P.eps2);
    var phi = s.w * inv;
    if WEIGHED && d2 == 0.0 { phi = 0.0; }
    return vec4f(d * (phi * inv * inv), phi);
}

// What corrects the potential for the particle itself, which direct sums include: nothing if
// `p2p` leaves it out. Subtracting it is cheaper, but it would drown the potential of a body much
// heavier than its surroundings in rounding errors.
fn own_potential(m: f32) -> f32 {
    return select(-m * P.inv_eps, 0.0, WEIGHED);
}

// Multipole evaluated directly at a particle; same contractions as the leading M2L terms.
fn m2p(r: vec3f, s: Moments) -> vec4f {
    let g0 = inverseSqrt(dot(r, r) + P.eps2);
    let w = g0 * g0;
    let g1 = g0 * w;
    let g2 = 3.0 * w * g1;
    let g3 = 5.0 * w * g2;
    let g4 = 7.0 * w * g3;
    let q = vec3f(s.xx * r.x + s.xy * r.y + s.xz * r.z,
                  s.xy * r.x + s.yy * r.y + s.yz * r.z,
                  s.xz * r.x + s.yz * r.y + s.zz * r.z);
    let rq = 0.5 * dot(r, q);
    let tq = 0.5 * (s.xx + s.yy + s.zz);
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
    let b = -s.m * g1 - g3 * (rq - to) + g2 * tq - g4 * ro;
    return vec4f(b * r + g2 * (q - tv) + g3 * o,
                 s.m * g0 + g2 * (rq - to) - g1 * tq + g3 * ro);
}
