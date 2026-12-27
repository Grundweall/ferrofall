//! Reference forces: direct summation in f64, the yardstick for every accuracy claim.

use glam::DVec3;
use rayon::prelude::*;

/// Acceleration and (positive) potential `sum m / sqrt(r^2 + eps^2)` at each target particle.
/// The self term is excluded from the potential.
pub fn forces(pos: &[[f32; 4]], targets: &[usize], eps: f64) -> Vec<[f64; 4]> {
    // Structure-of-arrays copies let the inner loop vectorise.
    let col = |k: usize| pos.par_iter().map(|p| f64::from(p[k])).collect::<Vec<f64>>();
    let (x, y, z, m) = (col(0), col(1), col(2), col(3));
    targets
        .par_iter()
        .map(|&i| {
            let mut a = sum(&x, &y, &z, &m, [x[i], y[i], z[i]], eps * eps);
            a[3] -= m[i] / eps;
            a
        })
        .collect()
}

fn sum(x: &[f64], y: &[f64], z: &[f64], m: &[f64], p: [f64; 3], eps2: f64) -> [f64; 4] {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the required CPU features were just detected.
        return unsafe { sum_avx2(x, y, z, m, p, eps2) };
    }
    sum_generic(x, y, z, m, p, eps2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_avx2(x: &[f64], y: &[f64], z: &[f64], m: &[f64], p: [f64; 3], eps2: f64) -> [f64; 4] {
    sum_generic(x, y, z, m, p, eps2)
}

#[inline(always)]
fn sum_generic(x: &[f64], y: &[f64], z: &[f64], m: &[f64], p: [f64; 3], eps2: f64) -> [f64; 4] {
    const W: usize = 8;
    let mut acc = [[0.0f64; W]; 4];
    let n = x.len() / W * W;
    for j in (0..n).step_by(W) {
        let (xs, ys, zs, ms) = (&x[j..j + W], &y[j..j + W], &z[j..j + W], &m[j..j + W]);
        for k in 0..W {
            let (dx, dy, dz) = (xs[k] - p[0], ys[k] - p[1], zs[k] - p[2]);
            let u = 1.0 / (dx * dx + dy * dy + dz * dz + eps2);
            let phi = ms[k] * u.sqrt();
            let g = phi * u;
            acc[0][k] += g * dx;
            acc[1][k] += g * dy;
            acc[2][k] += g * dz;
            acc[3][k] += phi;
        }
    }
    let mut out = acc.map(|lane| lane.iter().sum::<f64>());
    for j in n..x.len() {
        let (dx, dy, dz) = (x[j] - p[0], y[j] - p[1], z[j] - p[2]);
        let u = 1.0 / (dx * dx + dy * dy + dz * dz + eps2);
        let phi = m[j] * u.sqrt();
        out[0] += phi * u * dx;
        out[1] += phi * u * dy;
        out[2] += phi * u * dz;
        out[3] += phi;
    }
    out
}

/// Summary of relative acceleration errors against a reference.
#[derive(Clone, Copy, Debug)]
pub struct ErrorStats {
    pub median: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    pub rms: f64,
}

/// Zero where there rightly is no force, as on a body that only bodies without mass surround.
pub fn relative_error(approx: DVec3, exact: DVec3) -> f64 {
    if approx == exact { 0.0 } else { (approx - exact).length() / exact.length() }
}

impl ErrorStats {
    pub fn new(mut rel: Vec<f64>) -> Self {
        rel.sort_by(f64::total_cmp);
        let q = |f: f64| rel[((rel.len() - 1) as f64 * f).round() as usize];
        let rms = (rel.iter().map(|e| e * e).sum::<f64>() / rel.len() as f64).sqrt();
        Self { median: q(0.5), p90: q(0.9), p99: q(0.99), max: q(1.0), rms }
    }

    /// Compares `(ax, ay, az, _)` against reference accelerations.
    pub fn of(approx: impl Iterator<Item = [f32; 4]>, exact: &[[f64; 4]]) -> Self {
        Self::new(
            approx
                .zip(exact)
                .map(|(a, e)| {
                    let a = DVec3::from_array([0, 1, 2].map(|k| f64::from(a[k])));
                    relative_error(a, DVec3::from_array([e[0], e[1], e[2]]))
                })
                .collect(),
        )
    }
}
