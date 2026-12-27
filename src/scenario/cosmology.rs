//! Structure formation: a comoving sphere cut from a LambdaCDM universe.
//!
//! The initial state is a Gaussian random field with the Eisenstein & Hu (1998) spectrum,
//! evolved to the starting redshift with second-order Lagrangian perturbation theory. The run
//! integrates comoving positions `x` and canonical momenta `p = a^2 dx/dt`:
//!
//! ```text
//! dp/dt = (g(x) + Omega_m x / 2) / a        dx/dt = p / a^2
//! ```
//!
//! with `H0 = G = 1`. The linear term removes the mean density, so a uniform sphere with vacuum
//! outside expands with the background exactly and no periodic images are needed.

use std::f64::consts::{PI, TAU};

use glam::DVec3;
use rayon::prelude::*;

use super::{Body, Kind};
use crate::rng::Rng;

/// Planck 2018 parameters.
#[derive(Clone, Copy, Debug)]
pub struct Cosmology {
    pub omega_m: f64,
    pub omega_b: f64,
    pub h: f64,
    pub n_s: f64,
    pub sigma8: f64,
}

pub const PLANCK: Cosmology =
    Cosmology { omega_m: 0.315, omega_b: 0.049, h: 0.674, n_s: 0.965, sigma8: 0.811 };

impl Cosmology {
    /// Expansion rate in units of `H0`, for a flat universe.
    pub fn hubble(&self, a: f64) -> f64 {
        (self.omega_m / a.powi(3) + 1.0 - self.omega_m).sqrt()
    }

    /// `integral dt / a^power` over a range of scale factors.
    fn integral(&self, a0: f64, a1: f64, power: i32) -> f64 {
        // Composite Simpson in ln a, where the integrand is smooth.
        let n = 64;
        let (l0, h) = (a0.ln(), (a1 / a0).ln() / n as f64);
        let f = |i: usize| {
            let a = (l0 + h * i as f64).exp();
            a.powi(-power) / self.hubble(a)
        };
        let inner: f64 = (1..n).map(|i| if i % 2 == 1 { 4.0 } else { 2.0 } * f(i)).sum();
        (f(0) + inner + f(n)) * h / 3.0
    }

    pub fn kick(&self, a0: f64, a1: f64) -> f64 {
        self.integral(a0, a1, 1)
    }

    pub fn drift(&self, a0: f64, a1: f64) -> f64 {
        self.integral(a0, a1, 2)
    }

    /// Cosmic time since the big bang in units of `1 / H0`.
    pub fn age(&self, a: f64) -> f64 {
        let l = 1.0 - self.omega_m;
        2.0 / (3.0 * l.sqrt()) * ((l / self.omega_m).sqrt() * a.powf(1.5)).asinh()
    }

    /// `1 / H0` in Gyr.
    pub fn hubble_time_gyr(&self) -> f64 {
        9.778 / self.h
    }

    /// Scale factor one step after `a`: 2% of a Hubble time early on, capped later so that halo
    /// cores stay resolved.
    pub fn next_scale_factor(&self, a: f64, scale: f64) -> f64 {
        let h = self.hubble(a);
        let dt = scale * (0.02 / h).min(0.003);
        // Midpoint rule for da/dt = a H(a).
        let mid = a * (1.0 + 0.5 * dt * h);
        a + dt * mid * self.hubble(mid)
    }

    /// Linear growth factor, normalised to 1 today.
    pub fn growth(&self, a: f64) -> f64 {
        let unnormalised = |a: f64| {
            let n = 512;
            let sum: f64 = (0..n)
                .map(|i| {
                    let x = a * (i as f64 + 0.5) / n as f64;
                    (x * self.hubble(x)).powi(-3)
                })
                .sum();
            self.hubble(a) * sum * a / n as f64
        };
        unnormalised(a) / unnormalised(1.0)
    }

    /// Eisenstein & Hu (1998) transfer function without acoustic wiggles; `k` in h/Mpc.
    fn transfer(&self, k: f64) -> f64 {
        let (om, ob) = (self.omega_m * self.h * self.h, self.omega_b * self.h * self.h);
        let fb = ob / om;
        let theta2 = (2.7255f64 / 2.7).powi(2);
        let s = 44.5 * (9.83 / om).ln() / (1.0 + 10.0 * ob.powf(0.75)).sqrt();
        let alpha = 1.0 - 0.328 * (431.0 * om).ln() * fb + 0.38 * (22.3 * om).ln() * fb * fb;
        let shape = alpha + (1.0 - alpha) / (1.0 + (0.43 * k * self.h * s).powi(4));
        let q = k * theta2 / (self.omega_m * self.h * shape);
        let l = (2.0 * std::f64::consts::E + 1.8 * q).ln();
        l / (l + (14.2 + 731.0 / (1.0 + 62.5 * q)) * q * q)
    }

    /// Linear power spectrum today in (Mpc/h)^3, normalised to `sigma8`.
    pub fn power_spectrum(&self) -> impl Fn(f64) -> f64 + Sync + use<> {
        let c = *self;
        let shape = move |k: f64| k.powf(c.n_s) * c.transfer(k).powi(2);
        // Variance in 8 Mpc/h spheres, integrated in ln k.
        let (n, l0, l1) = (4000, 1e-4f64.ln(), 1e2f64.ln());
        let h = (l1 - l0) / n as f64;
        let var: f64 = (0..n)
            .map(|i| {
                let k = (l0 + h * (i as f64 + 0.5)).exp();
                let x = 8.0 * k;
                let w = 3.0 * (x.sin() - x * x.cos()) / x.powi(3);
                k.powi(3) * shape(k) * w * w
            })
            .sum::<f64>()
            * h
            / (2.0 * PI * PI);
        let norm = self.sigma8 * self.sigma8 / var;
        move |k| norm * shape(k)
    }
}

type Complex = [f64; 2];

/// In-place radix-2 FFT along contiguous lines of length `m`.
fn fft_lines(data: &mut [Complex], m: usize, sign: f64) {
    let bits = m.trailing_zeros();
    let twiddles: Vec<Complex> = (0..m / 2)
        .map(|k| {
            let (s, c) = (sign * TAU * k as f64 / m as f64).sin_cos();
            [c, s]
        })
        .collect();
    data.par_chunks_exact_mut(m).for_each(|line| {
        for i in 0..m {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                line.swap(i, j);
            }
        }
        let mut half = 1;
        while half < m {
            let stride = m / (2 * half);
            for block in line.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for k in 0..half {
                    let w = twiddles[k * stride];
                    let t = [hi[k][0] * w[0] - hi[k][1] * w[1], hi[k][0] * w[1] + hi[k][1] * w[0]];
                    hi[k] = [lo[k][0] - t[0], lo[k][1] - t[1]];
                    lo[k] = [lo[k][0] + t[0], lo[k][1] + t[1]];
                }
            }
            half *= 2;
        }
    });
}

/// Unnormalised 3-D transform of an `m^3` cube (index `[x][y][z]`).
fn fft3(data: &mut Vec<Complex>, m: usize, sign: f64) {
    for _ in 0..3 {
        fft_lines(data, m, sign);
        // Rotate axes so the next one becomes contiguous; three rotations restore the layout.
        let src = &*data;
        let mut rotated = vec![[0.0; 2]; m * m * m];
        rotated.par_chunks_exact_mut(m * m).enumerate().for_each(|(z, plane)| {
            for x in 0..m {
                for y in 0..m {
                    plane[x * m + y] = src[(x * m + y) * m + z];
                }
            }
        });
        *data = rotated;
    }
}

/// Lagrangian displacement fields at `D = 1` on an `m^3` grid with the given spacing in Mpc/h.
///
/// Returns first- and second-order displacements, to be combined as `D psi1 + 3/7 D^2 psi2`.
fn displacements(cosmo: &Cosmology, m: usize, spacing: f64, seed: u64) -> (Vec<DVec3>, Vec<DVec3>) {
    let cells = m * m * m;
    let side = m as f64 * spacing;
    let wave = |i: usize| TAU / side * if i <= m / 2 { i as f64 } else { i as f64 - m as f64 };
    // Odd derivatives of the Nyquist mode vanish on the grid.
    let odd = |i: usize| if i == m / 2 { 0.0 } else { wave(i) };
    let split = |c: usize| (c / (m * m), c / m % m, c % m);
    let scaled = |z: Complex, f: f64| [z[0] * f, z[1] * f];

    // White noise coloured by the square root of the spectrum, stored as delta_k / k^2.
    let mut delta: Vec<Complex> =
        (0..cells).into_par_iter().map(|c| [Rng::new(seed, c as u64).normal(), 0.0]).collect();
    fft3(&mut delta, m, -1.0);
    let power = cosmo.power_spectrum();
    delta.par_iter_mut().enumerate().for_each(|(c, d)| {
        let (x, y, z) = split(c);
        let k2 = wave(x).powi(2) + wave(y).powi(2) + wave(z).powi(2);
        let amp =
            if c == 0 { 0.0 } else { (cells as f64 * power(k2.sqrt()) / side.powi(3)).sqrt() / k2 };
        *d = scaled(*d, amp);
    });

    // Two real fields per complex transform: `f + i g`.
    let pair = |f: &(dyn Fn(usize) -> Complex + Sync), g: &(dyn Fn(usize) -> Complex + Sync)| {
        let mut out: Vec<Complex> = (0..cells)
            .into_par_iter()
            .map(|c| {
                let (a, b) = (f(c), g(c));
                [(a[0] - b[1]) / cells as f64, (a[1] + b[0]) / cells as f64]
            })
            .collect();
        fft3(&mut out, m, 1.0);
        out
    };
    // Displacement component: i k delta_k / k^2.
    let gradient = |field: &Vec<Complex>, axis: usize, c: usize| -> Complex {
        let (x, y, z) = split(c);
        let k = odd([x, y, z][axis]);
        [-field[c][1] * k, field[c][0] * k]
    };
    let displacement = |field: &Vec<Complex>| -> Vec<DVec3> {
        let xy = pair(&|c| gradient(field, 0, c), &|c| gradient(field, 1, c));
        let z = pair(&|c| gradient(field, 2, c), &|_| [0.0; 2]);
        xy.par_iter().zip(&z).map(|(a, b)| DVec3::new(a[0], a[1], b[0])).collect()
    };
    let first = displacement(&delta);

    // Second-order source: sum over i > j of phi_ii phi_jj - phi_ij^2.
    let shear = |i: usize, j: usize| {
        let (delta, split, wave, odd) = (&delta, &split, &wave, &odd);
        move |c: usize| -> Complex {
            let (x, y, z) = split(c);
            let n = [x, y, z];
            let f = if i == j { wave(n[i]).powi(2) } else { odd(n[i]) * odd(n[j]) };
            scaled(delta[c], f)
        }
    };
    let a = pair(&shear(0, 0), &shear(1, 1));
    let b = pair(&shear(2, 2), &shear(0, 1));
    let c = pair(&shear(0, 2), &shear(1, 2));
    let mut source: Vec<Complex> = (0..cells)
        .into_par_iter()
        .map(|i| {
            let ([xx, yy], [zz, xy], [xz, yz]) = (a[i], b[i], c[i]);
            [xx * yy + xx * zz + yy * zz - xy * xy - xz * xz - yz * yz, 0.0]
        })
        .collect();
    fft3(&mut source, m, -1.0);
    source.par_iter_mut().enumerate().for_each(|(c, s)| {
        let (x, y, z) = split(c);
        let k2 = wave(x).powi(2) + wave(y).powi(2) + wave(z).powi(2);
        *s = if c == 0 { [0.0; 2] } else { scaled(*s, 1.0 / k2) };
    });
    let second = displacement(&source);
    (first, second)
}

/// Radius of the simulated sphere in code units.
pub const RADIUS: f64 = 10.0;

/// A sphere of `radius` Mpc/h (comoving) at scale factor `a`, as `n` equal-mass bodies whose
/// velocities are canonical momenta. Also returns the mean interparticle spacing in code units.
pub fn sphere(cosmo: &Cosmology, n: usize, radius: f64, a: f64, seed: u64) -> (Vec<Body>, f64) {
    // Grid spacing that puts exactly n nodes inside the sphere.
    let nodes = (3.0 * n as f64 / (4.0 * PI)).cbrt();
    let spacing = radius / nodes;
    let m = ((2.0 * nodes + 2.0) as usize).next_power_of_two();
    let (psi1, psi2) = displacements(cosmo, m, spacing, seed);

    // The n grid nodes closest to the centre.
    let mid = m as i64 / 2;
    let distance2 = |c: usize| {
        let (x, y, z) = ((c / (m * m)) as i64, (c / m % m) as i64, (c % m) as i64);
        (x - mid).pow(2) + (y - mid).pow(2) + (z - mid).pow(2)
    };
    let mut nodes: Vec<(i64, u32)> =
        (0..m * m * m).into_par_iter().map(|c| (distance2(c), c as u32)).collect();
    nodes.par_sort_unstable();
    nodes.truncate(n);

    let to_code = RADIUS / radius;
    let d1 = cosmo.growth(a);
    let d2 = 3.0 / 7.0 * d1 * d1;
    let h = cosmo.hubble(a);
    let omega = cosmo.omega_m / a.powi(3) / (h * h);
    let (f1, f2) = (omega.powf(5.0 / 9.0), 2.0 * omega.powf(6.0 / 11.0));
    let mass = 0.5 * cosmo.omega_m * RADIUS.powi(3) / n as f64;
    let bodies = nodes
        .par_iter()
        .map(|&(_, c)| {
            let c = c as usize;
            let q = DVec3::new(
                ((c / (m * m)) as i64 - mid) as f64,
                ((c / m % m) as i64 - mid) as f64,
                ((c % m) as i64 - mid) as f64,
            ) * spacing;
            let (p1, p2) = (psi1[c] * d1, psi2[c] * d2);
            Body {
                pos: (q + p1 + p2) * to_code,
                vel: (p1 * f1 + p2 * f2) * (a * a * h * to_code),
                mass,
                kind: Kind::Matter,
                origin: 0,
                shade: 0.5,
            }
        })
        .collect();
    (bodies, spacing * to_code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_round_trip_and_plane_wave() {
        let m = 16;
        let mut f: Vec<Complex> = (0..m * m * m)
            .map(|c| [(TAU * 3.0 * (c / m % m) as f64 / m as f64).cos(), 0.0])
            .collect();
        let original = f.clone();
        fft3(&mut f, m, -1.0);
        // cos(3 k y) puts half the power at (0, 3, 0) and half at (0, m - 3, 0).
        let n = (m * m * m) as f64;
        assert!((f[3 * m][0] - n / 2.0).abs() < 1e-9 && (f[(m - 3) * m][0] - n / 2.0).abs() < 1e-9);
        fft3(&mut f, m, 1.0);
        for (a, b) in f.iter().zip(&original) {
            assert!((a[0] / n - b[0]).abs() < 1e-12);
        }
    }

    #[test]
    fn background_quantities() {
        let c = PLANCK;
        // Age of a flat LambdaCDM universe: 0.951 / H0 = 13.8 Gyr for Planck parameters.
        assert!((c.age(1.0) * c.hubble_time_gyr() - 13.8).abs() < 0.05);
        // Growth follows the scale factor during matter domination.
        assert!((c.growth(0.02) / c.growth(0.01) - 2.0).abs() < 0.01);
        assert!((c.integral(1e-4, 1.0, 0) - c.age(1.0) + c.age(1e-4)).abs() < 1e-4);
    }

    /// The realised displacement variance must match linear theory on the grid's modes.
    #[test]
    fn displacement_amplitude_matches_linear_theory() {
        let (m, spacing) = (64, 2.0);
        let (psi, _) = displacements(&PLANCK, m, spacing, 1);
        let measured = psi.iter().map(|p| p.length_squared()).sum::<f64>() / psi.len() as f64;
        let power = PLANCK.power_spectrum();
        let dk = TAU / (m as f64 * spacing);
        let half = m as i64 / 2;
        let mut expected = 0.0;
        for x in -half..half {
            for y in -half..half {
                for z in -half..half {
                    let k2 = (x * x + y * y + z * z) as f64 * dk * dk;
                    if k2 > 0.0 {
                        expected += power(k2.sqrt()) / k2 * (dk / TAU).powi(3);
                    }
                }
            }
        }
        // A few large modes dominate, so allow for sample variance.
        assert!((measured / expected - 1.0).abs() < 0.35, "{measured} vs {expected}");
    }
}
