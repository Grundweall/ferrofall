//! Self-consistent equilibria for spherical components.
//!
//! Velocities are drawn from the isotropic distribution function `f(E)` that supports a density
//! profile in the *total* potential of the galaxy, obtained by numerical Eddington inversion.
//! Unlike the common Gaussian (Jeans) approximation this has the right high-velocity tail and
//! never produces unbound particles, so haloes and bulges do not ring when the run starts.

use std::f64::consts::PI;

use glam::DVec3;
use rayon::prelude::*;

use crate::rng::Rng;

const GRID: usize = 1536;
const LN_MIN: f64 = -11.5; // 1e-5
const LN_MAX: f64 = 9.2; // 1e4

/// Hernquist (1990) sphere: `rho = M a / (2 pi r (r + a)^3)`.
#[derive(Clone, Copy, Debug)]
pub struct Hernquist {
    pub mass: f64,
    pub scale: f64,
}

impl Hernquist {
    pub fn density(&self, r: f64) -> f64 {
        self.mass * self.scale / (2.0 * PI * r * (r + self.scale).powi(3))
    }

    fn density_slope(&self, r: f64) -> f64 {
        -self.density(r) * (1.0 / r + 3.0 / (r + self.scale))
    }

    pub fn enclosed(&self, r: f64) -> f64 {
        self.mass * (r / (r + self.scale)).powi(2)
    }

    /// Mass inside `cut` scale lengths.
    pub fn mass_within(&self, cut: f64) -> f64 {
        self.enclosed(cut * self.scale)
    }

    /// Radius enclosing a uniformly drawn mass fraction, truncated at `cut` scale lengths.
    pub fn sample_radius(&self, rng: &mut Rng, cut: f64) -> f64 {
        let edge = cut / (cut + 1.0);
        let q = rng.uniform().sqrt() * edge;
        self.scale * q / (1.0 - q)
    }
}

/// Softened potential of a spherical mass distribution, tabulated on a logarithmic grid.
pub struct Potential {
    /// Relative potential `Psi(r) = -Phi(r) > 0`.
    psi: Vec<f64>,
    /// Inward acceleration.
    pull: Vec<f64>,
}

fn grid_radius(i: usize) -> f64 {
    (LN_MIN + (LN_MAX - LN_MIN) * i as f64 / (GRID - 1) as f64).exp()
}

/// Position of `r` on the grid: a cell and how far into it.
fn locate(r: f64) -> (usize, f64) {
    let x = (r.ln() - LN_MIN) / (LN_MAX - LN_MIN) * (GRID - 1) as f64;
    let x = x.clamp(0.0, (GRID - 1) as f64 - 1e-9);
    (x as usize, x.fract())
}

impl Potential {
    /// Adds up the Plummer-softened fields of thin shells for the mass profile `enclosed(r)`.
    pub fn new(enclosed: impl Fn(f64) -> f64, eps: f64) -> Self {
        let mass: Vec<f64> = (0..GRID).map(|i| enclosed(grid_radius(i))).collect();
        let mut shells = vec![(0.5 * grid_radius(0), mass[0])];
        for i in 1..GRID {
            let middle = (grid_radius(i - 1) * grid_radius(i)).sqrt();
            shells.push((middle, mass[i] - mass[i - 1]));
        }
        let (psi, pull) = (0..GRID)
            .into_par_iter()
            .map(|i| {
                let r = grid_radius(i);
                shells.iter().fold((0.0, 0.0), |(psi, pull), &(s, m)| {
                    // Softened distances to the far and the near side of the shell.
                    let (far, near) = ((r + s).hypot(eps), (r - s).hypot(eps));
                    let sum = far + near;
                    let slope = (r + s) / far + (r - s) / near;
                    (psi + 2.0 * m / sum, pull + 2.0 * m * slope / (sum * sum))
                })
            })
            .unzip();
        Self { psi, pull }
    }

    pub fn pull(&self, r: f64) -> f64 {
        let (i, t) = locate(r);
        self.pull[i] + (self.pull[i + 1] - self.pull[i]) * t
    }
}

/// Speeds of the isotropic distribution function that supports one component inside a given
/// potential.
pub struct Isotropic {
    /// `speeds[radius][k]`: the speed that a fraction `sin^2(pi k / 2 QUANTILES)` stays below.
    /// Radii are every `COARSE`-th of the grid.
    speeds: Vec<[f64; QUANTILES + 1]>,
}

const QUANTILES: usize = 128;
const COARSE: usize = 4;

impl Isotropic {
    pub fn new(profile: &Hernquist, pot: &Potential) -> Self {
        let f = distribution(profile, pot);
        let speeds = (0..GRID / COARSE)
            .into_par_iter()
            .map(|i| {
                let here = i * COARSE;
                // Cumulative distribution of v^2 f(E), one node per grid radius where a particle
                // of that energy would come to rest.
                let mut nodes = vec![(0.0, 0.0)];
                let mut last = (0.0, 0.0);
                for j in here + 1..GRID {
                    let v = (2.0 * (pot.psi[here] - pot.psi[j])).sqrt();
                    let weight = v * v * f[j];
                    let sum = nodes[nodes.len() - 1].1 + 0.5 * (weight + last.1) * (v - last.0);
                    nodes.push((v, sum));
                    last = (v, weight);
                }
                let total = nodes[nodes.len() - 1].1;
                std::array::from_fn(|k| {
                    let share = (0.5 * PI * k as f64 / QUANTILES as f64).sin().powi(2) * total;
                    let j = nodes.partition_point(|n| n.1 < share).clamp(1, nodes.len() - 1);
                    let (a, b) = (nodes[j - 1], nodes[j]);
                    let t = if b.1 > a.1 { (share - a.1) / (b.1 - a.1) } else { 0.0 };
                    a.0 + (b.0 - a.0) * t.clamp(0.0, 1.0)
                })
            })
            .collect();
        Self { speeds }
    }

    /// Draws a velocity for a particle at radius `r`.
    pub fn sample_velocity(&self, r: f64, rng: &mut Rng) -> DVec3 {
        let (i, t) = locate(r);
        let i = (i as f64 + t) / COARSE as f64;
        let (row, along) = ((i as usize).min(self.speeds.len() - 2), i.fract());
        let k = rng.uniform().sqrt().asin() * (2.0 / PI) * QUANTILES as f64;
        let (column, across) = ((k as usize).min(QUANTILES - 1), k.fract());
        let speed = |row: usize| {
            let table = &self.speeds[row];
            table[column] + (table[column + 1] - table[column]) * across
        };
        rng.direction() * (speed(row) + (speed(row + 1) - speed(row)) * along)
    }
}

/// Eddington's formula at the energies `Psi(r)` of the grid radii, which resolves the most
/// tightly bound particles as well as the rest.
fn distribution(profile: &Hernquist, pot: &Potential) -> Vec<f64> {
    // rho as a function of Psi: first and second derivatives through the chain rule.
    let slope: Vec<f64> =
        (0..GRID).map(|i| -profile.density_slope(grid_radius(i)) / pot.pull[i]).collect();
    let curve: Vec<f64> = (0..GRID)
        .map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(GRID - 1));
            let dr = grid_radius(b) - grid_radius(a);
            -(slope[b] - slope[a]) / dr / pot.pull[i]
        })
        .collect();
    (0..GRID)
        .into_par_iter()
        .map(|i| {
            let root = |j: usize| (pot.psi[i] - pot.psi[j]).max(0.0).sqrt();
            // Exact integrals of (E - Psi)^(-1/2) over the cells remove the singularity.
            let sum: f64 =
                (i..GRID - 1).map(|j| (curve[j] + curve[j + 1]) * (root(j + 1) - root(j))).sum();
            (sum / (8.0f64.sqrt() * PI * PI)).max(0.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Hernquist sphere has a closed-form f(E); the inversion must reproduce it.
    #[test]
    fn matches_analytic_hernquist_df() {
        let p = Hernquist { mass: 1.0, scale: 1.0 };
        let pot = Potential::new(|r| p.enclosed(r), 0.0);
        let f = distribution(&p, &pot);
        for e in [0.05f64, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95] {
            let i = pot.psi.partition_point(|&psi| psi > e);
            let q = pot.psi[i].sqrt();
            let exact = (3.0 * q.asin()
                + q * (1.0 - q * q).sqrt()
                    * (1.0 - 2.0 * q * q)
                    * (8.0 * q.powi(4) - 8.0 * q * q - 3.0))
                / (8.0 * 2.0f64.sqrt() * PI.powi(3) * (1.0 - q * q).powf(2.5));
            assert!((f[i] / exact - 1.0).abs() < 0.01, "E={e}: {} vs {exact}", f[i]);
        }
    }

    /// Mean square speeds must satisfy the Jeans equation, also deep inside the softening length.
    #[test]
    fn velocities_support_the_profile() {
        let p = Hernquist { mass: 1.0, scale: 1.0 };
        let pot = Potential::new(|r| p.enclosed(r), 0.2);
        let df = Isotropic::new(&p, &pot);
        let mut rng = Rng::new(5, 0);
        for r in [0.03, 0.2, 1.0, 5.0] {
            // sigma^2 = (1 / rho) * integral of rho * pull from r to infinity
            let (steps, dx) = (20_000, 12.0 / 20_000.0);
            let pressure: f64 = (0..steps)
                .map(|i| r * ((f64::from(i) + 0.5) * dx).exp())
                .map(|s| p.density(s) * pot.pull(s) * s * dx)
                .sum();
            let expected = 3.0 * pressure / p.density(r);
            let n = 40_000;
            let sum: f64 = (0..n).map(|_| df.sample_velocity(r, &mut rng).length_squared()).sum();
            let got = sum / f64::from(n);
            assert!((got / expected - 1.0).abs() < 0.02, "r = {r}: {got} vs {expected}");
        }
    }
}
