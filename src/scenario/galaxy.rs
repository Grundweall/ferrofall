//! Disk galaxies: a live halo and bulge in Eddington equilibrium around an exponential disk.

use std::f64::consts::TAU;

use glam::{DQuat, DVec3};
use rayon::prelude::*;

use super::equilibrium::{Hernquist, Isotropic, Potential};
use super::{Body, Kind};
use crate::rng::Rng;

/// Structural parameters in units of the disk's mass and scale length, with G = 1.
#[derive(Clone, Copy, Debug)]
pub struct Galaxy {
    pub disk_mass: f64,
    pub disk_scale: f64,
    /// `rho ~ sech^2(z / height)`.
    pub disk_height: f64,
    /// Toomre's stability parameter at 2.4 scale lengths, near its minimum.
    pub toomre_q: f64,
    pub halo: Hernquist,
    pub bulge: Hernquist,
    /// Fractions of the particles given to the disk and bulge; the halo takes the rest.
    pub disk_share: f64,
    pub bulge_share: f64,
}

const HALO_CUT: f64 = 12.0;
const BULGE_CUT: f64 = 15.0;
const DISK_CUT: f64 = 9.0;

impl Galaxy {
    /// Milky-Way-like: circular speed peaks near 0.9 (about 235 km/s) and stays flat.
    pub fn milky_way() -> Self {
        Self {
            disk_mass: 1.0,
            disk_scale: 1.0,
            disk_height: 0.12,
            toomre_q: 1.2,
            halo: Hernquist { mass: 8.0, scale: 5.0 },
            bulge: Hernquist { mass: 0.25, scale: 0.2 },
            disk_share: 0.45,
            bulge_share: 0.08,
        }
    }

    /// Homologous copy: mass scaled by `m` at fixed surface density.
    pub fn scaled(self, m: f64) -> Self {
        let l = m.sqrt();
        let s = |h: Hernquist| Hernquist { mass: h.mass * m, scale: h.scale * l };
        Self {
            disk_mass: self.disk_mass * m,
            disk_scale: self.disk_scale * l,
            disk_height: self.disk_height * l,
            halo: s(self.halo),
            bulge: s(self.bulge),
            ..self
        }
    }

    /// Mass of all particles. Halo and bulge are cut off, so this is less than their full mass.
    pub fn total_mass(&self) -> f64 {
        self.disk_mass + self.halo.mass_within(HALO_CUT) + self.bulge.mass_within(BULGE_CUT)
    }

    fn surface_density(&self, r: f64) -> f64 {
        self.disk_mass / (TAU * self.disk_scale.powi(2)) * (-r / self.disk_scale).exp()
    }

    fn disk_enclosed(&self, r: f64) -> f64 {
        let x = r / self.disk_scale;
        self.disk_mass * (1.0 - (1.0 + x) * (-x).exp())
    }

    /// Samples `n` bodies at rest at the origin with the disk spinning about `spin`.
    pub fn sample(&self, n: usize, eps: f64, seed: u64, index: u32, spin: DQuat) -> Vec<Body> {
        let spheres = |r: f64| {
            self.halo.enclosed(r.min(HALO_CUT * self.halo.scale))
                + self.bulge.enclosed(r.min(BULGE_CUT * self.bulge.scale))
        };
        let field = DiskField::new(self, &Potential::new(spheres, eps), eps);
        let all = Potential::new(|r| spheres(r) + self.disk_enclosed(r), eps);
        let halo_df = Isotropic::new(&self.halo, &all);
        let bulge_df = Isotropic::new(&self.bulge, &all);

        let n_disk = (n as f64 * self.disk_share) as usize;
        let n_bulge = (n as f64 * self.bulge_share) as usize;
        let n_halo = n - n_disk - n_bulge;

        // Radial dispersion follows the disk: sigma_R^2 ~ exp(-R / R_d), normalised through Q.
        let r_ref = 2.4 * self.disk_scale;
        let sigma_ref =
            self.toomre_q * 3.36 * self.surface_density(r_ref) / field.kappa2(r_ref).sqrt();
        let sigma_r2 = |r: f64| sigma_ref * sigma_ref * ((r_ref - r) / self.disk_scale).exp();

        let mut bodies: Vec<Body> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut rng = Rng::new(seed, i as u64);
                if i < n_disk {
                    let r = self.disk_scale * sample_disk_radius(&mut rng);
                    let (sin, cos) = (TAU * rng.uniform()).sin_cos();
                    let z = self.disk_height * (2.0 * rng.uniform() - 1.0).atanh();

                    let vc2 = field.circular_speed2(r);
                    let shape = field.kappa2(r) * r * r / (4.0 * vc2);
                    // Near the centre the epicyclic approximation breaks down; cap the dispersion.
                    let s2 = sigma_r2(r).min(0.35 * vc2);
                    let drift = vc2 + s2 * (1.0 - shape - 2.0 * r / self.disk_scale);
                    let vr = s2.sqrt() * rng.normal();
                    let vphi = drift.max(0.0).sqrt() + (s2 * shape).sqrt() * rng.normal();
                    let vz = field.vertical_dispersion2(r).sqrt() * rng.normal();
                    Body {
                        pos: spin * DVec3::new(r * cos, r * sin, z),
                        vel: spin * DVec3::new(vr * cos - vphi * sin, vr * sin + vphi * cos, vz),
                        mass: self.disk_mass / n_disk as f64,
                        kind: Kind::Disk,
                        origin: index,
                        shade: (0.18 * r / self.disk_scale + 0.12 * rng.normal()).clamp(0.0, 1.0),
                    }
                } else {
                    let (profile, df, cut, count, kind) = if i < n_disk + n_bulge {
                        (&self.bulge, &bulge_df, BULGE_CUT, n_bulge, Kind::Bulge)
                    } else {
                        (&self.halo, &halo_df, HALO_CUT, n_halo, Kind::Halo)
                    };
                    let r = profile.sample_radius(&mut rng, cut);
                    Body {
                        pos: rng.direction() * r,
                        vel: df.sample_velocity(r, &mut rng),
                        mass: profile.mass_within(cut) / count as f64,
                        kind,
                        origin: index,
                        shade: rng.uniform(),
                    }
                }
            })
            .collect();
        super::to_rest_frame(&mut bodies);
        bodies
    }
}

/// Gravity near the plane of a galaxy with an exponential disk, for setting up its motions.
///
/// The thickness of the disk and the softening both weaken its pull. Leaving that out would make
/// the inner disk spin too fast and spread out at once.
struct DiskField {
    scale: f64,
    /// Every `STEP` scale lengths, averaged over the thickness of the disk.
    table: Vec<Pull>,
}

/// Gravity at some radius, first of the disk, then of halo and bulge.
#[derive(Clone, Copy)]
struct Pull {
    /// Squared angular speeds that balance it.
    omega2: [f64; 2],
    /// `<z dPhi/dz>` due to halo and bulge, and a function that gives the same for the disk.
    lift: [f64; 2],
}

impl DiskField {
    const STEP: f64 = 0.05;

    fn new(galaxy: &Galaxy, spheres: &Potential, eps: f64) -> Self {
        // Heights and how many bodies are there.
        let layers: Vec<(f64, f64)> = (-16..=16)
            .map(|i| f64::from(i) * 0.25)
            .map(|z: f64| (z * galaxy.disk_height, 0.125 / z.cosh().powi(2)))
            .collect();
        // The same for pairs: squared separation, separation with softening, and share.
        let pair =
            |(a, p): (f64, f64), (b, q): (f64, f64)| ((a - b).powi(2), (a - b).hypot(eps), p * q);
        let pairs: Vec<(f64, f64, f64)> =
            layers.iter().flat_map(|&a| layers.iter().map(move |&b| pair(a, b))).collect();

        // Superposition of Bessel modes (Toomre 1963). At distance d from the plane a mode of
        // wavenumber k is weaker by exp(-k d), and softening works like extra distance.
        // Integrated over u = k R_d by Simpson's rule.
        let (modes, du) = (1000, 0.05);
        let weights: Vec<(f64, [f64; 2])> = (0..=modes)
            .into_par_iter()
            .map(|i| {
                let u = f64::from(i) * du;
                let simpson = [2.0, 4.0][i as usize % 2] / if i % modes == 0 { 2.0 } else { 1.0 };
                let weight = simpson * du / 3.0 * u * (1.0 + u * u).powf(-1.5);
                let (mut along, mut across) = (0.0, 0.0);
                for (d2, d, p) in &pairs {
                    let weaker = p * (-u / galaxy.disk_scale * d).exp();
                    along += weaker;
                    across += weaker * d2 / d;
                }
                (u, [weight * u * along, weight * across])
            })
            .collect();
        let units = [
            galaxy.disk_mass / galaxy.disk_scale.powi(3),
            0.5 * galaxy.disk_mass / galaxy.disk_scale.powi(2),
        ];
        let table = (0..=(DISK_CUT / Self::STEP) as usize + 2)
            .into_par_iter()
            .map(|j| {
                let x = j as f64 * Self::STEP;
                let mut pull = Pull { omega2: [0.0; 2], lift: [0.0; 2] };
                for (u, w) in &weights {
                    let mode = bessel_j1_ratio(u * x);
                    pull.omega2[0] += w[0] * mode * units[0];
                    pull.lift[1] += w[1] * mode * units[1];
                }
                for (z, p) in &layers {
                    let r = z.hypot(x * galaxy.disk_scale).max(1e-6);
                    let omega2 = p * spheres.pull(r) / r;
                    pull.omega2[1] += omega2;
                    pull.lift[0] += omega2 * z * z;
                }
                pull
            })
            .collect();
        Self { scale: galaxy.disk_scale, table }
    }

    /// Interpolates a column of the table.
    fn look_up(&self, r: f64, column: impl Fn(&Pull) -> f64) -> f64 {
        let x = r / self.scale / Self::STEP;
        let i = (x as usize).min(self.table.len() - 2);
        let (a, b) = (column(&self.table[i]), column(&self.table[i + 1]));
        a + (b - a) * (x - i as f64).min(1.0)
    }

    /// Squared angular speed of a circular orbit.
    fn angular_speed2(&self, r: f64) -> f64 {
        self.look_up(r, |p| p.omega2[0] + p.omega2[1])
    }

    fn circular_speed2(&self, r: f64) -> f64 {
        self.angular_speed2(r) * r * r
    }

    /// Distance over which to take differences at `r`.
    fn reach(&self, r: f64) -> f64 {
        (Self::STEP * self.scale).min(0.5 * r)
    }

    /// Squared epicyclic frequency.
    fn kappa2(&self, r: f64) -> f64 {
        let h = self.reach(r);
        let slope = (self.angular_speed2(r + h) - self.angular_speed2(r - h)) / (2.0 * h);
        4.0 * self.angular_speed2(r) + r * slope
    }

    /// Mean square vertical velocity that keeps the thickness, from the virial theorem
    /// `<v_z^2> = <z dPhi/dz>`. Far out the halo's pull matters more than the disk's own.
    fn vertical_dispersion2(&self, r: f64) -> f64 {
        let h = self.reach(r);
        let disk = |r| self.look_up(r, |p| p.lift[1]);
        let slope = (disk(r + h) - disk(r - h)) / (2.0 * h);
        self.look_up(r, |p| p.lift[0]) + 2.0 * disk(r) + r * slope
    }
}

/// Inverts the exponential disk's cumulative mass by Newton's method, in scale lengths.
fn sample_disk_radius(rng: &mut Rng) -> f64 {
    let cdf = |x: f64| 1.0 - (1.0 + x) * (-x).exp();
    let u = rng.uniform() * cdf(DISK_CUT);
    let mut x = 1.0f64;
    for _ in 0..32 {
        let step = (cdf(x) - u) / (x * (-x).exp()).max(1e-12);
        x = (x - step.clamp(-1.0, 1.0)).clamp(1e-4, DISK_CUT);
        if step.abs() < 1e-10 {
            break;
        }
    }
    x
}

/// Relative positions and velocities of two bodies on a Kepler orbit, in the x-y plane with
/// angular momentum along +z, approaching pericentre and currently `separation` apart.
pub fn kepler_approach(mass: f64, pericentre: f64, ecc: f64, separation: f64) -> (DVec3, DVec3) {
    let p = pericentre * (1.0 + ecc);
    let cos = ((p / separation - 1.0) / ecc).clamp(-1.0, 1.0);
    let sin = -(1.0 - cos * cos).sqrt();
    let k = (mass / p).sqrt();
    (separation * DVec3::new(cos, sin, 0.0), k * DVec3::new(-sin, ecc + cos, 0.0))
}

fn poly(x: f64, c: &[f64]) -> f64 {
    c.iter().rev().fold(0.0, |s, c| s * x + c)
}

/// `J_1(x) / x`, from Abramowitz & Stegun 9.4.4 and 9.4.6 (error below 1e-7).
fn bessel_j1_ratio(x: f64) -> f64 {
    if x < 3.0 {
        let t = (x / 3.0).powi(2);
        poly(t, &[0.5, -0.56249985, 0.21093573, -0.03954289, 0.00443319, -0.00031761, 0.00001109])
    } else {
        let t = 3.0 / x;
        let size =
            [0.79788456, 0.00000156, 0.01659667, 0.00017105, -0.00249511, 0.00113653, -0.00020033];
        let phase =
            [-2.35619449, 0.12499612, 0.00005650, -0.00637879, 0.00074348, 0.00079824, -0.00029166];
        poly(t, &size) * (x + poly(t, &phase)).cos() / x.powf(1.5)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn bare_disk() -> Galaxy {
        let mut g = Galaxy::milky_way();
        g.halo.mass = 0.0;
        g.bulge.mass = 0.0;
        g
    }

    #[test]
    fn thin_disk_has_freemans_rotation_curve() {
        // An isolated exponential disk peaks at R = 2.15 R_d with v^2 = 0.387 G M / R_d.
        let thin = Galaxy { disk_height: 1e-6, ..bare_disk() };
        let field = DiskField::new(&thin, &Potential::new(|_| 0.0, 0.0), 1e-6);
        let peak = (1..600)
            .map(|i| i as f64 * 0.01)
            .max_by(|a, b| field.circular_speed2(*a).total_cmp(&field.circular_speed2(*b)))
            .unwrap();
        assert!((peak - 2.15).abs() < 0.06, "{peak}");
        assert!((field.circular_speed2(peak) - 0.387).abs() < 0.002);
    }

    #[test]
    fn thick_disk_field_matches_its_particles() {
        let eps = 0.06;
        let g = Galaxy { disk_share: 1.0, bulge_share: 0.0, ..bare_disk() };
        let field = DiskField::new(&g, &Potential::new(|_| 0.0, eps), eps);
        let bodies = g.sample(200_000, eps, 3, 0, DQuat::IDENTITY);
        let pos: Vec<[f32; 4]> = bodies
            .iter()
            .map(|b| [b.pos.x as f32, b.pos.y as f32, b.pos.z as f32, b.mass as f32])
            .collect();
        for (low, high) in [(0.3, 0.5), (0.9, 1.1), (1.9, 2.2), (3.5, 4.5)] {
            let ring = |b: &Body| (low..high).contains(&b.pos.truncate().length());
            let targets: Vec<usize> =
                (0..bodies.len()).filter(|&i| ring(&bodies[i])).take(1500).collect();
            let forces = crate::direct::forces(&pos, &targets, eps);
            let (mut inward, mut spin, mut lift, mut support, mut z2) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (&i, a) in targets.iter().zip(&forces) {
                let (x, r) = (bodies[i].pos, bodies[i].pos.truncate().length());
                inward -= (a[0] * x.x + a[1] * x.y) / r;
                spin += field.angular_speed2(r) * r;
                lift -= a[2] * x.z;
                support += field.vertical_dispersion2(r);
                z2 += x.z * x.z;
            }
            // How thick the disk happens to be among so few bodies must not matter.
            lift *= PI * PI / 12.0 * g.disk_height.powi(2) * targets.len() as f64 / z2;
            assert!((inward / spin - 1.0).abs() < 0.03, "R {low}: {inward} rather than {spin}");
            assert!((lift / support - 1.0).abs() < 0.03, "R {low}: {lift} rather than {support}");
        }
    }

    #[test]
    fn parabolic_orbit_has_zero_energy() {
        let (x, v) = kepler_approach(3.0, 1.5, 1.0, 20.0);
        assert!((x.length() - 20.0).abs() < 1e-9);
        assert!((0.5 * v.length_squared() - 3.0 / 20.0).abs() < 1e-9);
        assert!(x.dot(v) < 0.0, "must be approaching");
        // Angular momentum fixes the pericentre: h^2 = 2 G M r_p.
        assert!((x.cross(v).z.powi(2) - 2.0 * 3.0 * 1.5).abs() < 1e-9);
    }
}
