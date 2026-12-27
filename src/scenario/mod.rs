//! Initial conditions. Everything here runs once on the CPU, in f64.

pub mod cosmology;
pub mod equilibrium;
pub mod file;
pub mod galaxy;

use anyhow::Result;
use glam::{DQuat, DVec3};
use rayon::prelude::*;

use crate::hilbert::Grid;
use crate::render::Look;
use crate::rng::Rng;
use crate::solver::{DEFAULT_TOLERANCE, GROUP, Masses};
use cosmology::{Cosmology, PLANCK};
use file::Source;
use galaxy::{Galaxy, kepler_approach};

/// What a body represents; selects its colour and visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    /// Dark matter around a galaxy.
    Halo = 0,
    Disk = 1,
    Bulge = 2,
    /// Anything without a population of its own.
    Matter = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pos: DVec3,
    pub vel: DVec3,
    pub mass: f64,
    pub kind: Kind,
    /// Which galaxy the body started in.
    pub origin: u32,
    /// Free 0..1 parameter for colouring: stellar age, clump index, ...
    pub shade: f64,
}

impl Body {
    /// Packs everything the renderer wants to know into 24 bits, which an f32 holds exactly:
    /// kind, origin, shade, and the logarithm of the distance to neighbouring bodies.
    fn tag(&self, spacing: f64) -> f32 {
        let shade = (self.shade.clamp(0.0, 1.0) * 255.0) as u32;
        let log = ((spacing.log2() + 16.0) * 64.0).round().clamp(0.0, 2047.0) as u32;
        (self.kind as u32 | (self.origin & 7) << 2 | shade << 5 | log << TAG_SPACING_SHIFT) as f32
    }
}

pub const TAG_SPACING_SHIFT: u32 = 13;
/// Mean distance between bodies over the bounding radius of a tree group holding 32 of them.
pub const SPACING_PER_RADIUS: f64 = 0.32;

/// How code units translate for display.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Units {
    /// 1 length = 3.5 kpc, 1 mass = 5.6e10 Msun, hence 1 time = 13.1 Myr and 1 speed = 262 km/s.
    Galactic,
    /// Comoving megaparsecs per length unit; the time variable is the scale factor.
    Comoving(f64),
    /// N-body units, G = 1.
    Dimensionless,
    /// Whatever a file uses, given the size of a length and a time unit in it.
    File { length: f64, time: f64 },
}

/// Comoving radius of the cosmological sphere, in Mpc/h.
const SPHERE_RADIUS: f64 = 40.0;
const KPC_PER_LENGTH: f64 = 3.5;
pub const MYR_PER_TIME: f64 = 13.05;

impl Units {
    /// Physical size of one length unit.
    pub fn length(self) -> (f64, &'static str) {
        match self {
            Self::Galactic => (KPC_PER_LENGTH, "kpc"),
            Self::Comoving(mpc) => (mpc, "cMpc"),
            Self::Dimensionless => (1.0, ""),
            Self::File { length, .. } => (length, ""),
        }
    }

    /// A headline and a footnote for the time `t`.
    pub fn time(self, t: f64, cosmology: Option<&Cosmology>) -> (String, String) {
        match (self, cosmology) {
            (Self::Galactic, _) => {
                let myr = t * MYR_PER_TIME;
                let headline = if myr < 1000.0 {
                    format!("{myr:.0} Myr")
                } else {
                    format!("{:.2} Gyr", myr / 1e3)
                };
                (headline, format!("t = {t:.2}"))
            }
            (Self::Comoving(_), Some(c)) => {
                let gyr = c.age(t) * c.hubble_time_gyr();
                // Adding zero turns -0.00 into 0.00.
                let z = ((1.0 / t - 1.0) * 100.0).round() / 100.0 + 0.0;
                let z = format!("{z:.2}").replace('-', "\u{2212}");
                (format!("z = {z}"), format!("{gyr:.2} Gyr after the Big Bang"))
            }
            (Self::File { time, .. }, _) => {
                (format!("t = {}", short(t * time)), "in the units of the file".into())
            }
            _ => (format!("t = {t:.2}"), "N-body units, G = 1".into()),
        }
    }
}

/// A number of any size, in few characters.
pub fn short(x: f64) -> String {
    match x.abs() {
        0.0 => "0".into(),
        a if !(1e-3..1e6).contains(&a) => format!("{x:.2e}"),
        a if a < 0.1 => format!("{x:.4}"),
        a if a < 1e3 => format!("{x:.2}"),
        _ => format!("{x:.0}"),
    }
}

/// What the colour of a body shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Coloring {
    /// Stellar populations.
    Stars = 0,
    /// Which galaxy, or which radius, the body started at.
    Origin = 1,
    Speed = 2,
    Density = 3,
}

impl Coloring {
    pub const ALL: [Self; 4] = [Self::Stars, Self::Origin, Self::Speed, Self::Density];

    pub fn name(self) -> &'static str {
        match self {
            Self::Stars => "Stars",
            Self::Origin => "Origin",
            Self::Speed => "Speed",
            Self::Density => "Density",
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Self::Stars => "Stellar populations: old bulge stars red, young disk stars blue",
            Self::Origin => "Which galaxy, or how far out, a body started",
            Self::Speed => "From blue (slow) to red (fast)",
            Self::Density => "Local density, estimated from the distance to neighbours",
        }
    }
}

/// A ready-to-run problem.
pub struct Setup {
    /// `(x, y, z, mass)`, Hilbert-ordered.
    pub pos: Vec<[f32; 4]>,
    /// `(vx, vy, vz, tag)`.
    pub vel: Vec<[f32; 4]>,
    /// Bodies that count. Any others are there only to fill the GPU's blocks.
    pub count: usize,
    /// Total.
    pub mass: f64,
    pub masses: Masses,
    pub eps: f32,
    pub dt: f64,
    pub tolerance: f32,
    pub units: Units,
    /// Comoving run and its starting scale factor.
    pub cosmology: Option<(Cosmology, f64)>,
    /// Logarithms (base 2) of the body spacing at the thin and dense ends of the density colours.
    pub density_range: (f32, f32),
    /// How to show it at first.
    pub look: Look,
    /// Set if light does not come with mass.
    pub glow: Option<Glow>,
    /// Lowest brightness the exposure adapts to, so that a featureless start stays dim.
    pub dimmest: f32,
    /// Initial camera distance and `(yaw, pitch)` in radians.
    pub camera: (f32, f32, f32),
}

/// Makes all bodies shine alike, whatever their masses.
#[derive(Clone, Copy, Debug)]
pub struct Glow {
    /// The mass whose light each body gives.
    pub light: f32,
    /// Typical speed of a body, for the colours. That of the mass can be very different.
    pub speed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scenario {
    Merger,
    Spiral,
    Group,
    Shells,
    Cosmic,
    Collapse,
    Plummer,
    /// Bodies from a file.
    File(&'static Source),
}

impl Scenario {
    /// Those that need no file.
    pub const ALL: [Self; 7] = [
        Self::Merger,
        Self::Spiral,
        Self::Group,
        Self::Shells,
        Self::Cosmic,
        Self::Collapse,
        Self::Plummer,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Merger => "Galaxy merger",
            Self::Spiral => "Disk galaxy",
            Self::Group => "Compact group",
            Self::Shells => "Shell galaxy",
            Self::Cosmic => "Cosmic web",
            Self::Collapse => "Cold collapse",
            Self::Plummer => "Plummer sphere",
            Self::File(source) => &source.name,
        }
    }

    /// Identifier for the command line.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Merger => "merger",
            Self::Spiral => "spiral",
            Self::Group => "group",
            Self::Shells => "shells",
            Self::Cosmic => "cosmic",
            Self::Collapse => "collapse",
            Self::Plummer => "plummer",
            Self::File(source) => &source.slug,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Merger => {
                "Two disk galaxies with live dark haloes on a parabolic orbit. The prograde \
                 encounter throws out tidal tails before the pair merges (Toomre & Toomre 1972)."
            }
            Self::Spiral => {
                "A single Milky-Way-like disk, marginally stable at Toomre Q = 1.2. Swing \
                 amplification of particle noise grows many short-lived spiral arms."
            }
            Self::Group => {
                "Five galaxies falling together from below virial speed, as in Stephan's Quintet."
            }
            Self::Shells => {
                "A cold dwarf falls radially into a giant elliptical. Its stars phase-wrap into \
                 nested shells (Hernquist & Quinn 1988)."
            }
            Self::Cosmic => {
                "Planck LCDM from z = 49 in comoving coordinates: 2LPT initial conditions, \
                 then filaments, voids and haloes."
            }
            Self::Collapse => {
                "A cold, slowly rotating sphere collapses under its own gravity, fragments, and \
                 settles through violent relaxation (Lynden-Bell 1967)."
            }
            Self::Plummer => {
                "An exact equilibrium. Nothing should happen: any drift is integration error."
            }
            Self::File(_) => "Your own starting conditions. Restart reads the file again.",
        }
    }

    /// Reads the file, or generates `n` bodies (a multiple of the solver's group size).
    pub fn build(self, n: usize, seed: u64) -> Result<Setup> {
        match self {
            Self::File(source) => source.load(),
            _ => Ok(self.generate(n, seed)),
        }
    }

    fn generate(self, n: usize, seed: u64) -> Setup {
        // Softening shrinks with the mean particle separation.
        let per_million = (n as f64 / 1e6).cbrt();
        match self {
            Self::Merger => {
                let eps = 0.05 / per_million.max(0.5);
                let g = Galaxy::milky_way();
                let half = n / 2;
                let tilt = |incl: f64, node: f64| {
                    DQuat::from_rotation_z(node.to_radians())
                        * DQuat::from_rotation_x(incl.to_radians())
                };
                let mut a = g.sample(half, eps, seed, 0, tilt(20.0, -40.0));
                let mut b = g.sample(n - half, eps, seed + 1, 1, tilt(-35.0, 60.0));
                let (dx, dv) = kepler_approach(2.0 * g.total_mass(), 2.4, 1.0, 17.0);
                shift(&mut a, dx * 0.5, dv * 0.5);
                shift(&mut b, dx * -0.5, dv * -0.5);
                a.append(&mut b);
                finish(a, eps, 0.04, Units::Galactic, (37.0, 0.5, 0.95))
            }
            Self::Spiral => {
                let eps = 0.04 / per_million.max(0.5);
                let g = Galaxy { disk_share: 0.6, bulge_share: 0.06, ..Galaxy::milky_way() };
                let bodies = g.sample(n, eps, seed, 0, DQuat::IDENTITY);
                finish(bodies, eps, 0.03, Units::Galactic, (17.0, 0.4, 0.9))
            }
            Self::Group => {
                let eps = 0.05 / per_million.max(0.5);
                let whole = Galaxy::milky_way();
                let masses = [1.0, 0.7, 0.55, 0.45, 0.3];
                let total: f64 = masses.iter().sum();
                let mut rng = Rng::new(seed, 77);
                let mut bodies = Vec::with_capacity(n);
                let mut left = n;
                for (i, m) in masses.iter().enumerate() {
                    let count =
                        if i + 1 == masses.len() { left } else { (n as f64 * m / total) as usize };
                    left -= count;
                    let g = whole.scaled(*m);
                    let spin = DQuat::from_rotation_arc(DVec3::Z, rng.direction());
                    let mut part = g.sample(count, eps, seed + 10 + i as u64, i as u32, spin);
                    // Spread around a ring with scatter; tangential speeds well below circular.
                    let phase = std::f64::consts::TAU * (i as f64 + 0.35 * rng.uniform()) / 5.0;
                    let radius = 8.5 + 4.0 * rng.uniform();
                    let place = DVec3::new(phase.cos(), phase.sin(), 0.35 * rng.normal()) * radius;
                    let speed = 0.28 * (whole.total_mass() * total / radius).sqrt();
                    let go = DVec3::new(-phase.sin(), phase.cos(), 0.3 * rng.normal()) * speed;
                    shift(&mut part, place, go);
                    bodies.append(&mut part);
                }
                to_rest_frame(&mut bodies);
                finish(bodies, eps, 0.04, Units::Galactic, (40.0, 0.3, 0.9))
            }
            Self::Shells => {
                let eps = 0.05 / per_million.max(0.5);
                let host = Galaxy {
                    disk_mass: 1e-9,
                    halo: equilibrium::Hernquist { mass: 12.0, scale: 3.0 },
                    bulge: equilibrium::Hernquist { mass: 4.0, scale: 1.0 },
                    disk_share: 0.0,
                    bulge_share: 0.45,
                    ..Galaxy::milky_way()
                };
                let n_host = n * 2 / 5;
                let mut bodies = host.sample(n_host, eps, seed, 0, DQuat::IDENTITY);
                for b in &mut bodies {
                    b.kind = Kind::Halo; // the debris is what matters; show the host faintly
                }
                let mut dwarf = plummer(n - n_host, 0.12, 0.35, seed + 1);
                for b in &mut dwarf {
                    b.kind = Kind::Disk;
                    b.origin = 1;
                    b.shade = 0.1 + 0.25 * b.shade; // old stars
                }
                shift(&mut dwarf, DVec3::new(9.0, 0.6, 0.0), DVec3::new(-0.8, 0.0, 0.0));
                bodies.append(&mut dwarf);
                to_rest_frame(&mut bodies);
                let mut setup = finish(bodies, eps, 0.03, Units::Galactic, (26.0, 1.4, 1.2));
                // Little smoothing and stretch keep the edges of the shells sharp.
                setup.look = Look { contrast: 1.5, smoothing: 1.2, dark: 0.004, ..Look::default() };
                setup
            }
            Self::Cosmic => {
                let a = 0.02;
                let (mut bodies, spacing) = cosmology::sphere(&PLANCK, n, SPHERE_RADIUS, a, seed);
                // Nothing outside balances the sphere, so any dipole would make it drift off.
                to_rest_frame(&mut bodies);
                let eps = 0.04 * spacing;
                let units = Units::Comoving(SPHERE_RADIUS / PLANCK.h / cosmology::RADIUS);
                let mut setup = finish(bodies, eps, 1.0, units, (18.0, 0.6, 0.6));
                setup.cosmology = Some((PLANCK, a));
                // Early on the peculiar force is a small residual of large cancelling terms.
                setup.tolerance = 0.02;
                // Voids, filaments and haloes span far more brightness than a galaxy.
                setup.look = Look {
                    coloring: Coloring::Density,
                    contrast: 15.0,
                    bloom: 0.06,
                    smoothing: 1.2,
                    emphasis: 0.35,
                    ..Look::default()
                };
                setup.dimmest = 25.0;
                equalise_spacing(&mut setup);
                setup
            }
            Self::Collapse => {
                let eps = 0.05 / per_million.max(0.5);
                let (radius, mass) = (8.0, 10.0);
                let spin = 0.25 * f64::sqrt(mass / f64::powi(radius, 3));
                let sigma = 0.04 * f64::sqrt(mass / radius);
                let mut bodies: Vec<Body> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let mut rng = Rng::new(seed, i as u64);
                        let r = radius * rng.uniform().cbrt();
                        let pos = rng.direction() * r;
                        let noise = DVec3::new(rng.normal(), rng.normal(), rng.normal());
                        Body {
                            pos,
                            vel: DVec3::Z.cross(pos) * spin + noise * sigma,
                            mass: mass / n as f64,
                            kind: Kind::Matter,
                            origin: 0,
                            shade: r / radius,
                        }
                    })
                    .collect();
                to_rest_frame(&mut bodies);
                let mut setup = finish(bodies, eps, 0.02, Units::Dimensionless, (22.0, 0.4, 1.1));
                setup.look.coloring = Coloring::Origin;
                setup
            }
            Self::Plummer => {
                let eps = 0.03 / per_million.max(0.5);
                let bodies = plummer(n, 1.0, 1.0, seed);
                let mut setup = finish(bodies, eps, 0.02, Units::Dimensionless, (12.0, 0.4, 1.1));
                // A star cluster, resolved into stars.
                setup.look = Look { contrast: 1.5, bloom: 0.2, smoothing: 0.0, ..Look::default() };
                setup
            }
            Self::File(_) => unreachable!("files are loaded, not generated"),
        }
    }
}

/// Plummer sphere sampled from its exact distribution function (Aarseth, Henon & Wielen 1974).
fn plummer(n: usize, mass: f64, scale: f64, seed: u64) -> Vec<Body> {
    let mut bodies: Vec<Body> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut rng = Rng::new(seed, i as u64);
            // Truncated at 99.5% of the mass, about 17 scale radii.
            let r = ((0.995 * rng.uniform()).powf(-2.0 / 3.0) - 1.0).powf(-0.5);
            let q = loop {
                let q = rng.uniform();
                if 0.1 * rng.uniform() < q * q * (1.0 - q * q).powf(3.5) {
                    break q;
                }
            };
            let escape = 2f64.sqrt() * (1.0 + r * r).powf(-0.25);
            Body {
                pos: rng.direction() * (r * scale),
                vel: rng.direction() * (q * escape * (mass / scale).sqrt()),
                mass: mass / n as f64,
                kind: Kind::Matter,
                origin: 0,
                shade: rng.uniform(),
            }
        })
        .collect();
    to_rest_frame(&mut bodies);
    bodies
}

fn shift(bodies: &mut [Body], dx: DVec3, dv: DVec3) {
    for b in bodies {
        b.pos += dx;
        b.vel += dv;
    }
}

/// Removes the centre-of-mass position and velocity left over from finite sampling.
fn to_rest_frame(bodies: &mut [Body]) {
    let mass: f64 = bodies.iter().map(|b| b.mass).sum();
    let x = bodies.iter().map(|b| b.pos * b.mass).sum::<DVec3>() / mass;
    let v = bodies.iter().map(|b| b.vel * b.mass).sum::<DVec3>() / mass;
    shift(bodies, -x, -v);
}

/// Orders bodies along the Hilbert curve and converts them to the GPU layout.
fn finish(
    mut bodies: Vec<Body>,
    eps: f64,
    dt: f64,
    units: Units,
    camera: (f32, f32, f32),
) -> Setup {
    let grid = Grid::new(bodies.iter().map(|b| b.pos), DVec3::splat(0.5));
    bodies.par_sort_by_cached_key(|b| grid.key(b.pos));
    let spacing: Vec<f64> = bodies.par_chunks(GROUP as usize).map(mean_spacing).collect();
    let mut sorted: Vec<f64> = spacing.clone();
    sorted.sort_by(f64::total_cmp);
    let quantile = |q: f64| sorted[(q * (sorted.len() - 1) as f64) as usize].max(1e-4);
    let thin = 1.4 * quantile(0.9);
    let dense = quantile(0.005).min(quantile(0.5) / 12.0);
    Setup {
        pos: bodies
            .iter()
            .map(|b| [b.pos.x as f32, b.pos.y as f32, b.pos.z as f32, b.mass as f32])
            .collect(),
        vel: bodies
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let tag = b.tag(spacing[i / GROUP as usize]);
                [b.vel.x as f32, b.vel.y as f32, b.vel.z as f32, tag]
            })
            .collect(),
        count: bodies.len(),
        mass: bodies.iter().map(|b| b.mass).sum(),
        masses: Masses::Similar,
        eps: eps as f32,
        dt,
        tolerance: DEFAULT_TOLERANCE,
        units,
        cosmology: None,
        density_range: (thin.log2() as f32, dense.log2() as f32),
        look: Look::default(),
        glow: None,
        dimmest: 0.0,
        camera,
    }
}

/// Gives all bodies the median spacing. On a barely perturbed lattice the individual estimates
/// say more about how the curve cuts it up than about density.
fn equalise_spacing(setup: &mut Setup) {
    let mut logs: Vec<u32> = setup.vel.iter().map(|v| v[3] as u32 >> TAG_SPACING_SHIFT).collect();
    let middle = logs.len() / 2;
    let median = *logs.select_nth_unstable(middle).1;
    let low = (1 << TAG_SPACING_SHIFT) - 1;
    for v in &mut setup.vel {
        v[3] = (median << TAG_SPACING_SHIFT | v[3] as u32 & low) as f32;
    }
}

/// Typical distance between the bodies of one tree group, estimated the way the solver does.
fn mean_spacing(group: &[Body]) -> f64 {
    let (lo, hi) = group
        .iter()
        .fold((group[0].pos, group[0].pos), |(lo, hi), b| (lo.min(b.pos), hi.max(b.pos)));
    let centre = 0.5 * (lo + hi);
    let radius = group.iter().map(|b| b.pos.distance(centre)).fold(0.0, f64::max);
    SPACING_PER_RADIUS * radius
}
