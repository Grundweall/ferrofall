//! The physics, checked against theory and against direct summation in double precision.

use ferrofall::bodies::{Bodies, Epoch};
use ferrofall::direct::{self, ErrorStats};
use ferrofall::gpu::{Gpu, Profiler};
use ferrofall::hilbert::Grid;
use ferrofall::render::Look;
use ferrofall::rng::Rng;
use ferrofall::scenario::cosmology::PLANCK;
use ferrofall::scenario::{Scenario, Setup, Units};
use ferrofall::sim::Simulation;
use ferrofall::solver::{Accuracy, Masses, Solver, Tally};
use glam::DVec3;

/// Forces on all bodies, and how they were computed.
fn solve(gpu: &Gpu, pos: &[[f32; 4]], accuracy: Accuracy) -> (Vec<[f32; 4]>, Tally) {
    solve_weighed(gpu, pos, accuracy, Masses::Similar)
}

fn solve_weighed(
    gpu: &Gpu,
    pos: &[[f32; 4]],
    accuracy: Accuracy,
    masses: Masses,
) -> (Vec<[f32; 4]>, Tally) {
    let bodies = Bodies::new(gpu, pos, pos);
    let mut solver = Solver::new(gpu, &bodies, masses);
    let (epoch, mut prof) = (Epoch::default(), Profiler::disabled());
    solver.set_accuracy(gpu, accuracy);
    solver.calibrate(gpu, epoch);
    let mut enc = gpu.encoder("solve");
    solver.encode_tree(&mut enc, &mut prof, epoch);
    for slice in 0..solver.slices() {
        solver.encode_walk(&mut enc, &mut prof, slice);
        solver.encode_far(&mut enc, &mut prof, slice);
        solver.encode_near(&mut enc, &mut prof, epoch, slice);
    }
    solver.encode_strays(&mut enc, &mut prof, epoch);
    gpu.queue.submit([enc.finish()]);
    let tally = gpu.read_back::<Tally>(&solver.tally, 1)[0];
    (gpu.read_back(bodies.acc(epoch), pos.len()), tally)
}

fn errors(gpu: &Gpu, pos: &[[f32; 4]], accuracy: Accuracy) -> ErrorStats {
    let (acc, tally) = solve(gpu, pos, accuracy);
    assert!(!tally.overflowed(), "{tally:?}");
    let mut rng = Rng::new(3, 0);
    let targets: Vec<usize> =
        (0..1000).map(|_| (rng.uniform() * pos.len() as f64) as usize).collect();
    let exact = direct::forces(pos, &targets, accuracy.eps.into());
    ErrorStats::of(targets.iter().map(|&i| acc[i]), &exact)
}

fn setup(pos: Vec<[f32; 4]>, vel: Vec<[f32; 4]>, eps: f32, dt: f64) -> Setup {
    Setup {
        count: pos.len(),
        mass: pos.iter().map(|p| f64::from(p[3])).sum(),
        masses: Masses::Similar,
        pos,
        vel,
        eps,
        dt,
        tolerance: 0.008,
        units: Units::Dimensionless,
        cosmology: None,
        density_range: (0.0, 1.0),
        look: Look::default(),
        glow: None,
        dimmest: 0.0,
        camera: (10.0, 0.0, 0.0),
    }
}

#[test]
fn forces_match_direct_summation() {
    let gpu = Gpu::headless().unwrap();
    // Body counts on both sides of powers of two, down to incomplete trees.
    for (scenario, n) in [
        (Scenario::Merger, 1 << 16),
        (Scenario::Shells, 50_016),
        (Scenario::Cosmic, 100_000),
        (Scenario::Plummer, 33_824),
        (Scenario::Collapse, 4_128),
    ] {
        let setup = scenario.build(n, 7).unwrap();
        for (tolerance, median, p99) in [(0.5, 5e-3, 5e-2), (0.008, 8e-4, 1e-2)] {
            let e = errors(&gpu, &setup.pos, Accuracy { tolerance, eps: setup.eps });
            let what = format!("{} with {n} bodies, tolerance {tolerance}: {e:?}", scenario.name());
            println!("{what}");
            assert!(e.median < median && e.p99 < p99, "{what}");
        }
    }
}

/// Smaller tolerances must keep paying off, down to the limit of single precision.
#[test]
fn accuracy_follows_the_tolerance() {
    let gpu = Gpu::headless().unwrap();
    let setup = Scenario::Plummer.build(1 << 15, 1).unwrap();
    let at = |tolerance| errors(&gpu, &setup.pos, Accuracy { tolerance, eps: setup.eps }).median;
    let (coarse, medium, fine) = (at(1.0), at(0.03), at(5e-4));
    println!("{coarse:.1e} {medium:.1e} {fine:.1e}");
    assert!(medium < 0.3 * coarse && fine < 0.3 * medium && fine < 1e-4);
}

/// A handful of bodies flung far out make groups that swallow the whole system.
#[test]
fn stray_bodies_get_exact_treatment() {
    let gpu = Gpu::headless().unwrap();
    let mut pos = Scenario::Plummer.build(1 << 16, 2).unwrap().pos;
    let mut rng = Rng::new(9, 9);
    let n = pos.len();
    // Every so often, a body from the core is moved out, right between its neighbours in memory.
    for i in (0..n).step_by(n / 24) {
        let far = rng.direction() * 60.0;
        pos[i] = [far.x as f32, far.y as f32, far.z as f32, pos[i][3]];
    }
    let accuracy = Accuracy { tolerance: 0.5, eps: 0.05 };
    let (acc, tally) = solve(&gpu, &pos, accuracy);
    assert!(tally.strays >= 20 && !tally.overflowed(), "{tally:?}");
    let targets: Vec<usize> = (0..n).step_by(n / 24).flat_map(|i| i..(i + 8).min(n)).collect();
    let exact = direct::forces(&pos, &targets, accuracy.eps.into());
    let e = ErrorStats::of(targets.iter().map(|&i| acc[i]), &exact);
    assert!(e.median < 5e-3 && e.p99 < 3e-2, "{e:?}");
}

/// Bodies thrown far out, as in every collapse, must not coarsen the order of all the others and
/// with it slow down the solver.
#[test]
fn distant_bodies_do_not_spoil_the_order() {
    let gpu = Gpu::headless().unwrap();
    let work = |reach: f64| {
        let mut setup = Scenario::Plummer.build(1 << 17, 5).unwrap();
        let mut rng = Rng::new(5, 5);
        for p in setup.pos.iter_mut().step_by(100) {
            let far = rng.direction() * (reach * rng.uniform());
            *p = [far.x as f32, far.y as f32, far.z as f32, p[3]];
        }
        let mut sim = Simulation::new(&gpu, &setup);
        for _ in 0..2 {
            sim.run(&gpu, &mut Profiler::disabled(), 4);
        }
        assert_eq!(sim.monitor.history.last().unwrap().step, 4, "counted after some GPU sorts");
        sim.monitor.tally
    };
    let (near, far) = (work(10.0), work(3000.0));
    println!("{near:?}\n{far:?}");
    // Some extra work is fair, because the order now takes detours to those bodies.
    assert!(far.leaves < near.leaves / 5 * 7 && far.far < near.far / 5 * 8 && far.strays < 50);
}

/// The live comparison shown in the window must itself be right.
#[test]
fn live_verification_agrees_with_double_precision() {
    let gpu = Gpu::headless().unwrap();
    let setup = Scenario::Merger.build(1 << 16, 1).unwrap();
    for tolerance in [0.5, 0.005] {
        let mut sim = Simulation::new(&gpu, &setup);
        sim.accuracy.tolerance = tolerance;
        sim.monitor.request_verification();
        sim.run(&gpu, &mut Profiler::disabled(), 1);
        let live = sim.monitor.verification.as_ref().expect("one step was enough").stats;
        let exact = errors(&gpu, &setup.pos, sim.accuracy);
        println!("tolerance {tolerance}: {live:?} {exact:?}");
        assert!((live.median / exact.median).ln().abs() < 0.2, "{live:?} {exact:?}");
    }
}

#[test]
fn equilibrium_conserves_energy_and_momentum() {
    let gpu = Gpu::headless().unwrap();
    let setup = Scenario::Plummer.build(1 << 15, 1).unwrap();
    let mut sim = Simulation::new(&gpu, &setup);
    // Fifteen time units: about two and a half orbits at the half-mass radius.
    sim.run(&gpu, &mut Profiler::disabled(), 750);
    let history = &sim.monitor.history;
    let worst = history.iter().map(|d| sim.monitor.energy_error(d).abs()).fold(0.0, f64::max);
    let (first, last) = (history[0], history[history.len() - 1]);
    let momentum = setup.mass * last.rms_speed;
    println!("energy {worst:.1e}, momentum {:.1e}", last.momentum.length() / momentum);
    assert_eq!(sim.monitor.overflows, 0);
    assert!(worst < 3e-4, "energy error {worst}");
    assert!(last.momentum.length() < 1e-4 * momentum);
    assert!((last.angular_momentum - first.angular_momentum).length() < 1e-4 * momentum);
    assert!((last.virial_ratio() - 1.0).abs() < 0.03, "{}", last.virial_ratio());
}

/// The time step must follow a collapse closely enough to conserve energy. That depends on
/// measurements on their way from the GPU, but when they arrive must not make any difference,
/// nor how the work is sliced.
#[test]
fn collapse_is_resolved_and_reproducible() {
    let gpu = Gpu::headless().unwrap();
    let setup = Scenario::Collapse.build(1 << 14, 1).unwrap();
    let start = || {
        let mut sim = Simulation::new(&gpu, &setup);
        sim.accuracy.tolerance = 0.008;
        (sim, Profiler::new(&gpu))
    };
    let (mut sim, mut prof) = start();
    let mut shortest = 1;
    while sim.time() < 9.0 {
        sim.run(&gpu, &mut prof, 4);
        shortest = shortest.max(sim.shortening());
    }
    let history = &sim.monitor.history;
    let deepest = history.iter().map(|d| d.potential).fold(0.0, f64::min);
    let worst = history.iter().map(|d| sim.monitor.energy_error(d).abs()).fold(0.0, f64::max);
    println!("steps up to {shortest} times shorter, potential {deepest:.0}, energy {worst:.1e}");
    assert!(deepest < 8.0 * history[0].potential, "it should collapse");
    assert!(shortest >= 8 && worst < 6e-3);

    let (mut sliced, mut prof) = start();
    while sliced.steps() < sim.steps() {
        let left = (sim.steps() - sliced.steps()) as u32;
        sliced.advance(&gpu, &mut prof, 0.5, left);
        gpu.device.poll(wgpu::PollType::Poll).unwrap();
        for passes in prof.collect() {
            sliced.learn(&passes);
        }
    }
    assert_eq!(sim.time(), sliced.time());
    assert!(sim.read_positions(&gpu) == sliced.read_positions(&gpu), "not the same to the bit");
}

/// An isolated galaxy is set up in equilibrium: whatever its disk does later must grow from noise,
/// not from a disk that starts out contracting or a halo that does not fit its own gravity.
#[test]
fn galaxy_starts_in_equilibrium() {
    let gpu = Gpu::headless().unwrap();
    let setup = Scenario::Spiral.build(1 << 17, 4).unwrap();
    let mut sim = Simulation::new(&gpu, &setup);
    let (halo, disk) = (0, 1);
    let snapshot = |sim: &Simulation| {
        let n = setup.pos.len();
        let pos = sim.read_positions(&gpu);
        let vel: Vec<[f32; 4]> = gpu.read_back(sim.bodies.vel(sim.epoch()), n);
        let of_kind = |kind: u32| {
            let both = pos.iter().zip(&vel).filter(move |(_, v)| v[3] as u32 & 3 == kind);
            both.map(|(p, v)| ([p[0], p[1], p[2]], [v[0], v[1], v[2]]))
        };
        let mut far: Vec<f64> = of_kind(halo).map(|(p, _)| length(p)).collect();
        far.sort_by(f64::total_cmp);
        // Bodies per annulus of one scale length, and their mean radial and circular motion.
        let mut rings = [[0.0; 3]; 6];
        for (p, v) in of_kind(disk) {
            let r = length([p[0], p[1], 0.0]);
            if let Some(ring) = rings.get_mut(r as usize) {
                ring[0] += 1.0;
                ring[1] += f64::from(p[0] * v[0] + p[1] * v[1]) / r;
                ring[2] += f64::from(p[0] * v[1] - p[1] * v[0]) / r;
            }
        }
        (far, rings)
    };
    let (far, rings) = snapshot(&sim);
    while sim.time() < 6.0 {
        sim.run(&gpu, &mut Profiler::disabled(), 8);
    }
    let (later_far, later_rings) = snapshot(&sim);
    for share in [0.1, 0.5, 0.9] {
        let i = (share * far.len() as f64) as usize;
        let change = later_far[i] / far[i] - 1.0;
        println!("radius of {share} of the halo: {:+.2}%", 100.0 * change);
        assert!(change.abs() < 0.02);
    }
    for (k, (a, b)) in rings.iter().zip(&later_rings).enumerate() {
        let (density, flow) = (b[0] / a[0] - 1.0, b[1] / b[2]);
        println!("ring {k}: density {:+.1}%, radial flow {:+.1}%", 100.0 * density, 100.0 * flow);
        assert!(density.abs() < 0.08);
        assert!(k == 0 || flow.abs() < 0.03);
    }
}

fn length(x: [f32; 3]) -> f64 {
    x.iter().map(|c| f64::from(*c).powi(2)).sum::<f64>().sqrt()
}

/// Planets around a star, many orbits long: no secular change of radius, and the phase error of
/// the leapfrog scheme as theory predicts it.
#[test]
fn planets_keep_their_orbits() {
    let gpu = Gpu::headless().unwrap();
    let n = 64;
    let dt = 0.02;
    let radius = |i: usize| 1.0 + i as f64 / 16.0;
    let mut pos = vec![[0.0, 0.0, 0.0, 1.0f32]];
    let mut vel = vec![[0.0f32; 4]];
    for i in 1..n {
        let (r, phase) = (radius(i), i as f64 * 2.4);
        let speed = r.powf(-0.5);
        pos.push([(r * phase.cos()) as f32, (r * phase.sin()) as f32, 0.0, 1e-9]);
        vel.push([(-speed * phase.sin()) as f32, (speed * phase.cos()) as f32, 0.0, 0.0]);
    }
    let mut sim = Simulation::new(&gpu, &setup(pos, vel, 1e-3, dt));
    let steps = 1000;
    sim.run(&gpu, &mut Profiler::disabled(), steps);
    let end = sim.read_positions(&gpu);
    let star = end.iter().find(|p| p[3] == 1.0).unwrap();
    let mut planets: Vec<[f64; 2]> = end
        .iter()
        .filter(|p| p[3] < 1.0)
        .map(|p| [f64::from(p[0] - star[0]), f64::from(p[1] - star[1])])
        .collect();
    planets.sort_by(|a, b| a[0].hypot(a[1]).total_cmp(&b[0].hypot(b[1])));
    for (k, p) in planets.iter().enumerate() {
        let i = k + 1;
        let r = radius(i);
        assert!((p[0].hypot(p[1]) / r - 1.0).abs() < 3e-3, "planet {i} at {p:?}");
        // Leapfrog runs ahead by (w dt)^2 / 24 of the phase.
        let w = r.powf(-1.5);
        let phase = i as f64 * 2.4 + w * dt * steps as f64 * (1.0 + (w * dt).powi(2) / 24.0);
        let off = (p[1].atan2(p[0]) - phase).rem_euclid(std::f64::consts::TAU);
        let off = off.min(std::f64::consts::TAU - off);
        assert!(off < 4e-3, "planet {i} is off by {off} radians");
    }
}

/// A comoving sphere on a lattice, compressed by `squeeze`, with the matching growing-mode
/// velocities. Cosmological runs start like this, save for the pattern of the fluctuations.
fn comoving_sphere(squeeze: f64, a: f64) -> (Setup, f64) {
    use ferrofall::scenario::cosmology::RADIUS;
    let cells = 40i32;
    let spacing = 2.0 * RADIUS / f64::from(cells);
    let mut points = Vec::new();
    for (x, y, z) in (0..cells.pow(3)).map(|i| (i % cells, i / cells % cells, i / cells / cells)) {
        let p = [x, y, z].map(|k| (f64::from(k) + 0.5) * spacing - RADIUS);
        if p.iter().map(|c| c * c).sum::<f64>() < RADIUS * RADIUS {
            points.push(p);
        }
    }
    // Each body stands for the matter in one cell; the density is in units of H0 = G = 1.
    let mass = 3.0 * PLANCK.omega_m / (8.0 * std::f64::consts::PI) * spacing.powi(3);
    points.truncate(points.len() / 32 * 32); // as the solver wants it
    let h = 1e-4 * a;
    let growth = (PLANCK.growth(a + h) - PLANCK.growth(a - h)) / (2.0 * h * PLANCK.growth(a));
    let speed = -squeeze * a.powi(3) * PLANCK.hubble(a) * growth;
    let pos = points.iter().map(|p| {
        let [x, y, z] = p.map(|c| (c * (1.0 - squeeze)) as f32);
        [x, y, z, mass as f32]
    });
    let vel = points.iter().map(|p| {
        let [x, y, z] = p.map(|c| (c * speed) as f32);
        [x, y, z, 0.0]
    });
    let mut setup = setup(pos.collect(), vel.collect(), 0.05 * spacing as f32, 0.0);
    setup.cosmology = Some((PLANCK, a));
    (setup, spacing)
}

/// Distances from the origin, ascending.
fn radii(pos: &[[f32; 4]]) -> Vec<f64> {
    let mut r: Vec<f64> = pos.iter().map(|p| length([p[0], p[1], p[2]])).collect();
    r.sort_by(f64::total_cmp);
    r
}

/// A comoving universe without fluctuations is in balance and stays put.
#[test]
fn uniform_universe_stays_uniform() {
    let gpu = Gpu::headless().unwrap();
    let (setup, spacing) = comoving_sphere(0.0, 0.02);
    let mut sim = Simulation::new(&gpu, &setup);
    while sim.time() < 0.1 {
        sim.run(&gpu, &mut Profiler::disabled(), 4);
    }
    let (before, after) = (radii(&setup.pos), radii(&sim.read_positions(&gpu)));
    let inner = before.len() / 2;
    let shift = before[..inner].iter().zip(&after).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!("moved by {:.3} spacings at most", shift / spacing);
    assert!(shift < 0.1 * spacing);
}

/// An overdense sphere falls behind the expansion exactly as the Friedmann equation of a
/// slightly closed universe says, far into the nonlinear regime.
#[test]
fn overdense_sphere_follows_the_spherical_model() {
    let gpu = Gpu::headless().unwrap();
    let (squeeze, start) = (0.01, 0.02);
    let (setup, _) = comoving_sphere(squeeze, start);
    let mut sim = Simulation::new(&gpu, &setup);
    while sim.time() < 0.25 {
        sim.run(&gpu, &mut Profiler::disabled(), 4);
    }
    // The outer half feels the jagged edge of the lattice.
    let size = |pos: &[[f32; 4]]| radii(pos)[..pos.len() / 2].iter().sum::<f64>();
    let measured = size(&sim.read_positions(&gpu)) / size(&setup.pos);

    // The same equation of motion for the size `s` of the sphere, in tiny steps.
    let end = sim.time();
    let steps = 200_000;
    let da = (end - start) / f64::from(steps);
    let half_omega = 0.5 * PLANCK.omega_m;
    let speed = |i: usize| f64::from(setup.vel[i][0]) / f64::from(setup.pos[i][0]);
    let (mut s, mut p) = (1.0f64, speed(0));
    for k in 0..steps {
        let a = start + (f64::from(k) + 0.5) * da;
        let dt = da / (a * PLANCK.hubble(a));
        s += 0.5 * dt * p / (a * a);
        p += dt * half_omega * (s - (1.0 - squeeze).powi(-3) / (s * s)) / a;
        s += 0.5 * dt * p / (a * a);
    }
    println!("a = {end:.3}: shrank to {measured:.4}, expected {s:.4}");
    assert!(s < 0.9, "the test should reach the nonlinear regime");
    assert!(((1.0 - measured) / (1.0 - s) - 1.0).abs() < 0.01);
}

/// Bodies as people may load them: `(what, positions and masses, softening length)`.
fn uneven_systems() -> Vec<(&'static str, Vec<[f32; 4]>, f32)> {
    let n = 1 << 16;
    let disk = |mass: f64| {
        let mut rng = Rng::new(11, 0);
        let mut pos: Vec<[f32; 4]> = (1..n)
            .map(|_| {
                let (r, phi) = (0.5 + rng.uniform(), std::f64::consts::TAU * rng.uniform());
                let z = 0.01 * rng.normal();
                [r * phi.cos(), r * phi.sin(), z, mass / n as f64].map(|v| v as f32)
            })
            .collect();
        pos.insert(n / 3, [0.0, 0.0, 0.0, 1.0]);
        pos
    };
    let mut hole = Scenario::Plummer.build(n, 3).unwrap().pos;
    hole[n / 2] = [0.0, 0.0, 0.0, 0.1];
    // A light cluster of many bodies inside a heavy one of few.
    let mut clump = Scenario::Plummer.build(n, 4).unwrap().pos;
    for (i, p) in clump.iter_mut().enumerate() {
        if i % 8 != 0 {
            *p = [0.02 * p[0] + 1.0, 0.02 * p[1], 0.02 * p[2], 1e-4 * p[3]];
        }
    }
    vec![
        ("star with a disk", disk(1e-3), 0.003),
        ("star with massless bodies", disk(0.0), 0.003),
        ("star cluster with a black hole", hole, 0.02),
        ("light clump in a heavy cluster", clump, 0.002),
    ]
}

/// Masses may differ by any factor. Above all, the heaviest body must feel the light ones well.
#[test]
fn forces_are_right_for_any_masses() {
    let gpu = Gpu::headless().unwrap();
    for (what, mut pos, eps) in uneven_systems() {
        let at = |p: &[f32; 4]| DVec3::new(p[0].into(), p[1].into(), p[2].into());
        let grid = Grid::new(pos.iter().map(at), DVec3::splat(0.5));
        pos.sort_by_cached_key(|p| grid.key(at(p)));
        let heaviest = (0..pos.len()).max_by(|&a, &b| pos[a][3].total_cmp(&pos[b][3])).unwrap();
        let mut rng = Rng::new(3, 0);
        let mut targets = vec![heaviest];
        targets.extend((0..1000).map(|_| (rng.uniform() * pos.len() as f64) as usize));
        let exact = direct::forces(&pos, &targets, eps.into());

        let total = pos.iter().map(|p| f64::from(p[3])).sum();
        let accuracy = Accuracy { tolerance: 0.5, eps };
        let (acc, tally) = solve_weighed(&gpu, &pos, accuracy, Masses::Any(total));
        assert!(!tally.overflowed(), "{what}: {tally:?}");
        let e = ErrorStats::of(targets.iter().map(|&i| acc[i]), &exact);
        println!("{what}: {e:?}, {} strays", tally.strays);
        assert!(e.median < 5e-3 && e.p99 < 3e-2, "{what}: {e:?}");
        assert!(tally.strays < 100, "{what}: {tally:?}");
        // What pulls the heaviest body mostly cancels, so compare with the sum of the amounts.
        let star = at(&pos[heaviest]);
        let amount = |p: &[f32; 4]| f64::from(p[3]) / star.distance_squared(at(p));
        let around = pos.iter().filter(|p| star != at(p)).map(amount).sum::<f64>();
        let off = (0..3).map(|k| (f64::from(acc[heaviest][k]) - exact[0][k]).powi(2)).sum::<f64>();
        println!("  the heaviest is off by {:.1e} of {around:.1e}", off.sqrt());
        assert!(off.sqrt() <= 1e-2 * around, "{what}: the heaviest is off by {}", off.sqrt());
        let deep = targets.iter().zip(&exact).filter(|(_, x)| x[3] != 0.0);
        let potential = deep.map(|(&i, x)| (f64::from(acc[i][3]) / x[3] - 1.0).abs()).collect();
        let potential = ErrorStats::new(potential);
        println!("  potential: {potential:?}");
        assert!(potential.p99 < 5e-3, "{what}: {potential:?}");
    }
}
