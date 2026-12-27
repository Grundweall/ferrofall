//! Starting conditions from files.

use std::path::Path;

use ferrofall::gpu::{Gpu, Profiler};
use ferrofall::rng::Rng;
use ferrofall::scenario::file::Source;
use ferrofall::scenario::{Setup, Units};
use ferrofall::sim::Simulation;
use ferrofall::solver::Masses;

/// Size of a length and of a time unit in those of the file.
fn units(setup: &Setup) -> (f64, f64) {
    match setup.units {
        Units::File { length, time } => (length, time),
        other => panic!("{other:?}"),
    }
}

/// Loads `content` from a file that exists only as long as that takes. Tests may run at the same
/// time in several processes.
fn load_with(
    name: &str,
    content: impl AsRef<[u8]>,
    g: f64,
    softening: Option<f64>,
) -> anyhow::Result<Setup> {
    let folder = format!("{}-{name}", std::process::id());
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(folder);
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(name);
    std::fs::write(&path, content).unwrap();
    let setup = Source::new(&path, g, softening).load();
    std::fs::remove_dir_all(&folder).unwrap();
    setup
}

fn load(name: &str, content: impl AsRef<[u8]>) -> anyhow::Result<Setup> {
    load_with(name, content, 1.0, None)
}

/// Two bodies of different mass, and a third without any.
const ROWS: [[f64; 7]; 3] = [
    [0.5, -0.25, 1.0, 0.125, 0.0, 0.5, 2.0],
    [-1.5, 0.75, 0.0, 0.0, -0.25, 0.0, 1.0],
    [3.0, 0.5, -0.5, 0.0, 0.5, 0.0, 0.0],
];

fn table(separator: &str, order: [usize; 7]) -> String {
    let line = |row: &[f64; 7]| order.map(|k| row[k].to_string()).join(separator) + "\n";
    ROWS.iter().map(line).collect()
}

/// An array in NumPy's own format.
fn array(version: u8, kind: &str, by_column: bool, columns: usize, values: &[u8]) -> Vec<u8> {
    let order = if by_column { "True" } else { "False" };
    let head = format!(
        "{{'descr': '{kind}', 'fortran_order': {order}, 'shape': ({}, {columns}), }}",
        ROWS.len()
    );
    let head = format!("{head:<117}\n");
    let mut bytes = b"\x93NUMPY".to_vec();
    bytes.extend([version, 0]);
    match version {
        1 => bytes.extend((head.len() as u16).to_le_bytes()),
        _ => bytes.extend((head.len() as u32).to_le_bytes()),
    }
    bytes.extend(head.as_bytes());
    bytes.extend(values);
    bytes
}

#[test]
fn all_formats_mean_the_same() {
    const PLAIN: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];
    let reference = load("plain.txt", table(" ", PLAIN)).unwrap();
    assert_eq!(reference.count, 3);

    let named = format!("Mass,\"x\",y,z,vx,vy,vz\n{}", table(",", [6, 0, 1, 2, 3, 4, 5]));
    let numpy = format!("# x y z vx vy vz m\n{}", table("  ", PLAIN));
    let odd = format!("\u{feff}# made by hand\n\n{}\n# the end", table("; ", PLAIN))
        .replace('\n', "\r\n");
    let extra = "id,x,y,z,vx,vy,vz,mass,name\n".to_owned()
        + &table(",", PLAIN).lines().map(|l| format!("7,{l},Bob\n")).collect::<String>();

    let doubles: Vec<u8> = ROWS.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let singles: Vec<u8> = ROWS.iter().flatten().flat_map(|v| (*v as f32).to_le_bytes()).collect();
    let turned: Vec<u8> =
        (0..7).flat_map(|k| ROWS.map(|row| row[k])).flat_map(f64::to_le_bytes).collect();
    let files: [(&str, Vec<u8>); 8] = [
        ("commas.csv", table(",", PLAIN).into()),
        ("named.csv", named.into()),
        ("numpy.txt", numpy.into()),
        ("odd.csv", odd.into()),
        ("extra.csv", extra.into()),
        ("doubles.npy", array(1, "<f8", false, 7, &doubles)),
        ("singles.npy", array(2, "<f4", false, 7, &singles)),
        ("turned.npy", array(1, "<f8", true, 7, &turned)),
    ];
    for (name, content) in files {
        let setup = load(name, content).unwrap();
        assert_eq!(setup.pos, reference.pos, "{name}");
        assert_eq!(setup.vel, reference.vel, "{name}");
    }
}

#[test]
fn mistakes_are_explained() {
    let head = "x,y,z,mass\n";
    for (content, message) in [
        ("", "no bodies"),
        ("# x y z\n\n", "no bodies"),
        ("1 2 3\n4 5 six\n", "line 2: \"six\" is not a number"),
        ("1 2 3\n\n4 5\n", "line 3: expected 3 values, found 2"),
        ("1 2 3 4\n", "found 4"),
        ("a,b,c\n1,2,3\n", "line 1: neither numbers nor column names"),
        ("1 2 3\n", "at least two bodies"),
        ("1 2 3\n1 2 3\n", "at the same place"),
        ("0 0 0\n1 nan 0\n", "body 2 has"),
        (&format!("{head}0,0,0,1\n1,0,0,-1\n"), "body 2 has"),
        (&format!("{head}0,0,0,0\n1,0,0,0\n"), "needs a mass"),
        (&format!("{head}0,0,0,1\n1,0,0,\n"), "line 3: \"\" is not a number"),
    ] {
        let error = format!("{:#}", load("mistake.csv", content).err().expect(message));
        assert!(error.starts_with("mistake.csv: ") && error.contains(message), "{error}");
    }

    let values = [0u8; 3 * 6 * 8];
    for (content, message) in [
        (array(1, "<f8", false, 6, &values[8..]), "ends too early"),
        (array(1, "<i8", false, 6, &values), "float32 or float64"),
        (array(1, "<f8", false, 5, &values), "found 5"),
        (b"\x93NUMPY\x01".to_vec(), "ends too early"),
        (vec![0xff, 0xfe, 0x00], "neither text nor a NumPy array"),
    ] {
        let error = format!("{:#}", load("mistake.npy", content).err().expect(message));
        assert!(error.contains(message), "{error}");
    }
    let missing = Source::new(Path::new("not/there.csv"), 1.0, None).load();
    assert!(format!("{:#}", missing.err().unwrap()).starts_with("cannot read not/there.csv"));
}

/// The same system must come out the same whatever its units, even if their cubes and squares
/// leave the range of single precision.
#[test]
fn units_do_not_matter() {
    let system = |length: f64, mass: f64, g: f64| {
        let mut rng = Rng::new(5, 0);
        let speed = (g * mass / length).sqrt();
        let mut text = String::from("x,y,z,vx,vy,vz,mass\n");
        for _ in 0..500 {
            let v: [f64; 6] = std::array::from_fn(|k| rng.normal() * [length, speed][k / 3]);
            let m = mass * (1.0 + rng.uniform());
            text += &format!(
                "{:e},{:e},{:e},{:e},{:e},{:e},{m:e}\n",
                v[0], v[1], v[2], v[3], v[4], v[5]
            );
        }
        let setup = load_with(&format!("units-{length:e}.csv"), text, g, None);
        (setup.unwrap(), length, length / speed)
    };
    let (plain, ..) = system(1.0, 1.0, 1.0);
    // Kilograms and metres; solar masses, parsecs and kilometres per second.
    for (other, length, time) in [system(3e20, 2e41, 6.674e-11), system(10.0, 1e6, 4.30091e-3)] {
        for (a, b) in [(&plain.pos, &other.pos), (&plain.vel, &other.vel)] {
            for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{a} {b}");
            }
        }
        assert!(
            (plain.dt / other.dt - 1.0).abs() < 1e-5 && (plain.eps / other.eps - 1.0).abs() < 1e-5
        );
        let (a, b) = (units(&plain), units(&other));
        assert!((b.0 / a.0 / length - 1.0).abs() < 1e-6 && (b.1 / a.1 / time - 1.0).abs() < 1e-6);
    }
}

/// The GPU works on blocks of bodies, so the last one is filled up with bodies that do nothing.
#[test]
fn any_number_of_bodies_will_do() {
    let gpu = Gpu::headless().unwrap();
    let mut rng = Rng::new(6, 0);
    let mut text = String::new();
    for _ in 0..4999 {
        let v: [f64; 6] = std::array::from_fn(|k| rng.normal() * [1.0, 0.4][k / 3]);
        text += &format!("{} {} {} {} {} {}\n", v[0], v[1], v[2], v[3], v[4], v[5]);
    }
    let setup = load("odd-number.txt", text).unwrap();
    assert_eq!((setup.count, setup.pos.len()), (4999, 5120));
    assert_eq!(setup.pos.iter().filter(|p| p[3] == 0.0).count(), 121);
    assert!((setup.mass - 1.0).abs() < 1e-9);
    assert!(matches!(setup.masses, Masses::Any(total) if total == setup.mass));

    let mut sim = Simulation::new(&gpu, &setup);
    sim.run(&gpu, &mut Profiler::disabled(), 200);
    let last = sim.monitor.history.last().unwrap();
    let error = sim.monitor.energy_error(last).abs();
    let momentum = last.momentum.length() / (setup.mass * last.rms_speed);
    println!("energy {error:.1e}, momentum {momentum:.1e}");
    assert!(error < 2e-3 && momentum < 1e-3, "energy {error}, momentum {momentum}");
}

/// Three bodies on a figure eight are back where they started after one round.
#[test]
fn figure_eight_closes() {
    let gpu = Gpu::headless().unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/figure-eight.csv");
    let mut setup = Source::new(&path, 1.0, Some(1e-3)).load().unwrap();
    let period = 6.32591398 / units(&setup).1;
    let steps = (period / setup.dt).ceil();
    setup.dt = period / steps;
    let mut sim = Simulation::new(&gpu, &setup);
    sim.run(&gpu, &mut Profiler::disabled(), steps as u64);
    println!("{steps} steps");
    assert!((sim.time() / period - 1.0).abs() < 1e-9, "the step changed on the way");

    let massive = |pos: &[[f32; 4]]| -> Vec<[f32; 4]> {
        let mut found: Vec<_> = pos.iter().copied().filter(|p| p[3] > 0.0).collect();
        found.sort_by(|a, b| a[0].total_cmp(&b[0]));
        found
    };
    let (start, end) = (massive(&setup.pos), massive(&sim.read_positions(&gpu)));
    assert_eq!((start.len(), end.len()), (3, 3));
    for (a, b) in start.iter().zip(&end) {
        let off = (0..3).map(|k| f64::from(a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
        println!("{off:.1e}");
        assert!(off < 2e-3, "{a:?} {b:?}");
    }
    let history = &sim.monitor.history;
    let worst = history.iter().map(|d| sim.monitor.energy_error(d).abs()).fold(0.0, f64::max);
    println!("energy {worst:.1e}");
    assert!(worst < 3e-4, "energy error {worst}");
}

/// Bodies without mass around one with all of it: there is no energy to go by.
#[test]
fn a_lonely_star_holds_test_particles() {
    let gpu = Gpu::headless().unwrap();
    let mut text = String::from("x,y,z,vx,vy,vz,mass\n0,0,0,0,0,0,1\n");
    for i in 0..5000 {
        let (r, phase) = (1.0 + f64::from(i) / 5000.0, f64::from(i) * 2.4);
        let v = r.powf(-0.5);
        text += &format!(
            "{},{},0,{},{},0,0\n",
            r * phase.cos(),
            r * phase.sin(),
            -v * phase.sin(),
            v * phase.cos()
        );
    }
    let setup = load_with("star.csv", text, 1.0, Some(1e-3)).unwrap();
    let mut sim = Simulation::new(&gpu, &setup);
    sim.run(&gpu, &mut Profiler::disabled(), 500);
    let last = sim.monitor.history.last().unwrap();
    assert_eq!(sim.monitor.energy_error(last), 0.0);
    assert_eq!(sim.shortening(), 1);
    let unit = units(&setup).0;
    let radii = sim.read_positions(&gpu).into_iter().filter(|p| p[3] == 0.0);
    let radii: Vec<f64> = radii.map(|p| unit * f64::from(p[0]).hypot(p[1].into())).collect();
    let near = radii.iter().filter(|r| (0.98..2.02).contains(*r)).count();
    // The rest are what fills up the block at the place of the star.
    assert!(near >= 5000, "{near} of {}", radii.len());
}
