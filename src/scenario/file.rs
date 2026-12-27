//! Starting conditions from a file: a table of bodies, as text or as a NumPy array.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use glam::DVec3;
use rayon::prelude::*;

use super::{Body, Coloring, Glow, Kind, Look, Setup, Units, finish, mean_spacing, to_rest_frame};
use crate::hilbert::Grid;
use crate::rng::Rng;
use crate::solver::{GROUP, Masses};
use crate::sort::MAX_BODIES;

/// What a table can hold, in the order that applies if it does not name its columns.
const COLUMNS: [&str; 9] = ["x", "y", "z", "vx", "vy", "vz", "mass", "group", "dark"];
/// The GPU works on blocks of bodies.
const BLOCK: usize = 1024;
const FEWEST: usize = 4096;
/// Up to here, every body is taken for an object of its own rather than a sample of many.
const FEW: usize = 100;
/// Shades with a meaning of their own to the renderer: a body that only fills up the last block,
/// and one that is drawn as a bright dot because it is an object of its own.
const FILLER: f64 = 1.0;
const LANDMARK: f64 = 254.5 / 255.0;

/// A file and how to understand it.
#[derive(Debug)]
pub struct Source {
    path: PathBuf,
    /// The file's name with and without its extension.
    pub name: String,
    pub slug: String,
    /// The gravitational constant in the units of the file.
    g: f64,
    softening: Option<f64>,
}

impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Source {}

impl Source {
    pub fn new(path: &Path, g: f64, softening: Option<f64>) -> Self {
        let part = |p: Option<&std::ffi::OsStr>| p.unwrap_or_default().to_string_lossy().into();
        let (name, slug) = (part(path.file_name()), part(path.file_stem()));
        Self { path: path.into(), name, slug, g, softening }
    }

    pub fn load(&self) -> Result<Setup> {
        let bytes = std::fs::read(&self.path);
        let bytes = bytes.with_context(|| format!("cannot read {}", self.path.display()))?;
        let bodies = if bytes.starts_with(b"\x93NUMPY") {
            parse_array(&bytes)
        } else {
            let text = std::str::from_utf8(&bytes);
            text.ok().context("neither text nor a NumPy array").and_then(parse_text)
        };
        bodies
            .and_then(|bodies| prepare(bodies, self.g, self.softening))
            .with_context(|| self.name.clone())
    }
}

/// Makes a body of one value per entry of `COLUMNS`. A missing mass is left for `prepare`.
fn body(v: &[f64; 9]) -> Body {
    Body {
        pos: DVec3::new(v[0], v[1], v[2]),
        vel: DVec3::new(v[3], v[4], v[5]),
        mass: v[6],
        kind: match (v[8] != 0.0, v[7].is_nan()) {
            (true, _) => Kind::Halo,
            (false, true) => Kind::Matter,
            (false, false) => Kind::Disk,
        },
        origin: v[7].max(0.0) as u32 % 8,
        shade: 0.0,
    }
}

const MISSING: [f64; 9] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f64::NAN, f64::NAN, 0.0];

/// The columns of a table without names.
fn by_position(width: usize) -> Result<Vec<Option<usize>>> {
    ensure!(
        matches!(width, 3 | 6..=9),
        "expected the columns x y z vx vy vz mass (and perhaps group and dark), found {width}; \
         name them in the first line if they are others"
    );
    Ok((0..width).map(Some).collect())
}

/// Splits a line at commas, semicolons or blanks, whichever it uses.
fn fields(line: &str) -> Vec<&str> {
    let parts: Vec<&str> = match [',', ';'].into_iter().find(|c| line.contains(*c)) {
        Some(comma) => line.split(comma).collect(),
        None => line.split_whitespace().collect(),
    };
    parts.into_iter().map(|p| p.trim().trim_matches('"')).collect()
}

/// Understands a line of column names. Unknown ones are ignored.
fn header(line: &str) -> Option<Vec<Option<usize>>> {
    let known = |name: &str| {
        let name = name.to_ascii_lowercase();
        let name = if name == "m" { "mass" } else { &name };
        COLUMNS.iter().position(|c| *c == name)
    };
    let columns: Vec<_> = fields(line).into_iter().map(known).collect();
    (0..3).all(|k| columns.contains(&Some(k))).then_some(columns)
}

fn parse_text(text: &str) -> Result<Vec<Body>> {
    let mut columns = None;
    let mut rows = Vec::new();
    for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            // NumPy writes column names as a comment.
            columns = columns.or(header(comment).filter(|_| rows.is_empty()));
            continue;
        }
        if rows.is_empty() && fields(line).iter().any(|f| f.parse::<f64>().is_err()) {
            if let Some(names) = header(line) {
                columns = Some(names);
                continue;
            }
            // With the columns known, it may be a body with a name.
            let place = i + 1;
            ensure!(
                columns.is_some(),
                "line {place}: neither numbers nor column names with x, y and z"
            );
        }
        rows.push((i + 1, line));
    }
    let Some((number, first)) = rows.first() else { bail!("no bodies in it") };
    let columns = match columns {
        Some(columns) => columns,
        None => by_position(fields(first).len()).with_context(|| format!("line {number}"))?,
    };
    let parse = |&(number, line): &(usize, &str)| {
        let fields = fields(line);
        let (found, wanted) = (fields.len(), columns.len());
        ensure!(found == wanted, "line {number}: expected {wanted} values, found {found}");
        let mut values = MISSING;
        for (field, column) in fields.iter().zip(&columns) {
            if let Some(k) = *column {
                let value = field.parse();
                values[k] = value
                    .ok()
                    .with_context(|| format!("line {number}: {field:?} is not a number"))?;
            }
        }
        Ok(body(&values))
    };
    // Collected in order first, so that the first of several mistakes gets reported.
    rows.par_iter().map(parse).collect::<Vec<_>>().into_iter().collect()
}

/// Reads the NPY format: a line of Python describing the array, then its numbers.
fn parse_array(bytes: &[u8]) -> Result<Vec<Body>> {
    let short = "the file ends too early";
    let wide = *bytes.get(6).context(short)? > 1;
    let (start, length) = if wide {
        (12, u32::from_le_bytes(bytes.get(8..12).context(short)?.try_into()?) as usize)
    } else {
        (10, usize::from(u16::from_le_bytes(bytes.get(8..10).context(short)?.try_into()?)))
    };
    let head = std::str::from_utf8(bytes.get(start..start + length).context(short)?)?;
    let data = &bytes[start + length..];
    let entry = |key: &str| {
        let rest = head.split_once(&format!("'{key}':"));
        rest.map(|(_, rest)| rest.trim_start()).with_context(|| format!("no {key} in its header"))
    };
    let kind = entry("descr")?;
    let size = match kind.get(..5) {
        Some("'<f4'") => 4,
        Some("'<f8'") => 8,
        _ => bail!("the array must be of type float32 or float64"),
    };
    let by_column = entry("fortran_order")?.starts_with("True");
    let shape = entry("shape")?.trim_start_matches('(').split(')').next().unwrap_or_default();
    let shape: Vec<usize> = shape.split(',').filter_map(|n| n.trim().parse().ok()).collect();
    let &[rows, width] = shape.as_slice() else {
        bail!("the array must have two dimensions, one row per body, not the shape {shape:?}");
    };
    let columns = by_position(width)?;
    ensure!(rows.checked_mul(width * size) == Some(data.len()), short);
    let value = |i: usize| match size {
        4 => f64::from(bytemuck::pod_read_unaligned::<f32>(&data[i * 4..][..4])),
        _ => bytemuck::pod_read_unaligned::<f64>(&data[i * 8..][..8]),
    };
    let row = |r: usize| {
        let mut values = MISSING;
        for k in columns.iter().flatten() {
            values[*k] = value(if by_column { k * rows + r } else { r * width + k });
        }
        body(&values)
    };
    Ok((0..rows).into_par_iter().map(row).collect())
}

/// Brings bodies into the shape the simulation wants: a unit system of their own size in which
/// G = 1, at rest around the origin, and a number that fills the GPU's blocks.
fn prepare(mut bodies: Vec<Body>, g: f64, softening: Option<f64>) -> Result<Setup> {
    let count = bodies.len();
    ensure!(count >= 2, "at least two bodies, please");
    ensure!(count <= MAX_BODIES as usize, "{count} bodies are too many; the limit is {MAX_BODIES}");
    if bodies.iter().all(|b| b.mass.is_nan()) {
        bodies.iter_mut().for_each(|b| b.mass = 1.0 / count as f64);
    }
    let bad = |b: &Body| !(b.pos.is_finite() && b.vel.is_finite() && b.mass.is_finite());
    if let Some(i) = bodies.iter().position(|b| bad(b) || b.mass < 0.0) {
        bail!("body {} has an infinite, undefined or negative value", i + 1);
    }
    ensure!(bodies.iter().any(|b| b.mass > 0.0), "at least one body needs a mass");

    to_rest_frame(&mut bodies);
    let mut radii: Vec<f64> = bodies.iter().map(|b| b.pos.length()).collect();
    radii.par_sort_unstable_by(f64::total_cmp);
    let length = [count / 2, count - 1].map(|k| radii[k]).into_iter().find(|r| *r > 0.0);
    let length = length.context("all bodies are at the same place")?;
    let mass = g * bodies.iter().map(|b| b.mass).sum::<f64>();
    // Not the obvious square root of a quotient, which can leave the range of numbers.
    let time = length * (length / mass).sqrt();
    let mut masses: Vec<f64> = bodies.iter().map(|b| b.mass).collect();
    let middle = *masses.select_nth_unstable_by(count / 2, f64::total_cmp).1;
    let heavy = |b: &Body| b.mass > 100.0 * middle && b.kind != Kind::Halo;
    let single = count <= FEW || bodies.iter().filter(|b| heavy(b)).count() <= FEW;
    let grouped = bodies.iter().any(|b| b.kind == Kind::Disk);
    bodies.par_iter_mut().enumerate().for_each(|(i, b)| {
        let landmark = single && (count <= FEW || heavy(b));
        if count <= FEW && !grouped && b.kind == Kind::Matter {
            (b.kind, b.origin) = (Kind::Disk, i as u32 % 8);
        }
        b.pos /= length;
        b.vel *= time / length;
        b.mass *= g / mass;
        let rank = radii.partition_point(|r| *r < b.pos.length() * length);
        b.shade = if landmark { LANDMARK } else { 0.02 + 0.9 * rank as f64 / count as f64 };
    });

    let eps = softening.map_or_else(|| suggest_softening(&mut bodies), |s| s / length);
    ensure!(
        (1e-9..1e3).contains(&eps),
        "the softening length does not suit bodies {length:.1e} from their centre"
    );
    let dt = suggest_step(&bodies, eps);
    let speed = (bodies.iter().map(|b| b.vel.length_squared()).sum::<f64>() / count as f64).sqrt();
    let visible = bodies.iter().filter(|b| b.kind != Kind::Halo).map(|b| b.pos.length());
    let mut visible: Vec<f64> = visible.collect();
    visible.par_sort_unstable_by(f64::total_cmp);
    let seen = visible.len().max(1);
    // Show nine tenths of what there is to see.
    let reach = visible.get(seen * 9 / 10).copied().filter(|r| *r > 0.0).unwrap_or(1.0);

    // Copies without mass or light fill up the last block. They do nothing but tag along.
    let missing = count.next_multiple_of(BLOCK).max(FEWEST) - count;
    for i in 0..missing {
        bodies.push(Body {
            mass: 0.0,
            kind: Kind::Halo,
            shade: FILLER,
            ..bodies[i * count / missing]
        });
    }
    let camera = (3.2 * reach as f32, 0.5, 1.0);
    let mut setup = finish(bodies, eps, dt, Units::File { length, time }, camera);
    setup.count = count;
    setup.masses = Masses::Any(setup.mass);
    if count <= FEW {
        setup.tolerance = 1e-4; // as good as exact, and still cheap
    }
    setup.glow = Some(Glow { light: setup.mass as f32 / seen as f32, speed: speed as f32 });
    setup.look = Look { coloring: Coloring::Origin, exposure: -1.0, ..Look::default() };
    Ok(setup)
}

/// Few bodies keep nearly all of their gravity. Many are a sample of something smooth, which calls
/// for a softening length that suits the distance between them.
pub(super) fn suggest_softening(bodies: &mut [Body]) -> f64 {
    if bodies.len() <= FEW {
        let pairs = (1..bodies.len()).flat_map(|i| (0..i).map(move |j| (i, j)));
        let distances = pairs.map(|(i, j)| bodies[i].pos.distance(bodies[j].pos));
        return 0.01 * distances.filter(|d| *d > 0.0).fold(f64::INFINITY, f64::min);
    }
    let grid = Grid::new(bodies.iter().map(|b| b.pos), DVec3::splat(0.5));
    bodies.par_sort_by_cached_key(|b| grid.key(b.pos));
    let mut spacing: Vec<f64> = bodies.par_chunks(GROUP as usize).map(mean_spacing).collect();
    let middle = spacing.len() / 2;
    // As in most of the built-in scenarios.
    0.6 * *spacing.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// A step that resolves the fastest orbits, about as finely as in the built-in scenarios. How fast bodies circle something follows from how
/// steeply its pull changes, the sum of `m / d^3` over whatever is around.
pub(super) fn suggest_step(bodies: &[Body], eps: f64) -> f64 {
    let mut rng = Rng::new(1, 0x57E9);
    let samples = 256.min(bodies.len());
    let picks: Vec<usize> = match bodies.len() {
        n if n <= samples => (0..n).collect(),
        n => (0..samples).map(|_| (rng.uniform() * n as f64) as usize).collect(),
    };
    let mut tides: Vec<f64> = picks
        .into_par_iter()
        .map(|i| {
            let tide = |b: &Body| {
                let d2 = b.pos.distance_squared(bodies[i].pos);
                if d2 > 0.0 { b.mass * (d2 + eps * eps).powf(-1.5) } else { 0.0 }
            };
            bodies.iter().map(tide).sum()
        })
        .collect();
    tides.sort_by(f64::total_cmp);
    // With few bodies, every orbit counts.
    let few = bodies.len() <= FEW;
    let steepest = tides[if few { samples - 1 } else { samples * 49 / 50 }];
    (if few { 0.02 } else { 0.15 }) / steepest.sqrt()
}
