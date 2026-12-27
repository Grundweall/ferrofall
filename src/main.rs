use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use ferrofall::scenario::file::Source;
use ferrofall::scenario::{Coloring, Scenario};
use ferrofall::sort::MAX_BODIES;
use ferrofall::{app, bench, film};

const HELP: &str = "\
Ferrofall: gravitational N-body simulation in real time, entirely on the GPU.

Usage:
  ferrofall [SCENARIO] [OPTIONS]               open the window
  ferrofall render [SCENARIO] -o FILE [...]    make a picture (.png) or a film (.mp4)
  ferrofall bench [SCENARIO] [OPTIONS]         measure speed and accuracy; without any
                                               arguments, a full report

Scenarios:
  merger    two disk galaxies collide (default)
  spiral    a single disk grows spiral arms
  group     five galaxies fall together
  shells    a dwarf galaxy dissolves into shells
  cosmic    the cosmic web, from z = 49 to today
  collapse  a cold sphere collapses
  plummer   a star cluster in equilibrium, as a test
  FILE      your own bodies: a table of x y z vx vy vz mass, one body per line, as text
            (.csv, .txt) or as a NumPy array (.npy)

Options:
  -n, --bodies N       number of bodies, such as 65536, 256k or 4M [1M]
      --tolerance X    worst-case error of an interaction [0.5; cosmic 0.02]
      --dt X           time step relative to the scenario's own [1]
      --seed N         another realisation of the same scenario [1]

For a FILE:
      --G X            the gravitational constant in its units [1]
      --softening X    distance in its units below which gravity weakens [automatic]

Window:
      --max-rate X     steps per second at most [60]
      --fullscreen
      --capture FILE   save the window as a PNG after some time and quit
      --after SECONDS  that time [10]

Render:
  -o, --output FILE
      --size WxH       [1920x1080]
      --skip N         steps before the first frame [0]
      --frames N       [600]
      --stride X       steps per frame; may be a fraction [1]
      --fps N          [60]
      --color MODE     stars, origin, speed or density
      --zoom X         magnification [1]
      --rotate X       degrees per second [0]
";

/// Command-line arguments, removed as they are understood.
struct Args(Vec<String>);

impl Args {
    fn flag(&mut self, names: &[&str]) -> bool {
        let found = self.0.iter().position(|a| names.contains(&a.as_str()));
        found.map(|i| self.0.remove(i)).is_some()
    }

    /// The value of `--name value` or `--name=value`.
    fn text(&mut self, names: &[&str]) -> Result<Option<String>> {
        let name = |a: &str| a.split('=').next().is_some_and(|a| names.contains(&a));
        let Some(i) = self.0.iter().position(|a| name(a)) else { return Ok(None) };
        let arg = self.0.remove(i);
        if let Some((_, value)) = arg.split_once('=') {
            return Ok(Some(value.into()));
        }
        ensure!(i < self.0.len(), "{arg} needs a value");
        Ok(Some(self.0.remove(i)))
    }

    fn parse<T: FromStr>(&mut self, names: &[&str]) -> Result<Option<T>> {
        let Some(text) = self.text(names)? else { return Ok(None) };
        let value = text.parse().ok();
        Ok(Some(value.with_context(|| format!("{}: cannot make sense of {text:?}", names[0]))?))
    }

    fn within(&mut self, name: &str, low: f64, high: f64) -> Result<Option<f64>> {
        let value = self.parse::<f64>(&[name])?;
        if let Some(x) = value {
            ensure!((low..=high).contains(&x), "{name} must lie between {low} and {high}");
        }
        Ok(value)
    }

    fn bodies(&mut self) -> Result<Option<usize>> {
        let Some(text) = self.text(&["-n", "--bodies"])? else { return Ok(None) };
        let unit = match text.chars().last() {
            Some('k' | 'K') => 1024.0,
            Some('m' | 'M') => 1048576.0,
            _ => 1.0,
        };
        let digits = text.trim_end_matches(['k', 'K', 'm', 'M']);
        let Ok(count) = digits.parse::<f64>() else { bail!("-n: cannot make sense of {text:?}") };
        // The renderer deals the bodies out in equal shares.
        let n = ((count * unit / 1024.0).round() * 1024.0) as usize;
        ensure!((4096..=MAX_BODIES as usize).contains(&n), "between 4k and 16M bodies, please");
        Ok(Some(n))
    }

    /// Takes the scenario, which must be all that is left.
    fn scenario(mut self, bodies: Option<usize>) -> Result<Scenario> {
        let mut positive = |name: &str| -> Result<Option<f64>> {
            let value = self.parse::<f64>(&[name])?;
            ensure!(value.is_none_or(|x| x > 0.0 && x.is_finite()), "{name} must be positive");
            Ok(value)
        };
        let (g, softening) = (positive("--G")?, positive("--softening")?);
        let unknown = self.0.iter().find(|a| a.starts_with('-')).or(self.0.get(1));
        if let Some(unknown) = unknown {
            bail!("unexpected argument {unknown:?}; see --help");
        }
        let name = self.0.first().map_or(Scenario::Merger.slug(), |name| name.as_str());
        let known = Scenario::ALL.into_iter().find(|s| s.slug() == name);
        if let Some(scenario) = known {
            ensure!(g.is_none() && softening.is_none(), "--G and --softening are for files only");
            return Ok(scenario);
        }
        let path = Path::new(name);
        let is_file = path.extension().is_some() || path.exists();
        ensure!(is_file, "no scenario or file called {name:?}; see --help");
        ensure!(bodies.is_none(), "-n does not apply to a file, which has all its bodies");
        let source = Source::new(path, g.unwrap_or(1.0), softening);
        // There is only one, and it stays in use to the end.
        Ok(Scenario::File(Box::leak(Box::new(source))))
    }
}

fn main() -> Result<()> {
    env_logger::init();
    let mut args = Args(std::env::args().skip(1).collect());
    if args.flag(&["-h", "--help"]) {
        print!("{HELP}");
        return Ok(());
    }
    let command = args.0.first().cloned().unwrap_or_default();
    if matches!(command.as_str(), "render" | "bench") {
        args.0.remove(0);
    }
    let bodies = args.bodies()?;
    let tolerance = args.within("--tolerance", 1e-5, 10.0)?.map(|x| x as f32);
    if command == "bench" {
        if args.0.is_empty() && bodies.is_none() && tolerance.is_none() {
            return bench::report();
        }
        return bench::run(args.scenario(bodies)?, bodies, tolerance);
    }
    let wanted = bodies;
    let bodies = bodies.unwrap_or(1 << 20);
    let dt_scale = args.within("--dt", 0.01, 10.0)?;
    let seed = args.parse(&["--seed"])?.unwrap_or(1);

    if command == "render" {
        let output = args.text(&["-o", "--output"])?.context("render needs -o FILE")?;
        let output = PathBuf::from(output);
        let kind = output.extension().and_then(|e| e.to_str()).unwrap_or_default();
        ensure!(matches!(kind, "png" | "mp4" | "mkv" | "mov"), "-o: name a .png or .mp4 file");
        let size = args.text(&["--size"])?.unwrap_or("1920x1080".into());
        let size = size.split_once('x').and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?]));
        let size = size.filter(|s: &[u32; 2]| s.iter().all(|x| (16..=8192).contains(x)));
        let coloring = match args.text(&["--color"])? {
            Some(name) => {
                let known =
                    Coloring::ALL.into_iter().find(|c| c.name().eq_ignore_ascii_case(&name));
                Some(known.with_context(|| format!("no colour mode called {name:?}"))?)
            }
            None => None,
        };
        let film = film::Film {
            bodies,
            seed,
            tolerance,
            dt_scale,
            output,
            size: size.context("--size wants something like 1920x1080")?,
            skip: args.parse(&["--skip"])?.unwrap_or(0),
            frames: args.parse(&["--frames"])?.unwrap_or(600).max(1),
            stride: args.within("--stride", 0.0, 1000.0)?.unwrap_or(1.0),
            fps: args.within("--fps", 1.0, 240.0)?.unwrap_or(60.0) as u32,
            coloring,
            zoom: args.within("--zoom", 0.05, 200.0)?.unwrap_or(1.0) as f32,
            rotate: args.within("--rotate", -360.0, 360.0)?.unwrap_or(0.0) as f32,
            scenario: args.scenario(wanted)?,
        };
        return film::render(&film);
    }

    let after = args.within("--after", 0.0, 3600.0)?.unwrap_or(10.0);
    let options = app::Options {
        bodies,
        seed,
        tolerance,
        dt_scale,
        max_rate: args.within("--max-rate", 0.1, 1e4)?.unwrap_or(60.0),
        fullscreen: args.flag(&["--fullscreen"]),
        capture: args.text(&["--capture"])?.map(|path| (PathBuf::from(path), after)),
        scenario: args.scenario(wanted)?,
    };
    app::run(options)
}
