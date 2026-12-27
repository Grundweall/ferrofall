//! Speed and accuracy figures for the machine at hand.

use std::time::{Duration, Instant};

use anyhow::Result;

use crate::direct::ErrorStats;
use crate::gpu::{Gpu, Profiler};
use crate::scenario::Scenario;
use crate::sim::{Costs, Simulation};
use crate::ui::grouped;

const WARM_UP: Duration = Duration::from_millis(1500);
const MEASURE: Duration = Duration::from_millis(3500);
/// Comparisons with direct summation, 512 bodies each. One alone would leave the 99 % limit to its
/// five worst bodies.
const SAMPLES: usize = 8;

/// One scenario, in one size or in a series of them.
pub fn run(scenario: Scenario, bodies: Option<usize>, tolerance: Option<f32>) -> Result<()> {
    let gpu = start()?;
    header(scenario.name());
    if let Scenario::File(_) = scenario {
        return row(&gpu, scenario.slug(), scenario, 0, tolerance);
    }
    for n in bodies.map_or(vec![1 << 16, 1 << 18, 1 << 20, 1 << 22], |n| vec![n]) {
        row(&gpu, &grouped(n as u64), scenario, n, tolerance)?;
    }
    Ok(())
}

/// Everything there is to know about a machine, in about three minutes.
pub fn report() -> Result<()> {
    let gpu = start()?;
    header("Bodies");
    for k in [16, 18, 20, 22, 23, 24] {
        row(&gpu, &grouped(1 << k), Scenario::Merger, 1 << k, None)?;
    }
    header("Tolerance");
    for tolerance in [2.0, 0.5, 0.1, 0.02, 4e-3, 1e-3] {
        row(&gpu, &tolerance.to_string(), Scenario::Merger, 1 << 20, Some(tolerance))?;
    }
    header("Scenario");
    for scenario in Scenario::ALL {
        row(&gpu, scenario.name(), scenario, 1 << 20, None)?;
    }
    Ok(())
}

fn start() -> Result<Gpu> {
    let gpu = Gpu::headless()?;
    let info = &gpu.info;
    println!("{} ({}, {} {})", info.name, info.backend, info.driver, info.driver_info);
    println!("GPU milliseconds per step; force errors relative to direct summation");
    Ok(gpu)
}

/// The tables are Markdown.
fn header(subject: &str) {
    println!(
        "\n| {subject:<18} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} |",
        "sort", "tree", "walk", "far", "near", "other", "step", "steps/s", "median", "99 %",
    );
    println!("|{:-<20}|{}", ":", "-------:|".repeat(6) + &"--------:|".repeat(4));
}

fn row(gpu: &Gpu, label: &str, scenario: Scenario, n: usize, tolerance: Option<f32>) -> Result<()> {
    let setup = scenario.build(n, 1)?;
    let mut sim = Simulation::new(gpu, &setup);
    sim.accuracy.tolerance = tolerance.unwrap_or(setup.tolerance);
    let mut prof = Profiler::new(gpu);
    let run_for = |sim: &mut Simulation, prof: &mut Profiler, time: Duration| {
        let (start, steps) = (Instant::now(), sim.steps());
        while start.elapsed() < time {
            sim.run(gpu, prof, 4);
        }
        (sim.steps() - steps) as f64 / start.elapsed().as_secs_f64()
    };
    run_for(&mut sim, &mut prof, WARM_UP);
    let (before, first) = (sim.spent, sim.steps());
    let rate = run_for(&mut sim, &mut prof, MEASURE);
    let steps = (sim.steps() - first) as f64;
    let per_step = |of: fn(&Costs) -> f64| (of(&sim.spent) - of(&before)) / steps;
    let [sort, tree, walk, far, near, other] = [
        per_step(|c| c.sort),
        per_step(|c| c.tree),
        per_step(|c| c.walk),
        per_step(|c| c.far),
        per_step(|c| c.near),
        per_step(|c| c.strays + c.integrate + c.measure),
    ];
    let step = sort + tree + walk + far + near + other;

    let mut errors = Vec::new();
    for _ in 0..SAMPLES {
        sim.monitor.verification = None;
        sim.monitor.request_verification();
        while sim.monitor.verification.is_none() {
            sim.run(gpu, &mut prof, 1);
        }
        errors.extend(sim.monitor.verification.take().expect("just waited for it").errors);
    }
    let errors = ErrorStats::new(errors);
    println!(
        "| {label:<18} | {sort:>6.2} | {tree:>6.2} | {walk:>6.2} | {far:>6.2} | {near:>6.2} | {other:>6.2} | {step:>7.2} | {rate:>7.1} | {:>7.1e} | {:>7.1e} |",
        errors.median, errors.p99,
    );
    Ok(())
}
