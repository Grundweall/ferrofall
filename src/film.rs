//! Pictures and films made without a window.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, bail};

use crate::camera::Camera;
use crate::gpu::{Gpu, Profiler};
use crate::render::{Offscreen, Picture, Renderer, Shot};
use crate::scenario::{Coloring, Scenario};
use crate::sim::Simulation;

pub struct Film {
    pub scenario: Scenario,
    pub bodies: usize,
    pub seed: u64,
    pub tolerance: Option<f32>,
    pub dt_scale: Option<f64>,
    /// A still if this ends in `.png`, otherwise anything ffmpeg can write.
    pub output: PathBuf,
    pub size: [u32; 2],
    /// Steps before the first frame.
    pub skip: u64,
    pub frames: u32,
    /// Steps per frame; fractions show the motion within a step.
    pub stride: f64,
    pub fps: u32,
    pub coloring: Option<Coloring>,
    /// Magnification relative to the scenario's own view.
    pub zoom: f32,
    /// Degrees per second.
    pub rotate: f32,
}

pub fn render(film: &Film) -> Result<()> {
    let gpu = Gpu::headless()?;
    let setup = film.scenario.build(film.bodies, film.seed)?;
    let mut sim = Simulation::new(&gpu, &setup);
    if let Some(tolerance) = film.tolerance {
        sim.accuracy.tolerance = tolerance;
    }
    if let Some(scale) = film.dt_scale {
        sim.dt_scale = scale;
    }
    let mut prof = Profiler::new(&gpu);
    sim.run(&gpu, &mut prof, film.skip);

    let mut renderer = Renderer::new(&gpu, Offscreen::FORMAT, &sim, &setup);
    let target = Offscreen::new(&gpu, film.size);
    let mut look = setup.look;
    look.coloring = film.coloring.unwrap_or(look.coloring);
    let mut camera = Camera::new(setup.camera);
    camera.zoom(film.zoom.ln());
    camera.update(1e3);
    camera.spin = film.rotate.to_radians();

    let mut draw = |sim: &Simulation, camera: &Camera, moment: f64, dt: f32| {
        let mut enc = gpu.encoder("film");
        let shot = Shot { size: film.size, drift: sim.view_drift(moment), dt };
        let mut untimed = Profiler::disabled();
        renderer.draw(&gpu, &mut enc, &mut untimed, sim, camera, &look, &shot);
        renderer.develop(&mut enc, &mut untimed, &target.view);
        target.encode_copy(&mut enc);
        gpu.queue.submit([enc.finish()]);
        target.read(&gpu)
    };
    if film.output.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        draw(&sim, &camera, film.skip as f64, 1e3).save_png(&film.output)?;
        println!("{}: step {}", film.output.display(), sim.steps());
        return Ok(());
    }

    let mut encoder = Encoder::start(film)?;
    let dt = 1.0 / film.fps as f32;
    for frame in 0..film.frames {
        let moment = film.skip as f64 + f64::from(frame) * film.stride;
        let steps = moment.ceil() as u64;
        sim.run(&gpu, &mut prof, steps.saturating_sub(sim.steps()));
        camera.update(dt);
        encoder.write(&draw(&sim, &camera, moment, if frame == 0 { 1e3 } else { dt }))?;
        if (frame + 1) % 10 == 0 || frame + 1 == film.frames {
            print!("\r{} of {} frames, step {steps}", frame + 1, film.frames);
            std::io::stdout().flush()?;
        }
    }
    println!();
    encoder.finish()
}

/// An ffmpeg process that takes raw pictures.
struct Encoder(Child);

impl Encoder {
    fn start(film: &Film) -> Result<Self> {
        let [w, h] = film.size;
        if w % 2 == 1 || h % 2 == 1 {
            bail!("video needs an even width and height, not {w}x{h}");
        }
        let child = Command::new("ffmpeg")
            .args(["-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args(["-s", &format!("{w}x{h}"), "-r", &film.fps.to_string(), "-i", "-"])
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv"])
            .args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
            .args(["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p"])
            .args(["-movflags", "+faststart"])
            .arg(&film.output)
            .stdin(Stdio::piped())
            .spawn()
            .context("films need the ffmpeg program; use a .png output for a still")?;
        Ok(Self(child))
    }

    fn write(&mut self, picture: &Picture) -> Result<()> {
        let pipe = self.0.stdin.as_mut().expect("opened as a pipe");
        pipe.write_all(&picture.rgb).context("ffmpeg stopped early")
    }

    fn finish(mut self) -> Result<()> {
        drop(self.0.stdin.take());
        let status = self.0.wait()?;
        anyhow::ensure!(status.success(), "ffmpeg failed: {status}");
        Ok(())
    }
}
