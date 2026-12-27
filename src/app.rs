//! The window: frame loop, input, and switching between scenarios.
//!
//! Every frame draws first and then hands the rest of the display interval to the simulation, so
//! the picture stays fluid whatever a step costs. Nothing here ever waits for the GPU except the
//! swapchain itself.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Fullscreen, Window, WindowId};

use crate::camera::Camera;
use crate::gpu::{Gpu, Profiler};
use crate::pace::{DisplayClock, Pacer};
use crate::render::{Capture, Look, Renderer, Shot};
use crate::scenario::{Scenario, Setup};
use crate::sim::Simulation;
use crate::ui::{self, Action, Controls, Overlay, Status, World};

/// Seconds between comparisons with direct summation.
const VERIFY_EVERY: Duration = Duration::from_secs(4);
const MESSAGE_TIME: Duration = Duration::from_secs(4);
/// How long to keep drawing after the last change, for everything to settle.
const LINGER: Duration = Duration::from_secs(3);
/// Radians per second.
const ROTATION: f32 = 0.06;

pub struct Options {
    pub scenario: Scenario,
    pub bodies: usize,
    pub seed: u64,
    /// Override what the scenario suggests.
    pub tolerance: Option<f32>,
    pub dt_scale: Option<f64>,
    pub max_rate: f64,
    pub fullscreen: bool,
    /// Save the whole window here after some seconds, then quit.
    pub capture: Option<(PathBuf, f64)>,
}

/// Opens the window and runs until it is closed.
pub fn run(options: Options) -> Result<()> {
    let event_loop = EventLoop::new().context("no display to open a window on")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App { options, session: None, result: Ok(()) };
    event_loop.run_app(&mut app)?;
    app.result
}

struct App {
    options: Options,
    session: Option<Session>,
    result: Result<()>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.session.is_none() {
            match Session::new(event_loop, &self.options) {
                Ok(session) => self.session = Some(session),
                Err(e) => {
                    self.result = Err(e);
                    event_loop.exit();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(session) = &mut self.session else { return };
        let _ = session.input.on_window_event(&session.screen.window, &event);
        session.changed();
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                session.screen.resize([size.width, size.height]);
                session.pacer.excuse();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(session) = &mut self.session else { return };
        if session.idle() {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        match session.frame() {
            Ok(true) => {}
            Ok(false) => event_loop.exit(),
            Err(e) => {
                self.result = Err(e);
                event_loop.exit();
            }
        }
    }
}

/// The window and its swapchain.
struct Screen {
    window: Arc<Window>,
    gpu: Gpu,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

impl Screen {
    fn new(event_loop: &ActiveEventLoop, fullscreen: bool) -> Result<Self> {
        let attributes = Window::default_attributes()
            .with_title("Ferrofall")
            .with_inner_size(LogicalSize::new(1600, 1000))
            .with_fullscreen(fullscreen.then_some(Fullscreen::Borderless(None)));
        let window = Arc::new(event_loop.create_window(attributes)?);

        let display = Box::new(event_loop.owned_display_handle());
        let options = wgpu::InstanceDescriptor::new_with_display_handle_from_env(display);
        let instance = Gpu::instance(options);
        let surface = instance.create_surface(window.clone())?;
        let gpu = Gpu::new(instance, Some(&surface))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&gpu.adapter);
        // The renderer encodes sRGB itself, and egui blends in that space too.
        let plain = |f: &&wgpu::TextureFormat| {
            matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm)
        };
        let format = caps.formats.iter().find(plain).or(caps.formats.first());
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .context("the GPU cannot draw to this window")?;
        config.format = *format.context("the window offers no pixel format")?;
        config.view_formats.clear();
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.usage |= wgpu::TextureUsages::COPY_SRC & caps.usages;
        surface.configure(&gpu.device, &config);
        Ok(Self { window, gpu, surface, config })
    }

    fn resize(&mut self, [width, height]: [u32; 2]) {
        if width > 0 && height > 0 && [width, height] != self.size() {
            (self.config.width, self.config.height) = (width, height);
            self.surface.configure(&self.gpu.device, &self.config);
        }
    }

    fn size(&self) -> [u32; 2] {
        [self.config.width, self.config.height]
    }

    /// The image to draw to, unless there is no point in drawing now.
    fn acquire(&self) -> Result<Option<wgpu::SurfaceTexture>> {
        use wgpu::CurrentSurfaceTexture::{
            Lost, Occluded, Outdated, Suboptimal, Success, Timeout, Validation,
        };
        Ok(match self.surface.get_current_texture() {
            Success(texture) => Some(texture),
            Suboptimal(texture) => {
                drop(texture);
                self.surface.configure(&self.gpu.device, &self.config);
                None
            }
            Outdated | Lost => {
                self.surface.configure(&self.gpu.device, &self.config);
                None
            }
            Timeout | Occluded => None,
            Validation => anyhow::bail!("the window's surface became invalid"),
        })
    }

    /// Milliseconds between refreshes of the display the window is on.
    fn refresh(&self) -> f64 {
        let monitor = self.window.current_monitor();
        let rate = monitor.and_then(|m| m.refresh_rate_millihertz()).filter(|r| *r > 0);
        1e6 / f64::from(rate.unwrap_or(60_000))
    }

    fn toggle_fullscreen(&self) {
        let on = self.window.fullscreen().is_none();
        self.window.set_fullscreen(on.then_some(Fullscreen::Borderless(None)));
    }
}

/// The number of a request, and what came of it.
type Loaded = (u64, Scenario, Result<Setup>);

/// Initial conditions made on another thread.
struct Loader {
    sender: Sender<Loaded>,
    receiver: Receiver<Loaded>,
    /// Number of the latest request; earlier ones are stale.
    ticket: u64,
    busy: Option<String>,
}

impl Loader {
    fn new() -> Self {
        let (sender, receiver) = channel();
        Self { sender, receiver, ticket: 0, busy: None }
    }

    fn request(&mut self, controls: &Controls) {
        self.ticket += 1;
        let (scenario, n, seed) = (controls.scenario, controls.bodies, controls.seed);
        let (ticket, sender) = (self.ticket, self.sender.clone());
        std::thread::spawn(move || {
            // Nobody listens any more if the window was closed meanwhile.
            let _ = sender.send((ticket, scenario, scenario.build(n, seed)));
        });
        self.busy = Some(match scenario {
            Scenario::File(source) => format!("Reading {} \u{2026}", source.name),
            _ => {
                let what =
                    if scenario == Scenario::Cosmic { "a universe" } else { scenario.name() };
                format!("Preparing {what} with {} bodies \u{2026}", ui::grouped(n as u64))
            }
        });
    }

    fn receive(&mut self) -> Option<(Scenario, Result<Setup>)> {
        let latest = self.receiver.try_iter().filter(|(t, ..)| *t == self.ticket).last();
        let (_, scenario, setup) = latest?;
        self.busy = None;
        Some((scenario, setup))
    }
}

/// A scenario being played.
struct Run {
    scenario: Scenario,
    setup: Setup,
    sim: Simulation,
    renderer: Renderer,
    camera: Camera,
    look: Look,
    clock: DisplayClock,
    /// While paused, run until this many steps are complete.
    step_to: u64,
    /// Time of the next comparison with direct summation.
    verify_at: Instant,
    /// Seconds since the picture on display was drawn.
    picture_age: f32,
}

/// What a frame brought to the screen.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shown {
    Picture,
    /// The previous picture with a fresh interface.
    Repeat,
    Nothing,
}

struct Session {
    screen: Screen,
    input: egui_winit::State,
    painter: egui_wgpu::Renderer,
    prof: Profiler,
    pacer: Pacer,
    controls: Controls,
    status: Status,
    loader: Loader,
    run: Option<Run>,
    message_until: Instant,
    active_until: Instant,
    last_frame: Instant,
    fps: f64,
    /// Accuracy settings for the first scenario.
    tolerance: Option<f32>,
    dt_scale: Option<f64>,
    capture: Option<(PathBuf, Instant)>,
    /// Time to close the window.
    done: bool,
}

impl Session {
    fn new(event_loop: &ActiveEventLoop, options: &Options) -> Result<Self> {
        let screen = Screen::new(event_loop, options.fullscreen)?;
        let gpu = &screen.gpu;
        let ctx = egui::Context::default();
        ctx.options_mut(|o| o.max_passes = std::num::NonZeroUsize::MIN);
        ui::set_style(&ctx);
        let input = egui_winit::State::new(
            ctx,
            egui::ViewportId::ROOT,
            &screen.window,
            Some(screen.window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let painter =
            egui_wgpu::Renderer::new(&gpu.device, screen.config.format, Default::default());
        let mut session = Self {
            input,
            painter,
            prof: Profiler::new(gpu),
            pacer: Pacer::new(screen.refresh()),
            controls: Controls {
                scenario: options.scenario,
                file: match options.scenario {
                    Scenario::File(source) => Some(source),
                    _ => None,
                },
                bodies: options.bodies,
                seed: options.seed,
                paused: false,
                max_rate: options.max_rate,
                rotate: false,
                overlay: Overlay::Panels,
            },
            status: Status {
                adapter: gpu.info.name.clone(),
                timed: gpu.has_timestamps(),
                ..Default::default()
            },
            loader: Loader::new(),
            run: None,
            message_until: Instant::now(),
            active_until: Instant::now() + LINGER,
            last_frame: Instant::now(),
            fps: 0.0,
            tolerance: options.tolerance,
            dt_scale: options.dt_scale,
            capture: options
                .capture
                .clone()
                .map(|(path, after)| (path, Instant::now() + Duration::from_secs_f64(after))),
            done: false,
            screen,
        };
        session.loader.request(&session.controls);
        Ok(session)
    }

    fn say(&mut self, message: String) {
        self.status.message = Some(message);
        self.message_until = Instant::now() + MESSAGE_TIME;
    }

    /// Something happened that may show.
    fn changed(&mut self) {
        self.active_until = Instant::now() + LINGER;
    }

    /// True if drawing another frame would only repeat the last one.
    fn idle(&self) -> bool {
        let now = Instant::now();
        let stepping = self.run.as_ref().is_some_and(|r| r.sim.steps() < r.step_to);
        let still = self.controls.paused && !self.controls.rotate && !stepping;
        still
            && self.loader.busy.is_none()
            && now > self.active_until
            && now > self.message_until
            && self.capture.is_none()
    }

    /// Starts playing a scenario, reusing the look and the view where that makes sense.
    fn begin(&mut self, scenario: Scenario, setup: Setup) {
        let gpu = &self.screen.gpu;
        // Timings of the old run would mislead the new one's scheduler.
        gpu.wait();
        self.prof.collect();
        self.pacer.excuse();

        let started = Instant::now();
        let (mut camera, mut look) = (Camera::new(setup.camera), setup.look);
        let mut renderer = None;
        if let Some(old) = self.run.take() {
            // The same scene at another resolution should look the same.
            if old.scenario == scenario {
                (camera, look) = (old.camera, old.look);
                if let Scenario::File(_) = scenario {
                    self.tolerance = Some(old.sim.accuracy.tolerance);
                    self.dt_scale = Some(old.sim.dt_scale);
                }
            }
            renderer = Some(old.renderer);
        }
        let mut sim = Simulation::new(gpu, &setup);
        let renderer = match renderer {
            Some(mut renderer) => {
                renderer.set_scene(gpu, &sim, &setup);
                renderer
            }
            None => Renderer::new(gpu, self.screen.config.format, &sim, &setup),
        };
        log::info!("{} set up in {:.0?}", scenario.name(), started.elapsed());
        self.screen.window.set_title(&format!("{} \u{2013} Ferrofall", scenario.name()));
        if let Some(tolerance) = self.tolerance.take() {
            sim.accuracy.tolerance = tolerance;
        }
        if let Some(scale) = self.dt_scale.take() {
            sim.dt_scale = scale;
        }
        self.run = Some(Run {
            scenario,
            camera,
            look,
            setup,
            sim,
            renderer,
            clock: DisplayClock::new(),
            step_to: 0,
            verify_at: Instant::now(),
            picture_age: 0.0,
        });
        self.controls.paused = false;
    }

    fn act(&mut self, action: Action) {
        match action {
            Action::Load => self.loader.request(&self.controls),
            Action::Restart if matches!(self.controls.scenario, Scenario::File(_)) => {
                self.loader.request(&self.controls);
            }
            Action::Restart => {
                if let Some(run) = &mut self.run {
                    let gpu = &self.screen.gpu;
                    gpu.wait();
                    self.prof.collect();
                    self.pacer.excuse();
                    let old = std::mem::replace(&mut run.sim, Simulation::new(gpu, &run.setup));
                    run.sim.accuracy = old.accuracy;
                    run.sim.dt_scale = old.dt_scale;
                    run.sim.costs = old.costs;
                    run.renderer.set_scene(gpu, &run.sim, &run.setup);
                    run.clock = DisplayClock::new();
                    run.step_to = 0;
                    run.verify_at = Instant::now();
                    self.controls.paused = false;
                }
            }
            Action::Step => {
                if let Some(run) = &mut self.run {
                    run.step_to = run.sim.steps() + 1;
                }
            }
            Action::Screenshot => {}
            Action::Fullscreen => self.screen.toggle_fullscreen(),
            Action::LeaveFullscreen => self.screen.window.set_fullscreen(None),
            Action::Quit => self.done = true,
        }
    }

    /// Draws one frame and simulates for the rest of its time. Returns false to quit.
    fn frame(&mut self) -> Result<bool> {
        let now = Instant::now();
        let elapsed = (now - self.last_frame).as_secs_f64() * 1e3;
        self.last_frame = now;
        self.pacer.set_refresh(self.screen.refresh());
        let smooth = self.pacer.snap(elapsed).min(100.0);
        self.fps += (1e3 / elapsed.max(0.1) - self.fps) * (elapsed / 500.0).min(1.0);

        self.screen.gpu.device.poll(wgpu::PollType::Poll)?;
        for passes in self.prof.collect() {
            let drawing = |label: &str| matches!(label, "splats" | "post" | "interface");
            let ms: f64 = passes.iter().filter(|p| drawing(p.label)).map(|p| p.ms).sum();
            if ms > 0.0 {
                self.pacer.drew(passes.iter().any(|p| p.label == "splats"), ms);
            }
            if let Some(run) = &mut self.run {
                run.sim.learn(&passes);
            }
        }
        if let Some((scenario, setup)) = self.loader.receive() {
            match setup {
                Ok(setup) => self.begin(scenario, setup),
                Err(e) if self.run.is_none() => return Err(e),
                Err(e) => self.say(format!("{e:#}")),
            }
        }

        let shown = self.draw(smooth)?;
        self.simulate(elapsed, smooth, shown == Shown::Picture);
        if shown == Shown::Nothing {
            // Without a swapchain to pace us, let the GPU do it.
            self.screen.gpu.wait();
        }
        Ok(!self.done)
    }

    /// Lets the simulation work for what is left of the display interval. `picture` says whether
    /// this frame had a new one, which takes most of the time that drawing needs.
    fn simulate(&mut self, elapsed: f64, smooth: f64, picture: bool) {
        let Some(run) = &mut self.run else { return };
        let gpu = &self.screen.gpu;
        let controls = &mut self.controls;
        if Instant::now() > run.verify_at && !run.sim.monitor.verification_pending() {
            run.verify_at = Instant::now() + VERIFY_EVERY;
            run.sim.monitor.request_verification();
        }

        let before = run.sim.time();
        let cost = run.sim.step_cost();
        log::trace!(
            "headroom {:.3}, {} refreshes per picture, {elapsed:.2} ms between frames, step {}",
            self.pacer.headroom(),
            self.pacer.intervals(),
            run.sim.steps()
        );
        let (max_rate, max_steps) =
            if controls.paused { (f64::INFINITY, 1) } else { (controls.max_rate, u32::MAX) };
        if !controls.paused || run.sim.steps() < run.step_to {
            self.active_until = Instant::now() + LINGER;
            let budget = self.pacer.budget(elapsed, picture, cost, max_rate);
            if budget > 0.0 {
                let spent = run.sim.advance(gpu, &mut self.prof, budget, max_steps);
                self.pacer.spent(spent, cost);
            }
        } else {
            self.pacer.rest();
        }
        if controls.paused {
            run.clock.settle(smooth * 1e-3, run.sim.steps());
        } else {
            run.clock.tick(smooth * 1e-3, run.sim.view_step(), run.sim.steps());
        }
        if run.sim.cosmology().is_some() && before < 1.0 && run.sim.time() >= 1.0 {
            controls.paused = true;
            self.say("This is today. Press space to go on into the future.".into());
        }
    }

    /// Draws the picture, if it is time for a new one, and the interface.
    fn draw(&mut self, elapsed: f64) -> Result<Shown> {
        self.status.fps = self.fps / f64::from(self.pacer.intervals());
        self.status.picture_ms = self.pacer.picture_ms;
        self.status.steps_per_second = self.run.as_ref().map_or(0.0, |r| r.clock.rate);
        self.status.busy = self.loader.busy.clone();
        if Instant::now() > self.message_until {
            self.status.message = None;
        }

        let Some(texture) = self.screen.acquire()? else { return Ok(Shown::Nothing) };
        let view = texture.texture.create_view(&Default::default());
        let Screen { window, gpu, config, .. } = &self.screen;
        let size = [config.width, config.height];

        let ctx = self.input.egui_ctx().clone();
        let raw = self.input.take_egui_input(window);
        let mut actions = Vec::new();
        let output = ctx.run_ui(raw, |ui| {
            let world = self.run.as_mut().map(|run| World {
                setup: &run.setup,
                sim: &mut run.sim,
                camera: &mut run.camera,
                look: &mut run.look,
                shown: run.clock.shown,
            });
            actions = ui::show(ui, &mut self.controls, world, &self.status);
        });
        self.input.handle_platform_output(window, output.platform_output);

        let mut enc = gpu.encoder("frame");
        self.prof.begin();
        let mut shown = Shown::Repeat;
        match &mut self.run {
            Some(run) => {
                let dt = (elapsed * 1e-3) as f32;
                run.camera.spin = if self.controls.rotate { ROTATION } else { 0.0 };
                run.camera.update(dt);
                run.picture_age += dt;
                if self.pacer.picture_due() || run.renderer.size() != Some(size) {
                    shown = Shown::Picture;
                    let drift = run.sim.view_drift(run.clock.shown);
                    let shot = Shot { size, drift, dt: std::mem::take(&mut run.picture_age) };
                    let (prof, sim) = (&mut self.prof, &run.sim);
                    run.renderer.draw(gpu, &mut enc, prof, sim, &run.camera, &run.look, &shot);
                }
                run.renderer.develop(&mut enc, &mut self.prof, &view);
            }
            None => clear(&mut enc, &view),
        }

        // A picture for keeps has no interface on it, but a scheduled capture shows everything.
        let copy = |enc: &mut wgpu::CommandEncoder| {
            let capture = Capture::new(gpu, size, config.format);
            capture.encode(enc, &texture.texture);
            capture
        };
        let can_copy = config.usage.contains(wgpu::TextureUsages::COPY_SRC);
        let still = (can_copy && actions.contains(&Action::Screenshot)).then(|| copy(&mut enc));

        let mut textures = output.textures_delta;
        for (id, deltas) in textures.set.drain() {
            for delta in &deltas {
                self.painter.update_texture(&gpu.device, &gpu.queue, id, delta);
            }
        }
        let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
        let descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: output.pixels_per_point,
        };
        let extra =
            self.painter.update_buffers(&gpu.device, &gpu.queue, &mut enc, &jobs, &descriptor);
        {
            let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("interface"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.prof.render_timestamps("interface"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.painter.render(&mut pass.forget_lifetime(), &jobs, &descriptor);
        }
        let due = self.capture.take_if(|(_, at)| Instant::now() > *at);
        let scheduled = due.map(|(path, _)| (path, copy(&mut enc)));
        self.prof.resolve(&mut enc);
        gpu.queue.submit(extra.into_iter().chain([enc.finish()]));
        self.prof.submitted();
        window.pre_present_notify();
        gpu.queue.present(texture);
        for id in textures.free.drain() {
            self.painter.free_texture(&id);
        }

        if let Some((path, capture)) = scheduled {
            capture.read(gpu).save_png(&path)?;
            self.done = true;
        }
        if let (Some(capture), Some(run)) = (still, &self.run) {
            let name = format!("ferrofall-{}-{:06}.png", run.scenario.slug(), run.sim.steps());
            let picture = capture.read(gpu);
            let message = match picture.save_png(name.as_ref()) {
                Ok(()) => format!("Saved {name}"),
                Err(e) => format!("Could not save the picture: {e}"),
            };
            self.say(message);
            self.pacer.excuse();
        }
        for action in actions {
            self.act(action);
        }
        Ok(shown)
    }
}

/// Black, for when there is nothing to show yet.
fn clear(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}
