//! Drives the interface with synthetic input, without a window.

use egui::{
    Event, Key, Modifiers, MouseWheelUnit, PointerButton, Pos2, RawInput, Rect, pos2, vec2,
};
use ferrofall::camera::Camera;
use ferrofall::gpu::{Gpu, Profiler};
use ferrofall::render::Look;
use ferrofall::scenario::file::Source;
use ferrofall::scenario::{Coloring, Scenario, Setup};
use ferrofall::sim::Simulation;
use ferrofall::ui::{self, Action, Controls, Overlay, Status, World};

struct Bench {
    ctx: egui::Context,
    size: egui::Vec2,
    time: f64,
    setup: Setup,
    sim: Simulation,
    camera: Camera,
    look: Look,
    controls: Controls,
}

const PICTURE: Pos2 = pos2(700.0, 500.0);
const PANEL: Pos2 = pos2(150.0, 940.0);

impl Bench {
    fn new() -> Self {
        let gpu = Gpu::headless().unwrap();
        let setup = Scenario::Merger.build(4096, 1).unwrap();
        let mut sim = Simulation::new(&gpu, &setup);
        sim.monitor.request_verification();
        sim.run(&gpu, &mut Profiler::disabled(), 9);
        let ctx = egui::Context::default();
        ui::set_style(&ctx);
        Self {
            ctx,
            size: vec2(1600.0, 1000.0),
            time: 0.0,
            camera: Camera::new(setup.camera),
            look: setup.look,
            setup,
            sim,
            controls: Controls {
                scenario: Scenario::Merger,
                file: None,
                bodies: 4096,
                seed: 1,
                paused: false,
                max_rate: 60.0,
                rotate: false,
                overlay: Overlay::Panels,
            },
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> Vec<Action> {
        self.time += 1.0 / 60.0;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut actions = Vec::new();
        let mut output = self.ctx.run_ui(input, |ui| {
            let world = World {
                setup: &self.setup,
                sim: &mut self.sim,
                camera: &mut self.camera,
                look: &mut self.look,
                shown: 8.5,
            };
            actions = ui::show(ui, &mut self.controls, Some(world), &Status::default());
        });
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty() || self.controls.overlay == Overlay::Nothing);
        self.camera.update(1e3);
        actions
    }

    fn press(&mut self, key: Key) -> Vec<Action> {
        let event = |pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![event(true), event(false)])
    }

    fn drag(&mut self, from: Pos2, by: egui::Vec2, button: PointerButton) {
        let event = |pos, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(from)]);
        self.frame(vec![event(from, true)]);
        for k in 1..=4 {
            self.frame(vec![Event::PointerMoved(from + by * (k as f32 / 4.0))]);
        }
        self.frame(vec![event(from + by, false)]);
    }

    /// Where the centre of the scene appears, and from which direction it is seen.
    fn view(&self) -> ([f32; 2], glam::Vec4) {
        let m = self.camera.matrix(1.6);
        let p = m * glam::Vec4::W;
        ([p.x / p.w, p.y / p.w], m.row(3).truncate().extend(0.0))
    }
}

#[test]
fn keys_do_what_the_help_says() {
    let mut b = Bench::new();
    b.press(Key::Space);
    assert!(b.controls.paused);
    b.press(Key::Space);
    assert!(!b.controls.paused);
    assert_eq!(b.press(Key::Period), [Action::Step]);
    assert!(b.controls.paused, "a single step only makes sense while paused");
    assert_eq!(b.press(Key::R), [Action::Restart]);
    assert_eq!(b.press(Key::S), [Action::Screenshot]);
    assert_eq!(b.press(Key::Num3), [Action::Load]);
    assert_eq!(b.controls.scenario, Scenario::Group);

    b.press(Key::C);
    assert_eq!(b.look.coloring, Coloring::Origin);
    b.press(Key::D);
    assert!(b.look.dark > 0.0);
    b.press(Key::D);
    assert_eq!(b.look.dark, 0.0);
    b.press(Key::Plus);
    assert_eq!(b.look.exposure, 0.25);

    let mut seen = Vec::new();
    for _ in 0..3 {
        b.press(Key::H);
        seen.push(b.controls.overlay);
    }
    assert_eq!(seen, [Overlay::Clock, Overlay::Nothing, Overlay::Panels]);
}

/// The example file, from the panel to the way back from a built-in scenario.
#[test]
fn files_stay_within_reach() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/figure-eight.csv");
    let source: &Source = Box::leak(Box::new(Source::new(path.as_ref(), 1.0, None)));
    let mut b = Bench::new();
    assert_eq!(b.press(Key::Num0), [], "there is no file to go to");
    b.setup = Scenario::File(source).build(0, 0).unwrap();
    b.sim = Simulation::new(&Gpu::headless().unwrap(), &b.setup);
    (b.controls.file, b.controls.scenario) = (Some(source), Scenario::File(source));
    assert_eq!(b.frame(vec![]), []);
    assert_eq!(b.sim.accuracy.tolerance, b.setup.tolerance, "within the range of its slider");
    assert_eq!(b.press(Key::Num2), [Action::Load]);
    assert_eq!(b.controls.scenario, Scenario::Spiral);
    assert_eq!(b.press(Key::Num0), [Action::Load]);
    assert_eq!(b.controls.scenario, Scenario::File(source));
}

#[test]
fn mouse_moves_the_camera_only_over_the_picture() {
    let mut b = Bench::new();
    b.frame(vec![]);
    let (centre, direction) = b.view();
    b.drag(PANEL, vec2(60.0, 0.0), PointerButton::Primary);
    assert_eq!(b.view(), (centre, direction));

    b.drag(PICTURE, vec2(120.0, 60.0), PointerButton::Primary);
    let (still, turned) = b.view();
    assert!((still[0] - centre[0]).abs() < 1e-4, "orbiting keeps the target in place");
    assert!((turned - direction).length() > 0.1);

    b.drag(PICTURE, vec2(80.0, 0.0), PointerButton::Secondary);
    let (moved, same) = b.view();
    let expected = 80.0 / (0.5 * b.size.x);
    assert!((moved[0] - expected).abs() < 0.01, "{moved:?} should follow the cursor by {expected}");
    assert!((same - turned).length() < 1e-4);

    let far = b.camera.distance();
    b.frame(vec![Event::PointerMoved(PICTURE)]);
    b.frame(vec![Event::MouseWheel {
        unit: MouseWheelUnit::Line,
        delta: vec2(0.0, 3.0),
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::NONE,
        source: egui::MouseWheelSource::Unknown,
    }]);
    for _ in 0..30 {
        b.frame(vec![]);
    }
    assert!(b.camera.distance() < 0.95 * far, "{} from {far}", b.camera.distance());

    b.press(Key::F);
    assert!((b.camera.distance() - b.setup.camera.0).abs() < 1e-3);
}

#[test]
fn small_windows_are_survivable() {
    let mut b = Bench::new();
    for size in [vec2(900.0, 500.0), vec2(500.0, 300.0), vec2(120.0, 80.0), vec2(3840.0, 2160.0)] {
        b.size = size;
        b.frame(vec![]);
        b.frame(vec![Event::PointerMoved(pos2(0.5 * size.x, 0.5 * size.y))]);
    }
}
