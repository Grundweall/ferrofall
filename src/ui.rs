//! Control and diagnostics panels, the clock and scale bar over the picture, and what the mouse
//! and the keyboard do.

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Key, Layout, Margin, PointerButton, RichText,
    Sense, Slider, Stroke, Ui, vec2,
};
use glam::Vec2;

use crate::camera::Camera;
use crate::monitor::MEASURE_EVERY;
use crate::plot::{self, INK, MUTED, Part};
use crate::render::Look;
use crate::scenario::file::Source;
use crate::scenario::{Coloring, Kind, Scenario, Setup, Units, short};
use crate::sim::Simulation;
use crate::solver::{GROUP, LEAF};

const PANEL_WIDTH: f32 = 296.0;
const LABEL_WIDTH: f32 = 84.0;
const PANEL: Color32 = Color32::from_rgba_premultiplied(0x10, 0x12, 0x15, 0xe0);
/// Barely visible over darkness, but enough to read text over a bright picture.
const SHADE: Color32 = Color32::from_rgba_premultiplied(0, 0, 0, 0x78);
const RAISED: Color32 = Color32::from_rgb(0x24, 0x28, 0x2f);
const HOVERED: Color32 = Color32::from_rgb(0x30, 0x35, 0x3e);
const PRESSED: Color32 = Color32::from_rgb(0x3b, 0x42, 0x4d);
const SELECTED: Color32 = Color32::from_rgb(0x1f, 0x5a, 0xa0);
const CRITICAL: Color32 = Color32::from_rgb(0xdc, 0x3c, 0x3d);

/// Stage colours in the order they run. Chosen to stay apart with colour-vision deficiencies.
const TREE: Color32 = Color32::from_rgb(0xe7, 0x66, 0x24);
const WALK: Color32 = Color32::from_rgb(0x00, 0xa8, 0x88);
const FAR: Color32 = Color32::from_rgb(0xd2, 0x8e, 0x05);
const NEAR: Color32 = Color32::from_rgb(0xe2, 0x4d, 0x8b);
const OTHER: Color32 = Color32::from_rgb(0x0a, 0xac, 0x23);

/// How much is drawn over the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlay {
    Panels,
    /// Only the time and the scale bar.
    Clock,
    Nothing,
}

/// What the user has asked for, apart from what lives in the simulation itself.
pub struct Controls {
    pub scenario: Scenario,
    /// Offered next to the built-in scenarios.
    pub file: Option<&'static Source>,
    pub bodies: usize,
    pub seed: u64,
    pub paused: bool,
    /// Steps per second not to be exceeded, however fast the GPU.
    pub max_rate: f64,
    pub rotate: bool,
    pub overlay: Overlay,
}

/// Requests that the app has to act upon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Generate initial conditions as the controls say.
    Load,
    /// Start over from the same initial conditions.
    Restart,
    /// Advance by a single step while paused.
    Step,
    Screenshot,
    Fullscreen,
    LeaveFullscreen,
    Quit,
}

/// The running simulation, as far as the interface shows or changes it.
pub struct World<'a> {
    pub setup: &'a Setup,
    pub sim: &'a mut Simulation,
    pub camera: &'a mut Camera,
    pub look: &'a mut Look,
    /// The moment on display, in steps.
    pub shown: f64,
}

/// What the app knows about its own performance and state.
#[derive(Default)]
pub struct Status {
    pub fps: f64,
    pub steps_per_second: f64,
    /// GPU time for drawing a picture.
    pub picture_ms: f64,
    pub timed: bool,
    pub adapter: String,
    /// Something is being prepared in the background.
    pub busy: Option<String>,
    pub message: Option<String>,
}

pub fn set_style(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|style| {
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(9.0, 4.0);
        style.spacing.interact_size = vec2(62.0, 20.0);
        style.spacing.combo_width = 0.0;
        for (text, size) in [
            (egui::TextStyle::Body, 13.0),
            (egui::TextStyle::Button, 13.0),
            (egui::TextStyle::Small, 11.0),
            (egui::TextStyle::Heading, 13.0),
        ] {
            style.text_styles.insert(text, FontId::proportional(size));
        }
        let v = &mut style.visuals;
        v.panel_fill = PANEL;
        v.window_fill = Color32::from_rgb(0x1a, 0x1d, 0x22);
        v.window_stroke = Stroke::new(1.0, PRESSED);
        v.extreme_bg_color = Color32::from_rgb(0x0c, 0x0d, 0x10);
        v.selection.bg_fill = SELECTED;
        v.selection.stroke = Stroke::new(1.0, INK);
        v.slider_trailing_fill = true;
        for (state, fill, ink) in [
            (&mut v.widgets.noninteractive, PANEL, INK),
            (&mut v.widgets.inactive, RAISED, INK),
            (&mut v.widgets.hovered, HOVERED, Color32::WHITE),
            (&mut v.widgets.active, PRESSED, Color32::WHITE),
            (&mut v.widgets.open, HOVERED, Color32::WHITE),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::NONE;
            state.fg_stroke = Stroke::new(1.2, ink);
            state.corner_radius = CornerRadius::same(4);
            state.expansion = 0.0;
        }
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, RAISED);
    });
}

/// Lays out the interface for one frame and applies the user's input.
pub fn show(
    ui: &mut Ui,
    controls: &mut Controls,
    mut world: Option<World<'_>>,
    status: &Status,
) -> Vec<Action> {
    let mut actions = Vec::new();
    keyboard(ui, controls, world.as_mut(), &mut actions);
    if controls.overlay == Overlay::Panels {
        let frame = egui::Frame::new().fill(PANEL).inner_margin(Margin::symmetric(16, 14));
        let panel = |panel: egui::Panel| {
            panel.exact_size(PANEL_WIDTH).resizable(false).show_separator_line(false).frame(frame)
        };
        panel(egui::Panel::left("controls")).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                control_panel(ui, controls, world.as_mut(), &mut actions);
            });
        });
        panel(egui::Panel::right("diagnostics")).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                if let Some(world) = &world {
                    diagnostics_panel(ui, world, status);
                }
            });
        });
    }
    if let Some(world) = &mut world {
        picture(ui, world);
        if controls.overlay != Overlay::Nothing {
            clock(ui, controls, world);
            scale_bar(ui, world);
        }
    }
    notices(ui, status);
    actions
}

/// Mouse control over everything the panels leave free.
fn picture(ui: &mut Ui, world: &mut World<'_>) {
    let rect = ui.available_rect_before_wrap();
    let area = ui.interact(rect, ui.scope_id().with("picture"), Sense::click_and_drag());
    let height = ui.ctx().content_rect().height();
    let drag = Vec2::new(area.drag_delta().x, area.drag_delta().y);
    let shift = ui.input(|i| i.modifiers.shift);
    if area.dragged_by(PointerButton::Primary) && !shift {
        world.camera.orbit(drag, height);
    } else if area.dragged() {
        world.camera.pan(drag, height);
    }
    if area.double_clicked() {
        world.camera.reset();
    }
    if area.contains_pointer() {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
        world.camera.zoom(scroll * 0.003 + pinch.ln());
    }
}

fn keyboard(
    ui: &Ui,
    controls: &mut Controls,
    world: Option<&mut World<'_>>,
    actions: &mut Vec<Action>,
) {
    if ui.input(|i| i.modifiers.command && i.key_pressed(Key::Q)) {
        actions.push(Action::Quit);
    }
    if ui.ctx().egui_wants_keyboard_input() {
        return;
    }
    let keys: Vec<(Key, bool)> = ui.input(|i| {
        let press = |e: &egui::Event| match *e {
            egui::Event::Key { key, pressed: true, repeat, modifiers, .. }
                if !modifiers.command && !modifiers.alt =>
            {
                Some((key, repeat))
            }
            _ => None,
        };
        i.events.iter().filter_map(press).collect()
    });
    let mut look_keys = Vec::new();
    for (key, repeat) in keys {
        match key {
            Key::Period | Key::ArrowRight => {
                controls.paused = true;
                actions.push(Action::Step);
            }
            Key::Plus | Key::Equals | Key::Minus => look_keys.push(key),
            _ if repeat => {}
            Key::Space => controls.paused = !controls.paused,
            Key::R => actions.push(Action::Restart),
            Key::S => actions.push(Action::Screenshot),
            Key::F11 => actions.push(Action::Fullscreen),
            Key::Escape => actions.push(Action::LeaveFullscreen),
            Key::A => controls.rotate = !controls.rotate,
            Key::H => {
                controls.overlay = match controls.overlay {
                    Overlay::Panels => Overlay::Clock,
                    Overlay::Clock => Overlay::Nothing,
                    Overlay::Nothing => Overlay::Panels,
                }
            }
            Key::C | Key::D | Key::F | Key::Home => look_keys.push(key),
            Key::Num0 => {
                if let Some(source) = controls.file {
                    controls.scenario = Scenario::File(source);
                    actions.push(Action::Load);
                }
            }
            _ => {
                let numbers =
                    [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7];
                if let Some(k) = numbers.iter().position(|n| *n == key) {
                    controls.scenario = Scenario::ALL[k];
                    actions.push(Action::Load);
                }
            }
        }
    }
    let Some(world) = world else { return };
    for key in look_keys {
        let look = &mut *world.look;
        match key {
            Key::Plus | Key::Equals => look.exposure = (look.exposure + 0.25).min(5.0),
            Key::Minus => look.exposure = (look.exposure - 0.25).max(-5.0),
            Key::C => look.coloring = Coloring::ALL[(look.coloring as usize + 1) % 4],
            Key::D => {
                look.dark = if look.dark > 0.0 { 0.0 } else { world.setup.look.dark.max(0.03) }
            }
            _ => world.camera.reset(),
        }
    }
}

fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(12.0);
    ui.label(RichText::new(text).strong().color(Color32::WHITE));
    ui.add_space(1.0);
}

fn note(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).small().color(MUTED));
}

/// A caption with a slider that fills the rest of the line.
fn slider_row(ui: &mut Ui, caption: &str, help: &str, slider: Slider<'_>) {
    ui.horizontal(|ui| {
        caption_cell(ui, caption);
        let value = ui.spacing().interact_size.x + ui.spacing().item_spacing.x;
        ui.spacing_mut().slider_width = ui.available_width() - value;
        ui.add(slider);
    })
    .response
    .on_hover_text(help);
}

fn caption_cell(ui: &mut Ui, caption: &str) {
    let size = vec2(LABEL_WIDTH, ui.spacing().interact_size.y);
    ui.allocate_ui_with_layout(size, Layout::left_to_right(Align::Center), |ui| {
        ui.set_min_width(LABEL_WIDTH);
        ui.label(RichText::new(caption).color(MUTED));
    });
}

fn control_panel(
    ui: &mut Ui,
    controls: &mut Controls,
    world: Option<&mut World<'_>>,
    actions: &mut Vec<Action>,
) {
    ui.spacing_mut().item_spacing.y = 7.0;
    let before = controls.scenario;
    egui::ComboBox::from_id_salt("scenario")
        .width(ui.available_width())
        .selected_text(RichText::new(controls.scenario.name()).size(15.0).strong())
        .show_ui(ui, |ui| {
            let file = controls.file.map(Scenario::File);
            for scenario in file.into_iter().chain(Scenario::ALL) {
                ui.selectable_value(&mut controls.scenario, scenario, scenario.name());
            }
        });
    note(ui, controls.scenario.description());

    ui.horizontal(|ui| {
        caption_cell(ui, "Bodies");
        let current = controls.bodies;
        if let Scenario::File(_) = controls.scenario {
            let count = world.as_ref().map(|w| grouped(w.setup.count as u64));
            ui.label(count.unwrap_or("\u{2013}".into()));
        } else {
            egui::ComboBox::from_id_salt("bodies")
                .width(ui.available_width())
                .selected_text(grouped(current as u64))
                .show_ui(ui, |ui| {
                    for log in 12..=23 {
                        let n = 1usize << log;
                        ui.selectable_value(&mut controls.bodies, n, grouped(n as u64));
                    }
                });
        }
        if controls.bodies != current || controls.scenario != before {
            actions.push(Action::Load);
        }
    });

    ui.columns(3, |columns| {
        let mut button = |k: usize, text: &str, help: &str| {
            let ui: &mut Ui = &mut columns[k];
            let size = vec2(ui.available_width(), 26.0);
            ui.add_sized(size, egui::Button::new(text)).on_hover_text(help).clicked()
        };
        if button(0, if controls.paused { "Run" } else { "Pause" }, "Space") {
            controls.paused = !controls.paused;
        }
        if button(1, "Step", "Advance by one step (period key)") {
            controls.paused = true;
            actions.push(Action::Step);
        }
        if button(2, "Restart", "Same initial conditions again (R)") {
            actions.push(Action::Restart);
        }
    });

    let Some(World { setup, sim, camera: _, look, .. }) = world else { return };

    heading(ui, "Integration");
    slider_row(
        ui,
        "Speed limit",
        "Most steps per second. The GPU may reach fewer; it never does more.",
        Slider::new(&mut controls.max_rate, 1.0..=960.0)
            .logarithmic(true)
            .custom_formatter(|v, _| format!("{v:.0}/s")),
    );
    slider_row(
        ui,
        "Time step",
        "Leapfrog step relative to the automatic choice, which is a fixed one except that it is \
         halved whenever strong forces would spoil the conservation of energy.",
        Slider::new(&mut sim.dt_scale, 0.1..=4.0)
            .logarithmic(true)
            .custom_formatter(|v, _| format!("{v:.2}\u{d7}")),
    );
    slider_row(
        ui,
        "Force tolerance",
        "Worst-case error of each interaction between two cells, relative to the local pull. \
         The sum of all of them is far more accurate than that. Smaller is slower.",
        Slider::new(&mut sim.accuracy.tolerance, setup.tolerance.min(1e-3)..=5.0)
            .logarithmic(true)
            .custom_formatter(|v, _| if v < 1e-3 { format!("{v:.0e}") } else { format!("{v:.3}") }),
    );
    let (per_length, unit) = setup.units.length();
    slider_row(
        ui,
        "Softening",
        "Plummer softening length: gravity weakens below this distance.",
        Slider::new(&mut sim.accuracy.eps, setup.eps * 0.1..=setup.eps * 10.0)
            .logarithmic(true)
            .custom_formatter(move |v, _| length_text(v * per_length, unit)),
    );
    let step = match setup.units {
        Units::Galactic => format!("Step {:.2} Myr", sim.dt() * crate::scenario::MYR_PER_TIME),
        Units::Comoving(_) => format!("Step \u{394}a = {:.5}", sim.dt()),
        Units::Dimensionless => format!("Step \u{394}t = {:.4}", sim.dt()),
        Units::File { time, .. } => format!("Step \u{394}t = {}", short(sim.dt() * time)),
    };
    let shortened = match sim.shortening() {
        1 => String::new(),
        k => format!(", {k}\u{d7} shorter because of strong forces"),
    };
    note(ui, step + &shortened);

    heading(ui, "Picture");
    ui.spacing_mut().item_spacing.x = 4.0;
    ui.columns(4, |columns| {
        for (ui, mode) in columns.iter_mut().zip(Coloring::ALL) {
            let size = vec2(ui.available_width(), 24.0);
            let button = egui::Button::selectable(look.coloring == mode, mode.name())
                .fill(if look.coloring == mode { SELECTED } else { RAISED });
            if ui.add_sized(size, button).on_hover_text(mode.help()).clicked() {
                look.coloring = mode;
            }
        }
    });
    ui.spacing_mut().item_spacing.x = 8.0;
    slider_row(
        ui,
        "Exposure",
        "Stops relative to the automatic exposure (+ and \u{2212} keys)",
        Slider::new(&mut look.exposure, -5.0..=5.0).custom_formatter(|v, _| format!("{v:+.1}")),
    );
    slider_row(
        ui,
        "Faint detail",
        "Strength of the asinh stretch that lifts faint structure without burning out the centres",
        Slider::new(&mut look.contrast, 0.5..=60.0)
            .logarithmic(true)
            .custom_formatter(|v, _| format!("{v:.1}")),
    );
    slider_row(
        ui,
        "Smoothing",
        "Radius of each body's glow relative to the distance between neighbours",
        Slider::new(&mut look.smoothing, 0.0..=3.0).custom_formatter(|v, _| format!("{v:.1}")),
    );
    slider_row(
        ui,
        "Bloom",
        "Share of the light scattered around bright spots",
        Slider::new(&mut look.bloom, 0.0..=0.5).custom_formatter(|v, _| format!("{v:.2}")),
    );
    if look.coloring == Coloring::Density {
        slider_row(
            ui,
            "Emphasis",
            "Extra weight on dense regions",
            Slider::new(&mut look.emphasis, 0.0..=1.5).custom_formatter(|v, _| format!("{v:.1}")),
        );
    }
    if setup.vel.iter().step_by(97).any(|v| v[3] as u32 & 3 == Kind::Halo as u32) {
        let mut percent = look.dark * 100.0;
        slider_row(
            ui,
            "Dark matter",
            "Makes dark matter glow, at this share of the brightness of stars (D)",
            Slider::new(&mut percent, 0.0..=100.0)
                .logarithmic(true)
                .smallest_positive(0.1)
                .custom_formatter(|v, _| if v < 0.05 { "off".into() } else { format!("{v:.1}%") }),
        );
        look.dark = percent * 0.01;
    }
    ui.checkbox(&mut controls.rotate, "Rotate slowly").on_hover_text("A");

    ui.add_space(10.0);
    let keys = egui::CollapsingHeader::new(RichText::new("Mouse and keys").color(MUTED));
    keys.default_open(true).show(ui, |ui| {
        egui::Grid::new("keys").num_columns(2).spacing(vec2(14.0, 3.0)).show(ui, |ui| {
            for (key, effect) in [
                ("Drag", "orbit"),
                ("Right drag", "move"),
                ("Wheel", "zoom"),
                ("Double click, F", "reset the view"),
                ("Space", "pause"),
                (".", "single step"),
                ("R", "restart"),
                ("1 \u{2013} 7", "scenario"),
                ("C, D", "colours, dark matter"),
                ("+, \u{2212}", "exposure"),
                ("H", "hide the panels"),
                ("S", "save a picture"),
                ("F11", "full screen"),
            ] {
                ui.label(RichText::new(key).small());
                note(ui, effect);
                ui.end_row();
            }
        });
    });
}

fn diagnostics_panel(ui: &mut Ui, world: &World<'_>, status: &Status) {
    ui.spacing_mut().item_spacing.y = 5.0;
    let sim = &*world.sim;
    let costs = &sim.costs;

    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{:.1}", sim.step_cost())).size(26.0).color(Color32::WHITE));
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.add_space(3.0);
            ui.label("ms per step on the GPU");
            note(ui, status.adapter.as_str());
        });
    });
    ui.columns(3, |columns| {
        let figures = [
            (format!("{:.1}", status.steps_per_second), "steps/s"),
            (format!("{:.0}", status.fps), "frames/s"),
            (format!("{:.1}", status.picture_ms), "ms per picture"),
        ];
        for (ui, (value, name)) in columns.iter_mut().zip(figures) {
            ui.spacing_mut().item_spacing.y = 0.0;
            ui.label(RichText::new(value).size(15.0));
            note(ui, name);
        }
    });
    ui.add_space(5.0);
    if status.timed {
        let measure = costs.measure / MEASURE_EVERY as f64;
        plot::composition(
            ui,
            &[
                Part {
                    name: "Sort",
                    color: plot::SERIES,
                    value: costs.sort,
                    help: "Reorders all bodies along a Hilbert curve (radix sort)",
                },
                Part {
                    name: "Tree",
                    color: TREE,
                    value: costs.tree,
                    help: "Multipole moments and bounding radii of all cells",
                },
                Part {
                    name: "Walk",
                    color: WALK,
                    value: costs.walk,
                    help: "Finds what every group of 32 bodies interacts with",
                },
                Part {
                    name: "Far",
                    color: FAR,
                    value: costs.far,
                    help: "Distant cells into 4th-order local expansions",
                },
                Part {
                    name: "Near",
                    color: NEAR,
                    value: costs.near,
                    help: "Body-body sums and evaluation of the expansions",
                },
                Part {
                    name: "Other",
                    color: OTHER,
                    value: costs.strays + costs.integrate + measure,
                    help: "Integration, stray bodies, conservation sums",
                },
            ],
            "ms",
        );
    } else {
        note(ui, "This GPU offers no timestamps; the figures are estimates.");
    }

    let monitor = &sim.monitor;
    let n = f64::from(sim.n());
    let tally = &monitor.tally;
    heading(ui, "Work per step");
    let pairs = f64::from(tally.leaves) * f64::from(LEAF * GROUP);
    let cells = f64::from(tally.nodes) * f64::from(GROUP);
    figure(
        ui,
        "Body\u{2013}body",
        &format!("{} \u{2002}({:.0} each)", scaled(pairs), pairs / n),
        "P2P: softened pair forces",
    );
    figure(
        ui,
        "Cell\u{2013}body",
        &format!("{} \u{2002}({:.0} each)", scaled(cells), cells / n),
        "M2P: octupole expansions evaluated at single bodies",
    );
    figure(
        ui,
        "Cell\u{2013}group",
        &scaled(f64::from(tally.far)),
        "M2L: octupoles turned into 4th-order local expansions of 32 bodies",
    );
    figure(
        ui,
        "Direct sum",
        &format!("{} pairs", scaled(n * n)),
        "What brute force would need for the same step",
    );
    if monitor.overflows > 0 {
        ui.colored_label(
            CRITICAL,
            format!("\u{26a0} Incomplete forces in {} steps", monitor.overflows),
        )
        .on_hover_text("The interaction lists outgrew their buffer. Raise the force tolerance.");
    }

    let comoving = sim.cosmology().is_some();
    let last = monitor.history.last();
    let unit = world.setup.units;
    let cosmology = sim.cosmology();
    let time = |t: f64| unit.time(t, cosmology.as_ref()).0;

    heading(ui, "Energy error");
    let latest = last.map_or("\u{2013}".into(), |d| signed(monitor.energy_error(d)));
    let what =
        if comoving { "Layzer\u{2013}Irvine residual / a|W|" } else { "\u{394}E / |E\u{2080}|" };
    note(ui, format!("{what}, now {latest}"));
    let points: Vec<(f64, f64)> =
        monitor.history.iter().map(|d| (d.time, monitor.energy_error(d))).collect();
    plot::signed_line(ui, &points, time, |k| {
        let d = &monitor.history[k];
        (signed(points[k].1), format!("{}, step {}", time(d.time), grouped(d.step)))
    });

    heading(ui, "Force error");
    match &monitor.verification {
        Some(v) => {
            note(
                ui,
                format!("vs direct summation, {} bodies, step {}", v.errors.len(), grouped(v.step)),
            );
            plot::error_histogram(ui, &v.errors, v.stats.median, v.stats.p99);
            figure(
                ui,
                "Median",
                &format!("{:.1e}", v.stats.median),
                "Half of the checked bodies have a smaller relative force error",
            );
            figure(
                ui,
                "99% are below",
                &format!("{:.1e}", v.stats.p99),
                "The worst errors belong to bodies whose net force nearly cancels",
            );
        }
        None => {
            note(ui, "Comparing with direct summation \u{2026}");
            plot::error_histogram(ui, &[], 0.0, 0.0);
        }
    }

    if let (Some(first), Some(d)) = (monitor.history.first(), last) {
        heading(ui, "Conservation");
        let mass = world.setup.mass;
        let momentum = mass * d.rms_speed;
        let reach = if comoving {
            crate::scenario::cosmology::RADIUS
        } else {
            0.5 * mass * mass / d.potential.abs()
        };
        figure(
            ui,
            "Momentum",
            &format!("{:.1e}", d.momentum.length() / momentum),
            "|P| / (M v), v being the rms speed",
        );
        let twist = (d.angular_momentum - first.angular_momentum).length();
        figure(
            ui,
            "Angular momentum",
            &format!("{:.1e}", twist / (momentum * reach)),
            "|\u{394}L| / (M v r), r being the gravitational radius",
        );
        figure(
            ui,
            "Virial ratio",
            &format!("{:.3}", d.virial_ratio()),
            "2T / |W|; one in equilibrium",
        );
    }
}

/// A name on the left and its number on the right.
fn figure(ui: &mut Ui, name: &str, value: &str, help: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).color(MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(value));
    })
    .response
    .on_hover_text(help);
}

/// Floating text that lets the mouse through. `shade` darkens whatever lies behind it.
fn float(
    ui: &Ui,
    id: &str,
    anchor: Align2,
    offset: [f32; 2],
    shade: Color32,
    add: impl FnOnce(&mut Ui),
) {
    let area = egui::Area::new(egui::Id::unique(id)).anchor(anchor, offset).interactable(false);
    area.show(ui.ctx(), |ui| {
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        let frame = egui::Frame::new().fill(shade).corner_radius(8);
        frame.inner_margin(Margin::symmetric(14, 8)).show(ui, |ui| {
            ui.with_layout(Layout::top_down(Align::Center), add);
        });
    });
}

fn clock(ui: &Ui, controls: &Controls, world: &World<'_>) {
    let sim = &*world.sim;
    let cosmology = sim.cosmology();
    let (headline, footnote) =
        world.setup.units.time(sim.view_time(world.shown), cosmology.as_ref());
    float(ui, "clock", Align2::CENTER_TOP, [0.0, 10.0], SHADE, |ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.label(RichText::new(headline).size(26.0).color(Color32::WHITE));
        let state = if controls.paused { "  \u{b7}  paused" } else { "" };
        ui.label(RichText::new(format!("{footnote}{state}")).size(12.0).color(MUTED));
    });
}

fn scale_bar(ui: &Ui, world: &World<'_>) {
    let height = ui.ctx().content_rect().height();
    let (per_length, unit) = world.setup.units.length();
    // Points per physical unit at the depth of the camera's target.
    let scale = f64::from(world.camera.focal(height) / world.camera.distance()) / per_length;
    let widest = 200.0 / scale;
    let decade = 10f64.powf(widest.log10().floor());
    let length =
        [5.0, 2.0, 1.0].into_iter().map(|m| m * decade).find(|l| *l <= widest).unwrap_or(decade);
    let width = (length * scale) as f32;
    float(ui, "scale", Align2::CENTER_BOTTOM, [0.0, -10.0], SHADE, |ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.label(RichText::new(length_text(length, unit)).size(12.0).color(INK));
        let (rect, _) = ui.allocate_exact_size(vec2(width, 7.0), Sense::hover());
        let stroke = Stroke::new(1.5, INK);
        ui.painter().hline(rect.x_range(), rect.bottom(), stroke);
        for x in [rect.left(), rect.right()] {
            ui.painter().vline(x, rect.y_range(), stroke);
        }
    });
}

fn notices(ui: &Ui, status: &Status) {
    let Some(text) = status.busy.as_ref().or(status.message.as_ref()) else { return };
    float(ui, "notice", Align2::CENTER_BOTTOM, [0.0, -80.0], PANEL, |ui| {
        ui.horizontal(|ui| {
            if status.busy.is_some() {
                ui.spinner();
            }
            ui.label(text);
        });
    });
}

/// `1,048,576`
pub fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() * 4 / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `1.23 M`, with SI prefixes.
fn scaled(x: f64) -> String {
    let prefixes = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")];
    match prefixes.into_iter().find(|(size, _)| x >= *size) {
        Some((size, prefix)) => {
            let v = x / size;
            let decimals = if v < 10.0 {
                2
            } else if v < 100.0 {
                1
            } else {
                0
            };
            format!("{v:.decimals$} {prefix}")
        }
        None => format!("{x:.0}"),
    }
}

fn signed(x: f64) -> String {
    format!("{x:+.1e}").replace('-', "\u{2212}")
}

/// A length with few digits, in parsecs where kiloparsecs would need decimals.
fn length_text(length: f64, unit: &str) -> String {
    let text = match unit {
        "" if !(1e-3..1e6).contains(&length) => format!("{length:.1e}"),
        "kpc" if length < 1.0 => format!("{:.0} pc", length * 1e3),
        "cMpc" if length < 1.0 => format!("{:.0} ckpc", length * 1e3),
        _ if length < 0.1 => format!("{length:.3} {unit}"),
        _ if length < 10.0 => {
            let text = format!("{length:.2}");
            format!("{} {unit}", text.trim_end_matches('0').trim_end_matches('.'))
        }
        _ => format!("{length:.0} {unit}"),
    };
    text.trim_end().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_read_well() {
        assert_eq!(grouped(1_048_576), "1,048,576");
        assert_eq!(grouped(512), "512");
        assert_eq!(scaled(1.0995e12), "1.10 T");
        assert_eq!(scaled(45.6e6), "45.6 M");
        assert_eq!(scaled(12.0), "12");
        assert_eq!(length_text(0.175, "kpc"), "175 pc");
        assert_eq!(length_text(20.0, "kpc"), "20 kpc");
        assert_eq!(length_text(2.0, "cMpc"), "2 cMpc");
        assert_eq!(length_text(0.05, ""), "0.050");
        assert_eq!(length_text(5.0, ""), "5");
    }
}
