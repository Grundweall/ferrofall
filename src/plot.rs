//! The three small charts of the diagnostics panel, drawn straight with egui's painter.

use egui::{
    Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Response, RichText, Sense, Shape,
    Stroke, Ui, pos2, vec2,
};

pub const INK: Color32 = Color32::from_rgb(0xef, 0xef, 0xef);
pub const MUTED: Color32 = Color32::from_rgb(0x9c, 0x9c, 0x9c);
const GRID: Color32 = Color32::from_rgb(0x30, 0x30, 0x30);
const AXIS: Color32 = Color32::from_rgb(0x47, 0x47, 0x47);
/// Colour of single-series charts, and of the first category.
pub const SERIES: Color32 = Color32::from_rgb(0x33, 0x8c, 0xed);

const LABEL: FontId = FontId::proportional(10.5);
const PLOT_HEIGHT: f32 = 92.0;
const AXIS_HEIGHT: f32 = 16.0;

/// Splits off the strip for the axis labels and draws the baseline.
fn frame(ui: &mut Ui) -> (Response, Painter, Rect) {
    let size = vec2(ui.available_width(), PLOT_HEIGHT + AXIS_HEIGHT);
    let (response, painter) = ui.allocate_painter(size, Sense::hover());
    let mut plot = response.rect;
    plot.max.y -= AXIS_HEIGHT;
    (response, painter, plot)
}

/// Smallest of 1, 2 or 5 times a power of ten that is not below `x`.
fn nice_ceiling(x: f64) -> f64 {
    let decade = 10f64.powf(x.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * decade).find(|&v| v >= 0.999 * x).unwrap_or(x)
}

/// A line around zero, for errors that may have either sign. `points` are `(x, y)`, ascending in
/// `x`; `describe` writes the tooltip of the point with the given index.
pub fn signed_line(
    ui: &mut Ui,
    points: &[(f64, f64)],
    x_label: impl Fn(f64) -> String,
    describe: impl Fn(usize) -> (String, String),
) {
    let (response, painter, plot) = frame(ui);
    let largest = points.iter().map(|p| p.1.abs()).fold(1e-7, f64::max);
    let limit = nice_ceiling(largest);
    let (x0, x1) = match points {
        [] => (0.0, 1.0),
        [.., last] => (points[0].0, last.0.max(points[0].0 + 1e-9)),
    };
    let to_x = |x: f64| egui::lerp(plot.x_range(), ((x - x0) / (x1 - x0)) as f32);
    let to_y = |y: f64| plot.center().y - (y / limit) as f32 * (0.5 * plot.height() - 1.0);

    for (y, color) in [(limit, GRID), (-limit, GRID), (0.0, AXIS)] {
        painter.hline(plot.x_range(), to_y(y), Stroke::new(1.0, color));
    }
    let left = plot.left();
    painter.text(
        pos2(left, to_y(limit) + 2.0),
        Align2::LEFT_TOP,
        format!("+{limit:.0e}"),
        LABEL,
        MUTED,
    );
    painter.text(
        pos2(left, to_y(-limit) - 2.0),
        Align2::LEFT_BOTTOM,
        format!("\u{2212}{limit:.0e}"),
        LABEL,
        MUTED,
    );
    let foot = plot.bottom() + 3.0;
    painter.text(pos2(left, foot), Align2::LEFT_TOP, x_label(x0), LABEL, MUTED);
    painter.text(pos2(plot.right(), foot), Align2::RIGHT_TOP, x_label(x1), LABEL, MUTED);

    // Two values per pixel column, the extremes, draw the same picture as thousands of points.
    let columns = plot.width().max(1.0) as usize;
    let stride = points.len().div_ceil(columns).max(1);
    let mut line: Vec<Pos2> = Vec::with_capacity(2 * columns);
    for run in points.chunks(stride) {
        let by_y = |a: &&(f64, f64), b: &&(f64, f64)| a.1.total_cmp(&b.1);
        let (Some(lo), Some(hi)) = (run.iter().min_by(by_y), run.iter().max_by(by_y)) else {
            continue;
        };
        let (first, second) = if lo.0 <= hi.0 { (lo, hi) } else { (hi, lo) };
        line.push(pos2(to_x(first.0), to_y(first.1)));
        if run.len() > 1 {
            line.push(pos2(to_x(second.0), to_y(second.1)));
        }
    }
    painter.line(line, Stroke::new(2.0, SERIES));

    let Some(at) = response.hover_pos().filter(|_| !points.is_empty()) else { return };
    let x = x0 + f64::from((at.x - plot.left()) / plot.width()) * (x1 - x0);
    let after = points.partition_point(|p| p.0 < x).min(points.len() - 1);
    let before = after.saturating_sub(1);
    let nearest = if x - points[before].0 < points[after].0 - x { before } else { after };
    let mark = pos2(to_x(points[nearest].0), to_y(points[nearest].1));
    painter.vline(mark.x, plot.y_range(), Stroke::new(1.0, MUTED));
    painter.circle(mark, 4.0, SERIES, Stroke::new(1.5, INK));
    let (value, when) = describe(nearest);
    response.on_hover_ui_at_pointer(|ui| tooltip(ui, &value, &when));
}

/// Relative errors on a logarithmic axis, with the median and the 99th percentile marked.
/// `errors` must be ascending.
pub fn error_histogram(ui: &mut Ui, errors: &[f64], median: f64, p99: f64) {
    const DECADES: (i32, i32) = (-6, -1);
    const BINS_PER_DECADE: usize = 4;
    let (response, painter, plot) = frame(ui);
    let span = f64::from(DECADES.1 - DECADES.0);
    let bins = span as usize * BINS_PER_DECADE;
    let to_x = |e: f64| {
        let t = (e.max(1e-300).log10() - f64::from(DECADES.0)) / span;
        egui::lerp(plot.x_range(), t.clamp(0.0, 1.0) as f32)
    };
    let edge = |bin: usize| 10f64.powf(f64::from(DECADES.0) + bin as f64 / BINS_PER_DECADE as f64);

    let foot = plot.bottom();
    for decade in DECADES.0 + 1..DECADES.1 {
        let x = to_x(10f64.powi(decade));
        painter.vline(x, plot.y_range(), Stroke::new(1.0, GRID));
        let text = format!("1e{decade}").replace('-', "\u{2212}");
        painter.text(pos2(x, foot + 3.0), Align2::CENTER_TOP, text, LABEL, MUTED);
    }

    let mut counts = vec![0usize; bins];
    for e in errors {
        let bin = (e.max(1e-300).log10() - f64::from(DECADES.0)) * BINS_PER_DECADE as f64;
        counts[(bin.max(0.0) as usize).min(bins - 1)] += 1;
    }
    let tallest = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let room = plot.height() - 16.0;
    let hovered = response.hover_pos().map(|at| {
        let t = f64::from((at.x - plot.left()) / plot.width());
        ((t * bins as f64).max(0.0) as usize).min(bins - 1)
    });
    for (bin, &count) in counts.iter().enumerate().filter(|(_, c)| **c > 0) {
        let height = (room * count as f32 / tallest).max(2.0);
        let bar = Rect::from_min_max(
            pos2(to_x(edge(bin)) + 1.0, foot - height),
            pos2(to_x(edge(bin + 1)) - 1.0, foot),
        );
        let radius = CornerRadius { nw: 3, ne: 3, sw: 0, se: 0 };
        let color = if hovered == Some(bin) { SERIES.gamma_multiply(1.35) } else { SERIES };
        painter.rect_filled(bar, radius, color);
    }
    painter.hline(plot.x_range(), foot, Stroke::new(1.0, AXIS));

    if !errors.is_empty() {
        // Labels point away from each other, so they do not collide even if the lines are close.
        for (value, name) in [(median, "median"), (p99, "99%")] {
            let x = to_x(value);
            let line = [pos2(x, plot.top()), pos2(x, foot)];
            painter.extend(Shape::dashed_line(&line, Stroke::new(1.5, MUTED), 4.0, 3.0));
            let left = name == "median" || x + 34.0 > plot.right();
            let (gap, side) =
                if left { (-5.0, Align2::RIGHT_TOP) } else { (5.0, Align2::LEFT_TOP) };
            painter.text(pos2(x + gap, plot.top()), side, name, LABEL, INK);
        }
    }
    if let Some(bin) = hovered.filter(|_| !errors.is_empty()) {
        let value = format!("{} of {} bodies", counts[bin], errors.len());
        let range = format!("relative error {:.1e} to {:.1e}", edge(bin), edge(bin + 1));
        response.on_hover_ui_at_pointer(|ui| tooltip(ui, &value, &range));
    }
}

/// One part of a [`composition`].
pub struct Part {
    pub name: &'static str,
    pub color: Color32,
    pub value: f64,
    pub help: &'static str,
}

/// A bar divided in proportion, with a legend that also gives the numbers.
pub fn composition(ui: &mut Ui, parts: &[Part], unit: &str) {
    const GAP: f32 = 2.0;
    let (response, painter) = ui.allocate_painter(vec2(ui.available_width(), 14.0), Sense::hover());
    let total: f64 = parts.iter().map(|p| p.value).sum::<f64>().max(1e-9);
    let width = response.rect.width() - GAP * (parts.len() - 1) as f32;
    let mut left = response.rect.left();
    let mut hovered = None;
    for (k, part) in parts.iter().enumerate() {
        let right = left + width * (part.value / total) as f32;
        let segment = Rect::from_x_y_ranges(left..=right, response.rect.y_range());
        let (first, last) = (k == 0, k + 1 == parts.len());
        let round = |yes: bool| if yes { 4 } else { 0 };
        let radius =
            CornerRadius { nw: round(first), sw: round(first), ne: round(last), se: round(last) };
        painter.rect_filled(segment, radius, part.color);
        if response.hover_pos().is_some_and(|at| segment.expand2(vec2(1.0, 0.0)).contains(at)) {
            hovered = Some(part);
        }
        left = right + GAP;
    }
    if let Some(part) = hovered {
        let value = format!("{} {:.2} {unit}", part.name, part.value);
        response.on_hover_ui_at_pointer(|ui| tooltip(ui, &value, part.help));
    }

    ui.add_space(3.0);
    ui.columns(2, |columns| {
        for (k, part) in parts.iter().enumerate() {
            let column = &mut columns[k * 2 / parts.len()];
            let row = column.horizontal(|ui| {
                let (swatch, _) = ui.allocate_exact_size(vec2(9.0, 9.0), Sense::hover());
                ui.painter().rect_filled(swatch, 2.0, part.color);
                ui.label(RichText::new(part.name).color(MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("{:.2}", part.value));
                });
            });
            row.response.on_hover_text(part.help);
        }
    });
}

fn tooltip(ui: &mut Ui, value: &str, detail: &str) {
    ui.label(RichText::new(value).strong());
    ui.label(RichText::new(detail).color(MUTED));
}

#[cfg(test)]
mod tests {
    use super::nice_ceiling;

    #[test]
    fn axis_limits_are_round() {
        for (x, expected) in [(1.0, 1.0), (1.2e-4, 2e-4), (3.0, 5.0), (7e2, 1e3), (5e-7, 5e-7)] {
            assert!((nice_ceiling(x) / expected - 1.0).abs() < 1e-9, "{x}");
        }
    }
}
