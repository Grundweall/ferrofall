//! An orbiting camera that glides towards wherever the user last sent it.

use glam::{Mat4, Vec2, Vec3, Vec4};

const FIELD_OF_VIEW: f32 = 0.785;
const MAX_PITCH: f32 = 1.5697;
/// How quickly the camera settles, in e-foldings per second.
const EASING: f32 = 9.0;

#[derive(Clone, Copy, Debug)]
struct Pose {
    target: Vec3,
    log_distance: f32,
    yaw: f32,
    pitch: f32,
}

pub struct Camera {
    now: Pose,
    goal: Pose,
    home: Pose,
    /// Steady rotation in radians per second.
    pub spin: f32,
}

impl Camera {
    /// `yaw` turns about the z axis; `pitch` is the elevation above the x-y plane.
    pub fn new((distance, yaw, pitch): (f32, f32, f32)) -> Self {
        let pose = Pose { target: Vec3::ZERO, log_distance: distance.ln(), yaw, pitch };
        Self { now: pose, goal: pose, home: pose, spin: 0.0 }
    }

    pub fn distance(&self) -> f32 {
        self.now.log_distance.exp()
    }

    /// Rotates by a drag of `delta` pixels in a window `height` pixels tall.
    pub fn orbit(&mut self, delta: Vec2, height: f32) {
        self.goal.yaw -= 3.0 * delta.x / height;
        self.goal.pitch = (self.goal.pitch + 3.0 * delta.y / height).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Moves the target with the cursor, at the target's depth.
    pub fn pan(&mut self, delta: Vec2, height: f32) {
        let (right, up, _) = self.now.axes();
        let per_pixel = 2.0 * (0.5 * FIELD_OF_VIEW).tan() * self.distance() / height;
        self.goal.target += (up * delta.y - right * delta.x) * per_pixel;
    }

    /// Scales the distance by `exp(-amount)`.
    pub fn zoom(&mut self, amount: f32) {
        let limits = (self.home.log_distance - 6.0, self.home.log_distance + 3.0);
        self.goal.log_distance = (self.goal.log_distance - amount).clamp(limits.0, limits.1);
    }

    pub fn reset(&mut self) {
        // Unwind full turns so the way home is short.
        let turns = ((self.goal.yaw - self.home.yaw) / std::f32::consts::TAU).round();
        self.now.yaw -= turns * std::f32::consts::TAU;
        self.goal = self.home;
    }

    pub fn update(&mut self, dt: f32) {
        self.goal.yaw += self.spin * dt;
        let k = 1.0 - (-EASING * dt).exp();
        let (now, goal) = (&mut self.now, &self.goal);
        now.target += (goal.target - now.target) * k;
        now.log_distance += (goal.log_distance - now.log_distance) * k;
        now.yaw += (goal.yaw - now.yaw) * k;
        now.pitch += (goal.pitch - now.pitch) * k;
    }

    /// Pixels per unit of slope for an image `height` pixels tall.
    pub fn focal(&self, height: f32) -> f32 {
        0.5 * height / (0.5 * FIELD_OF_VIEW).tan()
    }

    /// Maps world space to clip space. `w` is the depth along the line of sight; `z` is unused,
    /// since nothing here occludes anything.
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        let (right, up, back) = self.now.axes();
        let eye = self.now.target + back * self.distance();
        let zoom = 1.0 / (0.5 * FIELD_OF_VIEW).tan();
        let row = |axis: Vec3| axis.extend(-axis.dot(eye));
        Mat4::from_cols(row(right * zoom / aspect), row(up * zoom), Vec4::ZERO, row(-back))
            .transpose()
    }
}

impl Pose {
    /// Unit vectors to the right, up, and from the target towards the eye.
    fn axes(&self) -> (Vec3, Vec3, Vec3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let back = Vec3::new(cp * cy, cp * sy, sp);
        let right = Vec3::new(-sy, cy, 0.0);
        (right, back.cross(right), back)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_projects_to_the_centre_at_its_distance() {
        let camera = Camera::new((7.0, 0.3, 0.8));
        let p = camera.matrix(1.6) * Vec3::ZERO.extend(1.0);
        assert!(p.x.abs() < 1e-5 && p.y.abs() < 1e-5);
        assert!((p.w - 7.0).abs() < 1e-5);
    }

    #[test]
    fn panning_keeps_the_target_under_the_cursor() {
        let height = 1000.0;
        let mut camera = Camera::new((7.0, 0.3, 0.8));
        camera.pan(Vec2::new(120.0, -40.0), height);
        camera.update(1e3);
        let p = camera.matrix(1.0) * Vec3::ZERO.extend(1.0);
        let pixels = Vec2::new(p.x, -p.y) / p.w * 0.5 * height;
        assert!((pixels - Vec2::new(120.0, -40.0)).length() < 0.1, "{pixels}");
    }
}
