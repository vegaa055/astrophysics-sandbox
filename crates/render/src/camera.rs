use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec3};

/// Orbit camera around a target point. Angles in radians.
#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y: f32,
    /// Radians per second of automatic yaw; set to 0 once the user takes over.
    pub auto_rotate: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.6,
            pitch: 0.35,
            distance: 4.0,
            fov_y: 45f32.to_radians(),
            auto_rotate: 0.08,
        }
    }
}

impl OrbitCamera {
    /// Rotate by a mouse/touch drag measured in pixels.
    pub fn orbit(&mut self, dx_px: f32, dy_px: f32) {
        const RAD_PER_PX: f32 = 0.005;
        self.auto_rotate = 0.0;
        self.yaw -= dx_px * RAD_PER_PX;
        let limit = std::f32::consts::FRAC_PI_2 - 0.01;
        self.pitch = (self.pitch + dy_px * RAD_PER_PX).clamp(-limit, limit);
    }

    /// Zoom by a wheel delta: positive values move away.
    pub fn zoom(&mut self, delta: f32) {
        self.distance =
            (self.distance * (1.0 + delta * 0.001).clamp(0.5, 2.0)).clamp(0.05, 100_000.0);
    }

    /// Slide the target in the view plane by a drag of (`dx_px`, `dy_px`) on
    /// a viewport `viewport_h_px` tall, so the point under the cursor follows it.
    pub fn pan(&mut self, dx_px: f32, dy_px: f32, viewport_h_px: f32) {
        let world_per_px = 2.0 * self.distance * (0.5 * self.fov_y).tan() / viewport_h_px.max(1.0);
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        self.target += (-dx_px * right + dy_px * up) * world_per_px;
    }

    pub fn update(&mut self, dt: f32) {
        self.yaw += self.auto_rotate * dt;
    }

    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + self.distance * Vec3::new(cp * sy, sp, cp * cy)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = look_at_mat4(self.eye(), self.target, Vec3::Y);
        let near = self.distance * 1e-3;
        let far = self.distance * 1e3;
        // WebGPU clip space: z in [0, 1], y up (the DirectX convention).
        directx::perspective(self.fov_y, aspect, near, far) * view
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    fn ndc(m: Mat4, p: Vec3) -> Vec3 {
        let c = m * Vec4::new(p.x, p.y, p.z, 1.0);
        c.truncate() / c.w
    }

    #[test]
    fn target_projects_to_screen_center_with_webgpu_depth() {
        let cam = OrbitCamera::default();
        let p = ndc(cam.view_proj(1.5), cam.target);
        assert!(p.x.abs() < 1e-5 && p.y.abs() < 1e-5, "{p}");
        // WebGPU clip space has z in [0, 1].
        assert!(p.z > 0.0 && p.z < 1.0, "{p}");
    }

    #[test]
    fn world_up_is_screen_up() {
        let cam = OrbitCamera {
            pitch: 0.0,
            ..Default::default()
        };
        let p = ndc(cam.view_proj(1.0), cam.target + Vec3::Y * 0.1);
        assert!(p.y > 0.0, "{p}");
    }

    #[test]
    fn panning_moves_the_scene_with_the_cursor() {
        let mut cam = OrbitCamera::default();
        let p = Vec3::ZERO;
        let before = ndc(cam.view_proj(1.0), p);
        // Drag 100 px right and 50 px down on an 800 px viewport.
        cam.pan(100.0, 50.0, 800.0);
        let after = ndc(cam.view_proj(1.0), p);
        let moved = (after - before) * 400.0; // NDC → px for an 800 px square
        assert!((moved.x - 100.0).abs() < 1.0, "{moved}");
        assert!((moved.y + 50.0).abs() < 1.0, "{moved}");
    }

    #[test]
    fn pitch_is_clamped_short_of_the_poles() {
        let mut cam = OrbitCamera::default();
        cam.orbit(0.0, 1e6);
        assert!(cam.pitch < std::f32::consts::FRAC_PI_2);
        assert_eq!(cam.auto_rotate, 0.0);
    }
}
