//! What is on screen: either a static star field or a live few-body
//! simulation with orbit trails. Shared by the browser and desktop builds.

mod trails;

use render::{Gpu, OrbitCamera, PointVertex, Renderer};
use sim_core::integrators::IntegratorKind;
use sim_core::presets::{self, Preset};
use sim_core::{Simulation, ic};

use trails::Trails;

/// Id of the static Plummer-sphere scene (not a simulation preset).
pub const STATIC_CLUSTER_ID: &str = "plummer";

/// Speed (N-body units) that maps to the hottest colour in the static cluster.
const SPEED_SCALE: f64 = 1.2;
/// Trail samples kept per body.
const TRAIL_SAMPLES: usize = 900;
/// Trail samples per wall-clock second at the preset's default speed, so a
/// trail spans 900 / 240 = 3.75 s of default playback.
const TRAIL_SAMPLES_PER_SECOND: f64 = 240.0;
/// Upper bound on integrator steps per frame, so a pathological close
/// encounter slows the playback instead of freezing the page.
pub const MAX_STEPS_PER_FRAME: usize = 20_000;

/// A scene id and label, for building menus.
#[derive(Clone, Copy, Debug)]
pub struct SceneInfo {
    pub id: &'static str,
    pub label: &'static str,
}

/// Every scene, simulation presets first.
pub fn catalog() -> Vec<SceneInfo> {
    presets::PRESETS
        .iter()
        .map(|p| SceneInfo {
            id: p.id,
            label: p.label,
        })
        .chain([SceneInfo {
            id: STATIC_CLUSTER_ID,
            label: "Plummer sphere (static)",
        }])
        .collect()
}

/// What happened during the last [`Scene::update`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub steps: usize,
    /// The step cap was hit, so playback ran slower than requested.
    pub capped: bool,
}

pub struct FewBody {
    pub sim: Simulation,
    pub preset: &'static Preset,
    trails: Trails,
    /// Simulation time between trail samples (fixed per preset, so trail
    /// resolution does not depend on frame rate or playback speed).
    trail_spacing: f64,
    next_sample: f64,
}

impl FewBody {
    fn restart_trails(&mut self) {
        self.trails.clear();
        self.next_sample = self.sim.system.time;
    }

    /// Advance by `duration`, sampling trails every `trail_spacing` of simulation time.
    fn advance(&mut self, duration: f64) -> FrameStats {
        let target = self.sim.system.time + duration;
        let tol = 1e-12 * target.abs().max(1.0);
        let mut stats = FrameStats::default();
        while self.sim.system.time < target - tol {
            let until = self.next_sample.min(target);
            let r = self.sim.advance(
                until - self.sim.system.time,
                MAX_STEPS_PER_FRAME - stats.steps,
            );
            stats.steps += r.steps;
            if self.sim.system.time >= self.next_sample - tol {
                self.trails.push(&self.sim.system.particles.pos);
                self.next_sample = self.sim.system.time + self.trail_spacing;
            }
            if r.capped {
                stats.capped = true;
                break;
            }
        }
        stats
    }
}

pub enum Content {
    Static { count: usize, seed: u64 },
    FewBody(Box<FewBody>),
}

pub struct Scene {
    pub content: Content,
    pub paused: bool,
    /// Simulation time per second of wall-clock time.
    pub speed: f64,
    pub last_frame: FrameStats,
    /// Points need re-uploading (new scene or reset).
    dirty: bool,
}

impl Scene {
    /// Load a scene by id: a simulation preset or [`STATIC_CLUSTER_ID`].
    pub fn load(id: &str, count: usize, seed: u64) -> Option<Self> {
        if id == STATIC_CLUSTER_ID {
            return Some(Self::with_content(Content::Static { count, seed }, 0.0));
        }
        let preset = presets::find(id)?;
        let sim = preset.simulation();
        let trails = Trails::new(sim.system.len(), TRAIL_SAMPLES);
        Some(Self::with_content(
            Content::FewBody(Box::new(FewBody {
                sim,
                preset,
                trails,
                trail_spacing: preset.speed / TRAIL_SAMPLES_PER_SECOND,
                next_sample: 0.0,
            })),
            preset.speed,
        ))
    }

    fn with_content(content: Content, speed: f64) -> Self {
        Self {
            content,
            paused: false,
            speed,
            last_frame: FrameStats::default(),
            dirty: true,
        }
    }

    pub fn id(&self) -> &'static str {
        match &self.content {
            Content::Static { .. } => STATIC_CLUSTER_ID,
            Content::FewBody(f) => f.preset.id,
        }
    }

    pub fn description(&self) -> &'static str {
        match &self.content {
            Content::Static { .. } => {
                "A Plummer sphere sampled in Hénon units, drawn but not yet \
                 evolved: large-N GPU gravity arrives in Phase 2."
            }
            Content::FewBody(f) => f.preset.description,
        }
    }

    pub fn few_body(&self) -> Option<&FewBody> {
        match &self.content {
            Content::FewBody(f) => Some(f),
            Content::Static { .. } => None,
        }
    }

    pub fn simulation(&self) -> Option<&Simulation> {
        self.few_body().map(|f| &f.sim)
    }

    /// Restart the simulation from its initial conditions.
    pub fn reset(&mut self) {
        if let Content::FewBody(f) = &mut self.content {
            f.sim.reset();
            f.restart_trails();
            self.dirty = true;
        }
    }

    /// Switch integrator and restart. `param` is dt, or η when adaptive;
    /// `None` uses the preset's default for that integrator.
    pub fn set_integrator(&mut self, kind: IntegratorKind, param: Option<f64>) {
        if let Content::FewBody(f) = &mut self.content {
            let param = param.unwrap_or_else(|| f.preset.param_for(kind));
            f.sim.set_integrator(kind, param);
            f.restart_trails();
            self.dirty = true;
        }
    }

    /// Camera and sprite settings suited to this scene. Call once after loading.
    pub fn configure_view(&self, renderer: &mut Renderer) {
        match &self.content {
            Content::Static { count, .. } => {
                renderer.camera = OrbitCamera::default();
                renderer.point_size_px = 3.0;
                renderer.brightness = render::auto_brightness(*count);
            }
            Content::FewBody(f) => {
                // Presets orbit mostly in the xy plane: look at it nearly face-on.
                renderer.camera = OrbitCamera {
                    distance: f.preset.view_distance as f32,
                    yaw: 0.0,
                    pitch: 0.3,
                    auto_rotate: 0.0,
                    ..OrbitCamera::default()
                };
                renderer.point_size_px = if f.sim.system.len() > 8 { 7.0 } else { 11.0 };
                renderer.brightness = 1.0;
            }
        }
    }

    /// Advance the simulation by `dt` seconds of wall-clock time.
    pub fn update(&mut self, dt: f64) -> FrameStats {
        let stats = match &mut self.content {
            Content::FewBody(f) if !self.paused => f.advance(self.speed * dt),
            _ => FrameStats::default(),
        };
        self.last_frame = stats;
        stats
    }

    /// Upload whatever changed to the GPU.
    pub fn sync(&mut self, renderer: &mut Renderer, gpu: &Gpu) {
        match &mut self.content {
            Content::Static { count, seed } => {
                if self.dirty {
                    let p = ic::plummer_sphere(*count, *seed);
                    let points = PointVertex::from_particles(&p.pos, &p.vel, SPEED_SCALE);
                    renderer.set_points(gpu, &points);
                    renderer.brightness = render::auto_brightness(*count);
                    renderer.set_trails(gpu, &[], 0);
                }
            }
            Content::FewBody(f) => {
                let n = f.sim.system.len();
                let points: Vec<PointVertex> = f
                    .sim
                    .system
                    .particles
                    .pos
                    .iter()
                    .enumerate()
                    .map(|(i, x)| PointVertex::new(*x, body_color(i, n)))
                    .collect();
                renderer.update_points(gpu, &points);
                let (data, samples) = f.trails.vertices(|i| body_color(i, n));
                renderer.set_trails(gpu, data, samples as u32);
            }
        }
        self.dirty = false;
    }
}

/// Spread bodies across the palette so each is distinguishable.
fn body_color(i: usize, n: usize) -> f32 {
    if n <= 1 {
        0.5
    } else {
        i as f32 / (n - 1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_catalog_entry_loads() {
        for info in catalog() {
            let scene = Scene::load(info.id, 1000, 1).expect(info.id);
            assert_eq!(scene.id(), info.id);
        }
        assert!(Scene::load("nope", 10, 1).is_none());
    }

    #[test]
    fn paused_scene_does_not_advance() {
        let mut scene = Scene::load("figure8", 0, 0).unwrap();
        scene.paused = true;
        assert_eq!(scene.update(0.1).steps, 0);
        scene.paused = false;
        assert!(scene.update(0.1).steps > 0);
        assert!(scene.simulation().unwrap().system.time > 0.0);
        scene.reset();
        assert_eq!(scene.simulation().unwrap().system.time, 0.0);
    }

    #[test]
    fn trail_sampling_follows_simulation_time_not_frames() {
        // One long frame and many short frames covering the same simulated
        // time should record (nearly) the same number of trail samples.
        let mut one = Scene::load("binary", 0, 0).unwrap();
        one.update(1.0);
        let mut many = Scene::load("binary", 0, 0).unwrap();
        for _ in 0..60 {
            many.update(1.0 / 60.0);
        }
        let count = |s: &Scene| s.few_body().unwrap().trails.filled();
        let (a, b) = (count(&one), count(&many));
        // Samples land on whole integrator steps, so frame boundaries shift
        // them slightly; allow a few percent.
        assert!(
            a > 100 && a.abs_diff(b) * 100 <= 3 * a,
            "{a} vs {b} samples"
        );
    }
}
