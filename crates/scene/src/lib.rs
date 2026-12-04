//! What is on screen: a few-body simulation on the CPU with orbit trails, a
//! large-N system integrated on the GPU, or a Kerr black hole ray traced on
//! the GPU. Shared by the browser and desktop builds, which call
//! [`Scene::frame`] once per displayed frame.

mod blackhole;
mod gpu;
mod scenario;
mod trails;

use glam::Vec3;
use render::{Gpu, OrbitCamera, PointVertex, Renderer};
use sim_core::Simulation;
use sim_core::integrators::IntegratorKind;
use sim_core::kepler::{self, Elements};
use sim_core::pn;
use sim_core::presets::{self, Preset};

pub use blackhole::{BLACK_HOLE_PRESETS, BlackHole, BlackHolePreset};
use gpu::spec;
pub use gpu::{
    AUTO_TREE_SOURCES, BLACK_HOLE_TAG, DEFAULT_THETA, GPU_PRESETS, GpuPreset, GpuRun,
    MAX_DIRECT_SOURCES, ParamSpec, SolverChoice,
};
pub use scenario::Scenario;
pub use sim_gpu::{LAGRANGIAN_FRACTIONS, Solver};
use trails::Trails;

/// Seed used when a scenario does not give one.
pub const DEFAULT_SEED: u64 = 1;
/// Trail samples kept per body.
const TRAIL_SAMPLES: usize = 900;
/// Trail samples per wall-clock second at the preset's default speed, so a
/// trail spans 900 / 240 = 3.75 s of default playback.
const TRAIL_SAMPLES_PER_SECOND: f64 = 240.0;
/// Upper bound on integrator steps per frame, so a pathological close
/// encounter slows the playback instead of freezing the page.
pub const MAX_STEPS_PER_FRAME: usize = 20_000;

/// The kinds of scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneKind {
    /// A few bodies integrated on the CPU in f64.
    FewBody,
    /// Many particles integrated on the GPU.
    Gpu,
    /// A Kerr black hole, ray traced on the GPU.
    BlackHole,
}

impl SceneKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::FewBody => "few-body",
            Self::Gpu => "gpu",
            Self::BlackHole => "black-hole",
        }
    }
}

/// A scene id and label, for building menus.
#[derive(Clone, Copy, Debug)]
pub struct SceneInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: SceneKind,
}

/// Every scene: few-body presets, then GPU scenes, then black holes.
pub fn catalog() -> Vec<SceneInfo> {
    let few = presets::PRESETS.iter().map(|p| SceneInfo {
        id: p.id,
        label: p.label,
        kind: SceneKind::FewBody,
    });
    let many = GPU_PRESETS.iter().map(|p| SceneInfo {
        id: p.id,
        label: p.label,
        kind: SceneKind::Gpu,
    });
    let holes = BLACK_HOLE_PRESETS.iter().map(|p| SceneInfo {
        id: p.id,
        label: p.label,
        kind: SceneKind::BlackHole,
    });
    few.chain(many).chain(holes).collect()
}

/// What happened during the last [`Scene::frame`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub steps: usize,
    /// The step cap was hit, so playback ran slower than requested.
    pub capped: bool,
}

/// Gravity choices of few-body scenes with relativity.
const GRAVITY_CHOICES: &[&str] = &["Newtonian", "1PN", "1PN + 2.5PN"];

const fn relativity_params(gravity: f64) -> [ParamSpec; 2] {
    [
        ParamSpec {
            choices: GRAVITY_CHOICES,
            ..spec("gravity", "gravity", 0.0, 2.0, 1.0, gravity)
        },
        spec("light_speed", "speed of light ×", 0.02, 2.0, 0.01, 1.0),
    ]
}

const PN1_PARAMS: [ParamSpec; 2] = relativity_params(1.0);
const INSPIRAL_PARAMS: [ParamSpec; 2] = relativity_params(2.0);

pub struct FewBody {
    pub sim: Simulation,
    pub preset: &'static Preset,
    /// Relativity settings (empty for Newtonian-only presets).
    params: &'static [ParamSpec],
    values: Vec<f64>,
    trails: Trails,
    /// Colour of each body (kept through mergers).
    colors: Vec<f32>,
    /// Mergers already applied to the trails.
    merges_seen: usize,
    /// Simulation time between trail samples (fixed per preset, so trail
    /// resolution does not depend on frame rate or playback speed).
    trail_spacing: f64,
    next_sample: f64,
}

impl FewBody {
    fn new(preset: &'static Preset) -> Self {
        let sim = preset.simulation();
        let n = sim.system.len();
        let params: &'static [ParamSpec] = match preset.relativity {
            None => &[],
            Some(r) if r.pn25 => &INSPIRAL_PARAMS,
            Some(_) => &PN1_PARAMS,
        };
        Self {
            sim,
            preset,
            params,
            values: params.iter().map(|p| p.default).collect(),
            trails: Trails::new(n, TRAIL_SAMPLES),
            colors: (0..n).map(|i| body_color(i, n)).collect(),
            merges_seen: 0,
            trail_spacing: preset.speed / TRAIL_SAMPLES_PER_SECOND,
            next_sample: 0.0,
        }
    }

    fn restart_trails(&mut self) {
        let n = self.sim.system.len();
        if self.trails.bodies() != n {
            self.trails = Trails::new(n, TRAIL_SAMPLES);
            self.colors = (0..n).map(|i| body_color(i, n)).collect();
        }
        self.trails.clear();
        self.next_sample = self.sim.system.time;
        self.merges_seen = 0;
    }

    /// Relativity parameters with their values.
    pub fn params(&self) -> Vec<(ParamSpec, f64)> {
        self.params
            .iter()
            .copied()
            .zip(self.values.iter().copied())
            .collect()
    }

    /// Set relativity parameter `key` and restart; false if there is none.
    fn set_value(&mut self, key: &str, value: f64) -> bool {
        let (Some(i), Some(base)) = (
            self.params.iter().position(|s| s.key == key),
            self.preset.relativity,
        ) else {
            return false;
        };
        if !value.is_finite() {
            return false;
        }
        let s = self.params[i];
        self.values[i] = value.clamp(s.min, s.max);
        if !s.choices.is_empty() {
            self.values[i] = self.values[i].round();
        }
        let get = |k: &str| self.values[self.params.iter().position(|s| s.key == k).unwrap()];
        let gravity = get("gravity");
        let rel = (gravity >= 1.0).then(|| pn::Relativity {
            c: base.c * get("light_speed"),
            pn1: true,
            pn25: gravity >= 2.0,
            ..base
        });
        self.sim.set_relativity(rel);
        self.restart_trails();
        true
    }

    /// The post-Newtonian terms in effect.
    pub fn relativity(&self) -> Option<pn::Relativity> {
        self.sim.system.active_relativity().copied()
    }

    /// Drop the trails of bodies removed by mergers since the last call.
    fn apply_merges(&mut self) {
        for m in &self.sim.merges()[self.merges_seen..] {
            self.trails.remove(m.removed);
            if m.removed < self.colors.len() {
                self.colors.remove(m.removed);
            }
        }
        self.merges_seen = self.sim.merges().len();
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
            self.apply_merges();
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
    FewBody(Box<FewBody>),
    Gpu(Box<GpuRun>),
    BlackHole(Box<BlackHole>),
}

/// Apsidal precession of a watched pair, measured and predicted.
#[derive(Clone, Debug)]
pub struct Precession {
    /// Names of the two bodies.
    pub pair: (String, String),
    /// Advance between the two most recent apocenters, radians.
    pub last: Option<f64>,
    /// Mean advance per orbit so far, radians.
    pub mean: Option<f64>,
    /// Orbits measured.
    pub orbits: usize,
    /// The 1PN prediction 6πGM/(c²a(1 − e²)) for the current osculating
    /// orbit (None without 1PN terms or once the pair has merged).
    pub predicted: Option<f64>,
    /// Current semi-major axis and eccentricity of the pair.
    pub a: Option<f64>,
    pub e: Option<f64>,
}

/// Orbital elements of a watched hierarchical triple (e.g. Kozai–Lidov).
#[derive(Clone, Copy, Debug)]
pub struct Watch {
    pub inner_e: f64,
    pub inner_a: f64,
    /// Mutual inclination of the inner and outer orbits, degrees.
    pub inclination_deg: f64,
}

pub struct Scene {
    pub content: Content,
    pub paused: bool,
    /// What the camera follows: a body index (few-body) or a tracked
    /// particle index (GPU scenes, see [`GpuRun::tracked_labels`]).
    pub follow: Option<usize>,
    /// Few-body scenes: simulation time per second of wall-clock time.
    /// (GPU scenes advance a fixed number of steps per frame instead.)
    pub speed: f64,
    pub last_frame: FrameStats,
    /// The renderer needs new points, trails or particle buffers (new
    /// scene, reset, or first frame).
    dirty: bool,
}

impl Scene {
    /// Load a scene by id. `count` (0 = the preset's default) and `seed`
    /// apply to GPU scenes.
    pub fn load(id: &str, count: usize, seed: u64) -> Option<Self> {
        if let Some(preset) = gpu::find(id) {
            let run = GpuRun::new(preset, count, seed, None);
            return Some(Self::with_content(Content::Gpu(Box::new(run)), 0.0));
        }
        if let Some(preset) = blackhole::find(id) {
            let bh = BlackHole::new(preset, None);
            return Some(Self::with_content(Content::BlackHole(Box::new(bh)), 0.0));
        }
        let preset = presets::find(id)?;
        Some(Self::with_content(
            Content::FewBody(Box::new(FewBody::new(preset))),
            preset.speed,
        ))
    }

    fn with_content(content: Content, speed: f64) -> Self {
        Self {
            content,
            paused: false,
            follow: None,
            speed,
            last_frame: FrameStats::default(),
            dirty: true,
        }
    }

    pub fn id(&self) -> &'static str {
        match &self.content {
            Content::FewBody(f) => f.preset.id,
            Content::Gpu(g) => g.preset.id,
            Content::BlackHole(b) => b.preset.id,
        }
    }

    pub fn kind(&self) -> SceneKind {
        match &self.content {
            Content::FewBody(_) => SceneKind::FewBody,
            Content::Gpu(_) => SceneKind::Gpu,
            Content::BlackHole(_) => SceneKind::BlackHole,
        }
    }

    pub fn description(&self) -> &'static str {
        match &self.content {
            Content::FewBody(f) => f.preset.description,
            Content::Gpu(g) => g.preset.description,
            Content::BlackHole(b) => b.preset.description,
        }
    }

    pub fn few_body(&self) -> Option<&FewBody> {
        match &self.content {
            Content::FewBody(f) => Some(f),
            _ => None,
        }
    }

    pub fn gpu_run(&self) -> Option<&GpuRun> {
        match &self.content {
            Content::Gpu(g) => Some(g),
            _ => None,
        }
    }

    pub fn gpu_run_mut(&mut self) -> Option<&mut GpuRun> {
        match &mut self.content {
            Content::Gpu(g) => Some(g),
            _ => None,
        }
    }

    pub fn black_hole(&self) -> Option<&BlackHole> {
        match &self.content {
            Content::BlackHole(b) => Some(b),
            _ => None,
        }
    }

    /// The scene's adjustable parameters with their current values: GPU
    /// initial conditions, black hole settings, or the relativity of a
    /// few-body scene (empty for Newtonian-only ones).
    pub fn params(&self) -> Vec<(ParamSpec, f64)> {
        let (specs, values) = match &self.content {
            Content::Gpu(g) => (g.preset.params, g.values()),
            Content::BlackHole(b) => (b.preset.params, b.values()),
            Content::FewBody(f) => return f.params(),
        };
        specs.iter().copied().zip(values.iter().copied()).collect()
    }

    /// Unit of simulation time ("" for N-body units).
    pub fn time_unit(&self) -> &'static str {
        match &self.content {
            Content::FewBody(f) => f.preset.time_unit,
            _ => "",
        }
    }

    /// The watched pair's apsidal precession (few-body scenes that watch
    /// one).
    pub fn precession(&self) -> Option<Precession> {
        let f = self.few_body()?;
        let t = f.sim.apsides()?;
        let (i, j) = t.pair;
        let name = |k: usize| {
            f.preset
                .names
                .get(k)
                .map_or_else(|| format!("body {}", k + 1), |s| s.to_string())
        };
        let sys = &f.sim.system;
        let merged = !f.sim.merges().is_empty();
        let el = (!merged && i.max(j) < sys.len())
            .then(|| Elements::of_pair(&sys.particles, i, j, sys.g))
            .filter(|el| el.is_bound());
        let predicted = match (f.relativity(), el) {
            (Some(rel), Some(el)) if rel.pn1 => Some(pn::precession_per_orbit(
                sys.g * (sys.particles.mass[i] + sys.particles.mass[j]),
                rel.c,
                el.a,
                el.e,
            )),
            _ => None,
        };
        Some(Precession {
            pair: (name(i), name(j)),
            last: t.shifts.last().copied(),
            mean: t.mean_shift(),
            orbits: t.shifts.len(),
            predicted,
            a: el.map(|e| e.a),
            e: el.map(|e| e.e),
        })
    }

    /// Few-body scenes: number of mergers so far.
    pub fn merges(&self) -> usize {
        self.few_body().map_or(0, |f| f.sim.merges().len())
    }

    /// Distance between the two black holes of a GPU scene that has two
    /// (as of the latest readback).
    pub fn black_hole_separation(&self) -> Option<f64> {
        self.gpu_run()?.black_hole_separation()
    }

    /// Simulation time (of the backdrop, for black holes).
    pub fn time(&self) -> f64 {
        match &self.content {
            Content::FewBody(f) => f.sim.system.time,
            Content::Gpu(g) => g.time(),
            Content::BlackHole(b) => b.backdrop().map_or(0.0, GpuRun::time),
        }
    }

    /// Integration steps since the start of the run.
    pub fn total_steps(&self) -> u64 {
        match &self.content {
            Content::FewBody(f) => f.sim.steps(),
            Content::Gpu(g) => g.steps(),
            Content::BlackHole(b) => b.backdrop().map_or(0, GpuRun::steps),
        }
    }

    /// |ΔE/E₀| since the start of the run (GPU: as of the latest readback).
    /// `None` for restricted encounters, whose point masses are on a
    /// parabolic orbit with E₀ ≈ 0, so a relative error means nothing.
    pub fn energy_error(&self) -> Option<f64> {
        match &self.content {
            // A merger takes the pair's binding energy with it.
            Content::FewBody(f) if !f.sim.merges().is_empty() => None,
            Content::FewBody(f) => Some(f.sim.drift().energy),
            Content::Gpu(g) if g.is_restricted() => None,
            Content::Gpu(g) => g.energies().map(|(base, e)| e.energy_error(&base)),
            Content::BlackHole(_) => None,
        }
    }

    pub fn body_count(&self) -> usize {
        match &self.content {
            Content::FewBody(f) => f.sim.system.len(),
            Content::Gpu(g) => g.count(),
            Content::BlackHole(b) => b.backdrop().map_or(0, GpuRun::count),
        }
    }

    pub fn simulation(&self) -> Option<&Simulation> {
        self.few_body().map(|f| &f.sim)
    }

    /// The watched triple's elements, for presets that declare one.
    /// Osculating semi-major axis and eccentricity of the scene's main
    /// pair: the pair whose precession is measured, the inner binary of a
    /// watched triple, or the only two bodies. None for other scenes, once
    /// the pair has merged, or while it is unbound.
    pub fn pair_elements(&self) -> Option<(f64, f64)> {
        let f = self.few_body()?;
        let sys = &f.sim.system;
        let (i, j) = match (f.sim.apsides(), f.preset.watch) {
            (Some(t), _) => t.pair,
            (None, Some((pair, _))) => pair,
            (None, None) if sys.len() == 2 => (0, 1),
            _ => return None,
        };
        if !f.sim.merges().is_empty() || i.max(j) >= sys.len() {
            return None;
        }
        let el = Elements::of_pair(&sys.particles, i, j, sys.g);
        el.is_bound().then_some((el.a, el.e))
    }

    pub fn watch(&self) -> Option<Watch> {
        let f = self.few_body()?;
        let (pair, k) = f.preset.watch?;
        let (inner, _, inc) =
            kepler::triple_elements(&f.sim.system.particles, pair, k, f.sim.system.g);
        Some(Watch {
            inner_e: inner.e,
            inner_a: inner.a,
            inclination_deg: inc.to_degrees(),
        })
    }

    /// Labels of what the camera can follow, indexed as [`Scene::follow`].
    pub fn follow_options(&self) -> Vec<String> {
        match &self.content {
            Content::FewBody(f) => {
                let n = f.sim.system.len();
                let named = f.preset.names.len() == n && f.sim.merges().is_empty();
                (0..n)
                    .map(|i| match named {
                        true => f.preset.names[i].to_string(),
                        false => {
                            format!("body {} (m = {:.3})", i + 1, f.sim.system.particles.mass[i])
                        }
                    })
                    .collect()
            }
            Content::Gpu(g) => g.tracked_labels().iter().map(|s| s.to_string()).collect(),
            Content::BlackHole(_) => vec![],
        }
    }

    fn follow_count(&self) -> usize {
        match &self.content {
            Content::FewBody(f) => f.sim.system.len(),
            Content::Gpu(g) => g.tracked_labels().len(),
            Content::BlackHole(_) => 0,
        }
    }

    /// Where followed object `k` is now.
    fn follow_position(&self, k: usize) -> Option<Vec3> {
        match &self.content {
            Content::FewBody(f) => f.sim.system.particles.pos.get(k).map(|x| x.as_vec3()),
            Content::Gpu(g) => g.tracked_position(k),
            Content::BlackHole(_) => None,
        }
    }

    /// The followable object (a few-body body, or a galaxy center) nearest
    /// screen point (`x`, `y`) (pixels from the top left of a `width` ×
    /// `height` viewport), within `radius` pixels.
    pub fn pick(
        &self,
        renderer: &Renderer,
        (width, height): (f32, f32),
        (x, y): (f32, f32),
        radius: f32,
    ) -> Option<usize> {
        let m = renderer.camera.view_proj(width / height);
        (0..self.follow_count())
            .filter_map(|i| {
                let c = m * self.follow_position(i)?.extend(1.0);
                (c.w > 0.0).then(|| {
                    let sx = (c.x / c.w * 0.5 + 0.5) * width;
                    let sy = (0.5 - c.y / c.w * 0.5) * height;
                    (i, (sx - x).hypot(sy - y))
                })
            })
            .filter(|&(_, d)| d <= radius)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    /// Restart the simulation from its initial conditions.
    pub fn reset(&mut self) {
        match &mut self.content {
            Content::FewBody(f) => {
                f.sim.reset();
                f.restart_trails();
            }
            Content::Gpu(g) => g.reset(),
            Content::BlackHole(b) => b.reset(),
        }
        self.dirty = true;
    }

    /// Rebuild a GPU scene with a new particle count and/or seed, keeping
    /// its parameters and integration settings (few-body scenes: no-op).
    pub fn rebuild_gpu(&mut self, count: Option<usize>, seed: Option<u64>) -> Result<(), String> {
        if self.gpu_run().is_none() {
            return Ok(());
        }
        let mut s = self.scenario();
        s.n = count.or(s.n);
        s.seed = seed.or(s.seed);
        let (follow, paused) = (self.follow, self.paused);
        *self = Self::from_scenario(&s)?;
        (self.follow, self.paused) = (follow, paused);
        Ok(())
    }

    /// Set parameter `key` (see [`params`](Self::params)): a GPU initial
    /// condition (restarts the run) or a black hole setting (takes effect
    /// next frame). False if the scene has no such parameter.
    pub fn set_param_value(&mut self, key: &str, value: f64) -> bool {
        match &mut self.content {
            Content::Gpu(g) => {
                let changed = g.set_value(key, value);
                self.dirty |= changed;
                changed
            }
            Content::BlackHole(b) => b.set_value(key, value),
            Content::FewBody(f) => {
                let changed = f.set_value(key, value);
                self.dirty |= changed;
                changed
            }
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
    pub fn configure_view(&mut self, renderer: &mut Renderer) {
        match &mut self.content {
            Content::BlackHole(b) => b.configure_camera(&mut renderer.camera),
            Content::Gpu(g) => {
                let encounter = g.tracked_labels().len() >= 2;
                let disk = !g.tracked_labels().is_empty();
                renderer.camera = OrbitCamera {
                    distance: g.preset.view_distance as f32,
                    ..OrbitCamera::default()
                };
                if encounter {
                    // Encounters orbit in the xy plane: look at it from slightly above.
                    renderer.camera.yaw = 0.0;
                    renderer.camera.pitch = 0.35;
                    renderer.camera.auto_rotate = 0.0;
                } else if disk {
                    // An inclined view of a disk in the xy plane.
                    renderer.camera.yaw = 0.0;
                    renderer.camera.pitch = 0.75;
                    renderer.camera.auto_rotate = 0.03;
                }
                renderer.point_size_px = 3.0;
                renderer.brightness = render::auto_brightness(g.count());
                renderer.color_mode = g.preset.color_mode;
                renderer.speed_scale = g.preset.speed_scale;
            }
            Content::FewBody(f) => {
                // Presets orbit mostly in the xy plane: look at it nearly face-on.
                renderer.camera = OrbitCamera {
                    distance: f.preset.view_distance as f32,
                    yaw: 0.0,
                    pitch: f.preset.view_pitch as f32,
                    auto_rotate: 0.0,
                    ..OrbitCamera::default()
                };
                renderer.point_size_px = if f.sim.system.len() > 8 { 7.0 } else { 11.0 };
                renderer.brightness = 1.0;
            }
        }
    }

    /// Advance by `dt` seconds of wall-clock time and draw a frame: CPU
    /// physics first, then one GPU submission with this frame's GPU steps,
    /// the scene and post-processing.
    pub fn frame(&mut self, renderer: &mut Renderer, gpu: &mut Gpu, dt: f64) -> FrameStats {
        let mut stats = self.update(dt);
        let attach = self.dirty;
        self.sync(renderer, gpu);
        if let Some(target) = self.follow.and_then(|k| self.follow_position(k)) {
            // Ease towards the target so jumps (readback cadence, picking)
            // don't jerk the view.
            let t = 1.0 - (-8.0 * dt as f32).exp();
            renderer.camera.target = renderer.camera.target.lerp(target, t);
        }

        let paused = self.paused;
        match &mut self.content {
            Content::Gpu(g) => {
                let want = if paused { 0 } else { g.steps_per_frame };
                let mut encoded = 0;
                if renderer.frame(gpu, dt as f32, |encoder, timestamps| {
                    encoded = g.encode(encoder, want, timestamps);
                }) {
                    g.after_submit();
                }
                stats.steps = encoded as usize;
            }
            Content::FewBody(_) => {
                renderer.frame(gpu, dt as f32, |_, _| {});
            }
            Content::BlackHole(b) => {
                stats.steps = b.frame(renderer, gpu, dt as f32, attach, paused) as usize;
            }
        }
        self.last_frame = stats;
        stats
    }

    /// Advance a few-body simulation by `dt` seconds of wall-clock time
    /// without drawing (GPU scenes only advance in [`frame`](Self::frame)).
    pub fn update(&mut self, dt: f64) -> FrameStats {
        let stats = match &mut self.content {
            Content::FewBody(f) if !self.paused => f.advance(self.speed * dt),
            _ => FrameStats::default(),
        };
        self.last_frame = stats;
        stats
    }

    /// Upload whatever changed to the renderer.
    fn sync(&mut self, renderer: &mut Renderer, gpu: &Gpu) {
        match &mut self.content {
            Content::Gpu(g) => {
                if self.dirty {
                    renderer.set_image_source(gpu, None);
                    renderer.set_points(gpu, &[]);
                    renderer.set_trails(gpu, &[], 0);
                    g.detach();
                    renderer.brightness = render::auto_brightness(g.count());
                }
                g.sync(renderer, gpu);
            }
            Content::FewBody(f) => {
                if self.dirty {
                    renderer.set_particle_source(gpu, None);
                    renderer.set_image_source(gpu, None);
                }
                let colors = &f.colors;
                let color = |i: usize| colors.get(i).copied().unwrap_or(0.5);
                let points: Vec<PointVertex> = f
                    .sim
                    .system
                    .particles
                    .pos
                    .iter()
                    .enumerate()
                    .map(|(i, x)| PointVertex::new(*x, color(i)))
                    .collect();
                renderer.update_points(gpu, &points);
                let (data, samples) = f.trails.vertices(color);
                renderer.set_trails(gpu, data, samples as u32);
            }
            Content::BlackHole(_) => {
                if self.dirty {
                    // The image source is attached in BlackHole::frame,
                    // once the tracer exists.
                    renderer.set_particle_source(gpu, None);
                    renderer.set_points(gpu, &[]);
                    renderer.set_trails(gpu, &[], 0);
                }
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
            assert_eq!(scene.kind(), info.kind);
            if info.kind == SceneKind::Gpu {
                assert_eq!(scene.body_count(), 1000);
            }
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
    fn merging_black_holes_drop_a_body_and_its_trail() {
        let mut scene = Scene::load("bbh", 0, 0).unwrap();
        for _ in 0..1000 {
            scene.update(0.25);
            if scene.merges() > 0 {
                break;
            }
        }
        assert_eq!(scene.merges(), 1);
        assert_eq!(scene.body_count(), 1);
        assert_eq!(scene.few_body().unwrap().trails.bodies(), 1);
        assert_eq!(scene.follow_options().len(), 1);
        assert!(scene.energy_error().is_none());
        let p = scene.precession().unwrap();
        assert!(p.orbits >= 5 && p.predicted.is_none(), "{p:?}");
        // The lone remnant keeps drifting at the playback speed (an
        // unconstrained adaptive step used to run the clock away).
        let (t0, speed) = (scene.time(), scene.speed);
        for _ in 0..600 {
            scene.update(1.0 / 60.0);
        }
        let dt = scene.time() - t0;
        assert!((dt - 10.0 * speed).abs() < 1e-6 * speed, "advanced {dt}");
        let x = scene.simulation().unwrap().system.particles.pos[0];
        assert!(x.is_finite() && x.length() < 1.0, "remnant at {x}");
        scene.reset();
        assert_eq!(scene.body_count(), 2);
        assert_eq!(scene.few_body().unwrap().trails.bodies(), 2);
    }

    #[test]
    fn s2_precession_is_reported_with_its_prediction() {
        let mut scene = Scene::load("s-stars", 0, 0).unwrap();
        assert_eq!(scene.time_unit(), "yr");
        assert_eq!(scene.follow_options()[1], "S2");
        while scene.precession().unwrap().orbits < 1 {
            scene.update(1.0);
        }
        let p = scene.precession().unwrap();
        let arcmin = |x: f64| x.to_degrees() * 60.0;
        assert_eq!(p.pair, ("Sgr A*".to_string(), "S2".to_string()));
        assert!((arcmin(p.last.unwrap()) - 12.1).abs() < 0.3, "{p:?}");
        assert!((arcmin(p.predicted.unwrap()) - 12.1).abs() < 0.3, "{p:?}");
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
