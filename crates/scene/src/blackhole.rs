//! Black hole scenes: a Kerr black hole and its accretion disk, ray traced
//! on the GPU ([`sim_gpu::KerrTracer`]).
//!
//! The orbit camera is the observer: its pitch sets the inclination
//! (θ = 90° − pitch, so 90° is edge-on), its distance the Boyer–Lindquist
//! radius in units of M, and its yaw the azimuth (which only turns the
//! sky). Inclination and distance are also parameters, so they show in the
//! panel and are saved in scenarios; whichever moved last wins.

use render::{Gpu, ImageSource, OrbitCamera, Renderer};
use sim_core::kerr::Kerr;
use sim_gpu::{KerrTracer, KerrView, Sky};

use crate::gpu::{ParamSpec, spec};

/// A black hole scene: a label and the defaults of its parameters.
#[derive(Debug)]
pub struct BlackHolePreset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub params: &'static [ParamSpec],
}

impl BlackHolePreset {
    pub fn default_params(&self) -> Vec<f64> {
        self.params.iter().map(|p| p.default).collect()
    }
}

/// Distance limits of the camera, in M.
const MIN_DISTANCE: f64 = 4.0;
const MAX_DISTANCE: f64 = 500.0;

/// The parameters every black hole scene has, with its own defaults.
const fn params(
    spin: f64,
    inclination: f64,
    distance: f64,
    fov: f64,
    disk_outer: f64,
    sky: f64,
) -> [ParamSpec; 9] {
    [
        spec("spin", "spin a/M", -0.998, 0.998, 0.001, spin),
        spec("inclination", "inclination °", 1.0, 179.0, 0.1, inclination),
        spec(
            "distance",
            "distance r/M",
            MIN_DISTANCE,
            MAX_DISTANCE,
            0.5,
            distance,
        ),
        spec("fov", "field of view °", 5.0, 120.0, 1.0, fov),
        spec(
            "disk_outer",
            "disk edge r/M (0: none)",
            0.0,
            60.0,
            0.5,
            disk_outer,
        ),
        spec(
            "temperature",
            "disk peak T (K)",
            1500.0,
            40000.0,
            100.0,
            9000.0,
        ),
        spec("disk_gain", "disk brightness", 0.05, 4.0, 0.05, 1.0),
        ParamSpec {
            choices: &["stars", "grid", "none"],
            ..spec("sky", "sky", 0.0, 2.0, 1.0, sky)
        },
        spec("sky_gain", "sky brightness", 0.0, 4.0, 0.05, 1.0),
    ]
}

const KERR: [ParamSpec; 9] = params(0.9, 80.0, 30.0, 40.0, 20.0, 0.0);
const SCHWARZSCHILD: [ParamSpec; 9] = params(0.0, 80.0, 30.0, 40.0, 20.0, 0.0);
const RETROGRADE: [ParamSpec; 9] = params(-0.9, 80.0, 30.0, 40.0, 20.0, 0.0);
const SHADOW: [ParamSpec; 9] = params(0.998, 90.0, 60.0, 22.0, 0.0, 1.0);

pub static BLACK_HOLE_PRESETS: &[BlackHolePreset] = &[
    BlackHolePreset {
        id: "kerr",
        label: "Kerr black hole (a = 0.9)",
        description: "A rapidly spinning black hole with a thin Novikov–Thorne disk from the ISCO \
            outwards, seen from 80°. Light from the far side of the disk is bent over and under the \
            hole; the approaching (left) side is Doppler-boosted and bluer, the receding side dimmer \
            and redder. Drag to change the inclination, scroll to change the distance.",
        params: &KERR,
    },
    BlackHolePreset {
        id: "schwarzschild",
        label: "Schwarzschild black hole (a = 0)",
        description: "A non-rotating black hole: the shadow is a circle of radius √27 M (as seen \
            from far away) and the disk starts at the ISCO, 6 M. Beaming still brightens the \
            approaching side.",
        params: &SCHWARZSCHILD,
    },
    BlackHolePreset {
        id: "kerr-retrograde",
        label: "Retrograde disk (a = −0.9)",
        description: "The same hole spinning against the disk: the ISCO moves out to 8.7 M, so the \
            disk's inner edge sits much further from the shadow, and the shadow's flattened side \
            swaps to the right.",
        params: &RETROGRADE,
    },
    BlackHolePreset {
        id: "kerr-shadow",
        label: "Kerr shadow (a = 0.998, edge-on)",
        description: "No disk, a coordinate grid on the sky: the shadow of a near-extremal hole seen \
            edge-on is D-shaped, flattened and shifted on the side where photons orbit with the \
            spin. The grid shows how strongly the sky is lensed near the photon ring.",
        params: &SHADOW,
    },
];

pub fn find(id: &str) -> Option<&'static BlackHolePreset> {
    BLACK_HOLE_PRESETS.iter().find(|p| p.id == id)
}

pub struct BlackHole {
    pub preset: &'static BlackHolePreset,
    values: Vec<f64>,
    tracer: Option<KerrTracer>,
    /// Parameters changed the view: move the camera to match next frame.
    camera_from_values: bool,
    /// Measured GPU time per million rays (moving average), when the
    /// device has timestamp queries.
    ms_per_mray: Option<f64>,
    /// Rays traced in the frame before, whose time the renderer reports.
    last_rays: u64,
}

/// GPU time to aim for per coarse pass while the view moves.
const MOVING_BUDGET_MS: f64 = 8.0;

impl BlackHole {
    /// `values`: one per preset parameter (None: the defaults).
    pub fn new(preset: &'static BlackHolePreset, values: Option<Vec<f64>>) -> Self {
        let values = values.unwrap_or_else(|| preset.default_params());
        assert_eq!(values.len(), preset.params.len());
        Self {
            preset,
            values,
            tracer: None,
            camera_from_values: true,
            ms_per_mray: None,
            last_rays: 0,
        }
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    fn get(&self, key: &str) -> f64 {
        let i = self
            .preset
            .params
            .iter()
            .position(|s| s.key == key)
            .unwrap_or_else(|| panic!("black hole has no parameter {key:?}"));
        self.values[i]
    }

    /// Set parameter `key` (clamped to its range); false if there is no
    /// such parameter.
    pub fn set_value(&mut self, key: &str, value: f64) -> bool {
        let Some(i) = self.preset.params.iter().position(|s| s.key == key) else {
            return false;
        };
        if !value.is_finite() {
            return false;
        }
        let s = self.preset.params[i];
        self.values[i] = value.clamp(s.min, s.max);
        if s.choices.len() > 1 {
            self.values[i] = self.values[i].round();
        }
        if matches!(key, "inclination" | "distance" | "fov") {
            self.camera_from_values = true;
        }
        true
    }

    pub fn kerr(&self) -> Kerr {
        Kerr::new(self.get("spin"))
    }

    /// Outer radius of the disk, None without one (or one inside the ISCO).
    pub fn disk_outer(&self) -> Option<f64> {
        let r = self.get("disk_outer");
        (r > self.kerr().isco()).then_some(r)
    }

    /// Full-resolution samples per pixel so far, and the target.
    pub fn samples(&self) -> (u32, u32) {
        self.tracer
            .as_ref()
            .map_or((0, 0), |t| (t.samples(), t.max_samples))
    }

    /// Point the camera like the parameters say.
    pub fn configure_camera(&mut self, camera: &mut OrbitCamera) {
        *camera = OrbitCamera {
            target: Default::default(),
            yaw: 0.0,
            pitch: (90.0 - self.get("inclination")).to_radians() as f32,
            distance: self.get("distance") as f32,
            fov_y: (self.get("fov") as f32).to_radians(),
            auto_rotate: 0.0,
        };
        self.camera_from_values = false;
    }

    /// Two-way sync with the orbit camera: parameter changes move the
    /// camera, otherwise camera moves (drag, scroll) update the parameters.
    fn sync_camera(&mut self, camera: &mut OrbitCamera) {
        if self.camera_from_values {
            let yaw = camera.yaw;
            self.configure_camera(camera);
            camera.yaw = yaw;
            return;
        }
        camera.target = Default::default();
        camera.auto_rotate = 0.0;
        camera.distance = camera
            .distance
            .clamp(MIN_DISTANCE as f32, MAX_DISTANCE as f32);
        // Rounded, so a still camera gives exactly the same view (and
        // scenarios stay short).
        let hundredths = |x: f64| (x * 100.0).round() / 100.0;
        let inc = hundredths(90.0 - (camera.pitch as f64).to_degrees());
        let dist = hundredths(camera.distance as f64);
        for (key, v) in [("inclination", inc.clamp(1.0, 179.0)), ("distance", dist)] {
            let i = self
                .preset
                .params
                .iter()
                .position(|s| s.key == key)
                .unwrap();
            self.values[i] = v;
        }
    }

    /// What the tracer draws, seen from azimuth 0 with the parameters'
    /// field of view (the live view follows the camera instead).
    pub fn initial_view(&self) -> KerrView {
        self.view(&OrbitCamera {
            yaw: 0.0,
            fov_y: (self.get("fov") as f32).to_radians(),
            ..OrbitCamera::default()
        })
    }

    fn view(&self, camera: &OrbitCamera) -> KerrView {
        KerrView {
            spin: self.get("spin") as f32,
            r: self.get("distance") as f32,
            theta: (self.get("inclination") as f32).to_radians(),
            phi: camera.yaw,
            fov_y: camera.fov_y,
            disk_outer: self.disk_outer().map(|r| r as f32),
            disk_temperature: self.get("temperature") as f32,
            disk_gain: self.get("disk_gain") as f32,
            sky: Sky::ALL[(self.get("sky") as usize).min(2)],
            sky_gain: self.get("sky_gain") as f32,
        }
    }

    /// Trace (one refinement pass of) the image and draw a frame.
    pub(crate) fn frame(&mut self, renderer: &mut Renderer, gpu: &mut Gpu, dt: f32, attach: bool) {
        self.sync_camera(&mut renderer.camera);
        let view = self.view(&renderer.camera);
        let (w, h) = (gpu.config.width, gpu.config.height);
        let tracer = self
            .tracer
            .get_or_insert_with(|| KerrTracer::new(&gpu.device, w, h));
        let (_, tw, th) = tracer.image();
        if attach || (tw, th) != (w, h) {
            tracer.resize(&gpu.device, w, h);
            let (buffer, width, height) = tracer.image();
            renderer.set_image_source(
                gpu,
                Some(ImageSource {
                    buffer,
                    width,
                    height,
                }),
            );
        }
        // Coarse passes while the view moves: as many rays as fit in the
        // time budget (timestamps lag a frame or two; the average smooths
        // that), or about 150k without timestamps.
        if let (Some(ms), true) = (renderer.sim_time_ms(), self.last_rays > 0) {
            let cost = ms / (self.last_rays as f64 * 1e-6);
            self.ms_per_mray = Some(self.ms_per_mray.map_or(cost, |c| 0.8 * c + 0.2 * cost));
        }
        let pixels = w as f64 * h as f64;
        let rays = match self.ms_per_mray {
            Some(c) => MOVING_BUDGET_MS / c * 1e6,
            None => 150_000.0,
        };
        tracer.moving_stride = ((pixels / rays).sqrt().ceil() as u32).clamp(1, 8);
        tracer.set_view(&gpu.queue, view);
        let ready = tracer.prepare(&gpu.queue);
        self.last_rays = tracer.pending_rays();
        renderer.frame(gpu, dt, |encoder, timestamps| {
            if ready {
                tracer.encode(encoder, timestamps);
            }
        });
    }
}
