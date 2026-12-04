//! Black hole scenes: a Kerr black hole and its accretion disk, ray traced
//! on the GPU ([`sim_gpu::KerrTracer`]).
//!
//! The orbit camera is the observer: its pitch sets the inclination
//! (θ = 90° − pitch, so 90° is edge-on), its distance the Boyer–Lindquist
//! radius in units of M, and its yaw the azimuth (which only turns the
//! sky). Inclination and distance are also parameters, so they show in the
//! panel and are saved in scenarios; whichever moved last wins.
//!
//! A scene can have a backdrop: a live GPU N-body simulation (a galaxy
//! merger) behind the hole. Each frame it is rendered into a cube map
//! around the hole ([`EnvironmentMap`]), and every pixel looks the cube up
//! in the direction its rays escaped to, so the lensing of the moving
//! galaxies costs one texture lookup per pixel once the ray directions
//! have converged.

use glam::{Mat3, Vec3};
use render::{EnvironmentMap, EnvironmentSource, Gpu, ImageSource, OrbitCamera, Renderer};
use sim_core::kerr::Kerr;
use sim_gpu::{KerrTracer, KerrView, Lens, Sky};

use crate::gpu::{GpuRun, ParamSpec, spec};

/// A black hole scene: a label and the defaults of its parameters.
#[derive(Debug)]
pub struct BlackHolePreset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub params: &'static [ParamSpec],
    /// A GPU scene (preset id and particle count) behind the hole.
    pub backdrop: Option<(&'static str, usize)>,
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
) -> [ParamSpec; 10] {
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
        ParamSpec {
            choices: &["geodesic", "thin lens"],
            ..spec("lens", "light bending", 0.0, 1.0, 1.0, 0.0)
        },
    ]
}

/// `base` plus the settings of a backdrop.
const fn with_backdrop(b: [ParamSpec; 10], distance: f64) -> [ParamSpec; 12] {
    [
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        spec(
            "backdrop_distance",
            "backdrop distance",
            10.0,
            400.0,
            1.0,
            distance,
        ),
        spec("backdrop_gain", "backdrop brightness", 0.0, 8.0, 0.05, 1.0),
    ]
}

const KERR: [ParamSpec; 10] = params(0.9, 80.0, 30.0, 40.0, 20.0, 0.0);
const SCHWARZSCHILD: [ParamSpec; 10] = params(0.0, 80.0, 30.0, 40.0, 20.0, 0.0);
const RETROGRADE: [ParamSpec; 10] = params(-0.9, 80.0, 30.0, 40.0, 20.0, 0.0);
const SHADOW: [ParamSpec; 10] = params(0.998, 90.0, 60.0, 22.0, 0.0, 1.0);
const LENSED_MERGER: [ParamSpec; 12] =
    with_backdrop(params(0.9, 80.0, 100.0, 40.0, 0.0, 2.0), 120.0);

pub static BLACK_HOLE_PRESETS: &[BlackHolePreset] = &[
    BlackHolePreset {
        id: "kerr",
        label: "Kerr black hole (a = 0.9)",
        description: "A rapidly spinning black hole with a thin Novikov–Thorne disk from the ISCO \
            outwards, seen from 80°. Light from the far side of the disk is bent over and under the \
            hole; the approaching (left) side is Doppler-boosted and bluer, the receding side dimmer \
            and redder. Drag to change the inclination, scroll to change the distance.",
        params: &KERR,
        backdrop: None,
    },
    BlackHolePreset {
        id: "schwarzschild",
        label: "Schwarzschild black hole (a = 0)",
        description: "A non-rotating black hole: the shadow is a circle of radius √27 M (as seen \
            from far away) and the disk starts at the ISCO, 6 M. Beaming still brightens the \
            approaching side.",
        params: &SCHWARZSCHILD,
        backdrop: None,
    },
    BlackHolePreset {
        id: "kerr-retrograde",
        label: "Retrograde disk (a = −0.9)",
        description: "The same hole spinning against the disk: the ISCO moves out to 8.7 M, so the \
            disk's inner edge sits much further from the shadow, and the shadow's flattened side \
            swaps to the right.",
        params: &RETROGRADE,
        backdrop: None,
    },
    BlackHolePreset {
        id: "kerr-shadow",
        label: "Kerr shadow (a = 0.998, edge-on)",
        description: "No disk, a coordinate grid on the sky: the shadow of a near-extremal hole seen \
            edge-on is D-shaped, flattened and shifted on the side where photons orbit with the \
            spin. The grid shows how strongly the sky is lensed near the photon ring.",
        params: &SHADOW,
        backdrop: None,
    },
    BlackHolePreset {
        id: "lensed-merger",
        label: "Galaxy merger behind a Kerr hole",
        description: "A live galaxy merger (32k particles on the GPU) far behind a spinning black \
            hole. The galaxies are drawn into a cube map around the hole each frame and seen \
            through the traced rays: the merger is pulled into arcs, an Einstein ring and a second, \
            inverted image just outside the shadow. Drag sideways to move the hole off the line of \
            sight; switch light bending to the thin-lens approximation to compare it with the full \
            geodesics, which differ only close to the shadow.",
        params: &LENSED_MERGER,
        backdrop: Some(("merger", 32_768)),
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
    max_samples: u32,
    backdrop: Option<Backdrop>,
    /// What the attached image source was made for: the tracer's buffer
    /// generation and the inclination (the backdrop's rotation).
    attached: Option<(u64, u32)>,
}

/// A GPU scene behind the hole and its cube map.
struct Backdrop {
    run: GpuRun,
    env: Option<EnvironmentMap>,
}

/// Faces of the backdrop's cube map, in texels.
const ENVIRONMENT_SIZE: u32 = 512;

/// The world direction, from the backdrop's centre, of the hole and the
/// observer at azimuth 0: the merger (in the xy plane) is seen nearly
/// face-on, a little from above and to the side.
fn backdrop_axis() -> Vec3 {
    Vec3::new(0.25, 0.35, 1.0).normalize()
}

/// Where the hole sits relative to the backdrop's centre: on its axis at
/// `distance`, shifted sideways by a few degrees, so the merger is lensed
/// into a bright arc and a fainter counter-image rather than a symmetric
/// ring (dragging sideways changes the offset).
fn backdrop_center(distance: f32) -> Vec3 {
    let u = backdrop_axis();
    distance * (u + 0.06 * u.cross(Vec3::Y).normalize())
}

/// Turns directions in the hole's frame (z along the spin) into the
/// backdrop's world frame, such that an observer at inclination `theta` and
/// azimuth 0 looks along the backdrop's axis, with the spin axis up.
/// Changing the inclination thus tilts the hole in front of the backdrop;
/// changing the azimuth moves the hole off the line of sight.
fn backdrop_rotation(theta: f32) -> Mat3 {
    let (s, c) = theta.sin_cos();
    let n = Vec3::new(s, 0.0, c);
    let up = Vec3::new(-c, 0.0, s);
    let u = backdrop_axis();
    let up_w = (Vec3::Y - u * u.dot(Vec3::Y)).normalize();
    Mat3::from_cols(u, up_w, u.cross(up_w)) * Mat3::from_cols(n, up, n.cross(up)).transpose()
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
            max_samples: 64,
            backdrop: preset.backdrop.map(|(id, count)| Backdrop {
                run: GpuRun::new(
                    crate::gpu::find(id).expect("backdrop preset exists"),
                    count,
                    1,
                    None,
                ),
                env: None,
            }),
            attached: None,
        }
    }

    /// The simulation behind the hole, if the scene has one.
    pub fn backdrop(&self) -> Option<&GpuRun> {
        self.backdrop.as_ref().map(|b| &b.run)
    }

    /// Restart the backdrop from its initial conditions.
    pub fn reset(&mut self) {
        if let Some(b) = &mut self.backdrop {
            b.run.reset();
        }
    }

    fn try_get(&self, key: &str) -> Option<f64> {
        let i = self.preset.params.iter().position(|s| s.key == key)?;
        Some(self.values[i])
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

    /// Full-resolution samples per pixel to stop at (at least 1).
    pub fn set_max_samples(&mut self, n: u32) {
        self.max_samples = n.max(1);
        if let Some(t) = &mut self.tracer {
            t.max_samples = self.max_samples;
        }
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
            environment: self.backdrop.is_some(),
            lens: if self.get("lens") >= 0.5 {
                Lens::ThinLens
            } else {
                Lens::Geodesic
            },
        }
    }

    /// Trace (one refinement pass of) the image, advance the backdrop by
    /// a frame's steps (none when `paused`) and draw a frame. Returns the
    /// backdrop steps encoded.
    pub(crate) fn frame(
        &mut self,
        renderer: &mut Renderer,
        gpu: &mut Gpu,
        dt: f32,
        attach: bool,
        paused: bool,
    ) -> u32 {
        self.sync_camera(&mut renderer.camera);
        let view = self.view(&renderer.camera);
        let distance = self.try_get("backdrop_distance").unwrap_or(60.0) as f32;
        let gain = self.try_get("backdrop_gain").unwrap_or(1.0) as f32;
        let (w, h) = (gpu.config.width, gpu.config.height);
        let max_samples = self.max_samples;
        let tracer = self.tracer.get_or_insert_with(|| {
            let mut t = KerrTracer::new(&gpu.device, w, h);
            t.max_samples = max_samples;
            t
        });
        tracer.resize(&gpu.device, w, h);

        let mut rebound = false;
        if let Some(b) = &mut self.backdrop {
            let env = b.env.get_or_insert_with(|| {
                rebound = true;
                EnvironmentMap::new(&gpu.device, ENVIRONMENT_SIZE)
            });
            if b.run.ensure(gpu) || rebound {
                env.set_particles(&gpu.device, b.run.particle_source());
                rebound = true;
            }
            // Sprites about a texel across; a face spans 90°, so a texel is
            // several screen pixels and dimmer sprites keep the arcs from
            // saturating.
            env.point_size_px = 2.0;
            env.brightness = 0.3 * render::auto_brightness(b.run.count());
            env.dark_brightness = renderer.dark_brightness;
            env.color_mode = b.run.preset.color_mode;
            env.palette = renderer.palette;
            env.speed_scale = b.run.preset.speed_scale;
            env.update(
                &gpu.queue,
                backdrop_center(distance),
                (0.02 * distance, 100.0 * distance),
            );
            tracer.environment_size = env.size();
            renderer.environment_gain = gain;
        }

        tracer.set_view(&gpu.device, &gpu.queue, view);
        let key = (tracer.generation(), view.theta.to_bits());
        if attach || rebound || self.attached != Some(key) {
            let (buffer, width, height) = tracer.image();
            let environment = match (&self.backdrop, tracer.environment()) {
                (Some(Backdrop { env: Some(env), .. }), Some(directions)) => {
                    Some(EnvironmentSource {
                        directions,
                        cube: env.cube_view(),
                        mip_levels: env.mip_levels(),
                        rotation: backdrop_rotation(view.theta),
                    })
                }
                _ => None,
            };
            renderer.set_image_source(
                gpu,
                Some(ImageSource {
                    buffer,
                    width,
                    height,
                    environment,
                }),
            );
            self.attached = Some(key);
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
        let ready = tracer.prepare(&gpu.queue);
        self.last_rays = tracer.pending_rays();

        let backdrop = self.backdrop.as_mut();
        let steps = match &backdrop {
            Some(b) if !paused => b.run.steps_per_frame,
            _ => 0,
        };
        let mut encoded = 0;
        let mut drawn = None;
        let submitted = renderer.frame(gpu, dt, |encoder, timestamps| {
            // Timestamps time the tracer when it runs (they set the coarse
            // stride), else the backdrop.
            let (for_run, for_tracer) = if ready {
                (None, timestamps)
            } else {
                (timestamps, None)
            };
            if let Some(b) = backdrop {
                encoded = b.run.encode(encoder, steps, for_run);
                if let Some(env) = &b.env {
                    env.encode(encoder);
                }
                drawn = Some(b);
            }
            if ready {
                tracer.encode(encoder, for_tracer);
            }
        });
        if let (true, Some(b)) = (submitted, drawn) {
            b.run.after_submit();
        }
        encoded
    }
}
