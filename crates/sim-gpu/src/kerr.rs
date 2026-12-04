//! Kerr black hole ray tracing on the GPU: one null geodesic per pixel,
//! integrated in a WGSL compute shader (kerr.wgsl) that mirrors the f64
//! reference tracer in [`sim_core::kerr`].
//!
//! Rendering is progressive. After any change of view the tracer first
//! covers the image with one ray per `moving_stride`² block of pixels, then
//! per 2 × 2 block, then traces every pixel and keeps adding jittered
//! samples (anti-aliasing) until `max_samples`, after which it idles. The
//! result is an HDR image (linear rgb sum, sample count per pixel) that the
//! renderer divides out and feeds through bloom and tone mapping.
//!
//! With [`KerrView::environment`] the tracer also records where each
//! pixel's rays escaped to ([`KerrTracer::environment`]), so a live
//! environment map (say, an N-body simulation rendered into a cube map)
//! can be seen through the lens every frame without tracing again.

use bytemuck::{Pod, Zeroable};
use sim_core::kerr::{self as k, Kerr};

/// Entries of the disk temperature profile (must match kerr.wgsl).
const T_PROFILE: usize = 512;
/// Entries of the blackbody colour table, over log₂ T ∈ [9, 17].
const COLORS: usize = 256;
const LOG_T0: f64 = 9.0;
const LOG_T1: f64 = 17.0;
/// Rays stop this far outside the horizon.
const HORIZON_EPS: f32 = k::HORIZON_EPS as f32;

/// What the background sky looks like.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sky {
    /// Procedural stars and a faint band of unresolved ones.
    #[default]
    Stars = 0,
    /// A latitude–longitude checkerboard, to show the lensing map.
    Grid = 1,
    Black = 2,
}

impl Sky {
    pub const ALL: [Self; 3] = [Self::Stars, Self::Grid, Self::Black];

    pub fn id(self) -> &'static str {
        match self {
            Self::Stars => "stars",
            Self::Grid => "grid",
            Self::Black => "black",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.id() == id)
    }
}

/// How rays are bent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Lens {
    /// Null geodesics of the Kerr metric.
    #[default]
    Geodesic = 0,
    /// The weak-field point lens: deflection (2M/b)(1 + cos θ), capture
    /// below b = √27 M, no disk. Exact far from the hole only.
    ThinLens = 1,
}

/// Everything that determines the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KerrView {
    /// Signed spin a (|a| < 1); the disk orbits in +φ.
    pub spin: f32,
    /// Camera position (Boyer–Lindquist r, θ, φ), M = 1.
    pub r: f32,
    pub theta: f32,
    pub phi: f32,
    /// Vertical field of view, radians.
    pub fov_y: f32,
    /// Outer radius of the disk (inner edge at the ISCO), or None.
    pub disk_outer: Option<f32>,
    /// Peak disk temperature, kelvin.
    pub disk_temperature: f32,
    pub disk_gain: f32,
    pub sky: Sky,
    pub sky_gain: f32,
    /// Record escape directions for an environment map.
    pub environment: bool,
    pub lens: Lens,
}

impl Default for KerrView {
    fn default() -> Self {
        Self {
            spin: 0.9,
            r: 30.0,
            theta: 80f32.to_radians(),
            phi: 0.0,
            fov_y: 45f32.to_radians(),
            disk_outer: Some(20.0),
            disk_temperature: 8000.0,
            disk_gain: 1.0,
            sky: Sky::Stars,
            sky_gain: 1.0,
            environment: false,
            lens: Lens::Geodesic,
        }
    }
}

impl KerrView {
    /// Escape radius: rays moving outwards beyond it have left (their
    /// remaining bending is below about 2/r_escape radians).
    pub fn r_escape(&self) -> f32 {
        (2.0 * self.r).max(400.0)
    }
}

/// Integrator settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TracerSettings {
    pub rtol: f32,
    pub atol: f32,
    /// Most integrator steps (accepted or rejected) per ray.
    pub max_steps: u32,
    /// First step, as a fraction of the camera radius.
    pub initial_step: f32,
}

impl Default for TracerSettings {
    fn default() -> Self {
        Self {
            rtol: 1e-5,
            atol: 1e-6,
            max_steps: 3000,
            initial_step: 0.02,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    a: f32,
    r_obs: f32,
    theta_obs: f32,
    phi_obs: f32,
    tan_half: f32,
    aspect: f32,
    width: u32,
    height: u32,
    r_in: f32,
    r_out: f32,
    r_escape: f32,
    rtol: f32,
    disk: u32,
    sky: u32,
    max_steps: u32,
    stride: u32,
    accumulate: u32,
    sample: u32,
    t_peak: f32,
    disk_gain: f32,
    sky_gain: f32,
    atol: f32,
    debug: u32,
    initial_step: f32,
    r_stop: f32,
    pixel_angle: f32,
    env: u32,
    lens: u32,
    env_texel: f32,
    _pad: [u32; 3],
}

/// Kinds of [`GpuHit`], as in kerr.wgsl.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GpuHit {
    Horizon,
    /// Direction the light came from (z along the spin axis).
    Escape([f32; 3]),
    Disk {
        r: f32,
        g: f32,
        phi: f32,
    },
    Stuck,
}

/// Progressive ray tracer for one image size.
pub struct KerrTracer {
    pipeline: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    accum: wgpu::Buffer,
    lut: wgpu::Buffer,
    hits: wgpu::Buffer,
    /// Escape directions per pixel (a 16-byte stub without an environment).
    dirs: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Bumped whenever the image buffers are reallocated.
    generation: u64,
    width: u32,
    height: u32,
    debug: bool,
    view: Option<KerrView>,
    /// (spin, r_out) the disk temperature profile was built for.
    profile_for: Option<(f32, f32)>,
    /// Passes since the view last changed.
    pass: u32,
    /// Stride of the pass [`prepare`](Self::prepare) set up.
    pending: Option<u32>,
    /// `moving_stride` when refinement last restarted (so the schedule
    /// does not shift if it changes midway).
    coarse: u32,
    pub settings: TracerSettings,
    /// Full-resolution samples per pixel before the tracer idles.
    pub max_samples: u32,
    /// Pixels per side of the block one ray covers right after a change.
    pub moving_stride: u32,
    /// Face size of the environment cube map, for choosing its mip levels.
    pub environment_size: u32,
}

impl KerrTracer {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::create(device, width, height, false)
    }

    /// A tracer that also records every pixel's hit, for
    /// [`trace_hits_blocking`](Self::trace_hits_blocking).
    pub fn with_hits(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::create(device, width, height, true)
    }

    fn create(device: &wgpu::Device, width: u32, height: u32, debug: bool) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("kerr.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kerr trace"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerr params"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerr tables"),
            size: ((T_PROFILE + COLORS) * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (width, height) = (width.max(1), height.max(1));
        let (accum, hits) = Self::images(device, width, height, debug);
        let dirs = Self::dirs_buffer(device, 1);
        let bind_group = Self::bind(device, &pipeline, &uniform, [&accum, &lut, &hits, &dirs]);
        Self {
            pipeline,
            uniform,
            accum,
            lut,
            hits,
            dirs,
            bind_group,
            generation: 0,
            width,
            height,
            debug,
            view: None,
            profile_for: None,
            pass: 0,
            pending: None,
            coarse: 4,
            settings: TracerSettings::default(),
            max_samples: 64,
            moving_stride: 4,
            environment_size: 512,
        }
    }

    fn dirs_buffer(device: &wgpu::Device, pixels: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerr escape directions"),
            size: pixels * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn has_environment(&self) -> bool {
        self.view.is_some_and(|v| v.environment)
    }

    /// (Re)allocate the direction buffer to match the image and the view.
    fn sync_dirs(&mut self, device: &wgpu::Device) {
        let pixels = if self.has_environment() {
            self.width as u64 * self.height as u64
        } else {
            1
        };
        if self.dirs.size() != pixels * 16 {
            self.dirs = Self::dirs_buffer(device, pixels);
            self.rebind(device);
        }
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        self.bind_group = Self::bind(
            device,
            &self.pipeline,
            &self.uniform,
            [&self.accum, &self.lut, &self.hits, &self.dirs],
        );
        self.generation += 1;
    }

    fn images(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        debug: bool,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let pixels = width as u64 * height as u64;
        let buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let hits = if debug { pixels * 16 } else { 16 };
        (buffer("kerr image", pixels * 16), buffer("kerr hits", hits))
    }

    fn bind(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        uniform: &wgpu::Buffer,
        [accum, lut, hits, dirs]: [&wgpu::Buffer; 4],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = [uniform, accum, lut, hits, dirs]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kerr"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Match the image to a new surface size (restarts refinement).
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        if (width, height) == (self.width, self.height) {
            return;
        }
        (self.width, self.height) = (width, height);
        (self.accum, self.hits) = Self::images(device, width, height, self.debug);
        if self.has_environment() {
            self.dirs = Self::dirs_buffer(device, width as u64 * height as u64);
        }
        self.rebind(device);
        self.restart();
    }

    /// Set what to draw; restarts refinement if anything changed.
    pub fn set_view(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, view: KerrView) {
        if self.view == Some(view) {
            return;
        }
        self.view = Some(view);
        self.sync_dirs(device);
        self.restart();
        let key = (view.spin, view.disk_outer.unwrap_or(0.0));
        if self.profile_for != Some(key) {
            self.profile_for = Some(key);
            queue.write_buffer(&self.lut, 0, bytemuck::cast_slice(&tables(view)));
        }
    }

    /// Restart refinement (e.g. after changing [`settings`](Self::settings)).
    pub fn restart(&mut self) {
        self.pass = 0;
        self.coarse = self.moving_stride.max(1);
    }

    pub fn view(&self) -> Option<KerrView> {
        self.view
    }

    /// The image: one `vec4<f32>` per pixel, row-major from the top left,
    /// holding (rgb sum, sample count).
    pub fn image(&self) -> (&wgpu::Buffer, u32, u32) {
        (&self.accum, self.width, self.height)
    }

    /// With an environment: per pixel (Σ escape direction, 4096 · escaped
    /// samples + Σ cube map mip level), directions in the hole's frame (z
    /// along the spin), row-major like [`image`](Self::image).
    pub fn environment(&self) -> Option<&wgpu::Buffer> {
        self.has_environment().then_some(&self.dirs)
    }

    /// Changes whenever the buffers of [`image`](Self::image) and
    /// [`environment`](Self::environment) are reallocated (so bind groups
    /// that use them must be rebuilt).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The next pass, as (stride, accumulate, sample), or None when done.
    fn schedule(&self) -> Option<(u32, bool, u32)> {
        let mut p = self.pass;
        let coarse = self.coarse;
        if coarse > 1 {
            if p == 0 {
                return Some((coarse, false, 0));
            }
            p -= 1;
        }
        if coarse > 2 {
            if p == 0 {
                return Some((2, false, 0));
            }
            p -= 1;
        }
        (p < self.max_samples).then_some((1, p > 0, p))
    }

    /// Full-resolution samples per pixel so far (0 while still coarse).
    pub fn samples(&self) -> u32 {
        match self.schedule() {
            Some((1, _, s)) => s,
            Some(_) => 0,
            None => self.max_samples,
        }
    }

    /// True once refinement has finished and frames cost nothing.
    pub fn is_converged(&self) -> bool {
        self.view.is_some() && self.schedule().is_none()
    }

    /// Upload the parameters of the next refinement pass, if any; returns
    /// whether there is one. Then call [`encode`](Self::encode) for the
    /// command buffer submitted next.
    pub fn prepare(&mut self, queue: &wgpu::Queue) -> bool {
        self.pending = None;
        let Some(view) = self.view else {
            return false;
        };
        let Some((stride, accumulate, sample)) = self.schedule() else {
            return false;
        };
        let u = self.uniform(&view, stride, accumulate, sample);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        self.pending = Some(stride);
        true
    }

    /// Rays in the pass [`prepare`](Self::prepare) set up (0 if none).
    pub fn pending_rays(&self) -> u64 {
        self.pending.map_or(0, |s| {
            self.width.div_ceil(s) as u64 * self.height.div_ceil(s) as u64
        })
    }

    /// Encode the pass [`prepare`](Self::prepare) set up, if any. Returns
    /// whether one was encoded.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> bool {
        let Some(stride) = self.pending.take() else {
            return false;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kerr trace"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(
            self.width.div_ceil(stride).div_ceil(8),
            self.height.div_ceil(stride).div_ceil(8),
            1,
        );
        self.pass += 1;
        true
    }

    fn uniform(&self, view: &KerrView, stride: u32, accumulate: bool, sample: u32) -> Uniform {
        let kerr = Kerr::new(view.spin as f64);
        let tan_half = (0.5 * view.fov_y).tan();
        Uniform {
            a: view.spin,
            r_obs: view.r,
            theta_obs: view.theta,
            phi_obs: view.phi,
            tan_half,
            aspect: self.width as f32 / self.height as f32,
            width: self.width,
            height: self.height,
            r_in: kerr.isco() as f32,
            r_out: view.disk_outer.unwrap_or(0.0),
            r_escape: view.r_escape(),
            rtol: self.settings.rtol,
            disk: view.disk_outer.is_some() as u32,
            sky: view.sky as u32,
            max_steps: self.settings.max_steps,
            stride,
            accumulate: accumulate as u32,
            sample,
            t_peak: view.disk_temperature,
            disk_gain: view.disk_gain,
            sky_gain: view.sky_gain,
            atol: self.settings.atol,
            debug: self.debug as u32,
            initial_step: self.settings.initial_step,
            r_stop: kerr.horizon() as f32 + HORIZON_EPS,
            pixel_angle: 2.0 * tan_half / self.height as f32,
            env: view.environment as u32,
            lens: view.lens as u32,
            env_texel: 2.0 / self.environment_size.max(1) as f32,
            _pad: [0; 3],
        }
    }

    /// Trace every pixel centre once and return each pixel's hit
    /// (row-major from the top left), blocking. Needs a tracer made with
    /// [`with_hits`](Self::with_hits). For tests and benchmarks.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn trace_hits_blocking(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: KerrView,
    ) -> Vec<GpuHit> {
        assert!(
            self.debug,
            "trace_hits_blocking needs KerrTracer::with_hits"
        );
        self.view = None;
        self.set_view(device, queue, view);
        let u = self.uniform(&view, 1, false, 0);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let size = self.width as u64 * self.height as u64 * 16;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerr hits readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&self.hits, 0, &staging, 0, None);
        queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map failed"));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("device poll failed");
        let raw: Vec<[f32; 4]> =
            bytemuck::cast_slice(&staging.get_mapped_range(..).expect("mapped")).to_vec();
        staging.unmap();
        self.pass = 0;
        self.pending = None;
        raw.into_iter()
            .map(|[kind, x, y, z]| match kind as u32 {
                0 => GpuHit::Horizon,
                1 => GpuHit::Escape([x, y, z]),
                2 => GpuHit::Disk { r: x, g: y, phi: z },
                _ => GpuHit::Stuck,
            })
            .collect()
    }
}

/// The disk temperature profile T/T_peak (Novikov–Thorne, T ∝ F^¼) followed
/// by the blackbody colour table.
fn tables(view: KerrView) -> Vec<[f32; 4]> {
    let a = view.spin as f64;
    let r_in = Kerr::new(a).isco();
    let r_out = (view.disk_outer.unwrap_or(0.0) as f64).max(r_in * 1.01);
    let (s0, s1) = (r_in.sqrt(), r_out.sqrt());
    let flux: Vec<f64> = (0..T_PROFILE)
        .map(|i| {
            let s = s0 + (s1 - s0) * i as f64 / (T_PROFILE - 1) as f64;
            k::novikov_thorne_flux(a, s * s)
        })
        .collect();
    let peak = flux.iter().cloned().fold(f64::MIN_POSITIVE, f64::max);
    let profile = flux
        .iter()
        .map(|f| [(f / peak).max(0.0).powf(0.25) as f32, 0.0, 0.0, 0.0]);
    let colors = (0..COLORS).map(|i| {
        let log_t = LOG_T0 + (LOG_T1 - LOG_T0) * i as f64 / (COLORS - 1) as f64;
        let [r, g, b] = k::blackbody_rgb(log_t.exp2());
        [r as f32, g as f32, b as f32, 0.0]
    });
    profile.chain(colors).collect()
}
