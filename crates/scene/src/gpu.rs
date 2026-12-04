//! Large-N scenes integrated on the GPU by `sim-gpu`.

use render::{ColorMode, Gpu, ParticleSource, Renderer, wgpu};
use sim_core::{Particles, ic};
use sim_gpu::{Energies, GpuNBody, NBodyParams};

/// Initial conditions: particles and optional per-particle colour tags in [0, 1].
pub type InitialConditions = (Particles, Option<Vec<f32>>);

/// A large-N scene: initial conditions plus integration defaults.
pub struct GpuPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// Particle counts offered in menus; the first is the default.
    pub counts: &'static [usize],
    pub dt: f64,
    pub softening: f64,
    pub steps_per_frame: u32,
    pub view_distance: f64,
    pub color_mode: ColorMode,
    /// Speed mapped to the hottest colour in `ColorMode::Speed`.
    pub speed_scale: f32,
    /// Build `n` particles from `seed`.
    pub build: fn(usize, u64) -> InitialConditions,
}

impl GpuPreset {
    pub fn default_count(&self) -> usize {
        self.counts[0]
    }
}

/// Particle counts offered for every GPU scene, default first.
const COUNTS: &[usize] = &[32_768, 4_096, 8_192, 16_384, 65_536, 131_072];

pub static GPU_PRESETS: &[GpuPreset] = &[
    GpuPreset {
        id: "plummer",
        label: "Plummer sphere (GPU)",
        description: "A star cluster in virial equilibrium (Hénon units: G = M = 1, \
                      E = −1/4), integrated with all-pairs softened gravity on the GPU. \
                      It should hold its shape, with 2K/|W| staying near 1. Coloured by speed.",
        counts: COUNTS,
        dt: 0.01,
        softening: 0.05,
        steps_per_frame: 1,
        view_distance: 4.0,
        color_mode: ColorMode::Speed,
        speed_scale: 1.2,
        build: |n, seed| (ic::plummer_sphere(n, seed), None),
    },
    GpuPreset {
        id: "collapse",
        label: "Cold collapse (GPU)",
        description: "A uniform sphere released almost at rest (2K/|W| = 0.05). It falls \
                      in on itself in about one free-fall time (t ≈ 1.1), bounces and \
                      settles into a dense core with an extended halo: violent relaxation. \
                      Colour marks each star's starting shell (inner orange to outer \
                      blue, equal mass per colour step), so you can watch the layers mix.",
        counts: COUNTS,
        dt: 0.005,
        softening: 0.05,
        steps_per_frame: 1,
        view_distance: 4.5,
        color_mode: ColorMode::Tag,
        speed_scale: 2.0,
        build: |n, seed| {
            let p = ic::uniform_sphere(n, seed, 1.0, 0.05);
            // Mass fraction inside the starting radius, (r/R)³, so the
            // colours split the stars evenly rather than crowding at the rim.
            let tags = p.pos.iter().map(|x| x.length().powi(3) as f32).collect();
            (p, Some(tags))
        },
    },
];

pub fn find(id: &str) -> Option<&'static GpuPreset> {
    GPU_PRESETS.iter().find(|p| p.id == id)
}

/// A GPU scene: the initial conditions on the CPU, and the live system on
/// the GPU once a device is available.
pub struct GpuRun {
    pub preset: &'static GpuPreset,
    pub seed: u64,
    pub steps_per_frame: u32,
    params: NBodyParams,
    initial: Particles,
    tags: Option<Vec<f32>>,
    nbody: Option<GpuNBody>,
    /// The renderer's particle source points at stale buffers.
    rebind: bool,
}

impl GpuRun {
    pub fn new(preset: &'static GpuPreset, count: usize, seed: u64) -> Self {
        let count = if count == 0 {
            preset.default_count()
        } else {
            count
        };
        let (initial, tags) = (preset.build)(count, seed);
        Self {
            preset,
            seed,
            steps_per_frame: preset.steps_per_frame,
            params: NBodyParams {
                dt: preset.dt as f32,
                softening: preset.softening as f32,
                g: 1.0,
            },
            initial,
            tags,
            nbody: None,
            rebind: true,
        }
    }

    pub fn count(&self) -> usize {
        self.initial.len()
    }

    pub fn params(&self) -> NBodyParams {
        self.params
    }

    /// Change dt and softening without restarting.
    pub fn set_params(&mut self, queue: &wgpu::Queue, dt: f64, softening: f64) {
        self.params.dt = dt as f32;
        self.params.softening = softening.max(1e-4) as f32;
        if let Some(nb) = &mut self.nbody {
            nb.set_params(queue, self.params);
        }
    }

    /// Restart from the initial conditions (the GPU system is rebuilt next frame).
    pub fn reset(&mut self) {
        self.nbody = None;
    }

    pub fn time(&self) -> f64 {
        self.nbody.as_ref().map_or(0.0, GpuNBody::time)
    }

    pub fn steps(&self) -> u64 {
        self.nbody.as_ref().map_or(0, GpuNBody::steps)
    }

    /// The first and the most recent GPU energy measurements.
    pub fn energies(&self) -> Option<(Energies, Energies)> {
        let nb = self.nbody.as_ref()?;
        Some((nb.baseline()?, nb.latest()?))
    }

    /// Make sure the system lives on the GPU and the renderer draws it.
    pub(crate) fn sync(&mut self, renderer: &mut Renderer, gpu: &Gpu) {
        if self.nbody.is_none() {
            self.nbody = Some(GpuNBody::new(
                &gpu.device,
                &self.initial,
                self.tags.as_deref(),
                self.params,
            ));
            self.rebind = true;
        }
        if self.rebind {
            let nb = self.nbody.as_ref().unwrap();
            renderer.set_particle_source(
                gpu,
                Some(ParticleSource {
                    pos: nb.pos_buffer(),
                    vel: nb.vel_buffer(),
                    count: nb.len(),
                }),
            );
            self.rebind = false;
        }
    }

    /// The renderer was pointed elsewhere; re-attach on the next sync.
    pub(crate) fn detach(&mut self) {
        self.rebind = true;
    }

    /// Encode this frame's steps; returns how many were encoded.
    pub(crate) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        self.nbody
            .as_mut()
            .map_or(0, |nb| nb.encode(encoder, steps, timestamps))
    }

    pub(crate) fn after_submit(&mut self) {
        if let Some(nb) = &mut self.nbody {
            nb.after_submit();
        }
    }
}
