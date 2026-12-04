//! Large-N gravity on the GPU.
//!
//! [`GpuNBody`] keeps particles in storage buffers and advances them with a
//! leapfrog (kick–drift–kick) integrator. Forces come from either a tiled
//! all-pairs kernel, O(N²) per step ([`Solver::Direct`]), or a Barnes–Hut
//! tree built on the GPU every step, O(N log N) ([`Solver::Tree`]).
//! Nothing is read back per frame:
//! the renderer draws straight from [`GpuNBody::pos_buffer`] and
//! [`GpuNBody::vel_buffer`]. Energy and momentum are reduced on the GPU and
//! read back asynchronously whenever the previous readback has finished.
//!
//! Everything is f32 (WGSL has no f64), so a softening length is required.
//!
//! [`KerrTracer`] (module [`kerr`]) ray traces a Kerr black hole and its
//! accretion disk, one null geodesic per pixel.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use sim_core::Particles;
use wgpu::util::DeviceExt;

pub mod kerr;
mod tree;
pub use kerr::{GpuHit, KerrTracer, KerrView, Lens, Sky, TracerSettings};
pub use tree::{MAX_TREE_PARTICLES, TreeStats};
use tree::{Tree, TreeUniform};

/// Threads per workgroup in every kernel (must match `WG` in nbody.wgsl).
pub const WORKGROUP: u32 = 256;

/// How forces are computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Solver {
    /// Every source on every particle, O(N · sources): exact up to f32
    /// round-off. Best for small N and for restricted runs.
    Direct,
    /// Barnes–Hut on a tree rebuilt each step, O(N log N). Nodes seen
    /// under an angle below `theta` (0.05–1) act as point masses.
    Tree { theta: f32 },
}

/// A fixed point mass at the origin (a black hole far heavier than the
/// particles) pulling on every particle with the Paczyński & Wiita (1980)
/// pseudo-Newtonian potential Φ = −GM / (r − r_s), r_s = 2GM/c². It is
/// Newtonian far away, but like the Schwarzschild metric it has its
/// innermost stable circular orbit at 3 r_s and its marginally bound orbit
/// at 2 r_s, and orbits near the hole precess. Particles inside 2 r_s are
/// swallowed. `r_s = 0` gives a plain (softened) Newtonian point mass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CentralMass {
    pub mass: f32,
    pub r_s: f32,
}

/// Integration parameters, in the simulation's units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NBodyParams {
    pub dt: f32,
    /// Plummer softening ε (> 0).
    pub softening: f32,
    pub g: f32,
    pub solver: Solver,
    /// External point mass at the origin (mass 0: none).
    pub central: CentralMass,
}

impl NBodyParams {
    /// Direct summation with G = 1.
    pub fn direct(dt: f32, softening: f32) -> Self {
        Self {
            dt,
            softening,
            g: 1.0,
            solver: Solver::Direct,
            central: CentralMass::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsUniform {
    n: u32,
    dt: f32,
    eps2: f32,
    g: f32,
    n_src: u32,
    ext_mass: f32,
    ext_rs: f32,
    profile_scale: f32,
}

/// Global quantities reduced on the GPU (summed in f32).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Energies {
    /// Simulation time of the measurement.
    pub time: f64,
    pub kinetic: f64,
    /// Softened potential energy.
    pub potential: f64,
    pub momentum: [f64; 3],
    pub mass: f64,
    /// Lagrangian radii: radii about the origin that enclose the fractions
    /// [`LAGRANGIAN_FRACTIONS`] of the mass, from a histogram with eight
    /// logarithmic bins per factor of two (interpolated within a bin).
    pub lagrangian: [f64; LAGRANGIAN_FRACTIONS.len()],
}

/// Mass fractions of [`Energies::lagrangian`].
pub const LAGRANGIAN_FRACTIONS: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 0.9];

/// Mass profile histogram (must match nbody.wgsl).
const PROFILE_BINS: usize = 128;
const PROFILE_PER_OCTAVE: f64 = 8.0;
const PROFILE_MIN_LOG2: f64 = -8.0;
/// Fixed-point units for the whole mass: 2³⁰, so sums fit in a u32.
const PROFILE_TOTAL: f64 = (1u64 << 30) as f64;

/// Radii enclosing `fractions` of the mass, from a histogram of mass in
/// logarithmic shells (bin k spans 2^(MIN + k/PER) to 2^(MIN + (k+1)/PER)),
/// interpolating linearly in log r within the bin where the cumulative mass
/// crosses each fraction.
fn lagrangian_radii(bins: &[u32], fractions: &[f64]) -> Vec<f64> {
    let total: f64 = bins.iter().map(|&b| b as f64).sum();
    let edge = |k: f64| (PROFILE_MIN_LOG2 + k / PROFILE_PER_OCTAVE).exp2();
    fractions
        .iter()
        .map(|&f| {
            if total <= 0.0 {
                return 0.0;
            }
            let target = f * total;
            let mut below = 0.0;
            for (k, &b) in bins.iter().enumerate() {
                let m = b as f64;
                if below + m >= target && m > 0.0 {
                    return edge(k as f64 + (target - below) / m);
                }
                below += m;
            }
            edge(bins.len() as f64)
        })
        .collect()
}

impl Energies {
    pub fn total(&self) -> f64 {
        self.kinetic + self.potential
    }

    /// 2K / |W|: 1 for a system in virial equilibrium.
    pub fn virial_ratio(&self) -> f64 {
        2.0 * self.kinetic / self.potential.abs()
    }

    /// |ΔE / E₀| relative to `base`.
    pub fn energy_error(&self, base: &Energies) -> f64 {
        ((self.total() - base.total()) / base.total()).abs()
    }

    fn from_sums(time: f64, sums: &[[f32; 4]], profile: &[u32]) -> Self {
        let [k, w, m, _] = sums[0].map(f64::from);
        let [px, py, pz, _] = sums[1].map(f64::from);
        let radii = lagrangian_radii(profile, &LAGRANGIAN_FRACTIONS);
        Self {
            time,
            kinetic: k,
            potential: w,
            momentum: [px, py, pz],
            mass: m,
            lagrangian: std::array::from_fn(|i| radii[i]),
        }
    }
}

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;

struct Pipelines {
    kick_drift: wgpu::ComputePipeline,
    forces: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    reduce_partial: wgpu::ComputePipeline,
    reduce_final: wgpu::ComputePipeline,
    mass_profile: wgpu::ComputePipeline,
}

/// A gravitating system living in GPU memory.
pub struct GpuNBody {
    n: u32,
    params: NBodyParams,
    params_buf: wgpu::Buffer,
    pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    /// Only read back natively (tests); the kernels use it through the bind group.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    acc: wgpu::Buffer,
    sums: wgpu::Buffer,
    profile: wgpu::Buffer,
    /// Sums (32 bytes) then the mass profile.
    staging: wgpu::Buffer,
    /// Fixed-point units per unit mass in the profile.
    profile_scale: f32,
    bind_group: wgpu::BindGroup,
    pipelines: Pipelines,
    /// Present when the solver is a tree.
    tree: Option<Tree>,
    /// Accelerations in `acc` match the current positions.
    forces_ready: bool,
    time: f64,
    steps: u64,
    /// Bodies `0..n_src` attract; the rest are massless.
    n_src: u32,
    readback: Arc<AtomicU8>,
    /// A sums copy was encoded in the frame being built.
    copy_encoded: bool,
    tracked: Tracked,
    pending_time: f64,
    baseline: Option<Energies>,
    latest: Option<Energies>,
}

impl GpuNBody {
    /// Upload `particles`. `tags`, if given, is stored per particle in `vel.w`
    /// for the renderer (e.g. a population index); otherwise 0.
    ///
    /// Massless particles are test particles. Put massive ones first: only
    /// particles up to the last massive one are treated as sources, so a
    /// restricted run (a few masses, many test particles) costs O(N).
    pub fn new(
        device: &wgpu::Device,
        particles: &Particles,
        tags: Option<&[f32]>,
        params: NBodyParams,
    ) -> Self {
        let n = particles.len();
        assert!(n > 0, "GpuNBody needs at least one particle");
        let n_src = particles
            .mass
            .iter()
            .rposition(|&m| m != 0.0)
            .map_or(0, |i| i + 1) as u32;
        assert!(params.softening > 0.0, "GPU gravity needs softening > 0");
        let params = Self::usable(params, n as u32);
        let pos: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let x = particles.pos[i].as_vec3();
                [x.x, x.y, x.z, particles.mass[i] as f32]
            })
            .collect();
        let vel: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let v = particles.vel[i].as_vec3();
                [v.x, v.y, v.z, tags.map_or(0.0, |t| t[i])]
            })
            .collect();

        let storage = |label, contents: &[u8], extra| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | extra,
            })
        };
        let pos_buf = storage(
            "nbody pos",
            bytemuck::cast_slice(&pos),
            wgpu::BufferUsages::COPY_DST,
        );
        let vel_buf = storage(
            "nbody vel",
            bytemuck::cast_slice(&vel),
            wgpu::BufferUsages::COPY_DST,
        );
        let acc_buf = storage("nbody acc", &vec![0u8; n * 16], wgpu::BufferUsages::empty());
        let groups = (n as u32).div_ceil(WORKGROUP) as usize;
        let partials = storage(
            "nbody partial sums",
            &vec![0u8; groups * 32],
            wgpu::BufferUsages::empty(),
        );
        let sums = storage("nbody sums", &[0u8; 32], wgpu::BufferUsages::empty());
        let profile = storage(
            "nbody mass profile",
            &[0u8; PROFILE_BINS * 4],
            wgpu::BufferUsages::COPY_DST,
        );
        let total_mass: f64 = particles.mass.iter().filter(|&&m| m > 0.0).sum();
        let profile_scale = if total_mass > 0.0 {
            (PROFILE_TOTAL / total_mass) as f32
        } else {
            0.0
        };
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nbody sums readback"),
            size: 32 + PROFILE_BINS as u64 * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nbody params"),
            contents: bytemuck::bytes_of(&Self::uniform(n as u32, n_src, params, profile_scale)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let storage_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nbody layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
                storage_entry(6),
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nbody bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: acc_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: partials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: profile.as_entire_binding(),
                },
            ],
        });

        let module = device.create_shader_module(wgpu::include_wgsl!("nbody.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nbody pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Pipelines {
            kick_drift: pipeline("kick_drift"),
            forces: pipeline("forces"),
            kick: pipeline("kick"),
            reduce_partial: pipeline("reduce_partial"),
            reduce_final: pipeline("reduce_final"),
            mass_profile: pipeline("mass_profile"),
        };

        let tree = Self::make_tree(device, n as u32, &pos_buf, &acc_buf, params);
        Self {
            n: n as u32,
            params,
            params_buf,
            pos: pos_buf,
            vel: vel_buf,
            acc: acc_buf,
            sums,
            profile,
            staging,
            profile_scale,
            bind_group,
            pipelines,
            tree,
            forces_ready: false,
            time: 0.0,
            steps: 0,
            n_src,
            readback: Arc::new(AtomicU8::new(IDLE)),
            copy_encoded: false,
            tracked: Tracked::new(device, &[]),
            pending_time: 0.0,
            baseline: None,
            latest: None,
        }
    }

    /// `params` with θ clamped, and the direct solver where a tree can't
    /// be built (fewer than two or more than 2²² particles).
    fn usable(mut params: NBodyParams, n: u32) -> NBodyParams {
        if let Solver::Tree { theta } = &mut params.solver {
            *theta = theta.clamp(0.05, 1.0);
            if !(2..=MAX_TREE_PARTICLES).contains(&n) {
                params.solver = Solver::Direct;
            }
        }
        params
    }

    fn make_tree(
        device: &wgpu::Device,
        n: u32,
        pos: &wgpu::Buffer,
        acc: &wgpu::Buffer,
        p: NBodyParams,
    ) -> Option<Tree> {
        match p.solver {
            Solver::Tree { theta } => Some(Tree::new(
                device,
                n,
                pos,
                acc,
                TreeUniform::new(n, theta, p.softening, p.g),
            )),
            Solver::Direct => None,
        }
    }

    fn uniform(n: u32, n_src: u32, p: NBodyParams, profile_scale: f32) -> ParamsUniform {
        ParamsUniform {
            n,
            dt: p.dt,
            eps2: p.softening * p.softening,
            g: p.g,
            n_src,
            ext_mass: p.central.mass,
            ext_rs: p.central.r_s,
            profile_scale,
        }
    }

    /// Number of gravitating bodies (the rest are test particles).
    pub fn sources(&self) -> u32 {
        self.n_src
    }

    /// Read back the positions of these particles every frame (asynchronously),
    /// e.g. galaxy nuclei for the camera to follow.
    pub fn set_tracked(&mut self, device: &wgpu::Device, indices: &[usize]) {
        let indices: Vec<u32> = indices
            .iter()
            .filter(|&&i| i < self.n as usize)
            .map(|&i| i as u32)
            .collect();
        self.tracked = Tracked::new(device, &indices);
    }

    /// Latest positions of the tracked particles, in `set_tracked` order
    /// (empty until the first readback lands).
    pub fn tracked_positions(&self) -> &[[f32; 3]] {
        &self.tracked.positions
    }

    /// Change dt, softening, G or the solver without restarting. Anything
    /// but dt changes the forces (and the potential), so forces are
    /// recomputed and the energy baseline is re-measured.
    pub fn set_params(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, params: NBodyParams) {
        assert!(params.softening > 0.0, "GPU gravity needs softening > 0");
        let params = Self::usable(params, self.n);
        let old = self.params;
        if params.softening != old.softening
            || params.g != old.g
            || params.solver != old.solver
            || params.central != old.central
        {
            self.forces_ready = false;
            self.baseline = None;
        }
        self.params = params;
        queue.write_buffer(
            &self.params_buf,
            0,
            bytemuck::bytes_of(&Self::uniform(
                self.n,
                self.n_src,
                params,
                self.profile_scale,
            )),
        );
        match (params.solver, &self.tree) {
            (Solver::Tree { theta }, Some(tree)) => tree.set_params(
                queue,
                TreeUniform::new(self.n, theta, params.softening, params.g),
            ),
            _ => self.tree = Self::make_tree(device, self.n, &self.pos, &self.acc, params),
        }
    }

    /// The solver in use (a tree request falls back to direct summation
    /// outside the tree's particle range).
    pub fn solver(&self) -> Solver {
        self.params.solver
    }

    pub fn params(&self) -> NBodyParams {
        self.params
    }

    pub fn len(&self) -> u32 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Positions and masses, `array<vec4<f32>>` of (x, y, z, m).
    pub fn pos_buffer(&self) -> &wgpu::Buffer {
        &self.pos
    }

    /// Velocities and tags, `array<vec4<f32>>` of (vx, vy, vz, tag).
    pub fn vel_buffer(&self) -> &wgpu::Buffer {
        &self.vel
    }

    /// The first measurement of the run (taken before the first step).
    pub fn baseline(&self) -> Option<Energies> {
        self.baseline
    }

    /// The most recent measurement.
    pub fn latest(&self) -> Option<Energies> {
        self.latest
    }

    /// Encode `steps` leapfrog steps in one compute pass, plus an energy
    /// reduction when the previous readback has completed. Returns the steps
    /// actually encoded: the very first call only computes initial forces
    /// and measures the baseline, so the baseline is taken at t = 0.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        self.collect();
        let first = !self.forces_ready;
        let steps = if first && self.baseline.is_none() {
            0
        } else {
            steps
        };
        let measure = self.readback.load(Ordering::Acquire) == IDLE;
        let groups = self.n.div_ceil(WORKGROUP);
        if measure {
            encoder.clear_buffer(&self.profile, 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nbody"),
                timestamp_writes,
            });
            let p = &self.pipelines;
            let forces = |pass: &mut wgpu::ComputePass<'_>| match &self.tree {
                Some(tree) => tree.encode(pass),
                None => {
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.set_pipeline(&p.forces);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
            };
            let run = |pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline| {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups, 1, 1);
            };
            if first {
                forces(&mut pass);
            }
            for _ in 0..steps {
                run(&mut pass, &p.kick_drift);
                forces(&mut pass);
                run(&mut pass, &p.kick);
            }
            if measure {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(&p.reduce_partial);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&p.reduce_final);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&p.mass_profile);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        self.forces_ready = true;
        self.time += steps as f64 * self.params.dt as f64;
        self.steps += steps as u64;
        if measure {
            encoder.copy_buffer_to_buffer(&self.sums, 0, &self.staging, 0, Some(32));
            encoder.copy_buffer_to_buffer(&self.profile, 0, &self.staging, 32, None);
            self.copy_encoded = true;
            self.pending_time = self.time;
        }
        self.tracked.encode(encoder, &self.pos);
        steps
    }

    /// Start the asynchronous readback of the measurement encoded this frame.
    /// Call after the command buffer from [`encode`](Self::encode) is submitted.
    pub fn after_submit(&mut self) {
        self.tracked.after_submit();
        if !self.copy_encoded {
            return;
        }
        self.copy_encoded = false;
        self.readback.store(MAPPING, Ordering::Release);
        let state = self.readback.clone();
        self.staging.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { READY } else { IDLE }, Ordering::Release);
        });
    }

    /// Pick up a finished readback, if any. Called by `encode`; call it
    /// yourself to refresh [`latest`](Self::latest) between encodes.
    pub fn collect(&mut self) -> Option<Energies> {
        self.tracked.collect();
        if self.readback.load(Ordering::Acquire) != READY {
            return None;
        }
        let e = {
            let view = self.staging.get_mapped_range(..).ok()?;
            let sums: &[[f32; 4]] = bytemuck::cast_slice(&view[..32]);
            let profile: &[u32] = bytemuck::cast_slice(&view[32..]);
            Energies::from_sums(self.pending_time, sums, profile)
        };
        self.staging.unmap();
        self.readback.store(IDLE, Ordering::Release);
        if self.baseline.is_none() {
            self.baseline = Some(e);
        }
        self.latest = Some(e);
        Some(e)
    }

    /// Copy positions, velocities and accelerations back to the CPU,
    /// blocking until done. For tests and tools, not for the frame loop.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_state_blocking(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> GpuState {
        let size = self.n as u64 * 16;
        let staging: Vec<wgpu::Buffer> = (0..3)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("state readback"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let mut encoder = device.create_command_encoder(&Default::default());
        for (src, dst) in [&self.pos, &self.vel, &self.acc].into_iter().zip(&staging) {
            encoder.copy_buffer_to_buffer(src, 0, dst, 0, None);
        }
        queue.submit([encoder.finish()]);
        for b in &staging {
            b.map_async(wgpu::MapMode::Read, .., |r| r.expect("map failed"));
        }
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("device poll failed");
        let read = |b: &wgpu::Buffer| -> Vec<[f32; 4]> {
            let v = bytemuck::cast_slice(&b.get_mapped_range(..).expect("mapped")).to_vec();
            b.unmap();
            v
        };
        GpuState {
            pos: read(&staging[0]),
            vel: read(&staging[1]),
            acc: read(&staging[2]),
        }
    }

    /// Statistics of the last tree force evaluation, or None for direct
    /// summation. Blocking; for tests and benchmarks.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn tree_stats_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<TreeStats> {
        Some(self.tree.as_ref()?.stats_blocking(device, queue))
    }
}

/// A CPU copy of the GPU particle state.
#[derive(Clone, Debug)]
pub struct GpuState {
    /// (x, y, z, m)
    pub pos: Vec<[f32; 4]>,
    /// (vx, vy, vz, tag)
    pub vel: Vec<[f32; 4]>,
    /// (ax, ay, az, φ)
    pub acc: Vec<[f32; 4]>,
}

/// Asynchronous per-frame readback of a few particles' positions.
struct Tracked {
    indices: Vec<u32>,
    staging: Option<wgpu::Buffer>,
    state: Arc<AtomicU8>,
    encoded: bool,
    positions: Vec<[f32; 3]>,
}

impl Tracked {
    fn new(device: &wgpu::Device, indices: &[u32]) -> Self {
        let staging = (!indices.is_empty()).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tracked positions readback"),
                size: 16 * indices.len() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            indices: indices.to_vec(),
            staging,
            state: Arc::new(AtomicU8::new(IDLE)),
            encoded: false,
            positions: Vec::new(),
        }
    }

    fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, pos: &wgpu::Buffer) {
        let Some(staging) = &self.staging else { return };
        if self.state.load(Ordering::Acquire) != IDLE {
            return;
        }
        for (slot, &i) in self.indices.iter().enumerate() {
            encoder.copy_buffer_to_buffer(pos, 16 * i as u64, staging, 16 * slot as u64, Some(16));
        }
        self.encoded = true;
    }

    fn after_submit(&mut self) {
        let Some(staging) = &self.staging else { return };
        if !self.encoded {
            return;
        }
        self.encoded = false;
        self.state.store(MAPPING, Ordering::Release);
        let state = self.state.clone();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { READY } else { IDLE }, Ordering::Release);
        });
    }

    fn collect(&mut self) {
        let Some(staging) = &self.staging else { return };
        if self.state.load(Ordering::Acquire) != READY {
            return;
        }
        if let Ok(view) = staging.get_mapped_range(..) {
            let data: &[[f32; 4]] = bytemuck::cast_slice(&view);
            self.positions = data.iter().map(|p| [p[0], p[1], p[2]]).collect();
        }
        staging.unmap();
        self.state.store(IDLE, Ordering::Release);
    }
}
