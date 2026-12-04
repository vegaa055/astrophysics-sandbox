//! Barnes–Hut forces on a GPU-built linear BVH (see tree.wgsl): Morton keys,
//! a radix sort, a Karras (2012) radix tree, centers of mass bottom-up, and
//! a stack-based walk with opening angle θ. Rebuilt from scratch every
//! force evaluation, entirely on the GPU.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::WORKGROUP;

/// Key bits sorted: 16 per axis.
const KEY_BITS: u32 = 48;
const RADIX_BITS: u32 = 4;
const SORT_PASSES: u32 = KEY_BITS / RADIX_BITS;
/// Upper bound on the tree height, so on the number of bottom-up rounds:
/// prefix lengths strictly increase down the tree, over 48 key bits plus
/// up to 22 bits of index tie-break (n ≤ 2²²).
const MAX_ROUNDS: u32 = 72;
/// Largest n the tree supports (node ranges pack the first index in 24 bits).
pub const MAX_TREE_PARTICLES: u32 = 1 << 22;
/// Nodes with at most this many particles are summed directly when opened
/// (in the per-particle fallback walk).
const BUCKET: u32 = 16;
/// Particles per workgroup in the group walk (`GW` in tree.wgsl).
const WALK_GROUP: u32 = 64;
/// Node-stack entries per walk workgroup (`GSTACK` in tree.wgsl).
const WALK_STACK: u64 = 4096;
/// Persistent walk workgroups: enough to fill a large GPU.
const WALK_WORKGROUPS: u32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct TreeUniform {
    n: u32,
    theta: f32,
    eps2: f32,
    g: f32,
    bucket: u32,
    _pad: [u32; 3],
}

impl TreeUniform {
    pub(crate) fn new(n: u32, theta: f32, softening: f32, g: f32) -> Self {
        Self {
            n,
            theta,
            eps2: softening * softening,
            g,
            bucket: BUCKET,
            _pad: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SortUniform {
    n: u32,
    shift: u32,
    blocks: u32,
    _pad: u32,
}

/// Uniforms for the sort passes sit at this stride in one buffer.
const SORT_STRIDE: u64 = 256;

struct Bound<'a> {
    binding: u32,
    resource: wgpu::BindingResource<'a>,
}

fn bind<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> Bound<'a> {
    Bound {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// One step of the force evaluation: a pipeline, its bind group, and how
/// to dispatch it.
struct Stage {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

pub(crate) struct Tree {
    n: u32,
    params: wgpu::Buffer,
    bounds_partial: Stage,
    bounds_final: Stage,
    morton: Stage,
    /// (histogram, scatter) per pass; passes alternate A→B, B→A.
    sort: Vec<(Stage, Stage)>,
    scan: Stage,
    build: Stage,
    leaves: Stage,
    advance: Stage,
    upward: Stage,
    find_groups: Stage,
    walk: Stage,
    args: wgpu::Buffer,
    /// Queue state, for tests: `tail` counts the internal nodes finished.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    qstate: wgpu::Buffer,
}

impl Tree {
    /// A tree over the `n` particles in `pos`, writing accelerations and
    /// potentials to `acc` (both `array<vec4<f32>>`).
    pub(crate) fn new(
        device: &wgpu::Device,
        n: u32,
        pos: &wgpu::Buffer,
        acc: &wgpu::Buffer,
        uniform: TreeUniform,
    ) -> Self {
        assert!(
            (2..=MAX_TREE_PARTICLES).contains(&n),
            "tree needs 2..=2^22 particles"
        );
        let blocks = n.div_ceil(WORKGROUP);
        let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | extra,
                mapped_at_creation: false,
            })
        };
        let none = wgpu::BufferUsages::empty();
        let nn = n as u64;
        let bounds_partials = storage("tree bounds partials", blocks as u64 * 32, none);
        let bounds = storage("tree bounds", 32, none);
        let keys = [
            storage("tree keys A", nn * 8, none),
            storage("tree keys B", nn * 8, none),
        ];
        let vals = [
            storage("tree vals A", nn * 4, none),
            storage("tree vals B", nn * 4, none),
        ];
        let hist = storage("tree histogram", 16 * blocks as u64 * 4, none);
        let sorted_pos = storage("tree sorted positions", nn * 16, none);
        let nodes = storage("tree nodes", (nn - 1) * 32, none);
        let boxes = storage("tree boxes", (nn - 1) * 32, none);
        let parent = storage("tree parents", (2 * nn - 1) * 4, none);
        let counters = storage("tree counters", (nn - 1) * 4, none);
        let queue = storage("tree queue", (nn - 1) * 4, none);
        let qstate = storage("tree queue state", 32, none);
        let walkers = n.div_ceil(WALK_GROUP).min(WALK_WORKGROUPS);
        let walk_stack = storage("tree walk stacks", walkers as u64 * WALK_STACK * 4, none);
        let group_at = storage("tree group starts", nn * 4, none);
        let args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree indirect args"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree params"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mut sort_bytes = vec![0u8; (SORT_PASSES as u64 * SORT_STRIDE) as usize];
        for p in 0..SORT_PASSES {
            let u = SortUniform {
                n,
                shift: p * RADIX_BITS,
                blocks,
                _pad: 0,
            };
            let at = (p as u64 * SORT_STRIDE) as usize;
            sort_bytes[at..at + 16].copy_from_slice(bytemuck::bytes_of(&u));
        }
        let sort_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tree sort params"),
            contents: &sort_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sort_pass = |p: u32| Bound {
            binding: 1,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &sort_params,
                offset: p as u64 * SORT_STRIDE,
                size: wgpu::BufferSize::new(16),
            }),
        };

        let module = device.create_shader_module(wgpu::include_wgsl!("tree.wgsl"));
        let stage = |entry: &str, entries: Vec<Bound>| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let entries: Vec<wgpu::BindGroupEntry> = entries
                .into_iter()
                .map(|b| wgpu::BindGroupEntry {
                    binding: b.binding,
                    resource: b.resource,
                })
                .collect();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            Stage {
                pipeline,
                bind_group,
            }
        };

        let bounds_partial = stage(
            "bounds_partial",
            vec![bind(0, &params), bind(2, pos), bind(4, &bounds_partials)],
        );
        let bounds_final = stage(
            "bounds_final",
            vec![
                bind(0, &params),
                bind(4, &bounds_partials),
                bind(5, &bounds),
            ],
        );
        let morton = stage(
            "morton",
            vec![
                bind(0, &params),
                bind(2, pos),
                bind(5, &bounds),
                bind(8, &keys[0]),
                bind(9, &vals[0]),
            ],
        );
        let sort = (0..SORT_PASSES)
            .map(|p| {
                let (src, dst) = if p % 2 == 0 { (0, 1) } else { (1, 0) };
                let histogram = stage(
                    "sort_histogram",
                    vec![sort_pass(p), bind(6, &keys[src]), bind(10, &hist)],
                );
                let scatter = stage(
                    "sort_scatter",
                    vec![
                        sort_pass(p),
                        bind(6, &keys[src]),
                        bind(7, &vals[src]),
                        bind(8, &keys[dst]),
                        bind(9, &vals[dst]),
                        bind(10, &hist),
                    ],
                );
                (histogram, scatter)
            })
            .collect();
        // An even number of passes leaves the sorted keys in A.
        const _: () = assert!(SORT_PASSES.is_multiple_of(2));
        let scan = stage("sort_scan", vec![sort_pass(0), bind(10, &hist)]);
        let build = stage(
            "build",
            vec![
                bind(0, &params),
                bind(6, &keys[0]),
                bind(12, &nodes),
                bind(14, &parent),
                bind(15, &counters),
                bind(17, &qstate),
            ],
        );
        let leaves = stage(
            "leaves",
            vec![
                bind(0, &params),
                bind(2, pos),
                bind(7, &vals[0]),
                bind(11, &sorted_pos),
                bind(14, &parent),
                bind(15, &counters),
                bind(16, &queue),
                bind(17, &qstate),
            ],
        );
        let advance = stage("advance", vec![bind(17, &qstate), bind(18, &args)]);
        let upward = stage(
            "upward",
            vec![
                bind(0, &params),
                bind(11, &sorted_pos),
                bind(12, &nodes),
                bind(13, &boxes),
                bind(14, &parent),
                bind(15, &counters),
                bind(16, &queue),
                bind(17, &qstate),
            ],
        );
        let walk = stage(
            "walk",
            vec![
                bind(0, &params),
                bind(3, acc),
                bind(7, &vals[0]),
                bind(11, &sorted_pos),
                bind(12, &nodes),
                bind(17, &qstate),
                bind(19, &walk_stack),
                bind(20, &group_at),
            ],
        );
        let find_groups = stage(
            "find_groups",
            vec![
                bind(0, &params),
                bind(12, &nodes),
                bind(14, &parent),
                bind(20, &group_at),
            ],
        );

        Self {
            n,
            params,
            bounds_partial,
            bounds_final,
            morton,
            sort,
            scan,
            build,
            leaves,
            advance,
            upward,
            find_groups,
            walk,
            args,
            qstate,
        }
    }

    pub(crate) fn set_params(&self, queue: &wgpu::Queue, uniform: TreeUniform) {
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&uniform));
    }

    /// Encode one force evaluation into `pass`. Leaves the pass's bind
    /// group 0 pointing at the tree's last stage.
    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        let groups = self.n.div_ceil(WORKGROUP);
        let run = |pass: &mut wgpu::ComputePass<'_>, s: &Stage, x: u32| {
            pass.set_pipeline(&s.pipeline);
            pass.set_bind_group(0, &s.bind_group, &[]);
            pass.dispatch_workgroups(x, 1, 1);
        };
        run(pass, &self.bounds_partial, groups);
        run(pass, &self.bounds_final, 1);
        run(pass, &self.morton, groups);
        for (histogram, scatter) in &self.sort {
            run(pass, histogram, groups);
            run(pass, &self.scan, 1);
            run(pass, scatter, groups);
        }
        run(pass, &self.build, (self.n - 1).div_ceil(WORKGROUP));
        run(pass, &self.leaves, groups);
        for _ in 0..MAX_ROUNDS {
            run(pass, &self.advance, 1);
            pass.set_pipeline(&self.upward.pipeline);
            pass.set_bind_group(0, &self.upward.bind_group, &[]);
            pass.dispatch_workgroups_indirect(&self.args, 0);
        }
        run(pass, &self.find_groups, groups);
        let walkers = self.n.div_ceil(WALK_GROUP).min(WALK_WORKGROUPS);
        run(pass, &self.walk, walkers);
    }

    /// Statistics of the last force evaluation. Blocking; for tests and
    /// benchmarks.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn stats_blocking(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> TreeStats {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree queue readback"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.qstate, 0, &staging, 0, None);
        queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map failed"));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("device poll failed");
        let q: [u32; 8] =
            bytemuck::cast_slice::<u8, u32>(&staging.get_mapped_range(..).expect("mapped"))
                .try_into()
                .expect("eight words");
        staging.unmap();
        TreeStats {
            nodes: q[2],
            interactions_per_particle: q[3] as f64 * 64.0 / self.n as f64,
            fallback_groups: q[5],
        }
    }
}

/// What the last tree force evaluation did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeStats {
    /// Internal nodes completed bottom-up (n − 1 for a complete tree).
    pub nodes: u32,
    /// Mean number of interactions (nodes and particles) per particle.
    pub interactions_per_particle: f64,
    /// Particle groups that overflowed their node stack and were walked
    /// particle by particle instead (slow but exact to the same θ).
    pub fallback_groups: u32,
}
