use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use wgpu::util::DeviceExt;

use crate::post::{HDR_FORMAT, Post, PostSettings};
use crate::timer::{GpuTimer, Scope};
use crate::{Gpu, OrbitCamera};

/// One particle (or trail sample) as the GPU sees it: xyz position and a
/// colour parameter in [0, 1] (warm → blue-white).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PointVertex {
    pub pos: [f32; 3],
    pub color: f32,
}

impl PointVertex {
    pub fn new(pos: DVec3, color: f32) -> Self {
        Self {
            pos: pos.as_vec3().to_array(),
            color,
        }
    }

    /// Convert simulation particles to GPU points, colouring by speed
    /// (`speed_scale` maps to the hottest colour).
    pub fn from_particles(pos: &[DVec3], vel: &[DVec3], speed_scale: f64) -> Vec<Self> {
        pos.iter()
            .zip(vel)
            .map(|(p, v)| Self::new(*p, (v.length() / speed_scale).min(1.0) as f32))
            .collect()
    }
}

/// How GPU-simulated particles are coloured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorMode {
    /// By the per-particle tag stored in `vel.w` (e.g. which galaxy).
    #[default]
    Tag = 0,
    /// By speed, `speed_scale` mapping to the hottest colour.
    Speed = 1,
}

/// The colour map of particles, bodies and trails.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Palette {
    /// Orange through warm white to blue (also safe for red–green colour
    /// blindness: the ends differ in blue–yellow and in lightness).
    #[default]
    OrangeBlue = 0,
    /// Viridis (van der Walt & Smith 2015): perceptually uniform, readable
    /// with any colour vision deficiency and in greyscale. Its darkest
    /// fifth is skipped so additive sprites stay visible.
    Viridis = 1,
}

impl Palette {
    pub const ALL: [Self; 2] = [Self::OrangeBlue, Self::Viridis];

    pub fn id(self) -> &'static str {
        match self {
            Self::OrangeBlue => "orange-blue",
            Self::Viridis => "viridis",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.id() == id)
    }
}

/// Particles that live in a GPU simulation's storage buffers:
/// `pos` holds (x, y, z, mass) and `vel` (vx, vy, vz, tag), as `vec4<f32>`.
pub struct ParticleSource<'a> {
    pub pos: &'a wgpu::Buffer,
    pub vel: &'a wgpu::Buffer,
    pub count: u32,
}

/// A ray-traced HDR image in a storage buffer: one `vec4<f32>` per pixel,
/// row-major from the top left, holding (rgb sum, sample count). Drawn
/// full screen in place of the background, before bloom and tone mapping.
pub struct ImageSource<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    /// An environment seen through the lens, added to the image.
    pub environment: Option<EnvironmentSource<'a>>,
}

/// Where each pixel's rays escaped to (one `vec4<f32>` per pixel: Σ unit
/// direction, 4096 · escaped samples + Σ mip level), and the cube map to
/// look those directions up in. `rotation` turns the directions into the
/// cube map's frame. Scaled by [`Renderer::environment_gain`].
pub struct EnvironmentSource<'a> {
    pub directions: &'a wgpu::Buffer,
    pub cube: &'a wgpu::TextureView,
    pub mip_levels: u32,
    pub rotation: glam::Mat3,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageUniform {
    size: [u32; 2],
    viewport: [f32; 2],
    gain: f32,
    max_lod: f32,
    _pad: [f32; 2],
    rotation: [[f32; 4]; 3],
}

/// Shared by every scene shader; must match `struct Camera` in common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub viewport: [f32; 2],
    pub point_size_px: f32,
    pub brightness: f32,
    pub trail_len: u32,
    pub trail_brightness: f32,
    pub speed_scale: f32,
    pub color_mode: u32,
    pub dark_brightness: f32,
    pub palette: u32,
    pub _pad: [f32; 2],
}

/// A storage buffer of `PointVertex` and the bind group that exposes it.
struct PointBuffer {
    buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    count: u32,
}

impl PointBuffer {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        data: &[PointVertex],
        label: &str,
    ) -> Self {
        // Storage bindings cannot be empty, so keep at least one element.
        let fallback = [PointVertex::zeroed()];
        let contents = if data.is_empty() { &fallback[..] } else { data };
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(contents),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf.as_entire_binding(),
                },
            ],
        });
        Self {
            buf,
            bind_group,
            count: data.len() as u32,
        }
    }

    /// Overwrite in place when the size matches, otherwise reallocate.
    fn update(
        &mut self,
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        data: &[PointVertex],
        label: &str,
    ) {
        if data.len() as u32 == self.count && !data.is_empty() {
            gpu.queue
                .write_buffer(&self.buf, 0, bytemuck::cast_slice(data));
        } else {
            *self = Self::new(&gpu.device, layout, camera, data, label);
        }
    }
}

const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");

/// A scene shader: common.wgsl (camera, palette, sprites) + `body`.
pub(crate) fn scene_module(device: &wgpu::Device, label: &str, body: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(format!("{COMMON_WGSL}\n{body}"))),
    })
}

/// Draws the scene (background, orbit trails, CPU point sprites and GPU
/// particles) into an HDR target, then blooms and tone-maps it to the screen.
pub struct Renderer {
    pub camera: OrbitCamera,
    pub point_size_px: f32,
    pub brightness: f32,
    pub trail_brightness: f32,
    /// GPU particles: speed mapped to the hottest colour in `ColorMode::Speed`.
    pub speed_scale: f32,
    pub color_mode: ColorMode,
    pub palette: Palette,
    /// GPU particles with a negative tag (dark matter): relative
    /// brightness, 0 to hide them.
    pub dark_brightness: f32,
    /// Exposure, bloom and tone mapping.
    pub post: PostSettings,
    /// Brightness of an image's environment (see [`EnvironmentSource`]).
    pub environment_gain: f32,
    background: wgpu::RenderPipeline,
    points_pipeline: wgpu::RenderPipeline,
    trails_pipeline: wgpu::RenderPipeline,
    particles_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    particles_layout: wgpu::BindGroupLayout,
    camera_buf: wgpu::Buffer,
    points: PointBuffer,
    trails: PointBuffer,
    /// Samples per trail; trail data is `bodies × trail_len` vertices.
    trail_len: u32,
    particles: Option<(wgpu::BindGroup, u32)>,
    image_pipeline: wgpu::RenderPipeline,
    image_layout: wgpu::BindGroupLayout,
    image_env_pipeline: wgpu::RenderPipeline,
    image_env_layout: wgpu::BindGroupLayout,
    env_sampler: wgpu::Sampler,
    image_uniform: wgpu::Buffer,
    /// Ray-traced image, its size, whether it has an environment, and the
    /// fixed part of its uniform.
    image: Option<(wgpu::BindGroup, [u32; 2], bool, ImageUniform)>,
    post_fx: Post,
    timer: Option<GpuTimer>,
}

impl Renderer {
    pub fn new(gpu: &Gpu, points: &[PointVertex]) -> Self {
        let device = &gpu.device;

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera + points layout"),
            entries: &[uniform_entry, storage_entry(1)],
        });
        let particles_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera + particles layout"),
            entries: &[uniform_entry, storage_entry(1), storage_entry(2)],
        });

        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let additive = Some(wgpu::BlendState {
            color: additive,
            alpha: additive,
        });

        let pipeline_layout = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("image layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ..uniform_entry
                },
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ..storage_entry(1)
                },
            ],
        });
        let fragment_storage = |binding| wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::FRAGMENT,
            ..storage_entry(binding)
        };
        let image_env_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("image + environment layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ..uniform_entry
                },
                fragment_storage(1),
                fragment_storage(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bg_layout = pipeline_layout("background layout", &[]);
        let image_pl = pipeline_layout("image layout", &[Some(&image_layout)]);
        let image_env_pl =
            pipeline_layout("image + environment layout", &[Some(&image_env_layout)]);
        let points_layout = pipeline_layout("points layout", &[Some(&layout)]);
        let particles_pl = pipeline_layout("particles layout", &[Some(&particles_layout)]);

        let pipeline = |label: &str,
                        module: &wgpu::ShaderModule,
                        layout: &wgpu::PipelineLayout,
                        topology: wgpu::PrimitiveTopology,
                        blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let bg_module = device.create_shader_module(wgpu::include_wgsl!("shaders/background.wgsl"));
        let pts_module = scene_module(device, "points", include_str!("shaders/points.wgsl"));
        let trail_module = scene_module(device, "trails", include_str!("shaders/trails.wgsl"));
        let particle_module =
            scene_module(device, "particles", include_str!("shaders/particles.wgsl"));
        let tri = wgpu::PrimitiveTopology::TriangleList;
        let background = pipeline("background", &bg_module, &bg_layout, tri, None);
        let image_module = device.create_shader_module(wgpu::include_wgsl!("shaders/image.wgsl"));
        let image_pipeline = pipeline("image", &image_module, &image_pl, tri, None);
        let image_env_module =
            device.create_shader_module(wgpu::include_wgsl!("shaders/image_env.wgsl"));
        let image_env_pipeline = pipeline(
            "image + environment",
            &image_env_module,
            &image_env_pl,
            tri,
            None,
        );
        let points_pipeline = pipeline("points", &pts_module, &points_layout, tri, additive);
        let particles_pipeline =
            pipeline("particles", &particle_module, &particles_pl, tri, additive);
        let trails_pipeline = pipeline(
            "trails",
            &trail_module,
            &points_layout,
            wgpu::PrimitiveTopology::LineList,
            additive,
        );

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            camera: OrbitCamera::default(),
            point_size_px: 3.0,
            brightness: auto_brightness(points.len()),
            trail_brightness: 0.6,
            speed_scale: 1.0,
            color_mode: ColorMode::default(),
            palette: Palette::default(),
            dark_brightness: 0.15,
            post: PostSettings::default(),
            environment_gain: 1.0,
            background,
            points_pipeline,
            trails_pipeline,
            particles_pipeline,
            points: PointBuffer::new(device, &layout, &camera_buf, points, "points"),
            trails: PointBuffer::new(device, &layout, &camera_buf, &[], "trails"),
            trail_len: 0,
            particles: None,
            image_pipeline,
            image_layout,
            image_env_pipeline,
            image_env_layout,
            env_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("environment"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            image_uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("image"),
                size: std::mem::size_of::<ImageUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            image: None,
            layout,
            particles_layout,
            camera_buf,
            post_fx: Post::new(device, gpu.view_format),
            timer: GpuTimer::new(device, &gpu.queue),
        }
    }

    /// Replace the CPU point set and reset brightness for the new count.
    pub fn set_points(&mut self, gpu: &Gpu, points: &[PointVertex]) {
        self.update_points(gpu, points);
        self.brightness = auto_brightness(points.len());
    }

    /// Update CPU point positions (cheap when the count is unchanged).
    pub fn update_points(&mut self, gpu: &Gpu, points: &[PointVertex]) {
        self.points
            .update(gpu, &self.layout, &self.camera_buf, points, "points");
    }

    /// Set orbit trails: `data` holds `samples_per_trail` vertices per body,
    /// ordered oldest to newest. Pass an empty slice to hide trails.
    pub fn set_trails(&mut self, gpu: &Gpu, data: &[PointVertex], samples_per_trail: u32) {
        self.trail_len = if data.is_empty() {
            0
        } else {
            samples_per_trail
        };
        self.trails
            .update(gpu, &self.layout, &self.camera_buf, data, "trails");
    }

    /// Draw particles straight from a GPU simulation's buffers (no copies),
    /// or stop drawing them with `None`.
    pub fn set_particle_source(&mut self, gpu: &Gpu, source: Option<ParticleSource<'_>>) {
        self.particles = source.filter(|s| s.count > 0).map(|s| {
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particles"),
                layout: &self.particles_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.camera_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: s.pos.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: s.vel.as_entire_binding(),
                    },
                ],
            });
            (group, s.count)
        });
    }

    /// Draw a ray-traced image full screen instead of the background, or
    /// stop with `None`. Call again whenever the buffer is reallocated.
    pub fn set_image_source(&mut self, gpu: &Gpu, source: Option<ImageSource<'_>>) {
        self.image = source.map(|s| {
            let mut uniform = ImageUniform {
                size: [s.width, s.height],
                viewport: [0.0; 2],
                gain: 0.0,
                max_lod: 0.0,
                _pad: [0.0; 2],
                rotation: [[0.0; 4]; 3],
            };
            let uniform_entry = wgpu::BindGroupEntry {
                binding: 0,
                resource: self.image_uniform.as_entire_binding(),
            };
            let pixels_entry = wgpu::BindGroupEntry {
                binding: 1,
                resource: s.buffer.as_entire_binding(),
            };
            let group = match &s.environment {
                None => gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("image"),
                    layout: &self.image_layout,
                    entries: &[uniform_entry, pixels_entry],
                }),
                Some(env) => {
                    uniform.max_lod = env.mip_levels.saturating_sub(1) as f32;
                    uniform.rotation = env
                        .rotation
                        .to_cols_array_2d()
                        .map(|[x, y, z]| [x, y, z, 0.0]);
                    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("image + environment"),
                        layout: &self.image_env_layout,
                        entries: &[
                            uniform_entry,
                            pixels_entry,
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: env.directions.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(env.cube),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::Sampler(&self.env_sampler),
                            },
                        ],
                    })
                }
            };
            (group, [s.width, s.height], s.environment.is_some(), uniform)
        });
    }

    /// Points drawn this frame: CPU points plus GPU particles.
    pub fn point_count(&self) -> u32 {
        self.points.count + self.particles.as_ref().map_or(0, |p| p.1)
    }

    /// GPU time of the most recently measured frame's rendering (scene,
    /// bloom, composite), when timestamp queries are supported.
    pub fn gpu_time_ms(&self) -> Option<f64> {
        self.timer.as_ref().and_then(|t| t.last_ms(Scope::Render))
    }

    /// GPU time of the compute work encoded by `frame`'s closure.
    pub fn sim_time_ms(&self) -> Option<f64> {
        self.timer.as_ref().and_then(|t| t.last_ms(Scope::Sim))
    }

    pub fn has_gpu_timer(&self) -> bool {
        self.timer.is_some()
    }

    /// Advance the camera by `dt` seconds and draw one frame. `compute` is
    /// called first to encode GPU simulation work into the same submission;
    /// it receives timestamp writes for the simulation scope. Returns false
    /// (without calling `compute`) when no frame could be acquired.
    pub fn frame(
        &mut self,
        gpu: &mut Gpu,
        dt: f32,
        compute: impl FnOnce(&mut wgpu::CommandEncoder, Option<wgpu::ComputePassTimestampWrites<'_>>),
    ) -> bool {
        let (frame, reconfigure) = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => (t, false),
            // Draw this frame, reconfigure for the next.
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => (t, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                let (w, h) = (gpu.config.width, gpu.config.height);
                gpu.resize(w, h);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface texture acquisition failed validation");
                return false;
            }
        };
        self.draw(gpu, frame, dt, compute);
        if reconfigure {
            let (w, h) = (gpu.config.width, gpu.config.height);
            gpu.resize(w, h);
        }
        true
    }

    fn draw(
        &mut self,
        gpu: &Gpu,
        frame: wgpu::SurfaceTexture,
        dt: f32,
        compute: impl FnOnce(&mut wgpu::CommandEncoder, Option<wgpu::ComputePassTimestampWrites<'_>>),
    ) {
        self.camera.update(dt);
        let (w, h) = (gpu.config.width, gpu.config.height);
        let uniform = CameraUniform {
            view_proj: self
                .camera
                .view_proj(w as f32 / h as f32)
                .to_cols_array_2d(),
            viewport: [w as f32, h as f32],
            point_size_px: self.point_size_px,
            brightness: self.brightness,
            trail_len: self.trail_len,
            trail_brightness: self.trail_brightness,
            speed_scale: self.speed_scale.max(1e-6),
            color_mode: self.color_mode as u32,
            dark_brightness: self.dark_brightness,
            palette: self.palette as u32,
            _pad: [0.0; 2],
        };
        gpu.queue
            .write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&uniform));
        if let Some((_, _, _, fixed)) = &self.image {
            let u = ImageUniform {
                viewport: [w as f32, h as f32],
                gain: self.environment_gain,
                ..*fixed
            };
            gpu.queue
                .write_buffer(&self.image_uniform, 0, bytemuck::bytes_of(&u));
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        if let Some(t) = &mut self.timer {
            t.begin_frame();
        }

        compute(
            &mut encoder,
            self.timer
                .as_mut()
                .and_then(|t| t.compute_writes(Scope::Sim)),
        );

        let hdr = self.post_fx.hdr_view(&gpu.device, (w, h)).clone();
        {
            let timestamp_writes = self
                .timer
                .as_mut()
                .and_then(|t| t.render_writes(Scope::Render, true, false));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            match &self.image {
                Some((group, _, env, _)) => {
                    pass.set_pipeline(if *env {
                        &self.image_env_pipeline
                    } else {
                        &self.image_pipeline
                    });
                    pass.set_bind_group(0, group, &[]);
                }
                None => pass.set_pipeline(&self.background),
            }
            pass.draw(0..3, 0..1);

            if self.trail_len >= 2 {
                let bodies = self.trails.count / self.trail_len;
                let vertices = bodies * (self.trail_len - 1) * 2;
                pass.set_pipeline(&self.trails_pipeline);
                pass.set_bind_group(0, &self.trails.bind_group, &[]);
                pass.draw(0..vertices, 0..1);
            }

            if self.points.count > 0 {
                pass.set_pipeline(&self.points_pipeline);
                pass.set_bind_group(0, &self.points.bind_group, &[]);
                pass.draw(0..6, 0..self.points.count);
            }

            if let Some((group, count)) = &self.particles {
                pass.set_pipeline(&self.particles_pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.draw(0..6, 0..*count);
            }
        }

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(gpu.view_format),
            ..Default::default()
        });
        let end = self
            .timer
            .as_mut()
            .and_then(|t| t.render_writes(Scope::Render, false, true));
        self.post_fx
            .encode(&gpu.queue, &mut encoder, &view, self.post, end);

        if let Some(t) = &mut self.timer {
            t.resolve(&mut encoder);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.queue.present(frame);
        if let Some(t) = &mut self.timer {
            t.after_submit();
        }
        // Drives map_async callbacks natively; a no-op in the browser.
        let _ = gpu.device.poll(wgpu::PollType::Poll);
    }
}

/// Per-sprite brightness that keeps dense clusters from saturating as the
/// particle count grows, while small systems stay visible.
pub fn auto_brightness(count: usize) -> f32 {
    (0.8 * (2.0e4 / count.max(1) as f32).sqrt()).clamp(0.04, 1.0)
}
