use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use wgpu::util::DeviceExt;

use crate::{Gpu, OrbitCamera, timer::GpuTimer};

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

/// Shared by every shader; must match `struct Camera` in the WGSL files.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    viewport: [f32; 2],
    point_size_px: f32,
    brightness: f32,
    trail_len: u32,
    trail_brightness: f32,
    _pad: [f32; 2],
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

/// Draws a background gradient, orbit trails and instanced point sprites.
pub struct Renderer {
    pub camera: OrbitCamera,
    pub point_size_px: f32,
    pub brightness: f32,
    pub trail_brightness: f32,
    background: wgpu::RenderPipeline,
    points_pipeline: wgpu::RenderPipeline,
    trails_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    camera_buf: wgpu::Buffer,
    points: PointBuffer,
    trails: PointBuffer,
    /// Samples per trail; trail data is `bodies × trail_len` vertices.
    trail_len: u32,
    timer: Option<GpuTimer>,
}

impl Renderer {
    pub fn new(gpu: &Gpu, points: &[PointVertex]) -> Self {
        let device = &gpu.device;

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera + storage layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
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

        let bg_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("background layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });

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
                        format: gpu.view_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let bg_module = device.create_shader_module(wgpu::include_wgsl!("shaders/background.wgsl"));
        let pts_module = device.create_shader_module(wgpu::include_wgsl!("shaders/points.wgsl"));
        let trail_module = device.create_shader_module(wgpu::include_wgsl!("shaders/trails.wgsl"));
        let tri = wgpu::PrimitiveTopology::TriangleList;
        let background = pipeline("background", &bg_module, &bg_layout, tri, None);
        let points_pipeline = pipeline("points", &pts_module, &scene_layout, tri, additive);
        let trails_pipeline = pipeline(
            "trails",
            &trail_module,
            &scene_layout,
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
            background,
            points_pipeline,
            trails_pipeline,
            points: PointBuffer::new(device, &layout, &camera_buf, points, "points"),
            trails: PointBuffer::new(device, &layout, &camera_buf, &[], "trails"),
            trail_len: 0,
            layout,
            camera_buf,
            timer: GpuTimer::new(device, &gpu.queue),
        }
    }

    /// Replace the particle set and reset brightness for the new count.
    pub fn set_points(&mut self, gpu: &Gpu, points: &[PointVertex]) {
        self.update_points(gpu, points);
        self.brightness = auto_brightness(points.len());
    }

    /// Update particle positions (cheap when the count is unchanged).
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

    pub fn point_count(&self) -> u32 {
        self.points.count
    }

    /// GPU time of the most recently measured frame, if timestamp queries are supported.
    pub fn gpu_time_ms(&self) -> Option<f64> {
        self.timer.as_ref().and_then(GpuTimer::last_ms)
    }

    pub fn has_gpu_timer(&self) -> bool {
        self.timer.is_some()
    }

    /// Advance the camera by `dt` seconds and draw one frame.
    pub fn frame(&mut self, gpu: &mut Gpu, dt: f32) {
        let frame = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                // Draw this frame, reconfigure for the next.
                let (w, h) = (gpu.config.width, gpu.config.height);
                self.draw(gpu, t, dt);
                gpu.resize(w, h);
                return;
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                let (w, h) = (gpu.config.width, gpu.config.height);
                gpu.resize(w, h);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface texture acquisition failed validation");
                return;
            }
        };
        self.draw(gpu, frame, dt);
    }

    fn draw(&mut self, gpu: &Gpu, frame: wgpu::SurfaceTexture, dt: f32) {
        self.camera.update(dt);
        let (w, h) = (gpu.config.width as f32, gpu.config.height as f32);
        let uniform = CameraUniform {
            view_proj: self.camera.view_proj(w / h).to_cols_array_2d(),
            viewport: [w, h],
            point_size_px: self.point_size_px,
            brightness: self.brightness,
            trail_len: self.trail_len,
            trail_brightness: self.trail_brightness,
            _pad: [0.0; 2],
        };
        gpu.queue
            .write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&uniform));

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(gpu.view_format),
            ..Default::default()
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        {
            let timestamp_writes = self.timer.as_mut().and_then(GpuTimer::begin_frame);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            pass.set_pipeline(&self.background);
            pass.draw(0..3, 0..1);

            if self.trail_len >= 2 {
                let bodies = self.trails.count / self.trail_len;
                let vertices = bodies * (self.trail_len - 1) * 2;
                pass.set_pipeline(&self.trails_pipeline);
                pass.set_bind_group(0, &self.trails.bind_group, &[]);
                pass.draw(0..vertices, 0..1);
            }

            pass.set_pipeline(&self.points_pipeline);
            pass.set_bind_group(0, &self.points.bind_group, &[]);
            pass.draw(0..6, 0..self.points.count);
        }
        if let Some(t) = &self.timer {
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
