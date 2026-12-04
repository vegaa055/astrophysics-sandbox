use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{Gpu, OrbitCamera, timer::GpuTimer};

/// One particle as the GPU sees it: xyz position and a colour parameter in w.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PointVertex {
    pub pos: [f32; 3],
    pub color: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    viewport: [f32; 2],
    point_size_px: f32,
    brightness: f32,
}

/// Draws a background gradient and instanced point sprites.
pub struct Renderer {
    pub camera: OrbitCamera,
    pub point_size_px: f32,
    pub brightness: f32,
    background: wgpu::RenderPipeline,
    points_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    camera_buf: wgpu::Buffer,
    points_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    count: u32,
    timer: Option<GpuTimer>,
}

impl Renderer {
    pub fn new(gpu: &Gpu, points: &[PointVertex]) -> Self {
        let device = &gpu.device;

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("points layout"),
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

        let color_target = |blend| {
            Some(wgpu::ColorTargetState {
                format: gpu.view_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };

        let bg_module = device.create_shader_module(wgpu::include_wgsl!("shaders/background.wgsl"));
        let bg_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("background layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let background = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("background"),
            layout: Some(&bg_layout),
            vertex: wgpu::VertexState {
                module: &bg_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &bg_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[color_target(None)],
            }),
            multiview_mask: None,
            cache: None,
        });

        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pts_module = device.create_shader_module(wgpu::include_wgsl!("shaders/points.wgsl"));
        let pts_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("points pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let points_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("points"),
            layout: Some(&pts_layout),
            vertex: wgpu::VertexState {
                module: &pts_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &pts_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[color_target(Some(wgpu::BlendState {
                    color: additive,
                    alpha: additive,
                }))],
            }),
            multiview_mask: None,
            cache: None,
        });

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let points_buf = Self::create_points_buffer(device, points);
        let bind_group = Self::create_bind_group(device, &layout, &camera_buf, &points_buf);

        Self {
            camera: OrbitCamera::default(),
            point_size_px: 3.0,
            brightness: auto_brightness(points.len()),
            background,
            points_pipeline,
            layout,
            camera_buf,
            points_buf,
            bind_group,
            count: points.len() as u32,
            timer: GpuTimer::new(device, &gpu.queue),
        }
    }

    /// Replace the particle set (reallocates the storage buffer).
    pub fn set_points(&mut self, gpu: &Gpu, points: &[PointVertex]) {
        self.points_buf = Self::create_points_buffer(&gpu.device, points);
        self.bind_group = Self::create_bind_group(
            &gpu.device,
            &self.layout,
            &self.camera_buf,
            &self.points_buf,
        );
        self.count = points.len() as u32;
        self.brightness = auto_brightness(points.len());
    }

    pub fn point_count(&self) -> u32 {
        self.count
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
            pass.set_pipeline(&self.points_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..6, 0..self.count);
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

    fn create_points_buffer(device: &wgpu::Device, points: &[PointVertex]) -> wgpu::Buffer {
        // Storage bindings cannot be empty, so keep at least one element.
        let fallback = [PointVertex::zeroed()];
        let data = if points.is_empty() {
            &fallback[..]
        } else {
            points
        };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("points"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        points: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("points bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: points.as_entire_binding(),
                },
            ],
        })
    }
}

/// Per-sprite brightness that keeps dense clusters from saturating as the
/// particle count grows, while small systems stay visible.
pub fn auto_brightness(count: usize) -> f32 {
    (0.8 * (2.0e4 / count.max(1) as f32).sqrt()).clamp(0.04, 1.0)
}

impl PointVertex {
    /// Convert simulation particles to GPU points, colouring by speed
    /// (`speed_scale` maps to the hottest colour).
    pub fn from_particles(pos: &[[f64; 3]], vel: &[[f64; 3]], speed_scale: f64) -> Vec<Self> {
        pos.iter()
            .zip(vel)
            .map(|(p, v)| {
                let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                Self {
                    pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                    color: (speed / speed_scale).min(1.0) as f32,
                }
            })
            .collect()
    }
}
