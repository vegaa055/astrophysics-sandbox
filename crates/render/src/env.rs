//! An environment cube map of GPU particles: the scene as seen from one
//! point in all directions, so it can be looked up through a ray-traced
//! black hole (see `ImageSource::environment`).
//!
//! Every frame the particles are drawn into the six faces (90° each, with
//! the same sprites as the main view) and a mip chain is built by 2 × 2
//! averaging, so a lookup can blur over a pixel's footprint on the sky.

use glam::{Mat4, Vec3, Vec4};

use crate::post::HDR_FORMAT;
use crate::renderer::{CameraUniform, scene_module};
use crate::{ColorMode, Palette, ParticleSource};

/// Faces in the order of cube map layers: +X, −X, +Y, −Y, +Z, −Z, each as
/// (right, up, forward) so that texture u runs along `right` and v against
/// `up` (the WebGPU cube map convention).
const FACES: [(Vec3, Vec3, Vec3); 6] = [
    (Vec3::NEG_Z, Vec3::Y, Vec3::X),
    (Vec3::Z, Vec3::Y, Vec3::NEG_X),
    (Vec3::X, Vec3::NEG_Z, Vec3::Y),
    (Vec3::X, Vec3::Z, Vec3::NEG_Y),
    (Vec3::X, Vec3::Y, Vec3::Z),
    (Vec3::NEG_X, Vec3::Y, Vec3::NEG_Z),
];

/// View-projection of a 90° face looking along `forward` from `eye`:
/// clip (x, y) = (right, up)·d, w = forward·d, depth in [0, 1].
fn face_view_proj(
    eye: Vec3,
    (right, up, forward): (Vec3, Vec3, Vec3),
    near: f32,
    far: f32,
) -> Mat4 {
    let view = Mat4::from_cols(
        Vec4::new(right.x, up.x, forward.x, 0.0),
        Vec4::new(right.y, up.y, forward.y, 0.0),
        Vec4::new(right.z, up.z, forward.z, 0.0),
        Vec4::new(-right.dot(eye), -up.dot(eye), -forward.dot(eye), 1.0),
    );
    let (a, b) = (far / (far - near), -far * near / (far - near));
    let proj = Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, a, 1.0),
        Vec4::new(0.0, 0.0, b, 0.0),
    );
    proj * view
}

pub struct EnvironmentMap {
    size: u32,
    mips: u32,
    texture: wgpu::Texture,
    cube: wgpu::TextureView,
    /// Render targets, index mip · 6 + face.
    targets: Vec<wgpu::TextureView>,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    cameras: Vec<wgpu::Buffer>,
    particles: Option<(Vec<wgpu::BindGroup>, u32)>,
    mip_pipeline: wgpu::RenderPipeline,
    /// Sources of each mip ≥ 1, index (mip − 1) · 6 + face.
    mip_groups: Vec<wgpu::BindGroup>,
    /// Sprite settings, as in the renderer.
    pub point_size_px: f32,
    pub brightness: f32,
    pub dark_brightness: f32,
    pub color_mode: ColorMode,
    pub palette: Palette,
    pub speed_scale: f32,
}

impl EnvironmentMap {
    /// A cube map with `size` × `size` faces (rounded up to a power of two).
    pub fn new(device: &wgpu::Device, size: u32) -> Self {
        let size = size.max(8).next_power_of_two();
        let mips = size.ilog2() + 1;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("environment cube"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let cube = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("environment cube view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let face_view = |mip: u32, face: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("environment face"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: face,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let targets: Vec<_> = (0..mips)
            .flat_map(|m| (0..6).map(move |f| (m, f)))
            .map(|(m, f)| face_view(m, f))
            .collect();

        let vertex_storage = |binding| wgpu::BindGroupLayoutEntry {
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
            label: Some("environment particles"),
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
                vertex_storage(1),
                vertex_storage(2),
            ],
        });
        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = |label: &str,
                        module: &wgpu::ShaderModule,
                        layout: &wgpu::BindGroupLayout,
                        blend: Option<wgpu::BlendState>| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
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
        let particles_module = scene_module(
            device,
            "environment particles",
            include_str!("shaders/particles.wgsl"),
        );
        let particles_pipeline = pipeline(
            "environment particles",
            &particles_module,
            &layout,
            Some(wgpu::BlendState {
                color: additive,
                alpha: additive,
            }),
        );

        let mip_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("environment mip"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mip_module = device.create_shader_module(wgpu::include_wgsl!("shaders/env_mip.wgsl"));
        let mip_pipeline = pipeline("environment mip", &mip_module, &mip_layout, None);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment mip"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mip_groups = (1..mips)
            .flat_map(|m| (0..6).map(move |f| (m, f)))
            .map(|(m, f)| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("environment mip"),
                    layout: &mip_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &targets[((m - 1) * 6 + f) as usize],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                })
            })
            .collect();
        let cameras = (0..6)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("environment camera"),
                    size: std::mem::size_of::<CameraUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Self {
            size,
            mips,
            texture,
            cube,
            targets,
            pipeline: particles_pipeline,
            layout,
            cameras,
            particles: None,
            mip_pipeline,
            mip_groups,
            point_size_px: 2.0,
            brightness: 1.0,
            dark_brightness: 0.15,
            palette: Palette::default(),
            color_mode: ColorMode::Tag,
            speed_scale: 1.0,
        }
    }

    /// Face size in texels.
    pub fn size(&self) -> u32 {
        self.size
    }

    pub fn mip_levels(&self) -> u32 {
        self.mips
    }

    /// The cube map, for sampling (filterable, with mips).
    /// The cube map's texture: six layers in the order +X, −X, +Y, −Y,
    /// +Z, −Z, with mips.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub fn cube_view(&self) -> &wgpu::TextureView {
        &self.cube
    }

    /// Draw particles straight from a GPU simulation's buffers, or nothing.
    pub fn set_particles(&mut self, device: &wgpu::Device, source: Option<ParticleSource<'_>>) {
        self.particles = source.filter(|s| s.count > 0).map(|s| {
            let groups = self
                .cameras
                .iter()
                .map(|camera| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("environment particles"),
                        layout: &self.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: camera.as_entire_binding(),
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
                    })
                })
                .collect();
            (groups, s.count)
        });
    }

    /// Look from `center` (and use the current sprite settings) in the
    /// next [`encode`](Self::encode). `near`/`far` bound the distances drawn.
    pub fn update(&self, queue: &wgpu::Queue, center: Vec3, (near, far): (f32, f32)) {
        for (face, camera) in FACES.iter().zip(&self.cameras) {
            let u = CameraUniform {
                view_proj: face_view_proj(center, *face, near, far).to_cols_array_2d(),
                viewport: [self.size as f32; 2],
                point_size_px: self.point_size_px,
                brightness: self.brightness,
                trail_len: 0,
                trail_brightness: 0.0,
                speed_scale: self.speed_scale.max(1e-6),
                color_mode: self.color_mode as u32,
                dark_brightness: self.dark_brightness,
                palette: self.palette as u32,
                _pad: [0.0; 2],
            };
            queue.write_buffer(camera, 0, bytemuck::bytes_of(&u));
        }
    }

    /// Render the particles into the six faces and rebuild the mips.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for face in 0..6 {
            let mut p = face_pass(encoder, &self.targets[face]);
            if let Some((groups, count)) = &self.particles {
                p.set_pipeline(&self.pipeline);
                p.set_bind_group(0, &groups[face], &[]);
                p.draw(0..6, 0..*count);
            }
        }
        for mip in 1..self.mips as usize {
            for face in 0..6 {
                let mut p = face_pass(encoder, &self.targets[mip * 6 + face]);
                p.set_pipeline(&self.mip_pipeline);
                p.set_bind_group(0, &self.mip_groups[(mip - 1) * 6 + face], &[]);
                p.draw(0..3, 0..1);
            }
        }
    }
}

/// A render pass that clears `target` and draws into it.
fn face_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("environment face"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each face's centre direction lands at the middle of its clip space,
    /// and its right/up directions at +x/+y, matching how a cube map
    /// lookup picks (face, u, v).
    #[test]
    fn faces_follow_the_cube_map_convention() {
        for &(right, up, forward) in &FACES {
            let m = face_view_proj(Vec3::ZERO, (right, up, forward), 0.1, 100.0);
            let ndc = |d: Vec3| {
                let c = m * d.extend(1.0);
                c.truncate() / c.w
            };
            let centre = ndc(forward * 10.0);
            assert!(centre.x.abs() < 1e-6 && centre.y.abs() < 1e-6);
            assert!((0.0..=1.0).contains(&centre.z));
            let r = ndc(forward + 0.5 * right);
            assert!((r.x - 0.5).abs() < 1e-6 && r.y.abs() < 1e-6);
            let u = ndc(forward + 0.5 * up);
            assert!((u.y - 0.5).abs() < 1e-6 && u.x.abs() < 1e-6);
            // Seen from inside, every face is mirrored: right × up = forward.
            assert_eq!(right.cross(up), forward);
        }
    }
}
