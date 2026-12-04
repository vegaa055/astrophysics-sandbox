//! HDR render target, bloom, and tone-mapped composite to the swapchain.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Format of the HDR scene target and bloom chain (renderable, blendable
/// and filterable in core WebGPU).
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Most bloom mip levels; fewer on small targets.
const MAX_BLOOM_LEVELS: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneMap {
    AgX = 0,
    Aces = 1,
    /// Clamp to [0, 1].
    None = 2,
}

impl ToneMap {
    pub const ALL: [Self; 3] = [Self::AgX, Self::Aces, Self::None];

    pub fn id(self) -> &'static str {
        match self {
            Self::AgX => "agx",
            Self::Aces => "aces",
            Self::None => "none",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.id() == id)
    }
}

/// User-facing look controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostSettings {
    /// Linear multiplier before tone mapping.
    pub exposure: f32,
    /// Bloom strength; 0 skips the bloom passes.
    pub bloom: f32,
    pub tonemap: ToneMap,
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            bloom: 0.6,
            tonemap: ToneMap::AgX,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomUniform {
    texel: [f32; 2],
    karis: u32,
    radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    exposure: f32,
    bloom: f32,
    tonemap: u32,
    bloom_levels: f32,
}

/// Textures and bind groups that depend on the target size.
struct Targets {
    size: (u32, u32),
    hdr_view: wgpu::TextureView,
    /// Bloom chain views, level 1 (half size) first.
    mips: Vec<wgpu::TextureView>,
    /// down[k] reads level k (0 = HDR) and writes level k + 1.
    down: Vec<wgpu::BindGroup>,
    /// up[k] reads level k + 2 and adds into level k + 1.
    up: Vec<wgpu::BindGroup>,
    composite: wgpu::BindGroup,
}

pub(crate) struct Post {
    sampler: wgpu::Sampler,
    bloom_layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    down_pipeline: wgpu::RenderPipeline,
    up_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    post_buf: wgpu::Buffer,
    targets: Option<Targets>,
}

impl Post {
    pub fn new(device: &wgpu::Device, output_format: wgpu::TextureFormat) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom layout"),
            entries: &[texture_entry(0), sampler_entry(1), uniform_entry(2)],
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite layout"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                sampler_entry(2),
                uniform_entry(3),
            ],
        });

        let bloom_module = device.create_shader_module(wgpu::include_wgsl!("shaders/bloom.wgsl"));
        let composite_module =
            device.create_shader_module(wgpu::include_wgsl!("shaders/composite.wgsl"));
        let fullscreen = |label: &str,
                          module: &wgpu::ShaderModule,
                          layout: &wgpu::BindGroupLayout,
                          entry: &str,
                          format: wgpu::TextureFormat,
                          blend: Option<wgpu::BlendState>| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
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
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let down_pipeline = fullscreen(
            "bloom down",
            &bloom_module,
            &bloom_layout,
            "fs_down",
            HDR_FORMAT,
            None,
        );
        let up_pipeline = fullscreen(
            "bloom up",
            &bloom_module,
            &bloom_layout,
            "fs_up",
            HDR_FORMAT,
            Some(wgpu::BlendState {
                color: additive,
                alpha: additive,
            }),
        );
        let composite_pipeline = fullscreen(
            "composite",
            &composite_module,
            &composite_layout,
            "fs_main",
            output_format,
            None,
        );
        let post_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post params"),
            size: std::mem::size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            sampler,
            bloom_layout,
            composite_layout,
            down_pipeline,
            up_pipeline,
            composite_pipeline,
            post_buf,
            targets: None,
        }
    }

    /// The HDR view the scene renders into, (re)created for `size`.
    pub fn hdr_view(&mut self, device: &wgpu::Device, size: (u32, u32)) -> &wgpu::TextureView {
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(self.create_targets(device, size));
        }
        &self.targets.as_ref().unwrap().hdr_view
    }

    fn create_targets(&self, device: &wgpu::Device, size: (u32, u32)) -> Targets {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let texture = |label, w: u32, h: u32| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: w.max(1),
                        height: h.max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let hdr_view = texture("hdr", w, h);

        // Halve until the smallest level is still a few pixels across.
        let levels = (w.min(h).max(1).ilog2().saturating_sub(2)).clamp(1, MAX_BLOOM_LEVELS);
        let sizes: Vec<(u32, u32)> = (1..=levels)
            .map(|k| ((w >> k).max(1), (h >> k).max(1)))
            .collect();
        let mips: Vec<wgpu::TextureView> = sizes
            .iter()
            .map(|&(mw, mh)| texture("bloom mip", mw, mh))
            .collect();

        let bloom_group = |src: &wgpu::TextureView, src_size: (u32, u32), karis: bool| {
            let uniform = BloomUniform {
                texel: [1.0 / src_size.0 as f32, 1.0 / src_size.1 as f32],
                karis: karis as u32,
                radius: 1.0,
            };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bloom params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom"),
                layout: &self.bloom_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buf.as_entire_binding(),
                    },
                ],
            })
        };
        let down: Vec<wgpu::BindGroup> = (0..mips.len())
            .map(|k| {
                if k == 0 {
                    bloom_group(&hdr_view, (w, h), true)
                } else {
                    bloom_group(&mips[k - 1], sizes[k - 1], false)
                }
            })
            .collect();
        let up: Vec<wgpu::BindGroup> = (1..mips.len())
            .map(|k| bloom_group(&mips[k], sizes[k], false))
            .collect();

        let composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite"),
            layout: &self.composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mips[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.post_buf.as_entire_binding(),
                },
            ],
        });

        Targets {
            size,
            hdr_view,
            mips,
            down,
            up,
            composite,
        }
    }

    /// Encode bloom and the composite into `output`. `timestamp_end` is
    /// written at the end of the composite pass.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        s: PostSettings,
        timestamp_end: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let t = self
            .targets
            .as_ref()
            .expect("hdr_view() must be called before encode()");
        let bloom_on = s.bloom > 0.0;
        queue.write_buffer(
            &self.post_buf,
            0,
            bytemuck::bytes_of(&PostUniform {
                exposure: s.exposure,
                bloom: if bloom_on { s.bloom } else { 0.0 },
                tonemap: s.tonemap as u32,
                bloom_levels: t.mips.len() as f32,
            }),
        );

        let pass =
            |encoder: &mut wgpu::CommandEncoder,
             label: &str,
             target: &wgpu::TextureView,
             load: wgpu::LoadOp<wgpu::Color>,
             pipeline: &wgpu::RenderPipeline,
             group: &wgpu::BindGroup,
             timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>| {
                let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                p.set_pipeline(pipeline);
                p.set_bind_group(0, group, &[]);
                p.draw(0..3, 0..1);
            };

        if bloom_on {
            let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
            for (k, group) in t.down.iter().enumerate() {
                pass(
                    encoder,
                    "bloom down",
                    &t.mips[k],
                    clear,
                    &self.down_pipeline,
                    group,
                    None,
                );
            }
            for k in (0..t.up.len()).rev() {
                pass(
                    encoder,
                    "bloom up",
                    &t.mips[k],
                    wgpu::LoadOp::Load,
                    &self.up_pipeline,
                    &t.up[k],
                    None,
                );
            }
        }
        pass(
            encoder,
            "composite",
            output,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            &self.composite_pipeline,
            &t.composite,
            timestamp_end,
        );
    }
}
