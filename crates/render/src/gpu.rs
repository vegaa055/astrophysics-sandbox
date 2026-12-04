use wgpu::{Adapter, Device, Instance, Queue, Surface, SurfaceConfiguration, TextureFormat};

/// Adapter, device, queue and a configured presentation surface.
pub struct Gpu {
    pub adapter: Adapter,
    pub device: Device,
    pub queue: Queue,
    pub surface: Surface<'static>,
    pub config: SurfaceConfiguration,
    /// sRGB format we render through. Equals `config.format` when the surface
    /// is natively sRGB, otherwise it is an sRGB view format of it.
    pub view_format: TextureFormat,
}

impl Gpu {
    /// Pick an adapter compatible with `surface`, create a device and configure the surface.
    pub async fn new(
        instance: &Instance,
        surface: Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("No suitable GPU adapter: {e}"))?;

        // Ask for the largest storage buffers the adapter allows: later phases
        // keep millions of particles in a single binding.
        let supported = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
            max_buffer_size: supported.max_buffer_size,
            ..wgpu::Limits::defaults()
        };
        let required_features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("sandbox device"),
                required_features,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("Could not create GPU device: {e}"))?;

        let mut config = surface
            .get_default_config(&adapter, width.max(1), height.max(1))
            .ok_or("Surface is not supported by this adapter")?;
        let caps = surface.get_capabilities(&adapter);
        // Prefer a natively sRGB swapchain; otherwise render through an sRGB view
        // (the usual case in browsers, where the canvas is bgra8unorm).
        if let Some(f) = caps.formats.iter().copied().find(TextureFormat::is_srgb) {
            config.format = f;
        }
        let view_format = config.format.add_srgb_suffix();
        if view_format != config.format {
            config.view_formats.push(view_format);
        }
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        Ok(Self {
            adapter,
            device,
            queue,
            surface,
            config,
            view_format,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    /// Human-readable adapter description, e.g. "NVIDIA GeForce RTX 2080 Ti (Vulkan)".
    pub fn adapter_label(&self) -> String {
        let info = self.adapter.get_info();
        if info.name.is_empty() {
            format!("{:?}", info.backend)
        } else {
            format!("{} ({:?})", info.name, info.backend)
        }
    }
}
