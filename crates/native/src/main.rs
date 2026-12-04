//! Desktop build: the same renderer as the browser, on Vulkan/DX12/Metal.
//! Useful for benchmarking and for GPU debuggers (RenderDoc, PIX, Nsight).
//!
//! Usage: cargo run -p native --release -- [--n <particles>] [--seed <seed>]
//! Controls: drag to orbit, scroll to zoom, Esc to quit.

use std::sync::Arc;
use std::time::Instant;

use render::{Gpu, PointVertex, Renderer, wgpu};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const SPEED_SCALE: f64 = 1.2;

struct Options {
    count: usize,
    seed: u64,
}

impl Options {
    fn from_args() -> Self {
        let mut opts = Self {
            count: 10_000,
            seed: 1,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let value = args.next();
            match (arg.as_str(), value.as_deref().map(str::parse::<u64>)) {
                ("--n", Some(Ok(v))) => opts.count = v as usize,
                ("--seed", Some(Ok(v))) => opts.seed = v,
                _ => {
                    eprintln!("usage: native [--n <particles>] [--seed <seed>]");
                    std::process::exit(2);
                }
            }
        }
        opts
    }
}

struct Running {
    window: Arc<Window>,
    gpu: Gpu,
    renderer: Renderer,
}

struct App {
    opts: Options,
    state: Option<Running>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    stats_start: Instant,
    stats_frames: u32,
}

impl App {
    fn new(opts: Options) -> Self {
        let now = Instant::now();
        Self {
            opts,
            state: None,
            dragging: false,
            last_cursor: None,
            last_frame: now,
            stats_start: now,
            stats_frames: 0,
        }
    }

    fn update_title(&mut self) {
        let Some(s) = &self.state else { return };
        self.stats_frames += 1;
        let elapsed = self.stats_start.elapsed().as_secs_f64();
        if elapsed < 0.5 {
            return;
        }
        let fps = self.stats_frames as f64 / elapsed;
        let gpu = s
            .renderer
            .gpu_time_ms()
            .map_or("n/a".to_string(), |ms| format!("{ms:.2} ms"));
        s.window.set_title(&format!(
            "Astrophysics Sandbox — {fps:.0} fps · gpu {gpu} · {} particles · {}",
            s.renderer.point_count(),
            s.gpu.adapter_label()
        ));
        self.stats_start = Instant::now();
        self.stats_frames = 0;
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Astrophysics Sandbox")
                        .with_inner_size(LogicalSize::new(1280, 800)),
                )
                .expect("failed to create window"),
        );
        // Vulkan/DX12/Metal only: probing the GL backend adds start-up time and we
        // never want it. Override with WGPU_BACKEND=dx12 (etc.) for debugging.
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor {
                backends: wgpu::Backends::PRIMARY,
                ..wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
                    event_loop.owned_display_handle(),
                ))
            }
            .with_env(),
        );
        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create surface");
        let size = window.inner_size();
        let gpu = pollster::block_on(Gpu::new(&instance, surface, size.width, size.height))
            .unwrap_or_else(|e| panic!("{e}"));

        let particles = sim_core::ic::plummer_sphere(self.opts.count, self.opts.seed);
        let points = PointVertex::from_particles(&particles.pos, &particles.vel, SPEED_SCALE);
        let renderer = Renderer::new(&gpu, &points);
        log::info!(
            "{} ready: {} points, timestamp queries: {}",
            gpu.adapter_label(),
            renderer.point_count(),
            renderer.has_gpu_timer()
        );

        window.request_redraw();
        self.last_frame = Instant::now();
        self.state = Some(Running {
            window,
            gpu,
            renderer,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && event.logical_key == Key::Named(NamedKey::Escape) =>
            {
                event_loop.exit()
            }
            WindowEvent::Resized(size) => s.gpu.resize(size.width, size.height),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.dragging = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let (true, Some((x, y))) = (self.dragging, self.last_cursor) {
                    s.renderer
                        .camera
                        .orbit((position.x - x) as f32, (position.y - y) as f32);
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y * 100.0,
                    MouseScrollDelta::PixelDelta(p) => -p.y as f32,
                };
                s.renderer.camera.zoom(dy);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
                self.last_frame = now;
                s.renderer.frame(&mut s.gpu, dt);
                s.window.request_redraw();
                self.update_title();
            }
            _ => {}
        }
    }
}

fn main() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"),
    )
    .init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    let mut app = App::new(Options::from_args());
    event_loop.run_app(&mut app).expect("event loop error");
}
