//! Desktop build: the same renderer as the browser, on Vulkan/DX12/Metal.
//! Useful for benchmarking and for GPU debuggers (RenderDoc, PIX, Nsight).
//!
//! Usage: cargo run -p native --release -- [--scene <id>] [--integrator <id>]
//!            [--n <particles>] [--seed <seed>]
//! Scenes: binary, figure8, pythagorean, triple, cluster, plummer (static; uses --n).
//! Controls: drag to orbit, scroll to zoom, Space pause, R reset,
//! 1–5 switch integrator, ↑/↓ change speed, Esc quit.

use std::sync::Arc;
use std::time::Instant;

use render::{Gpu, Renderer, wgpu};
use scene::Scene;
use sim_core::IntegratorKind;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const USAGE: &str =
    "usage: native [--scene <id>] [--integrator <id>] [--n <particles>] [--seed <seed>]";

struct Options {
    scene: String,
    integrator: Option<IntegratorKind>,
    count: usize,
    seed: u64,
}

impl Options {
    fn from_args() -> Self {
        let mut opts = Self {
            scene: "figure8".into(),
            integrator: None,
            count: 10_000,
            seed: 1,
        };
        let usage = |msg: &str| -> ! {
            eprintln!("{msg}\n{USAGE}");
            let ids: Vec<_> = scene::catalog().iter().map(|s| s.id).collect();
            eprintln!("scenes: {}", ids.join(", "));
            let ids: Vec<_> = IntegratorKind::ALL.iter().map(|k| k.id()).collect();
            eprintln!("integrators: {}", ids.join(", "));
            std::process::exit(2);
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let Some(value) = args.next() else {
                usage(&format!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--scene" => opts.scene = value,
                "--integrator" => {
                    opts.integrator = Some(
                        IntegratorKind::from_id(&value)
                            .unwrap_or_else(|| usage(&format!("unknown integrator {value:?}"))),
                    )
                }
                "--n" => {
                    opts.count = value
                        .parse()
                        .unwrap_or_else(|_| usage("--n takes a number"))
                }
                "--seed" => {
                    opts.seed = value
                        .parse()
                        .unwrap_or_else(|_| usage("--seed takes a number"))
                }
                _ => usage(&format!("unknown option {arg}")),
            }
        }
        if Scene::load(&opts.scene, 0, 0).is_none() {
            usage(&format!("unknown scene {:?}", opts.scene));
        }
        opts
    }
}

struct Running {
    window: Arc<Window>,
    gpu: Gpu,
    renderer: Renderer,
    scene: Scene,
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
        let what = match s.scene.simulation() {
            Some(sim) => format!(
                "{} · {} · t {:.2} · |ΔE/E₀| {:.2e} · {:.2} t/s{}",
                s.scene.id(),
                sim.kind().label(),
                sim.system.time,
                sim.drift().energy,
                s.scene.speed,
                if s.scene.paused { " · paused" } else { "" }
            ),
            None => format!("{} particles", s.renderer.point_count()),
        };
        s.window.set_title(&format!(
            "Astrophysics Sandbox — {what} · {fps:.0} fps · gpu {gpu} · {}",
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

        let mut scene = Scene::load(&self.opts.scene, self.opts.count, self.opts.seed)
            .expect("scene id validated in Options");
        if let Some(kind) = self.opts.integrator {
            scene.set_integrator(kind, None);
        }
        let mut renderer = Renderer::new(&gpu, &[]);
        scene.configure_view(&mut renderer);
        log::info!(
            "{} ready: scene {}, timestamp queries: {}",
            gpu.adapter_label(),
            scene.id(),
            renderer.has_gpu_timer()
        );

        window.request_redraw();
        self.last_frame = Instant::now();
        self.state = Some(Running {
            window,
            gpu,
            renderer,
            scene,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::Space) => s.scene.paused = !s.scene.paused,
                    Key::Named(NamedKey::ArrowUp) => s.scene.speed *= 1.5,
                    Key::Named(NamedKey::ArrowDown) => s.scene.speed /= 1.5,
                    Key::Character(c) if c.eq_ignore_ascii_case("r") => s.scene.reset(),
                    Key::Character(c) => {
                        let index = c.parse::<usize>().ok().and_then(|d| d.checked_sub(1));
                        if let Some(kind) = index.and_then(|i| IntegratorKind::ALL.get(i)) {
                            s.scene.set_integrator(*kind, None);
                        }
                    }
                    _ => {}
                }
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
                s.scene.update(dt as f64);
                s.scene.sync(&mut s.renderer, &s.gpu);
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
