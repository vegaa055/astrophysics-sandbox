//! Desktop build: the same renderer as the browser, on Vulkan/DX12/Metal.
//! Useful for benchmarking and for GPU debuggers (RenderDoc, PIX, Nsight).
//!
//! Usage: cargo run -p native --release -- [--scene <id>] [--integrator <id>]
//!            [--n <particles>] [--seed <seed>] [--bench <seconds>]
//! Few-body scenes: binary, figure8, pythagorean, triple, cluster.
//! GPU scenes (use --n, default 32768): plummer, collapse.
//! Controls: drag to orbit, right/shift-drag to pan, scroll to zoom,
//! Space pause, R reset, 1–5 switch integrator (few-body), ↑/↓ speed or
//! steps per frame, B bloom on/off, T cycle tone mapping, Esc quit.
//! --bench runs for the given time, prints frame and GPU timings, and exits.

use std::sync::Arc;
use std::time::Instant;

use render::{Gpu, Renderer, ToneMap, wgpu};
use scene::Scene;
use sim_core::IntegratorKind;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const USAGE: &str = "usage: native [--scene <id>] [--integrator <id>] [--n <particles>] \
                     [--seed <seed>] [--bench <seconds>]";

struct Options {
    scene: String,
    integrator: Option<IntegratorKind>,
    count: usize,
    seed: u64,
    bench: Option<f64>,
}

impl Options {
    fn from_args() -> Self {
        let mut opts = Self {
            scene: "figure8".into(),
            integrator: None,
            count: 0,
            seed: 1,
            bench: None,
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
                "--bench" => {
                    opts.bench = Some(
                        value
                            .parse()
                            .unwrap_or_else(|_| usage("--bench takes seconds")),
                    )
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

/// Accumulated timings for `--bench`.
#[derive(Default)]
struct Bench {
    frames: u32,
    sim_ms: Vec<f64>,
    render_ms: Vec<f64>,
}

impl Bench {
    fn record(&mut self, r: &Renderer) {
        self.frames += 1;
        self.sim_ms.extend(r.sim_time_ms());
        self.render_ms.extend(r.gpu_time_ms());
    }

    fn report(&self, seconds: f64, s: &Running) {
        let median = |v: &[f64]| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2)
                .map_or("n/a".to_string(), |m| format!("{m:.2} ms"))
        };
        println!(
            "scene      {} ({} bodies)",
            s.scene.id(),
            s.scene.body_count()
        );
        println!("adapter    {}", s.gpu.adapter_label());
        println!(
            "frames     {} in {seconds:.1} s = {:.1} fps",
            self.frames,
            self.frames as f64 / seconds
        );
        println!("sim gpu    {} (median)", median(&self.sim_ms));
        println!("render gpu {} (median)", median(&self.render_ms));
        println!(
            "sim time   {:.3} after {} steps",
            s.scene.time(),
            s.scene.total_steps()
        );
        if let Some(e) = s.scene.energy_error() {
            println!("|dE/E0|    {e:.3e}");
        }
        if let Some((_, e)) = s.scene.gpu_run().and_then(|g| g.energies()) {
            println!("2K/|W|     {:.4}", e.virial_ratio());
        }
    }
}

struct App {
    opts: Options,
    state: Option<Running>,
    dragging: bool,
    panning: bool,
    shift: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    stats_start: Instant,
    stats_frames: u32,
    started: Instant,
    bench: Bench,
}

impl App {
    fn new(opts: Options) -> Self {
        let now = Instant::now();
        Self {
            opts,
            state: None,
            dragging: false,
            panning: false,
            shift: false,
            last_cursor: None,
            last_frame: now,
            stats_start: now,
            stats_frames: 0,
            started: now,
            bench: Bench::default(),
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
        let ms = |t: Option<f64>| t.map_or("n/a".to_string(), |ms| format!("{ms:.2} ms"));
        let gpu = match s.renderer.sim_time_ms() {
            Some(sim) => format!(
                "sim {} + render {}",
                ms(Some(sim)),
                ms(s.renderer.gpu_time_ms())
            ),
            None => ms(s.renderer.gpu_time_ms()),
        };
        let paused = if s.scene.paused { " · paused" } else { "" };
        let error = s
            .scene
            .energy_error()
            .map_or("…".to_string(), |e| format!("{e:.2e}"));
        let what = match (s.scene.simulation(), s.scene.gpu_run()) {
            (Some(sim), _) => format!(
                "{} · {} · t {:.2} · |ΔE/E₀| {error} · {:.2} t/s{paused}",
                s.scene.id(),
                sim.kind().label(),
                sim.system.time,
                s.scene.speed,
            ),
            (None, Some(g)) => format!(
                "{} · N {} · t {:.2} · |ΔE/E₀| {error} · 2K/|W| {} · {} steps/frame{paused}",
                s.scene.id(),
                g.count(),
                g.time(),
                g.energies().map_or("…".to_string(), |(_, e)| format!(
                    "{:.3}",
                    e.virial_ratio()
                )),
                g.steps_per_frame,
            ),
            (None, None) => s.scene.id().to_string(),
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
        self.started = self.last_frame;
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
            WindowEvent::ModifiersChanged(m) => self.shift = m.state().shift_key(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::Space) => s.scene.paused = !s.scene.paused,
                    Key::Named(NamedKey::ArrowUp) => match s.scene.gpu_run_mut() {
                        Some(g) => g.steps_per_frame = (g.steps_per_frame + 1).min(64),
                        None => s.scene.speed *= 1.5,
                    },
                    Key::Named(NamedKey::ArrowDown) => match s.scene.gpu_run_mut() {
                        Some(g) => g.steps_per_frame = g.steps_per_frame.saturating_sub(1).max(1),
                        None => s.scene.speed /= 1.5,
                    },
                    Key::Character(c) if c.eq_ignore_ascii_case("r") => s.scene.reset(),
                    Key::Character(c) if c.eq_ignore_ascii_case("b") => {
                        let post = &mut s.renderer.post;
                        post.bloom = if post.bloom > 0.0 { 0.0 } else { 0.6 };
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("t") => {
                        let post = &mut s.renderer.post;
                        let i = ToneMap::ALL
                            .iter()
                            .position(|t| *t == post.tonemap)
                            .unwrap_or(0);
                        post.tonemap = ToneMap::ALL[(i + 1) % ToneMap::ALL.len()];
                        log::info!("tone mapping: {}", post.tonemap.id());
                    }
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
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.dragging = pressed,
                    MouseButton::Right | MouseButton::Middle => self.panning = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((x, y)) = self.last_cursor {
                    let (dx, dy) = ((position.x - x) as f32, (position.y - y) as f32);
                    if self.panning || (self.dragging && self.shift) {
                        let h = s.gpu.config.height as f32;
                        s.renderer.camera.pan(dx, dy, h);
                    } else if self.dragging {
                        s.renderer.camera.orbit(dx, dy);
                    }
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
                s.scene.frame(&mut s.renderer, &mut s.gpu, dt as f64);
                s.window.request_redraw();
                if let Some(seconds) = self.opts.bench {
                    // Skip the first second: shader compilation, first readbacks.
                    let elapsed = self.started.elapsed().as_secs_f64();
                    if elapsed > 1.0 {
                        self.bench.record(&s.renderer);
                    }
                    if elapsed > 1.0 + seconds {
                        self.bench.report(elapsed - 1.0, s);
                        event_loop.exit();
                    }
                }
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
