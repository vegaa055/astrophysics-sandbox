//! Desktop build: the same renderer as the browser, on Vulkan/DX12/Metal.
//! Useful for benchmarking and for GPU debuggers (RenderDoc, PIX, Nsight).
//!
//! Usage: cargo run -p native --release -- [--scenario <file.json>]
//!            [--scene <id>] [--integrator <id>] [--n <particles>] [--seed <seed>]
//!            [--set <key>=<value>]... [--solver auto|direct|tree] [--theta <θ>]
//!            [--bench <seconds>]
//!        cargo run -p native --release -- --tree-bench <N,N,…|default>
//!            [--thetas <θ,θ,…>] [--scene <id>] [--set <key>=<value>]...
//!        cargo run -p native --release -- --kerr-bench <WxH,WxH,…|default>
//! Run with --help for the scenes and their parameters. Command-line options
//! override the scenario file.
//! Controls: drag to orbit, right/shift-drag to pan, scroll to zoom, click a
//! body or galaxy center to follow it, F cycle what to follow, C recenter,
//! Space pause, R reset, 1–5 switch integrator (few-body), ↑/↓ speed,
//! steps per frame or black hole spin, B bloom on/off, T cycle tone mapping,
//! D dark matter on/off, G cycle force solver (auto/direct/tree), [ and ]
//! opening angle θ, K cycle the sky behind a black hole, S print the
//! scenario as JSON, Esc quit.
//! --bench runs for the given time, prints frame and GPU timings, and exits.
//! --tree-bench times the Barnes–Hut and direct solvers on a GPU scene at
//! each N and measures the tree's force error for each θ (no window).
//! --kerr-bench times a full-resolution pass of the black hole ray tracer
//! for each black hole scene at each image size (no window).

use std::sync::Arc;
use std::time::Instant;

use render::{Gpu, Renderer, ToneMap, wgpu};
use scene::{BLACK_HOLE_PRESETS, GPU_PRESETS, Scenario, Scene, Solver, SolverChoice};
use sim_core::IntegratorKind;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const USAGE: &str = "usage: native [--scenario <file.json>] [--scene <id>] [--integrator <id>] \
                     [--n <particles>] [--seed <seed>] [--set <key>=<value>]...                      [--solver auto|direct|tree] [--theta <angle>] [--bench <seconds>]
                            native --tree-bench <N,N,…|default> [--thetas <θ,θ,…>] [--scene <id>] [--set …]
                            native --kerr-bench <WxH,WxH,…|default>";

struct Options {
    scenario: Scenario,
    bench: Option<f64>,
    tree_bench: Option<treebench::TreeBench>,
    kerr_bench: Option<Vec<(u32, u32)>>,
}

mod kerrbench;
mod treebench;

fn print_catalog() {
    eprintln!("scenes:");
    for s in scene::catalog() {
        eprintln!("  {:<14} {}", s.id, s.label);
        let gpu = GPU_PRESETS.iter().find(|p| p.id == s.id).map(|p| p.params);
        let hole = BLACK_HOLE_PRESETS
            .iter()
            .find(|p| p.id == s.id)
            .map(|p| p.params);
        if let Some(params) = gpu.or(hole) {
            for spec in params {
                eprintln!(
                    "      --set {}=<{} … {}, default {:.3}>  {}",
                    spec.key, spec.min, spec.max, spec.default, spec.label
                );
            }
        }
    }
    let ids: Vec<_> = IntegratorKind::ALL.iter().map(|k| k.id()).collect();
    eprintln!("integrators: {}", ids.join(", "));
}

impl Options {
    fn from_args() -> Self {
        let usage = |msg: &str| -> ! {
            eprintln!("{msg}\n{USAGE}");
            print_catalog();
            std::process::exit(2);
        };
        let mut overrides = Scenario::default();
        let mut file: Option<Scenario> = None;
        let mut bench = None;
        let mut tree_bench: Option<treebench::TreeBench> = None;
        let mut kerr_bench: Option<Vec<(u32, u32)>> = None;
        let mut thetas: Option<Vec<f32>> = None;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--help" || arg == "-h" {
                println!("{USAGE}");
                print_catalog();
                std::process::exit(0);
            }
            let Some(value) = args.next() else {
                usage(&format!("missing value for {arg}"))
            };
            let number = |what: &str| -> u64 {
                value
                    .parse()
                    .unwrap_or_else(|_| usage(&format!("{what} takes a whole number")))
            };
            match arg.as_str() {
                "--scenario" => {
                    let text = std::fs::read_to_string(&value)
                        .unwrap_or_else(|e| usage(&format!("cannot read {value}: {e}")));
                    file = Some(
                        Scenario::from_json(&text)
                            .unwrap_or_else(|e| usage(&format!("{value}: {e}"))),
                    );
                }
                "--scene" => overrides.scene = value,
                "--integrator" => overrides.integrator = Some(value),
                "--n" => overrides.n = Some(number("--n") as usize),
                "--seed" => overrides.seed = Some(number("--seed")),
                "--set" => {
                    let (key, v) = value
                        .split_once('=')
                        .and_then(|(k, v)| Some((k, v.parse::<f64>().ok()?)))
                        .unwrap_or_else(|| usage("--set takes key=number"));
                    overrides.params.insert(key.to_string(), v);
                }
                "--solver" => overrides.solver = Some(value),
                "--theta" => {
                    overrides.theta = Some(
                        value
                            .parse()
                            .unwrap_or_else(|_| usage("--theta takes a number")),
                    )
                }
                "--tree-bench" => {
                    let mut tb = treebench::TreeBench::default();
                    if value != "default" {
                        tb.counts = value
                            .split(',')
                            .map(|v| v.trim().parse().ok().filter(|&n: &usize| n >= 2))
                            .collect::<Option<_>>()
                            .unwrap_or_else(|| usage("--tree-bench takes counts like 16384,65536"));
                    }
                    tree_bench = Some(tb);
                }
                "--kerr-bench" => {
                    let spec = if value == "default" {
                        "1280x800,1920x1080,3840x2160"
                    } else {
                        value.as_str()
                    };
                    kerr_bench = Some(
                        spec.split(',')
                            .map(|v| {
                                let (w, h) = v.trim().split_once('x')?;
                                Some((w.parse().ok()?, h.parse().ok()?))
                            })
                            .collect::<Option<_>>()
                            .unwrap_or_else(|| usage("--kerr-bench takes sizes like 1920x1080")),
                    );
                }
                "--thetas" => {
                    thetas = Some(
                        value
                            .split(',')
                            .map(|v| v.trim().parse().ok())
                            .collect::<Option<_>>()
                            .unwrap_or_else(|| usage("--thetas takes angles like 0.5,0.7")),
                    )
                }
                "--bench" => {
                    bench = Some(
                        value
                            .parse()
                            .unwrap_or_else(|_| usage("--bench takes seconds")),
                    )
                }
                _ => usage(&format!("unknown option {arg}")),
            }
        }

        // The file first, then command-line overrides; switching scene
        // drops the file's scene-specific settings.
        let default_scene = if tree_bench.is_some() {
            "plummer"
        } else {
            "figure8"
        };
        let mut scenario = file.unwrap_or_else(|| Scenario {
            scene: default_scene.into(),
            ..Scenario::default()
        });
        if !overrides.scene.is_empty() && overrides.scene != scenario.scene {
            scenario = Scenario {
                scene: overrides.scene,
                ..Scenario::default()
            };
        }
        scenario.integrator = overrides.integrator.or(scenario.integrator);
        scenario.n = overrides.n.or(scenario.n);
        scenario.seed = overrides.seed.or(scenario.seed);
        scenario.solver = overrides.solver.or(scenario.solver);
        scenario.theta = overrides.theta.or(scenario.theta);
        scenario.params.extend(overrides.params);
        if let Err(e) = Scene::from_scenario(&scenario) {
            usage(&e);
        }
        if let Some(tb) = &mut tree_bench {
            tb.scenario = scenario.clone();
            if let Some(t) = thetas {
                tb.thetas = t;
            }
        }
        Self {
            scenario,
            bench,
            tree_bench,
            kerr_bench,
        }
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
        println!("scenario   {}", s.scene.scenario().to_query());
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
        match s.scene.gpu_run() {
            Some(g) if g.is_restricted() => {
                println!("restricted {} gravitating bodies", g.sources())
            }
            Some(g) => {
                if let Some((_, e)) = g.energies() {
                    println!("2K/|W|     {:.4}", e.virial_ratio());
                }
            }
            None => {}
        }
        if let Some(g) = s.scene.gpu_run() {
            println!("solver     {}", solver_label(g));
            println!("steps      {} per frame", g.steps_per_frame);
        }
        if let Some(b) = s.scene.black_hole() {
            let (n, max) = b.samples();
            println!("samples    {n} of {max} per pixel (sim gpu = ray tracing)");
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
    /// Cursor travel since the left button went down, to tell a click
    /// (pick) from a drag (orbit).
    drag_distance: f64,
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
            drag_distance: 0.0,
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
        let restricted = s.scene.gpu_run().is_some_and(|g| g.is_restricted());
        let error = match s.scene.energy_error() {
            _ if restricted => "n/a (restricted)".to_string(),
            Some(e) => format!("{e:.2e}"),
            None => "…".to_string(),
        };
        let what = match (s.scene.simulation(), s.scene.gpu_run()) {
            (Some(sim), _) => format!(
                "{} · {} · t {:.2} · |ΔE/E₀| {error} · {:.2} t/s{paused}",
                s.scene.id(),
                sim.kind().label(),
                sim.system.time,
                s.scene.speed,
            ),
            (None, Some(g)) => format!(
                "{} · N {} · {} · t {:.2} · |ΔE/E₀| {error} · 2K/|W| {} · {} steps/frame{paused}",
                s.scene.id(),
                g.count(),
                solver_label(g),
                g.time(),
                g.energies().map_or("…".to_string(), |(_, e)| format!(
                    "{:.3}",
                    e.virial_ratio()
                )),
                g.steps_per_frame,
            ),
            (None, None) => match s.scene.black_hole() {
                Some(b) => {
                    let p = s.scene.params();
                    let get = |k: &str| p.iter().find(|(s, _)| s.key == k).map_or(0.0, |x| x.1);
                    let (n, max) = b.samples();
                    format!(
                        "{} · a {:.3} · i {:.1}° · r {:.1} M · ISCO {:.2} M · samples {n}/{max}",
                        s.scene.id(),
                        get("spin"),
                        get("inclination"),
                        get("distance"),
                        b.kerr().isco(),
                    )
                }
                None => s.scene.id().to_string(),
            },
        };
        let mut extra = String::new();
        if let Some(p) = s.scene.precession() {
            let arcmin = |x: Option<f64>| {
                x.map_or("…".to_string(), |r| {
                    format!("{:.2}′", r.to_degrees() * 60.0)
                })
            };
            extra += &format!(
                " · {}–{} pericentre {}/orbit (GR {}, {} orbits)",
                p.pair.0,
                p.pair.1,
                arcmin(p.mean),
                arcmin(p.predicted),
                p.orbits
            );
        }
        if s.scene.merges() > 0 {
            extra += &format!(" · {} merged", s.scene.merges());
        }
        if let Some(d) = s.scene.black_hole_separation() {
            extra += &format!(" · BH separation {d:.3}");
        }
        if let Some(g) = s.scene.black_hole().and_then(|b| b.backdrop()) {
            extra += &format!(" · backdrop N {} t {:.2}", g.count(), g.time());
        }
        s.window.set_title(&format!(
            "Astrophysics Sandbox — {what}{extra} · {fps:.0} fps · gpu {gpu} · {}",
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

        let mut scene =
            Scene::from_scenario(&self.opts.scenario).expect("scenario validated in Options");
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
                    Key::Named(k @ (NamedKey::ArrowUp | NamedKey::ArrowDown)) => {
                        let up = k == NamedKey::ArrowUp;
                        if let Some(b) = s.scene.black_hole() {
                            let a = b.kerr().a + if up { 0.05 } else { -0.05 };
                            s.scene.set_param_value("spin", a);
                        } else if let Some(g) = s.scene.gpu_run_mut() {
                            g.steps_per_frame = if up {
                                (g.steps_per_frame + 1).min(64)
                            } else {
                                g.steps_per_frame.saturating_sub(1).max(1)
                            };
                        } else if up {
                            s.scene.speed *= 1.5;
                        } else {
                            s.scene.speed /= 1.5;
                        }
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("k") => {
                        let sky = s
                            .scene
                            .params()
                            .iter()
                            .find(|(p, _)| p.key == "sky")
                            .map(|x| x.1);
                        if let Some(v) = sky {
                            s.scene.set_param_value("sky", (v + 1.0) % 3.0);
                        }
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("r") => s.scene.reset(),
                    Key::Character(c) if c.eq_ignore_ascii_case("s") => {
                        println!("{}", s.scene.scenario().to_json());
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("f") => {
                        let n = s.scene.follow_options().len();
                        s.scene.follow = match s.scene.follow {
                            None if n > 0 => Some(0),
                            Some(k) if k + 1 < n => Some(k + 1),
                            _ => None,
                        };
                        log_follow(&s.scene);
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("c") => {
                        s.scene.follow = None;
                        s.renderer.camera.target = Default::default();
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("g") => {
                        if let Some(g) = s.scene.gpu_run_mut() {
                            let all = SolverChoice::ALL;
                            let i = all
                                .iter()
                                .position(|&c| c == g.solver_choice())
                                .unwrap_or(0);
                            g.set_solver(all[(i + 1) % all.len()], g.theta());
                            log::info!("solver: {}", solver_label(g));
                        }
                    }
                    Key::Character(c @ ("[" | "]")) => {
                        if let Some(g) = s.scene.gpu_run_mut() {
                            let step = if c == "]" { 0.05 } else { -0.05 };
                            g.set_solver(g.solver_choice(), g.theta() + step);
                            log::info!("solver: {}", solver_label(g));
                        }
                    }
                    Key::Character(c) if c.eq_ignore_ascii_case("d") => {
                        let r = &mut s.renderer;
                        r.dark_brightness = if r.dark_brightness > 0.0 { 0.0 } else { 0.15 };
                    }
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
                    MouseButton::Left => {
                        if pressed {
                            self.drag_distance = 0.0;
                        } else if self.dragging && self.drag_distance < 4.0 {
                            // A click, not a drag: follow what is under the cursor.
                            if let Some(cursor) = self.last_cursor {
                                let size = (s.gpu.config.width as f32, s.gpu.config.height as f32);
                                let at = (cursor.0 as f32, cursor.1 as f32);
                                if let Some(k) = s.scene.pick(&s.renderer, size, at, 16.0) {
                                    s.scene.follow = Some(k);
                                    log_follow(&s.scene);
                                }
                            }
                        }
                        self.dragging = pressed;
                    }
                    MouseButton::Right | MouseButton::Middle => self.panning = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((x, y)) = self.last_cursor {
                    let (dx, dy) = ((position.x - x) as f32, (position.y - y) as f32);
                    if self.dragging {
                        self.drag_distance += (dx as f64).hypot(dy as f64);
                    }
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

/// "tree θ 0.50 (auto)", "direct".
fn solver_label(g: &scene::GpuRun) -> String {
    let what = match g.solver() {
        Solver::Direct => "direct".to_string(),
        Solver::Tree { theta } => format!("tree θ {theta:.2}"),
    };
    match g.solver_choice() {
        SolverChoice::Auto => format!("{what} (auto)"),
        _ => what,
    }
}

fn log_follow(scene: &Scene) {
    match scene.follow {
        Some(k) => log::info!("following {}", scene.follow_options()[k]),
        None => log::info!("following nothing"),
    }
}

fn main() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"),
    )
    .init();
    let opts = Options::from_args();
    if let Some(tb) = &opts.tree_bench {
        treebench::run(tb);
        return;
    }
    if let Some(sizes) = &opts.kerr_bench {
        kerrbench::run(sizes);
        return;
    }
    let event_loop = EventLoop::new().expect("failed to create event loop");
    let mut app = App::new(opts);
    event_loop.run_app(&mut app).expect("event loop error");
}
