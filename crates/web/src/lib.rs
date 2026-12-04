//! Browser entry point: wasm-bindgen glue between the TypeScript shell and
//! the shared `scene` and `render` crates. Everything is wasm-only; natively
//! this crate compiles to an empty library so `cargo test --workspace` works.

#[cfg(target_arch = "wasm32")]
mod app {
    use render::{Gpu, Palette, Renderer, ToneMap, wgpu};
    use scene::{Scenario, Scene, Solver, SolverChoice};
    use sim_core::IntegratorKind;
    use wasm_bindgen::prelude::*;
    use web_sys::HtmlCanvasElement;

    #[wasm_bindgen(start)]
    pub fn start() {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
    }

    fn integrator(id: &str) -> Result<IntegratorKind, JsError> {
        IntegratorKind::from_id(id)
            .ok_or_else(|| JsError::new(&format!("unknown integrator {id:?}")))
    }

    fn load(id: &str, count: u32, seed: u64) -> Result<Scene, JsError> {
        Scene::load(id, count as usize, seed)
            .ok_or_else(|| JsError::new(&format!("unknown scene {id:?}")))
    }

    fn js(e: String) -> JsError {
        JsError::new(&e)
    }

    #[wasm_bindgen]
    pub struct App {
        gpu: Gpu,
        renderer: Renderer,
        scene: Scene,
        reduced_motion: bool,
    }

    /// Sgr A*: GRAVITY (2022) mass and distance.
    const SGR_A: (f64, f64) = (4.261e6, 8.277e3);
    /// M87*: EHT (2019) mass and distance (stellar dynamics, Gebhardt et al. 2011).
    const M87: (f64, f64) = (6.5e9, 16.8e6);

    /// GM/c² of a hole of `msun` solar masses seen from `pc` parsecs, in
    /// microarcseconds.
    fn gravitational_angle_uas((msun, pc): (f64, f64)) -> f64 {
        const GM_SUN_OVER_C2_M: f64 = 1476.625;
        const PARSEC_M: f64 = 3.085_677_581e16;
        let rad = msun * GM_SUN_OVER_C2_M / (pc * PARSEC_M);
        rad.to_degrees() * 3600.0 * 1e6
    }

    #[wasm_bindgen]
    impl App {
        /// Create the WebGPU device on `canvas` and load scene `scene_id`.
        /// `count` (0 = default) and `seed` apply to GPU scenes.
        pub async fn create(
            canvas: HtmlCanvasElement,
            scene_id: String,
            count: u32,
            seed: u64,
        ) -> Result<App, JsError> {
            let mut scene = load(&scene_id, count, seed)?;
            let (width, height) = (canvas.width(), canvas.height());
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let surface = instance
                .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
                .map_err(|e| {
                    JsError::new(&format!("Could not create a WebGPU canvas surface: {e}"))
                })?;
            let gpu = Gpu::new(&instance, surface, width, height)
                .await
                .map_err(|e| JsError::new(&e))?;

            let mut renderer = Renderer::new(&gpu, &[]);
            scene.configure_view(&mut renderer);
            log::info!(
                "WebGPU ready on {} (timestamp queries: {})",
                gpu.adapter_label(),
                renderer.has_gpu_timer()
            );
            Ok(App {
                gpu,
                renderer,
                scene,
                reduced_motion: false,
            })
        }

        // ---- catalog (static) ----

        pub fn scene_ids() -> Vec<String> {
            scene::catalog().iter().map(|s| s.id.to_string()).collect()
        }

        pub fn scene_label(id: &str) -> String {
            scene::catalog()
                .iter()
                .find(|s| s.id == id)
                .map_or(String::new(), |s| s.label.to_string())
        }

        /// The kind of scene `id`: `few-body`, `gpu` or `black-hole`.
        pub fn scene_kind(id: &str) -> Option<String> {
            scene::catalog()
                .iter()
                .find(|s| s.id == id)
                .map(|s| s.kind.id().to_string())
        }

        /// Particle counts offered for a GPU scene, ascending (empty otherwise).
        pub fn gpu_counts(id: &str) -> Vec<u32> {
            let mut counts: Vec<u32> = scene::GPU_PRESETS
                .iter()
                .find(|p| p.id == id)
                .map_or(&[][..], |p| p.counts)
                .iter()
                .map(|&n| n as u32)
                .collect();
            counts.sort_unstable();
            counts
        }

        /// The default particle count for a GPU scene (0 otherwise).
        pub fn gpu_default_count(id: &str) -> u32 {
            scene::GPU_PRESETS
                .iter()
                .find(|p| p.id == id)
                .map_or(0, |p| p.default_count() as u32)
        }

        pub fn integrator_ids() -> Vec<String> {
            IntegratorKind::ALL
                .iter()
                .map(|k| k.id().to_string())
                .collect()
        }

        pub fn integrator_label(id: &str) -> Result<String, JsError> {
            Ok(integrator(id)?.label().to_string())
        }

        pub fn integrator_is_adaptive(id: &str) -> Result<bool, JsError> {
            Ok(integrator(id)?.is_adaptive())
        }

        // ---- frame loop and view ----

        /// Advance the simulation by `dt` wall-clock seconds and draw a frame.
        pub fn frame(&mut self, dt: f32) {
            if self.reduced_motion {
                self.renderer.camera.auto_rotate = 0.0;
            }
            self.scene
                .frame(&mut self.renderer, &mut self.gpu, dt as f64);
        }

        /// Resize the swapchain to the canvas's new pixel size.
        pub fn resize(&mut self, width: u32, height: u32) {
            self.gpu.resize(width, height);
        }

        pub fn orbit(&mut self, dx: f32, dy: f32) {
            self.renderer.camera.orbit(dx, dy);
        }

        pub fn zoom(&mut self, delta: f32) {
            self.renderer.camera.zoom(delta);
        }

        /// Pan by a drag in canvas pixels.
        pub fn pan(&mut self, dx: f32, dy: f32) {
            let h = self.gpu.config.height as f32;
            self.renderer.camera.pan(dx, dy, h);
        }

        // ---- look ----

        /// Colour map: "orange-blue" or "viridis".
        #[wasm_bindgen(getter)]
        pub fn palette(&self) -> String {
            self.renderer.palette.id().to_string()
        }

        #[wasm_bindgen(setter)]
        pub fn set_palette(&mut self, id: String) {
            if let Some(p) = Palette::from_id(&id) {
                self.renderer.palette = p;
            }
        }

        /// No automatic camera rotation (prefers-reduced-motion).
        #[wasm_bindgen(getter)]
        pub fn reduced_motion(&self) -> bool {
            self.reduced_motion
        }

        #[wasm_bindgen(setter)]
        pub fn set_reduced_motion(&mut self, on: bool) {
            self.reduced_motion = on;
        }

        /// Black holes: full-resolution samples per pixel to stop at.
        pub fn set_ray_samples(&mut self, n: u32) {
            if let scene::Content::BlackHole(b) = &mut self.scene.content {
                b.set_max_samples(n);
            }
        }

        /// Linear exposure before tone mapping.
        #[wasm_bindgen(getter)]
        pub fn exposure(&self) -> f32 {
            self.renderer.post.exposure
        }

        #[wasm_bindgen(setter)]
        pub fn set_exposure(&mut self, v: f32) {
            self.renderer.post.exposure = v.max(0.0);
        }

        /// Bloom strength; 0 turns bloom off.
        #[wasm_bindgen(getter)]
        pub fn bloom(&self) -> f32 {
            self.renderer.post.bloom
        }

        #[wasm_bindgen(setter)]
        pub fn set_bloom(&mut self, v: f32) {
            self.renderer.post.bloom = v.max(0.0);
        }

        /// Brightness of dark matter relative to stars; 0 hides it.
        #[wasm_bindgen(getter)]
        pub fn dark_matter(&self) -> f32 {
            self.renderer.dark_brightness
        }

        #[wasm_bindgen(setter)]
        pub fn set_dark_matter(&mut self, v: f32) {
            self.renderer.dark_brightness = v.max(0.0);
        }

        /// Tone mapping: "agx", "aces" or "none".
        #[wasm_bindgen(getter)]
        pub fn tonemap(&self) -> String {
            self.renderer.post.tonemap.id().to_string()
        }

        #[wasm_bindgen(setter)]
        pub fn set_tonemap(&mut self, id: String) {
            if let Some(t) = ToneMap::from_id(&id) {
                self.renderer.post.tonemap = t;
            }
        }

        // ---- scene control ----

        pub fn load_scene(&mut self, id: &str, count: u32, seed: u64) -> Result<(), JsError> {
            self.replace_scene(load(id, count, seed)?);
            Ok(())
        }

        fn replace_scene(&mut self, scene: Scene) {
            self.scene = scene;
            self.scene.configure_view(&mut self.renderer);
        }

        // ---- scenarios ----

        /// Load a scenario from a URL query string (`?scene=…&p.key=…`).
        /// Returns false, changing nothing, if the query names no scene.
        pub fn load_scenario_query(&mut self, query: &str) -> Result<bool, JsError> {
            let Some(s) = Scenario::from_query(query).map_err(js)? else {
                return Ok(false);
            };
            self.replace_scene(Scene::from_scenario(&s).map_err(js)?);
            Ok(true)
        }

        /// Load a scenario from JSON text (a saved scenario file).
        pub fn load_scenario_json(&mut self, text: &str) -> Result<(), JsError> {
            let s = Scenario::from_json(text).map_err(js)?;
            self.replace_scene(Scene::from_scenario(&s).map_err(js)?);
            Ok(())
        }

        /// The current run as a scenario, as pretty-printed JSON.
        #[wasm_bindgen(getter)]
        pub fn scenario_json(&self) -> String {
            self.scene.scenario().to_json()
        }

        /// The current run as a URL query string (without `?`).
        #[wasm_bindgen(getter)]
        pub fn scenario_query(&self) -> String {
            self.scene.scenario().to_query()
        }

        #[wasm_bindgen(getter)]
        pub fn scene_id(&self) -> String {
            self.scene.id().to_string()
        }

        #[wasm_bindgen(getter)]
        pub fn description(&self) -> String {
            self.scene.description().to_string()
        }

        /// True for few-body simulations on the CPU.
        #[wasm_bindgen(getter)]
        pub fn is_few_body(&self) -> bool {
            self.scene.simulation().is_some()
        }

        /// True for large-N scenes on the GPU.
        #[wasm_bindgen(getter)]
        pub fn is_gpu(&self) -> bool {
            self.scene.gpu_run().is_some()
        }

        /// True for ray-traced black holes.
        #[wasm_bindgen(getter)]
        pub fn is_black_hole(&self) -> bool {
            self.scene.black_hole().is_some()
        }

        /// Black holes with a live simulation behind them (lensed).
        #[wasm_bindgen(getter)]
        pub fn has_backdrop(&self) -> bool {
            self.scene
                .black_hole()
                .is_some_and(|b| b.backdrop().is_some())
        }

        /// Black holes: full-resolution samples per pixel so far.
        #[wasm_bindgen(getter)]
        pub fn samples(&self) -> u32 {
            self.scene.black_hole().map_or(0, |b| b.samples().0)
        }

        /// Black holes: samples per pixel at which refinement stops.
        #[wasm_bindgen(getter)]
        pub fn max_samples(&self) -> u32 {
            self.scene.black_hole().map_or(0, |b| b.samples().1)
        }

        /// Black holes: characteristic radii in M as JSON
        /// `{horizon, isco, photon_prograde, photon_retrograde}`.
        #[wasm_bindgen(getter)]
        pub fn radii(&self) -> String {
            let Some(b) = self.scene.black_hole() else {
                return "null".into();
            };
            let k = b.kerr();
            let (pro, retro) = k.photon_orbits();
            serde_json::json!({
                "horizon": k.horizon(), "isco": k.isco(),
                "photon_prograde": pro, "photon_retrograde": retro,
            })
            .to_string()
        }

        // ---- GPU scene parameters ----

        /// GPU scenes: random seed of the initial conditions.
        #[wasm_bindgen(getter)]
        pub fn seed(&self) -> Option<u64> {
            self.scene.gpu_run().map(|g| g.seed)
        }

        /// GPU scenes: the particle count asked for (the menu value).
        #[wasm_bindgen(getter)]
        pub fn requested_count(&self) -> u32 {
            self.scene
                .gpu_run()
                .map_or(0, |g| g.requested_count() as u32)
        }

        /// Rebuild a GPU scene with a new particle count and/or seed,
        /// keeping its parameters.
        pub fn rebuild(&mut self, count: Option<u32>, seed: Option<u64>) -> Result<(), JsError> {
            self.scene
                .rebuild_gpu(count.map(|n| n as usize), seed)
                .map_err(js)
        }

        /// The scene's parameters (GPU initial conditions, or black hole
        /// settings), as a JSON array of `{key, label, min, max, step,
        /// default, value, choices}`; `choices` names the values 0, 1, … of
        /// a menu (empty for a number).
        #[wasm_bindgen(getter)]
        pub fn param_specs(&self) -> String {
            let specs: Vec<_> = self
                .scene
                .params()
                .into_iter()
                .map(|(s, v)| {
                    serde_json::json!({
                        "key": s.key, "label": s.label, "min": s.min, "max": s.max,
                        "step": s.step, "default": s.default, "value": v,
                        "choices": s.choices,
                    })
                })
                .collect();
            serde_json::Value::Array(specs).to_string()
        }

        /// Set a parameter (clamped): GPU initial conditions restart the
        /// run, black hole settings apply next frame. False if the scene
        /// has no such parameter.
        pub fn set_param_value(&mut self, key: &str, value: f64) -> bool {
            self.scene.set_param_value(key, value)
        }

        #[wasm_bindgen(getter)]
        pub fn steps_per_frame(&self) -> u32 {
            self.scene.gpu_run().map_or(0, |g| g.steps_per_frame)
        }

        #[wasm_bindgen(setter)]
        pub fn set_steps_per_frame(&mut self, steps: u32) {
            if let Some(g) = self.scene.gpu_run_mut() {
                g.steps_per_frame = steps.clamp(1, 64);
            }
        }

        /// GPU scenes: leapfrog step.
        #[wasm_bindgen(getter)]
        pub fn gpu_dt(&self) -> f64 {
            self.scene.gpu_run().map_or(0.0, |g| g.params().dt as f64)
        }

        /// GPU scenes: Plummer softening length ε.
        #[wasm_bindgen(getter)]
        pub fn softening(&self) -> f64 {
            self.scene
                .gpu_run()
                .map_or(0.0, |g| g.params().softening as f64)
        }

        /// Change a GPU scene's step and softening without restarting.
        pub fn set_gpu_params(&mut self, dt: f64, softening: f64) {
            if let Some(g) = self.scene.gpu_run_mut() {
                g.set_params(dt, softening);
            }
        }

        /// GPU scenes: the chosen force solver, `auto`, `direct` or `tree`.
        #[wasm_bindgen(getter)]
        pub fn solver(&self) -> Option<String> {
            Some(self.scene.gpu_run()?.solver_choice().id().to_string())
        }

        /// GPU scenes: the solver in use, `direct` or `tree` (what `auto`
        /// picked).
        #[wasm_bindgen(getter)]
        pub fn solver_in_use(&self) -> Option<String> {
            Some(
                match self.scene.gpu_run()?.solver() {
                    Solver::Direct => "direct",
                    Solver::Tree { .. } => "tree",
                }
                .to_string(),
            )
        }

        /// GPU scenes: the Barnes–Hut opening angle θ.
        #[wasm_bindgen(getter)]
        pub fn theta(&self) -> f64 {
            self.scene.gpu_run().map_or(0.0, |g| g.theta())
        }

        /// Choose the force solver (`auto`, `direct` or `tree`) and θ;
        /// takes effect next frame without restarting.
        pub fn set_solver(&mut self, id: &str, theta: f64) -> Result<(), JsError> {
            let choice = SolverChoice::from_id(id)
                .ok_or_else(|| JsError::new(&format!("unknown solver {id:?}")))?;
            if let Some(g) = self.scene.gpu_run_mut() {
                g.set_solver(choice, theta);
            }
            Ok(())
        }

        // ---- following ----

        /// What the camera can follow (bodies, or galaxy centers).
        pub fn follow_options(&self) -> Vec<String> {
            self.scene.follow_options()
        }

        #[wasm_bindgen(getter)]
        pub fn follow(&self) -> Option<u32> {
            self.scene.follow.map(|k| k as u32)
        }

        #[wasm_bindgen(setter)]
        pub fn set_follow(&mut self, k: Option<u32>) {
            self.scene.follow = k
                .map(|k| k as usize)
                .filter(|&k| k < self.scene.follow_options().len());
        }

        /// The followable object within `radius` canvas pixels of canvas
        /// pixel (`x`, `y`), if any.
        pub fn pick(&self, x: f32, y: f32, radius: f32) -> Option<u32> {
            let size = (self.gpu.config.width as f32, self.gpu.config.height as f32);
            self.scene
                .pick(&self.renderer, size, (x, y), radius)
                .map(|k| k as u32)
        }

        /// Point the camera back at the origin and stop following.
        pub fn recenter(&mut self) {
            self.scene.follow = None;
            self.renderer.camera.target = Default::default();
        }

        pub fn reset(&mut self) {
            self.scene.reset();
        }

        #[wasm_bindgen(getter)]
        pub fn paused(&self) -> bool {
            self.scene.paused
        }

        #[wasm_bindgen(setter)]
        pub fn set_paused(&mut self, paused: bool) {
            self.scene.paused = paused;
        }

        /// Simulation time per wall-clock second.
        #[wasm_bindgen(getter)]
        pub fn speed(&self) -> f64 {
            self.scene.speed
        }

        #[wasm_bindgen(setter)]
        pub fn set_speed(&mut self, speed: f64) {
            self.scene.speed = speed.max(0.0);
        }

        /// Switch integrator and restart. `param` is dt (or η when adaptive);
        /// omit it to use the scene's default.
        pub fn set_integrator(&mut self, id: &str, param: Option<f64>) -> Result<(), JsError> {
            self.scene.set_integrator(integrator(id)?, param);
            Ok(())
        }

        #[wasm_bindgen(getter)]
        pub fn integrator(&self) -> Option<String> {
            self.scene.simulation().map(|s| s.kind().id().to_string())
        }

        /// Current dt, or η for adaptive integrators.
        #[wasm_bindgen(getter)]
        pub fn param(&self) -> Option<f64> {
            self.scene.simulation().map(|s| s.param())
        }

        /// The scene's default dt/η for integrator `id`.
        pub fn default_param(&self, id: &str) -> Result<Option<f64>, JsError> {
            let kind = integrator(id)?;
            Ok(self.scene.few_body().map(|f| f.preset.param_for(kind)))
        }

        // ---- diagnostics ----

        /// Hierarchical triples (Kozai–Lidov): inner eccentricity.
        #[wasm_bindgen(getter)]
        pub fn watch_e(&self) -> Option<f64> {
            self.scene.watch().map(|w| w.inner_e)
        }

        /// Hierarchical triples: mutual inclination in degrees.
        #[wasm_bindgen(getter)]
        pub fn watch_inclination(&self) -> Option<f64> {
            self.scene.watch().map(|w| w.inclination_deg)
        }

        #[wasm_bindgen(getter)]
        pub fn time(&self) -> f64 {
            self.scene.time()
        }

        /// Unit of `time` ("" for N-body units).
        #[wasm_bindgen(getter)]
        pub fn time_unit(&self) -> String {
            self.scene.time_unit().to_string()
        }

        /// Apsidal precession of the watched pair, as JSON `{pair, last,
        /// mean, predicted, orbits, a, e}` with angles in arcminutes per
        /// orbit (null until measured); undefined if the scene watches none.
        #[wasm_bindgen(getter)]
        pub fn precession(&self) -> Option<String> {
            let p = self.scene.precession()?;
            let arcmin = |x: Option<f64>| x.map(|r| r.to_degrees() * 60.0);
            Some(
                serde_json::json!({
                    "pair": [p.pair.0, p.pair.1],
                    "last": arcmin(p.last),
                    "mean": arcmin(p.mean),
                    "predicted": arcmin(p.predicted),
                    "orbits": p.orbits,
                    "a": p.a,
                    "e": p.e,
                })
                .to_string(),
            )
        }

        /// GPU scenes: mass fractions of `lagrangian`.
        pub fn lagrangian_fractions() -> Vec<f64> {
            scene::LAGRANGIAN_FRACTIONS.to_vec()
        }

        /// GPU scenes: radii about the origin enclosing each of
        /// `lagrangian_fractions` of the gravitating mass, as of the latest
        /// readback (at `energy_time`).
        #[wasm_bindgen(getter)]
        pub fn lagrangian(&self) -> Option<Vec<f64>> {
            let (_, e) = self.scene.gpu_run()?.energies()?;
            Some(e.lagrangian.to_vec())
        }

        /// Few-body scenes with a main pair: its osculating [a, e].
        #[wasm_bindgen(getter)]
        pub fn pair_elements(&self) -> Option<Vec<f64>> {
            self.scene.pair_elements().map(|(a, e)| vec![a, e])
        }

        /// Black holes: the shadow seen from far away along the current
        /// inclination, as JSON `{width, height, shift, diameter}` in M,
        /// `angle` (angular radius at the observer's distance, degrees; exact
        /// for a = 0) and `sgr_a`, `m87` (diameter in µas if the hole were
        /// Sgr A* or M87*).
        #[wasm_bindgen(getter)]
        pub fn shadow(&self) -> Option<String> {
            let b = self.scene.black_hole()?;
            let p = self.scene.params();
            let get = |k: &str| p.iter().find(|(s, _)| s.key == k).map(|x| x.1);
            let (inc, r) = (get("inclination")?, get("distance")?);
            let s = sim_core::kerr::shadow_size(b.kerr().a, inc.to_radians());
            let d = s.diameter();
            let angle = (0.5 * d * (1.0 - 2.0 / r).max(0.0).sqrt() / r)
                .min(1.0)
                .asin()
                .to_degrees();
            Some(
                serde_json::json!({
                    "width": s.width, "height": s.height, "shift": s.shift,
                    "diameter": d, "angle": angle,
                    "sgr_a": d * gravitational_angle_uas(SGR_A),
                    "m87": d * gravitational_angle_uas(M87),
                })
                .to_string(),
            )
        }

        /// Black hole mergers so far (few-body scenes with radiation reaction).
        #[wasm_bindgen(getter)]
        pub fn merges(&self) -> u32 {
            self.scene.merges() as u32
        }

        /// Distance between a GPU scene's two black holes, if it has two.
        #[wasm_bindgen(getter)]
        pub fn black_hole_separation(&self) -> Option<f64> {
            self.scene.black_hole_separation()
        }

        /// |ΔE/E₀| since the start of the run. GPU scenes measure it
        /// asynchronously: undefined until the first readback.
        #[wasm_bindgen(getter)]
        pub fn energy_error(&self) -> Option<f64> {
            self.scene.energy_error()
        }

        /// Simulation time at which `energy_error` was measured.
        #[wasm_bindgen(getter)]
        pub fn energy_time(&self) -> Option<f64> {
            match self.scene.gpu_run() {
                Some(g) => g.energies().map(|(_, e)| e.time),
                None => Some(self.scene.time()),
            }
        }

        /// GPU scenes: virial ratio 2K/|W| from the latest readback.
        #[wasm_bindgen(getter)]
        pub fn virial_ratio(&self) -> Option<f64> {
            let (_, e) = self.scene.gpu_run()?.energies()?;
            Some(e.virial_ratio())
        }

        /// |ΔL| relative to the initial angular momentum scale.
        #[wasm_bindgen(getter)]
        pub fn angular_momentum_error(&self) -> f64 {
            self.scene
                .simulation()
                .map_or(0.0, |s| s.drift().angular_momentum)
        }

        /// Integrator steps taken since the start of the run.
        #[wasm_bindgen(getter)]
        pub fn total_steps(&self) -> f64 {
            self.scene.total_steps() as f64
        }

        #[wasm_bindgen(getter)]
        pub fn steps_last_frame(&self) -> u32 {
            self.scene.last_frame.steps as u32
        }

        /// The per-frame step cap was hit, so playback is slower than `speed`.
        #[wasm_bindgen(getter)]
        pub fn capped(&self) -> bool {
            self.scene.last_frame.capped
        }

        /// Size of the most recent step.
        #[wasm_bindgen(getter)]
        pub fn last_dt(&self) -> f64 {
            self.scene.simulation().map_or(0.0, |s| s.last_dt())
        }

        /// Bodies that attract (all of them, except in restricted encounters).
        #[wasm_bindgen(getter)]
        pub fn sources(&self) -> u32 {
            match self.scene.gpu_run() {
                Some(g) => g.sources() as u32,
                None => self.scene.body_count() as u32,
            }
        }

        #[wasm_bindgen(getter)]
        pub fn count(&self) -> u32 {
            self.scene.body_count() as u32
        }

        /// GPU time of rendering (scene, bloom, composite) in milliseconds,
        /// when the browser exposes timestamp queries.
        #[wasm_bindgen(getter)]
        pub fn gpu_time_ms(&self) -> Option<f64> {
            self.renderer.gpu_time_ms()
        }

        /// GPU time of the frame's simulation compute pass, GPU scenes only.
        #[wasm_bindgen(getter)]
        pub fn sim_time_ms(&self) -> Option<f64> {
            self.renderer.sim_time_ms()
        }

        #[wasm_bindgen(getter)]
        pub fn adapter(&self) -> String {
            self.gpu.adapter_label()
        }
    }
}
