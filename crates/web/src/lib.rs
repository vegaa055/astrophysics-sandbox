//! Browser entry point: wasm-bindgen glue between the TypeScript shell and
//! the shared `scene` and `render` crates. Everything is wasm-only; natively
//! this crate compiles to an empty library so `cargo test --workspace` works.

#[cfg(target_arch = "wasm32")]
mod app {
    use render::{Gpu, Renderer, wgpu};
    use scene::Scene;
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

    #[wasm_bindgen]
    pub struct App {
        gpu: Gpu,
        renderer: Renderer,
        scene: Scene,
    }

    #[wasm_bindgen]
    impl App {
        /// Create the WebGPU device on `canvas` and load scene `scene_id`.
        /// `count` and `seed` apply to the static cluster scene.
        pub async fn create(
            canvas: HtmlCanvasElement,
            scene_id: String,
            count: u32,
            seed: u64,
        ) -> Result<App, JsError> {
            let scene = load(&scene_id, count, seed)?;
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
            self.scene.update(dt as f64);
            self.scene.sync(&mut self.renderer, &self.gpu);
            self.renderer.frame(&mut self.gpu, dt);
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

        // ---- scene control ----

        pub fn load_scene(&mut self, id: &str, count: u32, seed: u64) -> Result<(), JsError> {
            self.scene = load(id, count, seed)?;
            self.scene.configure_view(&mut self.renderer);
            Ok(())
        }

        #[wasm_bindgen(getter)]
        pub fn scene_id(&self) -> String {
            self.scene.id().to_string()
        }

        #[wasm_bindgen(getter)]
        pub fn description(&self) -> String {
            self.scene.description().to_string()
        }

        /// True for few-body simulations, false for the static cluster.
        #[wasm_bindgen(getter)]
        pub fn is_simulation(&self) -> bool {
            self.scene.simulation().is_some()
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

        #[wasm_bindgen(getter)]
        pub fn time(&self) -> f64 {
            self.scene.simulation().map_or(0.0, |s| s.system.time)
        }

        /// |ΔE/E₀| since the start of the run.
        #[wasm_bindgen(getter)]
        pub fn energy_error(&self) -> f64 {
            self.scene.simulation().map_or(0.0, |s| s.drift().energy)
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
            self.scene.simulation().map_or(0.0, |s| s.steps() as f64)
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

        #[wasm_bindgen(getter)]
        pub fn count(&self) -> u32 {
            self.renderer.point_count()
        }

        /// GPU time of the main pass in milliseconds, when the browser exposes timestamp queries.
        #[wasm_bindgen(getter)]
        pub fn gpu_time_ms(&self) -> Option<f64> {
            self.renderer.gpu_time_ms()
        }

        #[wasm_bindgen(getter)]
        pub fn adapter(&self) -> String {
            self.gpu.adapter_label()
        }
    }
}
