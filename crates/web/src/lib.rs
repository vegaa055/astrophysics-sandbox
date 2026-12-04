//! Browser entry point: wasm-bindgen glue between the TypeScript shell and
//! the shared `render` crate. Everything is wasm-only; natively this crate
//! compiles to an empty library so `cargo test --workspace` still works.

#[cfg(target_arch = "wasm32")]
mod app {
    use render::{Gpu, PointVertex, Renderer, wgpu};
    use wasm_bindgen::prelude::*;
    use web_sys::HtmlCanvasElement;

    /// Speed (N-body units) that maps to the hottest particle colour.
    const SPEED_SCALE: f64 = 1.2;

    #[wasm_bindgen(start)]
    pub fn start() {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
    }

    #[wasm_bindgen]
    pub struct App {
        gpu: Gpu,
        renderer: Renderer,
    }

    #[wasm_bindgen]
    impl App {
        /// Create the WebGPU device on `canvas` and upload a Plummer sphere of `count` stars.
        pub async fn create(
            canvas: HtmlCanvasElement,
            count: u32,
            seed: u64,
        ) -> Result<App, JsError> {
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

            let renderer = Renderer::new(&gpu, &plummer_points(count, seed));
            log::info!(
                "WebGPU ready on {} ({} points, timestamp queries: {})",
                gpu.adapter_label(),
                renderer.point_count(),
                renderer.has_gpu_timer()
            );
            Ok(App { gpu, renderer })
        }

        /// Draw one frame; `dt` is the time since the previous frame in seconds.
        pub fn frame(&mut self, dt: f32) {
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

        /// Replace the particle set with a new Plummer sphere.
        pub fn set_count(&mut self, count: u32, seed: u64) {
            self.renderer
                .set_points(&self.gpu, &plummer_points(count, seed));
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

    fn plummer_points(count: u32, seed: u64) -> Vec<PointVertex> {
        let p = sim_core::ic::plummer_sphere(count as usize, seed);
        PointVertex::from_particles(&p.pos, &p.vel, SPEED_SCALE)
    }
}
