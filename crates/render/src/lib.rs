//! WebGPU rendering shared by the browser (`web`) and desktop (`native`) builds.

mod camera;
mod gpu;
mod renderer;
mod timer;

pub use camera::OrbitCamera;
pub use gpu::Gpu;
pub use renderer::{PointVertex, Renderer, auto_brightness};
pub use wgpu;
