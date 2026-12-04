//! WebGPU rendering shared by the browser (`web`) and desktop (`native`) builds.

mod camera;
mod gpu;
mod post;
mod renderer;
mod timer;

pub use camera::OrbitCamera;
pub use gpu::Gpu;
pub use post::{PostSettings, ToneMap};
pub use renderer::{
    ColorMode, ImageSource, ParticleSource, PointVertex, Renderer, auto_brightness,
};
pub use wgpu;
