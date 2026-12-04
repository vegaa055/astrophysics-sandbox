//! WebGPU rendering shared by the browser (`web`) and desktop (`native`) builds.

mod camera;
mod env;
mod gpu;
mod post;
mod renderer;
mod timer;

pub use camera::OrbitCamera;
pub use env::EnvironmentMap;
pub use gpu::Gpu;
pub use post::{PostSettings, ToneMap};
pub use renderer::{
    ColorMode, EnvironmentSource, ImageSource, Palette, ParticleSource, PointVertex, Renderer,
    auto_brightness,
};
pub use wgpu;
