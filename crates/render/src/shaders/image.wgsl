// Full-screen copy of a ray-traced HDR image (rgb sum, sample count per
// pixel, row-major from the top left) into the HDR target.

struct Image {
    size: vec2<u32>,
    viewport: vec2<f32>,
}

@group(0) @binding(0) var<uniform> img: Image;
@group(0) @binding(1) var<storage, read> pixels: array<vec4<f32>>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(img.size);
    let p = vec2<u32>(clamp(pos.xy * size / img.viewport, vec2<f32>(0.0), size - 1.0));
    let v = pixels[p.y * img.size.x + p.x];
    return vec4<f32>(v.rgb / max(v.a, 1e-6), 1.0);
}
