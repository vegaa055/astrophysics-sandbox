// A ray-traced image (see image.wgsl) plus an environment cube map seen
// through the lens: each pixel holds where its rays escaped to,
// (Σ direction, 4096 · escaped samples + Σ mip level), in the black hole's
// frame; `rot` turns those directions into the cube map's (world) frame.

struct Image {
    size: vec2<u32>,
    viewport: vec2<f32>,
    gain: f32,
    max_lod: f32,
    _pad0: f32,
    _pad1: f32,
    rot0: vec4<f32>,
    rot1: vec4<f32>,
    rot2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> img: Image;
@group(0) @binding(1) var<storage, read> pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dirs: array<vec4<f32>>;
@group(0) @binding(3) var env: texture_cube<f32>;
@group(0) @binding(4) var env_sampler: sampler;

const ENV_COUNT: f32 = 4096.0;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(img.size);
    let p = vec2<u32>(clamp(pos.xy * size / img.viewport, vec2<f32>(0.0), size - 1.0));
    let i = p.y * img.size.x + p.x;
    let v = pixels[i];
    let count = max(v.a, 1e-6);
    var col = v.rgb / count;
    let d = dirs[i];
    let n = floor(d.w / ENV_COUNT);
    if n > 0.0 && dot(d.xyz, d.xyz) > 0.0 {
        let lod = min((d.w - ENV_COUNT * n) / n, img.max_lod);
        let rot = mat3x3<f32>(img.rot0.xyz, img.rot1.xyz, img.rot2.xyz);
        let w = rot * normalize(d.xyz);
        col += img.gain * min(n / count, 1.0) * textureSampleLevel(env, env_sampler, w, lod).rgb;
    }
    return vec4<f32>(col, 1.0);
}
