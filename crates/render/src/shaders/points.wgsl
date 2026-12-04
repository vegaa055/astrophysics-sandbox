// Instanced point sprites from a CPU-filled storage buffer of
// (x, y, z, colour parameter). Prepended with common.wgsl.

@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SpriteOut {
    let p = points[ii];
    return sprite(p.xyz, vi, palette(p.w) * camera.brightness);
}

@fragment
fn fs_main(in: SpriteOut) -> @location(0) vec4<f32> {
    return sprite_fragment(in);
}
