// Instanced point sprites read straight from a GPU simulation's buffers:
// pos = (x, y, z, mass), vel = (vx, vy, vz, tag). Prepended with common.wgsl.

@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SpriteOut {
    let v = vel[ii];
    var t = v.w;
    if (camera.color_mode == 1u) {
        t = length(v.xyz) / camera.speed_scale;
    }
    return sprite(pos[ii].xyz, vi, palette(t) * camera.brightness);
}

@fragment
fn fs_main(in: SpriteOut) -> @location(0) vec4<f32> {
    return sprite_fragment(in);
}
