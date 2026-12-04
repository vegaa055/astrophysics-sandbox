// Instanced point sprites read straight from a GPU simulation's buffers:
// pos = (x, y, z, mass), vel = (vx, vy, vz, tag). Prepended with common.wgsl.
// Tags in [0, 1] pick a palette colour; negative tags mark dark matter.

@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SpriteOut {
    let v = vel[ii];
    if (v.w < 0.0) {
        if (camera.dark_brightness <= 0.0) {
            // Hidden: a degenerate quad outside the clip volume.
            var o: SpriteOut;
            o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            return o;
        }
        let dark = vec3<f32>(0.45, 0.4, 0.75) * camera.brightness * camera.dark_brightness;
        return sprite(pos[ii].xyz, vi, dark);
    }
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
