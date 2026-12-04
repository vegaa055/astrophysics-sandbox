// Orbit trails as line segments between consecutive samples. The storage
// buffer holds `trail_len` samples per body, oldest first; segment k of a
// body joins samples k and k + 1 and fades with age. Prepended with common.wgsl.

@group(0) @binding(1) var<storage, read> samples: array<vec4<f32>>;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let segments = camera.trail_len - 1u;
    let seg = vi / 2u;
    let body = seg / segments;
    let k = seg % segments + (vi & 1u);
    let s = samples[body * camera.trail_len + k];

    let age = f32(k) / f32(segments); // 0 = oldest, 1 = newest
    var o: Out;
    o.pos = camera.view_proj * vec4<f32>(s.xyz, 1.0);
    o.color = palette(s.w) * (age * age) * camera.trail_brightness;
    return o;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
