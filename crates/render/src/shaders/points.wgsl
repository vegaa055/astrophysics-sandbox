// Instanced point sprites read straight from a storage buffer.
// Each particle is a camera-facing quad of constant pixel size with a
// Gaussian halo and a sharper core, blended additively.

struct Camera {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    point_size_px: f32,
    brightness: f32,
    trail_len: u32,
    trail_brightness: f32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
// xyz = position, w = colour parameter in [0, 1]
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) color: vec3<f32>,
}

const CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
);

// Warm (t = 0) to blue-white (t = 1).
fn palette(t: f32) -> vec3<f32> {
    let warm = vec3<f32>(1.0, 0.55, 0.25);
    let hot = vec3<f32>(0.55, 0.7, 1.0);
    return mix(warm, hot, clamp(t, 0.0, 1.0));
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
    let p = points[ii];
    let corner = CORNERS[vi];
    var clip = camera.view_proj * vec4<f32>(p.xyz, 1.0);
    // Offset in NDC, scaled by w so the sprite keeps a fixed size in pixels.
    clip += vec4<f32>(corner * camera.point_size_px / camera.viewport * clip.w, 0.0, 0.0);

    var o: Out;
    o.pos = clip;
    o.corner = corner;
    o.color = palette(p.w) * camera.brightness;
    return o;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let r2 = dot(in.corner, in.corner);
    if (r2 > 1.0) {
        discard;
    }
    let a = exp(-5.0 * r2) + 0.8 * exp(-40.0 * r2);
    return vec4<f32>(in.color * a, a);
}
