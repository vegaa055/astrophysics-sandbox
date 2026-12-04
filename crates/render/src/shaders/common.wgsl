// Shared by the scene shaders (points, particles, trails). Must match
// `CameraUniform` in renderer.rs.

struct Camera {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    point_size_px: f32,
    brightness: f32,
    trail_len: u32,
    trail_brightness: f32,
    // Particles: speed that maps to the hottest colour.
    speed_scale: f32,
    // Particles: 0 = colour by tag (vel.w), 1 = colour by speed.
    color_mode: u32,
    // Particles with a negative tag are dark matter, drawn this much dimmer
    // in a neutral violet (0 hides them).
    dark_brightness: f32,
    // 0 = orange–blue, 1 = viridis.
    palette: u32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> camera: Camera;

// The colour for t in [0, 1] in the chosen colour map.
fn palette(t: f32) -> vec3<f32> {
    if (camera.palette == 1u) {
        return viridis(0.2 + 0.8 * clamp(t, 0.0, 1.0));
    }
    return orange_blue(t);
}

// Viridis, as a degree-6 polynomial fit (in sRGB), converted to linear.
fn viridis(t: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.2777273272234177, 0.005407344544966578, 0.3340998053353061);
    let c1 = vec3<f32>(0.1050930431085774, 1.404613529898575, 1.384590162594685);
    let c2 = vec3<f32>(-0.3308618287255563, 0.214847559468213, 0.09509516302823659);
    let c3 = vec3<f32>(-4.634230498983486, -5.799100973351585, -19.33244095627987);
    let c4 = vec3<f32>(6.228269936347081, 14.17993336680509, 56.69055260068105);
    let c5 = vec3<f32>(4.776384997670288, -13.74514537774601, -65.35303263337234);
    let c6 = vec3<f32>(-5.435455855934631, 4.645852612178535, 26.3124352495832);
    let srgb = c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
    return pow(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

// Orange (t = 0) through warm white (t = 0.5) to blue (t = 1), saturated
// enough to survive additive blending and tone mapping.
fn orange_blue(t: f32) -> vec3<f32> {
    let warm = vec3<f32>(1.0, 0.42, 0.1);
    let mid = vec3<f32>(0.95, 0.85, 0.7);
    let hot = vec3<f32>(0.3, 0.5, 1.0);
    let s = clamp(t, 0.0, 1.0);
    return select(mix(mid, hot, 2.0 * s - 1.0), mix(warm, mid, 2.0 * s), s < 0.5);
}

const CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
);

struct SpriteOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) color: vec3<f32>,
}

// A camera-facing quad of constant pixel size around world point `p`.
fn sprite(p: vec3<f32>, vi: u32, color: vec3<f32>) -> SpriteOut {
    return sprite_sized(p, vi, color, camera.point_size_px);
}

fn sprite_sized(p: vec3<f32>, vi: u32, color: vec3<f32>, size_px: f32) -> SpriteOut {
    let corner = CORNERS[vi];
    var clip = camera.view_proj * vec4<f32>(p, 1.0);
    // Offset in NDC, scaled by w so the sprite keeps a fixed size in pixels.
    clip += vec4<f32>(corner * size_px / camera.viewport * clip.w, 0.0, 0.0);
    var o: SpriteOut;
    o.pos = clip;
    o.corner = corner;
    o.color = color;
    return o;
}

// Gaussian halo plus a sharper core.
fn sprite_fragment(in: SpriteOut) -> vec4<f32> {
    let r2 = dot(in.corner, in.corner);
    if (r2 > 1.0) {
        discard;
    }
    let a = exp(-5.0 * r2) + 0.8 * exp(-40.0 * r2);
    return vec4<f32>(in.color * a, a);
}
