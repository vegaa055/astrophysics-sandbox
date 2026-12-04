// Physically based bloom (Jimenez, "Next Generation Post Processing in Call
// of Duty: Advanced Warfare", SIGGRAPH 2014): a 13-tap downsample chain,
// then a 3×3 tent upsample added back up the chain.

struct BloomParams {
    // 1 / size of the texture being sampled.
    texel: vec2<f32>,
    // 1 on the first downsample: weight groups by 1 / (1 + luma) (Karis
    // average) so single bright pixels don't flicker as they move.
    karis: u32,
    // Upsample filter radius in source texels.
    radius: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> bp: BloomParams;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VOut;
    o.pos = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(xy.x, 1.0 - xy.y);
    return o;
}

fn tap(uv: vec2<f32>, dx: f32, dy: f32) -> vec3<f32> {
    return textureSampleLevel(src, samp, uv + vec2<f32>(dx, dy) * bp.texel, 0.0).rgb;
}

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

@fragment
fn fs_down(in: VOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let a = tap(uv, -2.0, -2.0);
    let b = tap(uv, 0.0, -2.0);
    let c = tap(uv, 2.0, -2.0);
    let d = tap(uv, -2.0, 0.0);
    let e = tap(uv, 0.0, 0.0);
    let f = tap(uv, 2.0, 0.0);
    let g = tap(uv, -2.0, 2.0);
    let h = tap(uv, 0.0, 2.0);
    let i = tap(uv, 2.0, 2.0);
    let j = tap(uv, -1.0, -1.0);
    let k = tap(uv, 1.0, -1.0);
    let l = tap(uv, -1.0, 1.0);
    let m = tap(uv, 1.0, 1.0);

    if (bp.karis == 1u) {
        let g0 = (j + k + l + m) * 0.25;
        let g1 = (a + b + d + e) * 0.25;
        let g2 = (b + c + e + f) * 0.25;
        let g3 = (d + e + g + h) * 0.25;
        let g4 = (e + f + h + i) * 0.25;
        let w0 = 0.5 * karis_weight(g0);
        let w1 = 0.125 * karis_weight(g1);
        let w2 = 0.125 * karis_weight(g2);
        let w3 = 0.125 * karis_weight(g3);
        let w4 = 0.125 * karis_weight(g4);
        let sum = g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4;
        return vec4<f32>(sum / (w0 + w1 + w2 + w3 + w4), 1.0);
    }
    let col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    return vec4<f32>(col, 1.0);
}

@fragment
fn fs_up(in: VOut) -> @location(0) vec4<f32> {
    let r = bp.radius;
    let uv = in.uv;
    var col = tap(uv, 0.0, 0.0) * 4.0;
    col += (tap(uv, -r, 0.0) + tap(uv, r, 0.0) + tap(uv, 0.0, -r) + tap(uv, 0.0, r)) * 2.0;
    col += tap(uv, -r, -r) + tap(uv, r, -r) + tap(uv, -r, r) + tap(uv, r, r);
    return vec4<f32>(col / 16.0, 1.0);
}
