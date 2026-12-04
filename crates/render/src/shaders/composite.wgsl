// Combine the HDR scene with bloom, apply exposure and a tone map, and
// write linear colour to the (sRGB-encoding) swapchain view.

struct PostParams {
    exposure: f32,
    bloom: f32,
    // 0 = AgX, 1 = ACES (fitted), 2 = none (clamp)
    tonemap: u32,
    bloom_levels: f32,
}

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var bloom: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> post: PostParams;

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

// AgX (Troy Sobotka), via Benjamin Wrensch's minimal polynomial fit.
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(c: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = inset * c;
    v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_contrast(v);
    // "Punchy" look: the base AgX transform greys out the moderately
    // saturated star colours; restore some contrast and saturation.
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    let punched = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.35));
    v = luma + 1.4 * (punched - luma);
    v = outset * v;
    // AgX output is display-encoded; linearize for the sRGB render target.
    return pow(max(v, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// Narkowicz's fit of the ACES filmic curve.
fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let scene = textureSampleLevel(hdr, samp, in.uv, 0.0).rgb;
    let glow = textureSampleLevel(bloom, samp, in.uv, 0.0).rgb;
    let c = (scene + glow * (post.bloom / post.bloom_levels)) * post.exposure;
    var out: vec3<f32>;
    switch post.tonemap {
        case 0u: { out = agx(c); }
        case 1u: { out = aces(c); }
        default: { out = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)); }
    }
    return vec4<f32>(out, 1.0);
}
