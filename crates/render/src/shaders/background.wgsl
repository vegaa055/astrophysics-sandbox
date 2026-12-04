// Full-screen triangle with a faint radial gradient behind the particles.

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> Out {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Out;
    o.pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let d = length(in.uv - vec2<f32>(0.5, 0.5));
    let c = mix(vec3<f32>(0.010, 0.012, 0.022), vec3<f32>(0.0015, 0.0015, 0.003), smoothstep(0.0, 0.8, d));
    return vec4<f32>(c, 1.0);
}
