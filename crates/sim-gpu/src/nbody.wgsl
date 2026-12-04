// Direct-summation N-body on the GPU, f32, Plummer-softened.
//
//   pos[i] = (x, y, z, mass)
//   vel[i] = (vx, vy, vz, tag)        tag: free per-particle value (colour/population)
//   acc[i] = (ax, ay, az, potential)
//
// One leapfrog (kick–drift–kick) step is three dispatches:
//   kick_drift → forces → kick
// Dispatches within a compute pass are ordered, so no explicit barriers are needed.
//
// Only the first `n_src` bodies attract: the rest are massless test particles
// (restricted N-body), so forces cost O(n · n_src).

struct Params {
    n: u32,
    dt: f32,
    eps2: f32,
    g: f32,
    n_src: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;
// Per-workgroup partial sums: [2k] = (K, W, M, 0), [2k + 1] = (px, py, pz, 0)
@group(0) @binding(4) var<storage, read_write> partials: array<vec4<f32>>;
// Final sums, same layout as one pair of partials.
@group(0) @binding(5) var<storage, read_write> sums: array<vec4<f32>>;

const WG: u32 = 256u;

@compute @workgroup_size(WG)
fn kick_drift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) {
        return;
    }
    var v = vel[i];
    let half = 0.5 * params.dt;
    v = vec4<f32>(v.xyz + half * acc[i].xyz, v.w);
    vel[i] = v;
    let p = pos[i];
    pos[i] = vec4<f32>(p.xyz + params.dt * v.xyz, p.w);
}

@compute @workgroup_size(WG)
fn kick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) {
        return;
    }
    let v = vel[i];
    vel[i] = vec4<f32>(v.xyz + 0.5 * params.dt * acc[i].xyz, v.w);
}

// Tiled all-pairs forces (Nyland, Harris & Prins, GPU Gems 3 ch. 31): each
// workgroup stages WG bodies at a time in shared memory and every thread
// accumulates their pull on its own body.
var<workgroup> tile: array<vec4<f32>, WG>;

@compute @workgroup_size(WG)
fn forces(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = params.n;
    let i = gid.x;
    let in_range = i < n;
    let pi = pos[min(i, n - 1u)];

    var a = vec3<f32>(0.0);
    var phi = 0.0;
    let n_src = params.n_src;
    let tiles = (n_src + WG - 1u) / WG;
    for (var t = 0u; t < tiles; t++) {
        let j = t * WG + lid.x;
        // Padding bodies have zero mass and contribute nothing.
        var pj = vec4<f32>(0.0);
        if (j < n_src) {
            pj = pos[j];
        }
        tile[lid.x] = pj;
        workgroupBarrier();
        // The last tile may be partly full: a restricted encounter has just
        // two sources, so don't scan 254 empty slots. Uniform across the
        // workgroup, so no divergence.
        let len = min(WG, n_src - t * WG);
        for (var k = 0u; k < len; k++) {
            let q = tile[k];
            let d = q.xyz - pi.xyz;
            let inv_r = inverseSqrt(dot(d, d) + params.eps2);
            let m_inv_r = q.w * inv_r;
            a += (m_inv_r * inv_r * inv_r) * d; // self term: d = 0
            phi -= m_inv_r;
        }
        workgroupBarrier();
    }
    if (in_range) {
        // Remove the self-interaction −m_i/ε from the potential (zero for
        // massless bodies, which are never sources).
        phi += pi.w * inverseSqrt(params.eps2);
        acc[i] = vec4<f32>(params.g * a, params.g * phi);
    }
}

// ---- diagnostics: two-level tree reduction ----

var<workgroup> red_a: array<vec4<f32>, WG>;
var<workgroup> red_b: array<vec4<f32>, WG>;

fn tree_reduce(lid: u32) {
    for (var stride = WG / 2u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if (lid < stride) {
            red_a[lid] += red_a[lid + stride];
            red_b[lid] += red_b[lid + stride];
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(WG)
fn reduce_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let i = gid.x;
    var e = vec4<f32>(0.0);
    var p = vec4<f32>(0.0);
    if (i < params.n) {
        let m = pos[i].w;
        let v = vel[i].xyz;
        // K = Σ ½ m v², W = ½ Σ m φ (each pair counted twice in Σ m φ).
        e = vec4<f32>(0.5 * m * dot(v, v), 0.5 * m * acc[i].w, m, 0.0);
        p = vec4<f32>(m * v, 0.0);
    }
    red_a[lid.x] = e;
    red_b[lid.x] = p;
    tree_reduce(lid.x);
    if (lid.x == 0u) {
        partials[2u * wid.x] = red_a[0];
        partials[2u * wid.x + 1u] = red_b[0];
    }
}

@compute @workgroup_size(WG)
fn reduce_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    let groups = (params.n + WG - 1u) / WG;
    var e = vec4<f32>(0.0);
    var p = vec4<f32>(0.0);
    for (var k = lid.x; k < groups; k += WG) {
        e += partials[2u * k];
        p += partials[2u * k + 1u];
    }
    red_a[lid.x] = e;
    red_b[lid.x] = p;
    tree_reduce(lid.x);
    if (lid.x == 0u) {
        sums[0] = red_a[0];
        sums[1] = red_b[0];
    }
}
