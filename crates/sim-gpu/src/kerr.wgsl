// Kerr black hole ray tracer: one null geodesic per pixel (or per block of
// pixels while the view is moving), traced backwards from a ZAMO camera in
// Boyer–Lindquist coordinates with an adaptive Dormand–Prince 5(4)
// integrator. Mirrors `sim_core::kerr::Kerr::trace` (see that module for
// the equations); M = 1, the photon's energy at infinity E = 1, Mino time.
//
// Output: linear HDR colour accumulated per pixel (rgb sum, sample count),
// and optionally a per-pixel hit record for validation against the CPU.
//
// With an environment (env != 0) each pixel also accumulates where its rays
// escaped to, so the renderer can look a live environment map up through
// the lens every frame: dirs = (Σ escape direction, ENV_COUNT · escaped
// samples + Σ mip level). The mip level comes from the pixel's footprint
// on the sky against the cube map's texel size.
//
// lens = 1 replaces the geodesics with the weak-field point lens: a
// straight ray from the camera with impact parameter b = r sin θ is bent by
// α = (2M/b)(1 + cos θ) towards the hole (4M/b for a distant observer), and
// captured if b < √27 M. It is exact far from the hole and wrong near the
// photon ring, which is the point of comparing it with the geodesics.

struct Params {
    a: f32,
    r_obs: f32,
    theta_obs: f32,
    phi_obs: f32,
    // Screen: tan(fov_y / 2), width / height, size in pixels.
    tan_half: f32,
    aspect: f32,
    width: u32,
    height: u32,
    // Disk between r_in and r_out when `disk` != 0.
    r_in: f32,
    r_out: f32,
    r_escape: f32,
    rtol: f32,
    disk: u32,
    // 0 stars, 1 grid, 2 black.
    sky: u32,
    max_steps: u32,
    // Pixels per side of the block one ray covers.
    stride: u32,
    // 0 overwrite, 1 add to the accumulated sum.
    accumulate: u32,
    // Sample index: 0 traces pixel centres, later samples jitter.
    sample: u32,
    t_peak: f32,
    disk_gain: f32,
    sky_gain: f32,
    atol: f32,
    debug: u32,
    initial_step: f32,
    // Horizon radius plus the stopping margin.
    r_stop: f32,
    // Angular size of a pixel, for star sizes.
    pixel_angle: f32,
    // Record escape directions for an environment map.
    env: u32,
    // 0 geodesics, 1 weak-field thin lens.
    lens: u32,
    // Angular size of a texel at the centre of a cube face (2 / face size).
    env_texel: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> accum: array<vec4<f32>>;
// [0, T_PROFILE): disk temperature T/T_peak against
// u = (√r − √r_in)/(√r_out − √r_in); then COLORS blackbody colours (unit
// luminance) over log₂ T from LOG_T0 to LOG_T1.
@group(0) @binding(2) var<storage, read> lut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hits: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dirs: array<vec4<f32>>;

// Escaped samples are counted in steps of ENV_COUNT in dirs.w, below which
// the sum of mip levels (at most 64 samples × 16 levels) fits.
const ENV_COUNT: f32 = 4096.0;

const T_PROFILE: u32 = 512u;
const COLORS: u32 = 256u;
const LOG_T0: f32 = 9.0;
const LOG_T1: f32 = 17.0;

const HIT_HORIZON: f32 = 0.0;
const HIT_ESCAPE: f32 = 1.0;
const HIT_DISK: f32 = 2.0;
const HIT_STUCK: f32 = 3.0;

// State: v = (r, θ, p_r, p_θ), plus φ.
struct Y {
    v: vec4<f32>,
    phi: f32,
}

// Angular momentum L of the ray being traced.
var<private> L: f32;

fn clamp_sin(s: f32) -> f32 {
    if abs(s) < 1e-6 {
        return select(-1e-6, 1e-6, s >= 0.0);
    }
    return s;
}

fn rhs(y: Y) -> Y {
    let a = P.a;
    let r = y.v.x;
    let c = cos(y.v.y);
    let s = clamp_sin(sin(y.v.y));
    let s2 = s * s;
    let delta = r * r - 2.0 * r + a * a;
    let p = r * r + a * a - a * L;
    let pr = y.v.z;
    var d: Y;
    d.v = vec4<f32>(
        delta * pr,
        y.v.w,
        -(r - 1.0) * pr * pr + 2.0 * r * p / delta - (r - 1.0) * p * p / (delta * delta),
        c * (L * L / (s2 * s) - a * a * s),
    );
    d.phi = L / s2 - a + a * p / delta;
    return d;
}

fn at(y: Y, h: f32, d: Y) -> Y {
    return Y(y.v + h * d.v, y.phi + h * d.phi);
}

struct Step {
    y1: Y,
    k7: Y,
    err: Y,
}

fn dopri(y: Y, k1: Y, h: f32) -> Step {
    let k2 = rhs(at(y, h, Y(0.2 * k1.v, 0.2 * k1.phi)));
    let k3 = rhs(at(y, h, Y(
        (3.0 / 40.0) * k1.v + (9.0 / 40.0) * k2.v,
        (3.0 / 40.0) * k1.phi + (9.0 / 40.0) * k2.phi,
    )));
    let k4 = rhs(at(y, h, Y(
        (44.0 / 45.0) * k1.v - (56.0 / 15.0) * k2.v + (32.0 / 9.0) * k3.v,
        (44.0 / 45.0) * k1.phi - (56.0 / 15.0) * k2.phi + (32.0 / 9.0) * k3.phi,
    )));
    let k5 = rhs(at(y, h, Y(
        (19372.0 / 6561.0) * k1.v - (25360.0 / 2187.0) * k2.v + (64448.0 / 6561.0) * k3.v
            - (212.0 / 729.0) * k4.v,
        (19372.0 / 6561.0) * k1.phi - (25360.0 / 2187.0) * k2.phi + (64448.0 / 6561.0) * k3.phi
            - (212.0 / 729.0) * k4.phi,
    )));
    let k6 = rhs(at(y, h, Y(
        (9017.0 / 3168.0) * k1.v - (355.0 / 33.0) * k2.v + (46732.0 / 5247.0) * k3.v
            + (49.0 / 176.0) * k4.v - (5103.0 / 18656.0) * k5.v,
        (9017.0 / 3168.0) * k1.phi - (355.0 / 33.0) * k2.phi + (46732.0 / 5247.0) * k3.phi
            + (49.0 / 176.0) * k4.phi - (5103.0 / 18656.0) * k5.phi,
    )));
    var s: Step;
    s.y1 = at(y, h, Y(
        (35.0 / 384.0) * k1.v + (500.0 / 1113.0) * k3.v + (125.0 / 192.0) * k4.v
            - (2187.0 / 6784.0) * k5.v + (11.0 / 84.0) * k6.v,
        (35.0 / 384.0) * k1.phi + (500.0 / 1113.0) * k3.phi + (125.0 / 192.0) * k4.phi
            - (2187.0 / 6784.0) * k5.phi + (11.0 / 84.0) * k6.phi,
    ));
    s.k7 = rhs(s.y1);
    s.err = Y(
        h * ((71.0 / 57600.0) * k1.v - (71.0 / 16695.0) * k3.v + (71.0 / 1920.0) * k4.v
            - (17253.0 / 339200.0) * k5.v + (22.0 / 525.0) * k6.v - (1.0 / 40.0) * s.k7.v),
        h * ((71.0 / 57600.0) * k1.phi - (71.0 / 16695.0) * k3.phi + (71.0 / 1920.0) * k4.phi
            - (17253.0 / 339200.0) * k5.phi + (22.0 / 525.0) * k6.phi - (1.0 / 40.0) * s.k7.phi),
    );
    return s;
}

// Largest error relative to the tolerance (≤ 1 accepts the step).
fn error_scale(y0: Y, y1: Y, e: Y) -> f32 {
    let tol = P.atol + P.rtol * max(abs(y0.v), abs(y1.v));
    let tphi = P.atol + P.rtol * max(abs(y0.phi), abs(y1.phi));
    let q = abs(e.v) / tol;
    return max(max(max(q.x, q.y), max(q.z, q.w)), abs(e.phi) / tphi);
}

struct Hit {
    kind: f32,
    // Disk: (r, g, φ); escape: direction the light came from.
    data: vec3<f32>,
}

// What a crossing search finds the zero of: cos θ (the disk plane) or
// r − r_escape.
const CROSS_PLANE: u32 = 0u;
const CROSS_ESCAPE: u32 = 1u;

fn cross_f(y: Y, what: u32) -> f32 {
    if what == CROSS_PLANE {
        return cos(y.v.y);
    }
    return y.v.x - P.r_escape;
}

// The state where cross_f changes sign within the step from y of length
// h (ending at y1): regula falsi (Illinois variant) on the step length,
// each trial a single Dormand–Prince step from y.
fn crossing(y: Y, k1: Y, h: f32, y1: Y, what: u32) -> Y {
    var lo = 0.0;
    var hi = 1.0;
    var flo = cross_f(y, what);
    var fhi = cross_f(y1, what);
    var best = y;
    var side = 0;
    for (var i = 0; i < 5; i++) {
        let t = clamp(lo + (hi - lo) * flo / (flo - fhi), 0.0, 1.0);
        best = dopri(y, k1, h * t).y1;
        let ft = cross_f(best, what);
        if ft * flo > 0.0 {
            lo = t;
            flo = ft;
            if side == -1 {
                fhi *= 0.5;
            }
            side = -1;
        } else {
            hi = t;
            fhi = ft;
            if side == 1 {
                flo *= 0.5;
            }
            side = 1;
        }
    }
    return best;
}

fn sky_direction(y: Y, k: Y, h: f32) -> vec3<f32> {
    let r = y.v.x;
    let st = sin(y.v.y);
    let ct = cos(y.v.y);
    let sp = sin(y.phi);
    let cp = cos(y.phi);
    let e_r = vec3<f32>(st * cp, st * sp, ct);
    let e_th = vec3<f32>(ct * cp, ct * sp, -st);
    let e_ph = vec3<f32>(-sp, cp, 0.0);
    let v = k.v.x * e_r + r * k.v.y * e_th + r * st * k.phi * e_ph;
    return normalize(v * sign(h));
}

// The weak-field point lens (see the top of the file) for the photon with
// local direction m.
fn thin_lens(m: vec3<f32>) -> Hit {
    let st = sin(P.theta_obs);
    let ct = cos(P.theta_obs);
    let sp = sin(P.phi_obs);
    let cp = cos(P.phi_obs);
    let e_r = vec3<f32>(st * cp, st * sp, ct);
    let e_th = vec3<f32>(ct * cp, ct * sp, -st);
    let e_ph = vec3<f32>(-sp, cp, 0.0);
    let n = -(m.x * e_r + m.y * e_th + m.z * e_ph);
    let towards = -e_r;
    let c = dot(n, towards);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let b = P.r_obs * s;
    if c > 0.0 && b < 5.196152 {
        return Hit(HIT_HORIZON, vec3<f32>(0.0));
    }
    if s < 1e-6 {
        return Hit(HIT_ESCAPE, n);
    }
    let alpha = 2.0 / b * (1.0 + c);
    let t = (towards - c * n) / s;
    return Hit(HIT_ESCAPE, cos(alpha) * n + sin(alpha) * t);
}

// Trace the photon arriving at pixel position (px, py) from the top left.
fn trace(px: f32, py: f32) -> Hit {
    let a = P.a;
    // Viewing direction n (forward −r, right +φ, up −θ); the photon
    // travels along m = −n.
    let x = (2.0 * px / f32(P.width) - 1.0) * P.tan_half * P.aspect;
    let yy = (1.0 - 2.0 * py / f32(P.height)) * P.tan_half;
    let kn = sqrt(1.0 + x * x + yy * yy);
    let m = vec3<f32>(1.0, yy, -x) / kn;
    if P.lens == 1u {
        return thin_lens(m);
    }

    // ZAMO tetrad at the camera; normalise to E = 1.
    let r = P.r_obs;
    let s = clamp_sin(sin(P.theta_obs));
    let c = cos(P.theta_obs);
    let delta = r * r - 2.0 * r + a * a;
    let sigma = r * r + a * a * c * c;
    let big_a = (r * r + a * a) * (r * r + a * a) - a * a * delta * s * s;
    let alpha = sqrt(sigma * delta / big_a);
    let omega = 2.0 * a * r / big_a;
    let sqrt_gpp = sqrt(big_a / sigma) * s;
    let e_loc = 1.0 / (alpha + omega * sqrt_gpp * m.z);
    L = sqrt_gpp * m.z * e_loc;
    var y = Y(vec4<f32>(r, P.theta_obs, sqrt(sigma / delta) * m.x * e_loc, sqrt(sigma) * m.y * e_loc), P.phi_obs);

    var h = -P.initial_step / r;
    var k1 = rhs(y);
    for (var attempt = 0u; attempt < P.max_steps; attempt++) {
        let st = dopri(y, k1, h);
        let scale = error_scale(y, st.y1, st.err);
        if !(scale <= 1.0) {
            // Rejected (or not finite): shrink and retry.
            var shrink = 0.2;
            if scale < 1e30 {
                shrink = max(0.9 * pow(scale, -0.2), 0.2);
            }
            h *= shrink;
            if abs(h) < 1e-12 {
                break;
            }
            continue;
        }
        if P.disk != 0u {
            let c0 = cos(y.v.y);
            let c1 = cos(st.y1.v.y);
            if c0 * c1 < 0.0 || c1 == 0.0 {
                let yc = crossing(y, k1, h, st.y1, CROSS_PLANE);
                let rc = yc.v.x;
                if rc >= P.r_in && rc <= P.r_out {
                    let x = sqrt(rc);
                    let r32 = rc * x;
                    let ut = (r32 + a) / (pow(rc, 0.75) * sqrt(r32 - 3.0 * x + 2.0 * a));
                    let om = 1.0 / (r32 + a);
                    let g = e_loc / (ut * (1.0 - om * L));
                    return Hit(HIT_DISK, vec3<f32>(rc, g, yc.phi));
                }
            }
        }
        if st.y1.v.x > P.r_escape {
            // Stop exactly at r_escape, so the bending left beyond it is the
            // same for every ray (see sim_core::kerr).
            let yc = crossing(y, k1, h, st.y1, CROSS_ESCAPE);
            return Hit(HIT_ESCAPE, sky_direction(yc, rhs(yc), h));
        }
        y = st.y1;
        k1 = st.k7;
        if y.v.x < P.r_stop {
            return Hit(HIT_HORIZON, vec3<f32>(0.0));
        }
        h *= min(0.9 * pow(max(scale, 1e-10), -0.2), 5.0);
    }
    return Hit(HIT_STUCK, vec3<f32>(0.0));
}

// ---- shading ----

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn unit(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn cell_hash(c: vec3<i32>, seed: u32) -> u32 {
    return pcg(bitcast<u32>(c.x) ^ pcg(bitcast<u32>(c.y) ^ pcg(bitcast<u32>(c.z) ^ seed)));
}

// Linear sRGB of a blackbody at temperature t (K), unit luminance.
fn blackbody(t: f32) -> vec3<f32> {
    let u = clamp((log2(max(t, 1.0)) - LOG_T0) / (LOG_T1 - LOG_T0), 0.0, 1.0) * f32(COLORS - 1u);
    let i = min(u32(u), COLORS - 2u);
    let f = u - f32(i);
    return mix(lut[T_PROFILE + i].rgb, lut[T_PROFILE + i + 1u].rgb, f);
}

// How sky directions map to the pixels around this one: jx and jy are the
// change of the escape direction per pixel to the right and down (from
// neighbouring rays in the workgroup), mu the lensing magnification
// (nominal pixel solid angle / actual).
struct Footprint {
    jx: vec3<f32>,
    jy: vec3<f32>,
    mu: f32,
}

// Gaussian radius of a star's image, pixels.
const STAR_SIGMA: f32 = 0.6;
const MAX_MAGNIFICATION: f32 = 40.0;

// One layer of point stars: at most one per cell of a cubic grid of
// `scale` cells per unit, kept only if its direction projects back into
// its own cell (so every star belongs to exactly one cell). A star is a
// point: its image is a round spot STAR_SIGMA pixels wide wherever it falls
// on screen (found through the footprint), carrying its flux times the
// magnification. (A spot of fixed size on the sky would be smeared into
// arcs where lensing shears the sky, near the Einstein ring.)
fn star_layer(d: vec3<f32>, f: Footprint, scale: f32, density: f32, seed: u32, gain: f32) -> vec3<f32> {
    let p = d * scale;
    let c0 = vec3<i32>(floor(p));
    // Normal equations for the pixel offset u with J u ≈ (star − d).
    let a11 = dot(f.jx, f.jx);
    let a12 = dot(f.jx, f.jy);
    let a22 = dot(f.jy, f.jy);
    let det = a11 * a22 - a12 * a12;
    if det <= 0.0 {
        return vec3<f32>(0.0);
    }
    let norm = f.mu / (3.1415927 * STAR_SIGMA * STAR_SIGMA);
    var col = vec3<f32>(0.0);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = c0 + vec3<i32>(dx, dy, dz);
                let h = cell_hash(c, seed);
                if unit(h) > density {
                    continue;
                }
                let h1 = pcg(h);
                let h2 = pcg(h1);
                let h3 = pcg(h2);
                let q = vec3<f32>(c) + vec3<f32>(unit(h1), unit(h2), unit(h3));
                let sd = normalize(q);
                if any(vec3<i32>(floor(sd * scale)) != c) {
                    continue;
                }
                let e = sd - d;
                let b1 = dot(f.jx, e);
                let b2 = dot(f.jy, e);
                let u = vec2<f32>(a22 * b1 - a12 * b2, a11 * b2 - a12 * b1) / det;
                let w = exp(-dot(u, u) / (STAR_SIGMA * STAR_SIGMA));
                if w < 1e-4 {
                    continue;
                }
                let h4 = pcg(h3);
                // Steep magnitude distribution: a few bright stars, many faint.
                let mag = pow(unit(h4), 12.0) * 40.0 + 0.15;
                let temp = 3000.0 * exp2(2.0 * unit(pcg(h4)));
                col += w * norm * mag * gain * blackbody(temp);
            }
        }
    }
    return col;
}

fn value_noise(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    var n = 0.0;
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        let w = mix(1.0 - u, u, vec3<f32>(o));
        n += w.x * w.y * w.z * unit(cell_hash(i + o, 77u));
    }
    return n;
}

fn fbm(p: vec3<f32>) -> f32 {
    var s = 0.0;
    var amp = 0.5;
    var q = p;
    for (var k = 0; k < 4; k++) {
        s += amp * value_noise(q);
        q *= 2.03;
        amp *= 0.5;
    }
    return s;
}

fn sky(d: vec3<f32>, f: Footprint) -> vec3<f32> {
    if P.sky == 2u {
        return vec3<f32>(0.0);
    }
    if P.sky == 1u {
        // Latitude–longitude checkerboard: 24 × 12 cells.
        let u = (atan2(d.y, d.x) / 6.2831853 + 0.5) * 24.0;
        let v = acos(clamp(d.z, -1.0, 1.0)) / 3.1415927 * 12.0;
        let check = (i32(floor(u)) + i32(floor(v))) & 1;
        let base = select(vec3<f32>(0.05, 0.09, 0.16), vec3<f32>(0.16, 0.10, 0.04), check == 1);
        let fu = abs(fract(u) - 0.5);
        let fv = abs(fract(v) - 0.5);
        let line = smoothstep(0.47, 0.5, max(fu, fv));
        return P.sky_gain * mix(base, vec3<f32>(0.5, 0.5, 0.55), line);
    }
    // A faint band of unresolved stars along a tilted great circle.
    let band_axis = normalize(vec3<f32>(0.3, -0.5, 0.81));
    let lat = dot(d, band_axis);
    let band = exp(-lat * lat / 0.03) * (0.35 + 0.9 * fbm(d * 6.0)) * fbm(d * 2.5 + 3.0);
    var col = band * vec3<f32>(0.020, 0.018, 0.016);
    col += star_layer(d, f, 45.0, 0.35, 1u, 1.0);
    col += star_layer(d, f, 140.0, 0.25, 2u, 0.35 * (1.0 + 2.0 * band));
    return P.sky_gain * col;
}

fn disk_color(r: f32, g: f32, phi: f32) -> vec3<f32> {
    let u = clamp((sqrt(r) - sqrt(P.r_in)) / (sqrt(P.r_out) - sqrt(P.r_in)), 0.0, 1.0) * f32(T_PROFILE - 1u);
    let i = min(u32(u), T_PROFILE - 2u);
    let t_rel = mix(lut[i].x, lut[i + 1u].x, u - f32(i));
    // Observed spectrum: a blackbody at g·T; bolometric intensity ∝ (g T)⁴.
    let gt = g * t_rel;
    // Gentle streaks so the disk's rotation and lensing read clearly.
    let swirl = phi + 2.2 * log(r);
    let n = fbm(vec3<f32>(cos(swirl) * 3.0, sin(swirl) * 3.0, log(r) * 5.0));
    let texture = 0.65 + 0.7 * n;
    return P.disk_gain * texture * gt * gt * gt * gt * blackbody(gt * P.t_peak);
}

// Escape directions of the workgroup's rays (w = 1 if the ray escaped),
// for each pixel's footprint on the sky.
var<workgroup> tile: array<vec4<f32>, 64>;

// The footprint of the ray at tile position (lx, ly) with escape direction
// d, from its right/left and lower/upper neighbours (rays `stride` pixels
// apart); the nominal mapping where neighbours did not escape.
fn footprint(d: vec3<f32>, lx: u32, ly: u32) -> Footprint {
    let s = f32(P.stride);
    let i = ly * 8u + lx;
    var jx = vec3<f32>(0.0);
    var jy = vec3<f32>(0.0);
    var have = 0;
    if lx < 7u && tile[i + 1u].w > 0.0 {
        jx = (tile[i + 1u].xyz - d) / s;
        have++;
    } else if lx > 0u && tile[i - 1u].w > 0.0 {
        jx = (d - tile[i - 1u].xyz) / s;
        have++;
    }
    if ly < 7u && tile[i + 8u].w > 0.0 {
        jy = (tile[i + 8u].xyz - d) / s;
        have++;
    } else if ly > 0u && tile[i - 8u].w > 0.0 {
        jy = (d - tile[i - 8u].xyz) / s;
        have++;
    }
    if have == 2 {
        let area = length(cross(jx, jy));
        return Footprint(jx, jy, min(P.pixel_angle * P.pixel_angle / max(area, 1e-20), MAX_MAGNIFICATION));
    }
    // Neighbours fell into the hole or onto the disk: assume no lensing
    // (any orthonormal pair across d, one pixel angle long).
    let helper = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(d.z) > 0.9);
    let u = normalize(helper - d * dot(helper, d));
    return Footprint(cross(u, d) * P.pixel_angle, u * P.pixel_angle, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = P.stride;
    let x0 = gid.x * s;
    let y0 = gid.y * s;
    let inside = x0 < P.width && y0 < P.height;
    let x1 = min(x0 + s, P.width);
    let y1 = min(y0 + s, P.height);
    // Block centres; later full-resolution samples shift the whole image
    // by one sub-pixel offset (the same for every pixel, so neighbouring
    // rays stay exactly a pixel apart for the footprint).
    var px = f32(x0) + 0.5 * f32(s);
    var py = f32(y0) + 0.5 * f32(s);
    if s == 1u && P.sample > 0u {
        let h = pcg(P.sample * 0x9E3779B9u);
        px = f32(x0) + unit(h);
        py = f32(y0) + unit(pcg(h));
    }
    var hit = Hit(HIT_STUCK, vec3<f32>(0.0));
    if inside {
        hit = trace(px, py);
    }
    tile[lid.y * 8u + lid.x] = select(vec4<f32>(0.0), vec4<f32>(hit.data, 1.0), hit.kind == HIT_ESCAPE);
    workgroupBarrier();
    if !inside {
        return;
    }
    let pix = y0 * P.width + x0;
    var col = vec3<f32>(0.0);
    var env = vec4<f32>(0.0);
    if hit.kind == HIT_DISK {
        col = disk_color(hit.data.x, hit.data.y, hit.data.z);
    } else if hit.kind == HIT_ESCAPE {
        let f = footprint(hit.data, lid.x, lid.y);
        col = sky(hit.data, f);
        let area = length(cross(f.jx, f.jy));
        let lod = 0.5 * log2(max(area, 1e-30) / (P.env_texel * P.env_texel));
        env = vec4<f32>(hit.data, ENV_COUNT + clamp(lod, 0.0, 15.0));
    }
    if P.debug != 0u {
        hits[pix] = vec4<f32>(hit.kind, hit.data);
    }
    if P.accumulate != 0u {
        accum[pix] += vec4<f32>(col, 1.0);
        if P.env != 0u {
            dirs[pix] += env;
        }
    } else {
        for (var y = y0; y < y1; y++) {
            for (var x = x0; x < x1; x++) {
                accum[y * P.width + x] = vec4<f32>(col, 1.0);
                if P.env != 0u {
                    dirs[y * P.width + x] = env;
                }
            }
        }
    }
}
