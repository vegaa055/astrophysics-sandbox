//! Kerr black holes in geometric units (G = c = M = 1): horizon, circular
//! orbits and the ISCO, the photon shadow (Bardeen's critical curve), the
//! Novikov–Thorne thin-disk flux, blackbody colours, and an f64 null-geodesic
//! tracer that is the reference for the GPU ray tracer in `sim-gpu`.
//!
//! **Spin** `a` is signed, with |a| < 1. The hole rotates in +φ for a > 0;
//! accretion disks always orbit in +φ, so a < 0 describes a retrograde disk.
//!
//! **Geodesics** use Boyer–Lindquist coordinates in Hamiltonian form with
//! the photon's energy at infinity E = 1, so the state is
//! y = (r, θ, φ, p_r, p_θ) plus the conserved L = p_φ. With
//! Δ = r² − 2r + a², Σ = r² + a² cos²θ and P = r² + a² − aL the
//! super-Hamiltonian is
//!
//! ```text
//! 2ΣH = Δ p_r² + p_θ² + (L − a sin²θ)² / sin²θ − P² / Δ  (= 0 for light)
//! ```
//!
//! and in Mino time (dλ = Σ dσ) Hamilton's equations lose every 1/Σ:
//!
//! ```text
//! r'   = Δ p_r                θ'   = p_θ
//! φ'   = L / sin²θ − a + aP/Δ
//! p_r' = −(r − 1) p_r² + 2rP/Δ − (r − 1) P²/Δ²
//! p_θ' = cos θ (L² / sin³θ − a² sin θ)
//! ```
//!
//! Carter's constant Q = p_θ² + cos²θ (L²/sin²θ − a²) and H = 0 are not
//! enforced, so their drift measures the integration error.
//!
//! **Camera**: a zero-angular-momentum observer (ZAMO) at (r, θ, φ) looking
//! at the hole, with screen right along +φ and screen up towards the +z
//! pole. Rays are traced backwards in time from the camera (negative Mino
//! steps), carrying the constants of the photon that arrives there.

use glam::DVec3;

/// Rays stop this far (in M) outside the horizon: nothing that gets there
/// comes back out.
pub const HORIZON_EPS: f64 = 1e-2;
/// Regula falsi iterations locating a disk or escape-radius crossing.
const CROSSING_ITERATIONS: usize = 5;

/// A Kerr black hole of unit mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kerr {
    /// Signed spin parameter a = J/M, |a| < 1.
    pub a: f64,
}

/// A circular equatorial orbit in +φ.
#[derive(Clone, Copy, Debug)]
pub struct CircularOrbit {
    /// Energy per unit mass.
    pub e: f64,
    /// Angular momentum per unit mass.
    pub l: f64,
    /// Angular velocity dφ/dt.
    pub omega: f64,
    /// dt/dτ.
    pub ut: f64,
}

impl Kerr {
    pub fn new(a: f64) -> Self {
        assert!(a.abs() < 1.0, "spin must satisfy |a| < 1, not {a}");
        Self { a }
    }

    /// Outer horizon r₊ = 1 + √(1 − a²).
    pub fn horizon(&self) -> f64 {
        1.0 + (1.0 - self.a * self.a).sqrt()
    }

    /// Innermost stable circular orbit of a disk orbiting in +φ
    /// (Bardeen, Press & Teukolsky 1972): 6 for a = 0, 1 for a → 1
    /// (prograde), 9 for a → −1 (retrograde).
    pub fn isco(&self) -> f64 {
        let a = self.a;
        let z1 = 1.0 + (1.0 - a * a).cbrt() * ((1.0 + a).cbrt() + (1.0 - a).cbrt());
        let z2 = (3.0 * a * a + z1 * z1).sqrt();
        3.0 + z2 - a.signum() * ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt()
    }

    /// Radii of the circular equatorial photon orbits, (prograde,
    /// retrograde) relative to the hole's spin: 3 and 3 for a = 0, 1 and 4
    /// for |a| → 1.
    pub fn photon_orbits(&self) -> (f64, f64) {
        let a = self.a.abs();
        let r = |x: f64| 2.0 * (1.0 + (2.0 / 3.0 * x.acos()).cos());
        (r(-a), r(a))
    }

    /// The circular orbit at radius `r` (outside the photon orbit).
    pub fn circular(&self, r: f64) -> CircularOrbit {
        let a = self.a;
        let x = r.sqrt();
        let r32 = r * x;
        let d = (r.powf(0.75)) * (r32 - 3.0 * x + 2.0 * a).sqrt();
        CircularOrbit {
            e: (r32 - 2.0 * x + a) / d,
            l: (r * r - 2.0 * a * x + a * a) / d,
            omega: 1.0 / (r32 + a),
            ut: (r32 + a) / d,
        }
    }

    // ---- null geodesics ----

    /// Mino-time derivatives of y = (r, θ, φ, p_r, p_θ) for a photon with
    /// E = 1 and angular momentum `l`.
    pub fn rhs(&self, l: f64, y: &[f64; 5]) -> [f64; 5] {
        let a = self.a;
        let [r, th, _, pr, pth] = *y;
        let (s, c) = th.sin_cos();
        let s = clamp_sin(s);
        let s2 = s * s;
        let delta = r * r - 2.0 * r + a * a;
        let p = r * r + a * a - a * l;
        [
            delta * pr,
            pth,
            l / s2 - a + a * p / delta,
            -(r - 1.0) * pr * pr + 2.0 * r * p / delta - (r - 1.0) * p * p / (delta * delta),
            c * (l * l / (s2 * s) - a * a * s),
        ]
    }

    /// 2ΣH, which is zero along a null geodesic.
    pub fn hamiltonian(&self, l: f64, y: &[f64; 5]) -> f64 {
        let a = self.a;
        let [r, th, _, pr, pth] = *y;
        let s = clamp_sin(th.sin());
        let delta = r * r - 2.0 * r + a * a;
        let p = r * r + a * a - a * l;
        let w = l - a * s * s;
        delta * pr * pr + pth * pth + w * w / (s * s) - p * p / delta
    }

    /// Carter's constant Q (= η for E = 1).
    pub fn carter(&self, l: f64, y: &[f64; 5]) -> f64 {
        let (s, c) = y[1].sin_cos();
        let s = clamp_sin(s);
        y[4] * y[4] + c * c * (l * l / (s * s) - self.a * self.a)
    }

    /// The photon that reaches a ZAMO at `obs` travelling along local unit
    /// direction `m` = (m_r, m_θ, m_φ), normalised to E = 1.
    pub fn photon(&self, obs: &Observer, m: [f64; 3]) -> Photon {
        let a = self.a;
        let r = obs.r;
        let (s, c) = obs.theta.sin_cos();
        let s = clamp_sin(s);
        let delta = r * r - 2.0 * r + a * a;
        let sigma = r * r + a * a * c * c;
        let big_a = (r * r + a * a).powi(2) - a * a * delta * s * s;
        let alpha = (sigma * delta / big_a).sqrt();
        let omega = 2.0 * a * r / big_a;
        let sqrt_gpp = (big_a / sigma).sqrt() * s;
        // E = α E_loc + ω L with L = √g_φφ m_φ E_loc; choose E = 1.
        let e_loc = 1.0 / (alpha + omega * sqrt_gpp * m[2]);
        Photon {
            y: [
                r,
                obs.theta,
                obs.phi,
                (sigma / delta).sqrt() * m[0] * e_loc,
                sigma.sqrt() * m[1] * e_loc,
            ],
            l: sqrt_gpp * m[2] * e_loc,
            e_loc,
        }
    }

    /// The photon arriving at pixel (`px`, `py`) (pixel units from the top
    /// left; pixel centres at +0.5) of `screen`, seen by a ZAMO at `obs`.
    pub fn pixel_photon(&self, obs: &Observer, screen: &Screen, px: f64, py: f64) -> Photon {
        let n = screen.direction(px, py);
        self.photon(obs, [-n[0], -n[1], -n[2]])
    }

    /// Trace `photon` backwards from the camera until it falls into the
    /// hole, escapes to `set.r_escape`, or hits the disk.
    pub fn trace(&self, photon: &Photon, set: &TraceSettings) -> Trace {
        let rh = self.horizon() + HORIZON_EPS;
        let l = photon.l;
        let mut y = photon.y;
        // Mino-time steps are negative (backwards in time); dr/dσ ~ r², so
        // a step of 0.02/r moves about 2% of r.
        let mut h = -set.initial_step / y[0];
        let mut k1 = self.rhs(l, &y);
        let mut steps = 0;
        let end = |hit, y: [f64; 5], steps| Trace { hit, y, l, steps };
        while steps < set.max_steps {
            let (y1, k7, err) = dopri_step(|y| self.rhs(l, y), &y, &k1, h);
            let scale = y
                .iter()
                .zip(&y1)
                .zip(&err)
                .map(|((a, b), e)| e.abs() / (set.atol + set.rtol * a.abs().max(b.abs())))
                .fold(0.0f64, f64::max);
            if !scale.is_finite() || scale > 1.0 {
                let shrink = if scale.is_finite() {
                    (0.9 * scale.powf(-0.2)).max(0.2)
                } else {
                    0.2
                };
                h *= shrink;
                if h.abs() < 1e-14 {
                    return end(Hit::Stuck, y, steps);
                }
                continue;
            }
            steps += 1;
            if let Some((rin, rout)) = set.disk {
                let (c0, c1) = (y[1].cos(), y1[1].cos());
                if c0 * c1 < 0.0 || c1 == 0.0 {
                    let yc = self.crossing(l, &y, &k1, h, |y| y[1].cos());
                    let r = yc[0];
                    if r >= rin && r <= rout {
                        let orbit = self.circular(r);
                        let g = photon.e_loc / (orbit.ut * (1.0 - orbit.omega * l));
                        return end(Hit::Disk { r, phi: yc[2], g }, yc, steps);
                    }
                }
            }
            if y1[0] > set.r_escape {
                // Rays start inside r_escape, so this step crossed it going
                // out. Stop exactly there: the bending left beyond it
                // (≈ 2/r) is then the same for every ray, so the sky does
                // not jitter between neighbouring pixels.
                let r_esc = set.r_escape;
                let yc = self.crossing(l, &y, &k1, h, |y| y[0] - r_esc);
                let dir = sky_direction(&yc, &self.rhs(l, &yc), h);
                return end(Hit::Escape { dir }, yc, steps);
            }
            y = y1;
            k1 = k7;
            if y[0] < rh {
                return end(Hit::Horizon, y, steps);
            }
            h *= (0.9 * scale.max(1e-10).powf(-0.2)).min(5.0);
        }
        end(Hit::Stuck, y, steps)
    }

    /// The state where `f` changes sign within the step from `y` of length
    /// `h`: regula falsi (Illinois variant) on the step length, each trial
    /// a single Dormand–Prince step from `y`.
    fn crossing(
        &self,
        l: f64,
        y: &[f64; 5],
        k1: &[f64; 5],
        h: f64,
        f: impl Fn(&[f64; 5]) -> f64,
    ) -> [f64; 5] {
        let step = |t: f64| dopri_step(|y| self.rhs(l, y), y, k1, h * t).0;
        let (mut lo, mut hi) = (0.0, 1.0);
        let (mut flo, mut fhi) = (f(y), f(&step(1.0)));
        let mut best = *y;
        let mut side = 0;
        for _ in 0..CROSSING_ITERATIONS {
            let t = (lo + (hi - lo) * flo / (flo - fhi)).clamp(0.0, 1.0);
            best = step(t);
            let ft = f(&best);
            if ft * flo > 0.0 {
                (lo, flo) = (t, ft);
                if side == -1 {
                    fhi *= 0.5;
                }
                side = -1;
            } else {
                (hi, fhi) = (t, ft);
                if side == 1 {
                    flo *= 0.5;
                }
                side = 1;
            }
        }
        best
    }
}

/// Keep sin θ away from zero (rays through the poles), preserving sign.
fn clamp_sin(s: f64) -> f64 {
    if s.abs() < 1e-9 {
        1e-9f64.copysign(s)
    } else {
        s
    }
}

/// The direction a ray that left the hole's neighbourhood at state `y`
/// (derivatives `k`, step sign of `h`) came from, in Cartesian coordinates
/// with z along the spin axis.
fn sky_direction(y: &[f64; 5], k: &[f64; 5], h: f64) -> DVec3 {
    let [r, th, ph, _, _] = *y;
    let (st, ct) = th.sin_cos();
    let (sp, cp) = ph.sin_cos();
    let e_r = DVec3::new(st * cp, st * sp, ct);
    let e_th = DVec3::new(ct * cp, ct * sp, -st);
    let e_ph = DVec3::new(-sp, cp, 0.0);
    let v = k[0] * e_r + r * k[1] * e_th + r * st * k[2] * e_ph;
    (v * h.signum()).normalize()
}

/// One Dormand–Prince 5(4) step of length `h` from `y`, where `k1` =
/// f(`y`). Returns the fifth-order solution, f at it (FSAL), and the
/// difference between the fifth- and fourth-order solutions.
pub fn dopri_step(
    f: impl Fn(&[f64; 5]) -> [f64; 5],
    y: &[f64; 5],
    k1: &[f64; 5],
    h: f64,
) -> ([f64; 5], [f64; 5], [f64; 5]) {
    let at = |ks: &[(&[f64; 5], f64)]| {
        let mut out = *y;
        for (k, c) in ks {
            for i in 0..5 {
                out[i] += h * c * k[i];
            }
        }
        out
    };
    let k2 = f(&at(&[(k1, 1.0 / 5.0)]));
    let k3 = f(&at(&[(k1, 3.0 / 40.0), (&k2, 9.0 / 40.0)]));
    let k4 = f(&at(&[
        (k1, 44.0 / 45.0),
        (&k2, -56.0 / 15.0),
        (&k3, 32.0 / 9.0),
    ]));
    let k5 = f(&at(&[
        (k1, 19372.0 / 6561.0),
        (&k2, -25360.0 / 2187.0),
        (&k3, 64448.0 / 6561.0),
        (&k4, -212.0 / 729.0),
    ]));
    let k6 = f(&at(&[
        (k1, 9017.0 / 3168.0),
        (&k2, -355.0 / 33.0),
        (&k3, 46732.0 / 5247.0),
        (&k4, 49.0 / 176.0),
        (&k5, -5103.0 / 18656.0),
    ]));
    let y1 = at(&[
        (k1, 35.0 / 384.0),
        (&k3, 500.0 / 1113.0),
        (&k4, 125.0 / 192.0),
        (&k5, -2187.0 / 6784.0),
        (&k6, 11.0 / 84.0),
    ]);
    let k7 = f(&y1);
    let mut err = [0.0; 5];
    for i in 0..5 {
        err[i] = h
            * (71.0 / 57600.0 * k1[i] - 71.0 / 16695.0 * k3[i] + 71.0 / 1920.0 * k4[i]
                - 17253.0 / 339200.0 * k5[i]
                + 22.0 / 525.0 * k6[i]
                - 1.0 / 40.0 * k7[i]);
    }
    (y1, k7, err)
}

/// Where the camera is, in Boyer–Lindquist coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    pub r: f64,
    /// Polar angle from the spin axis: π/2 is edge-on to the disk.
    pub theta: f64,
    pub phi: f64,
}

/// A pinhole screen: `width` × `height` pixels with vertical field of view
/// `fov_y` (radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Screen {
    pub width: u32,
    pub height: u32,
    pub fov_y: f64,
}

impl Screen {
    /// Screen-plane coordinates (x right, y up, at unit distance) of pixel
    /// position (`px`, `py`) measured from the top left.
    pub fn plane(&self, px: f64, py: f64) -> (f64, f64) {
        let t = (0.5 * self.fov_y).tan();
        let (w, h) = (self.width as f64, self.height as f64);
        ((2.0 * px / w - 1.0) * t * w / h, (1.0 - 2.0 * py / h) * t)
    }

    /// Unit viewing direction (n_r, n_θ, n_φ) through pixel position
    /// (`px`, `py`): forward is −r, right is +φ, up is −θ.
    pub fn direction(&self, px: f64, py: f64) -> [f64; 3] {
        let (x, y) = self.plane(px, py);
        plane_direction(x, y)
    }
}

/// Unit viewing direction (n_r, n_θ, n_φ) through screen-plane point (x, y).
pub fn plane_direction(x: f64, y: f64) -> [f64; 3] {
    let k = (1.0 + x * x + y * y).sqrt();
    [-1.0 / k, -y / k, x / k]
}

/// A photon: state y = (r, θ, φ, p_r, p_θ), angular momentum L (E = 1),
/// and the energy the camera measures for it.
#[derive(Clone, Copy, Debug)]
pub struct Photon {
    pub y: [f64; 5],
    pub l: f64,
    /// Energy in the camera's frame: ν_camera / ν_∞.
    pub e_loc: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TraceSettings {
    /// Rays moving outwards beyond this radius have escaped.
    pub r_escape: f64,
    /// Opaque equatorial disk between these radii.
    pub disk: Option<(f64, f64)>,
    pub rtol: f64,
    pub atol: f64,
    pub max_steps: u32,
    /// First step, as a fraction of the camera radius moved.
    pub initial_step: f64,
}

impl Default for TraceSettings {
    fn default() -> Self {
        Self {
            r_escape: 1000.0,
            disk: None,
            rtol: 1e-9,
            atol: 1e-12,
            max_steps: 100_000,
            initial_step: 0.02,
        }
    }
}

/// Where a traced ray ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// Fell into the hole.
    Horizon,
    /// Came from the sky in direction `dir` (z along the spin axis).
    Escape { dir: DVec3 },
    /// Was emitted by the disk at radius `r`, azimuth `phi`, with redshift
    /// factor g = ν_camera / ν_emitted.
    Disk { r: f64, phi: f64, g: f64 },
    /// The step limit was reached or the step size collapsed.
    Stuck,
}

#[derive(Clone, Copy, Debug)]
pub struct Trace {
    pub hit: Hit,
    /// Final state.
    pub y: [f64; 5],
    pub l: f64,
    pub steps: u32,
}

// ---- the shadow ----

/// Radial potential R(r) = (r² + a² − aξ)² − Δ (η + (ξ − a)²) of a photon
/// with ξ = L/E and η = Q/E². Radial motion needs R ≥ 0.
pub fn radial_potential(a: f64, xi: f64, eta: f64, r: f64) -> f64 {
    let delta = r * r - 2.0 * r + a * a;
    let p = r * r + a * a - a * xi;
    p * p - delta * (eta + (xi - a) * (xi - a))
}

/// Constants (ξ, η) of the spherical photon orbit at radius `r` (Bardeen
/// 1973; a ≠ 0). Its rays bound the shadow.
pub fn spherical_orbit_constants(a: f64, r: f64) -> (f64, f64) {
    let xi = -(r * r * r - 3.0 * r * r + a * a * r + a * a) / (a * (r - 1.0));
    let eta =
        r * r * r * (4.0 * a * a - r * (r - 3.0) * (r - 3.0)) / (a * a * (r - 1.0) * (r - 1.0));
    (xi, eta)
}

/// Bardeen's critical curve: the shadow outline seen by a distant observer
/// at inclination `theta_o`, as celestial coordinates (α, β) with
/// α = −ξ / sin θ_o and β = ±√(η + a² cos²θ_o − ξ² cot²θ_o). Traced
/// through `n` spherical photon orbits, upper half then lower half.
pub fn critical_curve(a: f64, theta_o: f64, n: usize) -> Vec<(f64, f64)> {
    let (s, c) = theta_o.sin_cos();
    if a.abs() < 1e-9 {
        let b = 27f64.sqrt();
        return (0..2 * n)
            .map(|i| {
                let t = std::f64::consts::TAU * i as f64 / (2 * n) as f64;
                (b * t.cos(), b * t.sin())
            })
            .collect();
    }
    let (r1, r2) = Kerr::new(a).photon_orbits();
    let (lo, hi) = (r1.min(r2), r1.max(r2));
    let mut upper = Vec::new();
    for i in 0..=n {
        let r = lo + (hi - lo) * i as f64 / n as f64;
        let (xi, eta) = spherical_orbit_constants(a, r);
        let b2 = eta + a * a * c * c - xi * xi * c * c / (s * s);
        if b2 >= 0.0 {
            upper.push((-xi / s, b2.sqrt()));
        }
    }
    let lower: Vec<_> = upper.iter().rev().map(|&(x, y)| (x, -y)).collect();
    upper.into_iter().chain(lower).collect()
}

/// Whether a photon with constants (ξ, η) heading inwards from `r_obs`
/// falls into the hole, from its radial potential: it does if R(r) > 0 all
/// the way down to the horizon. `None` when the ray skims the shadow edge
/// too closely to decide on a grid (min R/r⁴ within ±`margin`).
pub fn captured(a: f64, xi: f64, eta: f64, r_obs: f64, margin: f64) -> Option<bool> {
    let rh = Kerr::new(a).horizon();
    let n = 20_000;
    let (l0, l1) = ((rh * 1.0001).ln(), r_obs.ln());
    let min = (0..=n)
        .map(|i| {
            let r = (l0 + (l1 - l0) * i as f64 / n as f64).exp();
            radial_potential(a, xi, eta, r) / (r * r * r * r)
        })
        .fold(f64::INFINITY, f64::min);
    if min > margin {
        Some(true)
    } else if min < -margin {
        Some(false)
    } else {
        None
    }
}

/// Size of the shadow seen by a distant observer at inclination `theta_o`,
/// from Bardeen's critical curve, in units of M on the observer's sky
/// (impact parameters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSize {
    /// Horizontal extent (perpendicular to the projected spin axis).
    pub width: f64,
    /// Vertical extent (along the projected spin axis).
    pub height: f64,
    /// Offset of the horizontal center from the hole's position: the
    /// shadow shifts towards the side where photons orbit against the spin.
    pub shift: f64,
}

impl ShadowSize {
    /// Mean diameter (2√27 ≈ 10.39 for Schwarzschild).
    pub fn diameter(&self) -> f64 {
        0.5 * (self.width + self.height)
    }
}

pub fn shadow_size(a: f64, theta_o: f64) -> ShadowSize {
    let curve = critical_curve(a, theta_o, 400);
    let (lo, hi) = curve
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), &(x, _)| {
            (lo.min(x), hi.max(x))
        });
    let top = curve.iter().fold(0.0f64, |m, &(_, y)| m.max(y.abs()));
    ShadowSize {
        width: hi - lo,
        height: 2.0 * top,
        shift: 0.5 * (hi + lo),
    }
}

/// Angular radius of the Schwarzschild shadow seen by a static observer at
/// radius `r`: sin ψ = √27 √(1 − 2/r) / r (Synge 1966).
pub fn schwarzschild_shadow_angle(r: f64) -> f64 {
    (27f64.sqrt() * (1.0 - 2.0 / r).sqrt() / r).asin()
}

// ---- the disk ----

/// Novikov–Thorne flux of a thin disk with inner edge at the ISCO, per unit
/// accretion rate (Page & Thorne 1974, closed form): zero at the ISCO,
/// 3/(8π r³) far out.
pub fn novikov_thorne_flux(a: f64, r: f64) -> f64 {
    let kerr = Kerr::new(a);
    let r0 = kerr.isco();
    if r <= r0 {
        return 0.0;
    }
    let x = r.sqrt();
    let x0 = r0.sqrt();
    let t = a.acos() / 3.0;
    let pi3 = std::f64::consts::FRAC_PI_3;
    let roots = [2.0 * (t - pi3).cos(), 2.0 * (t + pi3).cos(), -2.0 * t.cos()];
    let mut bracket = x - x0 - 1.5 * a * (x / x0).ln();
    for i in 0..3 {
        let xi = roots[i];
        let (xj, xk) = (roots[(i + 1) % 3], roots[(i + 2) % 3]);
        let coef = 3.0 * (xi - a) * (xi - a) / (xi * (xi - xj) * (xi - xk));
        bracket -= coef * ((x - xi) / (x0 - xi)).ln();
    }
    3.0 / (8.0 * std::f64::consts::PI) * bracket / (x.powi(4) * (x * x * x - 3.0 * x + 2.0 * a))
}

/// The same flux by numerical quadrature of the Page–Thorne integral
/// F = −Ω,r / (4π r (E − ΩL)²) ∫ (E − ΩL) L,r dr from the ISCO, as an
/// independent check of [`novikov_thorne_flux`].
pub fn novikov_thorne_flux_quadrature(a: f64, r: f64) -> f64 {
    let kerr = Kerr::new(a);
    let r0 = kerr.isco();
    if r <= r0 {
        return 0.0;
    }
    let d = |f: &dyn Fn(f64) -> f64, r: f64| {
        let h = 1e-5 * r;
        (f(r + h) - f(r - h)) / (2.0 * h)
    };
    let l = |r: f64| kerr.circular(r).l;
    let integrand = |r: f64| {
        let o = kerr.circular(r);
        (o.e - o.omega * o.l) * d(&l, r)
    };
    // Simpson's rule in u = √(r − r0), which removes the ISCO's √ cusp.
    let n = 4000;
    let u1 = (r - r0).sqrt();
    let mut sum = 0.0;
    for i in 0..=n {
        let u = u1 * i as f64 / n as f64;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * integrand(r0 + u * u) * 2.0 * u;
    }
    let integral = sum * u1 / (3.0 * n as f64);
    let o = kerr.circular(r);
    let domega = d(&|r| kerr.circular(r).omega, r);
    -domega / (4.0 * std::f64::consts::PI * r * (o.e - o.omega * o.l).powi(2)) * integral
}

// ---- colour ----

/// Linear sRGB colour of a blackbody at `kelvin`, scaled to unit luminance
/// (Y = 1). Uses the multi-lobe Gaussian fit to the CIE 1931 colour matching
/// functions of Wyman, Sloan & Shirley (2013); out-of-gamut (negative)
/// components are clipped.
pub fn blackbody_rgb(kelvin: f64) -> [f64; 3] {
    let g = |l: f64, mu: f64, s1: f64, s2: f64| {
        let s = if l < mu { s1 } else { s2 };
        (-0.5 * ((l - mu) / s).powi(2)).exp()
    };
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    for i in 0..=470 {
        let lambda = 360.0 + i as f64; // nm
        let m = lambda * 1e-9;
        // Planck's law up to a constant: λ⁻⁵ / (exp(hc/λkT) − 1).
        let b = 1.0 / (m.powi(5) * ((1.438_776_9e-2 / (m * kelvin)).exp() - 1.0));
        x += b
            * (1.056 * g(lambda, 599.8, 37.9, 31.0) + 0.362 * g(lambda, 442.0, 16.0, 26.7)
                - 0.065 * g(lambda, 501.1, 20.4, 26.2));
        y += b * (0.821 * g(lambda, 568.8, 46.9, 40.5) + 0.286 * g(lambda, 530.9, 16.3, 31.1));
        z += b * (1.217 * g(lambda, 437.0, 11.8, 36.0) + 0.681 * g(lambda, 459.0, 26.0, 13.8));
    }
    let (x, z) = (x / y, z / y);
    let rgb = [
        3.2406 * x - 1.5372 - 0.4986 * z,
        -0.9689 * x + 1.8758 + 0.0415 * z,
        0.0557 * x - 0.2040 + 1.0570 * z,
    ];
    rgb.map(|c| c.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    #[test]
    fn horizon_and_isco_match_known_values() {
        assert_eq!(Kerr::new(0.0).horizon(), 2.0);
        assert!((Kerr::new(0.0).isco() - 6.0).abs() < 1e-12);
        // Bardeen, Press & Teukolsky: r_isco → 1 (prograde) and 9
        // (retrograde) as |a| → 1.
        assert!((Kerr::new(0.999_999_999).isco() - 1.0).abs() < 2e-3);
        assert!((Kerr::new(-0.999_999_999).isco() - 9.0).abs() < 1e-6);
        // Tabulated values (e.g. a = 0.5: 4.233; a = 0.9: 2.321; a = 0.998: 1.237).
        for (a, r) in [(0.5, 4.233), (0.9, 2.321), (0.998, 1.237), (-0.5, 7.555)] {
            assert!((Kerr::new(a).isco() - r).abs() < 1e-3, "a = {a}");
        }
    }

    #[test]
    fn isco_is_where_circular_orbits_stop_being_stable() {
        // Stability boundary: dE/dr = 0 at the ISCO.
        for a in [-0.9, -0.3, 0.0, 0.4, 0.9, 0.99] {
            let k = Kerr::new(a);
            let r = k.isco();
            let h = 1e-4;
            let de = |r: f64| (k.circular(r + h).e - k.circular(r - h).e) / (2.0 * h);
            assert!(de(r).abs() < 1e-6, "a = {a}: dE/dr = {}", de(r));
            assert!(de(r * 1.1) > 0.0 && de(r * 0.95) < 0.0, "a = {a}");
        }
    }

    #[test]
    fn photon_orbits_are_double_roots_of_the_radial_potential() {
        for a in [0.3, 0.9, 0.998] {
            let (rp, rr) = Kerr::new(a).photon_orbits();
            for r in [rp, rr] {
                // Equatorial (η = 0) circular photon orbits.
                let (xi, eta) = spherical_orbit_constants(a, r);
                assert!(eta.abs() < 1e-8, "a = {a}, r = {r}: η = {eta}");
                let dr = |r: f64| {
                    (radial_potential(a, xi, eta, r + 1e-6)
                        - radial_potential(a, xi, eta, r - 1e-6))
                        / 2e-6
                };
                assert!(radial_potential(a, xi, eta, r).abs() < 1e-8);
                assert!(dr(r).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn photons_from_the_camera_are_null_with_correct_carter_constant() {
        let k = Kerr::new(0.9);
        let obs = Observer {
            r: 30.0,
            theta: 1.2,
            phi: 0.3,
        };
        let screen = Screen {
            width: 64,
            height: 48,
            fov_y: 0.8,
        };
        for (px, py) in [(0.5, 0.5), (32.0, 24.0), (60.3, 7.9)] {
            let p = k.pixel_photon(&obs, &screen, px, py);
            assert!(k.hamiltonian(p.l, &p.y).abs() < 1e-10);
            assert!(p.e_loc > 0.0);
        }
    }

    #[test]
    fn constants_of_motion_are_conserved_along_traced_rays() {
        let k = Kerr::new(0.9);
        let obs = Observer {
            r: 40.0,
            theta: 1.4,
            phi: 0.0,
        };
        let screen = Screen {
            width: 16,
            height: 16,
            fov_y: 0.6,
        };
        let set = TraceSettings::default();
        let mut escaped = 0;
        for j in 0..16 {
            for i in 0..16 {
                let p = k.pixel_photon(&obs, &screen, i as f64 + 0.5, j as f64 + 0.5);
                let q0 = k.carter(p.l, &p.y);
                let t = k.trace(&p, &set);
                if let Hit::Escape { .. } = t.hit {
                    escaped += 1;
                    let q1 = k.carter(t.l, &t.y);
                    let scale = q0.abs().max(1.0);
                    assert!((q1 - q0).abs() / scale < 1e-6, "Q {q0} → {q1}");
                    let r = t.y[0];
                    assert!(k.hamiltonian(t.l, &t.y).abs() / (r * r) < 1e-6);
                }
                assert_ne!(t.hit, Hit::Stuck);
            }
        }
        assert!(escaped > 100 && escaped < 256, "{escaped}");
    }

    /// Bisect along screen-plane direction (cos ψ, sin ψ) from (`x0`, `y0`)
    /// (inside the shadow) for the shadow edge; returns the edge photon.
    fn edge(k: &Kerr, obs: &Observer, (x0, y0): (f64, f64), psi: f64) -> Photon {
        let set = TraceSettings::default();
        let photon = |t: f64| {
            let n = plane_direction(x0 + t * psi.cos(), y0 + t * psi.sin());
            k.photon(obs, [-n[0], -n[1], -n[2]])
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        assert_eq!(k.trace(&photon(lo), &set).hit, Hit::Horizon);
        assert!(matches!(k.trace(&photon(hi), &set).hit, Hit::Escape { .. }));
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if k.trace(&photon(mid), &set).hit == Hit::Horizon {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        photon(0.5 * (lo + hi))
    }

    #[test]
    fn schwarzschild_shadow_has_synges_angular_radius() {
        let k = Kerr::new(0.0);
        for r in [8.0, 30.0, 200.0] {
            let obs = Observer {
                r,
                theta: 1.0,
                phi: 0.0,
            };
            for psi in [0.0, 1.0, 2.5] {
                let p = edge(&k, &obs, (0.0, 0.0), psi);
                // The photon travels along m towards the camera, so the
                // edge is seen at angle ψ from the hole with cos ψ = m_r.
                let m_r = p.y[3] / (r * r / (r * r - 2.0 * r)).sqrt() / p.e_loc;
                let angle = m_r.acos();
                let want = schwarzschild_shadow_angle(r);
                assert!(
                    (angle - want).abs() < 1e-7,
                    "r = {r}, ψ = {psi}: {angle} vs {want}"
                );
                // And the impact parameter √(η + ξ²) is √27 at every distance.
                let b = (k.carter(p.l, &p.y) + p.l * p.l).sqrt();
                assert!((b - 27f64.sqrt()).abs() < 1e-6, "b = {b}");
            }
        }
    }

    #[test]
    fn kerr_shadow_edge_lies_on_bardeens_critical_curve() {
        for (a, theta) in [
            (0.9, 85f64.to_radians()),
            (0.998, FRAC_PI_2 - 0.01),
            (0.5, 0.6),
            (-0.7, 1.2),
        ] {
            let k = Kerr::new(a);
            let obs = Observer {
                r: 60.0,
                theta,
                phi: 0.0,
            };
            for psi in [0.0, 0.7, 1.6, 2.4, PI, 4.0, 5.2] {
                let p = edge(&k, &obs, (0.0, 0.0), psi);
                let (xi, eta) = (p.l, k.carter(p.l, &p.y));
                // The spherical photon orbit with the same ξ must have the same η.
                let (r1, r2) = k.photon_orbits();
                let (mut lo, mut hi) = (r1.min(r2), r1.max(r2));
                let f = |r: f64| spherical_orbit_constants(a, r).0 - xi;
                assert!(f(lo) * f(hi) <= 0.0, "a = {a}: ξ = {xi} outside the curve");
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    if f(lo) * f(mid) <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let (_, eta_c) = spherical_orbit_constants(a, 0.5 * (lo + hi));
                assert!(
                    (eta - eta_c).abs() < 1e-5 * eta_c.abs().max(1.0),
                    "a = {a}, ψ = {psi}: η = {eta} vs critical {eta_c}"
                );
            }
        }
    }

    #[test]
    fn critical_curve_is_d_shaped_and_shifted_for_high_spin() {
        let curve = critical_curve(0.998, FRAC_PI_2, 2000);
        let (min_a, max_a) = curve
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &(x, _)| {
                (lo.min(x), hi.max(x))
            });
        // Edge-on, a → 1: the flattened prograde side tends to α = −2 and
        // the retrograde side to α = 7 (−2.11 and 7.00 at a = 0.998).
        assert!(
            (min_a + 2.11).abs() < 0.01 && (max_a - 7.0).abs() < 0.01,
            "{min_a} {max_a}"
        );
        // Schwarzschild: a circle of radius √27.
        for (x, y) in critical_curve(0.0, 1.0, 64) {
            assert!(((x * x + y * y).sqrt() - 27f64.sqrt()).abs() < 1e-12);
        }
    }

    #[test]
    fn traced_capture_matches_the_radial_potential() {
        let a = 0.9;
        let k = Kerr::new(a);
        let obs = Observer {
            r: 25.0,
            theta: 1.3,
            phi: 0.0,
        };
        let screen = Screen {
            width: 24,
            height: 24,
            fov_y: 0.9,
        };
        let set = TraceSettings::default();
        let (mut checked, mut inside) = (0, 0);
        for j in 0..24 {
            for i in 0..24 {
                let p = k.pixel_photon(&obs, &screen, i as f64 + 0.5, j as f64 + 0.5);
                let Some(want) = captured(a, p.l, k.carter(p.l, &p.y), obs.r, 1e-4) else {
                    continue;
                };
                let got = k.trace(&p, &set).hit == Hit::Horizon;
                assert_eq!(got, want, "pixel ({i}, {j})");
                checked += 1;
                inside += want as u32;
            }
        }
        assert!(checked > 500 && inside > 50, "{checked} {inside}");
    }

    #[test]
    fn disk_hits_are_inside_the_disk_and_beamed_on_the_approaching_side() {
        let k = Kerr::new(0.9);
        let obs = Observer {
            r: 50.0,
            theta: 80f64.to_radians(),
            phi: 0.0,
        };
        let screen = Screen {
            width: 40,
            height: 20,
            fov_y: 0.5,
        };
        let set = TraceSettings {
            disk: Some((k.isco(), 20.0)),
            ..TraceSettings::default()
        };
        let (mut left, mut right) = (0.0f64, 0.0f64);
        for j in 0..20 {
            for i in 0..40 {
                let p = k.pixel_photon(&obs, &screen, i as f64 + 0.5, j as f64 + 0.5);
                if let Hit::Disk { r, g, .. } = k.trace(&p, &set).hit {
                    assert!(r >= k.isco() && r <= 20.0);
                    assert!(g > 0.0 && g < 2.0);
                    if i < 20 {
                        left = left.max(g);
                    } else {
                        right = right.max(g);
                    }
                }
            }
        }
        // Disk material on the left (screen −φ side) moves towards the camera.
        assert!(
            left > 1.1 && right < 1.0,
            "max g: left {left}, right {right}"
        );
    }

    #[test]
    fn novikov_thorne_closed_form_matches_quadrature() {
        for a in [-0.9, 0.0, 0.5, 0.9, 0.998] {
            let r0 = Kerr::new(a).isco();
            for f in [1.01, 1.3, 2.0, 5.0, 30.0] {
                let r = r0 * f;
                let (c, q) = (
                    novikov_thorne_flux(a, r),
                    novikov_thorne_flux_quadrature(a, r),
                );
                assert!((c - q).abs() < 1e-4 * c, "a = {a}, r = {r}: {c} vs {q}");
            }
            assert_eq!(novikov_thorne_flux(a, r0), 0.0);
            // Newtonian far field 3/(8π r³) (1 − √(r0/r)).
            let r = 1e6;
            let newton = 3.0 / (8.0 * PI * r * r * r) * (1.0 - (r0 / r).sqrt());
            assert!((novikov_thorne_flux(a, r) / newton - 1.0).abs() < 1e-2);
        }
    }

    #[test]
    fn blackbody_colours_run_from_red_to_blue() {
        let warm = blackbody_rgb(2000.0);
        let white = blackbody_rgb(6500.0);
        let hot = blackbody_rgb(30000.0);
        assert!(warm[0] > warm[1] && warm[1] > warm[2]);
        assert!(hot[2] > hot[0]);
        // D65 is close to sRGB white.
        assert!((white[0] / white[2] - 1.0).abs() < 0.15, "{white:?}");
        for c in [warm, white, hot] {
            let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            assert!((y - 1.0).abs() < 0.1, "{c:?}");
        }
    }

    #[test]
    fn shadow_size_is_round_for_schwarzschild_and_flattened_for_kerr() {
        let s = shadow_size(0.0, 1.2);
        let d = 2.0 * 27f64.sqrt();
        assert!(
            (s.width - d).abs() < 1e-3 && (s.height - d).abs() < 1e-3,
            "{s:?}"
        );
        assert!(s.shift.abs() < 1e-9);
        // Near-extremal, edge-on: the prograde edge at α = −2.11 (see the
        // critical curve test), the retrograde one near 7.0, so the shadow
        // is narrower than it is tall and shifted towards +α.
        let k = shadow_size(0.998, std::f64::consts::FRAC_PI_2);
        assert!(k.width < k.height && k.shift > 2.0, "{k:?}");
        assert!((k.height - d).abs() < 0.3, "{k:?}");
    }
}
