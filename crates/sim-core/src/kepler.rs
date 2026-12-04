//! Two-body (Kepler) orbits: elements from a state vector, and states from elements.

use glam::{DQuat, DVec3};

use crate::Particles;

/// Osculating elements of a relative two-body orbit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elements {
    /// Semi-major axis (negative for unbound orbits).
    pub a: f64,
    pub e: f64,
    /// Inclination to the xy plane, radians.
    pub inclination: f64,
    /// Orbital period (NaN when unbound).
    pub period: f64,
    /// Specific orbital energy v²/2 − μ/r.
    pub energy: f64,
}

impl Elements {
    /// Elements of relative position `r` and velocity `v` with μ = G(m₁ + m₂).
    pub fn from_state(r: DVec3, v: DVec3, mu: f64) -> Self {
        let energy = 0.5 * v.length_squared() - mu / r.length();
        let a = -mu / (2.0 * energy);
        let h = r.cross(v);
        let e_vec = v.cross(h) / mu - r.normalize();
        let period = if a > 0.0 {
            std::f64::consts::TAU * (a * a * a / mu).sqrt()
        } else {
            f64::NAN
        };
        Self {
            a,
            e: e_vec.length(),
            inclination: (h.z / h.length()).clamp(-1.0, 1.0).acos(),
            period,
            energy,
        }
    }

    /// Elements of bodies `i` and `j` of `p`, ignoring everything else.
    pub fn of_pair(p: &Particles, i: usize, j: usize, g: f64) -> Self {
        Self::from_state(
            p.pos[j] - p.pos[i],
            p.vel[j] - p.vel[i],
            g * (p.mass[i] + p.mass[j]),
        )
    }

    pub fn is_bound(&self) -> bool {
        self.energy < 0.0
    }
}

/// A hierarchical triple's inner orbit (bodies `i`, `j`), outer orbit (body
/// `k` about the inner pair's center of mass) and the mutual inclination
/// between them in radians, ignoring any other bodies.
pub fn triple_elements(
    p: &Particles,
    (i, j): (usize, usize),
    k: usize,
    g: f64,
) -> (Elements, Elements, f64) {
    let inner = Elements::of_pair(p, i, j, g);
    let m_in = p.mass[i] + p.mass[j];
    let x_in = (p.mass[i] * p.pos[i] + p.mass[j] * p.pos[j]) / m_in;
    let v_in = (p.mass[i] * p.vel[i] + p.mass[j] * p.vel[j]) / m_in;
    let (r_out, v_out) = (p.pos[k] - x_in, p.vel[k] - v_in);
    let outer = Elements::from_state(r_out, v_out, g * (m_in + p.mass[k]));
    let l_in = (p.pos[j] - p.pos[i]).cross(p.vel[j] - p.vel[i]);
    let l_out = r_out.cross(v_out);
    let cos = l_in.normalize().dot(l_out.normalize()).clamp(-1.0, 1.0);
    (inner, outer, cos.acos())
}

/// Period of a bound orbit with semi-major axis `a` and μ = G M.
pub fn period(a: f64, mu: f64) -> f64 {
    std::f64::consts::TAU * (a * a * a / mu).sqrt()
}

/// Relative position and velocity on a Kepler orbit with μ = G(m₁ + m₂),
/// semi-major axis `a`, eccentricity `e` < 1 and mean anomaly `mean_anomaly`,
/// oriented by the inclination, longitude of the ascending node and argument
/// of pericenter (radians): r = R_z(Ω) R_x(i) R_z(ω) r_perifocal.
pub fn state_from_elements(
    mu: f64,
    a: f64,
    e: f64,
    (inclination, node, periapsis): (f64, f64, f64),
    mean_anomaly: f64,
) -> (DVec3, DVec3) {
    let m = mean_anomaly.rem_euclid(std::f64::consts::TAU);
    // Kepler's equation E − e sin E = M by Newton's method.
    let mut ea = if e > 0.8 { std::f64::consts::PI } else { m };
    for _ in 0..50 {
        let f = ea - e * ea.sin() - m;
        let step = f / (1.0 - e * ea.cos());
        ea -= step;
        if step.abs() < 1e-15 {
            break;
        }
    }
    let (s, c) = ea.sin_cos();
    let b = a * (1.0 - e * e).sqrt();
    let edot = (mu / (a * a * a)).sqrt() / (1.0 - e * c);
    let r = DVec3::new(a * (c - e), b * s, 0.0);
    let v = DVec3::new(-a * s * edot, b * c * edot, 0.0);
    let rot = DQuat::from_rotation_z(node)
        * DQuat::from_rotation_x(inclination)
        * DQuat::from_rotation_z(periapsis);
    (rot * r, rot * v)
}

/// A binary in its center-of-mass frame, starting at apocenter, orbiting
/// counter-clockwise in the xy plane.
pub fn binary(m1: f64, m2: f64, a: f64, e: f64, g: f64) -> Particles {
    let m = m1 + m2;
    let r = a * (1.0 + e);
    let v = (g * m * (1.0 - e) / (a * (1.0 + e))).sqrt();
    let (rel_x, rel_v) = (DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, v, 0.0));
    let mut p = Particles::with_capacity(2);
    p.push(m1, -(m2 / m) * rel_x, -(m2 / m) * rel_v);
    p.push(m2, (m1 / m) * rel_x, (m1 / m) * rel_v);
    p
}

/// A hierarchical triple: an inner binary (m₁, m₂) and an outer body m₃
/// orbiting the inner pair's center of mass, inclined by `inclination`
/// (radians, about the x axis). Returned in the center-of-mass frame.
#[allow(clippy::too_many_arguments)]
pub fn hierarchical_triple(
    (m1, m2, m3): (f64, f64, f64),
    (a_in, e_in): (f64, f64),
    (a_out, e_out): (f64, f64),
    inclination: f64,
    g: f64,
) -> Particles {
    let inner = binary(m1, m2, a_in, e_in, g);
    let outer = binary(m1 + m2, m3, a_out, e_out, g);
    let rot = DQuat::from_rotation_x(inclination);

    let mut p = Particles::with_capacity(3);
    p.extend_shifted(&inner, rot * outer.pos[0], rot * outer.vel[0]);
    p.push(m3, rot * outer.pos[1], rot * outer.vel[1]);
    p.to_com_frame();
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_from_elements_has_the_requested_orbit() {
        let (mu, a, e) = (3.0, 2.0, 0.9);
        let angles = (0.7, 1.9, -2.4);
        for m in [0.0, 0.3, 3.0, 6.0] {
            let (r, v) = state_from_elements(mu, a, e, angles, m);
            let el = Elements::from_state(r, v, mu);
            assert!(
                (el.a - a).abs() < 1e-11 && (el.e - e).abs() < 1e-11,
                "{el:?}"
            );
            assert!((el.inclination - 0.7).abs() < 1e-12);
        }
        // Mean anomaly 0 is the pericenter, along R(Ω, i, ω) x̂.
        let (r, _) = state_from_elements(mu, a, e, angles, 0.0);
        assert!((r.length() - a * (1.0 - e)).abs() < 1e-12);
    }

    #[test]
    fn binary_round_trips_through_elements() {
        let p = binary(0.7, 0.3, 1.5, 0.6, 1.0);
        let el = Elements::of_pair(&p, 0, 1, 1.0);
        assert!((el.a - 1.5).abs() < 1e-12, "{el:?}");
        assert!((el.e - 0.6).abs() < 1e-12, "{el:?}");
        assert!((el.period - period(1.5, 1.0)).abs() < 1e-12);
        let (x, v) = p.center_of_mass();
        assert!(x.length() < 1e-15 && v.length() < 1e-15);
    }

    #[test]
    fn triple_has_requested_inner_and_outer_orbits() {
        let p = hierarchical_triple((0.5, 0.4, 0.3), (1.0, 0.2), (8.0, 0.2), 0.5, 1.0);
        let inner = Elements::of_pair(&p, 0, 1, 1.0);
        assert!((inner.a - 1.0).abs() < 1e-12 && (inner.e - 0.2).abs() < 1e-12);
        assert!(inner.inclination.abs() < 1e-12);

        // Outer orbit: third body relative to the inner pair's center of mass.
        let m12 = p.mass[0] + p.mass[1];
        let x12 = (p.mass[0] * p.pos[0] + p.mass[1] * p.pos[1]) / m12;
        let v12 = (p.mass[0] * p.vel[0] + p.mass[1] * p.vel[1]) / m12;
        let outer = Elements::from_state(p.pos[2] - x12, p.vel[2] - v12, m12 + p.mass[2]);
        assert!((outer.a - 8.0).abs() < 1e-12 && (outer.e - 0.2).abs() < 1e-12);
        assert!((outer.inclination - 0.5).abs() < 1e-12);
    }
}
