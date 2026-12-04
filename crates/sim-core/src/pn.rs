//! Post-Newtonian gravity for compact bodies: black holes, and stars close
//! to one.
//!
//! * **1PN** — the Einstein–Infeld–Hoffmann (EIH) equations in harmonic
//!   coordinates, for any number of bodies. They add the leading
//!   relativistic corrections, O(v²/c²) relative to Newton: pericenters
//!   advance by Δω = 6πGM / (c² a (1 − e²)) per orbit.
//! * **2.5PN** — radiation reaction: the back-reaction of gravitational-wave
//!   emission, O(v⁵/c⁵), applied to every pair with the two-body expression
//!   of Iyer & Will (1993) (harmonic gauge, as in Blanchet 2014, eq. 219).
//!   Binaries lose energy as the quadrupole formula says, shrink and
//!   circularise (Peters 1964).
//!
//! The 2PN terms are left out, so 2.5PN orbits are right in their energy
//! loss but carry O(v⁴/c⁴) errors in their conservative motion.
//!
//! Pairs that come within `merge_radius` gravitational radii of each other
//! are merged into one body ([`System::merge_close_pairs`](crate::System)):
//! the post-Newtonian series is no use any more by then.

use glam::DVec3;

use crate::System;

/// Which post-Newtonian terms a [`System`] includes, and its speed of light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relativity {
    /// Speed of light in simulation units.
    pub c: f64,
    /// Conservative 1PN terms (EIH).
    pub pn1: bool,
    /// 2.5PN radiation reaction.
    pub pn25: bool,
    /// Pairs closer than this many gravitational radii G(m₁ + m₂)/c² merge
    /// (0: never).
    pub merge_radius: f64,
}

impl Relativity {
    /// 1PN only, no merging.
    pub const fn pn1(c: f64) -> Self {
        Self {
            c,
            pn1: true,
            pn25: false,
            merge_radius: 0.0,
        }
    }

    /// 1PN and 2.5PN, merging pairs within 6 G(m₁ + m₂)/c².
    pub const fn inspiral(c: f64) -> Self {
        Self {
            c,
            pn1: true,
            pn25: true,
            merge_radius: 6.0,
        }
    }

    /// Does anything beyond Newtonian gravity act?
    pub fn is_active(&self) -> bool {
        self.pn1 || self.pn25
    }
}

/// Add the post-Newtonian accelerations of bodies with masses `m` at `pos`,
/// `vel` to `acc`, which must hold their Newtonian accelerations (used in
/// the EIH terms). Separations are softened like the Newtonian forces.
pub fn add_accelerations(
    sys: &System,
    rel: &Relativity,
    pos: &[DVec3],
    vel: &[DVec3],
    acc: &mut [DVec3],
) {
    let (g, m) = (sys.g, &sys.particles.mass);
    let eps2 = sys.softening * sys.softening;
    let n = pos.len();
    let c2 = rel.c * rel.c;
    if rel.pn1 {
        let newton = acc.to_vec();
        // φ_i = Σ_{k≠i} G m_k / r_ik.
        let mut phi = vec![0.0; n];
        for i in 0..n {
            for k in (i + 1)..n {
                let r = ((pos[k] - pos[i]).length_squared() + eps2).sqrt();
                phi[i] += g * m[k] / r;
                phi[k] += g * m[i] / r;
            }
        }
        for i in 0..n {
            let vi = vel[i];
            let mut a = DVec3::ZERO;
            for j in (0..n).filter(|&j| j != i) {
                let vj = vel[j];
                let d = pos[j] - pos[i];
                let r2 = d.length_squared() + eps2;
                let r = r2.sqrt();
                let n_ij = -d / r;
                let gm = g * m[j];
                let bracket =
                    -4.0 * phi[i] - phi[j] + vi.length_squared() + 2.0 * vj.length_squared()
                        - 4.0 * vi.dot(vj)
                        - 1.5 * n_ij.dot(vj).powi(2)
                        + 0.5 * d.dot(newton[j]);
                a += (gm / r2) * (bracket * (d / r) + n_ij.dot(4.0 * vi - 3.0 * vj) * (vi - vj));
                a += (3.5 * gm / r) * newton[j];
            }
            acc[i] += a / c2;
        }
    }
    if rel.pn25 {
        let c5 = c2 * c2 * rel.c;
        for i in 0..n {
            for j in (i + 1)..n {
                let mt = m[i] + m[j];
                if mt <= 0.0 {
                    continue;
                }
                let x = pos[i] - pos[j];
                let r = (x.length_squared() + eps2).sqrt();
                let nv = x / r;
                let v = vel[i] - vel[j];
                let (v2, rdot) = (v.length_squared(), nv.dot(v));
                let (gm, nu) = (g * mt, m[i] * m[j] / (mt * mt));
                let k = 1.6 * nu * gm * gm / (c5 * r * r * r);
                let rel_acc =
                    k * ((3.0 * v2 + (17.0 / 3.0) * gm / r) * rdot * nv - (v2 + 3.0 * gm / r) * v);
                acc[i] += (m[j] / mt) * rel_acc;
                acc[j] -= (m[i] / mt) * rel_acc;
            }
        }
    }
}

/// The 1PN part of the conserved energy of the EIH equations (from the EIH
/// Lagrangian, Landau & Lifshitz §106), to add to the Newtonian K + W:
///
/// (1/c²) [ Σ ⅜ m v⁴ + Σ_{a<b} (G m_a m_b / r)(³⁄₂(v_a² + v_b²) − ⁷⁄₂ v_a·v_b
///          − ½ (n·v_a)(n·v_b)) + ½ Σ_a m_a φ_a² ]
pub fn energy_1pn(sys: &System, c: f64) -> f64 {
    let p = &sys.particles;
    let (g, m) = (sys.g, &p.mass);
    let eps2 = sys.softening * sys.softening;
    let n = p.len();
    let mut phi = vec![0.0; n];
    let mut e = 0.0;
    for a in 0..n {
        let (va, xa) = (p.vel[a], p.pos[a]);
        e += 0.375 * m[a] * va.length_squared().powi(2);
        for b in (a + 1)..n {
            let vb = p.vel[b];
            let d = p.pos[b] - xa;
            let r = (d.length_squared() + eps2).sqrt();
            let nv = d / r;
            phi[a] += g * m[b] / r;
            phi[b] += g * m[a] / r;
            e += (g * m[a] * m[b] / r)
                * (1.5 * (va.length_squared() + vb.length_squared())
                    - 3.5 * va.dot(vb)
                    - 0.5 * nv.dot(va) * nv.dot(vb));
        }
    }
    e += 0.5 * (0..n).map(|a| m[a] * phi[a] * phi[a]).sum::<f64>();
    e / (c * c)
}

/// The momentum the EIH equations conserve (to O(1/c⁴)):
///
/// P = Σ m_a v_a (1 + v_a²/2c² − ½ φ_a/c²) − (1/2c²) Σ_a Σ_{b≠a} (G m_a m_b / r_ab)(n_ab·v_a) n_ab
///
/// with φ_a = Σ_{b≠a} G m_b / r_ab. The Newtonian Σ m v oscillates by
/// O(v²/c²) around it along a relativistic orbit.
pub fn momentum_1pn(sys: &System, c: f64) -> DVec3 {
    let p = &sys.particles;
    let (g, m) = (sys.g, &p.mass);
    let eps2 = sys.softening * sys.softening;
    let c2 = c * c;
    let mut total = DVec3::ZERO;
    for a in 0..p.len() {
        let va = p.vel[a];
        let mut phi = 0.0;
        let mut cross = DVec3::ZERO;
        for b in (0..p.len()).filter(|&b| b != a) {
            let d = p.pos[a] - p.pos[b];
            let r = (d.length_squared() + eps2).sqrt();
            let n = d / r;
            phi += g * m[b] / r;
            cross += (g * m[a] * m[b] / r) * n.dot(va) * n;
        }
        total +=
            m[a] * va * (1.0 + (0.5 * va.length_squared() - 0.5 * phi) / c2) - 0.5 * cross / c2;
    }
    total
}

/// Pericenter advance per orbit at 1PN, radians: 6πGM / (c² a (1 − e²)),
/// with `gm` = G(m₁ + m₂).
pub fn precession_per_orbit(gm: f64, c: f64, a: f64, e: f64) -> f64 {
    6.0 * std::f64::consts::PI * gm / (c * c * a * (1.0 - e * e))
}

/// Orbit-averaged shrinking of a binary's semi-major axis by
/// gravitational-wave emission (Peters 1964), da/dt:
/// −(64/5) G³ m₁ m₂ (m₁ + m₂) / (c⁵ a³) · (1 + 73/24 e² + 37/96 e⁴) / (1 − e²)^{7/2}.
pub fn peters_dadt(g: f64, c: f64, m1: f64, m2: f64, a: f64, e: f64) -> f64 {
    let e2 = e * e;
    let f = (1.0 + 73.0 / 24.0 * e2 + 37.0 / 96.0 * e2 * e2) / (1.0 - e2).powf(3.5);
    -64.0 / 5.0 * g.powi(3) * m1 * m2 * (m1 + m2) / (c.powi(5) * a.powi(3)) * f
}

/// Orbit-averaged gravitational-wave luminosity of a Kepler binary (Peters &
/// Mathews 1963): (32/5) G⁴ m₁² m₂² (m₁ + m₂) / (c⁵ a⁵) · f(e).
pub fn peters_luminosity(g: f64, c: f64, m1: f64, m2: f64, a: f64, e: f64) -> f64 {
    let e2 = e * e;
    let f = (1.0 + 73.0 / 24.0 * e2 + 37.0 / 96.0 * e2 * e2) / (1.0 - e2).powf(3.5);
    32.0 / 5.0 * g.powi(4) * (m1 * m2).powi(2) * (m1 + m2) / (c.powi(5) * a.powi(5)) * f
}

/// Measures the apsidal precession of a pair of bodies: the direction of
/// the (Newtonian, osculating) Runge–Lenz vector at every apocenter passage,
/// and the angle it turned through since the one before. Sampling at the
/// same orbital phase each time removes the O(v²/c²) wobble of the
/// osculating elements within an orbit, leaving the secular advance.
#[derive(Clone, Debug)]
pub struct ApsisTracker {
    pub pair: (usize, usize),
    /// r·v, Runge–Lenz vector and time at the last update.
    prev: Option<(f64, DVec3, f64)>,
    last: Option<DVec3>,
    /// Advance of the pericenter between successive apocenters, radians
    /// (positive in the sense of the orbital motion).
    pub shifts: Vec<f64>,
    /// Times of the apocenter passages.
    pub passages: Vec<f64>,
}

impl ApsisTracker {
    pub fn new(pair: (usize, usize)) -> Self {
        Self {
            pair,
            prev: None,
            last: None,
            shifts: Vec::new(),
            passages: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.pair);
    }

    /// Call after every integration step.
    pub fn update(&mut self, sys: &System) {
        let (i, j) = self.pair;
        let p = &sys.particles;
        if i.max(j) >= p.len() {
            return;
        }
        let (x, v) = (p.pos[j] - p.pos[i], p.vel[j] - p.vel[i]);
        let mu = sys.g * (p.mass[i] + p.mass[j]);
        let h = x.cross(v);
        let lenz = v.cross(h) / mu - x.normalize_or_zero();
        let s = x.dot(v);
        if let Some((s0, lenz0, t0)) = self.prev
            && s0 > 0.0
            && s <= 0.0
        {
            // Apocenter between the two updates: interpolate to r·v = 0.
            let f = s0 / (s0 - s);
            let dir = lenz0.lerp(lenz, f);
            if let Some(last) = self.last {
                let axis = h.normalize_or_zero();
                self.shifts
                    .push(last.cross(dir).dot(axis).atan2(last.dot(dir)));
            }
            self.last = Some(dir);
            self.passages.push(t0 + f * (sys.time - t0));
        }
        self.prev = Some((s, lenz, sys.time));
    }

    /// Mean advance per orbit so far, radians.
    pub fn mean_shift(&self) -> Option<f64> {
        (!self.shifts.is_empty())
            .then(|| self.shifts.iter().sum::<f64>() / self.shifts.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrators::IntegratorKind;
    use crate::kepler::{self, Elements};
    use crate::{Particles, Simulation};

    /// The equations reduce to the harmonic-gauge Schwarzschild test-particle
    /// acceleration around a heavy body at rest.
    #[test]
    fn test_particle_limit_matches_schwarzschild() {
        let c = 7.0;
        let mut p = Particles::default();
        p.push(1.0, DVec3::ZERO, DVec3::ZERO);
        let (x, v) = (DVec3::new(3.0, 1.0, -0.5), DVec3::new(0.1, 0.45, 0.2));
        p.push(1e-12, x, v);
        let sys = System::new(p).with_relativity(Relativity::pn1(c));
        let mut acc = vec![DVec3::ZERO; 2];
        sys.accelerations(&sys.particles.pos, &sys.particles.vel, &mut acc);
        let r = x.length();
        let n = x / r;
        let expect = -(1.0 / (r * r))
            * ((1.0 - 4.0 / (c * c * r) + v.length_squared() / (c * c)) * n
                - 4.0 * n.dot(v) * v / (c * c));
        assert!((acc[1] - expect).length() < 1e-12, "{} vs {expect}", acc[1]);
    }

    /// EIH conserves its 1PN energy and momentum up to O(v⁴/c⁴): in an
    /// unequal triple the Newtonian K + W and Σ m v wander at O(v²/c²), the
    /// 1PN quantities only at O(v⁴/c⁴), so doubling c cuts their errors
    /// about sixteenfold (the Newtonian ones fourfold).
    #[test]
    fn eih_conserves_the_1pn_energy_and_momentum() {
        let run = |c: f64| {
            let p = kepler::hierarchical_triple((1.0, 0.6, 0.4), (1.0, 0.5), (5.0, 0.2), 0.6, 1.0);
            let sys = System::new(p).with_relativity(Relativity::pn1(c));
            let newton = |s: &System| s.kinetic_energy() + s.potential_energy();
            let (e0, n0, p0) = (sys.total_energy(), newton(&sys), momentum_1pn(&sys, c));
            let mut sim = Simulation::new(sys, IntegratorKind::Hermite, 0.004);
            let mut worst = [0.0f64; 4];
            while sim.system.time < 60.0 {
                sim.step();
                let s = &sim.system;
                let errors = [
                    ((s.total_energy() - e0) / e0).abs(),
                    ((newton(s) - n0) / n0).abs(),
                    (momentum_1pn(s, c) - p0).length(),
                    s.particles.momentum().length(),
                ];
                for (w, e) in worst.iter_mut().zip(errors) {
                    *w = w.max(e);
                }
            }
            worst
        };
        let (w40, w80) = (run(40.0), run(80.0));
        assert!(
            w40[0] < w40[1] / 100.0,
            "1PN energy error {} vs Newtonian {}",
            w40[0],
            w40[1]
        );
        let fall: Vec<f64> = (0..4).map(|k| w40[k] / w80[k]).collect();
        for (k, what) in [(0, "1PN energy"), (2, "1PN momentum")] {
            assert!(
                (12.0..20.0).contains(&fall[k]),
                "{what} error fell {}x, not ~16x",
                fall[k]
            );
        }
        for (k, what) in [(1, "Newtonian energy"), (3, "Newtonian momentum")] {
            assert!(
                (3.5..4.5).contains(&fall[k]),
                "{what} fell {}x, not ~4x",
                fall[k]
            );
        }
    }

    fn measured_precession(p: Particles, c: f64, orbits: usize) -> (f64, f64) {
        let el = Elements::of_pair(&p, 0, 1, 1.0);
        let gm = p.mass[0] + p.mass[1];
        let sys = System::new(p).with_relativity(Relativity::pn1(c));
        let mut sim = Simulation::new(sys, IntegratorKind::Hermite, 0.004);
        let mut tracker = ApsisTracker::new((0, 1));
        while tracker.shifts.len() < orbits {
            sim.step();
            tracker.update(&sim.system);
        }
        (
            tracker.mean_shift().unwrap(),
            precession_per_orbit(gm, c, el.a, el.e),
        )
    }

    /// The pericenter advance of an eccentric binary, test-particle and
    /// equal-mass alike, is 6πGM/(c²a(1 − e²)) per orbit.
    #[test]
    fn binary_pericenter_advances_as_predicted() {
        for (m1, m2) in [(1.0, 1e-9), (0.5, 0.5)] {
            let (got, want) = measured_precession(kepler::binary(m1, m2, 1.0, 0.7, 1.0), 200.0, 4);
            assert!(
                ((got - want) / want).abs() < 5e-3,
                "m = ({m1}, {m2}): {got} vs {want} rad/orbit"
            );
        }
    }

    /// A circular binary shrinks at the Peters rate, and an eccentric one
    /// radiates the Peters–Mathews luminosity on average.
    #[test]
    fn radiation_reaction_matches_peters() {
        let (m1, m2, c) = (0.6, 0.4, 20.0);
        let rel = Relativity {
            pn1: false,
            ..Relativity::inspiral(c)
        };
        let newton = |s: &System| s.kinetic_energy() + s.potential_energy();

        // Circular: a(t) and E(t) over four periods.
        let p = kepler::binary(m1, m2, 1.0, 0.0, 1.0);
        let el0 = Elements::of_pair(&p, 0, 1, 1.0);
        let sys = System::new(p).with_relativity(rel);
        let e0 = newton(&sys);
        let mut sim = Simulation::new(sys, IntegratorKind::Hermite, 0.004);
        let t = 4.0 * el0.period;
        sim.advance(t, usize::MAX);
        let s = &sim.system;
        let el1 = Elements::of_pair(&s.particles, 0, 1, 1.0);
        let dadt = (el1.a - el0.a) / s.time;
        let want = peters_dadt(1.0, c, m1, m2, 1.0, 0.0);
        assert!(
            ((dadt - want) / want).abs() < 0.02,
            "da/dt {dadt} vs Peters {want}"
        );
        let rate = (newton(s) - e0) / s.time;
        let want = -peters_luminosity(1.0, c, m1, m2, 1.0, 0.0);
        assert!(
            ((rate - want) / want).abs() < 0.02,
            "circular dE/dt {rate} vs {want}"
        );

        // Eccentric: Newtonian energy at successive apocenters (the Schott
        // terms cancel over whole orbits).
        let p = kepler::binary(m1, m2, 1.0, 0.5, 1.0);
        let sys = System::new(p).with_relativity(rel);
        let mut sim = Simulation::new(sys, IntegratorKind::Hermite, 0.004);
        let mut tracker = ApsisTracker::new((0, 1));
        let mut samples = Vec::new();
        while samples.len() < 4 {
            let n = tracker.passages.len();
            sim.step();
            tracker.update(&sim.system);
            if tracker.passages.len() > n {
                let s = &sim.system;
                samples.push((
                    s.time,
                    newton(s),
                    Elements::of_pair(&s.particles, 0, 1, 1.0),
                ));
            }
        }
        let (t0, e0, _) = samples[0];
        let (t1, e1, _) = samples[3];
        let el = samples[1].2;
        let rate = (e1 - e0) / (t1 - t0);
        let want = -peters_luminosity(1.0, c, m1, m2, el.a, el.e);
        assert!(
            ((rate - want) / want).abs() < 0.02,
            "e = 0.5: dE/dt {rate} vs Peters {want}"
        );
    }
}
