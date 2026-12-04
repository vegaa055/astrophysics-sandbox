use glam::DVec3;

use crate::Particles;
use crate::pn::{self, Relativity};

/// Particles plus the physical constants and clock of a gravitating system.
#[derive(Clone, Debug)]
pub struct System {
    pub particles: Particles,
    /// Simulation time.
    pub time: f64,
    /// Gravitational constant.
    pub g: f64,
    /// Plummer softening length ε: forces use r² + ε² in place of r².
    pub softening: f64,
    /// Post-Newtonian terms, if any ([`pn`]).
    pub relativity: Option<Relativity>,
}

impl System {
    pub fn new(particles: Particles) -> Self {
        Self {
            particles,
            time: 0.0,
            g: 1.0,
            softening: 0.0,
            relativity: None,
        }
    }

    pub fn with_g(mut self, g: f64) -> Self {
        self.g = g;
        self
    }

    pub fn with_relativity(mut self, rel: Relativity) -> Self {
        self.relativity = Some(rel);
        self
    }

    /// The active post-Newtonian terms (None when there are none).
    pub fn active_relativity(&self) -> Option<&Relativity> {
        self.relativity.as_ref().filter(|r| r.is_active())
    }

    /// Do the forces depend on velocities (post-Newtonian terms)?
    pub fn velocity_dependent(&self) -> bool {
        self.active_relativity().is_some()
    }

    pub fn with_softening(mut self, eps: f64) -> Self {
        self.softening = eps;
        self
    }

    pub fn len(&self) -> usize {
        self.particles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// Accelerations at positions `pos` and velocities `vel` by direct
    /// pairwise summation, O(N²). Velocities only matter with
    /// post-Newtonian terms.
    ///
    /// Newtonian pairs are visited once and applied with equal and opposite
    /// sign, so total momentum is conserved to rounding error.
    pub fn accelerations(&self, pos: &[DVec3], vel: &[DVec3], acc: &mut [DVec3]) {
        let m = &self.particles.mass;
        let eps2 = self.softening * self.softening;
        acc.fill(DVec3::ZERO);
        for i in 0..pos.len() {
            for j in (i + 1)..pos.len() {
                let d = pos[j] - pos[i];
                let r2 = d.length_squared() + eps2;
                let inv_r3 = self.g / (r2 * r2.sqrt());
                acc[i] += (m[j] * inv_r3) * d;
                acc[j] -= (m[i] * inv_r3) * d;
            }
        }
        if let Some(rel) = self.active_relativity() {
            pn::add_accelerations(self, rel, pos, vel, acc);
        }
    }

    /// Accelerations and jerks (da/dt) at the given positions and velocities.
    ///
    /// j_i = G Σ m_j [ v_ij / r³ − 3 (r_ij·v_ij) r_ij / r⁵ ]
    ///
    /// Post-Newtonian terms are included in the accelerations but not the
    /// jerks: they are small, so the Hermite corrector stays accurate.
    pub fn acc_jerk(&self, pos: &[DVec3], vel: &[DVec3], acc: &mut [DVec3], jerk: &mut [DVec3]) {
        let m = &self.particles.mass;
        let eps2 = self.softening * self.softening;
        acc.fill(DVec3::ZERO);
        jerk.fill(DVec3::ZERO);
        for i in 0..pos.len() {
            for j in (i + 1)..pos.len() {
                let d = pos[j] - pos[i];
                let dv = vel[j] - vel[i];
                let r2 = d.length_squared() + eps2;
                let inv_r2 = 1.0 / r2;
                let inv_r3 = self.g * inv_r2 * inv_r2.sqrt();
                let a = inv_r3 * d;
                let jk = inv_r3 * dv - (3.0 * d.dot(dv) * inv_r2) * a;
                acc[i] += m[j] * a;
                acc[j] -= m[i] * a;
                jerk[i] += m[j] * jk;
                jerk[j] -= m[i] * jk;
            }
        }
        if let Some(rel) = self.active_relativity() {
            pn::add_accelerations(self, rel, pos, vel, acc);
        }
    }

    pub fn kinetic_energy(&self) -> f64 {
        self.particles.kinetic_energy()
    }

    /// Potential energy, softened consistently with the forces.
    pub fn potential_energy(&self) -> f64 {
        let p = &self.particles;
        let eps2 = self.softening * self.softening;
        let mut w = 0.0;
        for i in 0..p.len() {
            for j in (i + 1)..p.len() {
                let r2 = (p.pos[j] - p.pos[i]).length_squared() + eps2;
                w -= self.g * p.mass[i] * p.mass[j] / r2.sqrt();
            }
        }
        w
    }

    /// The 1PN correction to the energy (0 without 1PN terms), so that
    /// [`total_energy`](Self::total_energy) is what the equations conserve.
    pub fn relativistic_energy(&self) -> f64 {
        match self.active_relativity() {
            Some(rel) if rel.pn1 => pn::energy_1pn(self, rel.c),
            _ => 0.0,
        }
    }

    pub fn total_energy(&self) -> f64 {
        self.kinetic_energy() + self.potential_energy() + self.relativistic_energy()
    }

    /// Merge the closest pair within its merge radius (see
    /// [`Relativity::merge_radius`]) into one body at their center of mass
    /// with their total mass; returns the pair merged. The lower index
    /// survives; the higher one is removed. The merged body's velocity keeps
    /// the total momentum, the 1PN one ([`pn::momentum_1pn`]) when 1PN
    /// terms act. (Gravitational-wave recoil and the mass radiated away
    /// are ignored.)
    pub fn merge_close_pairs(&mut self) -> Option<(usize, usize)> {
        let rel = self.active_relativity()?;
        if rel.merge_radius <= 0.0 {
            return None;
        }
        let k = rel.merge_radius * self.g / (rel.c * rel.c);
        let p = &self.particles;
        let mut best: Option<(usize, usize, f64)> = None;
        for i in 0..p.len() {
            for j in (i + 1)..p.len() {
                let r = (p.pos[j] - p.pos[i]).length();
                let limit = k * (p.mass[i] + p.mass[j]);
                if r < limit && best.is_none_or(|b| r / limit < b.2) {
                    best = Some((i, j, r / limit));
                }
            }
        }
        let (i, j, _) = best?;
        let pn1_c = rel.pn1.then_some(rel.c);
        let before = pn1_c.map(|c| pn::momentum_1pn(self, c));
        let p = &mut self.particles;
        let m = p.mass[i] + p.mass[j];
        p.pos[i] = (p.mass[i] * p.pos[i] + p.mass[j] * p.pos[j]) / m;
        p.vel[i] = (p.mass[i] * p.vel[i] + p.mass[j] * p.vel[j]) / m;
        p.mass[i] = m;
        p.remove(j);
        if let (Some(c), Some(before)) = (pn1_c, before) {
            // P is nearly linear in the new velocity: a few fixed-point
            // corrections match it.
            for _ in 0..4 {
                let miss = before - pn::momentum_1pn(self, c);
                self.particles.vel[i] += miss / m;
            }
        }
        Some((i, j))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::plummer_sphere;

    #[test]
    fn momentum_sums_to_zero_and_jerk_matches_finite_difference() {
        let sys = System::new(plummer_sphere(64, 5)).with_softening(0.01);
        let p = &sys.particles;
        let n = p.len();
        let (mut a, mut j) = (vec![DVec3::ZERO; n], vec![DVec3::ZERO; n]);
        sys.acc_jerk(&p.pos, &p.vel, &mut a, &mut j);

        // Newton's third law: Σ m a = 0.
        let f: DVec3 = (0..n).map(|i| p.mass[i] * a[i]).sum();
        assert!(f.length() < 1e-14, "net force {f}");

        // acc_jerk and accelerations agree.
        let mut a2 = vec![DVec3::ZERO; n];
        sys.accelerations(&p.pos, &p.vel, &mut a2);
        for i in 0..n {
            assert!((a[i] - a2[i]).length() <= 1e-14 * a[i].length().max(1.0));
        }

        // Jerk equals the time derivative of acceleration along the motion.
        let h = 1e-6;
        let fwd: Vec<DVec3> = (0..n).map(|i| p.pos[i] + h * p.vel[i]).collect();
        let bwd: Vec<DVec3> = (0..n).map(|i| p.pos[i] - h * p.vel[i]).collect();
        let (mut af, mut ab) = (vec![DVec3::ZERO; n], vec![DVec3::ZERO; n]);
        sys.accelerations(&fwd, &p.vel, &mut af);
        sys.accelerations(&bwd, &p.vel, &mut ab);
        for i in 0..n {
            let fd = (af[i] - ab[i]) / (2.0 * h);
            assert!(
                (fd - j[i]).length() < 1e-5 * j[i].length().max(1.0),
                "particle {i}: finite difference {fd} vs jerk {}",
                j[i]
            );
        }
    }
}
