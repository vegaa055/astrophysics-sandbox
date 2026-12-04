use glam::DVec3;

use crate::Particles;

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
}

impl System {
    pub fn new(particles: Particles) -> Self {
        Self {
            particles,
            time: 0.0,
            g: 1.0,
            softening: 0.0,
        }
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

    /// Accelerations at positions `pos` by direct pairwise summation, O(N²).
    ///
    /// Each pair is visited once and applied with equal and opposite sign,
    /// so total momentum is conserved to rounding error.
    pub fn accelerations(&self, pos: &[DVec3], acc: &mut [DVec3]) {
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
    }

    /// Accelerations and jerks (da/dt) at the given positions and velocities.
    ///
    /// j_i = G Σ m_j [ v_ij / r³ − 3 (r_ij·v_ij) r_ij / r⁵ ]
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

    pub fn total_energy(&self) -> f64 {
        self.kinetic_energy() + self.potential_energy()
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
        sys.accelerations(&p.pos, &mut a2);
        for i in 0..n {
            assert!((a[i] - a2[i]).length() <= 1e-14 * a[i].length().max(1.0));
        }

        // Jerk equals the time derivative of acceleration along the motion.
        let h = 1e-6;
        let fwd: Vec<DVec3> = (0..n).map(|i| p.pos[i] + h * p.vel[i]).collect();
        let bwd: Vec<DVec3> = (0..n).map(|i| p.pos[i] - h * p.vel[i]).collect();
        let (mut af, mut ab) = (vec![DVec3::ZERO; n], vec![DVec3::ZERO; n]);
        sys.accelerations(&fwd, &mut af);
        sys.accelerations(&bwd, &mut ab);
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
