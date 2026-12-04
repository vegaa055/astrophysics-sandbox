//! Conserved quantities and how far a run has drifted from them.

use glam::DVec3;

use crate::System;

/// Conserved quantities of a system at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Invariants {
    pub time: f64,
    pub kinetic: f64,
    pub potential: f64,
    /// Post-Newtonian correction to the energy (0 for Newtonian gravity).
    pub relativistic: f64,
    pub momentum: DVec3,
    pub angular_momentum: DVec3,
    pub com_pos: DVec3,
    pub com_vel: DVec3,
}

impl Invariants {
    pub fn measure(sys: &System) -> Self {
        let p = &sys.particles;
        let (com_pos, com_vel) = p.center_of_mass();
        Self {
            time: sys.time,
            kinetic: sys.kinetic_energy(),
            potential: sys.potential_energy(),
            relativistic: sys.relativistic_energy(),
            momentum: p.momentum(),
            angular_momentum: p.angular_momentum(),
            com_pos,
            com_vel,
        }
    }

    pub fn energy(&self) -> f64 {
        self.kinetic + self.potential + self.relativistic
    }

    /// Virial ratio 2K/|W| (1 in equilibrium).
    pub fn virial_ratio(&self) -> f64 {
        2.0 * self.kinetic / self.potential.abs()
    }
}

/// Errors of `now` relative to an initial `base` measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drift {
    /// |ΔE / E₀|.
    pub energy: f64,
    /// |ΔL| / max(|L₀|, scale), where scale keeps this finite when L₀ ≈ 0.
    pub angular_momentum: f64,
    /// |ΔP| / (M · velocity scale).
    pub momentum: f64,
    /// Distance of the center of mass from its uniform-motion path.
    pub com: f64,
}

impl Drift {
    pub fn between(base: &Invariants, now: &Invariants, total_mass: f64) -> Self {
        let e0 = base.energy();
        let v_scale = (2.0 * base.kinetic.abs().max(base.potential.abs()) / total_mass).sqrt();
        let l_scale = base
            .angular_momentum
            .length()
            .max(total_mass * v_scale * 1.0);
        let expected_com = base.com_pos + base.com_vel * (now.time - base.time);
        Self {
            energy: ((now.energy() - e0) / e0).abs(),
            angular_momentum: (now.angular_momentum - base.angular_momentum).length() / l_scale,
            momentum: (now.momentum - base.momentum).length() / (total_mass * v_scale),
            com: (now.com_pos - expected_com).length(),
        }
    }
}
