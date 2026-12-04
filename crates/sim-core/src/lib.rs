//! Pure-physics core for the astrophysics sandbox.
//!
//! Everything here runs in `f64` on the CPU, has no GPU dependencies, and is
//! tested natively with `cargo test`. Units are N-body units (G = 1) unless a
//! function says otherwise.
//!
//! * [`System`]: particles plus G, softening and time; force kernels.
//! * [`integrators`]: leapfrog, velocity Verlet, RK4, Yoshida 4, Hermite 4.
//! * [`Simulation`]: a system, an integrator and conservation diagnostics.
//! * [`presets`]: multi-star scenarios (figure-eight, Pythagorean, …).
//! * [`pn`]: post-Newtonian corrections (1PN EIH, 2.5PN radiation reaction).
//! * [`kerr`]: Kerr black holes and the reference null-geodesic tracer.

pub mod diagnostics;
pub mod ic;
pub mod integrators;
pub mod kepler;
pub mod kerr;
pub mod pn;
pub mod presets;
pub mod rng;
mod sim;
mod system;

pub use glam::DVec3;
pub use integrators::{Integrator, IntegratorKind};
pub use sim::{Merge, Simulation};
pub use system::System;

/// A set of particles in structure-of-arrays layout.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Particles {
    pub pos: Vec<DVec3>,
    pub vel: Vec<DVec3>,
    pub mass: Vec<f64>,
}

impl Particles {
    pub fn with_capacity(n: usize) -> Self {
        Self {
            pos: Vec::with_capacity(n),
            vel: Vec::with_capacity(n),
            mass: Vec::with_capacity(n),
        }
    }

    pub fn push(&mut self, mass: f64, pos: DVec3, vel: DVec3) {
        self.mass.push(mass);
        self.pos.push(pos);
        self.vel.push(vel);
    }

    /// Append all particles of `other`, shifted by `dx`, `dv`.
    pub fn extend_shifted(&mut self, other: &Particles, dx: DVec3, dv: DVec3) {
        for i in 0..other.len() {
            self.push(other.mass[i], other.pos[i] + dx, other.vel[i] + dv);
        }
    }

    /// Remove particle `i`, keeping the others in order.
    pub fn remove(&mut self, i: usize) {
        self.mass.remove(i);
        self.pos.remove(i);
        self.vel.remove(i);
    }

    pub fn len(&self) -> usize {
        self.mass.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mass.is_empty()
    }

    pub fn total_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    /// Mass-weighted mean position and velocity.
    pub fn center_of_mass(&self) -> (DVec3, DVec3) {
        let m = self.total_mass();
        let (mut x, mut v) = (DVec3::ZERO, DVec3::ZERO);
        for i in 0..self.len() {
            x += self.mass[i] * self.pos[i];
            v += self.mass[i] * self.vel[i];
        }
        (x / m, v / m)
    }

    /// Shift positions and velocities into the center-of-mass frame.
    pub fn to_com_frame(&mut self) {
        let (x, v) = self.center_of_mass();
        self.pos.iter_mut().for_each(|p| *p -= x);
        self.vel.iter_mut().for_each(|u| *u -= v);
    }

    pub fn kinetic_energy(&self) -> f64 {
        (0..self.len())
            .map(|i| 0.5 * self.mass[i] * self.vel[i].length_squared())
            .sum()
    }

    pub fn momentum(&self) -> DVec3 {
        (0..self.len()).map(|i| self.mass[i] * self.vel[i]).sum()
    }

    /// Angular momentum about the origin.
    pub fn angular_momentum(&self) -> DVec3 {
        (0..self.len())
            .map(|i| self.mass[i] * self.pos[i].cross(self.vel[i]))
            .sum()
    }
}
