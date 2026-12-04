//! Pure-physics core for the astrophysics sandbox.
//!
//! Everything here runs in `f64` on the CPU, has no GPU dependencies, and is
//! tested natively with `cargo test`. Units are N-body units (G = M = 1)
//! unless a function says otherwise.

pub mod ic;
pub mod rng;

/// A set of particles in structure-of-arrays layout.
#[derive(Clone, Debug, Default)]
pub struct Particles {
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub mass: Vec<f64>,
}

impl Particles {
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
    pub fn center_of_mass(&self) -> ([f64; 3], [f64; 3]) {
        let m = self.total_mass();
        let mut x = [0.0; 3];
        let mut v = [0.0; 3];
        for i in 0..self.len() {
            for k in 0..3 {
                x[k] += self.mass[i] * self.pos[i][k];
                v[k] += self.mass[i] * self.vel[i][k];
            }
        }
        (x.map(|c| c / m), v.map(|c| c / m))
    }

    /// Shift positions and velocities into the center-of-mass frame.
    pub fn to_com_frame(&mut self) {
        let (x, v) = self.center_of_mass();
        for i in 0..self.len() {
            for k in 0..3 {
                self.pos[i][k] -= x[k];
                self.vel[i][k] -= v[k];
            }
        }
    }

    pub fn kinetic_energy(&self) -> f64 {
        (0..self.len())
            .map(|i| 0.5 * self.mass[i] * norm2(self.vel[i]))
            .sum()
    }

    /// Unsoftened gravitational potential energy by direct summation, O(N²).
    pub fn potential_energy(&self, g: f64) -> f64 {
        let mut w = 0.0;
        for i in 0..self.len() {
            for j in (i + 1)..self.len() {
                let d = sub(self.pos[i], self.pos[j]);
                w -= g * self.mass[i] * self.mass[j] / norm2(d).sqrt();
            }
        }
        w
    }
}

#[inline]
pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn norm2(a: [f64; 3]) -> f64 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}
