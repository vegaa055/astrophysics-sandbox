//! Initial-condition generators.
//!
//! * [`plummer_sphere`], [`uniform_sphere`]: star clusters.
//! * [`spherical`]: any spherical profile sampled from its isotropic
//!   distribution function (Eddington inversion), e.g. Hernquist bulges and halos.
//! * [`disk`]: exponential disks with velocities from the Jeans equations.
//! * [`galaxy`]: disk + bulge + halo galaxies, and two-galaxy encounters
//!   (self-consistent or Toomre-style restricted).

pub mod disk;
pub mod galaxy;
pub mod spherical;

use crate::{Particles, rng::Rng};

/// Sample an equal-mass Plummer sphere in Hénon (N-body) units:
/// G = 1, total mass M = 1, total energy E = -1/4 (virial radius 1),
/// which puts the Plummer scale radius at a = 3π/16.
///
/// Positions come from inverting the cumulative mass profile; speeds use the
/// von Neumann rejection method from Aarseth, Hénon & Wielen (1974).
/// Radii are truncated at `r_max_over_a · a` to avoid rare far-flung outliers.
/// The result is shifted into its center-of-mass frame.
pub fn plummer_sphere(n: usize, seed: u64) -> Particles {
    const R_MAX_OVER_A: f64 = 10.0;
    let a = 3.0 * std::f64::consts::PI / 16.0;
    let m = 1.0 / n as f64;
    let mut rng = Rng::new(seed);

    let mut p = Particles {
        pos: Vec::with_capacity(n),
        vel: Vec::with_capacity(n),
        mass: vec![m; n],
    };

    for _ in 0..n {
        // Radius: M(<r)/M = X  =>  r = a / sqrt(X^(-2/3) - 1)
        let r = loop {
            let x = rng.uniform();
            if x <= 0.0 {
                continue;
            }
            let r = a / (x.powf(-2.0 / 3.0) - 1.0).sqrt();
            if r < R_MAX_OVER_A * a {
                break r;
            }
        };
        let dir = rng.unit_vector();
        p.pos.push(r * dir);

        // Speed: v = q · v_esc, with q drawn from g(q) = q²(1 - q²)^(7/2).
        let v_esc = (2.0_f64).sqrt() * (1.0 + r * r / (a * a)).powf(-0.25) / a.sqrt();
        let q = loop {
            let q = rng.uniform();
            let g = q * q * (1.0 - q * q).powf(3.5);
            if rng.uniform() * 0.1 < g {
                break q;
            }
        };
        let vdir = rng.unit_vector();
        p.vel.push((q * v_esc) * vdir);
    }

    p.to_com_frame();
    p
}

/// Sample `n` equal-mass particles uniformly inside a sphere of `radius`
/// (total mass 1, G = 1), with isotropic Gaussian velocities scaled so the
/// virial ratio 2K/|W| equals `virial_ratio` (0 = cold, 1 = equilibrium for
/// the potential energy W = -3/(5R) of a uniform sphere). With a small
/// ratio this is the classic cold collapse: free-fall time
/// t_ff = (π/2)·sqrt(R³/2). Shifted into its center-of-mass frame.
pub fn uniform_sphere(n: usize, seed: u64, radius: f64, virial_ratio: f64) -> Particles {
    let m = 1.0 / n as f64;
    let mut rng = Rng::new(seed);
    // 2K = q|W| with K = (3/2)σ² (unit mass) and |W| = 3/(5R).
    let sigma = (virial_ratio.max(0.0) / (5.0 * radius)).sqrt();
    let mut p = Particles {
        pos: Vec::with_capacity(n),
        vel: Vec::with_capacity(n),
        mass: vec![m; n],
    };
    let mut rng_pos = Rng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
    for _ in 0..n {
        let r = radius * rng_pos.uniform().cbrt();
        p.pos.push(r * rng_pos.unit_vector());
        p.vel
            .push(sigma * crate::DVec3::new(rng.normal(), rng.normal(), rng.normal()));
    }
    p.to_com_frame();
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_particles() {
        let a = plummer_sphere(256, 1);
        let b = plummer_sphere(256, 1);
        assert_eq!(a.pos, b.pos);
        assert_eq!(a.vel, b.vel);
    }

    #[test]
    fn unit_mass_and_centered() {
        let p = plummer_sphere(4096, 3);
        assert_eq!(p.len(), 4096);
        assert!((p.total_mass() - 1.0).abs() < 1e-12);
        let (x, v) = p.center_of_mass();
        assert!(x.length() < 1e-12 && v.length() < 1e-12);
    }

    #[test]
    fn approximately_virialized() {
        // 2K / |W| should be close to 1; finite N and radial truncation
        // give a few percent of scatter.
        let p = plummer_sphere(4096, 11);
        let k = p.kinetic_energy();
        let w = crate::System::new(p.clone()).potential_energy();
        let q = 2.0 * k / w.abs();
        assert!((q - 1.0).abs() < 0.08, "virial ratio 2K/|W| = {q}");
        // Total energy should be near the Hénon-units value of -1/4.
        let e = k + w;
        assert!((e + 0.25).abs() < 0.03, "E = {e}");
    }

    #[test]
    fn uniform_sphere_has_the_requested_virial_ratio() {
        let p = uniform_sphere(4096, 5, 1.0, 0.5);
        assert!((p.total_mass() - 1.0).abs() < 1e-12);
        assert!(p.pos.iter().all(|x| x.length() <= 1.05));
        let k = p.kinetic_energy();
        let w = crate::System::new(p.clone()).potential_energy();
        let q = 2.0 * k / w.abs();
        assert!((q - 0.5).abs() < 0.05, "virial ratio 2K/|W| = {q}");
        assert!((w + 0.6).abs() < 0.03, "W = {w}");
        let cold = uniform_sphere(64, 5, 1.0, 0.0);
        assert!(cold.kinetic_energy() < 1e-20);
    }
}
