//! Initial-condition generators.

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
        p.pos.push(dir.map(|c| c * r));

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
        p.vel.push(vdir.map(|c| c * q * v_esc));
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
        for k in 0..3 {
            assert!(x[k].abs() < 1e-12 && v[k].abs() < 1e-12);
        }
    }

    #[test]
    fn approximately_virialized() {
        // 2K / |W| should be close to 1; finite N and radial truncation
        // give a few percent of scatter.
        let p = plummer_sphere(4096, 11);
        let k = p.kinetic_energy();
        let w = p.potential_energy(1.0);
        let q = 2.0 * k / w.abs();
        assert!((q - 1.0).abs() < 0.08, "virial ratio 2K/|W| = {q}");
        // Total energy should be near the Hénon-units value of -1/4.
        let e = k + w;
        assert!((e + 0.25).abs() < 0.03, "E = {e}");
    }
}
