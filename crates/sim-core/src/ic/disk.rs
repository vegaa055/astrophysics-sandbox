//! Exponential stellar disks with velocities from the Jeans equations in the
//! epicyclic approximation (after Hernquist 1993, ApJS 86, 389).
//!
//! Surface density Σ(R) = M/(2πh²) e^(−R/h), vertical profile sech²(z/z₀).
//! Given the total circular velocity v_c(R) (disk + spherical components):
//!
//! * κ² = R dΩ²/dR + 4Ω², the epicyclic frequency;
//! * σ_R = 3.36 G Σ Q / κ, for a Toomre Q that is constant with radius;
//! * σ_φ² = σ_R² κ²/(4Ω²), the epicyclic ratio;
//! * σ_z² = π G Σ z₀, an isothermal sheet;
//! * v̄_φ² = v_c² + σ_R² (1 − κ²/(4Ω²) + ∂ln(Σσ_R²)/∂ln R), asymmetric drift.

use glam::DVec3;

use crate::{Particles, rng::Rng};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExponentialDisk {
    pub mass: f64,
    /// Radial scale length h.
    pub scale_length: f64,
    /// Vertical scale z₀ of the sech² profile.
    pub scale_height: f64,
    /// Toomre stability parameter (constant with radius).
    pub toomre_q: f64,
    /// Truncation radius.
    pub r_max: f64,
}

impl ExponentialDisk {
    pub fn surface_density(&self, r: f64) -> f64 {
        let h = self.scale_length;
        self.mass / (std::f64::consts::TAU * h * h) * (-r / h).exp()
    }

    /// Mass inside cylindrical radius `r` (untruncated).
    pub fn cylindrical_mass(&self, r: f64) -> f64 {
        let x = r / self.scale_length;
        self.mass * (1.0 - (1.0 + x) * (-x).exp())
    }

    /// Circular velocity squared in the midplane of a razor-thin exponential
    /// disk (Freeman 1970): v² = (2GM/h) y² [I₀K₀ − I₁K₁](y), y = R/2h.
    pub fn circular_velocity_sq(&self, r: f64, g: f64) -> f64 {
        let y = (r / (2.0 * self.scale_length)).max(1e-9);
        2.0 * g * self.mass / self.scale_length
            * y
            * y
            * (bessel_i0(y) * bessel_k0(y) - bessel_i1(y) * bessel_k1(y))
    }

    /// Sample `n` equal-mass disk particles rotating about +z, in
    /// equilibrium with the total circular velocity `vc2(R)` (which must
    /// include the disk itself).
    pub fn sample(&self, n: usize, vc2: impl Fn(f64) -> f64, g: f64, rng: &mut Rng) -> Particles {
        let h = self.scale_length;
        let m = self.cylindrical_mass(self.r_max) / n as f64;
        let kin = Kinematics {
            disk: self,
            vc2: &vc2,
            g,
        };
        let mut p = Particles::with_capacity(n);
        for _ in 0..n {
            let r = self.sample_radius(rng);
            let phi = rng.range(0.0, std::f64::consts::TAU);
            let u = rng.uniform().clamp(1e-9, 1.0 - 1e-9);
            let z = self.scale_height * (2.0 * u - 1.0).atanh();
            let k = kin.at(r.max(1e-3 * h));
            let v_r = k.sigma_r * rng.normal();
            let v_phi = k.mean_v_phi + k.sigma_phi * rng.normal();
            let v_z = k.sigma_z * rng.normal();
            let (s, c) = phi.sin_cos();
            p.push(
                m,
                DVec3::new(r * c, r * s, z),
                DVec3::new(v_r * c - v_phi * s, v_r * s + v_phi * c, v_z),
            );
        }
        p
    }

    /// Invert the cumulative mass 1 − (1 + x)e^(−x), truncated at `r_max`.
    fn sample_radius(&self, rng: &mut Rng) -> f64 {
        let target = rng.uniform() * self.cylindrical_mass(self.r_max);
        let (mut lo, mut hi) = (0.0, self.r_max);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.cylindrical_mass(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Velocity moments at one radius.
#[derive(Clone, Copy, Debug)]
pub struct Moments {
    pub sigma_r: f64,
    pub sigma_phi: f64,
    pub sigma_z: f64,
    pub mean_v_phi: f64,
    pub kappa: f64,
    pub omega: f64,
}

struct Kinematics<'a, F: Fn(f64) -> f64> {
    disk: &'a ExponentialDisk,
    vc2: &'a F,
    g: f64,
}

impl<F: Fn(f64) -> f64> Kinematics<'_, F> {
    fn kappa2_omega2(&self, r: f64) -> (f64, f64) {
        let dr = 1e-3 * r;
        let v2 = (self.vc2)(r);
        let dv2 = ((self.vc2)(r + dr) - (self.vc2)(r - dr)) / (2.0 * dr);
        let omega2 = v2 / (r * r);
        ((dv2 / r + 2.0 * omega2).max(1e-12), omega2.max(1e-12))
    }

    fn sigma_r(&self, r: f64) -> f64 {
        let (kappa2, _) = self.kappa2_omega2(r);
        3.36 * self.g * self.disk.surface_density(r) * self.disk.toomre_q / kappa2.sqrt()
    }

    fn at(&self, r: f64) -> Moments {
        let (kappa2, omega2) = self.kappa2_omega2(r);
        let sigma_r = self.sigma_r(r);
        let ratio = kappa2 / (4.0 * omega2);
        // ∂ln(Σσ_R²)/∂ln R = −R/h + 2 ∂lnσ_R/∂ln R.
        let dr = 1e-3 * r;
        let dln_sigma =
            ((self.sigma_r(r + dr) / self.sigma_r(r - dr)).ln()) / (((r + dr) / (r - dr)).ln());
        let slope = -r / self.disk.scale_length + 2.0 * dln_sigma;
        let mean2 = (self.vc2)(r) + sigma_r * sigma_r * (1.0 - ratio + slope);
        Moments {
            sigma_r,
            sigma_phi: sigma_r * ratio.sqrt(),
            sigma_z: (std::f64::consts::PI
                * self.g
                * self.disk.surface_density(r)
                * self.disk.scale_height)
                .sqrt(),
            mean_v_phi: mean2.max(0.0).sqrt(),
            kappa: kappa2.sqrt(),
            omega: omega2.sqrt(),
        }
    }
}

impl ExponentialDisk {
    /// The velocity moments the sampler uses at radius `r`.
    pub fn moments(&self, r: f64, vc2: impl Fn(f64) -> f64, g: f64) -> Moments {
        Kinematics {
            disk: self,
            vc2: &vc2,
            g,
        }
        .at(r)
    }
}

// Modified Bessel functions: polynomial approximations from Abramowitz &
// Stegun 9.8.1–9.8.8 (relative error below ~2×10⁻⁷).

fn bessel_i0(x: f64) -> f64 {
    if x <= 3.75 {
        let t = (x / 3.75).powi(2);
        1.0 + t
            * (3.5156229
                + t * (3.0899424
                    + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))
    } else {
        let t = 3.75 / x;
        x.exp() / x.sqrt()
            * (0.39894228
                + t * (0.01328592
                    + t * (0.00225319
                        + t * (-0.00157565
                            + t * (0.00916281
                                + t * (-0.02057706
                                    + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))))))))
    }
}

fn bessel_i1(x: f64) -> f64 {
    if x <= 3.75 {
        let t = (x / 3.75).powi(2);
        x * (0.5
            + t * (0.87890594
                + t * (0.51498869
                    + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))))))
    } else {
        let t = 3.75 / x;
        x.exp() / x.sqrt()
            * (0.39894228
                + t * (-0.03988024
                    + t * (-0.00362018
                        + t * (0.00163801
                            + t * (-0.01031555
                                + t * (0.02282967
                                    + t * (-0.02895312 + t * (0.01787654 - t * 0.00420059))))))))
    }
}

fn bessel_k0(x: f64) -> f64 {
    if x <= 2.0 {
        let t = x * x / 4.0;
        -(x / 2.0).ln() * bessel_i0(x)
            + (-0.57721566
                + t * (0.42278420
                    + t * (0.23069756
                        + t * (0.03488590 + t * (0.00262698 + t * (0.00010750 + t * 0.0000074))))))
    } else {
        let t = 2.0 / x;
        (-x).exp() / x.sqrt()
            * (1.25331414
                + t * (-0.07832358
                    + t * (0.02189568
                        + t * (-0.01062446
                            + t * (0.00587872 + t * (-0.00251540 + t * 0.00053208))))))
    }
}

fn bessel_k1(x: f64) -> f64 {
    if x <= 2.0 {
        let t = x * x / 4.0;
        (x / 2.0).ln() * bessel_i1(x)
            + (1.0
                + t * (0.15443144
                    + t * (-0.67278579
                        + t * (-0.18156897
                            + t * (-0.01919402 + t * (-0.00110404 - t * 0.00004686))))))
                / x
    } else {
        let t = 2.0 / x;
        (-x).exp() / x.sqrt()
            * (1.25331414
                + t * (0.23498619
                    + t * (-0.03655620
                        + t * (0.01504268
                            + t * (-0.00780353 + t * (0.00325614 - t * 0.00068245))))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DISK: ExponentialDisk = ExponentialDisk {
        mass: 1.0,
        scale_length: 1.0,
        scale_height: 0.1,
        toomre_q: 1.5,
        r_max: 10.0,
    };

    #[test]
    fn bessel_values() {
        // Reference values (A&S tables / scipy).
        let cases = [
            (bessel_i0(1.0), 1.266_065_878),
            (bessel_i1(1.0), 0.565_159_104),
            (bessel_k0(1.0), 0.421_024_438),
            (bessel_k1(1.0), 0.601_907_230),
            (bessel_i0(5.0), 27.239_871_82),
            (bessel_k1(5.0), 0.004_044_613_4),
        ];
        for (got, want) in cases {
            assert!((got / want - 1.0).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn freeman_rotation_curve() {
        // Peaks near R ≈ 2.15 h with v² ≈ 0.6 GM/h... and falls to Keplerian.
        let peak = (1..400)
            .map(|i| i as f64 * 0.025)
            .max_by(|a, b| {
                DISK.circular_velocity_sq(*a, 1.0)
                    .total_cmp(&DISK.circular_velocity_sq(*b, 1.0))
            })
            .unwrap();
        assert!((peak - 2.15).abs() < 0.05, "peak at {peak}");
        let far = DISK.circular_velocity_sq(60.0, 1.0) * 60.0;
        assert!((far - 1.0).abs() < 0.01, "R v² at large R = {far}");
    }

    #[test]
    fn sampled_disk_has_the_requested_toomre_q() {
        // A disk in a rigid Hernquist halo (M = 5, a = 5) plus its own field.
        let halo = |r: f64| 5.0 * (r / (r + 5.0)).powi(2);
        let vc2 = |r: f64| DISK.circular_velocity_sq(r, 1.0) + halo(r) / r;
        let mut rng = Rng::new(9);
        let p = DISK.sample(200_000, vc2, 1.0, &mut rng);
        assert!((p.total_mass() - DISK.cylindrical_mass(10.0)).abs() < 1e-9);

        // Measure σ_R and v̄_φ in an annulus around R = 2h.
        let (mut n, mut sum_vr2, mut sum_vphi) = (0.0, 0.0, 0.0);
        for (x, v) in p.pos.iter().zip(&p.vel) {
            let r = x.truncate().length();
            if (1.8..2.2).contains(&r) {
                let rhat = x.truncate() / r;
                let v_r = v.truncate().dot(rhat);
                let v_phi = rhat.perp_dot(v.truncate());
                n += 1.0;
                sum_vr2 += v_r * v_r;
                sum_vphi += v_phi;
            }
        }
        let sigma_r = (sum_vr2 / n).sqrt();
        let m = DISK.moments(2.0, vc2, 1.0);
        let q = sigma_r * m.kappa / (3.36 * DISK.surface_density(2.0));
        assert!((q / 1.5 - 1.0).abs() < 0.06, "Q = {q}");
        let mean_v_phi = sum_vphi / n;
        assert!(
            mean_v_phi < vc2(2.0).sqrt(),
            "rotation lags v_c (asymmetric drift)"
        );
        assert!(
            (mean_v_phi / m.mean_v_phi - 1.0).abs() < 0.03,
            "{mean_v_phi} vs {}",
            m.mean_v_phi
        );
        // Disk is thin: |z| median ≈ z₀ atanh(0.5) ≈ 0.55 z₀.
        let mut z: Vec<f64> = p.pos.iter().map(|x| x.z.abs()).collect();
        z.sort_by(f64::total_cmp);
        assert!(
            (z[z.len() / 2] / 0.0549 - 1.0).abs() < 0.05,
            "median |z| {}",
            z[z.len() / 2]
        );
    }
}
