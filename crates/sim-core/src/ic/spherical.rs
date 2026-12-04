//! Spherical systems in equilibrium, sampled from their isotropic
//! distribution function f(ε).
//!
//! The DF comes from Eddington's formula,
//!
//! ```text
//! f(ε) = 1/(√8 π²) · d/dε ∫₀^ε (dρ/dψ) dψ / √(ε − ψ),
//! ```
//!
//! evaluated numerically for a component of density ρ(r) in a *total*
//! potential ψ(r) (relative potential, ψ = −Φ > 0, ε = ψ − v²/2), so a
//! bulge or halo can be put in equilibrium in the potential of the whole
//! galaxy. dρ/dψ is taken as piecewise linear between grid nodes, which
//! makes the inner integral exact; the outer derivative is a finite
//! difference.

use crate::{Particles, rng::Rng};

/// A spherical density profile.
pub trait Profile {
    fn density(&self, r: f64) -> f64;
    /// Mass inside radius `r`.
    fn mass(&self, r: f64) -> f64;
}

/// Hernquist (1990) profile: ρ = M a / (2π r (r + a)³), M(r) = M r²/(r + a)².
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hernquist {
    pub mass: f64,
    pub scale: f64,
}

impl Profile for Hernquist {
    fn density(&self, r: f64) -> f64 {
        let a = self.scale;
        self.mass * a / (2.0 * std::f64::consts::PI * r * (r + a).powi(3))
    }

    fn mass(&self, r: f64) -> f64 {
        let x = r / (r + self.scale);
        self.mass * x * x
    }
}

impl Hernquist {
    /// The analytic isotropic DF (Hernquist 1990, eq. 17), for checking
    /// the numerical inversion. `eps` is the relative energy ψ − v²/2.
    pub fn analytic_df(&self, eps: f64, g: f64) -> f64 {
        let (m, a) = (self.mass, self.scale);
        let q2 = eps * a / (g * m);
        if q2 <= 0.0 || q2 >= 1.0 {
            return 0.0;
        }
        let q = q2.sqrt();
        let vg = (g * m / a).sqrt();
        let pi3 = std::f64::consts::PI.powi(3);
        m / (8.0 * 2f64.sqrt() * pi3 * a.powi(3) * vg.powi(3)) / (1.0 - q2).powf(2.5)
            * (3.0 * q.asin()
                + q * (1.0 - q2).sqrt() * (1.0 - 2.0 * q2) * (8.0 * q2 * q2 - 8.0 * q2 - 3.0))
    }
}

/// The relative potential ψ(r) = −Φ(r) of a spherical mass distribution,
/// tabulated on a logarithmic radial grid.
#[derive(Clone, Debug)]
pub struct RadialPotential {
    g: f64,
    ln_r: Vec<f64>,
    psi: Vec<f64>,
    mass: Vec<f64>,
}

impl RadialPotential {
    /// Tabulate from the total enclosed mass `mass(r)` on `nodes` radii
    /// between `r_min` and `r_max`. Mass beyond `r_max` is ignored.
    pub fn from_mass(
        mass: impl Fn(f64) -> f64,
        r_min: f64,
        r_max: f64,
        nodes: usize,
        g: f64,
    ) -> Self {
        assert!(nodes >= 2 && r_min > 0.0 && r_max > r_min);
        let step = (r_max / r_min).ln() / (nodes - 1) as f64;
        let ln_r: Vec<f64> = (0..nodes).map(|i| r_min.ln() + i as f64 * step).collect();
        let m: Vec<f64> = ln_r.iter().map(|&l| mass(l.exp())).collect();
        // ψ(r) = G M(r_max)/r_max + ∫_r^{r_max} G M(r')/r'² dr', with the
        // integrand G M / r in ln r, by the trapezoid rule.
        let gm_over_r = |i: usize| g * m[i] / ln_r[i].exp();
        let mut psi = vec![0.0; nodes];
        psi[nodes - 1] = gm_over_r(nodes - 1);
        for i in (0..nodes - 1).rev() {
            psi[i] = psi[i + 1] + 0.5 * (gm_over_r(i) + gm_over_r(i + 1)) * step;
        }
        Self {
            g,
            ln_r,
            psi,
            mass: m,
        }
    }

    pub fn r_min(&self) -> f64 {
        self.ln_r[0].exp()
    }

    pub fn r_max(&self) -> f64 {
        self.ln_r[self.ln_r.len() - 1].exp()
    }

    /// Index and fraction for linear interpolation in ln r.
    fn locate(&self, r: f64) -> (usize, f64) {
        let l = r.max(1e-300).ln();
        let step = self.ln_r[1] - self.ln_r[0];
        let x = ((l - self.ln_r[0]) / step).clamp(0.0, (self.ln_r.len() - 1) as f64);
        let i = (x as usize).min(self.ln_r.len() - 2);
        (i, x - i as f64)
    }

    /// Relative potential ψ(r) > 0.
    pub fn psi(&self, r: f64) -> f64 {
        if r > self.r_max() {
            return self.g * self.mass[self.mass.len() - 1] / r;
        }
        let (i, t) = self.locate(r);
        self.psi[i] + t * (self.psi[i + 1] - self.psi[i])
    }

    /// Enclosed mass.
    pub fn mass(&self, r: f64) -> f64 {
        if r > self.r_max() {
            return self.mass[self.mass.len() - 1];
        }
        let (i, t) = self.locate(r);
        self.mass[i] + t * (self.mass[i + 1] - self.mass[i])
    }

    /// Escape speed √(2ψ).
    pub fn escape_speed(&self, r: f64) -> f64 {
        (2.0 * self.psi(r)).sqrt()
    }
}

/// An isotropic distribution function f(ε), tabulated.
#[derive(Clone, Debug)]
pub struct DistributionFunction {
    /// Ascending relative energies.
    eps: Vec<f64>,
    f: Vec<f64>,
}

impl DistributionFunction {
    /// Eddington inversion for a component of density `density(r)` in the
    /// total potential `pot` (which should include this component's mass).
    pub fn eddington(density: impl Fn(f64) -> f64, pot: &RadialPotential) -> Self {
        // Nodes in order of increasing ψ (decreasing r).
        let psi: Vec<f64> = pot.psi.iter().rev().copied().collect();
        let rho: Vec<f64> = pot.ln_r.iter().rev().map(|&l| density(l.exp())).collect();
        let n = psi.len();

        // dρ/dψ at the nodes.
        let d = |i: usize, j: usize| (rho[j] - rho[i]) / (psi[j] - psi[i]);
        let drho: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => d(0, 1),
                _ if i == n - 1 => d(n - 2, n - 1),
                _ => d(i - 1, i + 1),
            })
            .collect();

        // I(ε) = ∫₀^ε (dρ/dψ) / √(ε − ψ) dψ. On [ψ_j, ψ_j+1] write
        // dρ/dψ = a + bψ and w = √(ε − ψ); the integral of (a + bψ)/w dψ is
        // −2[(a + bε) w − b w³/3]. Below ψ_0 (outside r_max) ρ ≈ 0.
        let integral = |k: usize| {
            let e = psi[k];
            let mut sum = 0.0;
            for j in 0..k {
                let b = (drho[j + 1] - drho[j]) / (psi[j + 1] - psi[j]);
                let a = drho[j] - b * psi[j];
                let antiderivative = |w: f64| 2.0 * ((a + b * e) * w - b * w * w * w / 3.0);
                let (w0, w1) = (
                    (e - psi[j]).max(0.0).sqrt(),
                    (e - psi[j + 1]).max(0.0).sqrt(),
                );
                sum += antiderivative(w0) - antiderivative(w1);
            }
            sum
        };
        let big_i: Vec<f64> = (0..n).map(integral).collect();

        let norm = 1.0 / (8f64.sqrt() * std::f64::consts::PI.powi(2));
        let f = (0..n)
            .map(|k| {
                let (i, j) = (k.saturating_sub(1), (k + 1).min(n - 1));
                (norm * (big_i[j] - big_i[i]) / (psi[j] - psi[i])).max(0.0)
            })
            .collect();
        Self { eps: psi, f }
    }

    /// f(ε); zero for unbound energies.
    pub fn value(&self, eps: f64) -> f64 {
        if eps <= self.eps[0] {
            return if eps > 0.0 { self.f[0] } else { 0.0 };
        }
        let k = self.eps.partition_point(|&e| e < eps);
        if k >= self.eps.len() {
            return self.f[self.f.len() - 1];
        }
        let (e0, e1) = (self.eps[k - 1], self.eps[k]);
        let t = (eps - e0) / (e1 - e0);
        self.f[k - 1] + t * (self.f[k] - self.f[k - 1])
    }

    /// Draw a speed at relative potential `psi`: p(v) ∝ v² f(ψ − v²/2) on
    /// [0, √(2ψ)], by rejection under a scanned envelope.
    pub fn sample_speed(&self, psi: f64, rng: &mut Rng) -> f64 {
        let v_esc = (2.0 * psi).sqrt();
        let pdf = |v: f64| v * v * self.value(psi - 0.5 * v * v);
        const SCAN: usize = 64;
        let peak = (1..SCAN)
            .map(|i| pdf(v_esc * i as f64 / SCAN as f64))
            .fold(0.0, f64::max);
        if peak <= 0.0 {
            return 0.0;
        }
        let envelope = 1.3 * peak;
        for _ in 0..10_000 {
            let v = rng.uniform() * v_esc;
            if rng.uniform() * envelope < pdf(v) {
                return v;
            }
        }
        0.0
    }
}

/// Sample `n` equal-mass particles of `profile`, truncated at `r_max`, in
/// equilibrium in the total potential `pot` (which must include the
/// profile's own mass). Isotropic velocities; not shifted to the COM frame.
pub fn sample(
    profile: &impl Profile,
    n: usize,
    r_max: f64,
    pot: &RadialPotential,
    rng: &mut Rng,
) -> Particles {
    let df = DistributionFunction::eddington(|r| profile.density(r), pot);
    // Inverse cumulative mass on a log grid.
    const NODES: usize = 2000;
    let (lo, hi) = (pot.r_min().ln(), r_max.ln());
    let radii: Vec<f64> = (0..NODES)
        .map(|i| (lo + (hi - lo) * i as f64 / (NODES - 1) as f64).exp())
        .collect();
    let cumulative: Vec<f64> = radii.iter().map(|&r| profile.mass(r)).collect();
    let total = cumulative[NODES - 1];
    let m = total / n as f64;

    let mut p = Particles::with_capacity(n);
    for _ in 0..n {
        let target = rng.uniform() * total;
        let k = cumulative
            .partition_point(|&c| c < target)
            .clamp(1, NODES - 1);
        let (c0, c1) = (cumulative[k - 1], cumulative[k]);
        let t = if c1 > c0 {
            (target - c0) / (c1 - c0)
        } else {
            0.0
        };
        let r = radii[k - 1] + t * (radii[k] - radii[k - 1]);
        let speed = df.sample_speed(pot.psi(r), rng);
        p.push(m, r * rng.unit_vector(), speed * rng.unit_vector());
    }
    p
}

/// An isolated Hernquist sphere (G = M = a = 1), truncated at 100 a and
/// shifted to its center-of-mass frame.
pub fn hernquist_sphere(n: usize, seed: u64) -> Particles {
    let h = Hernquist {
        mass: 1.0,
        scale: 1.0,
    };
    let pot = RadialPotential::from_mass(|r| h.mass(r), 1e-4, 1e4, 1200, 1.0);
    let mut rng = Rng::new(seed);
    let mut p = sample(&h, n, 100.0, &pot, &mut rng);
    p.to_com_frame();
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: Hernquist = Hernquist {
        mass: 1.0,
        scale: 1.0,
    };

    #[test]
    fn potential_matches_hernquist() {
        // ψ(r) = G M / (r + a).
        let pot = RadialPotential::from_mass(|r| H.mass(r), 1e-4, 1e4, 1200, 1.0);
        for r in [0.01, 0.3, 1.0, 5.0, 50.0] {
            let exact = 1.0 / (r + 1.0);
            assert!(
                (pot.psi(r) / exact - 1.0).abs() < 2e-3,
                "ψ({r}) = {}",
                pot.psi(r)
            );
        }
    }

    #[test]
    fn eddington_inversion_matches_the_analytic_hernquist_df() {
        let pot = RadialPotential::from_mass(|r| H.mass(r), 1e-4, 1e4, 1200, 1.0);
        let df = DistributionFunction::eddington(|r| H.density(r), &pot);
        for q2 in [0.05, 0.2, 0.4, 0.6, 0.8, 0.9] {
            let (num, exact) = (df.value(q2), H.analytic_df(q2, 1.0));
            assert!(
                (num / exact - 1.0).abs() < 0.03,
                "ε = {q2}: {num} vs {exact}"
            );
        }
    }

    #[test]
    fn hernquist_sphere_is_in_virial_equilibrium() {
        let p = hernquist_sphere(6000, 3);
        let k = p.kinetic_energy();
        let w = crate::System::new(p.clone()).potential_energy();
        let q = 2.0 * k / w.abs();
        assert!((q - 1.0).abs() < 0.06, "2K/|W| = {q}");
        // Half-mass radius of the untruncated profile: (1 + √2) a ≈ 2.414.
        let mut r: Vec<f64> = p.pos.iter().map(|x| x.length()).collect();
        r.sort_by(f64::total_cmp);
        let half = r[r.len() / 2];
        assert!((half / 2.414 - 1.0).abs() < 0.1, "half-mass radius {half}");
    }
}
