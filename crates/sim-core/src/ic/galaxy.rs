//! Disk galaxies (exponential disk + Hernquist bulge + Hernquist dark halo)
//! and two-galaxy encounters.
//!
//! Units: G = 1, disk mass 1, disk scale length 1. The default model
//! (total mass ≈ 6, mostly halo) has a roughly flat rotation curve,
//! v_c ≈ 0.8–0.9 from R ≈ 0.5 to 5, falling to 0.6 at R = 12; the disk
//! turns once in about 7 time units at R = 1 and 14 at R = 2.

use glam::{DQuat, DVec3};

use super::disk::ExponentialDisk;
use super::spherical::{self, Hernquist, Profile, RadialPotential};
use crate::{Particles, rng::Rng};

/// Which component a particle belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Population {
    Disk,
    Bulge,
    Halo,
    /// A gravitating point mass (a galaxy nucleus in restricted encounters).
    Nucleus,
    /// A massless test particle (restricted encounters).
    Test,
    /// A central supermassive black hole.
    BlackHole,
}

/// A set of particles labelled by population and parent galaxy.
#[derive(Clone, Debug, Default)]
pub struct Galaxies {
    pub particles: Particles,
    pub population: Vec<Population>,
    /// Index of the parent galaxy, 0 or 1.
    pub member: Vec<u8>,
    /// One particle near each galaxy's center, for following it with the camera.
    pub nuclei: Vec<usize>,
}

impl Galaxies {
    fn push(&mut self, mass: f64, pos: DVec3, vel: DVec3, population: Population, member: u8) {
        self.particles.push(mass, pos, vel);
        self.population.push(population);
        self.member.push(member);
    }

    /// Append `other`, rotated by `rot` then shifted by (`dx`, `dv`), as galaxy `member`.
    fn extend(&mut self, other: &Galaxies, rot: DQuat, dx: DVec3, dv: DVec3, member: u8) {
        let offset = self.particles.len();
        let p = &other.particles;
        for i in 0..p.len() {
            self.push(
                p.mass[i],
                rot * p.pos[i] + dx,
                rot * p.vel[i] + dv,
                other.population[i],
                member,
            );
        }
        self.nuclei.extend(other.nuclei.iter().map(|&i| i + offset));
    }

    pub fn len(&self) -> usize {
        self.particles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// Add a black hole of `mass` at rest at the origin (the center of a
    /// galaxy built in its center-of-mass frame) and follow it as the
    /// nucleus instead of the central star.
    pub fn add_central_black_hole(&mut self, mass: f64) {
        let member = self.member.first().copied().unwrap_or(0);
        self.nuclei = vec![self.len()];
        self.push(
            mass,
            DVec3::ZERO,
            DVec3::ZERO,
            Population::BlackHole,
            member,
        );
    }
}

/// Structural parameters of a disk galaxy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GalaxyModel {
    pub disk: ExponentialDisk,
    pub bulge: Hernquist,
    pub halo: Hernquist,
    /// Truncation radius of the halo.
    pub halo_r_max: f64,
    /// Truncation radius of the bulge.
    pub bulge_r_max: f64,
    /// Fractions of the particles in the disk and bulge (the rest is halo).
    pub disk_fraction: f64,
    pub bulge_fraction: f64,
}

impl Default for GalaxyModel {
    fn default() -> Self {
        Self {
            disk: ExponentialDisk {
                mass: 1.0,
                scale_length: 1.0,
                scale_height: 0.1,
                toomre_q: 1.5,
                r_max: 8.0,
            },
            bulge: Hernquist {
                mass: 1.0 / 3.0,
                scale: 0.2,
            },
            halo: Hernquist {
                mass: 6.0,
                scale: 4.0,
            },
            halo_r_max: 30.0,
            bulge_r_max: 4.0,
            disk_fraction: 0.4,
            bulge_fraction: 0.1,
        }
    }
}

impl GalaxyModel {
    /// Total mass inside spherical radius `r`, counting the disk as if it
    /// were spherical (used for the potential the bulge and halo sit in).
    fn spherical_mass(&self, r: f64) -> f64 {
        let disk = self.disk.cylindrical_mass(r.min(self.disk.r_max));
        let halo = self.halo.mass(r.min(self.halo_r_max));
        let bulge = self.bulge.mass(r.min(self.bulge_r_max));
        disk + halo + bulge
    }

    /// Midplane circular velocity squared of the whole galaxy.
    pub fn circular_velocity_sq(&self, r: f64, g: f64) -> f64 {
        let spheroid =
            self.halo.mass(r.min(self.halo_r_max)) + self.bulge.mass(r.min(self.bulge_r_max));
        self.disk.circular_velocity_sq(r, g) + g * spheroid / r.max(1e-9)
    }

    /// Mass of the particles the model produces (truncated components).
    pub fn total_mass(&self) -> f64 {
        self.disk.cylindrical_mass(self.disk.r_max)
            + self.bulge.mass(self.bulge_r_max)
            + self.halo.mass(self.halo_r_max)
    }

    /// Sample `n` particles with the disk spinning about +z, in the
    /// center-of-mass frame. Particles are ordered bulge, disk, halo.
    pub fn build(&self, n: usize, seed: u64, g: f64) -> Galaxies {
        let mut rng = Rng::new(seed);
        let n_bulge = if self.bulge.mass > 0.0 {
            ((n as f64 * self.bulge_fraction).round() as usize).max(1)
        } else {
            0
        };
        let n_disk = ((n as f64 * self.disk_fraction).round() as usize).min(n - n_bulge);
        let n_halo = if self.halo.mass > 0.0 {
            n - n_bulge - n_disk
        } else {
            0
        };

        let r_max = self.halo_r_max.max(self.disk.r_max) * 4.0;
        let pot = RadialPotential::from_mass(|r| self.spherical_mass(r), 1e-4, r_max, 1200, g);

        let mut out = Galaxies::default();
        let mut add = |p: Particles, population| {
            for i in 0..p.len() {
                out.push(p.mass[i], p.pos[i], p.vel[i], population, 0);
            }
        };
        if n_bulge > 0 {
            add(
                spherical::sample(&self.bulge, n_bulge, self.bulge_r_max, &pot, &mut rng),
                Population::Bulge,
            );
        }
        let vc2 = |r: f64| self.circular_velocity_sq(r, g);
        add(self.disk.sample(n_disk, vc2, g, &mut rng), Population::Disk);
        if n_halo > 0 {
            add(
                spherical::sample(&self.halo, n_halo, self.halo_r_max, &pot, &mut rng),
                Population::Halo,
            );
        }
        out.particles.to_com_frame();
        // Follow the bulge (or disk) particle closest to the center.
        let core = if n_bulge > 0 {
            0..n_bulge
        } else {
            0..out.len()
        };
        let nucleus = core
            .min_by(|&a, &b| {
                out.particles.pos[a]
                    .length()
                    .total_cmp(&out.particles.pos[b].length())
            })
            .unwrap_or(0);
        out.nuclei.push(nucleus);
        out
    }
}

/// The relative orbit of two galaxies, treated as point masses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    /// Closest approach of the point-mass orbit.
    pub pericenter: f64,
    /// 1 = parabolic, < 1 bound, > 1 hyperbolic.
    pub eccentricity: f64,
    /// Starting separation (on the way in). Clamped to the apocenter of bound orbits.
    pub separation: f64,
}

/// Orientation of a disk's spin axis relative to the orbital plane (xy,
/// orbital angular momentum along +z): tilt by `inclination` about the x
/// axis, then turn by `argument` about z. Inclination 0 is prograde,
/// 180° retrograde, 90° polar. Angles in radians.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Spin {
    pub inclination: f64,
    pub argument: f64,
}

impl Spin {
    pub fn rotation(&self) -> DQuat {
        DQuat::from_rotation_z(self.argument) * DQuat::from_rotation_x(self.inclination)
    }

    pub fn axis(&self) -> DVec3 {
        self.rotation() * DVec3::Z
    }
}

impl Orbit {
    /// Positions and velocities of masses `m1` and `m2` on this orbit, in
    /// their center-of-mass frame, before pericenter. The orbit lies in the
    /// xy plane with angular momentum along +z; pericenter is on the +x axis
    /// of the relative orbit (body 2 relative to body 1).
    pub fn states(&self, m1: f64, m2: f64, g: f64) -> ([DVec3; 2], [DVec3; 2]) {
        let mu = g * (m1 + m2);
        let e = self.eccentricity.max(0.0);
        let p = self.pericenter * (1.0 + e);
        let mut r = self.separation.max(self.pericenter);
        if e < 1.0 {
            r = r.min(p / (1.0 - e));
        }
        let cos_nu = if e > 0.0 {
            ((p / r - 1.0) / e).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let nu = -cos_nu.acos(); // approaching pericenter
        let r = p / (1.0 + e * nu.cos());
        let (s, c) = nu.sin_cos();
        let rel_x = DVec3::new(r * c, r * s, 0.0);
        let rel_v = (mu / p).sqrt() * DVec3::new(-s, e + c, 0.0);
        let m = m1 + m2;
        (
            [-(m2 / m) * rel_x, (m1 / m) * rel_x],
            [-(m2 / m) * rel_v, (m1 / m) * rel_v],
        )
    }

    /// Time from the starting separation to pericenter, for point masses.
    pub fn time_to_pericenter(&self, m1: f64, m2: f64, g: f64) -> f64 {
        // Integrate dt = dr / |v_r| would be fragile; use the conic's
        // Kepler equation instead.
        let mu = g * (m1 + m2);
        let e = self.eccentricity.max(0.0);
        let q = self.pericenter;
        let p = q * (1.0 + e);
        let ([x1, x2], _) = self.states(m1, m2, g);
        let r = (x2 - x1).length();
        let cos_nu = ((p / r - 1.0) / e.max(1e-12)).clamp(-1.0, 1.0);
        let nu = cos_nu.acos();
        if (e - 1.0).abs() < 1e-9 {
            // Barker's equation.
            let d = (nu / 2.0).tan();
            (p * p * p / mu).sqrt() / 2.0 * (d + d * d * d / 3.0)
        } else if e < 1.0 {
            let a = q / (1.0 - e);
            let ecc_anomaly = 2.0 * (((1.0 - e) / (1.0 + e)).sqrt() * (nu / 2.0).tan()).atan();
            (a * a * a / mu).sqrt() * (ecc_anomaly - e * ecc_anomaly.sin())
        } else {
            let a = q / (e - 1.0);
            let hyp_anomaly = 2.0 * (((e - 1.0) / (e + 1.0)).sqrt() * (nu / 2.0).tan()).atanh();
            (a * a * a / mu).sqrt() * (e * hyp_anomaly.sinh() - hyp_anomaly)
        }
    }
}

/// Place two galaxies on `orbit` with the given spin orientations. The
/// result is in the overall center-of-mass frame; galaxy `a` is member 0.
pub fn encounter(
    a: &Galaxies,
    spin_a: Spin,
    b: &Galaxies,
    spin_b: Spin,
    orbit: &Orbit,
    g: f64,
) -> Galaxies {
    let (ma, mb) = (a.particles.total_mass(), b.particles.total_mass());
    let ([xa, xb], [va, vb]) = orbit.states(ma, mb, g);
    let mut out = Galaxies::default();
    out.extend(a, spin_a.rotation(), xa, va, 0);
    out.extend(b, spin_b.rotation(), xb, vb, 1);
    out
}

/// Settings for a Toomre & Toomre (1972)-style restricted encounter: two
/// softened point masses, each surrounded by a disk of massless test
/// particles on circular orbits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Restricted {
    /// Mass of the companion relative to the primary (mass 1).
    pub mass_ratio: f64,
    pub orbit: Orbit,
    pub spins: [Spin; 2],
    /// Disk radii around the primary; the companion's scale with mass^(1/3).
    pub inner_radius: f64,
    pub outer_radius: f64,
    /// Plummer softening of the point masses (must match the integrator's).
    pub softening: f64,
}

/// Build a restricted encounter with `n_test` test particles split between
/// the two disks in proportion to their areas. The two point masses come
/// first (indices 0 and 1, also the `nuclei`), so a solver can treat only
/// the first two particles as sources.
pub fn restricted_encounter(r: &Restricted, n_test: usize, seed: u64, g: f64) -> Galaxies {
    let mut rng = Rng::new(seed);
    let masses = [1.0, r.mass_ratio];
    let ([x1, x2], [v1, v2]) = r.orbit.states(masses[0], masses[1], g);
    let (centers, velocities) = ([x1, x2], [v1, v2]);

    let mut out = Galaxies::default();
    for k in 0..2 {
        out.push(
            masses[k],
            centers[k],
            velocities[k],
            Population::Nucleus,
            k as u8,
        );
        out.nuclei.push(k);
    }
    let scale = [1.0, r.mass_ratio.cbrt()];
    let area = |k: usize| scale[k] * scale[k];
    let n_first = (n_test as f64 * area(0) / (area(0) + area(1))).round() as usize;
    for k in 0..2 {
        let count = if k == 0 { n_first } else { n_test - n_first };
        let (inner, outer) = (r.inner_radius * scale[k], r.outer_radius * scale[k]);
        let rot = r.spins[k].rotation();
        let eps2 = r.softening * r.softening;
        for _ in 0..count {
            // Uniform in radius: equal numbers per ring, like Toomre's rings.
            let rad = rng.range(inner, outer);
            let phi = rng.range(0.0, std::f64::consts::TAU);
            let (s, c) = phi.sin_cos();
            let v = (g * masses[k] * rad * rad / (rad * rad + eps2).powf(1.5)).sqrt();
            let pos = rot * DVec3::new(rad * c, rad * s, 0.0);
            let vel = rot * DVec3::new(-v * s, v * c, 0.0);
            out.push(
                0.0,
                centers[k] + pos,
                velocities[k] + vel,
                Population::Test,
                k as u8,
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IntegratorKind, Simulation, System};

    #[test]
    fn encounter_orbit_reaches_the_requested_pericenter() {
        for (e, sep) in [(1.0, 8.0), (0.7, 6.0), (1.4, 10.0)] {
            let orbit = Orbit {
                pericenter: 1.5,
                eccentricity: e,
                separation: sep,
            };
            let ([x1, x2], [v1, v2]) = orbit.states(1.0, 0.5, 1.0);
            let mut p = Particles::with_capacity(2);
            p.push(1.0, x1, v1);
            p.push(0.5, x2, v2);
            let t_peri = orbit.time_to_pericenter(1.0, 0.5, 1.0);
            let mut sim = Simulation::new(System::new(p), IntegratorKind::Hermite, 0.002);
            let mut closest = f64::INFINITY;
            let mut t_closest = 0.0;
            while sim.system.time < 1.5 * t_peri {
                sim.advance(0.01, 100_000);
                let d = (sim.system.particles.pos[1] - sim.system.particles.pos[0]).length();
                if d < closest {
                    closest = d;
                    t_closest = sim.system.time;
                }
            }
            assert!(
                (closest / 1.5 - 1.0).abs() < 1e-3,
                "e = {e}: closest {closest}"
            );
            assert!(
                (t_closest / t_peri - 1.0).abs() < 0.01,
                "e = {e}: {t_closest} vs {t_peri}"
            );
        }
    }

    #[test]
    fn spins_point_where_asked() {
        let pro = Spin::default();
        assert!((pro.axis() - DVec3::Z).length() < 1e-12);
        let retro = Spin {
            inclination: std::f64::consts::PI,
            argument: 0.3,
        };
        assert!((retro.axis() + DVec3::Z).length() < 1e-12);
    }

    #[test]
    fn restricted_test_particles_start_on_circular_orbits() {
        let r = Restricted {
            mass_ratio: 0.5,
            orbit: Orbit {
                pericenter: 1.5,
                eccentricity: 1.0,
                separation: 6.0,
            },
            spins: [Spin::default(); 2],
            inner_radius: 0.2,
            outer_radius: 0.7,
            softening: 0.005,
        };
        let gal = restricted_encounter(&r, 2000, 1, 1.0);
        assert_eq!(gal.len(), 2002);
        assert_eq!(gal.nuclei, vec![0, 1]);
        let p = &gal.particles;
        assert!(p.mass[2..].iter().all(|&m| m == 0.0));
        for i in 2..p.len() {
            let k = gal.member[i] as usize;
            let (dx, dv) = (p.pos[i] - p.pos[k], p.vel[i] - p.vel[k]);
            let el = crate::kepler::Elements::from_state(dx, dv, p.mass[k]);
            assert!(el.e < 0.01, "test particle {i} has e = {}", el.e);
        }
    }

    #[test]
    fn galaxy_is_in_equilibrium() {
        let model = GalaxyModel::default();
        let gal = model.build(3000, 2, 1.0);
        assert_eq!(gal.len(), 3000);
        assert!((gal.particles.total_mass() - model.total_mass()).abs() < 1e-9);
        let disk: Vec<usize> = (0..gal.len())
            .filter(|&i| gal.population[i] == Population::Disk)
            .collect();

        let half_mass_radius = |p: &Particles| {
            let mut r: Vec<f64> = disk.iter().map(|&i| p.pos[i].truncate().length()).collect();
            r.sort_by(f64::total_cmp);
            r[r.len() / 2]
        };
        let sys = System::new(gal.particles.clone()).with_softening(0.05);
        let q0 = 2.0 * sys.kinetic_energy() / sys.potential_energy().abs();
        assert!((q0 - 1.0).abs() < 0.1, "initial 2K/|W| = {q0}");
        let r0 = half_mass_radius(&gal.particles);

        // Half a disk rotation at R = 1: the disk should neither fly apart
        // nor collapse.
        let mut sim = Simulation::new(sys, IntegratorKind::Leapfrog, 0.02);
        sim.advance(4.0, 1_000);
        let q1 = 2.0 * sim.system.kinetic_energy() / sim.system.potential_energy().abs();
        let r1 = half_mass_radius(&sim.system.particles);
        assert!((q1 - 1.0).abs() < 0.12, "2K/|W| after t = 4: {q1}");
        assert!(
            (r1 / r0 - 1.0).abs() < 0.1,
            "disk half-mass radius {r0} → {r1}"
        );
        assert!(
            sim.drift().energy < 5e-3,
            "|ΔE/E₀| = {}",
            sim.drift().energy
        );
    }
}

#[cfg(test)]
mod table {
    use super::*;

    /// `cargo test -p sim-core --lib rotation_curve -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn rotation_curve() {
        let m = GalaxyModel::default();
        println!("total mass {:.3}", m.total_mass());
        for r in [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0] {
            let v2 = m.circular_velocity_sq(r, 1.0);
            let disk = m.disk.circular_velocity_sq(r, 1.0);
            let mom = m.disk.moments(r, |x| m.circular_velocity_sq(x, 1.0), 1.0);
            println!(
                "R {r:5.2}  v_c {:.3}  (disk {:.3})  period {:6.2}  σ_R {:.3}  v̄_φ {:.3}",
                v2.sqrt(),
                disk.sqrt(),
                std::f64::consts::TAU * r / v2.sqrt(),
                mom.sigma_r,
                mom.mean_v_phi
            );
        }
    }
}
