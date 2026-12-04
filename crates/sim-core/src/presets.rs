//! Multi-star scenarios with sensible integrator settings. All use G = 1.

use glam::DVec3;

use crate::integrators::IntegratorKind;
use crate::{Particles, Simulation, System, ic, kepler};

#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub integrator: IntegratorKind,
    /// Default step size for fixed-step integrators.
    pub dt: f64,
    /// Default accuracy parameter for adaptive integrators.
    pub eta: f64,
    /// Simulation time per second of wall-clock time.
    pub speed: f64,
    /// Suggested camera distance.
    pub view_distance: f64,
    /// A hierarchical triple to report on: inner pair and outer body.
    pub watch: Option<((usize, usize), usize)>,
    build: fn() -> System,
}

impl Preset {
    pub fn system(&self) -> System {
        (self.build)()
    }

    /// The default parameter for integrator `kind`: η if adaptive, else dt.
    pub fn param_for(&self, kind: IntegratorKind) -> f64 {
        if kind.is_adaptive() {
            self.eta
        } else {
            self.dt
        }
    }

    pub fn simulation(&self) -> Simulation {
        Simulation::new(
            self.system(),
            self.integrator,
            self.param_for(self.integrator),
        )
    }
}

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "binary",
        label: "Eccentric binary",
        description: "Two stars (masses 0.7 and 0.3) on a Kepler orbit with e = 0.6 \
                      and period 2π. The symplectic leapfrog keeps the energy error \
                      bounded; switch to RK4 to watch it drift.",
        integrator: IntegratorKind::Leapfrog,
        dt: 2e-3,
        eta: 0.01,
        speed: 2.0,
        view_distance: 4.0,
        watch: None,
        build: || System::new(kepler::binary(0.7, 0.3, 1.0, 0.6, 1.0)),
    },
    Preset {
        id: "figure8",
        label: "Figure-eight",
        description: "Three equal masses chasing each other around a figure-eight \
                      (Chenciner & Montgomery 2000; initial conditions from Simó). \
                      Period ≈ 6.3259.",
        integrator: IntegratorKind::Yoshida4,
        dt: 2e-3,
        eta: 0.01,
        speed: 2.0,
        view_distance: 3.0,
        watch: None,
        build: || System::new(figure_eight()),
    },
    Preset {
        id: "pythagorean",
        label: "Pythagorean three-body",
        description: "Masses 3, 4 and 5 start at rest on a 3-4-5 triangle \
                      (Burrau 1913). After a long chaotic dance the two heavier \
                      stars form a binary and the lightest is ejected \
                      (Szebehely & Peters 1967). Needs the adaptive Hermite step.",
        integrator: IntegratorKind::Hermite,
        dt: 1e-4,
        eta: 0.005,
        speed: 4.0,
        view_distance: 14.0,
        watch: None,
        build: || System::new(pythagorean()),
    },
    Preset {
        id: "triple",
        label: "Hierarchical triple",
        description: "A tight binary (a = 1) orbited by a third star (a = 8, \
                      e = 0.2) on an orbit inclined 40°. Stable by the \
                      Mardling–Aarseth criterion; the inner orbit precesses.",
        integrator: IntegratorKind::Hermite,
        dt: 2e-3,
        eta: 0.01,
        speed: 15.0,
        view_distance: 22.0,
        watch: Some(((0, 1), 2)),
        build: || {
            System::new(kepler::hierarchical_triple(
                (0.5, 0.4, 0.3),
                (1.0, 0.2),
                (8.0, 0.2),
                40f64.to_radians(),
                1.0,
            ))
        },
    },
    Preset {
        id: "kozai",
        label: "Kozai–Lidov oscillations",
        description: "A planet (mass 0.001) on a nearly circular orbit around a star, \
                      with a distant companion (mass 3, a = 6) on an orbit tilted 65°. \
                      The companion's tide trades the planet's inclination for \
                      eccentricity: e swings from 0.05 to about 0.8 and back every \
                      few hundred time units while the semi-major axis stays fixed \
                      (Kozai 1962, Lidov 1962). Watch e and the mutual inclination.",
        integrator: IntegratorKind::Hermite,
        dt: 2e-3,
        eta: 0.01,
        speed: 40.0,
        view_distance: 16.0,
        watch: Some(((0, 1), 2)),
        build: || System::new(kozai()),
    },
    Preset {
        id: "circumbinary",
        label: "Circumbinary planets",
        description: "Two planets orbiting an eccentric binary (masses 1 and 0.3, a = 1, \
                      e = 0.2), like Kepler-16b. Orbits closer than about 3 binary \
                      separations are unstable (Holman & Wiegert 1999): the inner \
                      planet, at 2, is soon scattered or ejected; the outer one, at \
                      4.5, survives.",
        integrator: IntegratorKind::Hermite,
        dt: 2e-3,
        eta: 0.01,
        speed: 15.0,
        view_distance: 14.0,
        watch: None,
        build: || System::new(circumbinary()),
    },
    Preset {
        id: "cluster",
        label: "Small cluster with ejections",
        description: "Twelve stars with a Salpeter-like spread of masses (0.2 to 3, \
                      colour runs from the lightest, orange, to the heaviest, blue), \
                      started in virial equilibrium. The heaviest stars sink to the \
                      middle and pair up into a hard binary whose energy slings \
                      lighter stars out of the cluster.",
        integrator: IntegratorKind::Hermite,
        dt: 1e-3,
        eta: 0.005,
        speed: 1.0,
        view_distance: 6.0,
        watch: None,
        build: || System::new(small_cluster(12, 7)).with_softening(2e-3),
    },
];

pub fn find(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

/// Period of the figure-eight orbit.
pub const FIGURE_EIGHT_PERIOD: f64 = 6.325_913_985;

/// The figure-eight choreography, unit masses, G = 1.
pub fn figure_eight() -> Particles {
    let x1 = DVec3::new(0.970_004_36, -0.243_087_53, 0.0);
    let v3 = DVec3::new(-0.932_407_37, -0.864_731_46, 0.0);
    let mut p = Particles::with_capacity(3);
    p.push(1.0, x1, -0.5 * v3);
    p.push(1.0, -x1, -0.5 * v3);
    p.push(1.0, DVec3::ZERO, v3);
    p
}

/// Star (1) + planet (0.001) at a = 1, e = 0.05, with a mass-3 companion
/// at a = 6 on a circular orbit inclined 65°: deep in the Kozai regime
/// (i > 39.2°) and dynamically stable (Mardling & Aarseth 2001).
pub fn kozai() -> Particles {
    kepler::hierarchical_triple(
        (1.0, 1e-3, 3.0),
        (1.0, 0.05),
        (6.0, 0.0),
        65f64.to_radians(),
        1.0,
    )
}

/// Binary (1, 0.3; a = 1, e = 0.2) with low-mass planets on circular orbits
/// about its center of mass at r = 2 (inside the stability limit) and 4.5.
pub fn circumbinary() -> Particles {
    let mut p = kepler::binary(1.0, 0.3, 1.0, 0.2, 1.0);
    let m_bin = 1.3;
    for (r, phase) in [(2.0f64, 0.0f64), (4.5, 2.0)] {
        let v = (m_bin / r).sqrt();
        let (s, c) = phase.sin_cos();
        p.push(
            1e-5,
            DVec3::new(r * c, r * s, 0.0),
            DVec3::new(-v * s, v * c, 0.0),
        );
    }
    p.to_com_frame();
    p
}

/// `n` stars placed like a Plummer sphere, with masses from a power law
/// dN/dm ∝ m^-2.35 on [0.2, 3] (normalized to total mass 1, sorted from
/// lightest to heaviest), velocities rescaled to virial equilibrium.
pub fn small_cluster(n: usize, seed: u64) -> Particles {
    let mut p = ic::plummer_sphere(n, seed);
    let mut rng = crate::rng::Rng::new(seed.wrapping_add(1));
    let (lo, hi, alpha) = (0.2f64, 3.0f64, -2.35f64);
    let k = alpha + 1.0;
    let mut masses: Vec<f64> = (0..n)
        .map(|_| {
            let u = rng.uniform();
            (lo.powf(k) + u * (hi.powf(k) - lo.powf(k))).powf(1.0 / k)
        })
        .collect();
    masses.sort_by(f64::total_cmp);
    let total: f64 = masses.iter().sum();
    p.mass = masses.iter().map(|m| m / total).collect();
    p.to_com_frame();
    let sys = System::new(p.clone());
    let scale = (0.5 * sys.potential_energy().abs() / sys.kinetic_energy()).sqrt();
    for v in &mut p.vel {
        *v *= scale;
    }
    p
}

/// Burrau's problem: masses 3, 4, 5 at rest opposite sides of the same
/// length on a 3-4-5 right triangle.
pub fn pythagorean() -> Particles {
    let mut p = Particles::with_capacity(3);
    p.push(3.0, DVec3::new(1.0, 3.0, 0.0), DVec3::ZERO);
    p.push(4.0, DVec3::new(-2.0, -1.0, 0.0), DVec3::ZERO);
    p.push(5.0, DVec3::new(1.0, -1.0, 0.0), DVec3::ZERO);
    p
}
