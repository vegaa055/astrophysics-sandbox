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
        id: "cluster",
        label: "Small cluster (N = 24)",
        description: "24 equal-mass stars from a Plummer sphere (Hénon units, \
                      softening 0.01). Close encounters form binaries and eject \
                      stars as the cluster relaxes.",
        integrator: IntegratorKind::Hermite,
        dt: 1e-3,
        eta: 0.01,
        speed: 1.0,
        view_distance: 5.0,
        build: || System::new(ic::plummer_sphere(24, 7)).with_softening(0.01),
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

/// Burrau's problem: masses 3, 4, 5 at rest opposite sides of the same
/// length on a 3-4-5 right triangle.
pub fn pythagorean() -> Particles {
    let mut p = Particles::with_capacity(3);
    p.push(3.0, DVec3::new(1.0, 3.0, 0.0), DVec3::ZERO);
    p.push(4.0, DVec3::new(-2.0, -1.0, 0.0), DVec3::ZERO);
    p.push(5.0, DVec3::new(1.0, -1.0, 0.0), DVec3::ZERO);
    p
}
