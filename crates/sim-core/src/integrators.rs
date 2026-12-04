//! Time integrators for the N-body equations of motion.
//!
//! | Integrator      | Order | Symplectic | Force evaluations / step | Step size |
//! |-----------------|-------|------------|--------------------------|-----------|
//! | Leapfrog (KDK)  | 2     | yes        | 1                        | fixed     |
//! | Velocity Verlet | 2     | yes        | 1                        | fixed     |
//! | RK4             | 4     | no         | 4                        | fixed     |
//! | Yoshida 4       | 4     | yes        | 3                        | fixed     |
//! | Hermite 4       | 4     | no         | 1 (acc + jerk)           | adaptive  |
//!
//! Leapfrog KDK and velocity Verlet are the same map written two ways; both
//! are kept so the equivalence can be shown (and tested).
//!
//! With post-Newtonian terms the forces depend on velocities. The
//! kick–drift integrators then evaluate the closing kick's forces at a
//! predicted velocity (v + a h/2), which keeps them second order but no
//! longer exactly symplectic; RK4 and Hermite take velocities in their stride.

use glam::DVec3;

use crate::System;

/// One way of advancing a [`System`] in time.
pub trait Integrator {
    fn kind(&self) -> IntegratorKind;

    /// Advance the system by one step and return the step size taken.
    fn step(&mut self, sys: &mut System) -> f64;

    /// Drop cached forces; call after modifying the system from outside.
    fn invalidate(&mut self);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntegratorKind {
    Leapfrog,
    VelocityVerlet,
    Rk4,
    Yoshida4,
    Hermite,
}

impl IntegratorKind {
    pub const ALL: [Self; 5] = [
        Self::Leapfrog,
        Self::VelocityVerlet,
        Self::Rk4,
        Self::Yoshida4,
        Self::Hermite,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Leapfrog => "leapfrog",
            Self::VelocityVerlet => "verlet",
            Self::Rk4 => "rk4",
            Self::Yoshida4 => "yoshida4",
            Self::Hermite => "hermite",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.id() == id)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Leapfrog => "Leapfrog (KDK)",
            Self::VelocityVerlet => "Velocity Verlet",
            Self::Rk4 => "Runge–Kutta 4",
            Self::Yoshida4 => "Yoshida 4",
            Self::Hermite => "Hermite 4 (adaptive)",
        }
    }

    pub fn order(self) -> u32 {
        match self {
            Self::Leapfrog | Self::VelocityVerlet => 2,
            Self::Rk4 | Self::Yoshida4 | Self::Hermite => 4,
        }
    }

    pub fn is_symplectic(self) -> bool {
        matches!(self, Self::Leapfrog | Self::VelocityVerlet | Self::Yoshida4)
    }

    /// Adaptive integrators take an accuracy parameter η instead of a step size.
    pub fn is_adaptive(self) -> bool {
        matches!(self, Self::Hermite)
    }

    /// Build the integrator. `param` is the step size for fixed-step
    /// integrators and the accuracy parameter η for adaptive ones.
    pub fn build(self, param: f64) -> Box<dyn Integrator> {
        match self {
            Self::Leapfrog => Box::new(Leapfrog::new(param)),
            Self::VelocityVerlet => Box::new(VelocityVerlet::new(param)),
            Self::Rk4 => Box::new(Rk4::new(param)),
            Self::Yoshida4 => Box::new(Yoshida4::new(param)),
            Self::Hermite => Box::new(Hermite::adaptive(param)),
        }
    }
}

/// Cached accelerations shared by the kick–drift integrators.
#[derive(Default)]
struct AccCache {
    acc: Vec<DVec3>,
    /// Predicted velocities for velocity-dependent forces.
    vel: Vec<DVec3>,
    /// Scratch for the next forces.
    next: Vec<DVec3>,
    valid: bool,
}

impl AccCache {
    fn ensure(&mut self, sys: &System) {
        if !self.valid || self.acc.len() != sys.len() {
            self.acc.resize(sys.len(), DVec3::ZERO);
            sys.accelerations(&sys.particles.pos, &sys.particles.vel, &mut self.acc);
            self.valid = true;
        }
    }

    /// Forces at the current positions into `out`, for velocity-dependent
    /// forces at velocities predicted as v + `dt` a with the cached a.
    fn forces_after_drift(&mut self, sys: &System, dt: f64, out: &mut Vec<DVec3>) {
        let p = &sys.particles;
        out.resize(p.len(), DVec3::ZERO);
        if sys.velocity_dependent() {
            self.vel.clear();
            self.vel
                .extend((0..p.len()).map(|i| p.vel[i] + dt * self.acc[i]));
            sys.accelerations(&p.pos, &self.vel, out);
        } else {
            sys.accelerations(&p.pos, &p.vel, out);
        }
    }

    /// One kick–drift–kick leapfrog step of size `h`. Expects a valid cache
    /// and leaves it valid at the new positions.
    fn kdk(&mut self, sys: &mut System, h: f64) {
        let half = 0.5 * h;
        let p = &mut sys.particles;
        for i in 0..p.len() {
            p.vel[i] += half * self.acc[i];
            p.pos[i] += h * p.vel[i];
        }
        let mut next = std::mem::take(&mut self.next);
        self.forces_after_drift(sys, half, &mut next);
        std::mem::swap(&mut self.acc, &mut next);
        self.next = next;
        let p = &mut sys.particles;
        for i in 0..p.len() {
            p.vel[i] += half * self.acc[i];
        }
        sys.time += h;
    }
}

/// Kick–drift–kick leapfrog: second order, symplectic, time-reversible.
/// Energy error stays bounded instead of drifting.
pub struct Leapfrog {
    pub dt: f64,
    cache: AccCache,
}

impl Leapfrog {
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            cache: AccCache::default(),
        }
    }
}

impl Integrator for Leapfrog {
    fn kind(&self) -> IntegratorKind {
        IntegratorKind::Leapfrog
    }

    fn step(&mut self, sys: &mut System) -> f64 {
        self.cache.ensure(sys);
        self.cache.kdk(sys, self.dt);
        self.dt
    }

    fn invalidate(&mut self) {
        self.cache.valid = false;
    }
}

/// Velocity Verlet: x += v h + a h²/2, then v += (a + a′) h/2.
/// Algebraically identical to leapfrog KDK; differs only in rounding.
pub struct VelocityVerlet {
    pub dt: f64,
    cache: AccCache,
    next: Vec<DVec3>,
}

impl VelocityVerlet {
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            cache: AccCache::default(),
            next: Vec::new(),
        }
    }
}

impl Integrator for VelocityVerlet {
    fn kind(&self) -> IntegratorKind {
        IntegratorKind::VelocityVerlet
    }

    fn step(&mut self, sys: &mut System) -> f64 {
        let h = self.dt;
        self.cache.ensure(sys);
        let a = &self.cache.acc;
        let p = &mut sys.particles;
        for i in 0..p.len() {
            p.pos[i] += h * p.vel[i] + (0.5 * h * h) * a[i];
        }
        let mut next = std::mem::take(&mut self.next);
        self.cache.forces_after_drift(sys, h, &mut next);
        self.next = next;
        let a = &self.cache.acc;
        let p = &mut sys.particles;
        for i in 0..p.len() {
            p.vel[i] += (0.5 * h) * (a[i] + self.next[i]);
        }
        std::mem::swap(&mut self.cache.acc, &mut self.next);
        sys.time += h;
        h
    }

    fn invalidate(&mut self) {
        self.cache.valid = false;
    }
}

/// Classical fourth-order Runge–Kutta. Accurate per step, but not symplectic:
/// energy drifts secularly over long runs.
pub struct Rk4 {
    pub dt: f64,
    x: Vec<DVec3>,
    k_x: [Vec<DVec3>; 4],
    k_v: [Vec<DVec3>; 4],
}

impl Rk4 {
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            x: Vec::new(),
            k_x: Default::default(),
            k_v: Default::default(),
        }
    }
}

impl Integrator for Rk4 {
    fn kind(&self) -> IntegratorKind {
        IntegratorKind::Rk4
    }

    fn step(&mut self, sys: &mut System) -> f64 {
        let h = self.dt;
        let n = sys.len();
        self.x.resize(n, DVec3::ZERO);
        for k in 0..4 {
            self.k_x[k].resize(n, DVec3::ZERO);
            self.k_v[k].resize(n, DVec3::ZERO);
        }
        let x0 = &sys.particles.pos;
        let v0 = &sys.particles.vel;

        // Stage s evaluates the derivative at y0 + c_s h k_{s-1}.
        let c = [0.0, 0.5, 0.5, 1.0];
        for s in 0..4 {
            for i in 0..n {
                let (dx, dv) = if s == 0 {
                    (DVec3::ZERO, DVec3::ZERO)
                } else {
                    (c[s] * h * self.k_x[s - 1][i], c[s] * h * self.k_v[s - 1][i])
                };
                self.x[i] = x0[i] + dx;
                self.k_x[s][i] = v0[i] + dv;
            }
            let (kv, x, v) = (&mut self.k_v[s], &self.x, &self.k_x[s]);
            sys.accelerations(x, v, kv);
        }

        let p = &mut sys.particles;
        let w = h / 6.0;
        for i in 0..n {
            p.pos[i] +=
                w * (self.k_x[0][i] + 2.0 * self.k_x[1][i] + 2.0 * self.k_x[2][i] + self.k_x[3][i]);
            p.vel[i] +=
                w * (self.k_v[0][i] + 2.0 * self.k_v[1][i] + 2.0 * self.k_v[2][i] + self.k_v[3][i]);
        }
        sys.time += h;
        h
    }

    fn invalidate(&mut self) {}
}

/// Yoshida (1990) fourth-order symplectic integrator: three leapfrog
/// substeps of sizes w₁h, w₀h, w₁h, where w₀ is negative.
pub struct Yoshida4 {
    pub dt: f64,
    cache: AccCache,
}

impl Yoshida4 {
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            cache: AccCache::default(),
        }
    }

    fn weights() -> (f64, f64) {
        let cbrt2 = 2f64.cbrt();
        let w1 = 1.0 / (2.0 - cbrt2);
        (w1, -cbrt2 * w1)
    }
}

impl Integrator for Yoshida4 {
    fn kind(&self) -> IntegratorKind {
        IntegratorKind::Yoshida4
    }

    fn step(&mut self, sys: &mut System) -> f64 {
        let (w1, w0) = Self::weights();
        let t0 = sys.time;
        self.cache.ensure(sys);
        for w in [w1, w0, w1] {
            self.cache.kdk(sys, w * self.dt);
        }
        sys.time = t0 + self.dt;
        self.dt
    }

    fn invalidate(&mut self) {
        self.cache.valid = false;
    }
}

/// How the Hermite integrator chooses its step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HermiteStep {
    Fixed(f64),
    /// Aarseth's criterion with accuracy parameter η (≈ 0.01–0.03).
    Adaptive {
        eta: f64,
    },
}

/// Fourth-order Hermite predictor–corrector (Makino & Aarseth 1992) with a
/// shared adaptive step from the Aarseth criterion. The workhorse for
/// few-body problems with close encounters.
///
/// With `iterations = 2` (the default) forces are re-evaluated at the
/// corrected state and the corrector applied again, P(EC)², which is
/// close to time-symmetric and much more accurate for eccentric orbits
/// (Kokubo, Yoshinaga & Makino 1998).
pub struct Hermite {
    pub mode: HermiteStep,
    /// Corrector iterations n in P(EC)ⁿ.
    pub iterations: u32,
    acc: Vec<DVec3>,
    x0: Vec<DVec3>,
    v0: Vec<DVec3>,
    jerk: Vec<DVec3>,
    x_p: Vec<DVec3>,
    v_p: Vec<DVec3>,
    acc1: Vec<DVec3>,
    jerk1: Vec<DVec3>,
    next_dt: f64,
    valid: bool,
}

impl Hermite {
    /// Step-size growth allowed per step.
    const MAX_GROWTH: f64 = 2.0;
    /// Floor on the step, to stop a collision from stalling the run.
    const MIN_DT: f64 = 1e-12;
    /// Initial step when the startup criterion fails (e.g. bodies at rest have zero jerk).
    const FALLBACK_DT: f64 = 1e-6;

    pub fn adaptive(eta: f64) -> Self {
        Self::with_mode(HermiteStep::Adaptive { eta })
    }

    pub fn fixed(dt: f64) -> Self {
        Self::with_mode(HermiteStep::Fixed(dt))
    }

    fn with_mode(mode: HermiteStep) -> Self {
        Self {
            mode,
            iterations: 2,
            acc: Vec::new(),
            x0: Vec::new(),
            v0: Vec::new(),
            jerk: Vec::new(),
            x_p: Vec::new(),
            v_p: Vec::new(),
            acc1: Vec::new(),
            jerk1: Vec::new(),
            next_dt: 0.0,
            valid: false,
        }
    }

    /// The step size the next call to `step` will use.
    pub fn next_dt(&self) -> f64 {
        self.next_dt
    }

    fn start(&mut self, sys: &System) {
        let n = sys.len();
        for v in [
            &mut self.acc,
            &mut self.x0,
            &mut self.v0,
            &mut self.jerk,
            &mut self.x_p,
            &mut self.v_p,
            &mut self.acc1,
            &mut self.jerk1,
        ] {
            v.resize(n, DVec3::ZERO);
        }
        let p = &sys.particles;
        sys.acc_jerk(&p.pos, &p.vel, &mut self.acc, &mut self.jerk);
        self.next_dt = match self.mode {
            HermiteStep::Fixed(dt) => dt,
            HermiteStep::Adaptive { eta } => {
                // Startup criterion: Δt = η_s min |a|/|j|, with η_s smaller than η.
                let eta_s = 0.25 * eta;
                let dt = (0..n)
                    .map(|i| eta_s * self.acc[i].length() / self.jerk[i].length())
                    .fold(f64::INFINITY, f64::min);
                if dt.is_finite() && dt > 0.0 {
                    dt
                } else {
                    Self::FALLBACK_DT
                }
            }
        };
        self.valid = true;
    }
}

impl Integrator for Hermite {
    fn kind(&self) -> IntegratorKind {
        IntegratorKind::Hermite
    }

    fn step(&mut self, sys: &mut System) -> f64 {
        if !self.valid || self.acc.len() != sys.len() {
            self.start(sys);
        }
        let h = self.next_dt;
        let n = sys.len();

        // Predict to t + h with a Taylor series in a and j.
        let p = &sys.particles;
        self.x0.copy_from_slice(&p.pos);
        self.v0.copy_from_slice(&p.vel);
        for i in 0..n {
            let (a, j) = (self.acc[i], self.jerk[i]);
            self.x_p[i] = p.pos[i] + h * (p.vel[i] + (h / 2.0) * (a + (h / 3.0) * j));
            self.v_p[i] = p.vel[i] + h * (a + (h / 2.0) * j);
        }

        // Evaluate, then correct; repeat for P(EC)ⁿ. x_p/v_p hold the latest state.
        let h2 = h * h;
        for _ in 0..self.iterations.max(1) {
            sys.acc_jerk(&self.x_p, &self.v_p, &mut self.acc1, &mut self.jerk1);
            for i in 0..n {
                let (a0, j0, a1, j1) = (self.acc[i], self.jerk[i], self.acc1[i], self.jerk1[i]);
                let v1 = self.v0[i] + (h / 2.0) * (a0 + a1) + (h2 / 12.0) * (j0 - j1);
                self.x_p[i] = self.x0[i] + (h / 2.0) * (self.v0[i] + v1) + (h2 / 12.0) * (a0 - a1);
                self.v_p[i] = v1;
            }
        }
        let p = &mut sys.particles;
        p.pos.copy_from_slice(&self.x_p);
        p.vel.copy_from_slice(&self.v_p);

        // Next step from the Aarseth criterion, using the 2nd and 3rd
        // derivatives of a at t + h reconstructed from the Hermite interpolant.
        let mut dt_new = f64::INFINITY;
        if let HermiteStep::Adaptive { eta } = self.mode {
            let h3 = h2 * h;
            for i in 0..n {
                let (a0, j0, a1, j1) = (self.acc[i], self.jerk[i], self.acc1[i], self.jerk1[i]);
                let snap0 = (-6.0 * (a0 - a1) - h * (4.0 * j0 + 2.0 * j1)) / h2;
                let crackle = (12.0 * (a0 - a1) + 6.0 * h * (j0 + j1)) / h3;
                let snap1 = snap0 + h * crackle;
                let (a, j, s, c) = (a1.length(), j1.length(), snap1.length(), crackle.length());
                let dt_i = (eta * (a * s + j * j) / (j * c + s * s)).sqrt();
                if dt_i.is_finite() {
                    dt_new = dt_new.min(dt_i);
                }
            }
        }
        std::mem::swap(&mut self.acc, &mut self.acc1);
        std::mem::swap(&mut self.jerk, &mut self.jerk1);
        sys.time += h;

        self.next_dt = match self.mode {
            HermiteStep::Fixed(dt) => dt,
            HermiteStep::Adaptive { .. } => dt_new.min(Self::MAX_GROWTH * h).max(Self::MIN_DT),
        };
        h
    }

    fn invalidate(&mut self) {
        self.valid = false;
    }
}
