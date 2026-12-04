use crate::System;
use crate::diagnostics::{Drift, Invariants};
use crate::integrators::{Integrator, IntegratorKind};
use crate::pn::{ApsisTracker, Relativity};

/// A system being integrated, with its starting state kept for resets and
/// as the baseline for conservation diagnostics.
pub struct Simulation {
    pub system: System,
    initial: System,
    integrator: Box<dyn Integrator>,
    param: f64,
    base: Invariants,
    steps: u64,
    last_dt: f64,
    /// The pair whose apsides [`apsides`](Self::apsides) tracks.
    apsis_pair: Option<(usize, usize)>,
    apsides: Option<ApsisTracker>,
    /// False once a merger has shifted body indices: the tracker keeps what
    /// it measured but stops.
    apsides_live: bool,
    merges: Vec<Merge>,
}

/// Two bodies merged by [`System::merge_close_pairs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Merge {
    pub time: f64,
    /// Index of the merged body (the lower of the two).
    pub kept: usize,
    /// Index of the body removed (the higher), as it was before the merge.
    pub removed: usize,
}

/// Result of [`Simulation::advance`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Advance {
    pub steps: usize,
    /// True when `max_steps` was hit before reaching the requested time.
    pub capped: bool,
}

impl Simulation {
    /// `param` is the step size, or η for adaptive integrators.
    pub fn new(system: System, kind: IntegratorKind, param: f64) -> Self {
        let base = Invariants::measure(&system);
        Self {
            initial: system.clone(),
            system,
            integrator: kind.build(param),
            param,
            base,
            steps: 0,
            last_dt: 0.0,
            apsis_pair: None,
            apsides: None,
            apsides_live: true,
            merges: Vec::new(),
        }
    }

    pub fn step(&mut self) -> f64 {
        self.last_dt = self.integrator.step(&mut self.system);
        self.steps += 1;
        if let Some((kept, removed)) = self.system.merge_close_pairs() {
            self.integrator.invalidate();
            self.merges.push(Merge {
                time: self.system.time,
                kept,
                removed,
            });
            // Indices shift past the removed body: stop measuring.
            self.apsides_live = false;
        }
        if let Some(t) = self.apsides.as_mut().filter(|_| self.apsides_live) {
            t.update(&self.system);
        }
        self.last_dt
    }

    /// Measure the apsidal precession of bodies `pair` from now on (and
    /// after every reset).
    pub fn track_apsides(&mut self, pair: Option<(usize, usize)>) {
        self.apsis_pair = pair;
        self.apsides = pair.map(ApsisTracker::new);
    }

    /// The apsidal precession measured so far, if tracking.
    pub fn apsides(&self) -> Option<&ApsisTracker> {
        self.apsides.as_ref()
    }

    /// Pairs merged since the start of the run.
    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    /// Change the post-Newtonian terms and restart from the initial state.
    pub fn set_relativity(&mut self, rel: Option<Relativity>) {
        self.initial.relativity = rel;
        self.base = Invariants::measure(&self.initial);
        self.reset();
    }

    /// Integrate until simulation time has advanced by `duration`, taking at
    /// most `max_steps` steps. The last step may overshoot slightly.
    pub fn advance(&mut self, duration: f64, max_steps: usize) -> Advance {
        let target = self.system.time + duration;
        // Tolerance so rounding in the accumulated time doesn't add a step.
        let tol = 1e-12 * target.abs().max(1.0);
        if self.system.len() < 2 && self.system.time < target {
            // Nothing interacts (say, after a merger): drift exactly. An
            // adaptive step would grow without bound, and overshoot.
            let dt = target - self.system.time;
            let p = &mut self.system.particles;
            for (x, v) in p.pos.iter_mut().zip(&p.vel) {
                *x += dt * *v;
            }
            self.system.time = target;
            self.integrator.invalidate();
            return Advance {
                steps: 0,
                capped: false,
            };
        }
        let mut steps = 0;
        while self.system.time < target - tol {
            if steps == max_steps {
                return Advance {
                    steps,
                    capped: true,
                };
            }
            self.step();
            steps += 1;
        }
        Advance {
            steps,
            capped: false,
        }
    }

    /// Restart from the initial state with the same integrator.
    pub fn reset(&mut self) {
        self.system = self.initial.clone();
        self.integrator = self.kind().build(self.param);
        self.steps = 0;
        self.last_dt = 0.0;
        self.apsides = self.apsis_pair.map(ApsisTracker::new);
        self.apsides_live = true;
        self.merges.clear();
    }

    /// Switch integrator (or its parameter) and restart from the initial state,
    /// so runs with different integrators are directly comparable.
    pub fn set_integrator(&mut self, kind: IntegratorKind, param: f64) {
        self.param = param;
        self.integrator = kind.build(param);
        self.reset();
    }

    pub fn kind(&self) -> IntegratorKind {
        self.integrator.kind()
    }

    /// Step size, or η for adaptive integrators.
    pub fn param(&self) -> f64 {
        self.param
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Size of the most recent step.
    pub fn last_dt(&self) -> f64 {
        self.last_dt
    }

    pub fn invariants(&self) -> Invariants {
        Invariants::measure(&self.system)
    }

    pub fn initial_invariants(&self) -> Invariants {
        self.base
    }

    pub fn drift(&self) -> Drift {
        Drift::between(
            &self.base,
            &self.invariants(),
            self.system.particles.total_mass(),
        )
    }
}
