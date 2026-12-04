//! Scenarios: everything needed to reproduce a run (scene, seed, particle
//! count, integration settings and initial-condition parameters) as JSON
//! files or URL query strings.
//!
//! Only values that differ from the scene's defaults are written, which
//! keeps shared URLs short (the seed of a GPU scene is always written).
//! Initial conditions are deterministic in (scene, seed, n, params), so a
//! scenario reproduces the same starting state on every machine.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sim_core::integrators::IntegratorKind;

use crate::gpu::{DEFAULT_THETA, SolverChoice};
use crate::{Content, DEFAULT_SEED, Scene};

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Scenario {
    /// Scene id from [`crate::catalog`].
    pub scene: String,
    /// GPU scenes: random seed of the initial conditions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// GPU scenes: particle count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<usize>,
    /// Few-body scenes: integrator id (`leapfrog`, `hermite`, …).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrator: Option<String>,
    /// Few-body scenes: dt, or η for adaptive integrators.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<f64>,
    /// Few-body scenes: simulation time per wall-clock second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    /// GPU scenes: time step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dt: Option<f64>,
    /// GPU scenes: Plummer softening length.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub softening: Option<f64>,
    /// GPU scenes: integration steps per displayed frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps_per_frame: Option<u32>,
    /// GPU scenes: force solver, `direct` or `tree` (absent: automatic).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    /// GPU scenes: Barnes–Hut opening angle.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub theta: Option<f64>,
    /// GPU scenes: initial-condition parameters; black holes: view
    /// settings. By key.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, f64>,
}

impl Scenario {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a scenario always serialises")
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("invalid scenario: {e}"))
    }

    /// A URL query string (without `?`): `scene=merger&seed=3&p.pericenter=2`.
    /// Ids, keys and numbers need no escaping.
    pub fn to_query(&self) -> String {
        let mut out = vec![format!("scene={}", self.scene)];
        let mut put = |k: &str, v: Option<String>| {
            if let Some(v) = v {
                out.push(format!("{k}={v}"));
            }
        };
        put("seed", self.seed.map(|v| v.to_string()));
        put("n", self.n.map(|v| v.to_string()));
        put("integrator", self.integrator.clone());
        put("param", self.param.map(|v| v.to_string()));
        put("speed", self.speed.map(|v| v.to_string()));
        put("dt", self.dt.map(|v| v.to_string()));
        put("softening", self.softening.map(|v| v.to_string()));
        put("steps", self.steps_per_frame.map(|v| v.to_string()));
        put("solver", self.solver.clone());
        put("theta", self.theta.map(|v| v.to_string()));
        for (k, v) in &self.params {
            out.push(format!("p.{k}={v}"));
        }
        out.join("&")
    }

    /// Parse a query string written by [`to_query`](Self::to_query)
    /// (a leading `?` is allowed; unknown keys are ignored so URLs can carry
    /// other things too). `None` if it names no scene.
    pub fn from_query(query: &str) -> Result<Option<Self>, String> {
        let mut s = Scenario::default();
        for pair in query
            .trim_start_matches('?')
            .split('&')
            .filter(|p| !p.is_empty())
        {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let num = || {
                v.parse::<f64>()
                    .map_err(|_| format!("{k}: not a number: {v:?}"))
            };
            let int = || {
                v.parse::<u64>()
                    .map_err(|_| format!("{k}: not an integer: {v:?}"))
            };
            match k {
                "scene" => s.scene = v.to_string(),
                "seed" => s.seed = Some(int()?),
                "n" => s.n = Some(int()? as usize),
                "integrator" => s.integrator = Some(v.to_string()),
                "param" => s.param = Some(num()?),
                "speed" => s.speed = Some(num()?),
                "dt" => s.dt = Some(num()?),
                "softening" => s.softening = Some(num()?),
                "steps" => s.steps_per_frame = Some(int()? as u32),
                "solver" => s.solver = Some(v.to_string()),
                "theta" => s.theta = Some(num()?),
                _ => {
                    if let Some(key) = k.strip_prefix("p.") {
                        s.params.insert(key.to_string(), num()?);
                    }
                }
            }
        }
        Ok((!s.scene.is_empty()).then_some(s))
    }
}

/// `x` as stored in f32 on the GPU, printed back in its shortest f64 form
/// (0.015, not 0.014999999664723873).
fn from_f32(x: f32) -> f64 {
    x.to_string().parse().unwrap_or(x as f64)
}

fn finite(name: &str, x: f64) -> Result<f64, String> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(format!("{name} must be a positive number, not {x}"))
    }
}

impl Scene {
    /// The scenario that reproduces this run from its start.
    pub fn scenario(&self) -> Scenario {
        let mut s = Scenario {
            scene: self.id().to_string(),
            ..Scenario::default()
        };
        match &self.content {
            Content::FewBody(f) => {
                let kind = f.sim.kind();
                if kind != f.preset.integrator {
                    s.integrator = Some(kind.id().to_string());
                }
                if f.sim.param() != f.preset.param_for(kind) {
                    s.param = Some(f.sim.param());
                }
                if self.speed != f.preset.speed {
                    s.speed = Some(self.speed);
                }
                for (spec, v) in f.params() {
                    if v != spec.default {
                        s.params.insert(spec.key.to_string(), v);
                    }
                }
            }
            Content::Gpu(g) => {
                let p = g.preset;
                s.seed = Some(g.seed);
                if g.requested_count() != p.default_count() {
                    s.n = Some(g.requested_count());
                }
                let params = g.params();
                if params.dt != p.dt as f32 {
                    s.dt = Some(from_f32(params.dt));
                }
                if params.softening != p.softening as f32 {
                    s.softening = Some(from_f32(params.softening));
                }
                if g.steps_per_frame != p.default_steps(g.requested_count()) {
                    s.steps_per_frame = Some(g.steps_per_frame);
                }
                if g.solver_choice() != SolverChoice::Auto {
                    s.solver = Some(g.solver_choice().id().to_string());
                }
                if g.theta() != DEFAULT_THETA {
                    s.theta = Some(g.theta());
                }
                for (spec, &v) in p.params.iter().zip(g.values()) {
                    if v != spec.default {
                        s.params.insert(spec.key.to_string(), v);
                    }
                }
            }
            Content::BlackHole(b) => {
                for (spec, &v) in b.preset.params.iter().zip(b.values()) {
                    if v != spec.default {
                        s.params.insert(spec.key.to_string(), v);
                    }
                }
            }
        }
        s
    }

    /// Load a scenario. Settings that do not apply to the scene's kind
    /// (e.g. `dt` for a few-body scene) are ignored; unknown scenes,
    /// integrators and parameters are errors, so typos don't pass silently.
    pub fn from_scenario(s: &Scenario) -> Result<Self, String> {
        if let Some(preset) = crate::blackhole::find(&s.scene) {
            let mut bh = crate::BlackHole::new(preset, None);
            for (key, &v) in &s.params {
                if !v.is_finite() {
                    return Err(format!("{key} must be a number"));
                }
                if !bh.set_value(key, v) {
                    return Err(format!("scene {:?} has no parameter {key:?}", s.scene));
                }
            }
            return Ok(Self::with_content(Content::BlackHole(Box::new(bh)), 0.0));
        }
        if let Some(preset) = crate::gpu::find(&s.scene) {
            let mut values = preset.default_params();
            for (key, &v) in &s.params {
                let i = preset
                    .params
                    .iter()
                    .position(|p| p.key == key)
                    .ok_or_else(|| format!("scene {:?} has no parameter {key:?}", s.scene))?;
                let spec = preset.params[i];
                if !v.is_finite() {
                    return Err(format!("{key} must be a number"));
                }
                values[i] = v.clamp(spec.min, spec.max);
            }
            let n = s.n.unwrap_or(0).min(1 << 22);
            let mut run =
                crate::GpuRun::new(preset, n, s.seed.unwrap_or(DEFAULT_SEED), Some(values));
            let dt =
                s.dt.map(|v| finite("dt", v))
                    .transpose()?
                    .unwrap_or(preset.dt);
            let eps = s
                .softening
                .map(|v| finite("softening", v))
                .transpose()?
                .unwrap_or(preset.softening);
            run.set_params(dt, eps);
            if let Some(steps) = s.steps_per_frame {
                run.steps_per_frame = steps.clamp(1, 64);
            }
            let choice = match &s.solver {
                Some(id) => SolverChoice::from_id(id)
                    .ok_or_else(|| format!("unknown solver {id:?} (auto, direct or tree)"))?,
                None => SolverChoice::Auto,
            };
            let theta = s
                .theta
                .map(|v| finite("theta", v))
                .transpose()?
                .unwrap_or(DEFAULT_THETA);
            run.set_solver(choice, theta);
            return Ok(Self::with_content(Content::Gpu(Box::new(run)), 0.0));
        }

        let mut scene = Scene::load(&s.scene, 0, DEFAULT_SEED)
            .ok_or_else(|| format!("unknown scene {:?}", s.scene))?;
        if s.integrator.is_some() || s.param.is_some() {
            let kind = match &s.integrator {
                Some(id) => IntegratorKind::from_id(id)
                    .ok_or_else(|| format!("unknown integrator {id:?}"))?,
                None => scene.simulation().unwrap().kind(),
            };
            let param = s.param.map(|v| finite("param", v)).transpose()?;
            scene.set_integrator(kind, param);
        }
        if let Some(speed) = s.speed {
            scene.speed = finite("speed", speed)?;
        }
        for (key, &v) in &s.params {
            if !v.is_finite() {
                return Err(format!("{key} must be a number"));
            }
            if !scene.set_param_value(key, v) {
                return Err(format!("scene {:?} has no parameter {key:?}", s.scene));
            }
        }
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scenarios_are_minimal_and_round_trip() {
        for info in crate::catalog() {
            let scene = Scene::load(info.id, 0, DEFAULT_SEED).unwrap();
            let s = scene.scenario();
            assert_eq!(s.scene, info.id);
            assert!(
                s.params.is_empty() && s.dt.is_none() && s.n.is_none(),
                "{}",
                info.id
            );
            assert_eq!(Scene::from_scenario(&s).unwrap().scenario(), s);
        }
    }

    #[test]
    fn changed_settings_survive_json_and_query_round_trips() {
        let mut scene = Scene::load("merger", 4096, 9).unwrap();
        scene.set_param_value("pericenter", 2.5);
        let g = scene.gpu_run_mut().unwrap();
        g.set_params(0.01, 0.08);
        g.steps_per_frame = 4;
        g.set_solver(SolverChoice::Tree, 0.7);
        let s = scene.scenario();
        assert_eq!(s.seed, Some(9));
        assert_eq!(s.n, Some(4096));
        assert_eq!(s.dt, Some(0.01));
        assert_eq!(s.softening, Some(0.08));
        assert_eq!(s.params.get("pericenter"), Some(&2.5));
        assert_eq!(s.solver.as_deref(), Some("tree"));
        assert_eq!(s.theta, Some(0.7));

        let json = s.to_json();
        assert_eq!(Scenario::from_json(&json).unwrap(), s);
        let query = s.to_query();
        assert_eq!(Scenario::from_query(&query).unwrap(), Some(s.clone()));

        let again = Scene::from_scenario(&s).unwrap();
        assert_eq!(again.scenario(), s);
        let (a, b) = (scene.gpu_run().unwrap(), again.gpu_run().unwrap());
        assert_eq!(a.values(), b.values());
        assert_eq!(a.count(), b.count());
    }

    #[test]
    fn black_hole_settings_round_trip() {
        let mut scene = Scene::load("kerr", 0, 0).unwrap();
        assert!(scene.set_param_value("spin", -0.5));
        assert!(scene.set_param_value("sky", 1.4));
        assert!(scene.set_param_value("inclination", 500.0));
        assert!(!scene.set_param_value("nope", 1.0));
        let s = scene.scenario();
        assert_eq!(s.params.get("spin"), Some(&-0.5));
        assert_eq!(s.params.get("sky"), Some(&1.0));
        assert_eq!(s.params.get("inclination"), Some(&179.0));
        let again =
            Scene::from_scenario(&Scenario::from_query(&s.to_query()).unwrap().unwrap()).unwrap();
        assert_eq!(again.scenario(), s);
        assert!(bad_black_hole());
    }

    fn bad_black_hole() -> bool {
        Scene::from_scenario(
            &Scenario::from_query("scene=kerr&p.mass=2")
                .unwrap()
                .unwrap(),
        )
        .is_err()
    }

    #[test]
    fn few_body_settings_round_trip() {
        let mut scene = Scene::load("figure8", 0, 0).unwrap();
        scene.set_integrator(IntegratorKind::Rk4, Some(1e-3));
        scene.speed = 3.0;
        let s = scene.scenario();
        assert_eq!(s.integrator.as_deref(), Some("rk4"));
        let again =
            Scene::from_scenario(&Scenario::from_query(&s.to_query()).unwrap().unwrap()).unwrap();
        assert_eq!(again.scenario(), s);
        assert_eq!(again.simulation().unwrap().param(), 1e-3);
    }

    #[test]
    fn relativity_settings_round_trip() {
        let mut scene = Scene::load("s-stars", 0, 0).unwrap();
        assert!(scene.set_param_value("light_speed", 0.1));
        assert!(scene.set_param_value("gravity", 0.0));
        let s = scene.scenario();
        assert_eq!(s.params.get("light_speed"), Some(&0.1));
        let again =
            Scene::from_scenario(&Scenario::from_query(&s.to_query()).unwrap().unwrap()).unwrap();
        assert_eq!(again.scenario(), s);
        assert!(
            again.few_body().unwrap().relativity().is_none(),
            "Newtonian"
        );
        assert!(
            Scene::from_scenario(
                &Scenario::from_query("scene=binary&p.gravity=1")
                    .unwrap()
                    .unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn bad_scenarios_are_rejected() {
        let bad = |json: &str| Scene::from_scenario(&Scenario::from_json(json)?).map(|_| ());
        assert!(bad(r#"{"scene": "nope"}"#).is_err());
        assert!(bad(r#"{"scene": "toomre", "params": {"nope": 1}}"#).is_err());
        assert!(bad(r#"{"scene": "binary", "integrator": "euler"}"#).is_err());
        assert!(bad(r#"{"scene": "toomre", "dt": -1}"#).is_err());
        assert!(bad(r#"{"scene": "toomre", "typo": 1}"#).is_err());
        assert!(bad(r#"{"scene": "toomre", "solver": "fmm"}"#).is_err());
        assert!(Scenario::from_query("x=1").unwrap().is_none());
        assert!(Scenario::from_query("scene=toomre&seed=x").is_err());
    }
}
