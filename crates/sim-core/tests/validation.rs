//! Phase 1 validation: integrators against known solutions and invariants.

use sim_core::diagnostics::Invariants;
use sim_core::integrators::{Hermite, Integrator, IntegratorKind, Leapfrog, VelocityVerlet};
use sim_core::kepler::{self, Elements};
use sim_core::presets::{self, FIGURE_EIGHT_PERIOD};
use sim_core::{Simulation, System};

const TAU: f64 = std::f64::consts::TAU;

/// Unit binary (G = M = a = 1, period 2π) with eccentricity `e`.
fn kepler_system(e: f64) -> System {
    System::new(kepler::binary(0.6, 0.4, 1.0, e, 1.0))
}

fn fixed_step(kind: IntegratorKind, dt: f64) -> Box<dyn Integrator> {
    match kind {
        IntegratorKind::Hermite => Box::new(Hermite::fixed(dt)),
        _ => kind.build(dt),
    }
}

/// Position error of the relative orbit after exactly one period in `n` steps.
fn one_period_error(kind: IntegratorKind, e: f64, n: usize) -> f64 {
    let mut sys = kepler_system(e);
    let start = sys.particles.pos[1] - sys.particles.pos[0];
    let mut integ = fixed_step(kind, TAU / n as f64);
    for _ in 0..n {
        integ.step(&mut sys);
    }
    let end = sys.particles.pos[1] - sys.particles.pos[0];
    (end - start).length()
}

fn max_position_error(a: &System, b: &sim_core::Particles) -> f64 {
    a.particles
        .pos
        .iter()
        .zip(&b.pos)
        .map(|(x, y)| (*x - *y).length())
        .fold(0.0, f64::max)
}

#[test]
fn kepler_orbit_closes_after_one_period() {
    for (kind, n, tol) in [
        (IntegratorKind::Leapfrog, 20_000, 1e-4),
        (IntegratorKind::VelocityVerlet, 20_000, 1e-4),
        (IntegratorKind::Rk4, 4_000, 1e-6),
        (IntegratorKind::Yoshida4, 4_000, 1e-6),
        (IntegratorKind::Hermite, 4_000, 1e-6),
    ] {
        let err = one_period_error(kind, 0.6, n);
        assert!(err < tol, "{kind:?}: |Δr| = {err:e} after one period");
    }
}

#[test]
fn adaptive_hermite_preserves_kepler_elements() {
    let mut sim = Simulation::new(kepler_system(0.9), IntegratorKind::Hermite, 0.005);
    sim.advance(10.0 * TAU, usize::MAX);
    let el = Elements::of_pair(&sim.system.particles, 0, 1, 1.0);
    assert!((el.a - 1.0).abs() < 1e-6, "a = {}", el.a);
    assert!((el.e - 0.9).abs() < 1e-6, "e = {}", el.e);
    assert!(sim.drift().energy < 1e-6, "{:?}", sim.drift());
}

#[test]
fn integrators_converge_at_their_formal_order() {
    for kind in IntegratorKind::ALL {
        let n = if kind.order() == 2 { 2_000 } else { 500 };
        let coarse = one_period_error(kind, 0.5, n);
        let fine = one_period_error(kind, 0.5, 2 * n);
        let order = (coarse / fine).log2();
        assert!(
            (order - kind.order() as f64).abs() < 0.3,
            "{kind:?}: measured order {order:.2} (errors {coarse:e} → {fine:e})"
        );
    }
}

#[test]
fn velocity_verlet_is_leapfrog_kdk() {
    let (mut a, mut b) = (kepler_system(0.6), kepler_system(0.6));
    let (mut lf, mut vv) = (Leapfrog::new(1e-3), VelocityVerlet::new(1e-3));
    for _ in 0..5_000 {
        lf.step(&mut a);
        vv.step(&mut b);
    }
    let err = max_position_error(&a, &b.particles);
    assert!(err < 1e-11, "trajectories differ by {err:e}");
}

/// Max |ΔE/E₀| over each tenth of a long run.
fn energy_error_by_decile(kind: IntegratorKind, steps: usize) -> (Vec<f64>, Simulation) {
    let mut sim = Simulation::new(kepler_system(0.5), kind, TAU / 200.0);
    let chunk = steps / 10;
    let mut deciles = Vec::new();
    for _ in 0..10 {
        let mut worst: f64 = 0.0;
        for k in 0..chunk {
            sim.step();
            if k % 50 == 0 {
                worst = worst.max(sim.drift().energy);
            }
        }
        deciles.push(worst);
    }
    (deciles, sim)
}

#[test]
fn leapfrog_energy_error_is_bounded_while_rk4_drifts() {
    const STEPS: usize = 1_000_000; // 5000 orbits at 200 steps per orbit

    let (lf, lf_sim) = energy_error_by_decile(IntegratorKind::Leapfrog, STEPS);
    // Symplectic: the error oscillates but does not grow.
    assert!(lf[9] < 1.5 * lf[0], "leapfrog |ΔE/E| by decile: {lf:?}");
    assert!(lf[9] < 1e-2, "{lf:?}");
    // Leapfrog conserves angular momentum exactly for central forces.
    assert!(
        lf_sim.drift().angular_momentum < 1e-10,
        "{:?}",
        lf_sim.drift()
    );

    let (rk, _) = energy_error_by_decile(IntegratorKind::Rk4, STEPS);
    // Non-symplectic: the error grows roughly linearly with time.
    assert!(rk[9] > 5.0 * rk[0], "RK4 |ΔE/E| by decile: {rk:?}");
}

#[test]
fn figure_eight_returns_to_start_after_ten_periods() {
    let start = presets::figure_eight();
    // Symplectic Yoshida holds energy far better than the (non-symplectic) Hermite.
    for (kind, param, energy_tol) in [
        (
            IntegratorKind::Yoshida4,
            FIGURE_EIGHT_PERIOD / 4_000.0,
            1e-8,
        ),
        (IntegratorKind::Hermite, 0.01, 1e-5),
    ] {
        let mut sim = Simulation::new(System::new(start.clone()), kind, param);
        if kind.is_adaptive() {
            // Land exactly on t = 10 T: step adaptively to just short, then finish with a fixed Hermite step.
            sim.advance(10.0 * FIGURE_EIGHT_PERIOD - 0.05, usize::MAX);
            let rest = 10.0 * FIGURE_EIGHT_PERIOD - sim.system.time;
            let mut h = Hermite::fixed(rest / 20.0);
            for _ in 0..20 {
                h.step(&mut sim.system);
            }
        } else {
            for _ in 0..40_000 {
                sim.step();
            }
        }
        let err = max_position_error(&sim.system, &start);
        assert!(err < 1e-4, "{kind:?}: max |Δr| after 10 periods = {err:e}");
        assert!(
            sim.drift().energy < energy_tol,
            "{kind:?}: {:?}",
            sim.drift()
        );
    }
}

#[test]
fn pythagorean_problem_ejects_the_lightest_star() {
    let mut sim = Simulation::new(
        System::new(presets::pythagorean()),
        IntegratorKind::Hermite,
        presets::find("pythagorean").unwrap().eta,
    );
    sim.advance(70.0, usize::MAX);
    let p = &sim.system.particles;

    // The two heavier stars (masses 4 and 5) end up as a bound binary…
    let binary = Elements::of_pair(p, 1, 2, 1.0);
    assert!(binary.is_bound(), "4–5 pair unbound: {binary:?}");

    // …and the mass-3 star escapes from it.
    let m12 = p.mass[1] + p.mass[2];
    let x12 = (p.mass[1] * p.pos[1] + p.mass[2] * p.pos[2]) / m12;
    let v12 = (p.mass[1] * p.vel[1] + p.mass[2] * p.vel[2]) / m12;
    let escaper = Elements::from_state(p.pos[0] - x12, p.vel[0] - v12, m12 + p.mass[0]);
    assert!(!escaper.is_bound(), "mass-3 star still bound: {escaper:?}");
    assert!(
        (p.pos[0] - x12).dot(p.vel[0] - v12) > 0.0,
        "escaper is not receding"
    );

    assert!(sim.drift().energy < 1e-5, "{:?}", sim.drift());
    println!(
        "Pythagorean: {} steps, |ΔE/E| = {:e}, binary a = {:.4}, e = {:.4}",
        sim.steps(),
        sim.drift().energy,
        binary.a,
        binary.e
    );
}

#[test]
fn cluster_conserves_momentum_and_center_of_mass() {
    let preset = presets::find("cluster").unwrap();
    let mut sim = preset.simulation();
    sim.advance(3.0, usize::MAX);
    let d = sim.drift();
    assert!(d.momentum < 1e-12, "{d:?}");
    assert!(d.com < 1e-12, "{d:?}");
    assert!(d.energy < 1e-4, "{d:?}");
}

#[test]
fn every_preset_runs_and_conserves_energy() {
    // Radiation reaction drains energy on purpose.
    let conservative = presets::PRESETS
        .iter()
        .filter(|p| !p.relativity.is_some_and(|r| r.pn25));
    for preset in conservative {
        let mut sim = preset.simulation();
        // A few seconds of playback at the preset's speed.
        let r = sim.advance(3.0 * preset.speed, 2_000_000);
        assert!(!r.capped, "{}: hit the step cap", preset.id);
        assert!(
            sim.drift().energy < 1e-3,
            "{}: {:?}",
            preset.id,
            sim.drift()
        );
        assert!(sim.system.particles.pos.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn simulation_reset_and_integrator_switch_restart_from_initial_state() {
    let mut sim = presets::find("binary").unwrap().simulation();
    let start = sim.system.particles.clone();
    sim.advance(1.0, usize::MAX);
    assert!(sim.system.time >= 1.0);
    sim.set_integrator(IntegratorKind::Rk4, 1e-3);
    assert_eq!(sim.system.particles, start);
    assert_eq!(sim.system.time, 0.0);
    assert_eq!(sim.kind(), IntegratorKind::Rk4);

    let r = sim.advance(1.0, 10);
    assert!(r.capped && r.steps == 10);
    sim.reset();
    assert_eq!(sim.steps(), 0);
    assert_eq!(
        Invariants::measure(&sim.system),
        sim.initial_invariants(),
        "reset must restore the exact initial state"
    );
}

#[test]
#[ignore = "exploration: prints accuracy versus η and corrector iterations"]
fn hermite_accuracy_table() {
    for iters in [1, 2] {
        for eta in [0.04, 0.02, 0.01, 0.005] {
            let mut sys = System::new(presets::pythagorean());
            let mut h = Hermite::adaptive(eta);
            h.iterations = iters;
            let e0 = sys.total_energy();
            let mut steps = 0;
            while sys.time < 70.0 {
                h.step(&mut sys);
                steps += 1;
            }
            let de_pyth = ((sys.total_energy() - e0) / e0).abs();

            let mut k = kepler_system(0.9);
            let mut h = Hermite::adaptive(eta);
            h.iterations = iters;
            let mut ksteps = 0;
            while k.time < 10.0 * TAU {
                h.step(&mut k);
                ksteps += 1;
            }
            let el = Elements::of_pair(&k.particles, 0, 1, 1.0);
            println!(
                "P(EC)^{iters} eta={eta:<6} pythagorean: {steps:>8} steps |dE/E|={de_pyth:.2e}   kepler e=0.9: {ksteps:>7} steps |da|={:.2e}",
                (el.a - 1.0).abs()
            );
        }
    }
}

/// Kozai–Lidov: at 65° the quadrupole test-particle limit predicts
/// e_max = √(1 − (5/3)cos²i) ≈ 0.84, with the inner semi-major axis fixed
/// and inclination traded for eccentricity (√(1−e²) cos i conserved).
#[test]
fn kozai_lidov_pumps_the_inner_eccentricity() {
    let preset = presets::find("kozai").unwrap();
    let ((i, j), k) = preset.watch.unwrap();
    let mut sim = preset.simulation();
    let (mut e_max, mut t_max, mut a_dev, mut kozai_dev) = (0.0f64, 0.0, 0.0f64, 0.0f64);
    let (inner0, _, inc0) = kepler::triple_elements(&sim.system.particles, (i, j), k, 1.0);
    let kozai0 = (1.0 - inner0.e * inner0.e).sqrt() * inc0.cos();
    while sim.system.time < 700.0 {
        let r = sim.advance(1.0, 1_000_000);
        assert!(!r.capped);
        let (inner, _, inc) = kepler::triple_elements(&sim.system.particles, (i, j), k, 1.0);
        if inner.e > e_max {
            e_max = inner.e;
            t_max = sim.system.time;
        }
        a_dev = a_dev.max((inner.a - inner0.a).abs() / inner0.a);
        let kozai = (1.0 - inner.e * inner.e).sqrt() * inc.cos();
        kozai_dev = kozai_dev.max((kozai - kozai0).abs());
    }
    println!(
        "e_max {e_max:.3} at t = {t_max:.0}, max |Δa/a| {a_dev:.3}, max Δ(√(1−e²)cos i) {kozai_dev:.3}"
    );
    assert!((0.75..0.9).contains(&e_max), "e_max = {e_max}");
    // Osculating elements carry short-period terms of order
    // (m₃/M)(a_in/a_out)³ ≈ 1% per outer orbit, and the planet's pericenter
    // approaches are where they peak, so allow several percent.
    assert!(a_dev < 0.1, "semi-major axis drifted by {a_dev}");
    assert!(kozai_dev < 0.12, "Kozai constant drifted by {kozai_dev}");
}

/// Holman & Wiegert (1999): around this binary orbits inside ≈ 3 a_bin are
/// unstable. The planet at 2 should be scattered; the one at 4.5 should keep
/// its orbit.
#[test]
fn circumbinary_stability_limit() {
    let preset = presets::find("circumbinary").unwrap();
    let mut sim = preset.simulation();
    let orbit = |p: &sim_core::Particles, k: usize| {
        let m = p.mass[0] + p.mass[1];
        let x = (p.mass[0] * p.pos[0] + p.mass[1] * p.pos[1]) / m;
        let v = (p.mass[0] * p.vel[0] + p.mass[1] * p.vel[1]) / m;
        kepler::Elements::from_state(p.pos[k] - x, p.vel[k] - v, m + p.mass[k])
    };
    let mut inner_disrupted_at = None;
    let mut outer_dev = 0.0f64;
    while sim.system.time < 2000.0 {
        sim.advance(2.0, 2_000_000);
        let p = &sim.system.particles;
        let inner = orbit(p, 2);
        if inner_disrupted_at.is_none()
            && (!inner.is_bound() || (inner.a / 2.0 - 1.0).abs() > 0.3 || inner.e > 0.5)
        {
            inner_disrupted_at = Some(sim.system.time);
        }
        outer_dev = outer_dev.max((orbit(p, 3).a / 4.5 - 1.0).abs());
    }
    println!("inner planet disrupted at {inner_disrupted_at:?}; outer max |Δa/a| {outer_dev:.3}");
    assert!(inner_disrupted_at.is_some(), "inner planet survived");
    assert!(
        outer_dev < 0.1,
        "outer planet's orbit changed by {outer_dev}"
    );
}

/// S2 around Sgr A*: with 1PN gravity its pericenter advances 12.1′ per
/// orbit (GRAVITY Collaboration 2020), the Schwarzschild value
/// 6πGM/(c²a(1 − e²)); with Newtonian gravity it stays put (the other
/// S-stars perturb it by far less than 1% of that).
#[test]
fn s2_pericenter_advances_by_the_schwarzschild_precession() {
    use sim_core::pn::precession_per_orbit;
    let preset = presets::find("s-stars").unwrap();
    let a = 0.125058 * presets::AU_PER_ARCSEC;
    let gm = presets::G_ASTRO * (presets::SGR_A_MASS + 13.6);
    let want = precession_per_orbit(gm, presets::C_AU_PER_YEAR, a, 0.884649);
    let arcmin = want.to_degrees() * 60.0;
    assert!((arcmin - 12.1).abs() < 0.1, "prediction {arcmin}′");

    let measure = |relativistic: bool| {
        let mut sim = preset.simulation();
        if !relativistic {
            sim.set_relativity(None);
        }
        while sim.apsides().unwrap().shifts.len() < 3 {
            sim.step();
        }
        sim.apsides().unwrap().mean_shift().unwrap()
    };
    let got = measure(true);
    assert!(
        ((got - want) / want).abs() < 0.01,
        "S2: {}′ per orbit vs {arcmin}′",
        got.to_degrees() * 60.0
    );
    let newton = measure(false);
    assert!(
        newton.abs() < 0.01 * want,
        "Newtonian S2 precesses {newton} rad/orbit"
    );
}

/// Under radiation reaction alone a binary's a and e follow Peters' (1964)
/// relation a ∝ e^{12/19} (1 + 121/304 e²)^{870/2299} / (1 − e²).
#[test]
fn radiation_reaction_circularises_along_the_peters_track() {
    use sim_core::pn::Relativity;
    let invariant = |el: Elements| {
        let e2 = el.e * el.e;
        el.a * (1.0 - e2)
            / (el.e.powf(12.0 / 19.0) * (1.0 + 121.0 / 304.0 * e2).powf(870.0 / 2299.0))
    };
    let rel = Relativity {
        pn1: false,
        ..Relativity::inspiral(7.0)
    };
    let mut sim = Simulation::new(
        System::new(kepler::binary(0.6, 0.4, 1.0, 0.6, 1.0)).with_relativity(rel),
        IntegratorKind::Hermite,
        0.01,
    );
    sim.track_apsides(Some((0, 1)));
    let k0 = invariant(Elements::of_pair(&sim.system.particles, 0, 1, 1.0));
    let mut last = None;
    loop {
        let n = sim.apsides().unwrap().passages.len();
        sim.step();
        if sim.apsides().unwrap().passages.len() > n {
            let el = Elements::of_pair(&sim.system.particles, 0, 1, 1.0);
            if el.a < 0.3 {
                break;
            }
            let k = invariant(el);
            assert!(
                ((k - k0) / k0).abs() < 2e-3,
                "a = {}, e = {}: {k} vs {k0}",
                el.a,
                el.e
            );
            last = Some(el);
        }
    }
    let el = last.unwrap();
    assert!(el.e < 0.25, "e only fell to {}", el.e);
}

/// The black hole binary preset shrinks and merges, conserving mass and
/// momentum through the merger, its orbit a rosette.
#[test]
fn black_hole_binary_inspirals_and_merges() {
    let preset = presets::find("bbh").unwrap();
    let mut sim = preset.simulation();
    let (m0, p0) = (
        sim.system.particles.total_mass(),
        sim.system.particles.momentum(),
    );
    let e0 = Elements::of_pair(&sim.system.particles, 0, 1, 1.0);
    // Elements at the last apocenter before the merger.
    let mut late = e0;
    while sim.merges().is_empty() {
        assert!(
            sim.system.time < 400.0,
            "no merger by t = {}",
            sim.system.time
        );
        let n = sim.apsides().unwrap().passages.len();
        let before = Elements::of_pair(&sim.system.particles, 0, 1, 1.0);
        sim.step();
        if sim.apsides().unwrap().passages.len() > n {
            late = before;
        }
    }
    assert!(late.a < 0.3 * e0.a, "a: {} → {}", e0.a, late.a);
    assert_eq!(sim.system.len(), 1);
    let p = &sim.system.particles;
    assert!((p.total_mass() - m0).abs() < 1e-12);
    // The 1PN momentum is conserved only to O(v⁴/c⁴), which near the
    // merger (v ≈ c/3 here) leaves the remnant drifting slowly.
    let drift = (p.momentum() - p0).length() / p.total_mass();
    assert!(drift < 0.005 * presets::BBH_C, "remnant moves at {drift}");
    let shifts = &sim.apsides().unwrap().shifts;
    assert!(shifts.len() >= 5 && shifts[0] > 0.3, "rosette: {shifts:?}");
}
