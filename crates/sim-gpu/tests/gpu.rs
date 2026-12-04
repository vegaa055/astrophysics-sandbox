//! GPU tests. They need a GPU adapter and skip (with a message) when none
//! is available, e.g. on CI runners.

use sim_core::{DVec3, System, ic};
use sim_gpu::{Energies, GpuNBody, LAGRANGIAN_FRACTIONS, NBodyParams, Solver};

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
        ..wgpu::Limits::defaults()
    };
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .ok()
}

macro_rules! gpu_or_skip {
    () => {
        match device() {
            Some(d) => d,
            None => {
                eprintln!("no GPU adapter available; skipping");
                return;
            }
        }
    };
}

fn wait(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
}

/// Encode `steps`, submit, and collect any finished energy readback.
fn run(nb: &mut GpuNBody, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) {
    let mut encoder = device.create_command_encoder(&Default::default());
    nb.encode(&mut encoder, steps, None);
    queue.submit([encoder.finish()]);
    nb.after_submit();
    wait(device);
    nb.collect();
}

const EPS: f64 = 0.05;

#[test]
fn forces_and_energies_match_the_f64_cpu_reference() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(4096, 3);
    let mut nb = GpuNBody::new(&device, &p, None, NBodyParams::direct(0.01, EPS as f32));
    run(&mut nb, &device, &queue, 0); // initial forces + baseline
    let gpu = nb.read_state_blocking(&device, &queue);

    let sys = System::new(p.clone()).with_softening(EPS);
    let mut acc = vec![DVec3::ZERO; p.len()];
    sys.accelerations(&p.pos, &p.vel, &mut acc);

    // Errors relative to the RMS acceleration, so particles near the centre
    // (where the net force nearly cancels) don't dominate.
    let rms = (acc.iter().map(|a| a.length_squared()).sum::<f64>() / acc.len() as f64).sqrt();
    let mut errs: Vec<f64> = acc
        .iter()
        .zip(&gpu.acc)
        .map(|(a, g)| (DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64) - *a).length() / rms)
        .collect();
    errs.sort_by(f64::total_cmp);
    let (median, max) = (errs[errs.len() / 2], errs[errs.len() - 1]);
    println!("acceleration error / rms: median {median:.2e}, max {max:.2e}");
    assert!(
        median < 1e-5 && max < 1e-4,
        "median {median:e}, max {max:e}"
    );

    // Energies reduced on the GPU against f64 sums on the CPU.
    let e = nb.baseline().expect("baseline measured at t = 0");
    let (k, w) = (sys.kinetic_energy(), sys.potential_energy());
    println!(
        "K: gpu {} cpu {k};  W: gpu {} cpu {w}",
        e.kinetic, e.potential
    );
    assert!(((e.kinetic - k) / k).abs() < 1e-5);
    assert!(((e.potential - w) / w).abs() < 1e-5);
    assert!((e.mass - 1.0).abs() < 1e-5);
}

#[test]
fn plummer_sphere_stays_in_virial_equilibrium() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(4096, 11);
    let mut nb = GpuNBody::new(
        &device,
        &p,
        None,
        NBodyParams::direct(1.0 / 200.0, EPS as f32),
    );
    run(&mut nb, &device, &queue, 0);
    let base = nb.baseline().unwrap();

    // About 3.5 crossing times, measuring every 50 steps.
    let mut history: Vec<Energies> = vec![base];
    for _ in 0..40 {
        run(&mut nb, &device, &queue, 50);
        history.push(nb.latest().unwrap());
    }
    let last = history.last().unwrap();
    let worst_de = history
        .iter()
        .map(|e| e.energy_error(&base))
        .fold(0.0, f64::max);
    let q: Vec<f64> = history.iter().map(Energies::virial_ratio).collect();
    let (q_min, q_max) = q
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let p_drift = last.momentum.iter().map(|c| c * c).sum::<f64>().sqrt();
    println!(
        "t = {:.2}: 2K/|W| in [{q_min:.3}, {q_max:.3}], max |dE/E| = {worst_de:.2e}, |P| = {p_drift:.1e}",
        last.time
    );

    assert!((last.time - 10.0).abs() < 1e-6);
    assert!(q_min > 0.9 && q_max < 1.1, "virial ratio left equilibrium");
    assert!(worst_de < 2e-3, "energy error {worst_de:e}");
    assert!(p_drift < 1e-4, "momentum drift {p_drift:e}");
}

#[test]
fn changing_softening_remeasures_the_baseline() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(512, 2);
    let mut params = NBodyParams::direct(0.01, 0.05);
    let mut nb = GpuNBody::new(&device, &p, None, params);
    run(&mut nb, &device, &queue, 0);
    let b0 = nb.baseline().unwrap();
    run(&mut nb, &device, &queue, 10);
    params.softening = 0.2;
    nb.set_params(&device, &queue, params);
    assert!(nb.baseline().is_none());
    run(&mut nb, &device, &queue, 10); // re-measures before stepping
    let b1 = nb.baseline().unwrap();
    assert!(
        b1.potential > b0.potential,
        "more softening, shallower potential"
    );
    assert!(
        (b1.time - 0.1).abs() < 1e-6,
        "baseline taken at the switch, t = {}",
        b1.time
    );
}

/// A Toomre-style restricted encounter: only the two nuclei are sources,
/// and the GPU trajectory follows the f64 CPU leapfrog.
#[test]
fn restricted_encounter_matches_the_cpu_and_tracks_nuclei() {
    use sim_core::ic::galaxy::{Orbit, Restricted, Spin, restricted_encounter};
    use sim_core::{IntegratorKind, Simulation};
    let (device, queue) = gpu_or_skip!();
    let eps = 0.02;
    let setup = Restricted {
        mass_ratio: 0.5,
        orbit: Orbit {
            pericenter: 1.5,
            eccentricity: 1.0,
            separation: 4.0,
        },
        spins: [Spin::default(), Spin::default()],
        inner_radius: 0.2,
        outer_radius: 0.7,
        softening: eps,
    };
    let gal = restricted_encounter(&setup, 3000, 4, 1.0);
    let dt = 0.002;
    let mut nb = GpuNBody::new(
        &device,
        &gal.particles,
        None,
        NBodyParams::direct(dt as f32, eps as f32),
    );
    assert_eq!(nb.sources(), 2);
    nb.set_tracked(&device, &gal.nuclei);
    run(&mut nb, &device, &queue, 0); // forces + baseline
    for _ in 0..10 {
        run(&mut nb, &device, &queue, 100);
    }
    run(&mut nb, &device, &queue, 0); // land the last tracked readback
    let gpu = nb.read_state_blocking(&device, &queue);

    let mut cpu = Simulation::new(
        System::new(gal.particles.clone()).with_softening(eps),
        IntegratorKind::Leapfrog,
        dt,
    );
    cpu.advance(1000.0 * dt, 1000);
    // Relative position error, measured against each particle's distance
    // from its host: f32 round-off over 1000 steps.
    let mut worst = 0.0f64;
    for i in 0..gal.len() {
        let x = cpu.system.particles.pos[i];
        let g = DVec3::new(
            gpu.pos[i][0] as f64,
            gpu.pos[i][1] as f64,
            gpu.pos[i][2] as f64,
        );
        worst = worst.max((g - x).length());
    }
    println!("worst position difference after 1000 steps: {worst:.2e}");
    assert!(worst < 2e-3, "{worst}");

    let tracked = nb.tracked_positions();
    assert_eq!(tracked.len(), 2);
    for (k, t) in tracked.iter().enumerate() {
        let x = cpu.system.particles.pos[k];
        let d = DVec3::new(t[0] as f64, t[1] as f64, t[2] as f64) - x;
        assert!(d.length() < 1e-4, "nucleus {k} tracked at {t:?}, CPU {x}");
    }
}

/// Accelerations from one force evaluation of `p` with `solver`.
fn forces(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    p: &sim_core::Particles,
    solver: Solver,
) -> (GpuNBody, Vec<[f32; 4]>) {
    let mut nb = GpuNBody::new(
        device,
        p,
        None,
        NBodyParams {
            solver,
            ..NBodyParams::direct(0.01, EPS as f32)
        },
    );
    run(&mut nb, device, queue, 0);
    let acc = nb.read_state_blocking(device, queue).acc;
    (nb, acc)
}

/// Relative acceleration errors |a − a_ref| / |a_ref|, sorted, and the
/// relative potential errors, sorted.
fn errors(acc: &[[f32; 4]], reference: &[[f32; 4]]) -> (Vec<f64>, Vec<f64>) {
    let v = |a: &[f32; 4]| DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
    let mut da: Vec<f64> = acc
        .iter()
        .zip(reference)
        .map(|(a, r)| (v(a) - v(r)).length() / v(r).length())
        .collect();
    let mut dphi: Vec<f64> = acc
        .iter()
        .zip(reference)
        .map(|(a, r)| ((a[3] - r[3]) / r[3]).abs() as f64)
        .collect();
    da.sort_by(f64::total_cmp);
    dphi.sort_by(f64::total_cmp);
    (da, dphi)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q) as usize]
}

#[test]
fn tree_forces_converge_to_direct_summation() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(20_000, 5);
    let (_, direct) = forces(&device, &queue, &p, Solver::Direct);
    let mut last = f64::MAX;
    for theta in [1.0, 0.7, 0.5, 0.3, 0.1] {
        let (nb, acc) = forces(&device, &queue, &p, Solver::Tree { theta });
        let stats = nb.tree_stats_blocking(&device, &queue).unwrap();
        assert_eq!(stats.nodes, p.len() as u32 - 1);
        let (da, dphi) = errors(&acc, &direct);
        let (median, p99) = (quantile(&da, 0.5), quantile(&da, 0.99));
        println!(
            "θ = {theta}: |Δa|/|a| median {median:.2e}, 99% {p99:.2e}; |Δφ/φ| median {:.2e}; {:.0} interactions/particle",
            quantile(&dphi, 0.5),
            stats.interactions_per_particle
        );
        assert!(median < last, "error must fall with θ");
        last = median;
        if theta <= 0.5 {
            assert!(median < 5e-3, "θ = {theta}: median {median:e}");
        }
    }
    assert!(last < 1e-4, "θ = 0.1 is nearly exact: {last:e}");
}

/// Small and awkward sizes, and many particles sharing a position (equal
/// Morton keys, so the tree splits on the index tie-break).
#[test]
fn tree_handles_small_counts_and_duplicate_positions() {
    let (device, queue) = gpu_or_skip!();
    let mut cases: Vec<sim_core::Particles> = [2usize, 3, 255, 256, 257, 1000]
        .iter()
        .map(|&n| ic::plummer_sphere(n, n as u64))
        .collect();
    // 3000 particles on 27 lattice points, plus a few loners.
    let mut dup = ic::plummer_sphere(3010, 9);
    for (i, x) in dup.pos.iter_mut().take(3000).enumerate() {
        let c = |k: usize| ((i / k) % 3) as f64 - 1.0;
        *x = DVec3::new(c(1), c(3), c(9));
    }
    cases.push(dup);
    for (k, p) in cases.iter().enumerate() {
        let lattice = k == cases.len() - 1;
        let (_, direct) = forces(&device, &queue, p, Solver::Direct);
        for theta in [0.5, 0.1] {
            let (nb, acc) = forces(&device, &queue, p, Solver::Tree { theta });
            assert_eq!(
                nb.tree_stats_blocking(&device, &queue).map(|s| s.nodes),
                Some(p.len() as u32 - 1),
                "n = {}",
                p.len()
            );
            let (da, _) = errors(&acc, &direct);
            let median = quantile(&da, 0.5);
            println!(
                "n = {}{}, θ = {theta}: median {median:.2e}, max {:.2e}",
                p.len(),
                if lattice { " (lattice)" } else { "" },
                da[da.len() - 1]
            );
            // Point masses on a lattice are the monopole's worst case (the
            // quadrupole errors all line up), so only demand convergence.
            let limit = if theta < 0.2 {
                2e-3
            } else if lattice {
                5e-2
            } else {
                5e-3
            };
            assert!(
                median < limit,
                "n = {}, θ = {theta}: median {median:e}",
                p.len()
            );
        }
    }
}

#[test]
fn tree_conserves_energy_in_a_plummer_sphere() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(16_384, 21);
    let mut nb = GpuNBody::new(
        &device,
        &p,
        None,
        NBodyParams {
            solver: Solver::Tree { theta: 0.5 },
            ..NBodyParams::direct(1.0 / 200.0, EPS as f32)
        },
    );
    run(&mut nb, &device, &queue, 0);
    let base = nb.baseline().unwrap();
    let mut worst = 0.0f64;
    let mut q = (f64::MAX, f64::MIN);
    for _ in 0..20 {
        run(&mut nb, &device, &queue, 50);
        let e = nb.latest().unwrap();
        worst = worst.max(e.energy_error(&base));
        let v = e.virial_ratio();
        q = (q.0.min(v), q.1.max(v));
    }
    println!(
        "t = {:.1}: max |dE/E| = {worst:.2e}, 2K/|W| in [{:.3}, {:.3}]",
        nb.time(),
        q.0,
        q.1
    );
    assert!(worst < 5e-3, "energy error {worst:e}");
    assert!(q.0 > 0.9 && q.1 < 1.1);
}

#[test]
fn switching_solver_recomputes_forces() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(4096, 8);
    let mut params = NBodyParams::direct(0.01, EPS as f32);
    let mut nb = GpuNBody::new(&device, &p, None, params);
    // The first encode after creation or a solver change only computes
    // forces and measures the baseline; the second steps.
    run(&mut nb, &device, &queue, 0);
    run(&mut nb, &device, &queue, 5);
    params.solver = Solver::Tree { theta: 3.0 };
    nb.set_params(&device, &queue, params);
    assert_eq!(nb.solver(), Solver::Tree { theta: 1.0 }, "θ clamped");
    assert!(nb.baseline().is_none());
    run(&mut nb, &device, &queue, 5);
    assert!(nb.baseline().is_some());
    run(&mut nb, &device, &queue, 5);
    assert_eq!(
        nb.tree_stats_blocking(&device, &queue).map(|s| s.nodes),
        Some(4095)
    );
    params.solver = Solver::Direct;
    nb.set_params(&device, &queue, params);
    run(&mut nb, &device, &queue, 5);
    run(&mut nb, &device, &queue, 5);
    assert_eq!(
        nb.tree_stats_blocking(&device, &queue).map(|s| s.nodes),
        None
    );
    assert!((nb.time() - 0.15).abs() < 1e-6, "t = {}", nb.time());
}

/// A fixed Paczyński–Wiita point mass: a test particle on a circular orbit
/// (v² = GM r / (r − r_s)²) stays on it, and one released at rest inside
/// the capture radius 2 r_s is swallowed.
#[test]
fn central_mass_keeps_circular_orbits_and_swallows_plungers() {
    use sim_gpu::CentralMass;
    let (device, queue) = gpu_or_skip!();
    let (m, r_s, r): (f64, f64, f64) = (1.0, 0.2, 3.0);
    let mut p = sim_core::Particles::default();
    let v = (m * r).sqrt() / (r - r_s);
    p.push(0.0, DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, v, 0.0));
    p.push(0.0, DVec3::new(0.0, 0.3, 0.0), DVec3::ZERO);
    let params = NBodyParams {
        central: CentralMass {
            mass: m as f32,
            r_s: r_s as f32,
        },
        ..NBodyParams::direct(2e-3, 1e-3)
    };
    let tags = [0.5, 0.5];
    let mut nb = GpuNBody::new(&device, &p, Some(&tags), params);
    let period = std::f64::consts::TAU * r / v;
    let steps = (2.0 * period / 2e-3) as u32;
    run(&mut nb, &device, &queue, 0);
    run(&mut nb, &device, &queue, steps);
    let state = nb.read_state_blocking(&device, &queue);
    let [x, y, z, _] = state.pos[0];
    let radius = ((x * x + y * y + z * z) as f64).sqrt();
    assert!(
        (radius - r).abs() < 2e-3,
        "circular orbit drifted to r = {radius}"
    );
    assert_eq!(state.vel[1][3], -2.0, "plunging particle not swallowed");
    assert_eq!(state.pos[1], [0.0; 4]);
}

/// The mass profile reduced on the GPU gives the Lagrangian radii of a
/// Plummer sphere, r_f = a / √(f^(−2/3) − 1) (with f measured inside the
/// sampler's truncation at 10 a, which holds 98.5% of the mass).
#[test]
fn lagrangian_radii_match_the_plummer_profile() {
    let (device, queue) = gpu_or_skip!();
    let p = ic::plummer_sphere(65_536, 5);
    let mut nb = GpuNBody::new(&device, &p, None, NBodyParams::direct(1e-3, EPS as f32));
    run(&mut nb, &device, &queue, 0);
    let e = nb.baseline().unwrap();
    let a = 3.0 * std::f64::consts::PI / 16.0;
    let inside = 1000f64 / 101f64.powf(1.5);
    for (f, r) in LAGRANGIAN_FRACTIONS.iter().zip(e.lagrangian) {
        let want = a / ((f * inside).powf(-2.0 / 3.0) - 1.0).sqrt();
        println!("{f}: r = {r:.4}, Plummer {want:.4}");
        assert!((r / want - 1.0).abs() < 0.03, "r_{f} = {r}, want {want}");
    }
}
