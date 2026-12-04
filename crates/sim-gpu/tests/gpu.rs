//! GPU tests. They need a GPU adapter and skip (with a message) when none
//! is available, e.g. on CI runners.

use sim_core::{DVec3, System, ic};
use sim_gpu::{Energies, GpuNBody, NBodyParams};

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
    let mut nb = GpuNBody::new(
        &device,
        &p,
        None,
        NBodyParams {
            dt: 0.01,
            softening: EPS as f32,
            g: 1.0,
        },
    );
    run(&mut nb, &device, &queue, 0); // initial forces + baseline
    let gpu = nb.read_state_blocking(&device, &queue);

    let sys = System::new(p.clone()).with_softening(EPS);
    let mut acc = vec![DVec3::ZERO; p.len()];
    sys.accelerations(&p.pos, &mut acc);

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
        NBodyParams {
            dt: 1.0 / 200.0,
            softening: EPS as f32,
            g: 1.0,
        },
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
    let mut params = NBodyParams {
        dt: 0.01,
        softening: 0.05,
        g: 1.0,
    };
    let mut nb = GpuNBody::new(&device, &p, None, params);
    run(&mut nb, &device, &queue, 0);
    let b0 = nb.baseline().unwrap();
    run(&mut nb, &device, &queue, 10);
    params.softening = 0.2;
    nb.set_params(&queue, params);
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
        NBodyParams {
            dt: dt as f32,
            softening: eps as f32,
            g: 1.0,
        },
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
