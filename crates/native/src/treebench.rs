//! `--tree-bench`: the Barnes–Hut solver against direct summation for one
//! scene over a range of particle counts and opening angles. No window.
//!
//! For each N it times a step with each solver (wall clock around a
//! blocking submit of several steps), and measures the tree's force error
//! against an f64 direct sum over a random sample of particles.

use std::time::Instant;

use render::wgpu;
use scene::{GpuRun, Scenario, Scene, Solver};
use sim_gpu::{GpuNBody, NBodyParams};

/// Particles whose forces are checked against the f64 reference.
const SAMPLE: usize = 2048;

pub struct TreeBench {
    pub scenario: Scenario,
    pub counts: Vec<usize>,
    pub thetas: Vec<f32>,
    /// Skip timing direct summation above this many particles (O(N²)).
    pub direct_max: usize,
}

impl Default for TreeBench {
    fn default() -> Self {
        Self {
            scenario: Scenario {
                scene: "plummer".into(),
                ..Scenario::default()
            },
            counts: vec![16_384, 65_536, 262_144, 1_048_576],
            thetas: vec![0.3, 0.5, 0.7, 0.9],
            direct_max: 262_144,
        }
    }
}

pub fn device() -> (wgpu::Device, wgpu::Queue, String) {
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        }
        .with_env(),
    );
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("no GPU adapter");
    let info = adapter.get_info();
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
        max_buffer_size: adapter.limits().max_buffer_size,
        ..wgpu::Limits::defaults()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .expect("no GPU device");
    (device, queue, format!("{} ({:?})", info.name, info.backend))
}

pub fn wait(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .expect("device poll failed");
}

/// Milliseconds per step, from blocking runs of `steps` steps after a
/// warm-up (median of five).
fn time_steps(nb: &mut GpuNBody, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) -> f64 {
    let submit = |nb: &mut GpuNBody, k: u32| {
        let mut encoder = device.create_command_encoder(&Default::default());
        nb.encode(&mut encoder, k, None);
        queue.submit([encoder.finish()]);
        nb.after_submit();
        wait(device);
        nb.collect();
    };
    submit(nb, 0);
    submit(nb, 1);
    let mut ms: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            submit(nb, steps);
            t.elapsed().as_secs_f64() * 1e3 / steps as f64
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[2]
}

/// Relative errors |a − a_ref| / |a_ref| of `acc` at `sample`, against an
/// f64 direct sum over the f32 positions the GPU uses (in parallel).
fn force_errors(pos: &[[f32; 4]], acc: &[[f32; 4]], sample: &[usize], eps: f64) -> Vec<f64> {
    let eps2 = eps * eps;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = sample.len().div_ceil(threads);
    let mut errs: Vec<f64> = std::thread::scope(|s| {
        let handles: Vec<_> = sample
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    part.iter()
                        .map(|&i| {
                            let xi = [pos[i][0] as f64, pos[i][1] as f64, pos[i][2] as f64];
                            let mut a = [0.0f64; 3];
                            for p in pos {
                                let d = [
                                    p[0] as f64 - xi[0],
                                    p[1] as f64 - xi[1],
                                    p[2] as f64 - xi[2],
                                ];
                                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps2;
                                let f = p[3] as f64 / (r2 * r2.sqrt());
                                for k in 0..3 {
                                    a[k] += f * d[k];
                                }
                            }
                            let g = acc[i];
                            let e: f64 = (0..3).map(|k| (g[k] as f64 - a[k]).powi(2)).sum();
                            let r: f64 = a.iter().map(|x| x * x).sum();
                            (e / r).sqrt()
                        })
                        .collect::<Vec<f64>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("reference thread panicked"))
            .collect()
    });
    errs.sort_by(f64::total_cmp);
    errs
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q) as usize]
}

pub fn run(bench: &TreeBench) {
    let (device, queue, adapter) = device();
    println!("adapter  {adapter}");
    println!("scene    {}", bench.scenario.scene);
    println!(
        "{:>9} {:>6} {:>10} {:>12} {:>10} {:>10} {:>10} {:>9}",
        "N", "θ", "ms/step", "interactions", "median", "99%", "max", "fallback"
    );
    for &n in &bench.counts {
        let scenario = Scenario {
            n: Some(n),
            ..bench.scenario.clone()
        };
        let scene = match Scene::from_scenario(&scenario) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        };
        let Some(run): Option<&GpuRun> = scene.gpu_run() else {
            eprintln!("{} is not a GPU scene", scenario.scene);
            return;
        };
        let particles = run.initial_particles();
        let base = NBodyParams {
            solver: Solver::Direct,
            ..run.params()
        };
        let n = particles.len();
        // About a second of work per timing at any N.
        let steps = ((4e9 / (n as f64 * (n as f64).log2() * 300.0)) as u32).clamp(5, 50);
        if n <= bench.direct_max {
            let mut nb = GpuNBody::new(&device, particles, None, base);
            let ms = time_steps(&mut nb, &device, &queue, steps.min(5));
            println!("{n:>9} {:>6} {ms:>10.2}", "direct");
        }
        let mut rng = sim_core::rng::Rng::new(n as u64);
        let sample: Vec<usize> = (0..SAMPLE.min(n))
            .map(|_| (rng.uniform() * n as f64) as usize % n)
            .collect();
        for &theta in &bench.thetas {
            let params = NBodyParams {
                solver: Solver::Tree { theta },
                ..base
            };
            let mut nb = GpuNBody::new(&device, particles, None, params);
            // Forces of the initial state first, for the error.
            let mut encoder = device.create_command_encoder(&Default::default());
            nb.encode(&mut encoder, 0, None);
            queue.submit([encoder.finish()]);
            nb.after_submit();
            wait(&device);
            let state = nb.read_state_blocking(&device, &queue);
            let stats = nb
                .tree_stats_blocking(&device, &queue)
                .expect("tree solver");
            let errs = force_errors(&state.pos, &state.acc, &sample, base.softening as f64);
            let ms = time_steps(&mut nb, &device, &queue, steps);
            println!(
                "{n:>9} {theta:>6.2} {ms:>10.2} {:>12.0} {:>9.3}% {:>9.3}% {:>9.3}% {:>9}",
                stats.interactions_per_particle,
                100.0 * quantile(&errs, 0.5),
                100.0 * quantile(&errs, 0.99),
                100.0 * errs[errs.len() - 1],
                stats.fallback_groups,
            );
        }
    }
}
