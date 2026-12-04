//! The GPU Kerr tracer (f32) against the f64 reference tracer in
//! `sim_core::kerr`, pixel by pixel. Skips when no GPU adapter is available.

use sim_core::kerr::{Hit, Kerr, Observer, Screen, TraceSettings};
use sim_gpu::{GpuHit, KerrTracer, KerrView, Sky};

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
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q) as usize]
}

/// Trace `view` on both and check they agree.
fn compare(device: &wgpu::Device, queue: &wgpu::Queue, view: KerrView) {
    let (w, h) = (96u32, 64u32);
    let mut tracer = KerrTracer::with_hits(device, w, h);
    let gpu = tracer.trace_hits_blocking(device, queue, view);

    let kerr = Kerr::new(view.spin as f64);
    let obs = Observer {
        r: view.r as f64,
        theta: view.theta as f64,
        phi: view.phi as f64,
    };
    let screen = Screen {
        width: w,
        height: h,
        fov_y: view.fov_y as f64,
    };
    let set = TraceSettings {
        r_escape: view.r_escape() as f64,
        disk: view.disk_outer.map(|r| (kerr.isco(), r as f64)),
        ..TraceSettings::default()
    };
    let (mut same, mut disk_r, mut disk_g, mut sky_angle) = (0, vec![], vec![], vec![]);
    let mut kinds = [0; 4];
    for j in 0..h {
        for i in 0..w {
            let p = kerr.pixel_photon(&obs, &screen, i as f64 + 0.5, j as f64 + 0.5);
            let cpu = kerr.trace(&p, &set).hit;
            let g = gpu[(j * w + i) as usize];
            assert_ne!(g, GpuHit::Stuck, "pixel ({i}, {j})");
            match (cpu, g) {
                (Hit::Horizon, GpuHit::Horizon) => {
                    kinds[0] += 1;
                    same += 1;
                }
                (Hit::Escape { dir }, GpuHit::Escape(d)) => {
                    kinds[1] += 1;
                    same += 1;
                    let d = sim_core::DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64);
                    sky_angle.push(dir.angle_between(d));
                }
                (Hit::Disk { r, g, .. }, GpuHit::Disk { r: rg, g: gg, .. }) => {
                    kinds[2] += 1;
                    same += 1;
                    disk_r.push((rg as f64 - r).abs() / r);
                    disk_g.push((gg as f64 - g).abs() / g);
                }
                _ => {}
            }
        }
    }
    let total = (w * h) as usize;
    let agree = same as f64 / total as f64;
    let (r50, r99) = (quantile(&mut disk_r, 0.5), quantile(&mut disk_r, 0.99));
    let (g50, g99) = (quantile(&mut disk_g, 0.5), quantile(&mut disk_g, 0.99));
    let (s50, s99) = (
        quantile(&mut sky_angle, 0.5),
        quantile(&mut sky_angle, 0.99),
    );
    eprintln!(
        "a = {:+.3}, i = {:.0}°: agree {:.2}% (horizon {}, sky {}, disk {}); disk r {r50:.1e}/{r99:.1e}, g {g50:.1e}/{g99:.1e}; sky {s50:.1e}/{s99:.1e} rad",
        view.spin,
        view.theta.to_degrees(),
        100.0 * agree,
        kinds[0],
        kinds[1],
        kinds[2]
    );
    // Pixels whose rays graze the shadow or the disk edge may land
    // differently in f32; everything else must match.
    assert!(agree > 0.99, "only {:.2}% of pixels agree", 100.0 * agree);
    assert!(r50 < 1e-4 && r99 < 1e-2, "disk radius error {r50} / {r99}");
    assert!(g50 < 1e-4 && g99 < 1e-2, "redshift error {g50} / {g99}");
    assert!(
        s50 < 1e-3 && s99 < 3e-2,
        "sky direction error {s50} / {s99}"
    );
}

#[test]
fn gpu_tracer_matches_the_f64_reference() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter available; skipping");
        return;
    };
    let base = KerrView {
        sky: Sky::Stars,
        ..KerrView::default()
    };
    for view in [
        base,
        KerrView {
            spin: 0.0,
            r: 50.0,
            theta: 60f32.to_radians(),
            disk_outer: Some(15.0),
            fov_y: 0.5,
            ..base
        },
        KerrView {
            spin: -0.7,
            r: 20.0,
            theta: 85f32.to_radians(),
            phi: 1.0,
            disk_outer: Some(12.0),
            fov_y: 1.2,
            ..base
        },
        KerrView {
            spin: 0.998,
            r: 40.0,
            theta: 89f32.to_radians(),
            disk_outer: None,
            fov_y: 0.5,
            ..base
        },
    ] {
        compare(&device, &queue, view);
    }
}
