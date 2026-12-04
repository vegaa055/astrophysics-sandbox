//! The GPU Kerr tracer (f32) against the f64 reference tracer in
//! `sim_core::kerr`, pixel by pixel. Skips when no GPU adapter is available.

use sim_core::kerr::{Hit, Kerr, Observer, Screen, TraceSettings};
use sim_gpu::{GpuHit, KerrTracer, KerrView, Lens, Sky};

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

/// Far from the hole the thin-lens deflection α = (2M/b)(1 + cos θ) is the
/// first post-Minkowskian term of the geodesics; what it leaves out
/// (15πM²/4b², and the spin's frame dragging ~4aM/b²) falls off as 1/b².
#[test]
fn thin_lens_matches_geodesics_far_from_the_hole() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter available; skipping");
        return;
    };
    let (w, h) = (96u32, 64u32);
    let mut tracer = KerrTracer::with_hits(&device, w, h);
    for spin in [0.0f32, 0.9] {
        let view = KerrView {
            spin,
            r: 200.0,
            theta: 1.2,
            fov_y: 0.6,
            disk_outer: None,
            sky: Sky::Stars,
            ..KerrView::default()
        };
        let exact = tracer.trace_hits_blocking(&device, &queue, view);
        let thin = tracer.trace_hits_blocking(
            &device,
            &queue,
            KerrView {
                lens: Lens::ThinLens,
                ..view
            },
        );
        let tan_half = (0.5 * view.fov_y).tan();
        let (mut worst, mut far_worst, mut mismatched) = (0.0f32, 0.0f32, 0);
        for j in 0..h {
            for i in 0..w {
                let x = (2.0 * (i as f32 + 0.5) / w as f32 - 1.0) * tan_half * w as f32 / h as f32;
                let y = (1.0 - 2.0 * (j as f32 + 0.5) / h as f32) * tan_half;
                let tan_psi = (x * x + y * y).sqrt();
                let b = view.r * tan_psi / (1.0 + tan_psi * tan_psi).sqrt();
                let k = (j * w + i) as usize;
                match (exact[k], thin[k]) {
                    (GpuHit::Escape(a), GpuHit::Escape(c)) => {
                        let v = |d: [f32; 3]| {
                            sim_core::DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64)
                        };
                        let err = v(a).angle_between(v(c)) as f32;
                        if b > 20.0 {
                            // Normalised by the size of the neglected terms.
                            worst = worst.max(err * b * b);
                            far_worst = far_worst.max(err);
                        }
                    }
                    (GpuHit::Horizon, GpuHit::Horizon) => {}
                    // Only rays grazing the shadow may disagree: the thin
                    // lens has the round shadow of radius √27 M, the Kerr
                    // shadow is shifted by up to ~2a and flattened.
                    _ => {
                        assert!(
                            (b - 27f32.sqrt()).abs() < 1.0 + 2.5 * spin,
                            "a = {spin}: pixel ({i}, {j}) at b = {b} differs: {:?} vs {:?}",
                            exact[k],
                            thin[k]
                        );
                        mismatched += 1;
                    }
                }
            }
        }
        eprintln!(
            "a = {spin}: thin lens error · b² ≤ {worst:.2} M² for b > 20 M (≤ {far_worst:.1e} rad), {mismatched} pixels on the shadow edge differ"
        );
        // Bounded error · b² is the 1/b² fall-off; its size is that of the
        // neglected terms (with room for the observer's finite distance).
        let neglected = 15.0 * std::f32::consts::PI / 4.0 + 4.0 * spin;
        assert!(
            worst < 1.4 * neglected,
            "thin lens error · b² = {worst} M², neglected terms ~{neglected} M²"
        );
    }
}
