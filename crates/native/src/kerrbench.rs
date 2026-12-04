//! `--kerr-bench`: GPU time of one full-resolution pass of the Kerr ray
//! tracer (one geodesic per pixel) for every black hole scene at a few
//! image sizes. No window.

use std::time::Instant;

use scene::{BLACK_HOLE_PRESETS, Scene};
use sim_gpu::KerrTracer;

use crate::treebench::{device, wait};

pub fn run(sizes: &[(u32, u32)]) {
    let (device, queue, adapter) = device();
    println!("adapter  {adapter}");
    println!(
        "{:<16} {:>10} {:>10} {:>12} {:>14}",
        "scene", "size", "ms/pass", "Mrays/s", "64 samples"
    );
    for preset in BLACK_HOLE_PRESETS {
        let scene = Scene::load(preset.id, 0, 0).expect("catalog scene");
        let view = scene.black_hole().expect("black hole").initial_view();
        for &(w, h) in sizes {
            let mut tracer = KerrTracer::new(&device, w, h);
            tracer.moving_stride = 1;
            tracer.max_samples = u32::MAX;
            tracer.set_view(&device, &queue, view);
            tracer.restart();
            let mut pass = || {
                tracer.prepare(&queue);
                let mut encoder = device.create_command_encoder(&Default::default());
                tracer.encode(&mut encoder, None);
                queue.submit([encoder.finish()]);
                wait(&device);
            };
            pass();
            let mut ms: Vec<f64> = (0..7)
                .map(|_| {
                    let t = Instant::now();
                    pass();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            let m = ms[3];
            println!(
                "{:<16} {:>10} {m:>10.2} {:>12.0} {:>12.2} s",
                preset.id,
                format!("{w}×{h}"),
                w as f64 * h as f64 / (m * 1e3),
                64.0 * m / 1e3
            );
        }
    }
}
