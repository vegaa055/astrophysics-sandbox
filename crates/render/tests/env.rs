//! The environment cube map against the WebGPU cube-map convention: a
//! particle seen from the centre in direction `d` must land in the texel
//! that a cube sampler reads for `d`. Skips when no GPU adapter is available.

use glam::Vec3;
use render::wgpu::util::DeviceExt;
use render::{EnvironmentMap, ParticleSource, wgpu};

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

/// Direction of texel centre (i, j) of `face`, per the cube-map face
/// selection table of the WebGPU (Vulkan, D3D) spec: s = (sc/|ma| + 1)/2,
/// t = (tc/|ma| + 1)/2, t growing down the rows.
fn texel_direction(face: usize, i: usize, j: usize, size: usize) -> Vec3 {
    let sc = 2.0 * (i as f32 + 0.5) / size as f32 - 1.0;
    let tc = 2.0 * (j as f32 + 0.5) / size as f32 - 1.0;
    match face {
        0 => Vec3::new(1.0, -tc, -sc),
        1 => Vec3::new(-1.0, -tc, sc),
        2 => Vec3::new(sc, 1.0, tc),
        3 => Vec3::new(sc, -1.0, -tc),
        4 => Vec3::new(sc, -tc, 1.0),
        _ => Vec3::new(-sc, -tc, -1.0),
    }
    .normalize()
}

/// Mip 0 of all six faces, as the largest raw f16 channel per texel
/// (positive halves order like their bit patterns).
fn read_faces(device: &wgpu::Device, queue: &wgpu::Queue, env: &EnvironmentMap) -> Vec<u16> {
    let size = env.size();
    let row = size * 8;
    assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * size * 6) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        env.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size),
            },
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map failed"));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .expect("device poll failed");
    let data = buffer.get_mapped_range(..).expect("mapped");
    let halves: &[u16] = bytemuck::cast_slice(&data);
    halves
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| c[..3].iter().map(|&h| h & 0x7fff).max().unwrap())
        .collect()
}

#[test]
fn particles_land_where_a_cube_sampler_looks() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter available; skipping");
        return;
    };
    let mut env = EnvironmentMap::new(&device, 64);
    // A few texels, so the sprite covers texel centres wherever it lands.
    env.point_size_px = 4.0;
    let size = env.size() as usize;
    let center = Vec3::new(1.0, -2.0, 0.5);
    let texel = 2.0 / size as f32;
    for d in [
        Vec3::new(0.9, 0.3, -0.2),
        Vec3::new(-0.8, -0.1, 0.4),
        Vec3::new(0.2, 0.95, 0.3),
        Vec3::new(-0.35, -0.9, -0.1),
        Vec3::new(0.3, -0.4, 0.85),
        Vec3::new(0.1, 0.25, -0.95),
        Vec3::new(0.6, 0.6, 0.55),
    ] {
        let d = d.normalize();
        let p = center + 7.0 * d;
        let pos = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[p.x, p.y, p.z, 1.0]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vel = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[0.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        env.set_particles(
            &device,
            Some(ParticleSource {
                pos: &pos,
                vel: &vel,
                count: 1,
            }),
        );
        env.update(&queue, center, (0.1, 100.0));
        let mut encoder = device.create_command_encoder(&Default::default());
        env.encode(&mut encoder);
        queue.submit([encoder.finish()]);
        let texels = read_faces(&device, &queue, &env);
        let (k, &peak) = texels.iter().enumerate().max_by_key(|(_, v)| **v).unwrap();
        assert!(peak > 0, "particle in direction {d} not drawn");
        let (face, j, i) = (k / (size * size), k / size % size, k % size);
        let seen = texel_direction(face, i, j, size);
        let angle = seen.angle_between(d);
        assert!(
            angle < 1.5 * texel,
            "direction {d}: brightest texel ({i}, {j}) of face {face} looks along {seen}, {angle} rad off"
        );
    }
}
