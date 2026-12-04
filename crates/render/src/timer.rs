//! GPU pass timing with timestamp queries, read back without stalling.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;

pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    /// Was a measurement recorded in the frame being encoded?
    in_flight: bool,
    period_ns: f32,
    last_ms: Option<f64>,
}

impl GpuTimer {
    /// Returns `None` when the device lacks `TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let size = 2 * wgpu::QUERY_SIZE as u64;
        Some(Self {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("frame timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(IDLE)),
            in_flight: false,
            period_ns: queue.get_timestamp_period(),
            last_ms: None,
        })
    }

    /// Collect a finished measurement, then return the timestamp writes for
    /// this frame's pass if the readback buffer is free to receive them.
    pub fn begin_frame(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if self.state.load(Ordering::Acquire) == READY {
            if let Ok(view) = self.readback.get_mapped_range(..) {
                let t: &[u64] = bytemuck::cast_slice(&view);
                if t[1] > t[0] {
                    self.last_ms = Some((t[1] - t[0]) as f64 * self.period_ns as f64 * 1e-6);
                }
            }
            self.readback.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
        self.in_flight = self.state.load(Ordering::Acquire) == IDLE;
        self.in_flight.then_some(wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }

    /// Record the resolve and copy after the timed pass.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.in_flight {
            encoder.resolve_query_set(&self.query_set, 0..2, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, None);
        }
    }

    /// Start the async readback; call after `queue.submit`.
    pub fn after_submit(&mut self) {
        if !self.in_flight {
            return;
        }
        self.in_flight = false;
        self.state.store(MAPPING, Ordering::Release);
        let state = self.state.clone();
        self.readback.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { READY } else { IDLE }, Ordering::Release);
        });
    }

    pub fn last_ms(&self) -> Option<f64> {
        self.last_ms
    }
}
