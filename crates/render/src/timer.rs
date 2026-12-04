//! GPU timing with timestamp queries, read back without stalling.
//!
//! A frame has a few named scopes (simulation compute, rendering), each a
//! begin/end timestamp pair. A scope may span several passes: its begin is
//! written by the first pass and its end by the last.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;

/// Number of timed scopes.
const SCOPES: u32 = 2;
/// Query resolve destinations must be 256-byte aligned.
const STRIDE: u64 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Simulation compute passes.
    Sim = 0,
    /// Scene, bloom and composite passes.
    Render = 1,
}

pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    /// Can this frame record timestamps (the readback buffer is free)?
    recording: bool,
    /// Query indices written in the frame being encoded (bit per index).
    written: u32,
    /// Scopes resolved into the readback in flight (bit per scope).
    pending: u32,
    period_ns: f64,
    last_ms: [Option<f64>; SCOPES as usize],
}

impl GpuTimer {
    /// Returns `None` when the device lacks `TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let size = STRIDE * SCOPES as u64;
        Some(Self {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("frame timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * SCOPES,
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
            recording: false,
            written: 0,
            pending: 0,
            period_ns: queue.get_timestamp_period() as f64,
            last_ms: [None; SCOPES as usize],
        })
    }

    /// Collect a finished measurement and decide whether this frame records.
    pub fn begin_frame(&mut self) {
        if self.state.load(Ordering::Acquire) == READY {
            if let Ok(view) = self.readback.get_mapped_range(..) {
                let t: &[u64] = bytemuck::cast_slice(&view);
                let per = (STRIDE / 8) as usize;
                for s in 0..SCOPES as usize {
                    let (a, b) = (t[s * per], t[s * per + 1]);
                    if self.pending & (1 << s) == 0 {
                        // Scope not run lately (e.g. no GPU simulation).
                        self.last_ms[s] = None;
                    } else if b > a {
                        self.last_ms[s] = Some((b - a) as f64 * self.period_ns * 1e-6);
                    }
                }
            }
            self.readback.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
        self.recording = self.state.load(Ordering::Acquire) == IDLE;
        self.written = 0;
    }

    fn indices(&mut self, scope: Scope, begin: bool, end: bool) -> (Option<u32>, Option<u32>) {
        if !self.recording {
            return (None, None);
        }
        let (b, e) = (2 * scope as u32, 2 * scope as u32 + 1);
        let b = begin.then_some(b);
        let e = end.then_some(e);
        for i in [b, e].into_iter().flatten() {
            self.written |= 1 << i;
        }
        (b, e)
    }

    /// Timestamp writes for a compute pass covering the whole `scope`.
    pub fn compute_writes(&mut self, scope: Scope) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (b, e) = self.indices(scope, true, true);
        b.map(|_| wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: b,
            end_of_pass_write_index: e,
        })
    }

    /// Timestamp writes for a render pass that begins and/or ends `scope`.
    pub fn render_writes(
        &mut self,
        scope: Scope,
        begin: bool,
        end: bool,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (b, e) = self.indices(scope, begin, end);
        (b.is_some() || e.is_some()).then_some(wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: b,
            end_of_pass_write_index: e,
        })
    }

    /// Resolve every complete scope; call after the last timed pass.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.recording {
            // A readback is in flight; `pending` describes it.
            return;
        }
        self.pending = 0;
        for s in 0..SCOPES {
            let pair = 0b11 << (2 * s);
            if self.written & pair == pair {
                encoder.resolve_query_set(
                    &self.query_set,
                    2 * s..2 * s + 2,
                    &self.resolve,
                    STRIDE * s as u64,
                );
                self.pending |= 1 << s;
            }
        }
        if self.pending != 0 {
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, None);
        }
    }

    /// Start the async readback; call after `queue.submit`.
    pub fn after_submit(&mut self) {
        if !self.recording || self.pending == 0 {
            return;
        }
        self.recording = false;
        self.state.store(MAPPING, Ordering::Release);
        let state = self.state.clone();
        self.readback.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { READY } else { IDLE }, Ordering::Release);
        });
    }

    pub fn last_ms(&self, scope: Scope) -> Option<f64> {
        self.last_ms[scope as usize]
    }
}
