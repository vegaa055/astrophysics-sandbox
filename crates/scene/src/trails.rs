use render::PointVertex;
use sim_core::DVec3;

/// Ring buffer of recent positions for each body.
pub struct Trails {
    bodies: usize,
    len: usize,
    ring: Vec<DVec3>,
    head: usize,
    filled: usize,
    out: Vec<PointVertex>,
}

impl Trails {
    pub fn new(bodies: usize, len: usize) -> Self {
        Self {
            bodies,
            len,
            ring: vec![DVec3::ZERO; bodies * len],
            head: 0,
            filled: 0,
            out: Vec::with_capacity(bodies * len),
        }
    }

    pub fn bodies(&self) -> usize {
        self.bodies
    }

    /// Drop body `b`'s trail (it merged into another body).
    pub fn remove(&mut self, b: usize) {
        if b < self.bodies {
            self.ring.drain(b * self.len..(b + 1) * self.len);
            self.bodies -= 1;
        }
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.filled = 0;
    }

    /// Samples currently held per body.
    #[cfg(test)]
    pub fn filled(&self) -> usize {
        self.filled
    }

    pub fn push(&mut self, positions: &[DVec3]) {
        for (b, x) in positions.iter().take(self.bodies).enumerate() {
            self.ring[b * self.len + self.head] = *x;
        }
        self.head = (self.head + 1) % self.len;
        self.filled = (self.filled + 1).min(self.len);
    }

    /// Vertices for the renderer, `len` per body ordered oldest to newest,
    /// and the per-body sample count. Slots not yet filled repeat the oldest
    /// sample, which draws as zero-length (invisible) segments.
    pub fn vertices(&mut self, color: impl Fn(usize) -> f32) -> (&[PointVertex], usize) {
        self.out.clear();
        if self.filled < 2 {
            return (&self.out, 0);
        }
        let oldest = (self.head + self.len - self.filled) % self.len;
        for b in 0..self.bodies {
            let c = color(b);
            let base = b * self.len;
            for k in 0..self.len {
                let age_slot = k.saturating_sub(self.len - self.filled);
                let idx = (oldest + age_slot) % self.len;
                self.out.push(PointVertex::new(self.ring[base + idx], c));
            }
        }
        (&self.out, self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertices_are_oldest_first_and_padded() {
        let mut t = Trails::new(2, 4);
        for k in 0..3 {
            let x = DVec3::splat(k as f64);
            t.push(&[x, -x]);
        }
        let (v, len) = t.vertices(|_| 0.0);
        assert_eq!(len, 4);
        let xs: Vec<f32> = v.iter().map(|p| p.pos[0]).collect();
        // Body 0: padded with the oldest sample, then 0, 1, 2.
        assert_eq!(&xs[..4], &[0.0, 0.0, 1.0, 2.0]);
        assert_eq!(&xs[4..], &[0.0, 0.0, -1.0, -2.0]);

        // Wrap around: 3 and 4 overwrite the oldest slots.
        t.push(&[DVec3::splat(3.0), DVec3::ZERO]);
        t.push(&[DVec3::splat(4.0), DVec3::ZERO]);
        let (v, _) = t.vertices(|_| 0.0);
        let xs: Vec<f32> = v[..4].iter().map(|p| p.pos[0]).collect();
        assert_eq!(xs, vec![1.0, 2.0, 3.0, 4.0]);
    }
}
