//! Body storage. Positions, velocities and accelerations live in three equal buffers that trade
//! roles whenever the bodies are reordered, so that a sort never has to copy anything back:
//! new positions go where the (by then useless) accelerations were, new velocities where the
//! positions were.

use crate::gpu::{Gpu, Kernel};

pub struct Bodies {
    pub n: u32,
    buffers: [wgpu::Buffer; 3],
}

/// Which buffer plays which role. Advances with every sort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Epoch(usize);

/// One bind group for each epoch.
pub struct Bindings([wgpu::BindGroup; 3]);

impl Bindings {
    pub fn each(make: impl Fn(Epoch) -> wgpu::BindGroup) -> Self {
        Self([0, 1, 2].map(|e| make(Epoch(e))))
    }
}

impl Epoch {
    pub fn next(self) -> Self {
        Self((self.0 + 2) % 3)
    }
}

impl Bodies {
    /// Uploads bodies given as `(x, y, z, mass)` and `(vx, vy, vz, tag)`.
    pub fn new(gpu: &Gpu, pos: &[[f32; 4]], vel: &[[f32; 4]]) -> Self {
        assert_eq!(pos.len(), vel.len());
        let size = size_of_val(pos) as u64;
        let buffers = ["bodies a", "bodies b", "bodies c"].map(|label| gpu.storage(label, size));
        let bodies = Self { n: pos.len() as u32, buffers };
        let start = Epoch::default();
        gpu.queue.write_buffer(bodies.pos(start), 0, bytemuck::cast_slice(pos));
        gpu.queue.write_buffer(bodies.vel(start), 0, bytemuck::cast_slice(vel));
        bodies
    }

    /// `(x, y, z, mass)`
    pub fn pos(&self, e: Epoch) -> &wgpu::Buffer {
        &self.buffers[e.0]
    }

    /// `(vx, vy, vz, tag)`
    pub fn vel(&self, e: Epoch) -> &wgpu::Buffer {
        &self.buffers[(e.0 + 1) % 3]
    }

    /// `(ax, ay, az, potential)`, with the potential positive.
    pub fn acc(&self, e: Epoch) -> &wgpu::Buffer {
        &self.buffers[(e.0 + 2) % 3]
    }

    /// Binds a kernel's buffers for every epoch.
    pub fn bind<'a, const N: usize>(
        &'a self,
        gpu: &Gpu,
        kernel: &Kernel,
        buffers: impl Fn(Epoch) -> [&'a wgpu::Buffer; N],
    ) -> Bindings {
        Bindings::each(|e| kernel.bind(gpu, &buffers(e)))
    }
}

impl std::ops::Index<Epoch> for Bindings {
    type Output = wgpu::BindGroup;

    fn index(&self, e: Epoch) -> &wgpu::BindGroup {
        &self.0[e.0]
    }
}
