//! Thin layer over wgpu: device setup, compute kernels, and GPU timestamp profiling.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use bytemuck::Pod;

/// An open device plus everything needed to build kernels on it.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
}

/// Features the simulation cannot run without.
const REQUIRED: wgpu::Features = wgpu::Features::IMMEDIATES.union(wgpu::Features::SUBGROUP);
/// Features used when present.
const OPTIONAL: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY
    .union(wgpu::Features::FLOAT32_BLENDABLE)
    .union(wgpu::Features::FLOAT32_FILTERABLE);

impl Gpu {
    /// Connects to the graphics drivers. OpenGL cannot run the simulation, so it is left out;
    /// otherwise it might get chosen in place of something slower that can.
    pub fn instance(mut options: wgpu::InstanceDescriptor) -> wgpu::Instance {
        options.backends.remove(wgpu::Backends::GL);
        wgpu::Instance::new(options)
    }

    /// Opens the best adapter, optionally one that can present to `surface`.
    pub fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        }))
        .context("found no GPU with a driver for Vulkan, Metal or DirectX 12")?;

        let info = adapter.get_info();
        let missing = REQUIRED - adapter.features();
        anyhow::ensure!(missing.is_empty(), "{} lacks required features: {missing:?}", info.name);

        // Ask for everything the adapter offers: the tree and list buffers for multi-million
        // particle runs exceed the portable 128 MiB storage-binding default.
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ferrofall"),
            required_features: REQUIRED | (adapter.features() & OPTIONAL),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .context("failed to open GPU device")?;

        Ok(Self { instance, adapter, device, queue, info })
    }

    /// Opens a device without any window, for tests, benchmarks and offline rendering.
    pub fn headless() -> Result<Self> {
        let options = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        Self::new(Self::instance(options), None)
    }

    pub fn has_timestamps(&self) -> bool {
        self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
    }

    /// GPU-only storage buffer.
    pub fn storage(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn uniform(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// Blocks until all submitted work has finished.
    pub fn wait(&self) {
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU device lost");
    }

    /// Synchronously copies a buffer back to the CPU. For tests and tools, never per-frame.
    pub fn read_back<T: Pod>(&self, src: &wgpu::Buffer, count: usize) -> Vec<T> {
        let size = (count * size_of::<T>()) as u64;
        let staging = self.staging("read_back", size);
        let mut enc = self.encoder("read_back");
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        self.wait();
        let view = staging.slice(..).get_mapped_range().expect("buffer is mapped");
        bytemuck::pod_collect_to_vec(&view)
    }

    pub fn staging(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Compiles WGSL without injected bounds checks or loop guards.
    ///
    /// Sound only because every shader ships with this crate: indices derive from particle
    /// counts and tree topology fixed at buffer-allocation time, and all loops terminate.
    pub fn shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        let desc = wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        };
        if cfg!(debug_assertions) {
            self.device.create_shader_module(desc)
        } else {
            // SAFETY: see above; debug builds keep the checks on.
            unsafe {
                self.device
                    .create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked())
            }
        }
    }
}

/// How a kernel binds each buffer, in binding order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bind {
    Uniform,
    Read,
    Write,
}

/// A compute pipeline with one bind group and a 16-byte immediate block.
pub struct Kernel {
    label: &'static str,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub const IMMEDIATE_BYTES: u32 = 16;

impl Kernel {
    pub fn new(
        gpu: &Gpu,
        label: &'static str,
        module: &wgpu::ShaderModule,
        entry: &str,
        binds: &[Bind],
    ) -> Self {
        let entries: Vec<_> = binds
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match b {
                        Bind::Uniform => wgpu::BufferBindingType::Uniform,
                        Bind::Read => wgpu::BufferBindingType::Storage { read_only: true },
                        Bind::Write => wgpu::BufferBindingType::Storage { read_only: false },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
        let pipeline_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: IMMEDIATE_BYTES,
        });
        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        Self { label, pipeline, layout }
    }

    pub fn bind(&self, gpu: &Gpu, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.label),
            layout: &self.layout,
            entries: &entries,
        })
    }

    pub fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bind: &wgpu::BindGroup,
        immediates: [u32; 4],
        groups: u32,
    ) {
        if groups == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.set_immediates(0, bytemuck::cast_slice(&immediates));
        pass.dispatch_workgroups(groups, 1, 1);
    }
}

const IDLE: u8 = 0;
const WAITING: u8 = 1;
const READY: u8 = 2;

/// A staging buffer that travels back to the CPU without blocking.
pub struct Readback {
    pub staging: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

impl Readback {
    pub fn new(gpu: &Gpu, label: &str, size: u64) -> Self {
        Self { staging: gpu.staging(label, size), state: Arc::new(AtomicU8::new(IDLE)) }
    }

    /// Requests the contents once the submitted work that fills them is done. No-op while a
    /// request is outstanding.
    pub fn request(&self) {
        if self.state.compare_exchange(IDLE, WAITING, Ordering::AcqRel, Ordering::Acquire).is_err()
        {
            return;
        }
        let state = self.state.clone();
        self.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            state.store(if r.is_ok() { READY } else { IDLE }, Ordering::Release);
        });
    }

    /// Returns the contents if they have arrived, and makes the buffer available again.
    pub fn take(&self) -> Option<Vec<f32>> {
        if self.state.load(Ordering::Acquire) != READY {
            return None;
        }
        let data = {
            let view = self.staging.slice(..).get_mapped_range().ok()?;
            bytemuck::pod_collect_to_vec(&view)
        };
        self.staging.unmap();
        self.state.store(IDLE, Ordering::Release);
        Some(data)
    }
}

const MAX_PASSES: u32 = 256;
const RING: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Free,
    Pending,
    Ready,
}

struct Slot {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    staging: wgpu::Buffer,
    labels: Vec<(&'static str, u32)>,
    state: Arc<Mutex<SlotState>>,
}

/// GPU duration of one pass.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub label: &'static str,
    pub ms: f64,
    /// How much work the pass did, in whatever unit its caller chose.
    pub work: u32,
}

/// Collects GPU durations per pass without ever stalling the pipeline.
///
/// Each submission claims a slot from a small ring; results surface a few frames later through
/// [`Profiler::collect`]. When every slot is still in flight, passes simply go untimed.
pub struct Profiler {
    slots: Vec<Slot>,
    current: Option<usize>,
    in_flight: VecDeque<usize>,
    period_ns: f64,
}

impl Profiler {
    pub fn new(gpu: &Gpu) -> Self {
        let slots = if gpu.has_timestamps() {
            (0..RING)
                .map(|_| Slot {
                    query_set: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("profiler"),
                        ty: wgpu::QueryType::Timestamp,
                        count: MAX_PASSES * 2,
                    }),
                    resolve: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("profiler resolve"),
                        size: u64::from(MAX_PASSES) * 16,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    staging: gpu.staging("profiler staging", u64::from(MAX_PASSES) * 16),
                    labels: Vec::new(),
                    state: Arc::new(Mutex::new(SlotState::Free)),
                })
                .collect()
        } else {
            Vec::new()
        };
        let period_ns = f64::from(gpu.queue.get_timestamp_period());
        Self { slots, current: None, in_flight: VecDeque::new(), period_ns }
    }

    /// A profiler that times nothing.
    pub fn disabled() -> Self {
        Self { slots: Vec::new(), current: None, in_flight: VecDeque::new(), period_ns: 0.0 }
    }

    /// Claims a slot for the submission about to be recorded.
    pub fn begin(&mut self) {
        self.current = self.slots.iter().position(|s| *s.state.lock().unwrap() == SlotState::Free);
        if let Some(i) = self.current {
            self.slots[i].labels.clear();
        }
    }

    fn claim(&mut self, label: &'static str, work: u32) -> Option<(&wgpu::QuerySet, u32)> {
        let slot = &mut self.slots[self.current?];
        let k = slot.labels.len() as u32;
        if k == MAX_PASSES {
            return None;
        }
        slot.labels.push((label, work));
        Some((&slot.query_set, k * 2))
    }

    pub fn compute_pass<'e>(
        &mut self,
        enc: &'e mut wgpu::CommandEncoder,
        label: &'static str,
        work: u32,
    ) -> wgpu::ComputePass<'e> {
        let ts = self.claim(label, work).map(|(query_set, i)| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        });
        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: ts,
        })
    }

    pub fn render_timestamps(
        &mut self,
        label: &'static str,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.claim(label, 1).map(|(query_set, i)| wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        })
    }

    /// Records the copy of this submission's timestamps. Call last, before `finish()`.
    pub fn resolve(&mut self, enc: &mut wgpu::CommandEncoder) {
        let Some(i) = self.current else { return };
        let slot = &self.slots[i];
        let n = slot.labels.len() as u32 * 2;
        if n == 0 {
            self.current = None;
            return;
        }
        enc.resolve_query_set(&slot.query_set, 0..n, &slot.resolve, 0);
        enc.copy_buffer_to_buffer(&slot.resolve, 0, &slot.staging, 0, u64::from(n) * 8);
    }

    /// Starts the asynchronous readback. Call right after `queue.submit`.
    pub fn submitted(&mut self) {
        let Some(i) = self.current.take() else { return };
        let slot = &self.slots[i];
        *slot.state.lock().unwrap() = SlotState::Pending;
        let state = slot.state.clone();
        slot.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            *state.lock().unwrap() = if r.is_ok() { SlotState::Ready } else { SlotState::Free };
        });
        self.in_flight.push_back(i);
    }

    /// Returns every pass whose timing has arrived, one inner vector per submission, in order.
    pub fn collect(&mut self) -> Vec<Vec<Timing>> {
        let mut out = Vec::new();
        while let Some(&i) = self.in_flight.front() {
            let slot = &self.slots[i];
            if *slot.state.lock().unwrap() == SlotState::Pending {
                break;
            }
            self.in_flight.pop_front();
            if let Ok(view) = slot.staging.slice(..).get_mapped_range() {
                let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&view);
                out.push(
                    slot.labels
                        .iter()
                        .zip(ticks.as_chunks::<2>().0)
                        .map(|(&(label, work), t)| Timing {
                            label,
                            ms: t[1].saturating_sub(t[0]) as f64 * self.period_ns * 1e-6,
                            work,
                        })
                        .collect(),
                );
            }
            slot.staging.unmap();
            *slot.state.lock().unwrap() = SlotState::Free;
        }
        out
    }
}
