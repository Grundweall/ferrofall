//! HDR rendering: bodies are splatted into a resolution pyramid (see `project.wgsl`), whose
//! levels are then added up, bloomed, metered and stretched for the display (`image.wgsl`).

use anyhow::Context;
use bytemuck::{Pod, Zeroable};

use crate::bodies::Bindings;
use crate::camera::Camera;
use crate::gpu::{Bind, Gpu, Kernel, Profiler};
use crate::scenario::{Coloring, Glow, Setup, TAG_SPACING_SHIFT};
use crate::sim::Simulation;

/// Resolution levels for splats, each half the size of the one before.
const LEVELS: usize = 7;
const GLOW_LEVELS: usize = 7;
/// Space between levels in the atlas; splats reach at most 6.4 pixels beyond their centre.
const GUARD: u32 = 8;
/// Far-apart stretches of the Hilbert curve that are drawn in turn.
const STREAMS: u32 = 64;
/// The number of bodies must be a multiple of this.
pub const BODIES_MULTIPLE: u32 = 512;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Format for adding up splats. Thousands of them overlap in the core of a galaxy, each so faint
/// next to the sum that half precision rounds it away.
fn sum_format(gpu: &Gpu) -> wgpu::TextureFormat {
    let needed = wgpu::Features::FLOAT32_BLENDABLE | wgpu::Features::FLOAT32_FILTERABLE;
    if gpu.device.features().contains(needed) { wgpu::TextureFormat::Rgba32Float } else { HDR }
}

/// What the user can adjust about the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub coloring: Coloring,
    /// Relative to the metered exposure, in stops.
    pub exposure: f32,
    /// Softening of the asinh stretch; higher values lift faint structure.
    pub contrast: f32,
    /// Fraction of the light scattered into a halo around bright spots.
    pub bloom: f32,
    pub saturation: f32,
    /// Splat radius in units of the distance between neighbouring bodies.
    pub smoothing: f32,
    /// In density colouring, weights bodies by local density to this power on top of their mass.
    pub emphasis: f32,
    /// Brightness of dark matter relative to the same mass in stars. Zero hides it.
    pub dark: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            coloring: Coloring::Stars,
            exposure: 0.0,
            contrast: 6.0,
            bloom: 0.12,
            saturation: 1.15,
            smoothing: 1.6,
            emphasis: 0.6,
            dark: 0.0,
        }
    }
}

/// Parameters of a single picture.
#[derive(Clone, Copy, Debug)]
pub struct Shot {
    pub size: [u32; 2],
    /// See [`Simulation::view_drift`].
    pub drift: f32,
    /// Seconds since the last frame; paces how the exposure adapts.
    pub dt: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    clip: [[f32; 4]; 4],
    size: [f32; 2],
    atlas: [f32; 2],
    focal: f32,
    drift: f32,
    smoothing: f32,
    gain: f32,
    dark: f32,
    speed: f32,
    density: [f32; 2],
    coloring: u32,
    count: u32,
    emphasis: f32,
    light: f32,
    levels: [[f32; 4]; LEVELS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LookUniform {
    exposure: f32,
    contrast: f32,
    bloom: f32,
    encode: u32,
    size: [f32; 2],
    saturation: f32,
    time: f32,
}

/// Everything that depends on the image size.
struct Targets {
    size: [u32; 2],
    atlas_size: [u32; 2],
    atlas: wgpu::TextureView,
    origins: [[f32; 4]; LEVELS],
    /// `coarse[k]` sums atlas levels `k + 1` and up at the resolution of level `k + 1`.
    coarse: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    /// `(target, source for the way down, source for adding onto the next finer level)`
    glow: Vec<(wgpu::TextureView, wgpu::BindGroup, wgpu::BindGroup)>,
    display: wgpu::BindGroup,
    meter: wgpu::BindGroup,
}

/// What depends on the simulation on display.
struct Scene {
    project: Bindings,
    /// Arguments of the indirect draw call, followed by a few numbers for the vertex shader.
    draw: wgpu::Buffer,
    splats: wgpu::BindGroup,
    gain: f32,
    glow: Option<Glow>,
    density: [f32; 2],
    dimmest: f32,
}

impl Scene {
    fn new(
        gpu: &Gpu,
        project: &Kernel,
        splat_layout: &wgpu::BindGroupLayout,
        view: &wgpu::Buffer,
        sim: &Simulation,
        setup: &Setup,
    ) -> Self {
        let bodies = &sim.bodies;
        assert!(
            bodies.n.is_multiple_of(BODIES_MULTIPLE),
            "draw multiples of {BODIES_MULTIPLE} bodies"
        );
        let splats = gpu.storage("splats", u64::from(bodies.n) * 16);
        let draw = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat draw"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            project: bodies
                .bind(gpu, project, |e| [view, bodies.pos(e), bodies.vel(e), &splats, &draw]),
            splats: gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("splats"),
                layout: splat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: splats.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: draw.as_entire_binding() },
                ],
            }),
            draw,
            // Keeps brightness of order one, comfortably inside the half-float range.
            gain: setup.camera.0 * setup.camera.0 / setup.mass as f32,
            glow: setup.glow,
            density: [setup.density_range.0, setup.density_range.1],
            dimmest: setup.dimmest,
        }
    }
}

pub struct Renderer {
    encode: bool,
    splat_layout: wgpu::BindGroupLayout,
    filter_layout: wgpu::BindGroupLayout,
    display_layout: wgpu::BindGroupLayout,
    meter_layout: wgpu::BindGroupLayout,
    project: Kernel,
    finish: Kernel,
    splat: wgpu::RenderPipeline,
    combine: wgpu::RenderPipeline,
    combine_last: wgpu::RenderPipeline,
    glow_first: wgpu::RenderPipeline,
    glow_down: wgpu::RenderPipeline,
    glow_up: wgpu::RenderPipeline,
    display: wgpu::RenderPipeline,
    meter: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    view: wgpu::Buffer,
    look: wgpu::Buffer,
    meter_state: wgpu::Buffer,
    scene: Scene,
    targets: Option<Targets>,
    frame: u32,
}

const ADD: wgpu::BlendState = {
    let sum = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    wgpu::BlendState { color: sum, alpha: sum }
};

fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    let ty = wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

fn texture_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    let ty = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

impl Renderer {
    /// `output` is the format of the views passed to [`Self::develop`].
    pub fn new(gpu: &Gpu, output: wgpu::TextureFormat, sim: &Simulation, setup: &Setup) -> Self {
        use wgpu::BufferBindingType::Uniform;
        use wgpu::ShaderStages as At;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            let label = Some(label);
            let desc = wgpu::BindGroupLayoutDescriptor { label, entries };
            gpu.device.create_bind_group_layout(&desc)
        };
        let splat_layout = layout(
            "splats",
            &[buffer_entry(0, At::VERTEX, read), buffer_entry(1, At::VERTEX, read)],
        );
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: At::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let (a, b) = (texture_entry(1, At::FRAGMENT), texture_entry(2, At::FRAGMENT));
        let filter_layout = layout("image filter", &[sampler_entry, a, b]);
        let display_layout = layout(
            "display",
            &[
                sampler_entry,
                a,
                b,
                buffer_entry(3, At::FRAGMENT, Uniform),
                buffer_entry(4, At::FRAGMENT, read),
                texture_entry(5, At::FRAGMENT),
            ],
        );
        let meter_layout = layout(
            "light meter",
            &[texture_entry(0, At::COMPUTE), buffer_entry(1, At::COMPUTE, write)],
        );

        let header = format!(
            "const LEVELS = {LEVELS}u;\nconst GLOW_LEVELS = {GLOW_LEVELS}u;\n\
             const STREAMS = {STREAMS}u;\n\
             const TAG_SPACING_SHIFT = {TAG_SPACING_SHIFT}u;\n"
        );
        let module = |label, source: &str| gpu.shader(label, &[&header, source].concat());
        let project_module = module("project", include_str!("../shaders/project.wgsl"));
        let splat_module = module("splat", include_str!("../shaders/splat.wgsl"));
        let image_module = module("image", include_str!("../shaders/image.wgsl"));
        let meter_module = module("meter", include_str!("../shaders/meter.wgsl"));

        let pipeline_layout = |layout: &wgpu::BindGroupLayout| {
            gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(layout)],
                immediate_size: 16,
            })
        };
        let render = |module, vertex, fragment, layout, format, blend| {
            gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(&pipeline_layout(layout)),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let filter =
            |entry, blend| render(&image_module, "cover", entry, &filter_layout, HDR, blend);

        let device = &gpu.device;
        let sums = sum_format(gpu);
        let view = gpu.uniform("view", size_of::<ViewUniform>() as u64);
        let binds = [Bind::Uniform, Bind::Read, Bind::Read, Bind::Write, Bind::Write];
        let project = Kernel::new(gpu, "project", &project_module, "project", &binds);
        Self {
            encode: !output.is_srgb(),
            splat: render(&splat_module, "place", "shade", &splat_layout, sums, Some(ADD)),
            finish: Kernel::new(gpu, "finish", &project_module, "finish", &binds),
            combine: filter("combine", None),
            combine_last: filter("combine_last", None),
            glow_first: filter("glow_first", None),
            glow_down: filter("glow_down", None),
            glow_up: filter("glow_up", Some(ADD)),
            display: render(&image_module, "cover", "display", &display_layout, output, None),
            meter: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("light meter"),
                layout: Some(&pipeline_layout(&meter_layout)),
                module: &meter_module,
                entry_point: Some("measure"),
                compilation_options: Default::default(),
                cache: None,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("linear clamp"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            look: gpu.uniform("look", size_of::<LookUniform>() as u64),
            meter_state: gpu.storage("light meter", 8),
            scene: Scene::new(gpu, &project, &splat_layout, &view, sim, setup),
            project,
            view,
            targets: None,
            frame: 0,
            splat_layout,
            filter_layout,
            display_layout,
            meter_layout,
        }
    }

    /// Switches to another simulation and restarts the light meter.
    pub fn set_scene(&mut self, gpu: &Gpu, sim: &Simulation, setup: &Setup) {
        self.scene = Scene::new(gpu, &self.project, &self.splat_layout, &self.view, sim, setup);
        gpu.queue.write_buffer(&self.meter_state, 0, &[0; 8]);
    }

    fn resize(&mut self, gpu: &Gpu, size: [u32; 2]) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let level_size = |k: usize| size.map(|s| s.div_ceil(1 << k).max(1));

        // Full resolution on the left, all others stacked in a column to its right.
        let mut origins = [[0.0; 4]; LEVELS];
        origins[0] = [GUARD as f32, GUARD as f32, 0.0, 0.0];
        let column = size[0] + 3 * GUARD;
        let mut y = GUARD;
        for (k, origin) in origins.iter_mut().enumerate().skip(1) {
            *origin = [column as f32, y as f32, 0.0, 0.0];
            y += level_size(k)[1] + 2 * GUARD;
        }
        let atlas_size = [column + level_size(1)[0] + GUARD, y.max(size[1] + 2 * GUARD)];

        let texture = |label, [width, height]: [u32; 2], format| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let filter_bind = |a: &wgpu::TextureView, b: &wgpu::TextureView| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("image filter"),
                layout: &self.filter_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(a),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(b),
                    },
                ],
            })
        };

        let atlas = texture("splat atlas", atlas_size, sum_format(gpu));
        let coarse_views: Vec<_> =
            (1..LEVELS).map(|k| texture("coarse levels", level_size(k), HDR)).collect();
        let coarse = (0..LEVELS - 1)
            .map(|k| {
                let below = coarse_views.get(k + 1).unwrap_or(&atlas);
                (coarse_views[k].clone(), filter_bind(&atlas, below))
            })
            .collect();
        let glow_views: Vec<_> =
            (1..=GLOW_LEVELS).map(|k| texture("glow", level_size(k), HDR)).collect();
        let glow = (0..GLOW_LEVELS)
            .map(|k| {
                let down = match k {
                    0 => filter_bind(&atlas, &coarse_views[0]),
                    _ => filter_bind(&glow_views[k - 1], &glow_views[k - 1]),
                };
                (glow_views[k].clone(), down, filter_bind(&glow_views[k], &glow_views[k]))
            })
            .collect();
        let display = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("display"),
            layout: &self.display_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&coarse_views[0]),
                },
                wgpu::BindGroupEntry { binding: 3, resource: self.look.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.meter_state.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&glow_views[0]),
                },
            ],
        });
        // An eighth of the resolution is plenty for metering.
        let meter = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light meter"),
            layout: &self.meter_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&glow_views[2]),
                },
                wgpu::BindGroupEntry { binding: 1, resource: self.meter_state.as_entire_binding() },
            ],
        });
        self.targets =
            Some(Targets { size, atlas_size, atlas, origins, coarse, glow, display, meter });
    }

    /// Draws the bodies into the high-dynamic-range buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        prof: &mut Profiler,
        sim: &Simulation,
        camera: &Camera,
        look: &Look,
        shot: &Shot,
    ) {
        let &Shot { size, drift, dt } = shot;
        self.resize(gpu, size);
        let t = self.targets.as_ref().expect("resize creates the targets");
        self.frame = self.frame.wrapping_add(1);

        let [w, h] = size.map(|s| s as f32);
        let measured = sim.monitor.history.last().map_or(1.0, |d| d.rms_speed as f32);
        let speed = self.scene.glow.map_or(measured, |g| g.speed);
        let view = ViewUniform {
            clip: camera.matrix(w / h).to_cols_array_2d(),
            size: [w, h],
            atlas: t.atlas_size.map(|s| s as f32),
            focal: camera.focal(h),
            drift,
            smoothing: look.smoothing,
            gain: self.scene.gain,
            dark: look.dark,
            speed: 0.4 / speed.max(1e-12),
            density: self.scene.density,
            coloring: look.coloring as u32,
            count: sim.n(),
            emphasis: look.emphasis,
            light: self.scene.glow.map_or(0.0, |g| g.light),
            levels: t.origins,
        };
        gpu.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        let uniform = LookUniform {
            exposure: look.exposure.exp2(),
            contrast: look.contrast,
            bloom: look.bloom,
            encode: self.encode.into(),
            size: [w, h],
            saturation: look.saturation,
            time: (self.frame % 64) as f32,
        };
        gpu.queue.write_buffer(&self.look, 0, bytemuck::bytes_of(&uniform));

        let scene = &self.scene;
        enc.clear_buffer(&scene.draw, 0, None);
        {
            let mut pass = prof.compute_pass(enc, "splats", 1);
            let bind = &scene.project[sim.epoch()];
            self.project.dispatch(&mut pass, bind, [0; 4], sim.n() / 512);
            self.finish.dispatch(&mut pass, bind, [0; 4], 1);
        }
        {
            let mut pass = begin(enc, prof, "splats", &t.atlas, true);
            pass.set_pipeline(&self.splat);
            pass.set_bind_group(0, &scene.splats, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(&t.atlas_size.map(|s| s as f32)));
            pass.set_immediates(8, &[0; 8]);
            pass.draw_indirect(&scene.draw, 0);
        }
        for k in (0..LEVELS - 1).rev() {
            let (target, bind) = &t.coarse[k];
            let pipeline = if k == LEVELS - 2 { &self.combine_last } else { &self.combine };
            fill(enc, prof, target, true, pipeline, bind, t.origins[k + 1]);
        }
        for (k, (target, down, _)) in t.glow.iter().enumerate() {
            let pipeline = if k == 0 { &self.glow_first } else { &self.glow_down };
            fill(enc, prof, target, true, pipeline, down, t.origins[0]);
        }
        {
            let mut pass = prof.compute_pass(enc, "post", 1);
            pass.set_pipeline(&self.meter);
            pass.set_bind_group(0, &t.meter, &[]);
            let follow = 1.0 - (-2.5 * dt).exp();
            pass.set_immediates(0, bytemuck::cast_slice(&[follow, self.scene.dimmest, 0.0, 0.0]));
            pass.dispatch_workgroups(1, 1, 1);
        }
        for k in (0..GLOW_LEVELS - 1).rev() {
            fill(enc, prof, &t.glow[k].0, false, &self.glow_up, &t.glow[k + 1].2, [0.0; 4]);
        }
    }

    /// Size of the latest drawing.
    pub fn size(&self) -> Option<[u32; 2]> {
        self.targets.as_ref().map(|t| t.size)
    }

    /// Develops the latest drawing for the display. Cheap, and may be repeated.
    pub fn develop(
        &self,
        enc: &mut wgpu::CommandEncoder,
        prof: &mut Profiler,
        output: &wgpu::TextureView,
    ) {
        let t = self.targets.as_ref().expect("there is a drawing");
        fill(enc, prof, output, true, &self.display, &t.display, t.origins[0]);
    }
}

fn begin<'e>(
    enc: &'e mut wgpu::CommandEncoder,
    prof: &mut Profiler,
    label: &'static str,
    target: &wgpu::TextureView,
    clear: bool,
) -> wgpu::RenderPass<'e> {
    let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load };
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: prof.render_timestamps(label),
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Covers `target` with one full-screen pass.
fn fill(
    enc: &mut wgpu::CommandEncoder,
    prof: &mut Profiler,
    target: &wgpu::TextureView,
    clear: bool,
    pipeline: &wgpu::RenderPipeline,
    bind: &wgpu::BindGroup,
    immediates: [f32; 4],
) {
    let mut pass = begin(enc, prof, "post", target, clear);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.set_immediates(0, bytemuck::cast_slice(&immediates));
    pass.draw(0..3, 0..1);
}

/// Copies a finished picture to the CPU.
pub struct Capture {
    size: [u32; 2],
    staging: wgpu::Buffer,
    stride: u32,
    /// Blue comes first in memory.
    bgr: bool,
}

impl Capture {
    /// For textures of `size` in an 8-bit RGBA or BGRA `format`.
    pub fn new(gpu: &Gpu, size: [u32; 2], format: wgpu::TextureFormat) -> Self {
        let stride = (size[0] * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = u64::from(stride) * u64::from(size[1]);
        let bgr = format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm;
        Self { size, staging: gpu.staging("capture", bytes), stride, bgr }
    }

    /// Records the copy; submit, then call [`Self::read`].
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.stride),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
    }

    /// Blocks until the copy is done and returns tightly packed RGB rows.
    pub fn read(&self, gpu: &Gpu) -> Picture {
        self.staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        gpu.wait();
        // One bulk copy first: reading mapped memory pixel by pixel can be very slow.
        let raw = self.staging.slice(..).get_mapped_range().expect("buffer is mapped").to_vec();
        self.staging.unmap();
        let [width, height] = self.size.map(|s| s as usize);
        let order = if self.bgr { [2, 1, 0] } else { [0, 1, 2] };
        let mut rgb = vec![0; width * height * 3];
        let rows = raw.chunks_exact(self.stride as usize).zip(rgb.chunks_exact_mut(width * 3));
        for (from, to) in rows {
            for (p, q) in from.as_chunks::<4>().0.iter().zip(to.as_chunks_mut::<3>().0) {
                *q = order.map(|k| p[k]);
            }
        }
        Picture { size: self.size, rgb }
    }
}

/// An 8-bit sRGB image on the CPU.
pub struct Picture {
    pub size: [u32; 2],
    /// Tightly packed rows, top to bottom.
    pub rgb: Vec<u8>,
}

impl Picture {
    pub fn save_png(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let file = std::fs::File::create(path)
            .with_context(|| format!("cannot write {}", path.display()))?;
        let mut encoder =
            png::Encoder::new(std::io::BufWriter::new(file), self.size[0], self.size[1]);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.write_header()?.write_image_data(&self.rgb)?;
        Ok(())
    }
}

/// A render target in memory rather than on screen.
pub struct Offscreen {
    pub view: wgpu::TextureView,
    texture: wgpu::Texture,
    capture: Capture,
}

impl Offscreen {
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    pub fn new(gpu: &Gpu, size: [u32; 2]) -> Self {
        let [width, height] = size;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self { view, texture, capture: Capture::new(gpu, size, Self::FORMAT) }
    }

    /// Records the copy to the CPU; submit, then call [`Self::read`].
    pub fn encode_copy(&self, enc: &mut wgpu::CommandEncoder) {
        self.capture.encode(enc, &self.texture);
    }

    pub fn read(&self, gpu: &Gpu) -> Picture {
        self.capture.read(gpu)
    }
}
