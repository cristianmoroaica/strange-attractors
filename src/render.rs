//! The GPU side. One render pass straight into the output: the ground, the annotations, the sheets (which write
//! depth, and colour only in the looks that want it), then lines and dots blended over them. Knows nothing about windows: it draws into whatever view it is given.

use crate::config::Dots;
use crate::text::{Annot, TextVertex};
use crate::world::World;
use bytemuck::{Pod, Zeroable};

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
/// the veil: view depth and strength of the nearest sheet, at a quarter of the scene's size so it can be read smoothly
const VEIL: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const MAX_TEXT_VERTS: usize = 6 * 4096;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    fog: [f32; 4],
    acc: [f32; 4],
    ids: [u32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    st: [f32; 4],
    st2: [f32; 4],
    st3: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pass {
    v: [f32; 4],
    bg0: [f32; 4],
    bg1: [f32; 4],
    ex: [f32; 4],
    lg: [f32; 4],
    lt: [f32; 4],
    g0: [f32; 4],
    g1: [f32; 4],
    q: [f32; 4],
}

/// What the dots of a soft look read to know how much of them a nearer sheet covers, and the bind group that hands
/// it to them.
struct Veil {
    view: wgpu::TextureView,
    depth: wgpu::TextureView,
    dot_bind: wgpu::BindGroup,
}

struct Targets {
    veil: Option<Veil>,
    /// the whole-number upscale of a pixelated look (0: none)
    k: u32,
    depth: wgpu::TextureView,
    /// the scene, when it is rendered smaller than the output, and the group that draws it onto the output
    mid: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    w: u32,
    h: u32,
    cache: Option<Cache>,
}

/// GPU timestamps around every draw (see `gpu::profiling`): summed per label until `report`
pub struct Prof {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    labels: Vec<&'static str>,
    period: f64,
    pub sums: Vec<(&'static str, f64)>,
    pub frames: u32,
    /// pipeline statistics per draw, where the device has them: vertex invocations, primitives out of the clipper,
    /// fragment invocations
    stats: Option<(wgpu::QuerySet, wgpu::Buffer, wgpu::Buffer)>,
    stat_labels: Vec<&'static str>,
    pub stat_sums: Vec<(&'static str, [f64; 3])>,
}

const PROF_MAX: u32 = 32;
const STAT_MAX: u32 = 8;

impl Prof {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Prof> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES) {
            return None;
        }
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: PROF_MAX });
        let size = PROF_MAX as u64 * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let stats = device.features().contains(wgpu::Features::PIPELINE_STATISTICS_QUERY).then(|| {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::PipelineStatistics(wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS | wgpu::PipelineStatisticsTypes::CLIPPER_PRIMITIVES_OUT | wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS),
                count: STAT_MAX,
            });
            let size = STAT_MAX as u64 * 24;
            let resolve = device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let read = device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            (qs, resolve, read)
        });
        Some(Prof { qs, resolve, read, labels: Vec::new(), period: queue.get_timestamp_period() as f64, sums: Vec::new(), frames: 0, stats, stat_labels: Vec::new(), stat_sums: Vec::new() })
    }

    /// the index for a timestamp after the draw called `label`
    fn mark(&mut self, label: &'static str) -> u32 {
        self.labels.push(label);
        self.labels.len() as u32 - 1
    }

    /// the index for the statistics of the draw called `label`, if the device keeps them
    fn stat(&mut self, label: &'static str) -> Option<(&wgpu::QuerySet, u32)> {
        let (qs, _, _) = self.stats.as_ref()?;
        self.stat_labels.push(label);
        Some((qs, self.stat_labels.len() as u32 - 1))
    }

    /// after the frame's work has finished on the GPU: read the timestamps back and add them up
    pub fn collect(&mut self, device: &wgpu::Device) {
        if let (Some((_, _, read)), false) = (&self.stats, self.stat_labels.is_empty()) {
            let n = self.stat_labels.len();
            read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            let v: Vec<u64> = bytemuck::cast_slice(&read.slice(..).get_mapped_range().expect("mapped")[..n * 24]).to_vec();
            read.unmap();
            for i in 0..n {
                let x = [v[i * 3] as f64, v[i * 3 + 1] as f64, v[i * 3 + 2] as f64];
                match self.stat_sums.iter_mut().find(|s| s.0 == self.stat_labels[i]) {
                    Some(s) => (0..3).for_each(|k| s.1[k] += x[k]),
                    None => self.stat_sums.push((self.stat_labels[i], x)),
                }
            }
        }
        let n = self.labels.len();
        if n < 2 {
            return;
        }
        self.read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let t: Vec<u64> = bytemuck::cast_slice(&self.read.slice(..).get_mapped_range().expect("mapped")[..n * 8]).to_vec();
        self.read.unmap();
        for i in 1..n {
            let ns = t[i].saturating_sub(t[i - 1]) as f64 * self.period;
            match self.sums.iter_mut().find(|s| s.0 == self.labels[i]) {
                Some(s) => s.1 += ns,
                None => self.sums.push((self.labels[i], ns)),
            }
        }
        self.frames += 1;
    }

    pub fn report(&self) -> String {
        let f = self.frames.max(1) as f64;
        let total: f64 = self.sums.iter().map(|s| s.1).sum();
        let mut out = format!("gpu {:.3} ms:", total / f / 1e6);
        for (l, ns) in &self.sums {
            out += &format!("  {l} {:.3}", ns / f / 1e6);
        }
        for (l, x) in &self.stat_sums {
            out += &format!("\n  {l:>6}: {:.2}M vertex invocations, {:.2}M primitives, {:.2}M fragments", x[0] / f / 1e6, x[1] / f / 1e6, x[2] / f / 1e6);
        }
        out
    }
}

/// one of the strand passes: its own copy of the frame uniforms (each pass has its own stride) and its bind group
struct Layer {
    buf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    pipe: wgpu::RenderPipeline,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    scale: f32,
    ring: wgpu::Buffer,
    sheet: Layer,
    /// the same sheet with colour writes off, for looks whose sheet only hides
    sheet_unseen: wgpu::RenderPipeline,
    veil_pipe: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    /// a stand-in for the veil in the passes that do not read one (kept alive for their bind groups)
    _blank: wgpu::TextureView,
    soft: bool,
    paper: (wgpu::TextureView, wgpu::Sampler),
    flow: Layer,
    cross: Layer,
    dot: Layer,
    /// dots drawn as one list rather than one instance each (see vs_dot)
    dot_list: bool,
    mote: Layer,
    pp_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    nearest: wgpu::Sampler,
    /// the look draws into a coarse picture of about this many lines, scaled up by a whole number (0: no)
    pixel: u32,
    chunk: u32,
    pass_buf: wgpu::Buffer,
    ground: wgpu::RenderPipeline,
    ground_bind: wgpu::BindGroup,
    blit: wgpu::RenderPipeline,
    text: wgpu::RenderPipeline,
    text_bind: Option<wgpu::BindGroup>,
    text_buf: wgpu::Buffer,
    text_count: u32,
    /// how many of those are the margins' text (laid out a few times a second); the trackers follow, every frame
    text_static: u32,
    text_tick: i64,
    annot: Option<Annot>,
    /// the logo's aspect ratio (w/h), 0 without a logo
    logo_aspect: f32,
    t: Targets,
    out: (u32, u32),
    n: usize,
    len: usize,
    m: usize,
    seen_steps: u64,
    seen_epoch: u32,
    /// GPU timings and counts per draw, with `ATTRACTOR_PROF`
    pub prof: Option<Prof>,
    cache_pipe: wgpu::RenderPipeline,
    cache_pipes: CachePipes,
    /// the older part of the strands is drawn again at least every this many frames (`ATTRACTOR_CACHE`; 0: no cache)
    cache_every: u32,
    cached: Option<Cached>,
    /// out-of-focus points may drift further before the cache is drawn again (`ATTRACTOR_DRIFT_BLUR=0`: no)
    drift_blur: bool,
    frame_no: u64,
    /// how many frames drew the cache again
    pub cache_draws: u64,
}

// The cache's picture is in the scene's own format: the looks are drawn into 8-bit sRGB, where a blurred line's faint
// fragments round away as they land, and their look depends on that. A half-float cache kept every one of them and drew
// heavily blurred strands (a large `dof`) as bright ridges, up to 75/255 off; in the scene's format they match.

/// the sheet (depth only), flow and dot pipelines again, drawing into the cache
struct CachePipes {
    sheet: wgpu::RenderPipeline,
    flow: wgpu::RenderPipeline,
    dot: wgpu::RenderPipeline,
}

/// the older part of the strands, drawn on its own
struct Cache {
    view: wgpu::TextureView,
    depth: wgpu::TextureView,
    group: wgpu::BindGroup,
}

/// what the cache holds: the points from ring age `j0` on, as they were `steps` steps in
#[derive(Clone, Copy)]
struct Cached {
    steps: u64,
    epoch: u32,
    j0: u32,
    frame: u64,
    /// the camera it was drawn with
    vp: glam::Mat4,
}

/// The cache holds the strands from this ring age on. Younger points change under the eye: the dots swell in over
/// their first 40 steps and the lines over their first 8, so those are drawn every frame.
const CACHE_FROM: u32 = 48;
/// The cache is drawn again once the camera has carried any of its points this far (px) from where it drew them, or,
/// for a point out of focus, this far for every pixel of its blur on top (a blur hides a move smaller than itself).
const CACHE_DRIFT: f32 = 0.5;

/// How far the camera's move from `a` to `b` carries the older points on the screen, at most (over a sample), in
/// units of each point's allowance: `blur(view depth)` px of blur (as the lines draw it) widen it by as much again.
fn drift(world: &World, a: &glam::Mat4, b: &glam::Mat4, (w, h): (f32, f32), blur: impl Fn(f32) -> f32) -> f32 {
    let tr = &world.trails;
    let (n, len) = (tr.n, tr.len);
    let mut worst = 0.0f32;
    for t in (0..n).step_by((n / 24).max(1)) {
        for j in (CACHE_FROM as usize..len).step_by((len / 12).max(1)) {
            let p = tr.ring[((tr.head + len - j) % len) * n + t];
            if p[3] == 0.0 {
                continue;
            }
            let q = glam::Vec4::new(p[0], p[1], p[2], 1.0);
            let (u, v) = (*a * q, *b * q);
            if u.w < 0.05 || v.w < 0.05 {
                continue;
            }
            let (dx, dy) = ((u.x / u.w - v.x / v.w) * 0.5 * w, (u.y / u.w - v.y / v.w) * 0.5 * h);
            // (clip w is the view depth)
            worst = worst.max(dx.hypot(dy) / (CACHE_DRIFT * (1.0 + blur(v.w))));
        }
    }
    worst
}

/// the size the scene is drawn at, and the whole number it is scaled up by afterwards (0: by filtering, or not at all)
fn scene_size(out: (u32, u32), scale: f32, pixel: u32) -> ((u32, u32), u32) {
    if pixel > 0 {
        let k = ((out.1 as f32 / pixel as f32).round() as u32).max(1);
        return ((out.0.div_ceil(k), out.1.div_ceil(k)), k);
    }
    if scale >= 0.999 { (out, 0) } else { ((((out.0 as f32 * scale) as u32).max(1), ((out.1 as f32 * scale) as u32).max(1)), 0) }
}

fn tex_group(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, view: &wgpu::TextureView, buf: &wgpu::Buffer, paper: &(wgpu::TextureView, wgpu::Sampler)) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&paper.0) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&paper.1) },
        ],
    })
}

fn strand_entries<'a>(buf: &'a wgpu::Buffer, ring: &'a wgpu::Buffer, veil: &'a wgpu::TextureView, sampler: &'a wgpu::Sampler, paper: &'a (wgpu::TextureView, wgpu::Sampler)) -> [wgpu::BindGroupEntry<'a>; 6] {
    [
        wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: ring.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(veil) },
        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&paper.0) },
        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&paper.1) },
    ]
}

/// The paper's tooth, as a 1024-pixel tile: long fibres lying across and a finer felt between them. Value noise on
/// lattices that wrap, so the tile has no seam.
fn bake_paper() -> Vec<u8> {
    const N: usize = 1024;
    let hash = |x: u32, y: u32, s: u32| {
        let mut h = x.wrapping_mul(374761393).wrapping_add(y.wrapping_mul(668265263)).wrapping_add(s.wrapping_mul(2246822519));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
    };
    let noise = |x: f32, y: f32, cx: u32, cy: u32, s: u32| {
        let (fx, fy) = (x * cx as f32 / N as f32, y * cy as f32 / N as f32);
        let (ix, iy) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - ix, fy - iy);
        let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
        let (x0, y0) = (ix as u32 % cx, iy as u32 % cy);
        let (x1, y1) = ((x0 + 1) % cx, (y0 + 1) % cy);
        let (a, b, c, d) = (hash(x0, y0, s), hash(x1, y0, s), hash(x0, y1, s), hash(x1, y1, s));
        (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy
    };
    let mut out = vec![0u8; N * N];
    for y in 0..N {
        for x in 0..N {
            let (fx, fy) = (x as f32, y as f32);
            let h = 0.6 * noise(fx, fy, 174, 410, 1) + 0.4 * noise(fx, fy, 563, 563, 2);
            out[y * N + x] = (h * 255.0) as u8;
        }
    }
    out
}

fn tex2d(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

impl Renderer {
    /// `out` is the target size in pixels, `scale` the fraction of it the scene renders at (1: straight into the target).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, out: (u32, u32), scale: f32, world: &World) -> Self {
        let (n, len, m) = (world.trails.n, world.trails.len, world.trails.m);
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ring"),
            size: (n * len * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = |min: Option<u64>| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: min.and_then(std::num::NonZeroU64::new) };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: uniform(None), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let paper = {
            let t = tex2d(device, 1024, 1024, wgpu::TextureFormat::R8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
            queue.write_texture(t.as_image_copy(), &bake_paper(), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1024), rows_per_image: Some(1024) }, wgpu::Extent3d { width: 1024, height: 1024, depth_or_array_layers: 1 });
            let s = device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                ..Default::default()
            });
            (t.create_view(&wgpu::TextureViewDescriptor::default()), s)
        };
        let blank = tex2d(device, 1, 1, VEIL, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let veil_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let over = wgpu::BlendState { color: wgpu::BlendComponent::OVER, alpha: wgpu::BlendComponent::OVER };
        let depth = |write: bool, compare: wgpu::CompareFunction| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let layer_in = |vs: &str, fs: &str, sheet: bool, unseen: bool, topology: wgpu::PrimitiveTopology, format: wgpu::TextureFormat| {
            let targets = [Some(wgpu::ColorTargetState { format, blend: if unseen { None } else { Some(over) }, write_mask: if unseen { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL } })];
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(vs),
                size: std::mem::size_of::<Frame>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &strand_entries(&buf, &ring, &blank, &veil_sampler, &paper),
            });
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(fs), compilation_options: Default::default(), targets: &targets }),
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil: Some(depth(sheet, wgpu::CompareFunction::LessEqual)),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            Layer { buf, bind, pipe }
        };
        let layer_as = |vs: &str, fs: &str, sheet: bool, unseen: bool, topology: wgpu::PrimitiveTopology| layer_in(vs, fs, sheet, unseen, topology, format);
        let layer = |vs: &str, fs: &str, sheet: bool, unseen: bool| layer_as(vs, fs, sheet, unseen, wgpu::PrimitiveTopology::TriangleStrip);
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let cache_pipes = CachePipes {
            sheet: layer_in("vs_sheet", "fs_sheet", true, true, strip, format).pipe,
            flow: layer_in("vs_flow", "fs_line", false, false, strip, format).pipe,
            dot: if device.adapter_info().vendor == 0x10de { layer_in("vs_dot_list", "fs_dot", false, false, wgpu::PrimitiveTopology::TriangleList, format).pipe } else { layer_in("vs_dot", "fs_dot", false, false, strip, format).pipe },
        };
        let (sheet, flow, cross) = (layer("vs_sheet", "fs_sheet", true, false), layer("vs_flow", "fs_line", false, false), layer("vs_cross", "fs_line", false, false));
        // (see vs_dot)
        let dot_list = device.adapter_info().vendor == 0x10de;
        let dot = if dot_list { layer_as("vs_dot_list", "fs_dot", false, false, wgpu::PrimitiveTopology::TriangleList) } else { layer("vs_dot", "fs_dot", false, false) };
        let sheet_unseen = layer("vs_sheet", "fs_sheet", true, true).pipe;
        let mote = layer("vs_mote", "fs_dot", false, false);
        let veil_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("veil"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_sheet"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_veil"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: VEIL, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: Some(depth(true, wgpu::CompareFunction::LessEqual)),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pp_shader = device.create_shader_module(wgpu::include_wgsl!("pp.wgsl"));
        let pp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: uniform(None), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let pp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&pp_bgl)], immediate_size: 0 });
        let text_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TextVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32x4],
        };
        let pp_make = |vs: &str, fs: &str, blend: Option<wgpu::BlendState>, with_depth: bool, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pp_layout),
                vertex: wgpu::VertexState { module: &pp_shader, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                fragment: Some(wgpu::FragmentState {
                    module: &pp_shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: with_depth.then(|| depth(false, wgpu::CompareFunction::Always)),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let nearest = device.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge, ..Default::default() });
        let ground = pp_make("vs_full", "fs_ground", None, true, &[]);
        let blit = pp_make("vs_full", "fs_blit", None, false, &[]);
        let cache_pipe = pp_make("vs_full", "fs_cache", Some(over), true, &[]);
        let text = pp_make("vs_text", "fs_text", Some(over), true, &[Some(text_layout)]);
        let sampler = &veil_sampler;
        // the logo's mask: a 1x1 transparent texel when there is none, so the ground always binds the same layout
        let (lw, lh, ldata): (u32, u32, &[u8]) = match &world.logo {
            Some(l) => (l.w, l.h, &l.rgba),
            None => (1, 1, &[0, 0, 0, 0]),
        };
        let upload = |w: u32, h: u32, fmt: wgpu::TextureFormat, data: &[u8], bpp: u32| {
            let t = tex2d(device, w, h, fmt, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
            queue.write_texture(
                t.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            t.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let logo_view = upload(lw, lh, wgpu::TextureFormat::Rgba8UnormSrgb, ldata, 4);
        let logo_aspect = world.logo.as_ref().map(|l| l.w as f32 / l.h as f32).unwrap_or(0.0);
        let pass_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pass"),
            size: std::mem::size_of::<Pass>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ground_bind = tex_group(device, &pp_bgl, sampler, &logo_view, &pass_buf, &paper);
        let text_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("text"),
            size: (MAX_TEXT_VERTS * std::mem::size_of::<TextVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut r = Renderer {
            device: device.clone(),
            queue: queue.clone(),
            format,
            scale,
            ring,
            sheet,
            sheet_unseen,
            veil_pipe,
            bgl,
            _blank: blank,
            soft: world.look.soft > 0.0,
            paper,
            flow,
            cross,
            dot,
            dot_list,
            mote,
            pp_bgl,
            sampler: veil_sampler,
            nearest,
            pixel: world.look.pixel,
            chunk: world.look.chunk.max(1),
            pass_buf,
            ground,
            ground_bind,
            blit,
            text,
            text_bind: None,
            text_buf,
            text_count: 0,
            text_static: 0,
            text_tick: -1,
            annot: None,
            logo_aspect,
            t: Targets { veil: None, k: 0, depth: tex2d(device, 1, 1, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()), mid: None, w: 0, h: 0, cache: None },
            cache_pipe,
            cache_pipes,
            cache_every: std::env::var("ATTRACTOR_CACHE").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
            cached: None,
            drift_blur: std::env::var("ATTRACTOR_DRIFT_BLUR").map_or(true, |v| v != "0"),
            frame_no: 0,
            cache_draws: 0,
            out: (0, 0),
            n,
            len,
            m,
            seen_steps: 0,
            seen_epoch: u32::MAX,
            prof: if crate::gpu::profiling() { Prof::new(device, queue) } else { None },
        };
        r.resize(out);
        if world.cfg.annotations || world.cfg.trackers {
            r.build_annot();
        }
        r
    }

    fn build_annot(&mut self) {
        let Some(a) = Annot::new(self.t.h, self.chunk) else { return };
        let t = tex2d(&self.device, a.atlas_w, a.atlas_h, wgpu::TextureFormat::R8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        self.queue.write_texture(
            t.as_image_copy(),
            &a.atlas,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(a.atlas_w), rows_per_image: Some(a.atlas_h) },
            wgpu::Extent3d { width: a.atlas_w, height: a.atlas_h, depth_or_array_layers: 1 },
        );
        let view = t.create_view(&wgpu::TextureViewDescriptor::default());
        self.text_bind = Some(tex_group(&self.device, &self.pp_bgl, if self.chunk > 1 { &self.nearest } else { &self.sampler }, &view, &self.pass_buf, &self.paper));
        self.annot = Some(a);
        self.text_tick = -1;
    }

    pub fn resize(&mut self, out: (u32, u32)) {
        if out.0 == 0 || out.1 == 0 || out == self.out {
            return;
        }
        self.out = out;
        let ((w, h), k) = scene_size(out, self.scale, self.pixel);
        let depth = tex2d(&self.device, w, h, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let mid = ((w, h) != out).then(|| {
            let v = tex2d(&self.device, w, h, self.format, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
            let g = tex_group(&self.device, &self.pp_bgl, &self.sampler, &v, &self.pass_buf, &self.paper);
            (v, g)
        });
        let rebuilt = self.annot.is_some() && self.t.h != h;
        let veil = self.soft.then(|| {
            let (vw, vh) = (w.div_ceil(4), h.div_ceil(4));
            let view = tex2d(&self.device, vw, vh, VEIL, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
            let depth = tex2d(&self.device, vw, vh, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
            let dot_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl, entries: &strand_entries(&self.dot.buf, &self.ring, &view, &self.sampler, &self.paper) });
            Veil { view, depth, dot_bind }
        });
        let cache = (self.cache_every > 0).then(|| {
            let view = tex2d(&self.device, w, h, self.format, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
            let depth = tex2d(&self.device, w, h, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
            let group = tex_group(&self.device, &self.pp_bgl, &self.nearest, &view, &self.pass_buf, &self.paper);
            Cache { view, depth, group }
        });
        self.cached = None;
        self.t = Targets { veil, k, depth, mid, w, h, cache };
        if rebuilt {
            self.build_annot();
        }
    }

    /// copy the points this renderer has not seen yet into the GPU ring
    fn upload(&mut self, world: &World) {
        let tr = &world.trails;
        let new = tr.steps.saturating_sub(self.seen_steps);
        if world.epoch != self.seen_epoch || new as usize >= self.len || tr.steps < self.seen_steps {
            self.queue.write_buffer(&self.ring, 0, bytemuck::cast_slice(&tr.ring));
        } else if new > 0 {
            let count = new as usize;
            let start = (tr.head + 1 + self.len - count) % self.len;
            let first = count.min(self.len - start);
            let row = |slot: usize, k: usize| &tr.ring[slot * self.n..(slot + k) * self.n];
            self.queue.write_buffer(&self.ring, (start * self.n * 16) as u64, bytemuck::cast_slice(row(start, first)));
            if first < count {
                self.queue.write_buffer(&self.ring, 0, bytemuck::cast_slice(row(0, count - first)));
            }
        }
        self.seen_steps = tr.steps;
        self.seen_epoch = world.epoch;
    }

    /// draw the world into `target` (which must be `format` and `out`-sized) and submit
    pub fn draw(&mut self, world: &World, target: &wgpu::TextureView) {
        if let Some(p) = self.prof.as_mut() {
            p.labels.clear();
            p.stat_labels.clear();
        }
        self.upload(world);
        let look = &world.look;
        let (view, proj, dist) = world.camera(self.out.0 as f32 / self.out.1 as f32);
        let (sw, sh) = (self.t.w as f32, self.t.h as f32);
        let px = sh / 1080.0;
        let fogc = [(look.bg_top[0] + look.bg_bot[0]) * 0.5, (look.bg_top[1] + look.bg_bot[1]) * 0.5, (look.bg_top[2] + look.bg_bot[2]) * 0.5];
        let b4 = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
        let (n, len, m) = (self.n as u32, self.len as u32, self.m as u32);
        let dot_mode = match look.dots {
            Dots::Dust => 0.0,
            Dots::Halftone => 1.0,
            Dots::Dissolve => 2.0,
        };
        // lines: the newest 45% of every strand point by point, the fading rest every other point
        let fresh = len * 2 / 5;
        // nothing is drawn past the age at which a look's lines have come apart
        let live = (((look.dissolve + 0.07).min(1.0) * len as f32) as u32).clamp(2, len);
        let flow_verts = 2 * (fresh.min(live) + live.saturating_sub(fresh).div_ceil(2));
        let sheet_wide = 4u32.min(m.max(2) - 1);
        let frame = |stride: u32| Frame {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            c0: b4(look.c[0], look.line * px * 0.5),
            c1: b4(look.c[1], look.cross * px * 0.5),
            c2: b4(look.c[2], look.dot * px),
            fog: b4(fogc, look.fog),
            acc: b4(look.accent, look.canvas),
            ids: [n, len, world.trails.head as u32, m],
            p1: [world.fade, fresh as f32, look.ink, look.age_pow],
            // view units per pixel at depth 1: 2 / (height * proj[1][1])
            p2: [dist, 2.0 / (sh * proj.y_axis.y), sh, stride as f32],
            st: [look.shade, look.dof, look.dissolve, look.scatter],
            st2: [look.sparkle, look.focus, dot_mode, look.opacity],
            st3: [look.wash, look.scan, look.ribbon_colours as u32 as f32, sheet_wide as f32],
        };
        let sheet_stride = 3u32;
        let mut lf = frame(2);
        lf.st2[3] = look.opacity * look.line_alpha;
        self.queue.write_buffer(&self.flow.buf, 0, bytemuck::bytes_of(&lf));
        self.queue.write_buffer(&self.sheet.buf, 0, bytemuck::bytes_of(&frame(sheet_stride)));
        let mut cf = frame(look.cross_every.max(1));
        cf.st2[3] = look.opacity * look.line_alpha;
        self.queue.write_buffer(&self.cross.buf, 0, bytemuck::bytes_of(&cf));
        let mut mf = frame(1);
        mf.st2[3] = look.motes * world.cfg.overlay.then_some(0.0).unwrap_or(1.0);
        self.queue.write_buffer(&self.mote.buf, 0, bytemuck::bytes_of(&mf));
        let mut df = frame(look.dot_every.max(1));
        // in the dot pass this slot says how faint a fully covered dot becomes (0: nothing covers dots)
        df.st3[0] = if self.t.veil.is_some() { look.soft } else { 0.0 };
        self.queue.write_buffer(&self.dot.buf, 0, bytemuck::bytes_of(&df));

        let cfg = &world.cfg;
        let style = if self.logo_aspect <= 0.0 {
            0.0
        } else {
            match cfg.logo_style.as_str() {
                "outline" => 1.0,
                "fill" => 2.0,
                _ => 3.0,
            }
        };
        let tint = look.logo_tint.unwrap_or([1.0; 3]);
        let pass = Pass {
            v: [cfg.overlay as u32 as f32, sw, look.vignette, world.t],
            // bg0.w: the logo keeps its own SVG colours
            bg0: b4(look.bg_top, look.logo_tint.is_none() as u32 as f32),
            bg1: b4(look.bg_bot, 0.0),
            ex: [look.ground as f32, look.canvas, style, sh],
            // a wide logo is sized by its width, so it never outgrows the screen
            lg: [cfg.logo_x, cfg.logo_y, cfg.logo_size / self.logo_aspect.max(1.0), self.logo_aspect.max(0.01)],
            lt: [tint[0], tint[1], tint[2], cfg.logo_opacity],
            g0: b4(look.g0, 1.0 + 0.28 * (look.ink - 1.0)),
            g1: b4(look.g1, 0.0),
            q: [look.quant, self.t.k as f32, look.scan, look.grain],
        };
        self.queue.write_buffer(&self.pass_buf, 0, bytemuck::bytes_of(&pass));

        // the annotations change a few times a second, and on every frame of a fade; the tracking boxes move, so they
        // are laid out every frame, after them in the same buffer
        if let Some(a) = &self.annot {
            let tick = if world.settled() { (world.t * 6.0) as i64 } else { -2 - (world.t * 1000.0) as i64 };
            if tick != self.text_tick {
                self.text_tick = tick;
                let v = if world.cfg.annotations { a.layout(world, (sw, sh)) } else { Vec::new() };
                let v = &v[..v.len().min(MAX_TEXT_VERTS / 2)];
                self.text_static = v.len() as u32;
                self.queue.write_buffer(&self.text_buf, 0, bytemuck::cast_slice(v));
            }
            let v = a.trackers(world, (sw, sh));
            let v = &v[..v.len().min(MAX_TEXT_VERTS / 2)];
            if !v.is_empty() {
                self.queue.write_buffer(&self.text_buf, self.text_static as u64 * std::mem::size_of::<TextVertex>() as u64, bytemuck::cast_slice(v));
            }
            self.text_count = self.text_static + v.len() as u32;
        }

        // Past its first CACHE_FROM points a strand barely changes from frame to frame: its points stay where they are
        // and only the camera moves, a fraction of a pixel a frame. That part, lines and dots, is drawn into a picture
        // of its own, again only when the camera has carried it CACHE_DRIFT px or `cache_every` frames have passed (and
        // on every frame of a fade), and laid back over the scene in between. The split is by ring slot: the scene draws each strand up to the first point the
        // picture holds, which ages by a step each step, so the two meet without a gap or an overlap.
        let head = world.trails.head as u32;
        // the strip's vertex for ring age j: one per point up to `fresh`, then every other point, on a lattice fixed
        // to the ring slots (None: j falls between two of its points)
        let lattice = fresh + ((head + fresh) % 2);
        let vert = |j: u32| if j < fresh { Some(j) } else if j >= lattice && (j - lattice).is_multiple_of(2) { Some(fresh + (j - lattice) / 2) } else { None };
        let j_from = CACHE_FROM.min(fresh);
        let dot_every = look.dot_every.max(1);
        let dot_rows = len / dot_every;
        let dot_first = if look.dots == Dots::Dissolve { (((look.dissolve - 0.14).max(0.0) * len as f32) as u32 / dot_every).min(dot_rows) } else { 0 };
        // the first row of dots at or past ring age j
        let dot_row = |j: u32| j.saturating_sub(head % dot_every).div_ceil(dot_every).clamp(dot_first, dot_rows);
        let mut refresh = false;
        let vp = proj * view;
        // a line's blur (px) at view depth w beyond its half pixel, as coc_of and widen in the shader have it
        let by_blur = self.drift_blur;
        let blur = |w: f32| if by_blur { (look.dof * (w - (dist + look.focus)).abs() / w.max(1e-3) * (dist * sh / 1080.0)).min(2.0) } else { 0.0 };
        let split = if self.t.cache.is_some() && live > j_from {
            let settled = world.settled();
            let still = self.cached.filter(|c| {
                let k = world.trails.steps.wrapping_sub(c.steps);
                settled
                    && c.epoch == world.epoch
                    && self.frame_no - c.frame < self.cache_every as u64
                    && k < 32
                    && c.j0 + (k as u32) < live
                    && vert(c.j0 + k as u32).is_some()
                    && drift(world, &c.vp, &vp, (sw, sh), blur) <= 1.0
            });
            let c = still.unwrap_or_else(|| {
                refresh = true;
                Cached { steps: world.trails.steps, epoch: world.epoch, j0: j_from, frame: self.frame_no, vp }
            });
            self.cached = Some(c);
            Some(c.j0 + (world.trails.steps - c.steps) as u32)
        } else {
            self.cached = None;
            None
        };
        self.frame_no += 1;
        self.cache_draws += refresh as u64;
        // the scene's share: flow vertices, and dot rows
        let (flow_live, rows_live) = match split {
            Some(j) => ((2 * (vert(j).unwrap_or(0) + 1)).min(flow_verts), dot_row(j)),
            None => (flow_verts, dot_rows),
        };

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let groups = n / m;
        let sheets = look.sheet && m > 1 && self.t.veil.is_none();
        let sheet_verts = 2 * (live / sheet_stride + 2);
        if let (Some(v), true) = (&self.t.veil, m > 1) {
            // the veil: how deep the nearest sheet lies at each place and how much it covers, for the dots to read
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &v.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0e4, g: 0.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &v.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(p) = self.prof.as_mut() { let i = p.mark("start"); rp.write_timestamp(&p.qs, i); }
            rp.set_pipeline(&self.veil_pipe);
            rp.set_bind_group(0, &self.sheet.bind, &[]);
            rp.draw(0..sheet_verts, 0..groups * ((m - 2) / sheet_wide + 1));
            if let Some(p) = self.prof.as_mut() { let i = p.mark("veil"); rp.write_timestamp(&p.qs, i); }
        }
        if let (true, Some(c)) = (refresh, &self.t.cache) {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cache"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &c.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &c.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(p) = self.prof.as_mut() { let i = p.mark("start"); rp.write_timestamp(&p.qs, i); }
            if sheets {
                // only the sheet's depth: what hides the far lines
                rp.set_pipeline(&self.cache_pipes.sheet);
                rp.set_bind_group(0, &self.sheet.bind, &[]);
                rp.draw(0..sheet_verts, 0..groups * ((m - 2) / sheet_wide + 1));
            }
            if look.line > 0.0 {
                rp.set_pipeline(&self.cache_pipes.flow);
                rp.set_bind_group(0, &self.flow.bind, &[]);
                rp.draw(2 * j_from..flow_verts, 0..n);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("flow old"); rp.write_timestamp(&p.qs, i); }
            }
            if look.dot > 0.0 {
                let r0 = dot_row(j_from);
                rp.set_pipeline(&self.cache_pipes.dot);
                rp.set_bind_group(0, self.t.veil.as_ref().map(|v| &v.dot_bind).unwrap_or(&self.dot.bind), &[]);
                if self.dot_list {
                    rp.draw(r0 * n * 3..dot_rows * n * 3, 0..1);
                } else {
                    rp.draw(0..3, r0 * n..dot_rows * n);
                }
            if let Some(p) = self.prof.as_mut() { let i = p.mark("dots old"); rp.write_timestamp(&p.qs, i); }
            }
        }
        {
            let color = self.t.mid.as_ref().map(|m| &m.0).unwrap_or(target);
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    depth_slice: None,
                    resolve_target: None,
                    // the ground covers every pixel, so there is nothing to clear first
                    // SAFETY: every pixel of the attachment is written by the ground's full-screen triangle
                    ops: wgpu::Operations { load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(p) = self.prof.as_mut() { let i = p.mark("start"); rp.write_timestamp(&p.qs, i); }
            rp.set_pipeline(&self.ground);
            rp.set_bind_group(0, &self.ground_bind, &[]);
            rp.draw(0..3, 0..1);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("ground"); rp.write_timestamp(&p.qs, i); }
            if let (Some(bind), true) = (&self.text_bind, self.text_static > 0) {
                rp.set_pipeline(&self.text);
                rp.set_bind_group(0, bind, &[]);
                rp.set_vertex_buffer(0, self.text_buf.slice(..));
                rp.draw(0..self.text_static, 0..1);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("text"); rp.write_timestamp(&p.qs, i); }
            }
            if look.motes > 0.0 {
                rp.set_pipeline(&self.mote.pipe);
                rp.set_bind_group(0, &self.mote.bind, &[]);
                rp.draw(0..3, 0..320);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("motes"); rp.write_timestamp(&p.qs, i); }
            }
            if sheets {
                rp.set_pipeline(if look.wash > 0.0 { &self.sheet.pipe } else { &self.sheet_unseen });
                rp.set_bind_group(0, &self.sheet.bind, &[]);
                rp.draw(0..sheet_verts, 0..groups * ((m - 2) / sheet_wide + 1));
            if let Some(p) = self.prof.as_mut() { let i = p.mark("sheet"); rp.write_timestamp(&p.qs, i); }
            }
            if look.line > 0.0 {
                rp.set_pipeline(&self.flow.pipe);
                rp.set_bind_group(0, &self.flow.bind, &[]);
                let st = self.prof.as_mut().and_then(|p| p.stat("flow"));
                if let Some((qs, i)) = st { rp.begin_pipeline_statistics_query(qs, i); }
                rp.draw(0..flow_live, 0..n);
                if st.is_some() { rp.end_pipeline_statistics_query(); }
            if let Some(p) = self.prof.as_mut() { let i = p.mark("flow"); rp.write_timestamp(&p.qs, i); }
            }
            if look.cross > 0.0 && m > 1 {
                rp.set_pipeline(&self.cross.pipe);
                rp.set_bind_group(0, &self.cross.bind, &[]);
                rp.draw(0..2 * m, 0..groups * (live / look.cross_every.max(1)));
            if let Some(p) = self.prof.as_mut() { let i = p.mark("cross"); rp.write_timestamp(&p.qs, i); }
            }
            if let (Some(_), Some(c)) = (split, &self.t.cache) {
                rp.set_pipeline(&self.cache_pipe);
                rp.set_bind_group(0, &c.group, &[]);
                rp.draw(0..3, 0..1);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("cache"); rp.write_timestamp(&p.qs, i); }
            }
            // (dots that only appear where lines dissolve need only the tail's rows: see dot_first)
            let (first, rows) = (dot_first, rows_live);
            if look.dot > 0.0 && rows > first {
                rp.set_pipeline(&self.dot.pipe);
                rp.set_bind_group(0, self.t.veil.as_ref().map(|v| &v.dot_bind).unwrap_or(&self.dot.bind), &[]);
                let st = self.prof.as_mut().and_then(|p| p.stat("dots"));
                if let Some((qs, i)) = st { rp.begin_pipeline_statistics_query(qs, i); }
                if self.dot_list {
                    rp.draw(first * n * 3..rows * n * 3, 0..1);
                } else {
                    rp.draw(0..3, first * n..rows * n);
                }
                if st.is_some() { rp.end_pipeline_statistics_query(); }
            if let Some(p) = self.prof.as_mut() { let i = p.mark("dots"); rp.write_timestamp(&p.qs, i); }
            }
            // the tracking boxes go over the form, as drafting marks would
            if let (Some(bind), true) = (&self.text_bind, self.text_count > self.text_static) {
                rp.set_pipeline(&self.text);
                rp.set_bind_group(0, bind, &[]);
                rp.set_vertex_buffer(0, self.text_buf.slice(..));
                rp.draw(self.text_static..self.text_count, 0..1);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("trackers"); rp.write_timestamp(&p.qs, i); }
            }
        }
        if let Some((_, group)) = &self.t.mid {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(p) = self.prof.as_mut() { let i = p.mark("start"); rp.write_timestamp(&p.qs, i); }
            rp.set_pipeline(&self.blit);
            rp.set_bind_group(0, group, &[]);
            rp.draw(0..3, 0..1);
            if let Some(p) = self.prof.as_mut() { let i = p.mark("blit"); rp.write_timestamp(&p.qs, i); }
        }
        if let Some(p) = &self.prof {
            if let (Some((qs, resolve, read)), false) = (&p.stats, p.stat_labels.is_empty()) {
                let n = p.stat_labels.len() as u32;
                enc.resolve_query_set(qs, 0..n, resolve, 0);
                enc.copy_buffer_to_buffer(resolve, 0, read, 0, n as u64 * 24);
            }
            let n = p.labels.len() as u32;
            if n > 0 {
                enc.resolve_query_set(&p.qs, 0..n, &p.resolve, 0);
                enc.copy_buffer_to_buffer(&p.resolve, 0, &p.read, 0, n as u64 * 8);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }
}
