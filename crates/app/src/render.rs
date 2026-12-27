//! Instanced renderer for simulator geoms: Metal through wgpu, on screen or off screen.

use bytemuck::{Pod, Zeroable};
use physics::{v3, Hull, Pose, Quat, Shape, Sim, Terrain, V3, WORLD};
use wgpu::util::DeviceExt;

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;
const SHADOW_SIZE: u32 = 2048;
/// Direction to the sun; must match `SUN` in scene.wgsl.
const SUN: V3 = v3(0.41, -0.33, 0.85);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    p: [f32; 3],
    n: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    /// Scaled rotation columns, then translation.
    m: [[f32; 3]; 4],
    color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    sun_proj: [[f32; 4]; 4],
    eye: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: V3,
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64,
}

impl Camera {
    pub fn eye(&self) -> V3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        let eye = self.target + v3(cp * cy, cp * sy, sp) * self.distance;
        v3(eye.x, eye.y, eye.z.max(0.05))
    }
    /// Column-major projection * view with depth in 0..1.
    fn matrix(&self, aspect: f64) -> [[f32; 4]; 4] {
        let eye = self.eye();
        let f = (self.target - eye).unit_or(V3::X);
        let r = f.cross(V3::Z).unit_or(V3::Y);
        let u = r.cross(f);
        let (near, far) = (0.02, 200.0);
        let h = 1.0 / (0.5 * 45f64.to_radians()).tan();
        let k = far / (near - far);
        let row = |a: V3, s: f64| [a.x * s, a.y * s, a.z * s, -a.dot(eye) * s];
        let x = row(r, h / aspect);
        let y = row(u, h);
        let w = row(f, 1.0);
        // View z is -w; clip z = k * z + k * near.
        let z = [-w[0] * k, -w[1] * k, -w[2] * k, -w[3] * k + k * near];
        std::array::from_fn(|c| [x[c] as f32, y[c] as f32, z[c] as f32, w[c] as f32])
    }
}

/// Orthographic view from the sun, covering a disc of `radius` around `target`.
fn sun_matrix(target: V3, radius: f64) -> [[f32; 4]; 4] {
    let back = SUN.unit_or(V3::Z);
    let (r, u) = back.tangents();
    // Snap to shadow texels so edges do not shimmer as the camera follows.
    let texel = 2.0 * radius / SHADOW_SIZE as f64;
    let snap = |x: f64| (x / texel).round() * texel;
    let row = |a: V3, s: f64, center: f64| [a.x * s, a.y * s, a.z * s, -center * s];
    let x = row(r, 1.0 / radius, snap(r.dot(target)));
    let y = row(u, 1.0 / radius, snap(u.dot(target)));
    // Depth 0 is 20 m toward the sun, 1 is 20 m away from it.
    let mut z = row(back, -1.0 / 40.0, back.dot(target));
    z[3] += 0.5;
    let w = [0.0, 0.0, 0.0, 1.0];
    std::array::from_fn(|c| [x[c] as f32, y[c] as f32, z[c] as f32, w[c] as f32])
}

struct Mesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

fn box_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for axis in 0..3 {
        for s in [1.0f32, -1.0] {
            let base = v.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0f32)] {
                let mut p = [0.0; 3];
                p[axis] = s;
                p[(axis + 1) % 3] = a * s;
                p[(axis + 2) % 3] = b;
                let mut n = [0.0; 3];
                n[axis] = s;
                v.push(Vertex { p, n });
            }
            i.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
        }
    }
    (v, i)
}

/// Grid of rings; `f(ring fraction, angle)` gives each vertex.
fn ring_mesh(rings: u32, f: impl Fn(f32, f32) -> Vertex) -> (Vec<Vertex>, Vec<u32>) {
    const SIDES: u32 = 32;
    let (mut v, mut i) = (vec![], vec![]);
    for r in 0..=rings {
        for s in 0..=SIDES {
            let angle = s as f32 / SIDES as f32 * std::f32::consts::TAU;
            v.push(f(r as f32 / rings as f32, angle));
        }
    }
    let w = SIDES + 1;
    for r in 0..rings {
        for s in 0..SIDES {
            let a = r * w + s;
            i.extend([a, a + 1, a + w + 1, a, a + w + 1, a + w]);
        }
    }
    (v, i)
}

fn sphere_mesh() -> (Vec<Vertex>, Vec<u32>) {
    ring_mesh(16, |t, a| {
        let (st, ct) = ((t - 0.5) * std::f32::consts::PI).sin_cos();
        let p = [ct * a.cos(), ct * a.sin(), st];
        Vertex { p, n: p }
    })
}

/// Open cylinder; capsules cap it with spheres.
fn cylinder_mesh() -> (Vec<Vertex>, Vec<u32>) {
    ring_mesh(1, |t, a| Vertex {
        p: [a.cos(), a.sin(), 2.0 * t - 1.0],
        n: [a.cos(), a.sin(), 0.0],
    })
}

const BOX: usize = 0;
const SPHERE: usize = 1;
const CYLINDER: usize = 2;

fn hull_mesh(h: &Hull) -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for f in 0..h.planes.len() {
        let base = v.len() as u32;
        let n = h.planes[f].0.array().map(|x| x as f32);
        v.extend(h.face(f).iter().map(|&k| Vertex { p: h.points[k].array().map(|x| x as f32), n }));
        i.extend((1..h.face(f).len() as u32 - 1).flat_map(|k| [base, base + k, base + k + 1]));
    }
    (v, i)
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    objects: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    bind: wgpu::BindGroup,
    shadow_bind: wgpu::BindGroup,
    shadow_map: wgpu::TextureView,
    terrain_pipeline: wgpu::RenderPipeline,
    terrain: Option<Mesh>,
    /// Box, sphere, cylinder, then the hulls of the model.
    meshes: Vec<Mesh>,
    format: wgpu::TextureFormat,
    targets: Option<Targets>,
}

struct Targets {
    size: (u32, u32),
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
}

impl Renderer {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Renderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let shadow_map = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shadow"),
                size: wgpu::Extent3d {
                    width: SHADOW_SIZE,
                    height: SHADOW_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &shadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_map),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout), Some(&shadow_layout)],
            immediate_size: 0,
        });
        let depth_only = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let vertex_attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
        let instance_attributes = wgpu::vertex_attr_array![
            2 => Float32x3, 3 => Float32x3, 4 => Float32x3, 5 => Float32x3, 6 => Float32x3
        ];
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vertex_attributes,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Instance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &instance_attributes,
            }),
        ];
        let targets = [Some(format.into())];
        let pipeline = |vs: &str, fs: Option<&str>, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(if fs.is_some() { &pipeline_layout } else { &depth_only }),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if fs.is_some() { SAMPLES } else { 1 },
                    ..Default::default()
                },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let terrain_buffers = [buffers[0].clone()];
        let meshes =
            [box_mesh(), sphere_mesh(), cylinder_mesh()].iter().map(|(v, i)| upload(&device, v, i)).collect();
        Renderer {
            objects: pipeline("object_vs", Some("object_fs"), &buffers),
            shadows: pipeline("shadow_vs", None, &buffers),
            ground: pipeline("ground_vs", Some("ground_fs"), &[]),
            terrain_pipeline: pipeline("terrain_vs", Some("ground_fs"), &terrain_buffers),
            terrain: None,
            shadow_bind,
            shadow_map,
            device,
            queue,
            globals,
            bind,
            meshes,
            format,
            targets: None,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn resize(&mut self, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let make = |format| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: SAMPLES,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        self.targets = Some(Targets { size, color: make(self.format), depth: make(DEPTH) });
    }

    pub fn draw(
        &mut self,
        view: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        sim: &Sim,
        goal: Option<V3>,
    ) {
        self.resize(size);
        let eye = camera.eye();
        let globals = Globals {
            view_proj: camera.matrix(size.0 as f64 / size.1 as f64),
            sun_proj: sun_matrix(camera.target, (1.6 * camera.distance).clamp(2.0, 10.0)),
            eye: [eye.x as f32, eye.y as f32, eye.z as f32, 1.0],
        };
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        let (lists, has_ground) = instances(sim, goal, eye);
        if self.meshes.len() < lists.len() {
            let hulls = sim.model.geoms.iter().filter_map(|g| match &g.shape {
                Shape::Hull(h) => Some(hull_mesh(h)),
                _ => None,
            });
            self.meshes.extend(hulls.map(|(v, i)| upload(&self.device, &v, &i)));
        }
        let buffers: Vec<_> = lists.iter().map(|list| {
            (!list.is_empty()).then(|| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(list),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            })
        }).collect();

        if let (None, Some(t)) = (&self.terrain, &sim.model.terrain) {
            self.terrain = Some(self.terrain_mesh(t));
        }
        let targets = self.targets.as_ref().unwrap();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.shadows);
            self.draw_instances(&mut pass, &buffers, &lists);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color,
                    depth_slice: None,
                    resolve_target: Some(view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.50, g: 0.60, b: 0.72, a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_bind_group(1, &self.shadow_bind, &[]);
            if has_ground {
                pass.set_pipeline(&self.ground);
                pass.draw(0..6, 0..1);
            }
            if let Some(t) = &self.terrain {
                pass.set_pipeline(&self.terrain_pipeline);
                pass.set_vertex_buffer(0, t.vertices.slice(..));
                pass.set_index_buffer(t.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..t.count, 0, 0..1);
            }
            pass.set_pipeline(&self.objects);
            self.draw_instances(&mut pass, &buffers, &lists);
        }
        self.queue.submit([encoder.finish()]);
    }

    fn draw_instances(
        &self,
        pass: &mut wgpu::RenderPass,
        buffers: &[Option<wgpu::Buffer>],
        lists: &[Vec<Instance>],
    ) {
        for ((mesh, buffer), list) in self.meshes.iter().zip(buffers).zip(lists) {
            let Some(buffer) = buffer else { continue };
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_vertex_buffer(1, buffer.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.count, 0, 0..list.len() as u32);
        }
    }

    fn terrain_mesh(&self, t: &Terrain) -> Mesh {
        let mut vertices = Vec::with_capacity(t.nx * t.ny);
        for j in 0..t.ny {
            for i in 0..t.nx {
                let slope = |a: V3, b: V3, d: f64| (b.z - a.z) / d.max(1e-9);
                let (l, r) = (t.node(i.saturating_sub(1), j), t.node((i + 1).min(t.nx - 1), j));
                let (d, u) = (t.node(i, j.saturating_sub(1)), t.node(i, (j + 1).min(t.ny - 1)));
                let n = v3(-slope(l, r, r.x - l.x), -slope(d, u, u.y - d.y), 1.0).unit_or(V3::Z);
                vertices.push(Vertex {
                    p: t.node(i, j).array().map(|x| x as f32),
                    n: n.array().map(|x| x as f32),
                });
            }
        }
        let mut indices = Vec::with_capacity(6 * t.nx * t.ny);
        for j in 0..t.ny - 1 {
            for i in 0..t.nx - 1 {
                let a = (j * t.nx + i) as u32;
                let up = a + t.nx as u32;
                indices.extend([a, a + 1, up + 1, a, up + 1, up]);
            }
        }
        upload(&self.device, &vertices, &indices)
    }
}

fn upload(device: &wgpu::Device, vertices: &[Vertex], indices: &[u32]) -> Mesh {
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    Mesh {
        vertices: buffer(bytemuck::cast_slice(vertices), wgpu::BufferUsages::VERTEX),
        indices: buffer(bytemuck::cast_slice(indices), wgpu::BufferUsages::INDEX),
        count: indices.len() as u32,
    }
}

/// Instance lists per mesh, and whether the scene has a ground plane.
fn instances(sim: &Sim, goal: Option<V3>, eye: V3) -> (Vec<Vec<Instance>>, bool) {
    let hulls = sim.model.geoms.iter().filter(|g| matches!(g.shape, Shape::Hull(_))).count();
    let mut lists: Vec<Vec<Instance>> = (0..3 + hulls).map(|_| vec![]).collect();
    let mut hull = 3;
    let mut has_ground = false;
    let mut add = |mesh: usize, pose: Pose, scale: V3, color: [f32; 3]| {
        let col = |axis: V3, s: f64| (pose.q.rotate(axis) * s).array().map(|x| x as f32);
        lists[mesh].push(Instance {
            m: [
                col(V3::X, scale.x),
                col(V3::Y, scale.y),
                col(V3::Z, scale.z),
                pose.p.array().map(|x| x as f32),
            ],
            color,
        });
    };
    for g in &sim.model.geoms {
        let pose = sim.pose[g.body] * g.local;
        match g.shape {
            Shape::Plane => has_ground |= g.body == WORLD,
            Shape::Terrain => {}
            Shape::Hull(_) => {
                add(hull, pose, v3(1.0, 1.0, 1.0), g.color);
                hull += 1;
            }
            Shape::Sphere { r } => add(SPHERE, pose, v3(r, r, r), g.color),
            Shape::Box { half } => add(BOX, pose, half, g.color),
            Shape::Capsule { r, half } => {
                add(CYLINDER, pose, v3(r, r, half), g.color);
                for s in [-half, half] {
                    let p = pose.apply(v3(0.0, 0.0, s));
                    add(SPHERE, Pose { p, q: pose.q }, v3(r, r, r), g.color);
                }
            }
        }
    }
    if let Some(p) = goal {
        // Not too small to see from afar.
        let r = (0.01 * (p - eye).norm()).max(0.03);
        add(SPHERE, Pose { p, q: Quat::IDENTITY }, v3(r, r, r), [0.2, 0.9, 0.35]);
    }
    (lists, has_ground)
}

pub fn open_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        ..Default::default()
    }))
    .map_err(|e| format!("no usable GPU: {e}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| format!("cannot open the GPU: {e}"))?;
    Ok((adapter, device, queue))
}

/// Render one frame off screen and return tightly packed RGB rows.
pub fn snapshot(size: (u32, u32), camera: &Camera, sim: &Sim, goal: Option<V3>) -> Result<Vec<u8>, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let (_, device, queue) = open_device(&instance, None)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(device, queue, format);
    let extent = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
    let texture = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    renderer.draw(&texture.create_view(&Default::default()), size, camera, sim, goal);

    let stride = (size.0 * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (stride * size.1) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = renderer.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        extent,
    );
    renderer.queue().submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |_| {});
    renderer
        .device()
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
        .map_err(|e| format!("GPU readback failed: {e}"))?;
    let data = buffer.get_mapped_range(..).map_err(|e| format!("GPU readback failed: {e}"))?;
    let mut rgb = Vec::with_capacity((size.0 * size.1 * 3) as usize);
    for row in data.chunks_exact(stride as usize) {
        for px in row[..size.0 as usize * 4].chunks_exact(4) {
            rgb.extend_from_slice(&px[..3]);
        }
    }
    Ok(rgb)
}
