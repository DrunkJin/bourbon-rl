//! Programs on any graphics chip, through Metal or Vulkan.

use crate::Program;
use crate::engine::Dispatch;
use std::sync::Mutex;
use wgpu::util::DeviceExt;
use wgpu::BufferUsages as U;

/// PCI number of the maker.
const NVIDIA: u32 = 0x10de;
/// Distance between uniform slots; what every driver accepts.
const SLOT: usize = 256;

struct Entry {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    buffers: Vec<u32>,
    group: Option<wgpu::BindGroup>,
}

pub struct Chip {
    device: wgpu::Device,
    queue: wgpu::Queue,
    entries: Vec<Entry>,
    buffers: Vec<wgpu::Buffer>,
    slots: wgpu::Buffer,
    slot: usize,
    /// For copies back to the processor; grows as needed.
    read: Option<wgpu::Buffer>,
}

struct Open {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
}

/// All programs share one connection to the chip.
fn connect() -> Result<(wgpu::Device, wgpu::Queue, String), String> {
    static OPEN: Mutex<Option<Open>> = Mutex::new(None);
    let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(o) = &*open {
        return Ok((o.device.clone(), o.queue.clone(), o.name.clone()));
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })).map_err(|e| {
        let hint = if cfg!(windows) { "; on Windows it needs a driver with Vulkan, or CUDA" } else { "" };
        format!("no graphics chip found ({e}){hint}")
    })?;
    let info = adapter.get_info();
    // Drivers that imitate a chip on the processor are slow, but good enough to test the programs.
    if info.device_type == wgpu::DeviceType::Cpu && std::env::var_os("BOURBON_GPU_SOFTWARE").is_none() {
        return Err("no graphics chip found, only a software imitation of one".into());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    })).map_err(|e| e.to_string())?;
    let mut name = format!("{} ({:?})", info.name, info.backend);
    if let (NVIDIA, Err(why)) = (info.vendor, crate::cuda::describe()) {
        name += &format!(", without CUDA: {why}");
    }
    *open = Some(Open { device: device.clone(), queue: queue.clone(), name: name.clone() });
    Ok((device, queue, name))
}

pub fn describe() -> Result<String, String> {
    Ok(connect()?.2)
}

fn slot_buffer(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("slots"),
        size: (SLOT * count) as u64,
        usage: U::UNIFORM | U::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Chip {
    pub fn new(p: &Program) -> Result<Chip, String> {
        let (device, queue, _) = connect()?;
        let limits = device.limits();
        let most = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
        if let Some(b) = p.buffers.iter().find(|b| b.size as u64 > most) {
            return Err(format!(
                "needs a buffer of {} MB, and this graphics chip allows {} MB; use fewer", b.size >> 20, most >> 20
            ));
        }
        let scopes = [wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation].map(|f| device.push_error_scope(f));
        let desc = wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(p.source.into()) };
        // SAFETY: all indices come from tables and counters that stay within the arrays, and every
        // loop ends; the checks would only cost time.
        let module = unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
        let entries = p.entries.iter().map(|e| {
            let slot = wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            };
            let kinds = std::iter::once(slot).chain(e.buffers.iter().map(|b| wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: !p.buffers[*b as usize].writable },
                has_dynamic_offset: false,
                min_binding_size: None,
            }));
            let list: Vec<_> = kinds.enumerate().map(|(i, ty)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty,
                count: None,
            }).collect();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &list });
            let pipes = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                ..Default::default()
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e.name),
                layout: Some(&pipes),
                module: &module,
                entry_point: Some(e.name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            Entry { pipeline, layout, buffers: e.buffers.to_vec(), group: None }
        }).collect();
        let usage = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let buffers = p.buffers.iter().map(|b| match b.data {
            Some(contents) => {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
            }
            None => device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: b.size as u64,
                usage,
                mapped_at_creation: false,
            }),
        }).collect();
        let slots = slot_buffer(&device, 1);
        let mut chip = Chip { device, queue, entries, buffers, slots, slot: p.slot, read: None };
        chip.bind();
        let [memory, inside, valid] = scopes;
        let wrong = pollster::block_on(valid.pop());
        // The driver could not build the program, for instance because one copy needs too much memory.
        let inside = pollster::block_on(inside.pop());
        if pollster::block_on(memory.pop()).is_some() {
            return Err("does not fit into the memory of the graphics chip; use fewer".into());
        }
        if let Some(e) = wrong {
            let info = pollster::block_on(module.get_compilation_info());
            let lines: Vec<String> = info.messages.iter().map(|m| {
                let at = m.location.map_or(0, |l| l.line_number as usize);
                format!("{} (line {at}: {})", m.message, p.source.lines().nth(at.max(1) - 1).unwrap_or(""))
            }).collect();
            return Err(format!("the graphics driver refused the program: {e} {}", lines.join("; ")));
        }
        if let Some(e) = inside {
            return Err(format!("the graphics driver could not build the program: {e}"));
        }
        Ok(chip)
    }

    fn bind(&mut self) {
        for e in &mut self.entries {
            let slot = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.slots,
                offset: 0,
                size: wgpu::BufferSize::new(self.slot as u64),
            });
            let rest = e.buffers.iter().map(|b| self.buffers[*b as usize].as_entire_binding());
            let list: Vec<_> = std::iter::once(slot).chain(rest).enumerate()
                .map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            e.group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &e.layout, entries: &list,
            }));
        }
    }

    pub fn write(&mut self, buffer: usize, at: usize, data: &[u8]) -> Result<(), String> {
        if !data.is_empty() {
            self.queue.write_buffer(&self.buffers[buffer], at as u64, data);
        }
        Ok(())
    }

    pub fn run(&mut self, slots: &[u8], list: &[Dispatch]) -> Result<(), String> {
        let count = slots.len() / self.slot;
        if self.slots.size() < (SLOT * count) as u64 {
            self.slots = slot_buffer(&self.device, count);
            self.bind();
        }
        let mut wide = vec![0u8; SLOT * count];
        for (to, from) in wide.chunks_exact_mut(SLOT).zip(slots.chunks_exact(self.slot)) {
            to[..self.slot].copy_from_slice(from);
        }
        self.queue.write_buffer(&self.slots, 0, &wide);
        let mut e = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = e.begin_compute_pass(&Default::default());
            for d in list {
                let entry = &self.entries[d.entry as usize];
                pass.set_pipeline(&entry.pipeline);
                pass.set_bind_group(0, entry.group.as_ref(), &[d.slot * SLOT as u32]);
                pass.dispatch_workgroups(d.groups[0], d.groups[1], d.groups[2]);
            }
        }
        self.queue.submit([e.finish()]);
        Ok(())
    }

    pub fn read(&mut self, buffer: usize, at: usize, out: &mut [u8]) -> Result<(), String> {
        let len = out.len() as u64;
        if self.read.as_ref().is_none_or(|r| r.size() < len) {
            self.read = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: len.max(4),
                usage: U::MAP_READ | U::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let read = self.read.as_ref().unwrap();
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&self.buffers[buffer], at as u64, read, 0, len);
        self.queue.submit([e.finish()]);
        let all = read.slice(..len);
        let (tell, told) = std::sync::mpsc::channel();
        all.map_async(wgpu::MapMode::Read, move |r| drop(tell.send(r)));
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        told.recv().map_err(|e| e.to_string())?.map_err(|e| format!("reading from the graphics chip: {e}"))?;
        out.copy_from_slice(&all.get_mapped_range().map_err(|e| e.to_string())?);
        read.unmap();
        Ok(())
    }
}
