//! Programs on NVIDIA chips through CUDA. The driver and NVRTC, the run-time compiler, are looked
//! up when first used, so nothing of CUDA is needed to build or install this library.

use crate::engine::Dispatch;
use crate::{translate, Program};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

type Status = c_int;
type Handle = *mut c_void;
type Address = u64;

macro_rules! library {
    ($name:ident { $($f:ident = $symbol:literal: fn($($a:ty),*) -> $r:ty;)* }) => {
        struct $name {
            $($f: unsafe extern "C" fn($($a),*) -> $r,)*
            _library: Library,
        }
        impl $name {
            unsafe fn open(names: &[String]) -> Result<$name, String> {
                let library = names.iter().find_map(|n| Library::new(n).ok())
                    .ok_or_else(|| format!("{} not found", names[names.len() - 1]))?;
                $(let $f = *library.get($symbol).map_err(|e| e.to_string())?;)*
                Ok($name { $($f,)* _library: library })
            }
        }
    };
}

library!(Driver {
    init = b"cuInit": fn(c_uint) -> Status;
    error_text = b"cuGetErrorString": fn(Status, *mut *const c_char) -> Status;
    device_count = b"cuDeviceGetCount": fn(*mut c_int) -> Status;
    device = b"cuDeviceGet": fn(*mut c_int, c_int) -> Status;
    device_name = b"cuDeviceGetName": fn(*mut c_char, c_int, c_int) -> Status;
    attribute = b"cuDeviceGetAttribute": fn(*mut c_int, c_int, c_int) -> Status;
    context = b"cuDevicePrimaryCtxRetain": fn(*mut Handle, c_int) -> Status;
    push = b"cuCtxPushCurrent_v2": fn(Handle) -> Status;
    pop = b"cuCtxPopCurrent_v2": fn(*mut Handle) -> Status;
    allocate = b"cuMemAlloc_v2": fn(*mut Address, usize) -> Status;
    release = b"cuMemFree_v2": fn(Address) -> Status;
    clear = b"cuMemsetD8_v2": fn(Address, u8, usize) -> Status;
    upload = b"cuMemcpyHtoD_v2": fn(Address, *const c_void, usize) -> Status;
    download = b"cuMemcpyDtoH_v2": fn(*mut c_void, Address, usize) -> Status;
    load = b"cuModuleLoadData": fn(*mut Handle, *const c_void) -> Status;
    unload = b"cuModuleUnload": fn(Handle) -> Status;
    function = b"cuModuleGetFunction": fn(*mut Handle, Handle, *const c_char) -> Status;
    launch = b"cuLaunchKernel": fn(
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void
    ) -> Status;
});

library!(Compiler {
    error_text = b"nvrtcGetErrorString": fn(Status) -> *const c_char;
    create = b"nvrtcCreateProgram": fn(
        *mut Handle, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char
    ) -> Status;
    compile = b"nvrtcCompileProgram": fn(Handle, c_int, *const *const c_char) -> Status;
    size = b"nvrtcGetPTXSize": fn(Handle, *mut usize) -> Status;
    code = b"nvrtcGetPTX": fn(Handle, *mut c_char) -> Status;
    log_size = b"nvrtcGetProgramLogSize": fn(Handle, *mut usize) -> Status;
    log = b"nvrtcGetProgramLog": fn(Handle, *mut c_char) -> Status;
    destroy = b"nvrtcDestroyProgram": fn(*mut Handle) -> Status;
});

struct Cuda {
    driver: Driver,
    compiler: Compiler,
    context: Handle,
    name: String,
    /// Such as 89 for compute capability 8.9.
    capability: c_int,
}

// SAFETY: both libraries may be called from any thread, and the context is made current first.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

const CAPABILITY_MAJOR: c_int = 75;
const CAPABILITY_MINOR: c_int = 76;
const OUT_OF_MEMORY: Status = 2;

/// Names to try: the variable first, then what CUDA versions call the library.
fn names(variable: &str, usual: &[&str]) -> Vec<String> {
    std::env::var(variable).into_iter().filter(|s| !s.is_empty()).chain(usual.iter().map(|s| s.to_string())).collect()
}

fn cuda() -> Result<&'static Cuda, String> {
    static OPEN: OnceLock<Result<Cuda, String>> = OnceLock::new();
    OPEN.get_or_init(|| unsafe { open() }).as_ref().map_err(|e| e.clone())
}

unsafe fn open() -> Result<Cuda, String> {
    let windows = cfg!(windows);
    let driver = Driver::open(&names("BOURBON_CUDA", if windows { &["nvcuda.dll"] } else { &["libcuda.so", "libcuda.so.1"] }))?;
    driver.check((driver.init)(0))?;
    let (mut count, mut device) = (0, 0);
    driver.check((driver.device_count)(&mut count))?;
    if count == 0 {
        return Err("no NVIDIA chip found".into());
    }
    driver.check((driver.device)(&mut device, 0))?;
    let compiler = Compiler::open(&names("BOURBON_NVRTC", if windows {
        &["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"]
    } else {
        &["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"]
    })).map_err(|e| format!("{e}; CUDA needs it: pip install nvidia-cuda-nvrtc-cu12"))?;
    let mut name = [0 as c_char; 256];
    driver.check((driver.device_name)(name.as_mut_ptr(), 255, device))?;
    let (mut major, mut minor, mut context) = (0, 0, std::ptr::null_mut());
    driver.check((driver.attribute)(&mut major, CAPABILITY_MAJOR, device))?;
    driver.check((driver.attribute)(&mut minor, CAPABILITY_MINOR, device))?;
    // The context that PyTorch and others use too.
    driver.check((driver.context)(&mut context, device))?;
    let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
    Ok(Cuda { driver, compiler, context, name, capability: 10 * major + minor })
}

impl Driver {
    unsafe fn check(&self, status: Status) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        if status == OUT_OF_MEMORY {
            return Err("does not fit into the memory of the graphics chip; use fewer".into());
        }
        let mut text = std::ptr::null();
        (self.error_text)(status, &mut text);
        let text = if text.is_null() { "unknown error".into() } else { CStr::from_ptr(text).to_string_lossy() };
        Err(format!("CUDA: {text} ({status})"))
    }
}

impl Cuda {
    /// Run `f` with our context, and put back what the thread had before.
    unsafe fn within<T>(&self, f: impl FnOnce(&Driver) -> Result<T, String>) -> Result<T, String> {
        self.driver.check((self.driver.push)(self.context))?;
        let result = f(&self.driver);
        let mut old = std::ptr::null_mut();
        (self.driver.pop)(&mut old);
        result
    }

    /// PTX, which the driver turns into code for the chip.
    unsafe fn compile(&self, source: &str) -> Result<Vec<u8>, String> {
        let c = &self.compiler;
        let source = CString::new(source).map_err(|e| e.to_string())?;
        let mut last = String::new();
        // A compiler older than the chip does not know its name, but the driver can still adapt
        // code for older chips.
        for arch in [Some(format!("--gpu-architecture=compute_{}", self.capability)), None] {
            // As exact as the other drivers have to be; WGSL asks for no more.
            let options = ["--std=c++17", "-ftz=true", "-prec-div=false", "-prec-sqrt=false"].map(String::from);
            let options: Vec<CString> = options.into_iter().chain(arch).map(|o| CString::new(o).unwrap()).collect();
            let options: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
            let mut program = std::ptr::null_mut();
            let none = std::ptr::null();
            let status = (c.create)(&mut program, source.as_ptr(), c"bourbon.cu".as_ptr(), 0, none, none);
            if status != 0 {
                return Err(format!("NVRTC: {}", CStr::from_ptr((c.error_text)(status)).to_string_lossy()));
            }
            let status = (c.compile)(program, options.len() as c_int, options.as_ptr());
            let mut size = 0;
            if status == 0 {
                (c.size)(program, &mut size);
                let mut code = vec![0u8; size];
                let status = (c.code)(program, code.as_mut_ptr().cast());
                (c.destroy)(&mut program);
                if status == 0 && size > 0 {
                    return Ok(code);
                }
                return Err("NVRTC gave no code".into());
            }
            (c.log_size)(program, &mut size);
            let mut log = vec![0u8; size.max(1)];
            (c.log)(program, log.as_mut_ptr().cast());
            (c.destroy)(&mut program);
            let log = String::from_utf8_lossy(&log[..size.saturating_sub(1)]).into_owned();
            last = format!("NVRTC: {}: {log}", CStr::from_ptr((c.error_text)(status)).to_string_lossy());
        }
        Err(last)
    }
}

pub fn describe() -> Result<String, String> {
    Ok(format!("{} (CUDA)", cuda()?.name))
}

struct Entry {
    function: Handle,
    buffers: Vec<u32>,
    group: [u32; 3],
}

pub struct Chip {
    cuda: &'static Cuda,
    module: Handle,
    entries: Vec<Entry>,
    buffers: Vec<Address>,
    slot: usize,
}

impl Drop for Chip {
    fn drop(&mut self) {
        // SAFETY: made by this chip, freed once.
        unsafe {
            let _ = self.cuda.within(|d| {
                for b in &self.buffers {
                    (d.release)(*b);
                }
                if !self.module.is_null() {
                    (d.unload)(self.module);
                }
                Ok(())
            });
        }
    }
}

impl Chip {
    pub fn new(p: &Program) -> Result<Chip, String> {
        let cuda = cuda()?;
        let translated = translate::cuda(p.source)?;
        // SAFETY: arguments as the driver's documentation asks, all alive during the calls.
        unsafe {
            let code = cuda.compile(&translated.source)?;
            let mut chip = Chip { cuda, module: std::ptr::null_mut(), entries: vec![], buffers: vec![], slot: p.slot };
            cuda.within(|d| {
                d.check((d.load)(&mut chip.module, code.as_ptr().cast()))?;
                for e in &p.entries {
                    let name = CString::new(e.name).map_err(|e| e.to_string())?;
                    let mut function = std::ptr::null_mut();
                    d.check((d.function)(&mut function, chip.module, name.as_ptr()))?;
                    let group = translated.groups.iter().find(|g| g.0 == e.name).ok_or("unknown entry")?.1;
                    chip.entries.push(Entry { function, buffers: e.buffers.to_vec(), group });
                }
                for b in &p.buffers {
                    let mut at = 0;
                    d.check((d.allocate)(&mut at, b.size.max(16)))?;
                    chip.buffers.push(at);
                    d.check(match b.data {
                        Some(data) => (d.upload)(at, data.as_ptr().cast(), data.len()),
                        None => (d.clear)(at, 0, b.size.max(16)),
                    })?;
                }
                Ok(())
            })?;
            Ok(chip)
        }
    }

    // Everything runs on the default stream, so copies wait for the programs before them.
    pub fn write(&mut self, buffer: usize, at: usize, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: the core checked the range.
        unsafe {
            self.cuda.within(|d| d.check((d.upload)(self.buffers[buffer] + at as u64, data.as_ptr().cast(), data.len())))
        }
    }

    pub fn run(&mut self, slots: &[u8], list: &[Dispatch]) -> Result<(), String> {
        // SAFETY: the parameter has the layout that `translate` gives it: pointers, then the slot.
        unsafe {
            self.cuda.within(|d| {
                for x in list {
                    let e = &self.entries[x.entry as usize];
                    let mut args: Vec<u64> = e.buffers.iter().map(|b| self.buffers[*b as usize]).collect();
                    let slot = &slots[x.slot as usize * self.slot..][..self.slot];
                    args.extend(slot.chunks(8).map(|c| {
                        let mut word = [0; 8];
                        word[..c.len()].copy_from_slice(c);
                        u64::from_ne_bytes(word)
                    }));
                    let mut parameters = [args.as_mut_ptr().cast::<c_void>()];
                    let ([x, y, z], [a, b, c]) = (x.groups, e.group);
                    if x * y * z == 0 {
                        continue;
                    }
                    let stream = std::ptr::null_mut();
                    d.check((d.launch)(
                        e.function, x, y, z, a, b, c, 0, stream, parameters.as_mut_ptr(), std::ptr::null_mut(),
                    ))?;
                }
                Ok(())
            })
        }
    }

    pub fn read(&mut self, buffer: usize, at: usize, out: &mut [u8]) -> Result<(), String> {
        // SAFETY: the core checked the range.
        unsafe {
            self.cuda.within(|d| d.check((d.download)(out.as_mut_ptr().cast(), self.buffers[buffer] + at as u64, out.len())))
        }
    }
}
