//! Runs the programs that bourbon_core writes on the graphics chip: with CUDA on NVIDIA chips, and
//! otherwise through Metal, Vulkan, or Direct3D 12. Load this library, and pass `rl_gpu_engine()`
//! to `rl_sim_create_gpu` or `rl_learner_use_gpu` of the core.

mod cuda;
#[path = "../../capi/src/gpu/engine.rs"]
mod engine;
mod graphics;
mod translate;

use engine::{Dispatch, Engine, ENGINE_VERSION};
use std::ffi::{c_char, c_int, c_void};

static ENGINE: Engine = Engine { version: ENGINE_VERSION, describe, create, write, run, read, free };

/// The functions of this engine. Valid as long as the library is loaded.
#[no_mangle]
pub extern "C" fn rl_gpu_engine() -> *const Engine {
    &ENGINE
}

/// A program as Rust sees it.
pub struct Program<'a> {
    pub source: &'a str,
    pub buffers: Vec<Buffer<'a>>,
    pub entries: Vec<Entry<'a>>,
    pub slot: usize,
}
pub struct Buffer<'a> {
    pub size: usize,
    pub data: Option<&'a [u8]>,
    pub writable: bool,
}
pub struct Entry<'a> {
    pub name: &'a str,
    pub buffers: &'a [u32],
}

/// Run `f`; turn errors and panics into -1 and a message.
unsafe fn guard(error: *mut c_char, len: usize, f: impl FnOnce() -> Result<(), String>) -> c_int {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|e| {
        let text = e.downcast_ref::<String>().cloned();
        Err(text.or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "internal error".into()))
    });
    let Err(text) = result else { return 0 };
    copy_text(&text, error, len);
    -1
}

unsafe fn copy_text(text: &str, out: *mut c_char, len: usize) {
    if len > 0 {
        let n = text.len().min(len - 1);
        std::ptr::copy_nonoverlapping(text.as_ptr(), out.cast(), n);
        *out.add(n) = 0;
    }
}

unsafe fn slice<'a, T>(p: *const T, len: usize) -> &'a [T] {
    if len == 0 { &[] } else { std::slice::from_raw_parts(p, len) }
}
unsafe fn text<'a>(p: *const c_char, len: usize) -> Result<&'a str, String> {
    std::str::from_utf8(slice(p.cast(), len)).map_err(|e| e.to_string())
}

/// With `BOURBON_GPU_DRIVER` set to "cuda" or "graphics" that one, otherwise CUDA where it works.
fn use_cuda() -> Result<bool, String> {
    match std::env::var("BOURBON_GPU_DRIVER").as_deref() {
        Ok("cuda") => cuda::describe().map(|_| true),
        Ok("graphics") => Ok(false),
        Ok("") | Err(_) => Ok(cuda::describe().is_ok()),
        Ok(other) => Err(format!("BOURBON_GPU_DRIVER must be cuda or graphics, not {other}")),
    }
}

enum Chip {
    Cuda(cuda::Chip),
    Graphics(graphics::Chip),
}

macro_rules! chip {
    ($p:expr, $c:ident => $f:expr) => {
        match &mut *$p.cast::<Chip>() {
            Chip::Cuda($c) => $f,
            Chip::Graphics($c) => $f,
        }
    };
}

unsafe extern "C" fn describe(out: *mut c_char, out_len: usize, error: *mut c_char, len: usize) -> c_int {
    guard(error, len, || {
        copy_text(&if use_cuda()? { cuda::describe()? } else { graphics::describe()? }, out, out_len);
        Ok(())
    })
}

unsafe extern "C" fn create(p: *const engine::Program, out: *mut *mut c_void, error: *mut c_char, len: usize) -> c_int {
    guard(error, len, || {
        let p = &*p;
        let buffers = slice(p.buffers, p.buffers_len).iter().map(|b| Buffer {
            size: b.size,
            data: (!b.data.is_null()).then(|| slice(b.data.cast(), b.size)),
            writable: b.writable != 0,
        }).collect();
        let entries = slice(p.entries, p.entries_len).iter().map(|e| {
            Ok(Entry { name: text(e.name, e.name_len)?, buffers: slice(e.buffers, e.buffers_len) })
        }).collect::<Result<_, String>>()?;
        let program = Program { source: text(p.source, p.source_len)?, buffers, entries, slot: p.slot };
        let chip = if use_cuda()? {
            Chip::Cuda(cuda::Chip::new(&program)?)
        } else {
            Chip::Graphics(graphics::Chip::new(&program)?)
        };
        *out = Box::into_raw(Box::new(chip)).cast();
        Ok(())
    })
}

unsafe extern "C" fn free(chip: *mut c_void) {
    if !chip.is_null() {
        drop(Box::from_raw(chip.cast::<Chip>()));
    }
}

unsafe extern "C" fn write(
    chip: *mut c_void, buffer: u32, at: usize, data: *const c_void, data_len: usize, error: *mut c_char, len: usize,
) -> c_int {
    guard(error, len, || chip!(chip, c => c.write(buffer as usize, at, slice(data.cast(), data_len))))
}

unsafe extern "C" fn run(
    chip: *mut c_void, slots: *const c_void, slots_len: usize, list: *const Dispatch, list_len: usize,
    error: *mut c_char, len: usize,
) -> c_int {
    guard(error, len, || chip!(chip, c => c.run(slice(slots.cast(), slots_len), slice(list, list_len))))
}

unsafe extern "C" fn read(
    chip: *mut c_void, buffer: u32, at: usize, out: *mut c_void, out_len: usize, error: *mut c_char, len: usize,
) -> c_int {
    guard(error, len, || {
        if out_len == 0 {
            return Ok(());
        }
        let out = std::slice::from_raw_parts_mut(out.cast(), out_len);
        chip!(chip, c => c.read(buffer as usize, at, out))
    })
}
