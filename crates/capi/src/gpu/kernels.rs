//! Safe access to a program that runs on an engine.

use super::engine::{Buffer, Dispatch, Engine, Entry, Program, ENGINE_VERSION};
use std::ffi::{c_char, c_int, c_void};

/// Numbers that may be copied to the chip as they are.
pub trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for u32 {}

/// Contents of a buffer at the start.
pub enum Start<'a> {
    Zeros(usize),
    Floats(&'a [f32]),
    Ints(&'a [u32]),
}

pub struct Kernels {
    engine: Engine,
    pointer: *mut c_void,
    /// Bytes per buffer.
    sizes: Vec<usize>,
    slot: usize,
}

// SAFETY: engines may be used from any one thread at a time.
unsafe impl Send for Kernels {}

impl Drop for Kernels {
    fn drop(&mut self) {
        // SAFETY: created by this engine, freed once.
        unsafe { (self.engine.free)(self.pointer) }
    }
}

fn call(f: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<(), String> {
    let mut error = vec![0u8; 4096];
    if f(error.as_mut_ptr().cast(), error.len()) == 0 { Ok(()) } else { Err(text(&error)) }
}
fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Name of the chip and how it is driven.
pub fn describe(engine: &Engine) -> Result<String, String> {
    check(engine)?;
    let mut out = vec![0u8; 256];
    // SAFETY: the engine writes at most this much.
    call(|e, len| unsafe { (engine.describe)(out.as_mut_ptr().cast(), out.len(), e, len) })?;
    Ok(text(&out))
}

fn check(engine: &Engine) -> Result<(), String> {
    if engine.version != ENGINE_VERSION {
        return Err(format!("the GPU library has version {}, this one needs {ENGINE_VERSION}", engine.version));
    }
    Ok(())
}

impl Kernels {
    /// `buffers`: contents and whether programs write to it. `entries`: name and buffers.
    /// `slot`: numbers per uniform slot.
    pub fn new(
        engine: Engine, source: &str, buffers: &[(Start, bool)], entries: &[(&str, &[u32])], slot: usize,
    ) -> Result<Kernels, String> {
        check(&engine)?;
        let list: Vec<Buffer> = buffers.iter().map(|(start, writable)| {
            let (size, data) = match start {
                Start::Zeros(n) => (4 * n, std::ptr::null()),
                Start::Floats(x) => (4 * x.len(), x.as_ptr().cast()),
                Start::Ints(x) => (4 * x.len(), x.as_ptr().cast()),
            };
            Buffer { size, data, writable: *writable as c_int }
        }).collect();
        let names: Vec<Entry> = entries.iter().map(|(name, used)| Entry {
            name: name.as_ptr().cast(),
            name_len: name.len(),
            buffers: used.as_ptr(),
            buffers_len: used.len(),
        }).collect();
        let program = Program {
            source: source.as_ptr().cast(),
            source_len: source.len(),
            buffers: list.as_ptr(),
            buffers_len: list.len(),
            entries: names.as_ptr(),
            entries_len: names.len(),
            slot: 4 * slot,
        };
        let mut pointer = std::ptr::null_mut();
        // SAFETY: the program outlives the call, and engines keep nothing of it.
        call(|e, len| unsafe { (engine.create)(&program, &mut pointer, e, len) })?;
        Ok(Kernels { engine, pointer, sizes: list.iter().map(|b| b.size).collect(), slot })
    }

    /// Overwrite numbers of a buffer from position `at`.
    pub fn write<T: Plain>(&mut self, buffer: usize, at: usize, data: &[T]) -> Result<(), String> {
        assert!(4 * (at + data.len()) <= self.sizes[buffer]);
        // SAFETY: the range was checked, and T has four bytes.
        call(|e, len| unsafe {
            (self.engine.write)(self.pointer, buffer as u32, 4 * at, data.as_ptr().cast(), 4 * data.len(), e, len)
        })
    }
    /// Run a list of (entry, slot, groups) in order.
    pub fn run(&mut self, slots: &[u32], list: &[Dispatch]) -> Result<(), String> {
        assert!(list.iter().all(|d| (d.slot as usize + 1) * self.slot <= slots.len()));
        // SAFETY: a live program, and slots that exist.
        call(|e, len| unsafe {
            (self.engine.run)(self.pointer, slots.as_ptr().cast(), 4 * slots.len(), list.as_ptr(), list.len(), e, len)
        })
    }
    pub fn read<T: Plain>(&mut self, buffer: usize, at: usize, out: &mut [T]) -> Result<(), String> {
        assert!(4 * (at + out.len()) <= self.sizes[buffer]);
        // SAFETY: the range was checked, and T has four bytes.
        call(|e, len| unsafe {
            (self.engine.read)(self.pointer, buffer as u32, 4 * at, out.as_mut_ptr().cast(), 4 * out.len(), e, len)
        })
    }
}
