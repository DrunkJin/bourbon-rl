//! What the core and an engine agree on. Both libraries compile this file, and nothing else is shared.
//! A program is a WGSL source with entry points `name(@builtin(global_invocation_id))`. In the
//! source, binding 0 is the uniform slot of a dispatch, and binding k the k-th buffer of the entry.

use std::ffi::{c_char, c_int, c_void};

pub const ENGINE_VERSION: u32 = 2;

#[repr(C)]
pub struct Buffer {
    /// In bytes. `data` holds as many, or is null to start with zeros.
    pub size: usize,
    pub data: *const c_void,
    /// Whether the source declares it `read_write`.
    pub writable: c_int,
}

#[repr(C)]
pub struct Entry {
    pub name: *const c_char,
    pub name_len: usize,
    /// Positions in the list of buffers.
    pub buffers: *const u32,
    pub buffers_len: usize,
}

#[repr(C)]
pub struct Program {
    pub source: *const c_char,
    pub source_len: usize,
    pub buffers: *const Buffer,
    pub buffers_len: usize,
    pub entries: *const Entry,
    pub entries_len: usize,
    /// Bytes per uniform slot, at most 256.
    pub slot: usize,
}

/// Run an entry with `slot` of the uniforms on this many groups. Dispatches run one after another.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dispatch {
    pub entry: u32,
    pub slot: u32,
    pub groups: [u32; 3],
}

type Error = *mut c_char;

/// Functions of an engine. Those that can fail return 0 or -1 and leave a message in `error`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Engine {
    pub version: u32,
    /// Name of the chip and how it is driven.
    pub describe: unsafe extern "C" fn(out: *mut c_char, out_len: usize, error: Error, error_len: usize) -> c_int,
    pub create: unsafe extern "C" fn(*const Program, out: *mut *mut c_void, error: Error, error_len: usize) -> c_int,
    pub write: unsafe extern "C" fn(
        *mut c_void, buffer: u32, at: usize, data: *const c_void, len: usize, error: Error, error_len: usize,
    ) -> c_int,
    pub run: unsafe extern "C" fn(
        *mut c_void, slots: *const c_void, slots_len: usize, list: *const Dispatch, list_len: usize,
        error: Error, error_len: usize,
    ) -> c_int,
    /// Wait for everything before, and copy.
    pub read: unsafe extern "C" fn(
        *mut c_void, buffer: u32, at: usize, out: *mut c_void, len: usize, error: Error, error_len: usize,
    ) -> c_int,
    pub free: unsafe extern "C" fn(*mut c_void),
}
