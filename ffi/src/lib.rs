//! C interface for mapped FP32 model data in ESP-IDF.
#![cfg_attr(target_os = "none", no_std)]
use core::slice;
use nomi::{
    Error,
    graph::{Model, Span},
};

#[cfg(target_os = "none")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[repr(C)]
pub struct ModelInfo {
    arena_floats: u32,
    input_offset: u32,
    input_floats: u32,
    outputs: u32,
}

fn status(err: Error) -> i32 {
    match err {
        Error::InvalidModel => -2,
        Error::ScratchTooSmall { .. } => -3,
        _ => -4,
    }
}

// The caller owns the model mapping and keeps it alive for the entire call.
unsafe fn mapped<'a>(ptr: *const u8, len: usize) -> Result<Model<'a>, i32> {
    if ptr.is_null() || !ptr.cast::<u32>().is_aligned() || len > isize::MAX as usize {
        return Err(-1);
    }
    // SAFETY: caller guarantees a readable mapping of len bytes.
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    Model::load(bytes).map_err(status)
}

/// # Safety
/// The model pointer must reference len readable bytes; info must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_model_info(ptr: *const u8, len: usize, info: *mut ModelInfo) -> i32 {
    if info.is_null() || !info.is_aligned() {
        return -1;
    }
    let model = match unsafe { mapped(ptr, len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Span { start, len } = model.input();
    unsafe {
        info.write(ModelInfo {
            arena_floats: model.arena_elements() as u32,
            input_offset: start,
            input_floats: len,
            outputs: model.output_count() as u32,
        })
    };
    0
}

/// # Safety
/// The model mapping must remain readable, and both output pointers writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_output_span(
    ptr: *const u8,
    len: usize,
    index: u32,
    offset: *mut u32,
    count: *mut u32,
) -> i32 {
    if offset.is_null() || !offset.is_aligned() || count.is_null() || !count.is_aligned() {
        return -1;
    }
    let model = match unsafe { mapped(ptr, len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    match model.output(index as usize) {
        Ok(s) => {
            unsafe {
                offset.write(s.start);
                count.write(s.len);
            }
            0
        }
        Err(e) => status(e),
    }
}

/// # Safety
/// The model mapping must remain readable. Arena must reference arena_floats initialized,
/// writable FP32 values with exclusive access, disjoint from model data.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_run(
    ptr: *const u8,
    len: usize,
    arena: *mut f32,
    arena_floats: usize,
) -> i32 {
    unsafe { nomi_run_with_yield(ptr, len, arena, arena_floats, None) }
}

/// # Safety
/// The pointers have the same requirements as nomi_run. The callback must preserve
/// their validity and avoid accessing the arena until execution returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_run_with_yield(
    ptr: *const u8,
    len: usize,
    arena: *mut f32,
    arena_floats: usize,
    after_op: Option<extern "C" fn()>,
) -> i32 {
    if arena.is_null() || !arena.is_aligned() || arena_floats > (isize::MAX as usize) / 4 {
        return -1;
    }
    let model = match unsafe { mapped(ptr, len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let arena = unsafe { slice::from_raw_parts_mut(arena, arena_floats) };
    model
        .run_with(arena, || {
            if let Some(f) = after_op {
                f()
            }
        })
        .map_or_else(status, |_| 0)
}
