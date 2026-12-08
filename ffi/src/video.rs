//! Opaque, caller-allocated state for adjacent FP32 video windows.
use super::{Fp32Hooks, mapped, status};
use core::{mem, slice};
use nomi::{Error, conv::PlaneExecutor, graph::VideoWindows};

pub struct WindowState(VideoWindows<'static>);
// Public C callers use eight-byte alignment on both ESP targets.
const _: () = assert!(mem::align_of::<WindowState>() <= 8);

/// # Safety
/// The mapping must be readable and both output pointers valid, aligned and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_video_sizes(
    ptr: *const u8,
    len: usize,
    frames: usize,
    state_bytes: *mut usize,
    cache_floats: *mut usize,
) -> i32 {
    if state_bytes.is_null()
        || !state_bytes.is_aligned()
        || cache_floats.is_null()
        || !cache_floats.is_aligned()
    {
        return -1;
    }
    let result =
        unsafe { mapped(ptr, len) }.and_then(|m| m.video_cache_elements(frames).map_err(status));
    match result {
        Ok(count) => {
            unsafe {
                state_bytes.write(mem::size_of::<WindowState>());
                cache_floats.write(count);
            }
            0
        }
        Err(e) => e,
    }
}

/// # Safety
/// Provide aligned, disjoint state storage, immutable model mapping and exclusive
/// initialized cache. Keep all three live for every subsequent use of the state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_video_init(
    state: *mut WindowState,
    state_bytes: usize,
    ptr: *const u8,
    len: usize,
    frames: usize,
    cache: *mut f32,
    cache_floats: usize,
) -> i32 {
    if state.is_null()
        || !state.is_aligned()
        || cache.is_null()
        || !cache.is_aligned()
        || cache_floats > isize::MAX as usize / 4
    {
        return -1;
    }
    if state_bytes < mem::size_of::<WindowState>() {
        return -3;
    }
    let result = unsafe { mapped(ptr, len) }.and_then(|model| {
        model
            .video_windows(frames, unsafe {
                slice::from_raw_parts_mut(cache, cache_floats)
            })
            .map_err(status)
    });
    match result {
        Ok(windows) => {
            unsafe {
                state.write(WindowState(windows));
            }
            0
        }
        Err(e) => e,
    }
}

/// # Safety
/// State must be an exclusively accessible initialized session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_video_reset(state: *mut WindowState) {
    if !state.is_null() && state.is_aligned() {
        unsafe {
            (*state).0.reset();
        }
    }
}

unsafe fn run(
    state: *mut WindowState,
    start: u64,
    arena: *mut f32,
    capacity: usize,
    hooks: *const Fp32Hooks,
    executor: &dyn PlaneExecutor,
) -> i32 {
    if state.is_null()
        || !state.is_aligned()
        || arena.is_null()
        || !arena.is_aligned()
        || capacity > isize::MAX as usize / 4
        || hooks.is_null()
        || !hooks.is_aligned()
    {
        return -1;
    }
    let hooks = unsafe { &*hooks };
    let Some(read) = hooks.reader else {
        return -1;
    };
    let result = unsafe { &mut *state }.0.run(
        start,
        unsafe { slice::from_raw_parts_mut(arena, capacity) },
        |offset, dest| {
            if unsafe { read(hooks.user, offset, dest.as_mut_ptr(), dest.len()) } == 0 {
                Ok(())
            } else {
                Err(Error::ReadFailed)
            }
        },
        || {
            if let Some(f) = hooks.after_op {
                f()
            }
        },
        || {
            if let Some(f) = hooks.checkpoint {
                f()
            }
        },
        executor,
    );
    result.map_or_else(status, |()| 0)
}

/// # Safety
/// State must be initialized and exclusive. Arena and hooks have the same
/// contracts as nomi_run_from_reader, disjoint from the session and cache.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_video_run(
    state: *mut WindowState,
    start: u64,
    arena: *mut f32,
    capacity: usize,
    hooks: *const Fp32Hooks,
) -> i32 {
    unsafe {
        run(
            state,
            start,
            arena,
            capacity,
            hooks,
            &nomi::conv::SerialPlanes,
        )
    }
}

/// # Safety
/// Same requirements as nomi_video_run. The ESP component holds the worker lock.
#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_video_run_dispatched(
    worker: *mut core::ffi::c_void,
    state: *mut WindowState,
    start: u64,
    arena: *mut f32,
    capacity: usize,
    hooks: *const Fp32Hooks,
) -> i32 {
    unsafe {
        run(
            state,
            start,
            arena,
            capacity,
            hooks,
            &super::rows::DeviceRows::from_raw(worker),
        )
    }
}
