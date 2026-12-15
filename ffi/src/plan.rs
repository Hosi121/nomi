//! Optional decoded operator storage. No weight or arena pointers are copied
//! into an operator. The header borrows the mapping and its own trailing slots.
use super::{QuantReader, execute_i8, quantized, status};
use core::{ffi::c_void, mem, ptr, slice};
use nomi::qgraph::{Model, Op};

const HEADER: usize = size_of::<Model<'_>>().next_multiple_of(align_of::<Op>());
const _: () = {
    assert!(align_of::<Op>() <= 16 && align_of::<Model<'_>>() <= 16);
    assert!(!mem::needs_drop::<Op>() && !mem::needs_drop::<Model<'_>>());
};

/// # Safety
/// The model must be readable and the output exclusive and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_plan_size(ptr: *const u8, len: usize, out: *mut usize) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return -1;
    }
    let count =
        match unsafe { quantized(ptr, len) }.and_then(|m| m.operation_count().map_err(status)) {
            Ok(n) => n,
            Err(e) => return e,
        };
    let Some(bytes) = count
        .checked_mul(size_of::<Op>())
        .and_then(|n| HEADER.checked_add(n))
        .filter(|&n| n <= isize::MAX as usize)
    else {
        return -4;
    };
    unsafe { out.write(bytes) };
    0
}

/// # Safety
/// Provide exclusive storage disjoint from the mapped pack. Both allocations
/// must remain stationary and immutable while the resulting plan is in use.
/// Never use the plan after a failed initialization.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_plan_init(
    ptr: *const u8,
    len: usize,
    storage: *mut c_void,
    bytes: usize,
) -> i32 {
    if storage.is_null() || storage.addr() & 15 != 0 || bytes > isize::MAX as usize {
        return -1;
    }
    let model = match unsafe { quantized(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    let Some(rest) = bytes.checked_sub(HEADER) else {
        return -3;
    };
    let count = rest / size_of::<Op>();
    // HEADER aligns the trailing array, and the rounded-down count stays
    // within the allocation. Initialize each enum before forming a slice.
    let slots = unsafe {
        let base = storage.byte_add(HEADER).cast::<Op>();
        for i in 0..count {
            base.add(i).write(Op::EMPTY);
        }
        slice::from_raw_parts_mut(base, count)
    };
    match model.prepare(slots) {
        Ok(plan) => {
            // The header is disjoint from the table borrowed by plan.
            unsafe { storage.cast::<Model<'_>>().write(plan) };
            0
        }
        Err(e) => status(e),
    }
}

unsafe fn get<'a>(storage: *const c_void) -> Option<&'a Model<'a>> {
    if storage.addr() & 15 != 0 {
        return None;
    }
    unsafe { storage.cast::<Model<'a>>().as_ref() }
}

/// # Safety
/// Pass a live, successfully initialized plan. Arena, reader and callback
/// obey the same rules as nomi_i8_run_from_reader and must preserve the plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_run_plan(
    storage: *const c_void,
    arena: *mut i8,
    bytes: usize,
    reader: *const QuantReader,
    after_op: Option<extern "C" fn()>,
) -> i32 {
    unsafe { run(ptr::null_mut(), storage, arena, bytes, reader, after_op) }
}

unsafe fn run(
    worker: *mut c_void,
    storage: *const c_void,
    arena: *mut i8,
    bytes: usize,
    reader: *const QuantReader,
    after_op: Option<extern "C" fn()>,
) -> i32 {
    let Some(plan) = (unsafe { get(storage) }) else {
        return -1;
    };
    if !reader.is_aligned() {
        return -1;
    }
    unsafe { execute_i8(worker, plan, arena, bytes, after_op, reader.as_ref()) }
}

/// # Safety
/// As for nomi_i8_run_plan, with an exclusively acquired worker or null.
/// An observer may only read each output during its callback.
#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_plan_dispatched(
    worker: *mut c_void,
    storage: *const c_void,
    arena: *mut i8,
    bytes: usize,
    reader: *const QuantReader,
    after_op: Option<extern "C" fn()>,
    observe: Option<extern "C" fn(*const i8, usize)>,
) -> i32 {
    if observe.is_some() {
        let Some(plan) = (unsafe { get(storage) }) else {
            return -1;
        };
        unsafe { super::observe_i8(worker, plan, arena, bytes, reader, observe) }
    } else {
        unsafe { run(worker, storage, arena, bytes, reader, after_op) }
    }
}
