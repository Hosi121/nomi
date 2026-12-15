//! C interface for mapped model data in ESP-IDF.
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
unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], i32> {
    if ptr.is_null() || !ptr.cast::<u32>().is_aligned() || len > isize::MAX as usize {
        return Err(-1);
    }
    // SAFETY: caller guarantees a readable mapping of len bytes.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn mapped<'a>(ptr: *const u8, len: usize) -> Result<Model<'a>, i32> {
    Model::load(unsafe { bytes(ptr, len) }?).map_err(status)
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
    unsafe { nomi_run_with_callbacks(ptr, len, arena, arena_floats, after_op, None) }
}

/// # Safety
/// Same buffer and callback requirements as nomi_run_with_yield.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_run_with_callbacks(
    ptr: *const u8,
    len: usize,
    arena: *mut f32,
    arena_floats: usize,
    after_op: Option<extern "C" fn()>,
    checkpoint: Option<extern "C" fn()>,
) -> i32 {
    unsafe {
        nomi_run_from_reader(
            ptr,
            len,
            arena,
            arena_floats,
            core::ptr::null_mut(),
            None,
            after_op,
            checkpoint,
        )
    }
}

/// # Safety
/// Same mappings and hooks as nomi_run_with_callbacks. The reader must initialize
/// exactly count destination floats from the requested CHW element offset and
/// must not retain that slice or otherwise access the arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_run_from_reader(
    ptr: *const u8,
    len: usize,
    arena: *mut f32,
    arena_floats: usize,
    user: *mut core::ffi::c_void,
    reader: Option<unsafe extern "C" fn(*mut core::ffi::c_void, usize, *mut f32, usize) -> i32>,
    after_op: Option<extern "C" fn()>,
    checkpoint: Option<extern "C" fn()>,
) -> i32 {
    let hooks = Fp32Hooks {
        user,
        reader,
        after_op,
        checkpoint,
    };
    unsafe {
        run_fp32(
            ptr,
            len,
            arena,
            arena_floats,
            &hooks,
            &nomi::conv::SerialPlanes,
        )
    }
}

#[derive(Default)]
#[repr(C)]
pub struct Fp32Hooks {
    user: *mut core::ffi::c_void,
    reader: Option<unsafe extern "C" fn(*mut core::ffi::c_void, usize, *mut f32, usize) -> i32>,
    after_op: Option<extern "C" fn()>,
    checkpoint: Option<extern "C" fn()>,
}

/// # Safety
/// Same model and arena contract as nomi_run_from_reader. The component holds
/// the live worker lock; any non-null hooks pointer covers this complete struct.
#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_fp32_run_dispatched(
    worker: *mut core::ffi::c_void,
    ptr: *const u8,
    len: usize,
    arena: *mut f32,
    arena_floats: usize,
    hooks: *const Fp32Hooks,
) -> i32 {
    let default = Fp32Hooks::default();
    let hooks = unsafe { hooks.as_ref() }.unwrap_or(&default);
    unsafe {
        run_fp32(
            ptr,
            len,
            arena,
            arena_floats,
            hooks,
            &rows::DeviceRows::from_raw(worker),
        )
    }
}

unsafe fn run_fp32(
    ptr: *const u8,
    len: usize,
    arena: *mut f32,
    arena_floats: usize,
    hooks: &Fp32Hooks,
    executor: &dyn nomi::conv::PlaneExecutor,
) -> i32 {
    if arena.is_null() || !arena.is_aligned() || arena_floats > isize::MAX as usize / 4 {
        return -1;
    }
    let model = match unsafe { mapped(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    let arena = unsafe { slice::from_raw_parts_mut(arena, arena_floats) };
    let done = || {
        if let Some(f) = hooks.after_op {
            f()
        }
    };
    let tick = || {
        if let Some(f) = hooks.checkpoint {
            f()
        }
    };
    let result = match hooks.reader {
        Some(read) => model.run_from_reader_scheduled(
            arena,
            |offset, dest| {
                if unsafe { read(hooks.user, offset, dest.as_mut_ptr(), dest.len()) } == 0 {
                    Ok(())
                } else {
                    Err(Error::ReadFailed)
                }
            },
            done,
            tick,
            executor,
        ),
        None => model.run_scheduled(arena, done, tick, executor),
    };
    result.map_or_else(status, |_| 0)
}

#[repr(C)]
pub struct QuantModelInfo {
    arena_bytes: u32,
    input_offset: u32,
    input_bytes: u32,
    input_exponent: i32,
    outputs: u32,
}

unsafe fn quantized<'a>(ptr: *const u8, len: usize) -> Result<nomi::qgraph::Model<'a>, i32> {
    nomi::qgraph::Model::load(unsafe { bytes(ptr, len) }?).map_err(status)
}

/// # Safety
/// The model mapping must remain readable. The info pointer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_info(
    ptr: *const u8,
    len: usize,
    info: *mut QuantModelInfo,
) -> i32 {
    if info.is_null() || !info.is_aligned() {
        return -1;
    }
    let m = match unsafe { quantized(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    let (s, e) = m.input();
    unsafe {
        info.write(QuantModelInfo {
            arena_bytes: m.arena_bytes() as u32,
            input_offset: s.start,
            input_bytes: s.len,
            input_exponent: e,
            outputs: m.output_count() as u32,
        })
    };
    0
}

/// # Safety
/// The model mapping must remain readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_is_stateful(ptr: *const u8, len: usize) -> i32 {
    match unsafe { quantized(ptr, len) } {
        Ok(m) => i32::from(m.is_stateful()),
        Err(e) => e,
    }
}

/// # Safety
/// As for nomi_i8_run: initialized, exclusive arena bytes disjoint from the pack.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_reset_state(
    ptr: *const u8,
    len: usize,
    arena: *mut i8,
    arena_bytes: usize,
) -> i32 {
    if arena.is_null() || arena_bytes > isize::MAX as usize {
        return -1;
    }
    let m = match unsafe { quantized(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    let arena = unsafe { slice::from_raw_parts_mut(arena, arena_bytes) };
    m.reset_state(arena).map_or_else(status, |()| 0)
}

/// Returns the storage width of the resident or streamed input (-1) or a graph output.
///
/// # Safety
/// The model mapping must remain readable and width must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_quant_element_bytes(
    ptr: *const u8,
    len: usize,
    index: i32,
    width: *mut u32,
) -> i32 {
    if width.is_null() || !width.is_aligned() || index < -1 {
        return -1;
    }
    let model = match unsafe { quantized(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    let result = if index == -1 {
        Ok(model.input_element_bytes())
    } else {
        model.output_element_bytes(index as usize)
    };
    match result {
        Ok(n) => {
            unsafe { width.write(n as u32) };
            0
        }
        Err(e) => status(e),
    }
}

/// # Safety
/// The model must remain readable and count must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_input_bytes(ptr: *const u8, len: usize, count: *mut u32) -> i32 {
    if count.is_null() || !count.is_aligned() {
        return -1;
    }
    match unsafe { quantized(ptr, len) } {
        Ok(model) => {
            unsafe { count.write(model.input_bytes()) };
            0
        }
        Err(e) => e,
    }
}

#[repr(C)]
pub struct QuantReader {
    user: *mut core::ffi::c_void,
    read: Option<extern "C" fn(*mut core::ffi::c_void, usize, *mut i8, usize) -> i32>,
}

/// # Safety
/// As for nomi_i8_run. A live reader may fill only the requested destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_run_from_reader(
    ptr: *const u8,
    len: usize,
    arena: *mut i8,
    arena_bytes: usize,
    reader: *const QuantReader,
    after_op: Option<extern "C" fn()>,
) -> i32 {
    if reader.is_null() || !reader.is_aligned() {
        return -1;
    }
    unsafe {
        run_i8(
            core::ptr::null_mut(),
            ptr,
            len,
            arena,
            arena_bytes,
            after_op,
            reader.as_ref(),
        )
    }
}
/// # Safety
/// The mapping must remain readable. All three output pointers must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_output(
    ptr: *const u8,
    len: usize,
    index: u32,
    offset: *mut u32,
    count: *mut u32,
    exponent: *mut i32,
) -> i32 {
    if offset.is_null()
        || !offset.is_aligned()
        || count.is_null()
        || !count.is_aligned()
        || exponent.is_null()
        || !exponent.is_aligned()
    {
        return -1;
    }
    let m = match unsafe { quantized(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    match m.output(index as usize) {
        Ok((s, e)) => {
            unsafe {
                offset.write(s.start);
                count.write(s.len);
                exponent.write(e);
            }
            0
        }
        Err(e) => status(e),
    }
}

/// # Safety
/// The model mapping must remain readable. Arena must reference exclusive initialized bytes
/// disjoint from the mapping. The optional callback must preserve these conditions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_run(
    ptr: *const u8,
    len: usize,
    arena: *mut i8,
    arena_bytes: usize,
    after_op: Option<extern "C" fn()>,
) -> i32 {
    unsafe {
        run_i8(
            core::ptr::null_mut(),
            ptr,
            len,
            arena,
            arena_bytes,
            after_op,
            None,
        )
    }
}

#[cfg(feature = "esp-dual-core")]
use nomi_esp_dispatch as rows;

/// # Safety
/// Called by the ESP-IDF component with an exclusively acquired, live worker.
/// The model, arena and callback follow the same contract as nomi_i8_run.
#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_run_dispatched(
    worker: *mut core::ffi::c_void,
    ptr: *const u8,
    len: usize,
    arena: *mut i8,
    arena_bytes: usize,
    after_op: Option<extern "C" fn()>,
    reader: *const QuantReader,
) -> i32 {
    if !reader.is_null() && !reader.is_aligned() {
        return -1;
    }
    unsafe {
        run_i8(
            worker,
            ptr,
            len,
            arena,
            arena_bytes,
            after_op,
            reader.as_ref(),
        )
    }
}

fn quant_backend() -> impl nomi::qgraph::BlockKernel + Sync {
    #[cfg(all(
        feature = "esp-pie",
        any(target_arch = "xtensa", target_arch = "riscv32")
    ))]
    let backend = pie::Pie;
    #[cfg(not(all(
        feature = "esp-pie",
        any(target_arch = "xtensa", target_arch = "riscv32")
    )))]
    let backend = nomi::qgraph::Portable;
    backend
}

fn quant_read(
    reader: &QuantReader,
) -> Option<impl FnMut(usize, &mut [i8]) -> Result<(), Error> + '_> {
    let read = reader.read?;
    Some(move |at, dst: &mut [i8]| {
        if read(reader.user, at, dst.as_mut_ptr(), dst.len()) == 0 {
            Ok(())
        } else {
            Err(Error::ReadFailed)
        }
    })
}

/// # Safety
/// The mapping, arena and reader follow nomi_i8_run_from_reader. The worker
/// must be null or exclusively acquired. observe only borrows its input until
/// it returns and may not mutate it or reenter this worker.
#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_i8_observe_dispatched(
    worker: *mut core::ffi::c_void,
    ptr: *const u8,
    len: usize,
    arena: *mut i8,
    arena_bytes: usize,
    reader: *const QuantReader,
    observe: Option<extern "C" fn(*const i8, usize)>,
) -> i32 {
    let model = match unsafe { quantized(ptr, len) } {
        Ok(model) => model,
        Err(e) => return e,
    };
    unsafe { observe_i8(worker, &model, arena, arena_bytes, reader, observe) }
}

#[cfg(feature = "esp-dual-core")]
unsafe fn observe_i8(
    worker: *mut core::ffi::c_void,
    model: &nomi::qgraph::Model<'_>,
    arena: *mut i8,
    arena_bytes: usize,
    reader: *const QuantReader,
    observe: Option<extern "C" fn(*const i8, usize)>,
) -> i32 {
    if reader.is_null()
        || !reader.is_aligned()
        || arena.is_null()
        || arena_bytes > isize::MAX as usize
    {
        return -1;
    }
    let (Some(read), Some(observe)) = (quant_read(unsafe { &*reader }), observe) else {
        return -1;
    };
    let arena = unsafe { slice::from_raw_parts_mut(arena, arena_bytes) };
    let rows = unsafe { rows::DeviceRows::from_raw(worker) };
    model
        .run_observed(
            arena,
            read,
            |output| {
                observe(output.as_ptr(), output.len());
                Ok(())
            },
            &quant_backend(),
            &rows,
        )
        .map_or_else(status, |_| 0)
}

unsafe fn run_i8(
    _worker: *mut core::ffi::c_void,
    ptr: *const u8,
    len: usize,
    arena: *mut i8,
    arena_bytes: usize,
    after_op: Option<extern "C" fn()>,
    reader: Option<&QuantReader>,
) -> i32 {
    let m = match unsafe { quantized(ptr, len) } {
        Ok(m) => m,
        Err(e) => return e,
    };
    unsafe { execute_i8(_worker, &m, arena, arena_bytes, after_op, reader) }
}

unsafe fn execute_i8(
    _worker: *mut core::ffi::c_void,
    m: &nomi::qgraph::Model<'_>,
    arena: *mut i8,
    arena_bytes: usize,
    after_op: Option<extern "C" fn()>,
    reader: Option<&QuantReader>,
) -> i32 {
    if arena.is_null() || arena_bytes > isize::MAX as usize {
        return -1;
    }
    let backend = quant_backend();
    let arena = unsafe { slice::from_raw_parts_mut(arena, arena_bytes) };
    let completed = || {
        if let Some(f) = after_op {
            f();
        }
    };
    #[cfg(feature = "esp-dual-core")]
    let rows = unsafe { rows::DeviceRows::from_raw(_worker) };
    #[cfg(not(feature = "esp-dual-core"))]
    let rows = nomi::qgraph::Serial;
    let result = if let Some(reader) = reader {
        let Some(read) = quant_read(reader) else {
            return -1;
        };
        m.run_from_reader_scheduled(arena, read, completed, &backend, &rows)
    } else {
        m.run_scheduled(arena, completed, &backend, &rows)
    };
    result.map_or_else(status, |_| 0)
}
mod llm;
#[cfg(all(
    feature = "esp-pie",
    any(target_arch = "xtensa", target_arch = "riscv32")
))]
mod pie;
mod plan;

#[cfg(feature = "video")]
mod video;
