//! Bounded-memory decoder API. All application-owned buffers live for the call.
use super::{bytes, status};
use core::{ffi::c_void, slice};
use nomi::{
    Error,
    llm::{Config, Decoder, KvPrecision, Llama, Weights},
    stream::{HEADER_BYTES, Header, Layout, MappedWeights, ReadAt, StreamWeights},
};

#[repr(C)]
pub struct LmInfo {
    file_bytes: u64,
    arena_floats: u32,
    kv_floats: u32,
    vocab: u32,
}
#[repr(C)]
pub struct LmSource {
    file_bytes: u64,
    user: *mut c_void,
    read_at: Option<unsafe extern "C" fn(*mut c_void, u64, *mut u8, usize) -> i32>,
}
#[repr(C)]
pub struct LmBuffers {
    arena: *mut f32,
    arena_floats: usize,
    io: *mut u8,
    io_bytes: usize,
}
#[repr(C)]
pub struct LmBatch {
    tokens: usize,
    scratch: *mut f32,
    scratch_floats: usize,
}

/// # Safety
/// Header contains 64 readable bytes and dest is writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_prefill_space(
    header: *const u8,
    tokens: u32,
    dest: *mut u32,
) -> i32 {
    if header.is_null() || dest.is_null() || !dest.is_aligned() {
        return -1;
    }
    let header = unsafe { &*header.cast::<[u8; HEADER_BYTES]>() };
    let n = match Header::decode(header).and_then(|h| h.config.batch_elements(tokens as usize)) {
        Ok(n) => n,
        Err(e) => return status(e),
    };
    let Ok(n) = u32::try_from(if tokens == 1 { 0 } else { n }) else {
        return -4;
    };
    unsafe { dest.write(n) };
    0
}

#[repr(C)]
pub struct Generation {
    prompt: *const u32,
    prompt_tokens: usize,
    new_tokens: usize,
    user: *mut c_void,
    emit: Option<unsafe extern "C" fn(*mut c_void, u32, *const f32, usize) -> i32>,
}

#[repr(C)]
pub struct LogitTiles {
    rows: usize,
    visit: Option<unsafe extern "C" fn(*mut c_void, usize, *const f32, usize) -> i32>,
}

fn kv_precision(flag: u32) -> Result<KvPrecision, i32> {
    match flag {
        0 => Ok(KvPrecision::F32),
        1 => Ok(KvPrecision::Bf16),
        _ => Err(-1),
    }
}

unsafe fn info(
    c: Config,
    size: u64,
    context: u32,
    dest: *mut LmInfo,
    kv_precision: KvPrecision,
    rows: usize,
) -> Result<(), i32> {
    if dest.is_null() || !dest.is_aligned() {
        return Err(-1);
    }
    let n = c
        .workspace(
            context as usize,
            kv_precision,
            if rows == 0 { c.vocab } else { rows },
        )
        .map_err(status)?;
    let kv = c.kv_elements(context as usize).map_err(status)?;
    let value = LmInfo {
        file_bytes: size,
        arena_floats: n.try_into().map_err(|_| -4)?,
        kv_floats: (if kv_precision == KvPrecision::F32 {
            kv
        } else {
            kv.div_ceil(2)
        })
        .try_into()
        .map_err(|_| -4)?,
        vocab: c.vocab.try_into().map_err(|_| -4)?,
    };
    unsafe { dest.write(value) };
    Ok(())
}

/// # Safety
/// Header points to at least 64 readable bytes. Output is writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_info(header: *const u8, context: u32, dest: *mut LmInfo) -> i32 {
    unsafe { nomi_lm_info_kv(header, context, dest, 0) }
}

/// # Safety
/// The pointer requirements are the same as nomi_lm_info.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_info_kv(
    header: *const u8,
    context: u32,
    dest: *mut LmInfo,
    kv: u32,
) -> i32 {
    unsafe { nomi_lm_info_tiled(header, context, dest, kv, 0) }
}

/// # Safety
/// Same as nomi_lm_info. Zero rows selects the full vocabulary.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_info_tiled(
    header: *const u8,
    context: u32,
    dest: *mut LmInfo,
    kv: u32,
    rows: usize,
) -> i32 {
    let precision = match kv_precision(kv) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if header.is_null() {
        return -1;
    }
    let header = unsafe { &*header.cast::<[u8; HEADER_BYTES]>() };
    let layout = match Header::decode(header).and_then(Layout::new) {
        Ok(l) => l,
        Err(e) => return status(e),
    };
    unsafe {
        info(
            layout.header().config,
            layout.size(),
            context,
            dest,
            precision,
            rows,
        )
    }
    .map_or_else(|e| e, |_| 0)
}

/// # Safety
/// The entire aligned checkpoint is readable and output is writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_v0_info(
    ptr: *const u8,
    len: usize,
    context: u32,
    dest: *mut LmInfo,
) -> i32 {
    let data = match unsafe { bytes(ptr, len) } {
        Ok(data) => data,
        Err(e) => return e,
    };
    let m = match Llama::load_v0(data) {
        Ok(m) => m,
        Err(e) => return status(e),
    };
    unsafe { info(m.config(), len as u64, context, dest, KvPrecision::F32, 0) }
        .map_or_else(|e| e, |_| 0)
}

impl ReadAt for &LmSource {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        let read = self.read_at.ok_or(Error::ReadFailed)?;
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or(Error::SizeOverflow)?;
        if end > self.file_bytes {
            return Err(Error::Length);
        }
        if unsafe { read(self.user, offset, dst.as_mut_ptr(), dst.len()) } != 0 {
            return Err(Error::ReadFailed);
        }
        Ok(())
    }
}

#[cfg(feature = "esp-dual-core")]
#[repr(C)]
pub(crate) struct LmTail {
    data: *const u8,
    bytes: usize,
    progress: Option<unsafe extern "C" fn(*mut c_void, usize)>,
}

#[cfg(feature = "esp-dual-core")]
struct Pipeline<'a, const CACHED: bool> {
    source: &'a LmSource,
    worker: crate::rows::DeviceRows,
    tail: &'a [u8],
    progress: Option<unsafe extern "C" fn(*mut c_void, usize)>,
}

#[cfg(feature = "esp-dual-core")]
impl<const CACHED: bool> ReadAt for Pipeline<'_, CACHED> {
    fn resident_tail(&self) -> Option<(&[u8], &dyn nomi::conv::PlaneExecutor)> {
        (CACHED && !self.tail.is_empty()).then_some((self.tail, &self.worker))
    }

    fn resident_progress(&self, bytes: usize) {
        if let Some(progress) = self.progress {
            // SAFETY: the caller owns the source and its callbacks until generation returns.
            unsafe { progress(self.source.user, bytes) };
        }
    }

    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        self.source.read_at(offset, dst)
    }

    fn overlap_reads(&self) -> bool {
        true
    }

    fn read_and_share(
        &mut self,
        offset: u64,
        dst: &mut [u8],
        remote: &mut (dyn FnMut() + Send),
        local: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        self.worker.overlap(remote, || {
            self.source.read_at(offset, dst)?;
            local();
            Ok(())
        })
    }

    fn read_while(
        &mut self,
        offset: u64,
        dst: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        self.worker
            .overlap(consume, || self.source.read_at(offset, dst))
    }
}

/// # Safety
/// The source and the cached last bytes of its file must remain readable
/// throughout this call. The destination must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_read_cached_tail(
    source: *const LmSource,
    tail: *const u8,
    tail_bytes: usize,
    offset: u64,
    dest: *mut u8,
    len: usize,
) -> i32 {
    if source.is_null()
        || !source.is_aligned()
        || tail_bytes > isize::MAX as usize
        || len > isize::MAX as usize
        || (tail_bytes != 0 && tail.is_null())
        || (len != 0 && dest.is_null())
    {
        return -1;
    }
    let mut source = unsafe { &*source };
    let tail = if tail_bytes == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(tail, tail_bytes) }
    };
    let dest = if len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(dest, len) }
    };
    let size = source.file_bytes;
    nomi::stream::read_cached_tail(&mut source, size, tail, offset, dest)
        .map_or_else(status, |()| 0)
}

unsafe fn generate(
    w: impl Weights,
    b: &LmBuffers,
    g: &Generation,
    batch: Option<&LmBatch>,
    kv: KvPrecision,
    tiles: Option<&LogitTiles>,
) -> Result<(), i32> {
    if b.arena.is_null()
        || !b.arena.is_aligned()
        || b.arena_floats > isize::MAX as usize / 4
        || g.prompt.is_null()
        || !g.prompt.is_aligned()
        || g.prompt_tokens == 0
        || g.prompt_tokens > isize::MAX as usize / 4
        || g.new_tokens == 0
    {
        return Err(-1);
    }
    let emit = g.emit.ok_or(-1)?;
    let context = g.prompt_tokens.checked_add(g.new_tokens - 1).ok_or(-4)?;
    let arena = unsafe { slice::from_raw_parts_mut(b.arena, b.arena_floats) };
    let prompt = unsafe { slice::from_raw_parts(g.prompt, g.prompt_tokens) };
    let rows = tiles.map_or(w.config().vocab, |t| t.rows);
    let mut decoder = Decoder::with_logit_rows(w, context, arena, kv, rows).map_err(status)?;
    let (batch, scratch) = if let Some(b) = batch {
        if b.tokens < 2
            || b.scratch.is_null()
            || !b.scratch.is_aligned()
            || b.scratch_floats > isize::MAX as usize / 4
        {
            return Err(-1);
        }
        (b.tokens, unsafe {
            slice::from_raw_parts_mut(b.scratch, b.scratch_floats)
        })
    } else {
        (1, &mut [][..])
    };
    let mut previous = 0u32;
    for i in 0..g.new_tokens {
        let ids = if i == 0 {
            prompt
        } else {
            core::slice::from_ref(&previous)
        };
        let (best, ptr, n) = if let Some(tiles) = tiles {
            let (mut best, mut score) = (0, 0.);
            decoder
                .visit_logits(ids, batch, scratch, |first, logits| {
                    for (j, &v) in logits.iter().enumerate() {
                        if first + j == 0 || v > score {
                            best = (first + j) as u32;
                            score = v;
                        }
                    }
                    if let Some(visit) = tiles.visit
                        && unsafe { visit(g.user, first, logits.as_ptr(), logits.len()) } != 0
                    {
                        return Err(Error::ReadFailed);
                    }
                    Ok(())
                })
                .map_err(status)?;
            (best, core::ptr::null(), 0)
        } else {
            let logits = decoder
                .prefill_batched(ids, batch, scratch)
                .map_err(status)?;
            let mut best = 0;
            for j in 1..logits.len() {
                if logits[j] > logits[best] {
                    best = j;
                }
            }
            (best as u32, logits.as_ptr(), logits.len())
        };
        if unsafe { emit(g.user, best, ptr, n) } != 0 {
            break;
        }
        previous = best;
    }
    Ok(())
}

/// # Safety
/// All three structs and the prompt must be readable. Arena and I/O memory
/// must be initialized, exclusive and disjoint from all input data. read_at
/// fills exactly the requested bytes on success. emit only borrows the logits
/// during the callback. Both callbacks preserve all borrowed memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_generate(
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
) -> i32 {
    unsafe { nomi_lm_generate_batched(source, b, g, core::ptr::null()) }
}

/// # Safety
/// All nomi_lm_generate pointer requirements apply. A non-null batch must
/// describe a disjoint, initialized scratch slice with exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_generate_batched(
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
) -> i32 {
    unsafe { nomi_lm_generate_with_kv(source, b, g, batch, 0) }
}

/// # Safety
/// All pointers and callbacks follow nomi_lm_generate_batched. Use the same
/// cache precision when querying the required arena size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_generate_with_kv(
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
) -> i32 {
    unsafe { nomi_lm_generate_tiled(source, b, g, batch, kv, core::ptr::null()) }
}

/// # Safety
/// All pointers follow nomi_lm_generate_with_kv. A non-null tile descriptor is
/// readable. Its callback only borrows each logit slice while it executes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_generate_tiled(
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
) -> i32 {
    unsafe { stream_generation(source, b, g, batch, kv, tiles, |s| s) }
}

#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn nomi_lm_generate_dispatched(
    worker: *mut c_void,
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
) -> i32 {
    // Keep the cache-specific kernels out of streaming-only applications.
    unsafe {
        stream_generation(source, b, g, batch, kv, tiles, |source| Pipeline::<false> {
            source,
            worker: crate::rows::DeviceRows::from_raw(worker),
            tail: &[],
            progress: None,
        })
    }
}

#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn nomi_lm_generate_cached_dispatched(
    worker: *mut c_void,
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
    tail: *const LmTail,
) -> i32 {
    let (tail, progress) = if tail.is_null() {
        (&[][..], None)
    } else {
        if !tail.is_aligned() || source.is_null() || !source.is_aligned() {
            return -1;
        }
        let t = unsafe { &*tail };
        if t.data.is_null()
            || t.bytes > isize::MAX as usize
            || t.bytes as u64 > unsafe { (*source).file_bytes }
        {
            return -1;
        }
        // This is a byte slice, including when the cache starts mid-block.
        (
            unsafe { slice::from_raw_parts(t.data, t.bytes) },
            t.progress,
        )
    };
    unsafe {
        stream_generation(source, b, g, batch, kv, tiles, |source| Pipeline::<true> {
            source,
            worker: crate::rows::DeviceRows::from_raw(worker),
            tail,
            progress,
        })
    }
}

unsafe fn stream_generation<'a, R: ReadAt>(
    source: *const LmSource,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
    reader: impl FnOnce(&'a LmSource) -> R,
) -> i32 {
    if !tiles.is_null() && !tiles.is_aligned() {
        return -1;
    }

    let precision = match kv_precision(kv) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if !batch.is_null() && !batch.is_aligned() {
        return -1;
    }
    if source.is_null()
        || !source.is_aligned()
        || b.is_null()
        || !b.is_aligned()
        || g.is_null()
        || !g.is_aligned()
    {
        return -1;
    }
    let (source, b, g) = unsafe { (&*source, &*b, &*g) };
    if b.io.is_null() || b.io_bytes > isize::MAX as usize || source.read_at.is_none() {
        return -1;
    }
    let w = match StreamWeights::open(reader(source), source.file_bytes, unsafe {
        slice::from_raw_parts_mut(b.io, b.io_bytes)
    }) {
        Ok(w) => w,
        Err(e) => return status(e),
    };
    unsafe { generate(w, b, g, batch.as_ref(), precision, tiles.as_ref()) }
        .map_or_else(|e| e, |_| 0)
}

/// # Safety
/// The mapped checkpoint remains readable. The other pointers and callbacks
/// follow nomi_lm_generate_with_kv; buffers.io is unused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_generate_mapped(
    ptr: *const u8,
    len: usize,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
) -> i32 {
    unsafe { nomi_lm_generate_mapped_tiled(ptr, len, b, g, batch, kv, core::ptr::null()) }
}

/// # Safety
/// All pointers follow nomi_lm_generate_mapped. A non-null tile descriptor is
/// readable. Its callback only borrows each logit slice while it executes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_lm_generate_mapped_tiled(
    ptr: *const u8,
    len: usize,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
) -> i32 {
    unsafe { mapped_generation(&nomi::conv::SerialPlanes, ptr, len, b, g, batch, kv, tiles) }
}

#[cfg(feature = "esp-dual-core")]
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn nomi_lm_generate_mapped_dispatched(
    worker: *mut core::ffi::c_void,
    ptr: *const u8,
    len: usize,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
) -> i32 {
    unsafe {
        mapped_generation(
            &crate::rows::DeviceRows::from_raw(worker),
            ptr,
            len,
            b,
            g,
            batch,
            kv,
            tiles,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn mapped_generation(
    executor: &dyn nomi::conv::PlaneExecutor,
    ptr: *const u8,
    len: usize,
    b: *const LmBuffers,
    g: *const Generation,
    batch: *const LmBatch,
    kv: u32,
    tiles: *const LogitTiles,
) -> i32 {
    if !tiles.is_null() && !tiles.is_aligned() {
        return -1;
    }

    if b.is_null()
        || !b.is_aligned()
        || g.is_null()
        || !g.is_aligned()
        || (!batch.is_null() && !batch.is_aligned())
    {
        return -1;
    }
    let mapping = match unsafe { bytes(ptr, len) } {
        Ok(s) => s,
        Err(e) => return e,
    };
    let precision = match kv_precision(kv) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let m = match MappedWeights::mapped_scheduled(mapping, executor) {
        Ok(m) => m,
        Err(e) => return status(e),
    };
    unsafe { generate(m, &*b, &*g, batch.as_ref(), precision, tiles.as_ref()) }
        .map_or_else(|e| e, |_| 0)
}

/// # Safety
/// The aligned checkpoint is readable and the input structs, arena, prompt and
/// emit callback follow nomi_lm_generate's requirements. The I/O buffer is unused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_v0_generate(
    ptr: *const u8,
    len: usize,
    b: *const LmBuffers,
    g: *const Generation,
) -> i32 {
    if b.is_null() || !b.is_aligned() || g.is_null() || !g.is_aligned() {
        return -1;
    }
    let data = match unsafe { bytes(ptr, len) } {
        Ok(data) => data,
        Err(e) => return e,
    };
    let m = match Llama::load_v0(data) {
        Ok(m) => m,
        Err(e) => return status(e),
    };
    unsafe { generate(&m, &*b, &*g, None, KvPrecision::F32, None) }.map_or_else(|e| e, |_| 0)
}

/// # Safety
/// Source describes readable storage. dest is writable, initialized and disjoint,
/// and written is a separate writable size_t.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_bpe_read_piece(
    source: *const LmSource,
    token: u32,
    dest: *mut u8,
    capacity: usize,
    written: *mut usize,
) -> i32 {
    if source.is_null()
        || !source.is_aligned()
        || dest.is_null()
        || capacity > isize::MAX as usize
        || written.is_null()
        || !written.is_aligned()
    {
        return -1;
    }
    let mut r = unsafe { &*source };
    let buf = unsafe { slice::from_raw_parts_mut(dest, capacity) };
    let size = r.file_bytes;
    match nomi::tokenizer::StoredVocab::open(&mut r, size)
        .and_then(|v| v.read_piece(&mut r, token, buf))
    {
        Ok(n) => {
            unsafe { written.write(n) };
            0
        }
        Err(e) => status(e),
    }
}

/// # Safety
/// Source and its callback remain valid during this call. The writer may borrow
/// each byte slice only until it returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_bpe_stream_piece(
    source: *const LmSource,
    token: u32,
    user: *mut c_void,
    write: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize) -> i32>,
) -> i32 {
    if source.is_null() || !source.is_aligned() {
        return -1;
    }
    let Some(write) = write else { return -1 };
    let mut source = unsafe { &*source };
    let size = source.file_bytes;
    let vocab = match nomi::tokenizer::StoredVocab::open(&mut source, size) {
        Ok(vocab) => vocab,
        Err(e) => return status(e),
    };
    if token == vocab.eos() {
        return 1;
    }
    vocab
        .visit_piece(&mut source, token, &mut [0; 128], |bytes| {
            if unsafe { write(user, bytes.as_ptr(), bytes.len()) } == 0 {
                Ok(())
            } else {
                Err(Error::ReadFailed)
            }
        })
        .map_or_else(status, |_| 0)
}

/// # Safety
/// mapping is readable and four-byte aligned. text is a readable UTF-8 buffer
/// of text_len bytes. ids and scratch are initialized and writable to capacity
/// elements each. All writable pointers are mutually disjoint from other inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_bpe_encode(
    mapping: *const u8,
    len: usize,
    text: *const u8,
    text_len: usize,
    ids: *mut u32,
    scratch: *mut u16,
    capacity: usize,
    written: *mut usize,
) -> i32 {
    if text.is_null()
        || text_len > isize::MAX as usize
        || ids.is_null()
        || !ids.is_aligned()
        || scratch.is_null()
        || !scratch.is_aligned()
        || capacity > isize::MAX as usize / 4
        || written.is_null()
        || !written.is_aligned()
    {
        return -1;
    }
    let mapping = match unsafe { bytes(mapping, len) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let Ok(text) = core::str::from_utf8(unsafe { slice::from_raw_parts(text, text_len) }) else {
        return -2;
    };
    let out = unsafe { slice::from_raw_parts_mut(ids, capacity) };
    let work = unsafe { slice::from_raw_parts_mut(scratch, capacity) };
    match nomi::tokenizer::Tokenizer::load(mapping).and_then(|t| t.encode(text, out, work)) {
        Ok(n) => {
            unsafe { written.write(n) };
            0
        }
        Err(e) => status(e),
    }
}

/// Encode compact and wide vocabularies with caller-owned word buffers.
/// # Safety
/// The mapping and text must remain readable. The exclusive IDs, work and
/// written buffers must be aligned, initialized and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_text_encode(
    mapping: *const u8,
    len: usize,
    text: *const u8,
    text_len: usize,
    ids: *mut u32,
    capacity: usize,
    work: *mut u32,
    work_words: usize,
    written: *mut usize,
) -> i32 {
    if text.is_null()
        || text_len > isize::MAX as usize
        || ids.is_null()
        || !ids.is_aligned()
        || work.is_null()
        || !work.is_aligned()
        || written.is_null()
        || !written.is_aligned()
        || capacity > isize::MAX as usize / 4
        || work_words > isize::MAX as usize / 4
    {
        return -1;
    }
    let mapping = match unsafe { bytes(mapping, len) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let Ok(text) = core::str::from_utf8(unsafe { slice::from_raw_parts(text, text_len) }) else {
        return -2;
    };
    let ids = unsafe { slice::from_raw_parts_mut(ids, capacity) };
    let work = unsafe { slice::from_raw_parts_mut(work, work_words) };
    match nomi::tokenizer::Encoder::load(mapping).and_then(|t| t.encode(text, ids, work)) {
        Ok(n) => {
            unsafe { written.write(n) };
            0
        }
        Err(e) => status(e),
    }
}
