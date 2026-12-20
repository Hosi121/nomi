use core::{
    alloc::{GlobalAlloc, Layout},
    ffi::c_void,
    panic::PanicInfo,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use nomi_model_io::{Error, ModelIo};

unsafe extern "C" {
    fn model_alloc(align: usize, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn abort() -> !;
    fn model_external_ram_bytes() -> usize;
    fn model_largest_external_block() -> usize;
    fn model_phase(name: *const core::ffi::c_char);
    fn model_len(file: u32, len: *mut u64) -> i32;
    fn model_read(file: u32, offset: u64, data: *mut u8, len: usize) -> i32;
    #[cfg(target_arch = "xtensa")]
    fn model_read_staged(file: u32, offset: u64, data: *mut u8, len: usize, prefix: usize) -> i32;
    fn model_prefetch(offset: u64, data: *mut u8, len: usize) -> i32;
    fn model_write(file: u32, offset: u64, data: *const u8, len: usize) -> i32;
}
struct EspHeap;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static COMPLETED_PEAK: AtomicUsize = AtomicUsize::new(0);

// Only the profiling build calls this, at a phase boundary with workers joined.
// Count retained buffers in the next phase without instrumenting each allocation twice.
#[unsafe(no_mangle)]
pub extern "C" fn nomi_model_phase_peak() -> usize {
    let peak = PEAK.swap(LIVE.load(Relaxed), Relaxed);
    COMPLETED_PEAK.fetch_max(peak, Relaxed);
    peak
}

unsafe impl GlobalAlloc for EspHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { model_alloc(layout.align(), layout.size()) };
        if !p.is_null() {
            let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(live, Relaxed);
        }
        p.cast()
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { free(p.cast()) }
    }
}
#[global_allocator]
static HEAP: EspHeap = EspHeap;
#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    unsafe { abort() }
}

struct Sd(nomi_esp_dispatch::DeviceRows);
fn status(rc: i32) -> Result<(), Error> {
    if rc == 0 { Ok(()) } else { Err(Error::Io) }
}
impl ModelIo for Sd {
    fn phase(&mut self, name: &'static core::ffi::CStr) {
        unsafe { model_phase(name.as_ptr()) };
    }

    fn external_ram_bytes(&self) -> usize {
        unsafe { model_external_ram_bytes() }
    }

    fn largest_external_block(&self) -> usize {
        unsafe { model_largest_external_block() }
    }

    fn planes(&self) -> &dyn nomi::conv::PlaneExecutor {
        &self.0
    }

    fn len(&mut self, id: u32) -> Result<u64, Error> {
        let mut size = 0;
        status(unsafe { model_len(id, &mut size) })?;
        Ok(size)
    }
    fn read(&mut self, id: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        status(unsafe { model_read(id, offset, out.as_mut_ptr(), out.len()) })
    }

    fn overlap_reads(&self) -> bool {
        self.planes().parallelism(2, 65536) > 1
    }
    fn read_while(
        &mut self,
        id: u32,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        self.0.overlap(consume, || {
            status(unsafe { model_read(id, offset, out.as_mut_ptr(), out.len()) })
        })
    }

    #[cfg(target_arch = "xtensa")]
    fn read_staged_while(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
        prefix: usize,
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        if prefix == 0 || !self.overlap_reads() {
            return self.read_while(file, offset, out, consume);
        }
        self.0.overlap(consume, || {
            status(unsafe { model_read_staged(file, offset, out.as_mut_ptr(), out.len(), prefix) })
        })
    }

    fn read_model_stream(
        &mut self,
        offset: u64,
        out: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        // A full Whisper vocabulary tile is 48 KiB. Short final tiles and
        // serial runs do not need a dedicated SD cursor or DMA buffer.
        if out.len() <= 32 * 1024 || !self.overlap_reads() {
            return self.read_while(0, offset, out, consume);
        }
        self.0.overlap(consume, || {
            status(unsafe { model_prefetch(offset, out.as_mut_ptr(), out.len()) })
        })
    }

    fn write(&mut self, id: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
        status(unsafe { model_write(id, offset, data.as_ptr(), data.len()) })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nomi_model_run(
    name: *const core::ffi::c_char,
    peak: *mut usize,
    worker: *mut c_void,
) -> i32 {
    let Ok(name) = (unsafe { core::ffi::CStr::from_ptr(name) }).to_str() else {
        return 2;
    };
    // app_main owns the worker until this synchronous call returns.
    let mut sd = Sd(unsafe { nomi_esp_dispatch::DeviceRows::from_raw(worker) });
    COMPLETED_PEAK.store(0, Relaxed);
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    let res = super::run(name, &mut sd);
    unsafe { *peak = PEAK.load(Relaxed).max(COMPLETED_PEAK.load(Relaxed)) };
    match res {
        Ok(()) => 0,
        Err(Error::Io) => 1,
        Err(Error::Format) => 2,
        Err(Error::Shape) => 3,
        Err(Error::Memory) => 4,
    }
}
