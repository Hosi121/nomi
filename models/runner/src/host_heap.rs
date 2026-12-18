//! Logical live bytes requested from the native allocator during one dispatch.
use nomi_model_io::{Error, ModelIo, host::Files};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    ffi::CStr,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

struct MeasuredSystem;
#[global_allocator]
static HEAP: MeasuredSystem = MeasuredSystem;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(live, Relaxed);
}

unsafe impl GlobalAlloc for MeasuredSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, old: Layout, new_size: usize) -> *mut u8 {
        let result = unsafe { System.realloc(ptr, old, new_size) };
        if !result.is_null() {
            if new_size >= old.size() {
                grow(new_size - old.size());
            } else {
                LIVE.fetch_sub(old.size() - new_size, Relaxed);
            }
        }
        result
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
}

// Match the device recorder's 15 labels and one overflow slot. Bookkeeping
// stays on the stack, and we print only after measuring the last phase.
struct MeasuredFiles<'a> {
    io: &'a mut Files,
    phases: [(&'static CStr, usize); 16],
    current: usize,
    baseline: usize,
}

impl MeasuredFiles<'_> {
    fn finish_phase(&mut self) {
        let peak = PEAK.swap(LIVE.load(Relaxed), Relaxed);
        let (_, bytes) = &mut self.phases[self.current];
        *bytes = (*bytes).max(peak.saturating_sub(self.baseline));
    }
}

impl ModelIo for MeasuredFiles<'_> {
    fn phase(&mut self, name: &'static CStr) {
        self.finish_phase();
        let last = self.phases.len() - 1;
        self.current = self.phases[..last]
            .iter()
            .position(|&(n, _)| n == name || n.is_empty())
            .unwrap_or(last);
        self.phases[self.current].0 = if self.current == last { c"other" } else { name };
    }

    fn external_ram_bytes(&self) -> usize {
        self.io.external_ram_bytes()
    }

    fn len(&mut self, file: u32) -> Result<u64, Error> {
        self.io.len(file)
    }

    fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        self.io.read(file, offset, out)
    }

    fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
        self.io.write(file, offset, data)
    }
}

pub fn run(model: &str, io: &mut Files, profile: bool) -> Result<(), Error> {
    let baseline = LIVE.load(Relaxed);
    PEAK.store(baseline, Relaxed);
    let mut files = MeasuredFiles {
        io,
        phases: [(c"", 0); 16],
        current: 0,
        baseline,
    };
    nomi_model_runner::run(model, &mut files)?;
    files.finish_phase();
    let peak = files.phases.iter().map(|&(_, n)| n).max().unwrap_or(0);
    println!("peak_rust_heap={peak}");
    if profile {
        for (name, n) in files.phases {
            if !name.is_empty() {
                println!("phase={} peak_rust_heap={n}", name.to_string_lossy());
            }
        }
    }
    Ok(())
}
