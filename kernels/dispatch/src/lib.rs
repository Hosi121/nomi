//! The caller executes its band on its own stack while a persistent FreeRTOS
//! worker owns the other. The join bounds the remote tensor and closure borrows.
#![no_std]

use core::ffi::c_void;
use nomi::{
    Error,
    qgraph::{RowExecutor, RowWork},
};

pub struct DeviceRows(*mut c_void);

unsafe extern "C" {
    fn nomi_fork(worker: *mut c_void, job: unsafe extern "C" fn(*mut c_void), remote: *mut c_void);
    fn nomi_join(worker: *mut c_void);
}

struct Band<'a, T, R, F> {
    job: &'a F,
    row: usize,
    output: &'a mut [T],
    result: R,
}

unsafe extern "C" fn compute<T: Send, R: Send, F>(arg: *mut c_void)
where
    F: Fn(usize, &mut [T]) -> R + Sync,
{
    // Invoked once; the caller rejoins before it reads this descriptor.
    let band = unsafe { &mut *arg.cast::<Band<'_, T, R, F>>() };
    band.result = (band.job)(band.row, band.output);
}

struct Join(*mut c_void);
impl Drop for Join {
    fn drop(&mut self) {
        unsafe { nomi_join(self.0) };
    }
}

impl DeviceRows {
    /// Borrow the ESP-IDF worker used for one synchronous inference.
    ///
    /// # Safety
    /// The pointer must be null (serial) or refer to a live worker reserved
    /// exclusively for this caller until the returned executor is dropped.
    pub unsafe fn from_raw(worker: *mut c_void) -> Self {
        Self(worker)
    }

    /// The caller retains the reader and its mutable storage. Only the
    /// arithmetic for the previously filled tile crosses to the other core.
    pub fn overlap<R>(
        &mut self,
        remote: &mut (dyn FnMut() + Send),
        local: impl FnOnce() -> R,
    ) -> R {
        if self.0.is_null() {
            remote();
            return local();
        }
        unsafe extern "C" fn consume(data: *mut c_void) {
            let job = unsafe { &mut *data.cast::<&mut (dyn FnMut() + Send)>() };
            job();
        }
        let mut job = remote;
        // Send a pointer to the fat pointer. Join before the stack slot,
        // the closure or any of its borrowed slices can become invalid.
        unsafe { nomi_fork(self.0, consume, (&raw mut job).cast()) };
        let _join = Join(self.0);
        local()
    }

    fn split<T: Send, R: Send, F>(
        &self,
        output: &mut [T],
        row: usize,
        split: usize,
        initial: R,
        job: F,
    ) -> (R, R)
    where
        F: Fn(usize, &mut [T]) -> R + Sync,
    {
        let (head, tail) = output.split_at_mut(split);
        let mut remote = Band {
            job: &job,
            row,
            output: tail,
            result: initial,
        };
        // The acquired worker accepts exactly one outstanding band. The guard
        // joins before the descriptor goes out of scope on every return path.
        unsafe { nomi_fork(self.0, compute::<T, R, F>, (&raw mut remote).cast()) };
        let join = Join(self.0);
        let local = job(0, head);
        drop(join);
        (local, remote.result)
    }
}

impl<K: Sync> RowExecutor<K> for DeviceRows {
    fn run<F>(&self, kernel: &K, output: &mut [i8], work: RowWork, job: F) -> Result<(), Error>
    where
        F: Fn(&K, usize, &mut [i8]) -> Result<(), Error> + Sync,
    {
        if !self.0.is_null()
            && let Some((row, split)) = work.midpoint(output.len(), 65536)
        {
            let (a, b) = self.split(output, row, split, Ok(()), |at, dst| job(kernel, at, dst));
            a.and(b)
        } else {
            job(kernel, 0, output)
        }
    }
}

const FP32_MIN_PARALLEL_MACS: usize = 32768;

impl nomi::conv::PlaneExecutor for DeviceRows {
    fn parallelism(&self, jobs: usize, cost: usize) -> usize {
        if !self.0.is_null() && jobs >= 2 && cost.saturating_mul(jobs) >= FP32_MIN_PARALLEL_MACS {
            2
        } else {
            1
        }
    }

    fn for_ranges(
        &self,
        out: &mut [f32],
        cost: usize,
        checkpoint: &mut dyn FnMut(),
        job: &nomi::conv::PlaneJob<'_>,
    ) {
        checkpoint();
        if self.0.is_null() || out.len() < 2 || cost < FP32_MIN_PARALLEL_MACS {
            job(0, out);
        } else {
            let half = out.len() / 2;
            self.split(out, half, half, (), job);
        }
    }

    fn for_each(
        &self,
        out: &mut [f32],
        plane: usize,
        cost: usize,
        checkpoint: &mut dyn FnMut(),
        job: &nomi::conv::PlaneJob<'_>,
    ) {
        let planes = out.len() / plane;
        if self.parallelism(planes, cost) == 1 {
            nomi::conv::SerialPlanes.for_each(out, plane, cost, checkpoint, job);
            return;
        }
        // Keep checkpoints on the caller and bound its time between them.
        let limit = (1048576 / cost.max(1)).max(2);
        // Split every full wave evenly. With an odd wave one worker would
        // wait for an extra plane at every join, even when more work follows.
        let wave = if planes <= limit { planes } else { limit & !1 };
        for (i, band) in out.chunks_mut(wave * plane).enumerate() {
            checkpoint();
            let count = band.len() / plane;
            if count == 1 {
                job(i * wave, band);
                continue;
            }
            let half = count / 2;
            self.split(band, half, half * plane, (), |first, dst| {
                for (j, one) in dst.chunks_exact_mut(plane).enumerate() {
                    job(i * wave + first + j, one);
                }
            });
        }
    }
}
