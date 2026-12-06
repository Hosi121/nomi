//! The caller executes its band on its own stack while a persistent FreeRTOS
//! worker owns the other. The join bounds the remote tensor and closure borrows.
use core::ffi::c_void;
use nomi::{
    Error,
    qgraph::{RowExecutor, RowWork},
};

pub(crate) struct DeviceRows(pub(crate) *mut c_void);

unsafe extern "C" {
    fn nomi_fork(worker: *mut c_void, job: unsafe extern "C" fn(*mut c_void), remote: *mut c_void);
    fn nomi_join(worker: *mut c_void);
}

struct Band<'a, T, F> {
    job: &'a F,
    row: usize,
    output: &'a mut [T],
    result: Result<(), Error>,
}

unsafe extern "C" fn compute<T: Send, F>(arg: *mut c_void)
where
    F: Fn(usize, &mut [T]) -> Result<(), Error> + Sync,
{
    // Invoked once; the caller rejoins before it reads this descriptor.
    let band = unsafe { &mut *arg.cast::<Band<'_, T, F>>() };
    band.result = (band.job)(band.row, band.output);
}

struct Join(*mut c_void);
impl Drop for Join {
    fn drop(&mut self) {
        unsafe { nomi_join(self.0) };
    }
}

impl DeviceRows {
    fn split<T: Send, F>(
        &self,
        output: &mut [T],
        row: usize,
        split: usize,
        job: F,
    ) -> Result<(), Error>
    where
        F: Fn(usize, &mut [T]) -> Result<(), Error> + Sync,
    {
        let (head, tail) = output.split_at_mut(split);
        let mut remote = Band {
            job: &job,
            row,
            output: tail,
            result: Ok(()),
        };
        // The acquired worker accepts exactly one outstanding band. The guard
        // joins before the descriptor goes out of scope on every return path.
        unsafe { nomi_fork(self.0, compute::<T, F>, (&raw mut remote).cast()) };
        let join = Join(self.0);
        let local = job(0, head);
        drop(join);
        local.and(remote.result)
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
            self.split(output, row, split, |at, dst| job(kernel, at, dst))
        } else {
            job(kernel, 0, output)
        }
    }
}
