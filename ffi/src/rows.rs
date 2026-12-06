//! Scoped fork/join bridge. The FreeRTOS worker acknowledges the remote job
//! before the C call returns; all tensor and closure borrows end at that join.
use core::ffi::c_void;
use nomi::{
    Error,
    qgraph::{RowExecutor, RowWork},
};

pub(crate) struct DeviceRows(pub(crate) *mut c_void);

unsafe extern "C" {
    fn nomi_fork_join(
        worker: *mut c_void,
        job: unsafe extern "C" fn(*mut c_void),
        local: *mut c_void,
        remote: *mut c_void,
    );
}

struct Band<'a, K, F> {
    kernel: &'a K,
    job: &'a F,
    row: usize,
    output: &'a mut [i8],
    result: Result<(), Error>,
}

unsafe extern "C" fn compute<K: Sync, F>(arg: *mut c_void)
where
    F: Fn(&K, usize, &mut [i8]) -> Result<(), Error> + Sync,
{
    // Each descriptor is invoked once and owned by one task until the join.
    let band = unsafe { &mut *arg.cast::<Band<'_, K, F>>() };
    band.result = (band.job)(band.kernel, band.row, band.output);
}

impl<K: Sync> RowExecutor<K> for DeviceRows {
    fn run<F>(&self, kernel: &K, output: &mut [i8], work: RowWork, job: F) -> Result<(), Error>
    where
        F: Fn(&K, usize, &mut [i8]) -> Result<(), Error> + Sync,
    {
        if self.0.is_null() {
            return job(kernel, 0, output);
        }
        let Some((row, split)) = work.midpoint(output.len(), 65536) else {
            return job(kernel, 0, output);
        };
        let (head, tail) = output.split_at_mut(split);
        let mut left = Band {
            kernel,
            job: &job,
            row: 0,
            output: head,
            result: Ok(()),
        };
        let mut right = Band {
            kernel,
            job: &job,
            row,
            output: tail,
            result: Ok(()),
        };
        // The read-only captures are Sync. Only disjoint slices cross cores.
        unsafe {
            nomi_fork_join(
                self.0,
                compute::<K, F>,
                (&raw mut left).cast(),
                (&raw mut right).cast(),
            )
        };
        left.result.and(right.result)
    }
}
