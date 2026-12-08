//! Synchronous execution over disjoint CHW output planes or pixel ranges.
//! Each output keeps the original input-channel and tap order.
pub type PlaneJob<'a> = dyn Fn(usize, &mut [f32]) + Sync + 'a;

/// Call the job once per plane and join all jobs before returning. Checkpoints
/// belong to the calling task. The estimate is the number of MACs per plane.
pub trait PlaneExecutor {
    /// Number of workers available for this many independent jobs of the given MAC cost.
    fn parallelism(&self, _jobs: usize, _cost: usize) -> usize {
        1
    }

    /// Divide a single large plane into disjoint contiguous pixel ranges. The
    /// job receives the pixel offset into that plane and retains channel order.
    fn for_ranges(
        &self,
        out: &mut [f32],
        _cost: usize,
        checkpoint: &mut dyn FnMut(),
        job: &PlaneJob<'_>,
    ) {
        checkpoint();
        job(0, out);
    }

    fn for_each(
        &self,
        out: &mut [f32],
        plane: usize,
        cost: usize,
        checkpoint: &mut dyn FnMut(),
        job: &PlaneJob<'_>,
    );
}

impl<E: PlaneExecutor + ?Sized> PlaneExecutor for &E {
    fn parallelism(&self, jobs: usize, cost: usize) -> usize {
        (**self).parallelism(jobs, cost)
    }

    fn for_ranges(
        &self,
        out: &mut [f32],
        cost: usize,
        checkpoint: &mut dyn FnMut(),
        job: &PlaneJob<'_>,
    ) {
        (**self).for_ranges(out, cost, checkpoint, job);
    }

    fn for_each(
        &self,
        out: &mut [f32],
        plane: usize,
        cost: usize,
        checkpoint: &mut dyn FnMut(),
        job: &PlaneJob<'_>,
    ) {
        (**self).for_each(out, plane, cost, checkpoint, job);
    }
}

pub struct SerialPlanes;
impl PlaneExecutor for SerialPlanes {
    fn for_each(
        &self,
        out: &mut [f32],
        plane: usize,
        _: usize,
        checkpoint: &mut dyn FnMut(),
        job: &PlaneJob<'_>,
    ) {
        for (i, dest) in out.chunks_exact_mut(plane).enumerate() {
            checkpoint();
            job(i, dest);
        }
    }
}

pub(crate) struct Schedule<'a> {
    pub executor: &'a dyn PlaneExecutor,
    pub checkpoint: &'a mut dyn FnMut(),
}
