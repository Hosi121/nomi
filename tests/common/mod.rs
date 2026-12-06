pub struct TwoThreads;
impl nomi::conv::PlaneExecutor for TwoThreads {
    fn for_each(
        &self,
        out: &mut [f32],
        plane: usize,
        _: usize,
        checkpoint: &mut dyn FnMut(),
        job: &nomi::conv::PlaneJob<'_>,
    ) {
        checkpoint();
        let mid = out.len() / plane / 2;
        let (left, right) = out.split_at_mut(mid * plane);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for (i, dst) in right.chunks_exact_mut(plane).enumerate() {
                    job(mid + i, dst);
                }
            });
            for (i, dst) in left.chunks_exact_mut(plane).enumerate() {
                job(i, dst);
            }
        });
    }
}
