use super::{Schedule, add_pointwise, add_pointwise_range, silu};

// All input parts have the same plane size and appear in reduction order.
pub(crate) struct Projection<'a> {
    /// Starts at the first contributing input channel of output row zero.
    pub weights: &'a [f32],
    pub row_stride: usize,
    pub bias: Option<&'a [f32]>,
    pub use_silu: bool,
}

impl Projection<'_> {
    pub(crate) fn run(
        self,
        inputs: &[&[f32]],
        output: &mut [f32],
        positions: usize,
        schedule: &mut Schedule<'_>,
    ) -> bool {
        if positions == 0
            || inputs
                .iter()
                .any(|src| super::pointwise_row_group(src.len() / positions, positions) == 1)
        {
            return false;
        }
        let rows = output.len() / positions;
        let cost = inputs
            .iter()
            .fold(0usize, |n, src| n.saturating_add(src.len()));
        let wave = if schedule.executor.parallelism(rows, cost) > 1 {
            8
        } else {
            4
        };
        let grouped = rows / wave * wave;
        if grouped == 0 {
            return false;
        }
        let (groups, remaining) = output.split_at_mut(grouped * positions);
        schedule.executor.for_each(
            groups,
            4 * positions,
            cost.saturating_mul(4),
            schedule.checkpoint,
            &|group, dst| {
                let first = 4 * group;
                if let Some(bias) = self.bias {
                    for (row, &bias) in dst.chunks_exact_mut(positions).zip(&bias[first..]) {
                        row.fill(bias);
                    }
                }
                let mut offset = first * self.row_stride;
                for &input in inputs {
                    let channels = input.len() / positions;
                    let filter = &self.weights[offset..][..3 * self.row_stride + channels];
                    let done = nomi_esp_kernels::project_four(
                        dst,
                        input,
                        filter,
                        positions,
                        self.row_stride,
                    );
                    if done < positions {
                        for (row, w) in dst
                            .chunks_exact_mut(positions)
                            .zip(filter.chunks(self.row_stride))
                        {
                            add_pointwise_range(
                                &mut row[done..],
                                &w[..channels],
                                &input[done..],
                                positions,
                            );
                        }
                    }
                    offset += channels;
                }
                if self.use_silu {
                    for value in dst {
                        *value = silu(*value);
                    }
                }
            },
        );
        schedule.executor.for_each(
            remaining,
            positions,
            cost,
            schedule.checkpoint,
            &|row, dst| {
                let row = grouped + row;
                if let Some(bias) = self.bias {
                    dst.fill(bias[row]);
                }
                let mut offset = row * self.row_stride;
                for &input in inputs {
                    let channels = input.len() / positions;
                    add_pointwise(dst, &self.weights[offset..][..channels], input);
                    offset += channels;
                }
                if self.use_silu {
                    for value in dst {
                        *value = silu(*value);
                    }
                }
            },
        );
        true
    }
}
