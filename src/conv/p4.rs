use super::{Schedule, add_pointwise, add_pointwise_range, silu};

// Slices have the dense pointwise geometry already validated by the caller.
// Complete four-row groups are balanced across workers. Remaining rows still
// use the single-output kernel, including when fewer than two groups remain.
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
        input: &[f32],
        output: &mut [f32],
        positions: usize,
        schedule: &mut Schedule<'_>,
    ) -> bool {
        if positions < 24 {
            return false;
        }
        let channels = input.len() / positions;
        let rows = output.len() / positions;
        if channels < 32 || rows < 4 {
            return false;
        }
        let wave = if schedule.executor.parallelism(rows, input.len()) > 1 {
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
            input.len().saturating_mul(4),
            schedule.checkpoint,
            &|group, dst| {
                let first = 4 * group;
                let filter =
                    &self.weights[first * self.row_stride..][..3 * self.row_stride + channels];
                if let Some(bias) = self.bias {
                    for (row, &bias) in dst.chunks_exact_mut(positions).zip(&bias[first..]) {
                        row.fill(bias);
                    }
                }
                let done =
                    nomi_esp_kernels::project_four(dst, input, filter, positions, self.row_stride);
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
            input.len(),
            schedule.checkpoint,
            &|row, dst| {
                let row = grouped + row;
                if let Some(bias) = self.bias {
                    dst.fill(bias[row]);
                }
                add_pointwise(
                    dst,
                    &self.weights[row * self.row_stride..][..channels],
                    input,
                );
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
