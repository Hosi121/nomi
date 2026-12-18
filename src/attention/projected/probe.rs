//! Explicit layouts for replay. The extra tile specializations only ship
//! in firmware built with the attention-probe feature.
use super::{Error, PlaneExecutor, ProjectedHead};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreOrder {
    /// One score row per query followed by a probability transpose.
    QueryMajor,
    /// Write the scores directly in the input order of the PV projection.
    KeyMajor,
}

/// A single candidate for a matched in-place comparison. Unsupported
/// kernels and unaligned inputs fail instead of silently timing a fallback.
#[derive(Clone, Copy, Debug)]
pub struct AttentionPlan {
    pub head: ProjectedHead,
    pub order: ScoreOrder,
}

impl AttentionPlan {
    pub fn scratch_elements(self) -> Result<usize, Error> {
        let h = self.head;
        h.scratch_elements()?;
        if self.order == ScoreOrder::QueryMajor {
            return h.transposed_elements();
        }
        #[cfg(any(
            all(feature = "esp32s3-fp", target_arch = "xtensa"),
            all(feature = "esp32p4-fp", target_arch = "riscv32")
        ))]
        {
            use super::direct;
            if direct::candidate(h).is_some() {
                return super::size(h.tile, h.k_stride + direct::EXTRA);
            }
        }
        Err(Error::InvalidShape)
    }

    pub fn run_in_place(
        self,
        kv: [&[f32]; 2],
        queries: &mut [f32],
        scratch: &mut [f32],
        scale: f32,
        executor: &dyn PlaneExecutor,
    ) -> Result<(), Error> {
        let h = self.head;
        let required = self.scratch_elements()?;
        h.validate_io(None, kv, queries)?;
        let scratch = scratch
            .get_mut(..required)
            .ok_or(Error::ScratchTooSmall { required })?;
        if self.order == ScoreOrder::QueryMajor {
            return h.run_transposed(None, kv, queries, scratch, scale, executor);
        }
        #[cfg(any(
            all(feature = "esp32s3-fp", target_arch = "xtensa"),
            all(feature = "esp32p4-fp", target_arch = "riscv32")
        ))]
        {
            use super::direct;
            if !direct::aligned(queries, kv[0]) {
                return Err(Error::InvalidShape);
            }
            let kernel = direct::candidate(h).ok_or(Error::InvalidShape)?;
            kernel(h, None, kv, queries, scratch, scale, executor);
            Ok(())
        }
        #[cfg(not(any(
            all(feature = "esp32s3-fp", target_arch = "xtensa"),
            all(feature = "esp32p4-fp", target_arch = "riscv32")
        )))]
        Err(Error::InvalidShape)
    }
}
