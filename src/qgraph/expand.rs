//! Very wide pointwise classifiers can contain the entire input inside
//! their first output row. Evaluate the disjoint suffix first, then read
//! row zero from a bounded copy. The workers see ordinary projections.
use super::{Aligned, BlockKernel, Error, Op, Rounding, RowExecutor, Span, wide::WideOp};

/// Maximum bytes copied to the caller's stack for an expanding projection.
pub const MAX_PREFIX_BYTES: usize = 160;

impl Op {
    /// A projection whose input begins at the output address must consume
    /// the input before overwriting it. Geometry is checked at execution.
    pub fn expands_prefix(&self) -> bool {
        match self {
            Self::Conv {
                src,
                dst,
                kernel: [1, 1],
                pad: [0, 0],
                stride: [1, 1],
                groups: 1,
                ..
            }
            | Self::AlignedConv {
                src,
                dst,
                kernel: [1, 1],
                pad: [0, 0],
                stride: [1, 1],
                groups: 1,
                ..
            }
            | Self::Wide(
                WideOp::PackedConv {
                    src,
                    dst,
                    kernel: [1, 1],
                    ..
                }
                | WideOp::PackedConvW8 {
                    src,
                    dst,
                    kernel: [1, 1],
                    ..
                },
            ) => src.start == dst.start && src.len < dst.len,
            _ => false,
        }
    }

    #[inline(never)]
    pub(super) fn expand<K: BlockKernel>(
        &self,
        data: &[u8],
        rounding: Rounding,
        arena: &mut [i8],
        backend: &K,
        executor: &impl RowExecutor<K>,
    ) -> Result<(), Error> {
        let mut part = self.clone();
        let (src, dst, hwc, filters, bytes) = match &mut part {
            Self::Conv {
                src,
                dst,
                hwc,
                shifts,
                ..
            }
            | Self::AlignedConv {
                src,
                dst,
                hwc,
                shifts,
                ..
            } => (src, dst, hwc, shifts.len, 1u32),
            Self::Wide(
                WideOp::PackedConv {
                    src,
                    dst,
                    hwc,
                    shifts,
                    ..
                }
                | WideOp::PackedConvW8 {
                    src,
                    dst,
                    hwc,
                    shifts,
                    ..
                },
            ) => (src, dst, hwc, shifts.len, 2),
            _ => return Err(Error::InvalidShape),
        };
        let [1, rows, channels] = *hwc else {
            return Err(Error::InvalidShape);
        };
        let read = channels.checked_mul(bytes).ok_or(Error::SizeOverflow)?;
        let write = filters.checked_mul(bytes).ok_or(Error::SizeOverflow)?;
        if rows == 0
            || read == 0
            || read as usize > MAX_PREFIX_BYTES
            || write < src.len
            || rows.checked_mul(read) != Some(src.len)
            || rows.checked_mul(write) != Some(dst.len)
        {
            return Err(Error::InvalidShape);
        }
        dst.read(arena)?;
        let mut saved = Aligned([0i8; MAX_PREFIX_BYTES]);
        let prefix = &mut saved.0[..read as usize];
        prefix.copy_from_slice(&src.read(arena)?[..read as usize]);

        // The suffix uses the same packed weight records, including tail
        // channels, scaling and saturation. Only its row interval changes.
        let start = src.start;
        if rows > 1 {
            src.start = start.checked_add(read).ok_or(Error::SizeOverflow)?;
            src.len -= read;
            dst.start = start.checked_add(write).ok_or(Error::SizeOverflow)?;
            dst.len -= write;
            hwc[1] -= 1;
            part.execute_disjoint(data, rounding, arena, backend, executor, None)?;
        }
        let (src, dst, hwc) = match &mut part {
            Self::Conv { src, dst, hwc, .. }
            | Self::AlignedConv { src, dst, hwc, .. }
            | Self::Wide(
                WideOp::PackedConv { src, dst, hwc, .. }
                | WideOp::PackedConvW8 { src, dst, hwc, .. },
            ) => (src, dst, hwc),
            _ => return Err(Error::InvalidShape),
        };
        *src = Span { start, len: read };
        *dst = Span { start, len: write };
        hwc[1] = 1;
        part.execute_disjoint(data, rounding, arena, backend, executor, Some(prefix))
    }
}
