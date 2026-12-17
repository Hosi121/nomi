//! Keep the logits for the original stable ranking. The normalized features
//! need only exist for one band at a time if we can reproduce the selected
//! rows from the original input and mask, in rank order.
use super::{Sequence, Step, sub};
use anyhow::{Context, Result, bail};
use nomi::qgraph::{
    Op,
    detector::DetectorOp,
    tensor::TensorOp,
    transformer::TransformerOp,
    wide::{Operand, WideOp},
};
use std::collections::HashMap;

pub(super) struct Selection {
    pub norm: usize,
    pub score: usize,
    pub rank: usize,
    pub classes: u32,
}

impl Sequence {
    pub(in super::super) fn with_selection(
        &self,
        window: &[usize],
        steps: &[Step<'_>],
        shapes: &HashMap<String, Vec<usize>>,
        ids: &HashMap<&str, usize>,
        owners: &[usize],
        life: &mut [super::Lifetime],
    ) -> Option<Self> {
        let &[start, projection, norm, score, rank, take] = window else {
            return None;
        };
        if projection != self.projection
            || norm != self.end
            || window[3..].iter().any(|&i| steps[i].fused.is_some())
        {
            return None;
        }
        let [classify, indices, gather] = [score, rank, take].map(|i| steps[i].n);
        if classify.op != "Gemm"
            || indices.op != "ProposalIndices"
            || gather.op != "ProposalGather"
            || gather.int("anchor").ok()? != 0
        {
            return None;
        }
        let owner = |name: &String| ids.get(name.as_str()).map(|&i| owners[i]);
        let input = owner(&steps[start].n.ins[0])?;
        let [a, b, c, logits, ranks] =
            [start, projection, norm, score, rank].map(|i| ids[steps[i].n.outs[0].as_str()]);
        let selected = u32::try_from(indices.int("topk").ok()?).ok()?;
        let [1, rows, channels] = shapes.get(&gather.ins[1])?.as_slice() else {
            return None;
        };
        let [1, n, classes] = shapes.get(&indices.ins[0])?.as_slice() else {
            return None;
        };
        let classes = u32::try_from(*classes).ok()?;
        // Shape inference checks the Gemm weights and the proposal operators.
        // Reshapes may change the row width even if they share the same bytes.
        if *rows != self.rows as usize
            || n != rows
            || shapes.get(&classify.ins[0])?.last() != Some(channels)
            || !classes.is_multiple_of(16)
            || life[c].len != self.rows.checked_mul(u32::try_from(*channels).ok()?)?
            || life[logits].len != self.rows.checked_mul(classes)?
            || life[ranks].len != selected.checked_mul(4)?
            || selected > self.band
            || selected == 0
            || owner(&classify.ins[0])? != c
            || owner(&indices.ins[0])? != logits
            || owner(&gather.ins[0])? != ranks
            || owner(&gather.ins[1])? != c
            || life[c].last != take
            || life[logits].last != rank
        {
            return None;
        }
        life[input].last = life[input].last.max(take);
        life[a].last = take;
        life[b].last = take;
        life[c] = life[a];
        life[logits].first = start;
        Some(Self {
            end: take,
            selection: Some(Selection {
                norm,
                score,
                rank,
                classes,
            }),
            ..*self
        })
    }
}

pub(super) fn replay(
    ops: &mut Vec<u8>,
    frames: &mut [Op],
    ranks: &[Op],
    take: &[Op],
) -> Result<()> {
    let [
        Op::Detector(DetectorOp::Gather {
            indices,
            dst,
            cols,
            wide: false,
            anchor: false,
            shift,
            out16,
            ..
        }),
    ] = take
    else {
        bail!("expected a feature gather")
    };
    let [
        Op::Tensor(TensorOp::Broadcast {
            left,
            right,
            dst: masked,
            shape,
            ..
        }),
        Op::Conv {
            src,
            dst: projected,
            hwc,
            ..
        },
        Op::Transformer(TransformerOp::LayerNorm {
            src: values,
            dst: normalized,
            ..
        }),
    ] = frames
    else {
        bail!("expected a frame projection")
    };
    let selected = indices.len / 4;
    let bytes = selected
        .checked_mul(*cols)
        .context("gather span overflow")?;
    // Reuse the three band buffers. The mask and source are dead as soon
    // as the multiply completes, so the projection can write to a and b.
    let a = sub(*masked, 0, bytes)?;
    let b = sub(*projected, 0, bytes)?;
    let c = sub(*normalized, 0, bytes)?;
    let mask = sub(b, 0, selected)?;
    let mut write = |op: &Op| -> Result<()> {
        ops.extend(postcard::to_allocvec(op)?);
        Ok(())
    };
    for rank in ranks {
        write(rank)?;
    }
    for (source, dst, cols) in [(Operand::Tensor(*left), a, *cols), (*right, mask, 1)] {
        write(&Op::Detector(DetectorOp::Gather {
            indices: *indices,
            source,
            dst,
            cols,
            wide: false,
            out16: false,
            anchor: false,
            shift: 0,
        }))?;
    }
    *left = a;
    *right = Operand::Tensor(mask);
    *masked = c;
    shape[3] = selected;
    *src = c;
    *projected = a;
    hwc[1] = selected;
    *values = a;
    *normalized = b;
    for op in frames {
        write(op)?;
    }
    write(&Op::Wide(WideOp::Requant {
        src: b,
        dst: *dst,
        input16: false,
        output16: *out16,
        shift: *shift,
    }))
}
