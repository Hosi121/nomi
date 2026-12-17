//! Split a single attention head along query rows. Each probability row
//! still sees every key. The final matrix product consumes the original
//! packed panels, in order, after all query rows have been written.

use super::{Axis, Buffer, Graph, Map, Op, Program, Rows, View};

impl Graph {
    /// Recognize a private QK -> rescale -> softmax -> panel copy -> V*P
    /// band. Its three external inputs must already be materialized. Keep
    /// the general scheduler for shared or differently packed intermediates.
    pub(super) fn attention_band(
        &self,
        program: &mut Program,
        buffers: &[Option<Buffer>],
        needed: &[Option<Rows>],
        output: Buffer,
        head: Rows,
    ) -> Option<()> {
        if head.len() != 1 {
            return None;
        }
        let mut maps = needed
            .iter()
            .enumerate()
            .filter_map(|(id, &rows)| rows.map(|rows| (id, rows)));
        let mut take = || {
            let (id, rows) = maps.next()?;
            let map = &self.maps[id];
            (rows == head && map.axis == Axis::Same).then_some((id, map))
        };
        let (qk, scores) = take()?;
        let (mul, scaled) = take()?;
        let (sm, probabilities) = take()?;
        let (packed, panels) = take()?;
        let (_, result) = take()?;
        if maps.next().is_some() {
            return None;
        }
        let [Op::MatMul { m, k, n, .. }] = scores.ops.as_slice() else {
            return None;
        };
        let [
            Op::Copy {
                dims: [1, _, count, cols, 16],
                ..
            },
        ] = panels.ops.as_slice()
        else {
            return None;
        };
        // Axis::Same checked both product pitches and every copy stride.
        // The LUT and probability tensors must keep the score row length.
        const TILE: u32 = 32;
        if *m <= TILE
            || count.checked_mul(16) != Some(*m)
            || cols != n
            || !matches!(scaled.ops.as_slice(), [Op::Lut { .. }])
            || !matches!(probabilities.ops.as_slice(), [Op::Softmax { width, .. }] if width == n)
            || !matches!(result.ops.as_slice(), [Op::MatMul { .. }])
            || scaled.inputs != [qk]
            || probabilities.inputs != [mul]
            || panels.inputs != [sm]
            || result.inputs[1] != packed
            || [scaled, probabilities, panels]
                .iter()
                .any(|map| map.pitch != scores.pitch)
        {
            return None;
        }
        let source = |i: usize| {
            if needed[i].is_some() {
                return None;
            }
            Some(buffers[i]?.view(head, self.maps[i].pitch))
        };
        let query = source(scores.inputs[0])?;
        let key = source(scores.inputs[1])?;
        let value = source(result.inputs[0])?;
        let dst = program.reserve(panels, head).view(head, panels.pitch);
        for lo in (0..*m).step_by(TILE as usize) {
            let rows = Rows {
                lo,
                hi: lo.saturating_add(TILE).min(*m),
            };
            let q = View {
                id: query.id,
                offset: query.offset + lo * k,
                len: rows.len() * k,
            };
            let mut inputs = vec![q, key];
            for map in [scores, scaled, probabilities] {
                let mut op = map.ops[0].clone();
                if let Op::MatMul { m, .. } = &mut op {
                    *m = rows.len();
                }
                let tmp = program.reserve_queries(map, head.lo, rows, *n);
                program.emit(op, inputs, tmp);
                inputs = vec![tmp];
            }
            let mut copy = panels.ops[0].clone();
            if let Op::Copy { dims, .. } = &mut copy {
                dims[1] = 1;
                dims[2] = rows.len() / 16;
            }
            let panel = View {
                id: dst.id,
                offset: lo * n,
                len: rows.len() * n,
            };
            program.emit(copy, inputs, panel);
        }
        program.emit(
            result.ops[0].clone(),
            vec![value, dst],
            output.view(head, result.pitch),
        );
        Some(())
    }
}

impl Program {
    fn reserve_queries(&mut self, map: &Map, head: u32, rows: Rows, cols: u32) -> View {
        let name = format!("{}[head {}, {}..{}]", map.name, head, rows.lo, rows.hi);
        let len = rows.len() * cols;
        View {
            id: self.allocate(name, len),
            offset: 0,
            len,
        }
    }
}
