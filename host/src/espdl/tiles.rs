//! Lower two adjacent convolutions into exact NHWC bands, keeping the original
//! weights and both integer rounding boundaries. Only the host constructs tiles.
use super::{Joined, Step, elems, geometry};
use anyhow::{Context, Result, bail, ensure};
use nomi::{graph::Span, qgraph::Op};
use std::collections::HashMap;

#[cfg(test)]
const TILE_ROWS: u32 = 8;

#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub middle: usize,
    pub output: usize,
    pub scratch: u32,
    rows: u32,
    mid_rows: u32,
    mid_pitch: u32,
    out_rows: u32,
    out_pitch: u32,
    source_pitch: u32,
}

// Coordinates include the virtual zero rows above and below the image.
#[derive(Debug, PartialEq, Eq)]
struct Window {
    first: u32,
    rows: u32,
    prefix: u32,
    total: u32,
}

fn window(y: u32, n: u32, height: u32, kernel: u32, stride: u32, pad: u32) -> Result<Window> {
    let origin = i64::from(y) * i64::from(stride) - i64::from(pad);
    let total = (n - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(kernel))
        .context("window size")?;
    let first = origin.clamp(0, i64::from(height));
    let stop = (origin + i64::from(total)).clamp(0, i64::from(height));
    ensure!(stop > first, "empty source window");
    Ok(Window {
        first: first as u32,
        rows: (stop - first) as u32,
        prefix: (first - origin) as u32,
        total,
    })
}

pub(super) fn sub(span: Span, at: u32, len: u32) -> Result<Span> {
    ensure!(
        at <= span.len && len <= span.len - at,
        "strip outside reservation"
    );
    Ok(Span {
        start: span.start.checked_add(at).context("strip offset")?,
        len,
    })
}
fn size(rows: u32, pitch: u32) -> Result<u32> {
    rows.checked_mul(pitch)
        .context("strip exceeds address space")
}

impl Pair {
    pub(super) fn candidate(
        pair: &[Step<'_>],
        shapes: &HashMap<String, Vec<usize>>,
        joined: &HashMap<String, Joined>,
        ids: &HashMap<&str, usize>,
        graph_input: &str,
        rows: u32,
    ) -> Result<Option<Self>> {
        let (a, b) = (&pair[0], &pair[1]);
        if a.n.op != "Conv"
            || b.n.op != "Conv"
            || a.n.text("quant_type")? != "S8"
            || b.n.text("quant_type")? != "S8"
            || a.outputs().len() != 1
            || b.outputs().len() != 1
            || b.n.ins[0] != a.outputs()[0]
        {
            return Ok(None);
        }
        let src = &a.n.ins[0];
        let joined_point = joined.get(src).is_some_and(|j| j.upsample == 0);
        if src != graph_input && !joined_point {
            return Ok(None);
        }
        let (ak, ast, ap) = geometry(a.n)?;
        let (bk, bst, bp) = geometry(b.n)?;
        if bk != [3, 3]
            || bst != [2, 2]
            || bp != [1, 1]
            || !(joined_point && ak == [1, 1] && ast == [1, 1] && ap == [0, 0]
                || src == graph_input && ak == [3, 3] && ast == [2, 2] && ap == [1, 1])
        {
            return Ok(None);
        }
        let mid = &shapes[&a.outputs()[0]];
        let out = &shapes[&b.outputs()[0]];
        let input = &shapes[src];
        if input[1] < 3 || mid[1] < 3 || out[1] <= rows as usize {
            return Ok(None);
        }
        let mid_pitch = elems(&mid[2..])?.try_into()?;
        let source_pitch = elems(&input[2..])?.try_into()?;
        let mid_capacity = size(2 * rows + 1, mid_pitch)?;
        // With kernel 3 / stride 2 / padding 1, an even-height input
        // needs padding only at the top. The producer can apply that directly.
        let source_capacity = if joined_point || input[1].is_multiple_of(2) {
            0
        } else {
            size(4 * rows + 3, source_pitch)?
        };
        Ok(Some(Self {
            rows,
            middle: ids[a.outputs()[0].as_str()],
            output: ids[b.outputs()[0].as_str()],
            scratch: mid_capacity
                .checked_add(source_capacity)
                .context("strip workspace")?,
            mid_rows: mid[1].try_into()?,
            mid_pitch,
            out_rows: out[1].try_into()?,
            out_pitch: elems(&out[2..])?.try_into()?,
            source_pitch,
        }))
    }

    /// Double a band only if doing so removes a producer/consumer round.
    /// The planner checks the resulting whole-graph peak separately.
    pub(super) fn widen(self) -> Option<Self> {
        let rows = self.rows.checked_mul(2)?.min(self.out_rows);
        if self.out_rows.div_ceil(rows) >= self.out_rows.div_ceil(self.rows) {
            return None;
        }
        let old_mid = self
            .rows
            .checked_mul(2)?
            .checked_add(1)?
            .checked_mul(self.mid_pitch)?;
        let mid = rows
            .checked_mul(2)?
            .checked_add(1)?
            .checked_mul(self.mid_pitch)?;
        let raw = if self.scratch > old_mid {
            rows.checked_mul(4)?
                .checked_add(3)?
                .checked_mul(self.source_pitch)?
        } else {
            0
        };
        Some(Self {
            rows,
            scratch: mid.checked_add(raw)?,
            ..self
        })
    }

    /// A completed stripe may replace the front of the original image only if
    /// every following stripe starts reading beyond that written prefix.
    /// Each source band is fully consumed before its consumer writes output.
    pub(super) fn can_reuse_image(&self, height: u32) -> Result<bool> {
        if size(self.out_rows, self.out_pitch)? > size(height, self.source_pitch)? {
            return Ok(false);
        }
        for y in (self.rows..self.out_rows).step_by(self.rows as usize) {
            let mid = window(y, self.rows.min(self.out_rows - y), self.mid_rows, 3, 2, 1)?;
            let raw = window(mid.first, mid.rows, height, 3, 2, 1)?;
            if size(y, self.out_pitch)? > size(raw.first, self.source_pitch)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn input_band_bytes(&self, height: u32) -> Result<u32> {
        let rows = self
            .rows
            .checked_mul(4)
            .and_then(|n| n.checked_add(3))
            .context("input band")?;
        size(rows.min(height), self.source_pitch)
    }

    pub(super) fn emit(
        self,
        first: &Op,
        second: &Op,
        scratch: Span,
        stream: bool,
        plan: &mut Vec<u8>,
    ) -> Result<()> {
        let (Op::Conv { dst: final_out, .. } | Op::AlignedConv { dst: final_out, .. }) = second
        else {
            bail!("unsupported strip consumer")
        };
        let mid_bytes = size(2 * self.rows + 1, self.mid_pitch)?;
        let stage = sub(scratch, mid_bytes, scratch.len - mid_bytes)?;
        let emit = |op: &Op, plan: &mut Vec<u8>| -> Result<()> {
            plan.extend(postcard::to_allocvec(op)?);
            Ok(())
        };
        let mut previous_input: Option<(u32, Span)> = None;
        for y in (0..self.out_rows).step_by(self.rows as usize) {
            let n = self.rows.min(self.out_rows - y);
            let w = window(y, n, self.mid_rows, 3, 2, 1)?;
            let mid = sub(scratch, 0, size(w.total, self.mid_pitch)?)?;
            let dest = sub(
                mid,
                size(w.prefix, self.mid_pitch)?,
                size(w.rows, self.mid_pitch)?,
            )?;
            // Convolution of padded zeros with bias need not be zero. Explicitly
            // zero just the missing *intermediate* rows after that rounding boundary.
            for (at, rows) in [
                (0, w.prefix),
                (w.prefix + w.rows, w.total - w.prefix - w.rows),
            ] {
                if rows != 0 {
                    emit(
                        &Op::PadCopy {
                            src: Span { start: 0, len: 0 },
                            dst: sub(mid, size(at, self.mid_pitch)?, size(rows, self.mid_pitch)?)?,
                            prefix: 0,
                        },
                        plan,
                    )?;
                }
            }
            let mut a = first.clone();
            match &mut a {
                Op::JoinedPointwise {
                    sources,
                    channels,
                    spatial,
                    dst,
                    ..
                } => {
                    for (src, &c) in sources
                        .iter_mut()
                        .zip(channels.iter())
                        .filter(|(_, c)| **c != 0)
                    {
                        let pitch = size(spatial[1], c)?;
                        *src = sub(*src, size(w.first, pitch)?, size(w.rows, pitch)?)?;
                    }
                    spatial[0] = w.rows;
                    *dst = dest;
                }
                Op::AlignedConv {
                    src, dst, hwc, pad, ..
                }
                | Op::Conv {
                    src, dst, hwc, pad, ..
                } => {
                    let raw = window(w.first, w.rows, hwc[0], 3, 2, 1)?;
                    let offset = size(raw.first, self.source_pitch)?;
                    let len = size(raw.rows, self.source_pitch)?;
                    let live = if stream {
                        let band = sub(*src, 0, len)?;
                        let mut keep = 0;
                        if let Some((last_offset, last_band)) = previous_input {
                            let advance = offset
                                .checked_sub(last_offset)
                                .context("input band order")?;
                            keep = last_band
                                .len
                                .checked_sub(advance)
                                .context("gap between input bands")?;
                            if keep != 0 {
                                // The two entry convolutions advance by at least four rows per
                                // output row and share at most three halo rows.
                                ensure!(advance >= keep, "overlapping input halo move");
                                emit(
                                    &Op::PadCopy {
                                        src: sub(last_band, advance, keep)?,
                                        dst: sub(band, 0, keep)?,
                                        prefix: 0,
                                    },
                                    plan,
                                )?;
                            }
                        }
                        let tail = sub(
                            band,
                            keep,
                            len.checked_sub(keep).context("input halo extent")?,
                        )?;
                        if tail.len != 0 {
                            emit(
                                &Op::ReadInput {
                                    dst: tail,
                                    offset: offset.checked_add(keep).context("input offset")?,
                                },
                                plan,
                            )?;
                        }
                        previous_input = Some((offset, band));
                        band
                    } else {
                        sub(*src, offset, len)?
                    };
                    let top_padding = raw.prefix == 1 && raw.rows / 2 + raw.rows % 2 == w.rows;
                    let keep = raw.rows == raw.total || top_padding;
                    *src = if keep {
                        live
                    } else {
                        let padded = sub(stage, 0, size(raw.total, self.source_pitch)?)?;
                        emit(
                            &Op::PadCopy {
                                src: live,
                                dst: padded,
                                prefix: size(raw.prefix, self.source_pitch)?,
                            },
                            plan,
                        )?;
                        padded
                    };
                    *dst = dest;
                    hwc[0] = if keep { raw.rows } else { raw.total };
                    pad[0] = u32::from(top_padding);
                }
                _ => bail!("unsupported strip producer"),
            }
            emit(&a, plan)?;
            let mut b = second.clone();
            if let Op::Conv {
                src, dst, hwc, pad, ..
            }
            | Op::AlignedConv {
                src, dst, hwc, pad, ..
            } = &mut b
            {
                *src = mid;
                *dst = sub(
                    *final_out,
                    size(y, self.out_pitch)?,
                    size(n, self.out_pitch)?,
                )?;
                hwc[0] = w.total;
                pad[0] = 0;
            }
            emit(&b, plan)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nomi::quant::Rounding;

    #[test]
    fn emitted_strips_match_full_layers_with_bias_and_odd_or_even_halos() {
        let span = |start, len| Span { start, len };
        let mut words = [0u32; 6];
        let data = bytemuck::cast_slice_mut::<_, u8>(&mut words);
        data[..9].copy_from_slice(&[0, 1, 0, 0, 3, 0, 0, 255, 0]);
        data[12..16].copy_from_slice(&19i32.to_le_bytes());
        data[16] = 1;
        data[20..22].copy_from_slice(&[2, 255]);
        let conv = |src, dst, h| Op::Conv {
            src,
            dst,
            hwc: [h, 1, 1],
            weights: span(0, 9),
            bias: span(12, 4),
            shifts: span(16, 1),
            kernel: [3, 3],
            stride: [2, 2],
            pad: [1, 1],
            groups: 1,
            lut: None,
        };
        for h in 3u32..=73 {
            for joined in [false, true] {
                let mid_h = if joined { h } else { h.div_ceil(2) };
                let out_h = mid_h.div_ceil(2);
                let mid = span(2 * h, mid_h);
                let out = span(2 * h + mid_h, out_h);
                let first = if joined {
                    Op::JoinedPointwise {
                        sources: [span(0, h), span(h, h), span(0, 0), span(0, 0)],
                        channels: [1, 1, 0, 0],
                        upsample: 0,
                        spatial: [h, 1],
                        dst: mid,
                        weights: span(20, 2),
                        bias: span(12, 4),
                        shifts: span(16, 1),
                        lut: None,
                    }
                } else {
                    conv(span(0, h), mid, h)
                };
                let second = conv(mid, out, mid_h);
                let reserve = 2 * TILE_ROWS
                    + 1
                    + if joined || h.is_multiple_of(2) {
                        0
                    } else {
                        4 * TILE_ROWS + 3
                    };
                let tile = Pair {
                    rows: TILE_ROWS,
                    middle: 0,
                    output: 0,
                    scratch: reserve,
                    mid_rows: mid_h,
                    mid_pitch: 1,
                    out_rows: out_h,
                    out_pitch: 1,
                    source_pitch: 1,
                };
                let widths: Vec<_> = std::iter::successors(Some(tile), |t| t.widen()).collect();
                let scratch = span(
                    out.start + out.len,
                    widths.last().expect("initial tile").scratch,
                );
                let mut plans = Vec::new();
                for width in widths {
                    let band = span(scratch.start, width.scratch);
                    let mut ops = Vec::new();
                    width.emit(&first, &second, band, false, &mut ops).unwrap();
                    plans.push((ops, out, false));
                    if !joined {
                        let mut streamed = Vec::new();
                        width
                            .emit(&first, &second, band, true, &mut streamed)
                            .unwrap();
                        plans.push((streamed, out, true));
                    }
                    if !joined && width.can_reuse_image(h).unwrap() {
                        let overlapping = span(0, out.len);
                        let next = conv(mid, overlapping, mid_h);
                        let mut ops = Vec::new();
                        width.emit(&first, &next, band, false, &mut ops).unwrap();
                        plans.push((ops, overlapping, false));
                    }
                }
                let input = (0..scratch.start + scratch.len)
                    .map(|v| (v * 37 + 3) as i8)
                    .collect::<Vec<_>>();
                for rounding in [Rounding::HalfUp, Rounding::HalfEven] {
                    let mut reference = input.clone();
                    for op in [&first, &second] {
                        op.execute(data, rounding, &mut reference).unwrap();
                    }
                    for (ops, dest, streamed) in &plans {
                        let mut actual = input.clone();
                        let mut cursor = 0;
                        if *streamed {
                            actual.fill(-1);
                        }
                        let mut remaining = ops.as_slice();
                        while !remaining.is_empty() {
                            let (op, rest) = postcard::take_from_bytes::<Op>(remaining).unwrap();
                            match op {
                                Op::ReadInput { dst, offset } => {
                                    assert_eq!(cursor, offset as usize);
                                    let end = cursor + dst.len as usize;
                                    actual[dst.start as usize..][..dst.len as usize]
                                        .copy_from_slice(&input[cursor..end]);
                                    cursor = end;
                                }
                                op => op.execute(data, rounding, &mut actual).unwrap(),
                            }
                            remaining = rest;
                        }
                        if *streamed {
                            assert_eq!(cursor, h as usize);
                        }
                        assert_eq!(
                            dest.read(&actual),
                            out.read(&reference),
                            "height {h}, joined {joined}"
                        );
                    }
                }
            }
        }
    }
}
