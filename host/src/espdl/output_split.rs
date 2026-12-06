//! Write each contiguous group of packed output filters directly to its
//! consumer tensor. A channel split otherwise copies strided NHWC pixels.
use super::{Graph, Step, axis};
use anyhow::{Context, Result, ensure};
use nomi::{graph::Span, qgraph::Op};
use std::collections::{HashMap, HashSet};

pub(super) fn candidates(
    g: &Graph<'_>,
    shapes: &HashMap<String, Vec<usize>>,
    steps: &[Step<'_>],
) -> Result<HashSet<usize>> {
    let mut uses = HashMap::<&str, usize>::new();
    for input in g.nodes.iter().flat_map(|n| &n.ins).chain(&g.outputs) {
        *uses.entry(input).or_default() += 1;
    }
    let mut result = HashSet::new();
    for (i, pair) in steps.windows(2).enumerate() {
        let (producer, split) = (&pair[0], pair[1].n);
        let [whole] = producer.outputs() else {
            continue;
        };
        if producer.n.op != "Conv"
            || producer.n.text("quant_type")? != "S8"
            || split.op != "Split"
            || split.ins.first() != Some(whole)
            || uses.get(whole.as_str()) != Some(&1)
            || split.outs.len() < 2
        {
            continue;
        }
        let rank = shapes[whole].len();
        if rank == 4
            && axis(split.int("axis")?, rank)? == 3
            && producer.n.int("group")? == 1
            && split.outs.iter().all(|p| shapes[p][3].is_multiple_of(16))
        {
            result.insert(i);
        }
    }
    Ok(result)
}

pub(super) fn emit(producer: &Op, parts: &[(Span, u32)], bytes: &mut Vec<u8>) -> Result<()> {
    let mut first = 0u32;
    for &(part, channels) in parts {
        let mut op = producer.clone();
        let (dst, filter, biases, shifts) = match &mut op {
            Op::Conv {
                dst,
                weights,
                bias,
                shifts,
                groups: 1,
                ..
            }
            | Op::JoinedPointwise {
                dst,
                weights,
                bias,
                shifts,
                ..
            } => (dst, weights, bias, shifts),
            _ => anyhow::bail!("expected dense output-channel filters"),
        };
        let total = shifts.len;
        ensure!(
            total != 0 && channels != 0 && first.checked_add(channels).is_some_and(|v| v <= total)
        );
        let cut = |s: Span| -> Result<Span> {
            let blocks = total / 16;
            ensure!(
                total.is_multiple_of(16)
                    && channels.is_multiple_of(16)
                    && s.len.is_multiple_of(blocks)
            );
            let pitch = s.len / blocks;
            Ok(Span {
                start: s
                    .start
                    .checked_add(first / 16 * pitch)
                    .context("parameter offset")?,
                len: channels / 16 * pitch,
            })
        };
        *dst = part;
        *filter = cut(*filter)?;
        *biases = cut(*biases)?;
        *shifts = cut(*shifts)?;
        first += channels;
        bytes.extend(postcard::to_allocvec(&op)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nomi::quant::Rounding;

    #[test]
    fn independent_filters_reproduce_the_interleaved_output_without_new_weights() {
        let span = |start, len| Span { start, len };
        let src = span(0, 12);
        let dst = span(12, 4 * 48);
        let mut bank = [0u32; 96];
        let data = bytemuck::cast_slice_mut::<_, u8>(&mut bank);
        for (i, v) in data[..3 * 48].iter_mut().enumerate() {
            *v = (i * 23) as u8;
        }
        for i in 0..48 {
            data[144 + i * 4..][..4].copy_from_slice(&(i as i32 * 57 - 999).to_le_bytes());
        }
        data[336..384].fill(6);
        let op = Op::Conv {
            src,
            dst,
            weights: span(0, 144),
            bias: span(144, 192),
            shifts: span(336, 48),
            hwc: [1, 4, 3],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            lut: None,
        };
        let mut serial: Vec<_> = (0..204).map(|i| (i * 7) as i8).collect();
        let mut split = serial.clone();
        op.execute(data, Rounding::HalfEven, &mut serial).unwrap();
        let mut code = vec![];
        emit(&op, &[(span(12, 64), 16), (span(76, 128), 32)], &mut code).unwrap();
        let mut bytes = code.as_slice();
        while !bytes.is_empty() {
            let (op, rest) = postcard::take_from_bytes::<Op>(bytes).unwrap();
            op.execute(data, Rounding::HalfEven, &mut split).unwrap();
            bytes = rest;
        }
        for i in 0..4 {
            assert_eq!(serial[12 + i * 48..][..16], split[12 + i * 16..][..16]);
            assert_eq!(serial[28 + i * 48..][..32], split[76 + i * 32..][..32]);
        }
    }
}
