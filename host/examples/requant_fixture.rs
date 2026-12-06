//! Generate a small model for the ESP-IDF six-output verifier. Zero weights
//! make each bias the exact accumulator, including at half-integer ties.
use anyhow::{Context, Result, ensure};
use nomi::{graph::Span, qgraph};
use std::{env, fs, path::PathBuf};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let target = args.next().context("expected s3 or p4")?;
    let dir = PathBuf::from(args.next().context("expected output directory")?);
    ensure!(matches!(target.as_str(), "s3" | "p4") && args.next().is_none());
    let even = target == "p4";
    let mut cases = Vec::new();
    for shift in -31i8..=31 {
        let d = 1i64 << shift.max(0);
        // A legitimate 16-tap layer must reserve headroom even for zero weights.
        let headroom = i64::from(i32::MAX) - 16 * 16384;
        let block = cases.len();
        for floor in [-129, -128, -127, -3, -2, -1, 0, 1, 2, 3, 126, 127, 128] {
            for delta in [-1, 0, 1] {
                let value = (floor * d + d / 2 + delta).clamp(-headroom, headroom);
                cases.push((value, shift));
            }
        }
        cases.extend([(-headroom, shift), (headroom, shift)]);
        while !(cases.len() - block).is_multiple_of(16) {
            cases.push((0, shift));
        }
    }
    // Every lane in these blocks has its own shift.
    for shift in 0..32 {
        cases.push(((1i64 << shift) / 2, shift));
    }
    let sweep = cases.len();
    // Include every possible signed activation plus a one-byte scalar tail.
    for i in 0..272 {
        cases.push((2 * ((i % 256) - 128), 1));
    }
    let n = cases.len();
    let mut data = vec![0u8; 16 * n];
    let bias = data.len();
    for &(value, _) in &cases {
        data.extend_from_slice(&(value as i32).to_le_bytes());
    }
    let shifts = data.len();
    data.extend(cases.iter().map(|&(_, shift)| shift as u8));
    let span = |start, len| Span {
        start: start as u32,
        len: len as u32,
    };
    let op = qgraph::Op::Conv {
        src: span(0, 16),
        dst: span(16, n),
        weights: span(0, bias),
        bias: span(bias, 4 * n),
        shifts: span(shifts, n),
        hwc: [1, 1, 16],
        kernel: [1, 1],
        stride: [1, 1],
        pad: [0, 0],
        groups: 1,
        lut: None,
    };
    let mut plan = postcard::to_allocvec(&op)?;
    let activation = |x: u8, column: usize| {
        x.wrapping_mul((2 * column + 1) as u8)
            .wrapping_add((17 * column) as u8)
    };
    let bank = data.len().next_multiple_of(16);
    data.resize(bank + 1024, 0);
    let mut outputs = vec![span(16, n)];
    for column in 0..4 {
        for raw in 0..256 {
            let x = raw as u8;
            let index = if even {
                4 * raw + column
            } else {
                256 * column + (raw ^ 128)
            };
            data[bank + index] = activation(x, column);
        }
        let table = if even {
            span(bank + column, 1021)
        } else {
            span(bank + 256 * column, 256)
        };
        let dst = span(16 + n + 272 * column, 257);
        plan.extend(postcard::to_allocvec(&qgraph::Op::Lut {
            src: span(16 + sweep, 257),
            dst,
            table,
        })?);
        outputs.push(dst);
    }
    outputs.push(span(16 + sweep, 1));
    let arena_len = 16 + n + 4 * 272;
    let mut model = qgraph::MAGIC.to_vec();
    for word in [
        arena_len,
        0,
        16,
        0,
        outputs.len(),
        plan.len(),
        data.len(),
        2 + usize::from(even),
    ] {
        model.extend_from_slice(&(word as u32).to_le_bytes());
    }
    for dst in &outputs {
        for word in [dst.start, dst.len, 0] {
            model.extend_from_slice(&word.to_le_bytes());
        }
    }
    model.extend(plan);
    model.resize(model.len().next_multiple_of(16), 0);
    model.extend(data);
    let mut reference: Vec<u8> = cases
        .iter()
        .map(|&(value, shift)| {
            let rounded = if shift <= 0 {
                value << -shift
            } else {
                let d = 1i64 << shift;
                let base = value.div_euclid(d);
                let twice = 2 * value.rem_euclid(d);
                base + i64::from(twice > d || (twice == d && (!even || base % 2 != 0)))
            };
            rounded.clamp(-128, 127) as i8 as u8
        })
        .collect();
    for column in 0..4 {
        for i in 0..257 {
            reference.push(activation((i as u8).wrapping_sub(128), column));
        }
    }
    reference.push(-128i8 as u8);
    let mut arena = vec![0i8; arena_len];
    let test = qgraph::Model::load(&model).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    test.run(&mut arena).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut offset = 0;
    for dst in outputs {
        let actual = &arena[dst.start as usize..][..dst.len as usize];
        ensure!(
            bytemuck::cast_slice::<i8, u8>(actual) == &reference[offset..offset + actual.len()]
        );
        offset += actual.len();
    }
    let count = reference.len();
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("model.q8"), model)?;
    fs::write(dir.join("reference.i8"), reference)?;
    println!("{count} output lanes");
    Ok(())
}
