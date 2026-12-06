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
    let plan = postcard::to_allocvec(&op)?;
    let mut model = qgraph::MAGIC.to_vec();
    for word in [
        16 + n,
        0,
        16,
        0,
        6,
        plan.len(),
        data.len(),
        2 + usize::from(even),
    ] {
        model.extend_from_slice(&(word as u32).to_le_bytes());
    }
    for group in 0..6 {
        let start = group * n / 6;
        let end = (group + 1) * n / 6;
        for word in [16 + start, end - start, 0] {
            model.extend_from_slice(&(word as u32).to_le_bytes());
        }
    }
    model.extend(plan);
    model.resize(model.len().next_multiple_of(16), 0);
    model.extend(data);
    let reference: Vec<u8> = cases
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
    let mut arena = vec![0i8; 16 + n];
    let test = qgraph::Model::load(&model).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    test.run(&mut arena).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(bytemuck::cast_slice::<i8, u8>(&arena[16..]) == reference);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("model.q8"), model)?;
    fs::write(dir.join("reference.i8"), reference)?;
    println!("{n} output lanes");
    Ok(())
}
