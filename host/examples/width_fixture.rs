//! One dense NHWC convolution in a pack for the six-head ESP-IDF verifier.
//! Keep the expected output independent of the packed kernel and scheduler.
use anyhow::{Context, Result, bail};
use nomi::{graph::Span, qgraph::Op};
use std::{env, fs, path::PathBuf};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let even = match args.next().as_deref() {
        Some("s3") => false,
        Some("p4") => true,
        _ => bail!("expected s3 or p4"),
    };
    let fixture = args.next();
    let (height, width, channels, kernel, filters) = match fixture.as_deref() {
        Some("tdnn5") => (1, 300, 80, 5, 256),
        Some("tdnn1") => (1, 286, 256, 1, 256),
        Some("mobile7") => (7, 7, 576, 1, 160),
        Some("mobile-expand") => (7, 7, 160, 1, 960),
        Some("mobile-project") => (7, 7, 960, 1, 160),
        Some("mobile-last") => (7, 7, 960, 1, 320),
        Some("mobile-head") => (7, 7, 320, 1, 1280),
        Some("tdnn-out") => (1, 286, 256, 1, 800),
        Some("short") => (1, 3, 32, 1, 32),
        Some("two") => (1, 2, 128, 1, 256),
        Some("three") => (1, 3, 128, 1, 256),
        Some("four") => (1, 4, 128, 1, 256),
        Some("eight") => (1, 8, 128, 1, 256),
        Some("below") => (1, 3, 128, 1, 128),
        // A 57-byte row pitch varies the input alignment. Each output pixel
        // holds two 16-channel blocks with independent filter cursors.
        Some("rgb3") => (16, 19, 3, 3, 32),
        Some("clipped3") => (5, 7, 16, 3, 32),
        _ => bail!("unknown convolution fixture"),
    };
    // Padding by two exposes every 1..3 row/column combination, including
    // a single 16-channel tile and singleton output strips at the boundary.
    let rgb = fixture.as_deref() == Some("rgb3");
    let (kernel_rows, pad) = if rgb || fixture.as_deref() == Some("clipped3") {
        (3, 2)
    } else {
        (1, 0)
    };
    let dir = PathBuf::from(args.next().context("output directory")?);
    anyhow::ensure!(args.next().is_none());
    let taps = channels * kernel * kernel_rows;
    let weight = |f: usize, tap: usize| ((f * 7 + tap * 13 + f * tap) % 15) as i32 - 7;
    let bias = |f: usize| (f * 11 % 251) as i32 - 125;
    let input = |i: usize| (i * 37 % 65) as i32;
    let shift = 7;
    let mut data = Vec::new();
    for block in (0..filters).step_by(16) {
        for t in 0..taps {
            data.extend((block..block + 16).map(|f| weight(f, t) as i8 as u8));
        }
        if rgb {
            // AlignedConv pads each 16-output filter to a whole input vector.
            data.resize(data.len() + (taps.next_multiple_of(16) - taps) * 16, 0);
        }
    }
    let bias_at = data.len();
    for f in 0..filters {
        data.extend(bias(f).to_le_bytes());
    }
    let shift_at = data.len();
    data.resize(shift_at + filters, shift as u8);
    let span = |start, len| Span {
        start: start as u32,
        len: len as u32,
    };
    let inputs = height * width * channels;
    let rows = height + 2 * pad - kernel_rows + 1;
    let cols = width + 2 * pad - kernel + 1;
    let outputs = rows * cols * filters;
    macro_rules! conv {
        ($kind:ident) => {
            Op::$kind {
                src: span(0, inputs),
                dst: span(inputs, outputs),
                weights: span(0, bias_at),
                bias: span(bias_at, filters * 4),
                shifts: span(shift_at, filters),
                hwc: [height as u32, width as u32, channels as u32],
                kernel: [kernel_rows as u32, kernel as u32],
                stride: [1, 1],
                pad: [pad as u32; 2],
                groups: 1,
                lut: None,
            }
        };
    }
    let op = if rgb { conv!(AlignedConv) } else { conv!(Conv) };
    let plan = postcard::to_allocvec(&op)?;
    let mut pack = nomi::qgraph::MAGIC.to_vec();
    for word in [
        inputs + outputs,
        0,
        inputs,
        0,
        6,
        plan.len(),
        data.len(),
        2 + usize::from(even),
    ] {
        pack.extend((word as u32).to_le_bytes());
    }
    for head in 0..6 {
        let first = head * outputs / 6;
        for word in [inputs + first, (head + 1) * outputs / 6 - first, 0] {
            pack.extend((word as u32).to_le_bytes());
        }
    }
    pack.extend(plan);
    pack.resize(pack.len().next_multiple_of(16), 0);
    pack.extend(data);
    let mut reference = Vec::with_capacity(outputs);
    for y in 0..rows {
        for x in 0..cols {
            for f in 0..filters {
                let mut sum = bias(f);
                for ky in 0..kernel_rows {
                    for kx in 0..kernel {
                        if !(pad..pad + height).contains(&(y + ky))
                            || !(pad..pad + width).contains(&(x + kx))
                        {
                            continue;
                        }
                        let first = ((y + ky - pad) * width + x + kx - pad) * channels;
                        let tap = (ky * kernel + kx) * channels;
                        for c in 0..channels {
                            sum += input(first + c) * weight(f, tap + c);
                        }
                    }
                }
                let floor = sum >> shift;
                let rem = sum - (floor << shift);
                let half = 1 << (shift - 1);
                let rounded =
                    floor + i32::from(rem > half || rem == half && (!even || floor & 1 != 0));
                reference.push(rounded.clamp(-128, 127) as i8 as u8);
            }
        }
    }
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("model.q8"), pack)?;
    fs::write(dir.join("reference.i8"), reference)?;
    Ok(())
}
