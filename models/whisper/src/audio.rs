use alloc::{vec, vec::Vec};
use core::f32::consts::TAU;
use nomi::{
    Image,
    conv::{Conv2d, Layer},
};
use nomi_model_io::{Error, ModelIo};

use crate::{
    D, FRAMES, POSITIONS, TILE,
    archive::{Archive, read_floats, write_floats},
    layers::{gelu, transpose},
};

const MELS: usize = 80;
const FFT: usize = 400;
const BINS: usize = FFT / 2 + 1;
const HOP: usize = 160;
const SAMPLES: usize = FRAMES * HOP;

/// 400-point real DFT with periodic Hann window. The table is reused between
/// frames. Zero frames in the 30 s padding have an analytical power of zero.
fn log_mel(archive: &Archive, io: &mut impl ModelIo) -> Result<Vec<f32>, Error> {
    let bytes = usize::try_from(io.len(1)?).map_err(|_| Error::Shape)?;
    if bytes == 0 || bytes % 2 != 0 || bytes > SAMPLES * 2 {
        return Err(Error::Shape);
    }
    let mut pcm = vec![0i16; bytes / 2];
    io.read(1, 0, bytemuck::cast_slice_mut(&mut pcm))?;
    let filters = archive.floats(io, "mel", MELS * BINS)?;
    let roots: Vec<_> = (0..FFT)
        .map(|n| {
            let angle = TAU * n as f32 / FFT as f32;
            (libm::cosf(angle), libm::sinf(angle))
        })
        .collect();
    let basis: Vec<_> = (0..BINS * FFT)
        .map(|i| roots[(i / FFT * (i % FFT)) % FFT])
        .collect();

    let mut mels = vec![-10.; FRAMES * MELS];
    let mut maximum = -10f32;
    let mut signal = vec![0.; FFT];
    let mut power = vec![0.; BINS];
    for (t, mel) in mels.chunks_exact_mut(MELS).enumerate() {
        if t * HOP >= pcm.len() + FFT / 2 {
            break;
        }
        for (n, value) in signal.iter_mut().enumerate() {
            // torch.stft(center=True, pad_mode="reflect") on the 30 s waveform.
            let index = (t * HOP + n).abs_diff(FFT / 2);
            let index = if index >= SAMPLES {
                2 * (SAMPLES - 1) - index
            } else {
                index
            };
            *value =
                pcm.get(index).copied().unwrap_or(0) as f32 * (0.5 - 0.5 * roots[n].0) / 32768.;
        }
        for (mag, twiddle) in power.iter_mut().zip(basis.chunks_exact(FFT)) {
            let (mut re, mut im) = (0., 0.);
            for (&value, &(cos, sin)) in signal.iter().zip(twiddle) {
                re += value * cos;
                im += value * sin;
            }
            *mag = re * re + im * im;
        }
        for (val, filter) in mel.iter_mut().zip(filters.chunks_exact(BINS)) {
            let energy: f32 = power.iter().zip(filter).map(|(a, b)| a * b).sum();
            *val = libm::log10f(energy.max(1e-10));
            maximum = maximum.max(*val);
        }
    }
    for v in &mut mels {
        *v = (v.max(maximum - 8.) + 4.) * 0.25;
    }
    Ok(mels)
}

/// Slice each 3-tap convolution with one real neighboring frame on either
/// side. Only true clip boundaries see zeros. File 3 holds the first layer.
pub fn frontend(archive: &Archive, io: &mut impl ModelIo) -> Result<Vec<f32>, Error> {
    // Allocate the long-lived residual before the temporary frontend arrays.
    // This leaves a contiguous region for the MLP weights on an 8 MiB heap.
    let mut x = vec![0.; POSITIONS * D];
    let mut mels = log_mel(archive, io)?;
    for (pass, channels, stride, count) in [(1, MELS, 1, FRAMES), (2, D, 2, POSITIONS)] {
        let name = alloc::format!("encoder.conv{pass}");
        let weights = archive.floats(io, &alloc::format!("{name}.weight"), D * channels * 3)?;
        let bias = archive.floats(io, &alloc::format!("{name}.bias"), D)?;
        for first in (0..count).step_by(TILE) {
            let rows = TILE.min(count - first);
            let width = (rows - 1) * stride + 3;
            let mut input = vec![0.; width * channels];
            let left = (first * stride).saturating_sub(1);
            let dest = usize::from(first == 0);
            let inside = (FRAMES - left).min(width - dest);
            let dest = &mut input[dest * channels..][..inside * channels];
            if pass == 1 {
                dest.copy_from_slice(&mels[left * channels..][..dest.len()]);
            } else {
                read_floats(io, 3, (left * channels * 4) as u64, dest)?;
            }
            let image = Image {
                channels,
                height: 1,
                width,
            };
            let shape =
                Conv2d::new(image, D, [1, 3], [1, stride], [0, 0], 1).map_err(|_| Error::Shape)?;
            let layer = Layer::fp32(shape, &weights, &bias, false).map_err(|_| Error::Shape)?;
            let mut projected = vec![0.; D * rows];
            layer
                .run(&transpose(&input, channels), &mut projected)
                .map_err(|_| Error::Shape)?;
            gelu(&mut projected);
            let projected = transpose(&projected, rows);
            if pass == 1 {
                write_floats(io, 3, (first * D * 4) as u64, &projected)?;
            } else {
                x[first * D..][..projected.len()].copy_from_slice(&projected);
            }
        }
        mels = Vec::new();
    }
    Ok(x)
}
