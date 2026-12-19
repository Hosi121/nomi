//! Ordered projections for the 400-point DFT and both three-tap convolutions.
//! The convolutions share a tile of first-layer outputs and one retained frame.
use alloc::{vec, vec::Vec};
use core::{f32::consts::TAU, ops::Range};
use nomi::conv::{self, PlaneExecutor};
use nomi_model_io::{Error, FeatureValues, ModelIo};

use crate::{D, FRAMES, POSITIONS, archive::Archive, layers::gelu};

#[cfg(test)]
mod reference;

const MELS: usize = 80;
const FFT: usize = 400;
const BINS: usize = FFT / 2 + 1;
const HOP: usize = 160;
const SAMPLES: usize = FRAMES * HOP;
// Whole eight-position S3 and six-position P4 strips.
const TILE: usize = 24;

fn project(
    source: &[f32],
    weights: &[f32],
    output: &mut [f32],
    width: usize,
    planes: &dyn PlaneExecutor,
) -> Result<(), Error> {
    if !conv::POINTWISE_FMA {
        return conv::accumulate_pointwise(source, weights, output, width, planes)
            .map_err(|_| Error::Shape);
    }
    // The original DFT and 1x3 convolutions always round twice.
    let channels = source.len() / width;
    planes.for_each(output, width, source.len(), &mut || {}, &|row, dst| {
        for (&w, values) in weights[row * channels..]
            .iter()
            .zip(source.chunks_exact(width))
        {
            for (sum, &value) in dst.iter_mut().zip(values) {
                *sum += w * value;
            }
        }
    });
    Ok(())
}

fn log_mel(archive: &Archive, io: &mut impl ModelIo) -> Result<(Vec<f32>, usize), Error> {
    let bytes = usize::try_from(io.len(1)?).map_err(|_| Error::Shape)?;
    if bytes == 0 || bytes % 2 != 0 || bytes > SAMPLES * 2 {
        return Err(Error::Shape);
    }
    let mut pcm = vec![0i16; bytes / 2];
    io.read(1, 0, bytemuck::cast_slice_mut(&mut pcm))?;
    let filters = archive.floats(io, "mel", MELS * BINS)?;
    // The input is bounded PCM, so every power is finite. The bins
    // outside each triangular filter only add zero before the log floor.
    let spans: Vec<_> = filters
        .chunks_exact(BINS)
        .map(|f| {
            let first = f.iter().position(|&v| v != 0.).unwrap_or(0);
            let end = f.iter().rposition(|&v| v != 0.).map_or(0, |i| i + 1);
            first..end
        })
        .collect();
    let roots: Vec<_> = (0..FFT)
        .map(|n| {
            let angle = TAU * n as f32 / FFT as f32;
            (libm::cosf(angle), libm::sinf(angle))
        })
        .collect();
    let mut basis = FeatureValues::zeros(2 * BINS * FFT)?;
    for (k, pair) in basis.chunks_exact_mut(2 * FFT).enumerate() {
        let (cos, sin) = pair.split_at_mut(FFT);
        for n in 0..FFT {
            (cos[n], sin[n]) = roots[(k * n) % FFT];
        }
    }
    let mut mels = vec![-10.; FRAMES * MELS];
    let mut signal = FeatureValues::zeros(FFT * TILE)?;
    let mut projected = FeatureValues::zeros(2 * BINS * TILE)?;
    let mut power = FeatureValues::zeros(BINS * TILE)?;
    let active = FRAMES.min((pcm.len() + FFT / 2).div_ceil(HOP));
    for first in (0..active).step_by(TILE) {
        let count = (active - first).min(TILE);
        for (n, row) in signal.chunks_exact_mut(TILE).enumerate() {
            let hann = 0.5 - 0.5 * roots[n].0;
            for (j, value) in row[..count].iter_mut().enumerate() {
                // Reflection is at the boundaries of the full 30 s waveform.
                let index = ((first + j) * HOP + n).abs_diff(FFT / 2);
                let index = if index >= SAMPLES {
                    2 * (SAMPLES - 1) - index
                } else {
                    index
                };
                *value = pcm.get(index).copied().unwrap_or(0) as f32 * hann / 32768.;
            }
        }
        projected.fill(0.);
        project(&signal, &basis, &mut projected, TILE, io.planes())?;
        for (out, pair) in power
            .chunks_exact_mut(TILE)
            .zip(projected.chunks_exact(2 * TILE))
        {
            let (re, im) = pair.split_at(TILE);
            for ((mag, &r), &i) in out.iter_mut().zip(re).zip(im) {
                *mag = r * r + i * i;
            }
        }
        let tile = &mut mels[first * MELS..][..count * MELS];
        io.planes()
            .for_each(tile, MELS, MELS * 64, &mut || {}, &|t, mel| {
                for ((val, filter), span) in
                    mel.iter_mut().zip(filters.chunks_exact(BINS)).zip(&spans)
                {
                    let energy: f32 = span.clone().map(|k| power[k * TILE + t] * filter[k]).sum();
                    *val = libm::log10f(energy.max(1e-10));
                }
            });
    }
    let maximum = mels[..active * MELS].iter().copied().fold(-10., f32::max);
    for v in &mut mels {
        *v = (v.max(maximum - 8.) + 4.) * 0.25;
    }
    Ok((mels, active))
}

/// An output centered at y * stride uses three input frames. Every tap must
/// lie in the constant span, including at the true clip boundaries.
fn constant_outputs(input: Range<usize>, stride: usize) -> Range<usize> {
    (input.start + 1).div_ceil(stride)..input.end.saturating_sub(1).div_ceil(stride)
}

pub fn frontend(archive: &Archive, io: &mut impl ModelIo) -> Result<Vec<f32>, Error> {
    let mut x = vec![0.; POSITIONS * D];
    let (mels, active) = log_mel(archive, io)?;
    convolutions(archive, io, &mels, active, &mut x)?;
    Ok(x)
}

struct Filter {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Filter {
    fn load(
        archive: &Archive,
        io: &mut impl ModelIo,
        index: usize,
        channels: usize,
    ) -> Result<Self, Error> {
        let name = alloc::format!("encoder.conv{index}");
        Ok(Self {
            weight: archive.floats(io, &alloc::format!("{name}.weight"), D * channels * 3)?,
            bias: archive.floats(io, &alloc::format!("{name}.bias"), D)?,
        })
    }

    fn run(&self, io: &impl ModelIo, input: &[f32], out: &mut [f32]) -> Result<(), Error> {
        let count = out.len() / D;
        for (plane, &bias) in out.chunks_exact_mut(count).zip(&self.bias) {
            plane.fill(bias);
        }
        project(input, &self.weight, out, count, io.planes())?;
        gelu(io, out);
        Ok(())
    }
}

fn convolutions(
    archive: &Archive,
    io: &mut impl ModelIo,
    mels: &[f32],
    active: usize,
    x: &mut [f32],
) -> Result<(), Error> {
    let conv1 = Filter::load(archive, io, 1, MELS)?;
    let conv2 = Filter::load(archive, io, 2, D)?;
    let mut patches = FeatureValues::zeros(3 * D * TILE)?;
    let mut hidden = FeatureValues::zeros(2 * TILE * D)?;
    let mut previous = vec![0.; D];
    let mut output = FeatureValues::zeros(TILE * D)?;
    let constant = constant_outputs(constant_outputs(active..FRAMES, 1), 2);
    let mut first = 0;
    while first < POSITIONS {
        let rows = (POSITIONS - first).min(TILE);
        let frames = 2 * rows;
        // Keep the stored [channel, tap] order of both convolutions.
        let input = &mut patches[..3 * MELS * frames];
        for (c, taps) in input.chunks_exact_mut(3 * frames).enumerate() {
            for (tap, lane) in taps.chunks_exact_mut(frames).enumerate() {
                for (j, v) in lane.iter_mut().enumerate() {
                    let i = 2 * first + j + tap;
                    *v = if i == 0 || i > FRAMES {
                        0.
                    } else {
                        mels[(i - 1) * MELS + c]
                    };
                }
            }
        }
        let states = &mut hidden[..frames * D];
        conv1.run(io, input, states)?;
        // Second-layer row y consumes first-layer rows 2y-1, 2y, 2y+1.
        let input = &mut patches[..3 * D * rows];
        for ((taps, plane), saved) in input
            .chunks_exact_mut(3 * rows)
            .zip(states.chunks_exact(frames))
            .zip(&mut previous)
        {
            for (i, pair) in plane.chunks_exact(2).enumerate() {
                taps[i] = *saved;
                taps[rows + i] = pair[0];
                taps[2 * rows + i] = pair[1];
                *saved = pair[1];
            }
        }
        let result = &mut output[..D * rows];
        conv2.run(io, input, result)?;
        for (c, plane) in result.chunks_exact(rows).enumerate() {
            for (dst, &v) in x[first * D..].chunks_exact_mut(D).zip(plane) {
                dst[c] = v;
            }
        }
        first += rows;
        // Also keep the carried frame constant. The last tile always runs
        // because the final convolution can see the end of the waveform.
        let last = (POSITIONS - 1) / TILE * TILE;
        if first < last && constant.contains(&(first - 1)) {
            for i in first..last {
                x.copy_within((first - 1) * D..first * D, i * D);
            }
            first = last;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_spans_include_only_complete_three_tap_windows() {
        for size in 1..36 {
            for first in 0..=size {
                for end in first..=size {
                    for stride in [1, 2] {
                        let inputs = first..end;
                        let outputs = constant_outputs(inputs.clone(), stride);
                        for y in 0..size.div_ceil(stride) {
                            let center = y * stride;
                            let constant = center >= 1
                                && (center - 1..=center + 1).all(|i| inputs.contains(&i));
                            assert_eq!(outputs.contains(&y), constant);
                        }
                    }
                }
            }
        }
    }

    fn identical(actual: &[f32], reference: &[f32]) {
        assert_eq!(actual.len(), reference.len());
        for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "at {i}");
        }
    }

    #[test]
    #[ignore = "requires the trained archive at NOMI_WHISPER_MODEL"]
    fn tiled_convolutions_match_dense_including_the_final_reflection() {
        let mut io = crate::test_io::Memory::trained(false);
        let archive = Archive::open(&mut io).unwrap();
        for active in [
            0,
            1,
            TILE - 1,
            TILE,
            TILE + 1,
            2 * TILE - 4,
            2 * TILE - 3,
            2 * TILE - 2,
            210,
            FRAMES - 2 * TILE,
            FRAMES - 2,
            FRAMES - 1,
            FRAMES,
        ] {
            let mut mels = vec![-0.875; FRAMES * MELS];
            for (i, v) in mels[..active * MELS].iter_mut().enumerate() {
                *v = (i % 37) as f32 * 0.0625 - 1.;
            }
            let mut dense = vec![0.; D * POSITIONS];
            let mut actual = vec![0.; D * POSITIONS];
            reference::convolutions(&archive, &mut io, mels.clone(), &mut dense).unwrap();
            io.files[3].clear();
            convolutions(&archive, &mut io, &mels, active, &mut actual).unwrap();
            assert!(io.files[3].is_empty());
            identical(&actual, &dense);
        }
    }

    #[test]
    #[ignore = "requires NOMI_WHISPER_MODEL and its companion input.bin"]
    fn ordered_dft_and_filters_match_every_mel_value() {
        let mut io = crate::test_io::Memory::trained(true);
        let archive = Archive::open(&mut io).unwrap();
        for (case, samples) in [
            io.files[1].len() / 2,
            1,
            23 * HOP,
            25 * HOP,
            SAMPLES - 1,
            SAMPLES,
        ]
        .into_iter()
        .enumerate()
        {
            if case != 0 {
                io.files[1].resize(samples * 2, 0);
                for (i, sample) in io.files[1].rchunks_exact_mut(2).take(FFT).enumerate() {
                    sample.copy_from_slice(&((i * 5051) as i16).to_le_bytes());
                }
            }
            let (expected, frames) = reference::log_mel(&archive, &mut io).unwrap();
            let (actual, count) = log_mel(&archive, &mut io).unwrap();
            assert_eq!(count, frames);
            identical(&actual, &expected);
        }
    }
}
