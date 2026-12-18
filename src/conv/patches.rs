use super::{Error, Image, PlaneExecutor};
use core::ops::Range;

/// Pack a strip of stride-one 3×3 patches for a planar FP32 projection.
/// `input` is the CHW band including one halo row on either side where
/// available. `first` counts pixels from the start of the output band.
/// Each plane of `patch` holds `pitch` consecutive pixels, in channel
/// then kernel-row then kernel-column order. Image borders and any unused
/// positions in the final strip are zero padded.
pub fn pack_3x3(
    image: Image,
    rows: Range<usize>,
    input: &[f32],
    first: usize,
    pitch: usize,
    patch: &mut [f32],
    executor: &dyn PlaneExecutor,
) -> Result<(), Error> {
    image.elements()?;
    if rows.is_empty() || rows.end > image.height || pitch == 0 {
        return Err(Error::InvalidShape);
    }
    let w = image.width;
    let n = rows.len() * w;
    let first_row = rows.start.saturating_sub(1);
    let plane = (rows.end.saturating_add(1).min(image.height) - first_row) * w;
    let taps = pitch.checked_mul(9).ok_or(Error::SizeOverflow)?;
    if first >= n
        || plane * image.channels != input.len()
        || taps.checked_mul(image.channels) != Some(patch.len())
    {
        return Err(Error::Length);
    }
    let count = (n - first).min(pitch);
    // One independent plane per channel. Count both the load and
    // the store per tap when estimating work for the second core.
    executor.for_each(
        patch,
        taps,
        taps.saturating_mul(2),
        &mut || {},
        &|channel, taps| {
            let src = &input[channel * plane..][..plane];
            if count < pitch {
                for tap in taps.chunks_exact_mut(pitch) {
                    tap[count..].fill(0.);
                }
            }
            let mut col = 0;
            while col < count {
                let pos = first + col;
                let x = pos % w;
                let top = rows.start + pos / w;
                let width = (count - col).min(w - x);
                // Clip the three neighboring spans once per scanline.
                for (dy, line) in taps.chunks_exact_mut(3 * pitch).enumerate() {
                    let y = top.wrapping_add(dy);
                    let (left, rest) = line.split_at_mut(pitch);
                    let (middle, right) = rest.split_at_mut(pitch);
                    let left = &mut left[col..][..width];
                    let middle = &mut middle[col..][..width];
                    let right = &mut right[col..][..width];
                    if y == 0 || y > image.height {
                        left.fill(0.);
                        middle.fill(0.);
                        right.fill(0.);
                    } else {
                        let from = &src[(y - 1 - first_row) * w..][..w];
                        let lo = usize::from(x == 0);
                        let hi = width - usize::from(x + width == w);
                        left[0] = 0.;
                        right[width - 1] = 0.;
                        left[lo..].copy_from_slice(&from[x + lo - 1..x + width - 1]);
                        middle.copy_from_slice(&from[x..x + width]);
                        right[..hi].copy_from_slice(&from[x + 1..x + 1 + hi]);
                    }
                }
                col += width;
            }
        },
    );
    Ok(())
}
