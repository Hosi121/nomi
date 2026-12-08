use super::{Map, ModelIo, Result, zeros};

pub(super) struct Axis {
    pub lo: usize,
    pub hi: usize,
    fraction: f32,
}

fn coord(input: usize, output: usize, i: usize) -> f32 {
    (i as f32 + 0.5) * (input as f32 / output as f32) - 0.5
}

impl Axis {
    pub fn new(input: usize, output: usize, i: usize, align_corners: bool) -> Self {
        let pos = if align_corners {
            i as f32 * (input - 1) as f32 / output.saturating_sub(1).max(1) as f32
        } else {
            coord(input, output, i)
        }
        .clamp(0.0, (input - 1) as f32);
        let lo = pos as usize;
        Self {
            lo,
            hi: (lo + 1).min(input - 1),
            fraction: pos - lo as f32,
        }
    }

    pub fn mix(&self, a: f32, b: f32) -> f32 {
        (1.0 - self.fraction) * a + self.fraction * b
    }
}

pub(super) fn bilinear(source: &Map, h: usize, w: usize) -> Result<Map> {
    let (sh, sw) = (source.image.height, source.image.width);
    let mut out = Map::new(source.image.channels, h, w)?;
    for y in 0..h {
        let ay = Axis::new(sh, h, y, true);
        for x in 0..w {
            let ax = Axis::new(sw, w, x, true);
            let inputs = source.data.chunks_exact(sh * sw);
            for (src, dst) in inputs.zip(out.data.chunks_exact_mut(h * w)) {
                let top = ax.mix(src[ay.lo * sw + ax.lo], src[ay.lo * sw + ax.hi]);
                let bottom = ax.mix(src[ay.hi * sw + ax.lo], src[ay.hi * sw + ax.hi]);
                dst[y * w + x] = ay.mix(top, bottom);
            }
        }
    }
    Ok(out)
}

// PyTorch's non-antialiased bicubic interpolation uses cubic coefficient -0.75.
pub(super) fn cubic_axis(input: usize, output: usize, i: usize) -> ([usize; 4], [f32; 4]) {
    let pos = coord(input, output, i);
    let lo = libm::floorf(pos) as isize;
    let frac = pos - lo as f32;
    const A: f32 = -0.75;
    let center = |t: f32| ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let outer = |t: f32| ((A * t - 5.0 * A) * t + 8.0 * A) * t - 4.0 * A;
    let indices = [-1isize, 0, 1, 2].map(|d| (lo + d).clamp(0, input as isize - 1) as usize);
    (
        indices,
        [
            outer(frac + 1.0),
            center(frac),
            center(1.0 - frac),
            outer(2.0 - frac),
        ],
    )
}

pub(super) fn resize_depth(io: &mut impl ModelIo, source: &Map, h: usize, w: usize) -> Result<()> {
    let (sh, sw) = (source.image.height, source.image.width);
    let mut row: alloc::vec::Vec<u8> = zeros(w * 4)?;
    for y in 0..h {
        let (ys, wy) = cubic_axis(sh, h, y);
        for (x, dst) in row.chunks_exact_mut(4).enumerate() {
            let (xs, wx) = cubic_axis(sw, w, x);
            let mut value = 0.0;
            for (iy, yw) in ys.into_iter().zip(wy) {
                let mut horizontal = 0.0;
                for (ix, xw) in xs.into_iter().zip(wx) {
                    horizontal += xw * source.data[iy * sw + ix];
                }
                value += yw * horizontal;
            }
            dst.copy_from_slice(&value.to_le_bytes());
        }
        io.write(2, (y * w * 4) as u64, &row)?;
    }
    Ok(())
}
