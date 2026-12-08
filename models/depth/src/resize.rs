use super::{Error, Map, ModelIo, Result, Vec, zeros};
use core::ops::Range;

pub(super) fn axes<T>(length: usize, at: impl Fn(usize) -> T) -> Result<Vec<T>> {
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(length)
        .map_err(|_| Error::Memory)?;
    positions.extend((0..length).map(at));
    Ok(positions)
}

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

pub(super) struct Bilinear {
    rows: Vec<Axis>,
    columns: Vec<Axis>,
}

impl Bilinear {
    pub fn new(source: &Map, h: usize, w: usize) -> Result<Self> {
        Self::dimensions(source.image.height, source.image.width, h, w)
    }

    pub fn dimensions(sh: usize, sw: usize, h: usize, w: usize) -> Result<Self> {
        Ok(Self {
            rows: axes(h, |i| Axis::new(sh, h, i, true))?,
            columns: axes(w, |i| Axis::new(sw, w, i, true))?,
        })
    }

    pub fn input_rows(&self, rows: Range<usize>) -> Range<usize> {
        self.rows[rows.start].lo..self.rows[rows.end - 1].hi + 1
    }

    /// All coordinates refer to the full resized image, including at band boundaries.
    pub fn fill(&self, source: &Map, rows: Range<usize>, out: &mut [f32]) {
        self.fill_band(source, 0, rows, out);
    }

    pub fn fill_band(&self, source: &Map, source_row: usize, rows: Range<usize>, out: &mut [f32]) {
        let sw = source.image.width;
        let band = rows.len() * self.columns.len();
        let planes = source.data.chunks_exact(sw * source.image.height);
        for (src, dst) in planes.zip(out.chunks_exact_mut(band)) {
            for (row, ay) in dst
                .chunks_exact_mut(self.columns.len())
                .zip(&self.rows[rows.clone()])
            {
                let top = &src[(ay.lo - source_row) * sw..][..sw];
                let bottom = &src[(ay.hi - source_row) * sw..][..sw];
                for (value, ax) in row.iter_mut().zip(&self.columns) {
                    *value = ay.mix(
                        ax.mix(top[ax.lo], top[ax.hi]),
                        ax.mix(bottom[ax.lo], bottom[ax.hi]),
                    );
                }
            }
        }
    }
}

pub(super) fn bilinear(source: &Map, h: usize, w: usize) -> Result<Map> {
    let mut out = Map::new(source.image.channels, h, w)?;
    Bilinear::new(source, h, w)?.fill(source, 0..h, &mut out.data);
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
    let columns = axes(w, |x| cubic_axis(sw, w, x))?;
    let mut horizontal = zeros(4 * w)?;
    let mut cached = [usize::MAX; 4];
    // Sector-aligned output chunks also work when a camera scanline ends in
    // the middle of a sector. Only the last transfer can be short.
    let mut output: Vec<f32> = zeros((w * h).min(4096))?;
    let mut used = 0;
    let mut offset = 0u64;
    for y in 0..h {
        let (ys, wy) = cubic_axis(sh, h, y);
        // Four adjacent rows have distinct slots. Clamping at an edge can
        // repeat a row; the vertical sum still includes all four coefficients.
        for iy in ys {
            let slot = iy % 4;
            if cached[slot] == iy {
                continue;
            }
            let source_row = &source.data[iy * sw..][..sw];
            for (value, &(xs, wx)) in horizontal[slot * w..][..w].iter_mut().zip(&columns) {
                let mut sum = 0.0;
                for (ix, weight) in xs.into_iter().zip(wx) {
                    sum += weight * source_row[ix];
                }
                *value = sum;
            }
            cached[slot] = iy;
        }
        let rows = ys.map(|iy| &horizontal[(iy % 4) * w..][..w]);
        let mut x = 0;
        while x < w {
            let count = (w - x).min(output.len() - used);
            for (i, dst) in (x..x + count).zip(&mut output[used..used + count]) {
                let mut value = 0.0;
                for (row, weight) in rows.iter().zip(wy) {
                    value += weight * row[i];
                }
                *dst = f32::from_bits(value.to_bits().to_le());
            }
            x += count;
            used += count;
            if used == output.len() {
                let bytes = bytemuck::cast_slice(&output);
                io.write(2, offset, bytes)?;
                offset += bytes.len() as u64;
                used = 0;
            }
        }
    }
    if used != 0 {
        io.write(2, offset, bytemuck::cast_slice(&output[..used]))?;
    }
    Ok(())
}
