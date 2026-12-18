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

    /// Keep the horizontal interpolation in the original order. A source
    /// row often serves four output rows across two consecutive row pairs.
    /// Keep only two short horizontal spans on each worker's stack.
    pub(super) fn fill_band(
        &self,
        io: &impl ModelIo,
        source: &Map,
        source_row: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        let w = self.columns.len();
        let sw = source.image.width;
        let plane = sw * source.image.height;
        let band = rows.len() * w;
        let rows = &self.rows[rows];
        io.planes()
            .for_each(out, band, band * 4, &mut || {}, &|c, dst| {
                const STRIP: usize = 48;
                let src = &source.data[c * plane..][..plane];
                for (i, columns) in self.columns.chunks(STRIP).enumerate() {
                    let mut pair = [[0.; STRIP]; 2];
                    let mut cached = [usize::MAX; 2];
                    for (ay, row) in rows.iter().zip(dst.chunks_exact_mut(w)) {
                        // Neighboring source rows use opposite slots. At the
                        // lower edge both indices select the same horizontal row.
                        for y in [ay.lo, ay.hi] {
                            let slot = y & 1;
                            if cached[slot] != y {
                                let input = &src[(y - source_row) * sw..][..sw];
                                for (v, ax) in pair[slot].iter_mut().zip(columns) {
                                    *v = ax.mix(input[ax.lo], input[ax.hi]);
                                }
                                cached[slot] = y;
                            }
                        }
                        let top = &pair[ay.lo & 1];
                        let bottom = &pair[ay.hi & 1];
                        let output = &mut row[i * STRIP..][..columns.len()];
                        for ((v, &a), &b) in output.iter_mut().zip(top).zip(bottom) {
                            *v = ay.mix(a, b);
                        }
                    }
                }
            });
    }
}

pub(super) fn bilinear(io: &impl ModelIo, source: &Map, h: usize, w: usize) -> Result<Map> {
    let mut out = Map::new(source.image.channels, h, w)?;
    Bilinear::new(source, h, w)?.fill_band(io, source, 0, 0..h, &mut out.data);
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

#[test]
fn cached_rows_match_independent_interpolation_across_partial_bands() {
    let io = super::TestIo(8);
    for (sh, sw, h, w) in [
        (1, 1, 5, 49),
        (7, 9, 1, 1),
        (8, 3, 5, 47),
        (5, 6, 11, 48),
        (4, 7, 9, 49),
        (19, 19, 37, 37),
        (74, 74, 148, 148),
        (148, 148, 296, 296),
        (296, 296, 518, 518),
    ] {
        let mut src = Map::new(3, sh, sw).unwrap();
        for (i, v) in src.data.iter_mut().enumerate() {
            *v = ((i * 79 + i / 31) % 997) as f32 / 83.0 - 6.0;
        }
        let resize = Bilinear::new(&src, h, w).unwrap();
        for first in (0..h).step_by(9) {
            let rows = first..(first + 9).min(h);
            let needed = resize.input_rows(rows.clone());
            let mut window = Map::new(3, needed.len(), sw).unwrap();
            for (slice, plane) in window
                .data
                .chunks_exact_mut(needed.len() * sw)
                .zip(src.data.chunks_exact(sh * sw))
            {
                slice.copy_from_slice(&plane[needed.start * sw..needed.end * sw]);
            }
            let mut actual = zeros(3 * rows.len() * w).unwrap();
            resize.fill_band(&io, &window, needed.start, rows.clone(), &mut actual);
            for (dst, plane) in actual
                .chunks_exact(rows.len() * w)
                .zip(src.data.chunks_exact(sh * sw))
            {
                for (row, y) in dst.chunks_exact(w).zip(&resize.rows[rows.clone()]) {
                    for (&v, x) in row.iter().zip(&resize.columns) {
                        let mix = |j| x.mix(plane[j * sw + x.lo], plane[j * sw + x.hi]);
                        assert_eq!(v.to_bits(), y.mix(mix(y.lo), mix(y.hi)).to_bits());
                    }
                }
            }
        }
    }
}
