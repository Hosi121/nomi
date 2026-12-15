//! Ordered CHW 3×3 reduction. Each strip stays in FP registers across
//! all input channels. The first and last strips omit padded pixels.
#[cfg(target_arch = "riscv32")]
core::arch::global_asm!(include_str!("window3.inc"), include_str!("spatial_p4.S"),);

/// One complete group of input planes and the filters of one output channel.
pub struct Spatial3<'a> {
    pub input: &'a [f32],
    pub weights: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub step: usize,
}

impl Spatial3<'_> {
    /// Apply a single output plane with symmetric padding of one pixel
    /// horizontally. The first row may omit the top filter row. The final
    /// row may omit the bottom filter row.
    /// Returns false without writing if the geometry is unsupported.
    pub fn add(&self, out: &mut [f32], top: bool) -> bool {
        let Self {
            input,
            weights,
            width,
            height,
            step,
        } = *self;
        if !matches!(step, 1 | 2)
            || width < 8 * step
            || !width.is_multiple_of(2 * step)
            || height < 2
            || input.len() / width < height
            || out.is_empty()
            || !out.len().is_multiple_of(width / step)
        {
            return false;
        }
        let plane = height * width;
        let channels = input.len() / plane;
        // There are at least two real input rows for every output row,
        // including clipped windows at the top and bottom.
        let rows = out.len() / (width / step);
        if !input.len().is_multiple_of(plane)
            || channels.checked_mul(9) != Some(weights.len())
            || rows - 1 > (height - 2 + usize::from(top)) / step
        {
            return false;
        }
        unsafe extern "C" {
            fn nomi_window3_s1(
                out: *mut f32,
                input: *const f32,
                filter: *const f32,
                params: *const usize,
            );
            fn nomi_window3_s2(
                out: *mut f32,
                input: *const f32,
                filter: *const f32,
                params: *const usize,
            );
        }
        let run = if step == 1 {
            nomi_window3_s1
        } else {
            nomi_window3_s2
        };
        for (y, dst) in out.chunks_exact_mut(width / step).enumerate() {
            let from = (y * step).saturating_sub(usize::from(top));
            let skip = usize::from(y == 0 && top);
            let taps = (height - from).min(3 - skip);
            // After the last real tap row, skip to the same column of
            // the next input plane and to its first active filter row.
            let params = [
                channels,
                width * 4,
                (plane - taps * width) * 4,
                taps,
                (3 - taps) * 12,
            ];
            // The even output width decomposes into a left strip of 4 or 6,
            // zero or more full strips of 8, and a right strip of 4 or 8.
            // Column -1 and the right padding tap are never read. The input
            // and weight bounds above cover every row and channel. All byte
            // strides fit within the corresponding (disjoint) slices.
            unsafe {
                run(
                    dst.as_mut_ptr(),
                    input[from * width..].as_ptr(),
                    weights[3 * skip..].as_ptr(),
                    params.as_ptr(),
                );
            }
        }
        true
    }
}
