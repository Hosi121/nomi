//! Ordered CHW 3×3 reduction. Each strip stays in FP registers across
//! all input channels. The first and last strips omit padded pixels.
#[cfg(target_arch = "riscv32")]
core::arch::global_asm!(include_str!("window3.inc"), include_str!("spatial_p4.S"),);

/// One complete group of input planes and filters for one or two outputs.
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
        self.add_planes::<1>(out, top)
    }

    /// Apply two adjacent output filters. Each half of out holds all
    /// requested rows of one plane, using the same input window.
    #[cfg(target_arch = "riscv32")]
    pub fn add_pair(&self, out: &mut [f32], top: bool) -> bool {
        self.add_planes::<2>(out, top)
    }

    fn add_planes<const COUNT: usize>(&self, out: &mut [f32], top: bool) -> bool {
        let Self {
            input,
            weights,
            width,
            height,
            step,
        } = *self;
        if !matches!(step, 1 | 2)
            || width.div_ceil(step) < 8
            || height < 2
            || input.len() / width < height
            || out.is_empty()
            || !out.len().is_multiple_of(COUNT)
            || !(out.len() / COUNT).is_multiple_of(width.div_ceil(step))
        {
            return false;
        }
        let columns = width.div_ceil(step);
        let plane = height * width;
        let channels = input.len() / plane;
        // There are at least two real input rows for every output row,
        // including clipped windows at the top and bottom.
        let rows = out.len() / COUNT / columns;
        if !input.len().is_multiple_of(plane)
            || channels.checked_mul(9 * COUNT) != Some(weights.len())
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
            #[cfg(target_arch = "riscv32")]
            fn nomi_window3_pair_s1(
                out: *mut f32,
                input: *const f32,
                filter: *const f32,
                params: *const usize,
            );
            #[cfg(target_arch = "riscv32")]
            fn nomi_window3_pair_s2(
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
        #[cfg(target_arch = "riscv32")]
        let run = match (COUNT, step) {
            (2, 1) => nomi_window3_pair_s1,
            (2, 2) => nomi_window3_pair_s2,
            _ => run,
        };
        for y in 0..rows {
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
                rows * columns * 4,
            ];
            // The left strip takes 4..=7 columns. The remainder is a
            // multiple of four, handled in strips of up to 8 (single)
            // or 12 (paired). Paired stores use a full output plane
            // stride and the second filter starts 9 * channels floats on.
            // Column -1 and the right padding tap are never read. The input
            // and weight bounds above cover every row and channel. All byte
            // strides fit within the corresponding (disjoint) slices.
            unsafe {
                run(
                    out.as_mut_ptr().add(y * columns),
                    input[from * width..].as_ptr(),
                    weights[3 * skip..].as_ptr(),
                    params.as_ptr(),
                );
            }
        }
        true
    }
}
