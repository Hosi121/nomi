//! ESP-IDF supplies the chip's short PIE multiply-accumulate entry point.
use nomi::qgraph::BlockKernel;

pub struct Pie;
#[repr(C, align(16))]
struct Aligned([u32; 16]);

unsafe extern "C" {
    #[cfg(target_arch = "riscv32")]
    fn nomi_requant16(sums: *const i32, shifts: *const i8, out: *mut i8);
    fn nomi_mac16(scratch: *mut u32, x: *const i8, w: *const i8, tiles: usize);
}

impl BlockKernel for Pie {
    #[cfg(target_arch = "riscv32")]
    #[inline]
    fn requantize(
        &self,
        sums: &[i32; 16],
        shifts: &[i8; 16],
        rounding: nomi::quant::Rounding,
        out: &mut [i8; 16],
    ) -> bool {
        if rounding != nomi::quant::Rounding::HalfEven
            || (sums.as_ptr() as usize | shifts.as_ptr() as usize | out.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        // All three slices are 16-byte aligned with the exact lengths used by PIE.
        unsafe { nomi_requant16(sums.as_ptr(), shifts.as_ptr(), out.as_mut_ptr()) };
        true
    }
    #[inline]
    fn accumulate(&self, sums: &mut [i32; 16], x: &[i8], weights: &[i8]) -> bool {
        self.accumulate_bounded(sums, x, weights, 1)
    }
    #[cfg(target_arch = "xtensa")]
    fn tile_limit(&self, weights: &[i8]) -> usize {
        nomi::qgraph::s3_tile_limit(weights)
    }
    #[inline]
    fn accumulate_bounded(
        &self,
        sums: &mut [i32; 16],
        x: &[i8],
        weights: &[i8],
        _limit: usize,
    ) -> bool {
        if x.is_empty()
            || !x.len().is_multiple_of(16)
            || x.len().checked_mul(16) != Some(weights.len())
            || (x.as_ptr() as usize | weights.as_ptr() as usize) & 15 != 0
        {
            return false;
        }
        #[cfg(target_arch = "xtensa")]
        let mut raw = Aligned([0; 16]);
        #[cfg(target_arch = "xtensa")]
        for (index, tile) in x.chunks(_limit.clamp(1, 4095) * 16).enumerate() {
            let start = index * _limit.clamp(1, 4095) * 256;
            // Each call reads tile.len() inputs and 16 times as many weights.
            unsafe {
                nomi_mac16(
                    raw.0.as_mut_ptr(),
                    tile.as_ptr(),
                    weights[start..].as_ptr(),
                    tile.len() / 16,
                )
            };
            for (half, out) in raw.0.chunks_exact(8).zip(sums.chunks_exact_mut(8)) {
                for (i, s) in out.iter_mut().enumerate() {
                    let bit = i * 20;
                    let word = bit / 32;
                    let shift = bit % 32;
                    let mut v = half[word] >> shift;
                    if shift > 12 {
                        v |= half[word + 1] << (32 - shift);
                    }
                    *s += ((v << 12) as i32) >> 12;
                }
            }
        }
        #[cfg(target_arch = "riscv32")]
        {
            // The graph checks the signed 32-bit bound including bias. Keep the
            // running sums in QACC instead of adding a spilled partial in Rust.
            let run = |dst: *mut u32| unsafe {
                nomi_mac16(dst, x.as_ptr(), weights.as_ptr(), x.len() / 16);
            };
            if sums.as_ptr() as usize & 15 == 0 {
                run(sums.as_mut_ptr().cast());
            } else {
                let mut aligned = Aligned(sums.map(|s| s as u32));
                run(aligned.0.as_mut_ptr());
                *sums = aligned.0.map(|v| v as i32);
            }
        }
        true
    }
}
