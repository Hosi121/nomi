use super::{Aligned, check, fp32_checked};
use nomi_esp_kernels as kernels;

#[inline(never)]
pub(super) fn run() {
    let input = Aligned(core::array::from_fn::<_, { 35 * 40 }, _>(|i| {
        ((i * 691 % 1009) as f32 - 495.) / 119.
    }));
    let weights = Aligned(core::array::from_fn::<_, 160, _>(|i| {
        ((i * 107 % 241) as f32 - 121.) / 53.
    }));
    let mut cases = 0;
    for offset in 0..4 {
        for channels in 1..=35 {
            for strips in 1..=4 {
                let w = &weights.0[offset..];
                #[cfg(target_arch = "xtensa")]
                let (rows, width, pitch, modes) =
                    (1, strips * 8, strips * 8 + 4 * (channels % 3), 2);
                #[cfg(target_arch = "riscv32")]
                let (rows, width, pitch, modes) = (4, strips * 6, strips * 6 + channels % 5, 1);
                let step = channels + offset;
                let w = &w[..(rows - 1) * step + channels];
                let x = &input.0[..channels * pitch];
                for mode in 0..modes {
                    let mut output = Aligned(core::array::from_fn::<_, 120, _>(|i| {
                        (i as f32 - 20.) / 13.
                    }));
                    let mut expected = output.0;
                    // The four leading and trailing words, plus the P4
                    // remainder in every output plane, must stay untouched.
                    let dst = &mut output.0[4..];
                    #[cfg(target_arch = "xtensa")]
                    {
                        let dst = &mut dst[..width];
                        let ok = if mode == 0 {
                            kernels::project::<false>(dst, w, x, pitch)
                        } else {
                            kernels::project::<true>(dst, w, x, pitch)
                        };
                        assert!(ok);
                    }
                    #[cfg(target_arch = "riscv32")]
                    {
                        let dst = &mut dst[..rows * pitch];
                        assert_eq!(kernels::project_four(dst, x, w, pitch, step), width);
                    }
                    for r in 0..rows {
                        for p in 0..width {
                            let y = &mut expected[4 + r * pitch + p];
                            for k in 0..channels {
                                let a = w[r * step + k];
                                let b = x[k * pitch + p];
                                *y = if mode == 0 {
                                    *y + a * b
                                } else {
                                    kernels::mul_add(a, b, *y)
                                };
                            }
                        }
                    }
                    for (i, (&a, &b)) in expected.iter().zip(&output.0).enumerate() {
                        check(c"project", cases, i, a, b);
                    }
                    cases += 1;
                }
            }
        }
    }
    unsafe { fp32_checked(c"project".as_ptr(), cases) };
}
