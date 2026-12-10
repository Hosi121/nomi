#![no_std]
use core::{mem::MaybeUninit, panic::PanicInfo, slice};

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    unsafe extern "C" {
        fn abort() -> !;
    }
    unsafe { abort() }
}
unsafe extern "C" {
    fn nomi_mac16(out: *mut u32, x: *const i8, w: *const i8, blocks: usize);
    fn trial_sparse16(out: *mut u32, x: *const i8, w: *const i8, offsets: *const u16, n: usize);
    fn trial_wide8(out: *mut u32, x: *const i16, w: *const i16, blocks: usize);
    fn trial_dot_i16(x: *const i16, w: *const i16, blocks: usize) -> i32;
}
#[repr(align(16))]
struct Aligned<T>(T);

fn lane(raw: &[u32; 16], n: usize) -> i32 {
    #[cfg(target_arch = "xtensa")]
    {
        let bit = n % 8 * 20;
        let i = (n / 8) * 8 + bit / 32;
        let mut word = raw[i] >> (bit % 32);
        if bit % 32 > 12 {
            word |= raw[i + 1] << (32 - bit % 32);
        }
        ((word << 12) as i32) >> 12
    }
    #[cfg(not(target_arch = "xtensa"))]
    {
        raw[n] as i32
    }
}

fn direct(patch: &[i8], weights: &[i8], ci: usize, co: usize, k: usize, out: &mut [i32]) {
    let width = if k == 1 { 2 } else { 4 };
    let points = if k == 1 { 2 } else { 4 };
    for pixel in 0..points {
        let start = (pixel / 2 * width + pixel % 2) * ci;
        for (block, filter) in weights.chunks_exact(k * k * ci * 16).enumerate() {
            let dst = &mut out[pixel * co + block * 16..][..16];
            dst.fill(0);
            for ky in 0..k {
                let mut raw = Aligned([0u32; 16]);
                unsafe {
                    nomi_mac16(
                        raw.0.as_mut_ptr(),
                        patch[start + ky * width * ci..].as_ptr(),
                        filter[ky * k * ci * 16..].as_ptr(),
                        k * ci / 16,
                    );
                }
                for (n, sum) in dst.iter_mut().enumerate() {
                    *sum += lane(&raw.0, n);
                }
            }
        }
    }
}

fn sparse(pair: &[i8], weights: &[i8], ci: usize, co: usize, out: &mut [i32]) {
    let mut offsets = [MaybeUninit::<u16>::uninit(); 960];
    let mut values = [[MaybeUninit::<i8>::uninit(); 960]; 2];
    let mut used = 0;
    for i in 0..ci {
        let x = pair[i];
        let y = pair[ci + i];
        if x != 0 || y != 0 {
            offsets[used].write((16 * i) as u16);
            values[0][used].write(x);
            values[1][used].write(y);
            used += 1;
        }
    }
    if used == 0 {
        out.fill(0);
        return;
    }
    for (block, filter) in weights.chunks_exact(ci * 16).enumerate() {
        for pixel in 0..2 {
            let mut raw = Aligned([0; 16]);
            unsafe {
                trial_sparse16(
                    raw.0.as_mut_ptr(),
                    values[pixel].as_ptr().cast(),
                    filter.as_ptr(),
                    offsets.as_ptr().cast(),
                    used,
                );
            }
            for n in 0..16 {
                out[pixel * co + block * 16 + n] = lane(&raw.0, n);
            }
        }
    }
}
fn input_transform([a, b, c, d]: [i16; 4]) -> [i16; 4] {
    [a - c, b + c, c - b, b - d]
}
fn output_transform([a, b, c, d]: [i32; 4]) -> [i32; 2] {
    [a + b + c, b - c - d]
}

fn winograd(patch: &[i8], filters: &[i16], ci: usize, co: usize, out: &mut [i32], blocked: bool) {
    let mut v = Aligned([MaybeUninit::<i16>::uninit(); 16 * 128]);
    for ch in 0..ci {
        let rows: [[i16; 4]; 4] = core::array::from_fn(|y| {
            input_transform(core::array::from_fn(|x| {
                patch[(y * 4 + x) * ci + ch] as i16
            }))
        });
        for x in 0..4 {
            let column = input_transform(core::array::from_fn(|y| rows[y][x]));
            for y in 0..4 {
                v.0[(y * 4 + x) * ci + ch].write(column[y]);
            }
        }
    }
    // Every coefficient for the active ci channels was written by the transform.
    let v = unsafe { slice::from_raw_parts(v.0.as_ptr().cast::<i16>(), 16 * ci) };
    if blocked {
        for block in 0..co / 8 {
            let mut products = [[0i32; 8]; 16];
            for (plane, row) in products.iter_mut().enumerate() {
                let mut raw = Aligned([0u32; 16]);
                unsafe {
                    trial_wide8(
                        raw.0.as_mut_ptr(),
                        v[plane * ci..].as_ptr(),
                        filters[(plane * co + block * 8) * ci..].as_ptr(),
                        ci / 8,
                    );
                }
                for (n, sum) in row.iter_mut().enumerate() {
                    #[cfg(target_arch = "xtensa")]
                    {
                        // Four 40-bit lanes per half. These tiles fit signed i32.
                        let offset = (n % 4) * 8;
                        let i = (n / 4) * 8 + n % 4;
                        let word = if offset == 0 {
                            raw.0[i]
                        } else {
                            raw.0[i] >> offset | raw.0[i + 1] << (32 - offset)
                        };
                        *sum = word as i32;
                    }
                    #[cfg(not(target_arch = "xtensa"))]
                    {
                        *sum = raw.0[n * 2] as i32;
                    }
                }
            }
            for lane in 0..8 {
                inverse(|i| products[i][lane], block * 8 + lane, co, out);
            }
        }
    } else {
        for oc in 0..co {
            inverse(
                |plane| unsafe {
                    trial_dot_i16(
                        v[plane * ci..].as_ptr(),
                        filters[(plane * co + oc) * ci..].as_ptr(),
                        ci / 8,
                    )
                },
                oc,
                co,
                out,
            );
        }
    }
}

fn inverse(mut product: impl FnMut(usize) -> i32, oc: usize, co: usize, out: &mut [i32]) {
    let rows: [[i32; 2]; 4] =
        core::array::from_fn(|y| output_transform(core::array::from_fn(|x| product(4 * y + x))));
    for x in 0..2 {
        let pair = output_transform(core::array::from_fn(|y| rows[y][x]));
        for y in 0..2 {
            out[(2 * y + x) * co + oc] = pair[y] / 4;
        }
    }
}

// Each call includes all input preparation and output reconstruction for the bank record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn trial_run(case: *const u32, variant: u32, result: *mut i32) {
    let h = unsafe { slice::from_raw_parts(case, 8) };
    let (k, ci, co, n) = (h[0] as usize, h[1] as usize, h[2] as usize, h[3] as usize);
    assert!(ci.is_multiple_of(16) && co.is_multiple_of(16) && ci > 0 && co > 0);
    assert!(k == 1 && ci <= 960 || k == 3 && ci <= 128);
    let (patch_size, pixels) = if k == 1 { (2 * ci, 2) } else { (16 * ci, 4) };
    let base = unsafe { case.add(8).cast::<i8>() };
    let x = unsafe { slice::from_raw_parts(base, patch_size * n) };
    let w = unsafe { slice::from_raw_parts(base.add(x.len()), k * k * ci * co) };
    let u = unsafe {
        slice::from_raw_parts(
            base.add(x.len() + w.len()).cast::<i16>(),
            if k == 3 { 16 * ci * co } else { 0 },
        )
    };
    let dst = unsafe { slice::from_raw_parts_mut(result, n * pixels * co) };
    for (patch, out) in x
        .chunks_exact(patch_size)
        .zip(dst.chunks_exact_mut(pixels * co))
    {
        if variant == 0 {
            direct(patch, w, ci, co, k, out)
        } else if k == 1 {
            sparse(patch, w, ci, co, out)
        } else {
            winograd(patch, u, ci, co, out, h[7] != 0)
        }
    }
}
