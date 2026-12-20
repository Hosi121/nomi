//! Run the actual target kernels against scalar FP32, including untouched lanes.
#![cfg_attr(not(test), no_std)]

use core::ffi::CStr;
use nomi::{
    attention::{ProjectedHead, QUERY_TILE, Shape},
    conv::SerialPlanes,
};

mod bf16;
mod gelu;
mod prefix;
#[cfg(any(target_arch = "xtensa", target_arch = "riscv32"))]
mod projections;
#[cfg(feature = "rates")]
mod rates;
#[cfg(target_arch = "xtensa")]
mod ratios;
#[cfg(any(target_arch = "xtensa", target_arch = "riscv32"))]
mod relu;
mod spatial;

#[cfg(not(test))]
unsafe extern "C" {
    fn fp32_checked(name: *const core::ffi::c_char, count: usize);
    fn fp32_failure(
        name: *const core::ffi::c_char,
        case: usize,
        index: usize,
        expected: u32,
        actual: u32,
    ) -> !;
}

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { fp32_failure(c"panic".as_ptr(), 0, 0, 0, 0) }
}

fn check(name: &CStr, case: usize, i: usize, expected: f32, actual: f32) {
    let (a, b) = (expected.to_bits(), actual.to_bits());
    if a != b {
        #[cfg(test)]
        panic!("{name:?} case={case} index={i} expected={a:08x} got={b:08x}");
        #[cfg(not(test))]
        unsafe {
            fp32_failure(name.as_ptr(), case, i, a, b)
        }
    }
}

#[repr(align(16))]
struct Aligned<T>(T);

#[inline(never)]
fn causal() -> usize {
    use nomi::{
        attention::{Shape, mix_values, query_weights},
        conv::SerialPlanes,
    };
    const D: usize = 7;
    const H: usize = 2;
    const C: usize = 5;
    const N: usize = 4;
    const K: usize = 13;
    const STRIDE: usize = H * (D + C);
    let data = |i: usize| ((i * 13 % 127) as f32 - 62.) / 47.;
    let history: [f32; STRIDE * K] = core::array::from_fn(data);
    let queries: [f32; H * N * D] = core::array::from_fn(|i| data(i * 3 + 7));
    let mut scratch = [f32::NAN; H * N * K];
    let mut out = [f32::NAN; H * N * C];
    let mut total = 0;
    for keys in N..=K {
        Shape {
            heads: H,
            depth: D,
            channels: C,
            queries: N,
            keys,
        }
        .run_cached(
            &queries,
            &history[..keys * STRIDE],
            &mut out,
            &mut scratch,
            0.125,
            &SerialPlanes,
        )
        .unwrap();
        for i in 0..H * N {
            let n = keys - N + i / H + 1;
            let h = i % H;
            let mut weights = [0.; K];
            let mut key = [0.; K * D];
            let mut value = [0.; K * C];
            for t in 0..n {
                let row = &history[t * STRIDE..];
                for d in 0..D {
                    key[d * n + t] = row[h * D + d];
                }
                for c in 0..C {
                    value[c * n + t] = row[H * D + h * C + c];
                }
            }
            query_weights(
                &queries[i * D..][..D],
                &key[..n * D],
                &mut weights[..n],
                0.125,
            )
            .unwrap();
            let mut expected = [0.; C];
            mix_values(&weights[..n], &value[..n * C], &mut expected).unwrap();
            for (j, &y) in expected.iter().enumerate() {
                check(c"causal", keys, i * C + j, y, out[i * C + j]);
                total += 1;
            }
        }
    }
    total
}

#[test]
fn cached_rows_preserve_each_prefix() {
    assert_eq!(causal(), 400);
}

// Cover every four-key transpose tail, with and without physical padding.
// A final one-query tile catches reads from the preceding tile.
#[inline(never)]
fn attention() -> usize {
    const N: usize = 9;
    const D: usize = 32;
    const C: usize = 7;
    const MAX: usize = 35;
    const PITCH: usize = 48;
    const TILE: usize = 8;
    let input = |i: usize| (i as u32 * 691 % 1009) as f32 / 211. - 2.;
    let q: [f32; D * N] = core::array::from_fn(input);
    let k: [f32; D * MAX] = core::array::from_fn(|i| input(i + 37));
    let v: [f32; C * MAX] = core::array::from_fn(|i| input(i + 53));
    let mut padded = Aligned([f32::NAN; D * PITCH]);
    let mut scratch = Aligned([f32::NAN; TILE * (D + PITCH + MAX + C)]);
    let mut cases = 0;
    for keys in 1..=MAX {
        let shape = Shape {
            heads: 1,
            queries: N,
            keys,
            depth: D,
            channels: C,
        };
        let v = &v[..keys * C];
        for scale in [0.125, -0.25, 0., 4., 1. / 4096.] {
            let mut expected = [0.; N * C];
            shape
                .run(
                    [&q, &k[..D * keys], v],
                    &mut expected,
                    &mut [0.; QUERY_TILE * MAX],
                    scale,
                    || {},
                )
                .unwrap();
            for stride in [keys, keys.next_multiple_of(24)] {
                let head = ProjectedHead {
                    queries: N,
                    keys,
                    depth: D,
                    channels: C,
                    tile: TILE,
                    q_stride: N,
                    k_stride: stride,
                    out_stride: N,
                };
                let mut output = [f32::NAN; N * C];
                let matrix = &mut padded.0[..D * stride];
                for (dst, src) in matrix.chunks_exact_mut(stride).zip(k.chunks_exact(keys)) {
                    dst[..keys].copy_from_slice(src);
                    dst[keys..].fill(f32::NAN);
                }
                head.run(
                    [&q, matrix, v],
                    &mut output,
                    &mut scratch.0,
                    scale,
                    &SerialPlanes,
                )
                .unwrap();
                for (i, (&x, y)) in expected.iter().zip(output).enumerate() {
                    check(c"attention", cases, i, x, y);
                }
                cases += 1;
            }
        }
    }
    cases
}

// A short last tile must not overwrite query columns that have not yet
// been gathered. Check padded query and key strides independently.
#[inline(never)]
fn in_place() -> usize {
    const D: usize = 8;
    const STRIDE: usize = 24;
    const KEYS: usize = 19;
    let make = |i: usize| (i * 29 % 71) as f32 / 11. - 1.75;
    let k = Aligned(core::array::from_fn::<_, { D * STRIDE }, _>(make));
    let v: [f32; D * KEYS] = core::array::from_fn(|i| make(i + 7));
    let mut scratch = Aligned([f32::NAN; 16 * (D * 2 + STRIDE + KEYS)]);
    let mut cases = 0;
    for queries in 1..=STRIDE {
        for tile in [1, 6, 8, 16] {
            for k_stride in [KEYS, STRIDE] {
                let head = ProjectedHead {
                    queries,
                    keys: KEYS,
                    depth: D,
                    channels: D,
                    tile,
                    q_stride: STRIDE,
                    k_stride,
                    out_stride: STRIDE,
                };
                let mut q = Aligned(core::array::from_fn::<_, { D * STRIDE }, _>(|i| {
                    make(i + 3)
                }));
                let mut expected = q.0;
                let keys = &k.0[..D * k_stride];
                head.run(
                    [&q.0, keys, &v],
                    &mut expected,
                    &mut scratch.0,
                    0.125,
                    &SerialPlanes,
                )
                .unwrap();
                scratch.0.fill(f32::NAN);
                head.run_in_place([keys, &v], &mut q.0, &mut scratch.0, 0.125, &SerialPlanes)
                    .unwrap();
                for (i, (&x, &y)) in expected.iter().zip(&q.0).enumerate() {
                    check(c"in_place", cases, i, x, y);
                }
                cases += 1;
            }
        }
    }
    cases
}

// Compare key-major QK to the conventional projection with identical
// inputs. Exercise partial query groups, padding, unaligned S3 sources,
// exceptional softmax differences and the smallest advertised allocation.
fn direct_scores() -> usize {
    if cfg!(target_arch = "xtensa") {
        direct_tile(16, false)
    } else {
        direct_tile(24, false) + direct_tile(48, false) + direct_tile(24, true)
    }
}

#[inline(never)]
fn direct_tile(tile: usize, compact: bool) -> usize {
    const D: usize = 64;
    const N: usize = 12;
    const MAX_TILE: usize = if cfg!(target_arch = "xtensa") { 16 } else { 48 };
    const ROWS: usize = if cfg!(target_arch = "xtensa") {
        D + N
    } else if cfg!(target_arch = "riscv32") {
        D + N + 1
    } else {
        2 * (D + N)
    };
    let make = |i: usize| (i * 107 % 241) as f32 / 53. - 2.;
    let v: [f32; D * N] = core::array::from_fn(|i| make(i + 53));
    let mut scratch = Aligned([0.; MAX_TILE * ROWS + 1]);
    let mut q = Aligned([0.; D * N + 1]);
    let mut k = Aligned([0.; D * N + 1]);
    let mut expected = [0.; D * N];
    let mut cases = 0;
    for keys in 7..=N {
        let stride = if compact { keys } else { N };
        for queries in [1, 3, 4, 7, 8, 9, 10, 11, 12] {
            for scale in [0.125, 0., -0.25, 4.] {
                let offset = usize::from(queries == 7);
                let q = &mut q.0[offset..][..D * N];
                let k = &mut k.0[offset..][..D * stride];
                for (i, value) in q.iter_mut().enumerate() {
                    *value = make(i + 1);
                }
                for (i, key) in k.iter_mut().enumerate() {
                    *key = if i % stride < keys {
                        make(i + 37)
                    } else {
                        1024.
                    };
                }
                let v = &v[..D * keys];
                let head = ProjectedHead {
                    queries,
                    keys,
                    depth: D,
                    channels: D,
                    tile,
                    q_stride: N,
                    k_stride: stride,
                    out_stride: N,
                };
                expected.copy_from_slice(q);
                ProjectedHead { tile: 4, ..head }
                    .run(
                        [q, k, v],
                        &mut expected,
                        &mut scratch.0,
                        scale,
                        &SerialPlanes,
                    )
                    .unwrap();
                let required = head.scratch_elements().unwrap();
                #[cfg(not(test))]
                assert_eq!(required, tile * (ROWS - N + stride));
                scratch.0.fill(f32::NAN);
                assert_eq!(
                    head.run_in_place(
                        [k, v],
                        q,
                        &mut scratch.0[..required - 1],
                        scale,
                        &SerialPlanes
                    ),
                    Err(nomi::Error::ScratchTooSmall { required })
                );
                head.run_in_place([k, v], q, &mut scratch.0[..required], scale, &SerialPlanes)
                    .unwrap();
                for (i, (&x, &y)) in expected.iter().zip(q.iter()).enumerate() {
                    check(c"direct", cases, i, x, y);
                }
                assert!(scratch.0[required].is_nan());
                cases += 1;
            }
        }
    }
    cases
}

// Keep the reference independent of Nomi's reduced negative exponential
// and the Xtensa quotient. Cover both sides of 1 + exp(-abs(x)) == 1.
#[inline(never)]
fn activations() -> usize {
    let mut count = 0;
    let mut verify = |bits: u32| {
        for sign in [0, 0x8000_0000] {
            let x = f32::from_bits(bits | sign);
            let expected = if x >= 0. {
                1. / (1. + libm::expf(-x))
            } else {
                let e = libm::expf(x);
                e / (1. + e)
            };
            check(c"sigmoid", count, 0, expected, nomi::sigmoid(x));
            if x.is_finite() {
                check(c"silu", count, 0, x * expected, nomi::silu(x));
            }
            count += 1;
        }
    };
    for center in [
        0x3900_0000,
        0x3eb1_7218,
        0x3f85_1593,
        (24. * core::f32::consts::LN_2).to_bits(),
        80f32.to_bits(),
        104f32.to_bits(),
    ] {
        for bits in center - 256..=center + 256 {
            verify(bits);
        }
    }
    for bits in (0x3900_0000..=0x42d0_0000).step_by(2053) {
        verify(bits);
    }
    for bits in [0, 1, 0x7f_ffff, 0x80_0000, 0x7f7f_ffff, 0x7f80_0000] {
        verify(bits);
    }
    count
}

#[test]
fn host_activation_rounding() {
    assert!(activations() > 160_000);
}

// Compare every transition on both sides of the origin. Uniform bit
// samples include the small signed ratios near the polynomial's roots.
#[inline(never)]
fn erf() -> usize {
    let mut count = 0;
    let mut verify = |bits: u32| {
        for sign in [0, 0x8000_0000] {
            let x = f32::from_bits(bits | sign);
            check(c"erf", count, 0, libm::erff(x), nomi::erf(x));
            count += 1;
        }
    };
    for center in [
        0x3180_0000,
        0x3f58_0000,
        0x3fa0_0000,
        0x4036_db6d,
        0x4080_0000,
        0x40c0_0000,
    ] {
        for bits in center - 256..=center + 256 {
            verify(bits);
        }
    }
    for bits in (0x4080_0000..0x40c0_0000).step_by(1021) {
        verify(bits);
    }
    for bits in (0x3180_0000..0x4036_db6d).step_by(4093) {
        verify(bits);
    }
    for bits in (0x3f00_0000..0x4036_db6d).step_by(257) {
        verify(bits);
    }
    for bits in [0, 1, 0x7f_ffff, 0x80_0000, 0x7f7f_ffff, 0x7f80_0000] {
        verify(bits);
    }
    count
}

#[test]
fn host_erf() {
    assert!(erf() > 250_000);
}

#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn run_fp32_checks() {
    unsafe { fp32_checked(c"activation".as_ptr(), activations()) };
    unsafe { fp32_checked(c"erf".as_ptr(), erf()) };
    #[cfg(target_arch = "xtensa")]
    ratios::run();
    #[cfg(any(target_arch = "xtensa", target_arch = "riscv32"))]
    projections::run();
    #[cfg(any(target_arch = "xtensa", target_arch = "riscv32"))]
    unsafe {
        fp32_checked(c"relu".as_ptr(), relu::run())
    };
    unsafe { fp32_checked(c"half_prefix".as_ptr(), prefix::run()) };
    unsafe { fp32_checked(c"interval_sums".as_ptr(), prefix::intervals()) };
    unsafe { fp32_checked(c"causal".as_ptr(), causal()) };
    unsafe { fp32_checked(c"gelu".as_ptr(), gelu::run()) };
    unsafe { fp32_checked(c"spatial".as_ptr(), spatial::run()) };
    unsafe { fp32_checked(c"sparse".as_ptr(), spatial::sparse()) };
    unsafe { fp32_checked(c"bf16".as_ptr(), bf16::run()) };
    unsafe { fp32_checked(c"attention".as_ptr(), attention()) };
    unsafe { fp32_checked(c"in_place".as_ptr(), in_place()) };
    unsafe { fp32_checked(c"direct".as_ptr(), direct_scores()) };
    #[cfg(feature = "rates")]
    rates::run();
}

#[test]
fn host_bf16_reference() {
    assert_eq!(bf16::run(), 80);
}

#[test]
fn host_attention_reference() {
    assert_eq!(attention(), 350);
    assert_eq!(in_place(), 192);
    assert_eq!(direct_scores(), 648);
}

#[test]
fn host_spatial_reference() {
    assert!(spatial::run() > 100);
    assert_eq!(spatial::sparse(), 24);
}
