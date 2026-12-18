//! Calibrate separate FP32 multiply and addition on the same number of pairs.
//! The register loop is a control, not an estimate of real memory bandwidth.
use super::Aligned;
use nomi::conv::{SerialPlanes, accumulate_pointwise};

const DIM: usize = 384;
const POSITIONS: usize = 48;
const ROWS: usize = 4;
const REPEATS: usize = 96;
const PAIRS: usize = DIM * POSITIONS * ROWS * REPEATS;

static INPUT: Aligned<[f32; DIM * POSITIONS]> = {
    let mut x = [0.; DIM * POSITIONS];
    let mut i = 0;
    while i < x.len() {
        x[i] = (((i / POSITIONS * 11 + i % POSITIONS * 7) % 127) as f32 - 63.) / 33.;
        i += 1;
    }
    Aligned(x)
};
static WEIGHTS: Aligned<[f32; ROWS * DIM]> = {
    let mut w = [0.; ROWS * DIM];
    let mut i = 0;
    while i < w.len() {
        w[i] = (((i / DIM * 7 + i % DIM * 13) % 29) as f32 - 14.) / 11.;
        i += 1;
    }
    Aligned(w)
};

const fn reference() -> [f32; ROWS * POSITIONS] {
    let mut result = [0.; ROWS * POSITIONS];
    let mut j = 0;
    while j < result.len() {
        let mut sum = 0.;
        let mut i = 0;
        while i < DIM {
            sum += INPUT.0[i * POSITIONS + j % POSITIONS] * WEIGHTS.0[j / POSITIONS * DIM + i];
            i += 1;
        }
        result[j] = sum;
        j += 1;
    }
    result
}

fn projection() {
    static EXPECTED: [f32; ROWS * POSITIONS] = reference();
    let mut output = Aligned([0.; ROWS * POSITIONS]);
    for _ in 0..REPEATS {
        output.0.fill(0.);
        accumulate_pointwise(
            &INPUT.0,
            &WEIGHTS.0,
            &mut output.0,
            POSITIONS,
            &SerialPlanes,
        )
        .unwrap();
        core::hint::black_box(&output);
    }
    for (&got, want) in output.0.iter().zip(EXPECTED) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[cfg(not(test))]
extern "C" fn measure(registers: bool) {
    if !registers {
        return projection();
    }
    const { assert!(PAIRS.is_multiple_of(128) && PAIRS / 4 < (1 << 22)) }
    unsafe extern "C" {
        fn nomi_registers(loops: usize, lhs: u32, rhs: u32, out: *mut f32);
    }
    let mut out = [0.; 4];
    // SAFETY: The loop count is a positive multiple of four. Each worker
    // owns its four outputs. All partial sums of 0.75 are exactly representable.
    unsafe {
        nomi_registers(
            PAIRS / 32,
            1.5f32.to_bits(),
            0.5f32.to_bits(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(out, [(PAIRS / 4) as f32 * 0.75; 4]);
}

#[cfg(not(test))]
pub(super) fn run() {
    unsafe extern "C" {
        fn fp32_rates(pairs: usize, job: extern "C" fn(bool));
    }
    // SAFETY: The function does not borrow any of the caller's data.
    unsafe { fp32_rates(PAIRS, measure) }
}

#[test]
fn projection_matches_scalar_order() {
    assert_eq!(PAIRS, 7_077_888);
    projection();
}
