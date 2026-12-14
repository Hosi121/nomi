//! ESP32-S3 softmax division. Keep the denominator-dependent part of the
//! Xtensa divide sequence in FP registers across a whole row. A rounded
//! reciprocal times each input would change the result for some inputs.
use core::arch::asm;

#[derive(Clone, Copy)]
struct Divisor {
    value: f32,
    negative: f32,
    seed: f32,
    r2: f32,
    r3: f32,
}

impl Divisor {
    // Split exponent handling from reciprocal refinement. For the
    // normalized denominator d, each iteration adds r*(1 - d*r) to r.
    #[inline(always)]
    fn new(value: f32) -> Self {
        let (negative, seed, r2, r3);
        // SAFETY: Register-only arithmetic on the ESP32-S3 FPU. All
        // temporaries are distinct early outputs, including the residual.
        unsafe {
            asm!(
                "div0.s {seed}, {value}",
                "nexp01.s {negative}, {value}",
                "const.s {error}, 1",
                "mov.s {r2}, {seed}",
                "maddn.s {error}, {negative}, {seed}",
                "maddn.s {r2}, {error}, {seed}",
                "const.s {error}, 1",
                "maddn.s {error}, {negative}, {r2}",
                "maddn.s {r2}, {error}, {r2}",
                "const.s {error}, 1",
                "mov.s {r3}, {r2}",
                "maddn.s {error}, {negative}, {r2}",
                "maddn.s {r3}, {error}, {r2}",
                value = in(freg) value,
                negative = out(freg) negative,
                seed = out(freg) seed,
                r2 = out(freg) r2,
                r3 = out(freg) r3,
                error = out(freg) _,
                options(pure,nomem,nostack)
            )
        }
        Self {
            value,
            negative,
            seed,
            r2,
            r3,
        }
    }

    // Refine each normalized quotient using its residual. DIVN.S performs
    // the last correction after restoring the exponent for this numerator.
    #[inline(always)]
    fn quotient(self, x: f32) -> f32 {
        let y;
        // SAFETY: No memory access or jumps. Both exponent-adjusted
        // registers are declared inout so the next value gets fresh copies.
        unsafe {
            asm!(
                "nexp01.s {a}, {x}",
                "mkdadj.s {adj}, {x}",
                "neg.s {a}, {a}",
                "mov.s {rem}, {a}",
                "mul.s {q}, {a}, {seed}",
                "addexp.s {r3}, {adj}",
                "maddn.s {rem}, {negative}, {q}",
                "maddn.s {q}, {rem}, {r2}",
                "maddn.s {a}, {negative}, {q}",
                "addexpm.s {q}, {adj}",
                "divn.s {q}, {a}, {r3}",
                x=in(freg) x,
                adj=inout(freg) self.value => _,
                negative=in(freg) self.negative,
                seed=in(freg) self.seed,
                r2=in(freg) self.r2,
                r3=inout(freg) self.r3 => _,
                a=out(freg) _,
                rem=out(freg) _,
                q=out(freg) y,
                options(pure,nomem,nostack),
            )
        }
        y
    }
}

/// Divide nonnegative softmax weights (each at most one) by their sum.
/// If the sum is outside the finite softmax range the input is untouched.
pub fn normalize(values: &mut [f32], divisor: f32) -> bool {
    // A maximum contributes 1. Adding weights <= 1 stops at 2^24 in FP32.
    if !(1.0..=16_777_216.0).contains(&divisor) {
        return false;
    }
    let den = Divisor::new(divisor);
    for v in values {
        *v = den.quotient(*v);
    }
    true
}

/// Evaluate the reduced exponential's ratio with a nonnegative numerator
/// below 1 and a positive denominator in [1.5, 2.5].
#[inline(always)]
pub fn quotient(value: f32, divisor: f32) -> f32 {
    Divisor::new(divisor).quotient(value)
}
