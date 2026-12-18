//! ESP32-S3 softmax division. Keep the denominator-dependent part of the
//! Xtensa divide sequence in FP registers across a whole row. A rounded
//! reciprocal times each input would change the result for some inputs.
use core::arch::asm;

// Numerator-dependent steps shared by a single ratio and a row whose
// denominator is invariant. DIVN.S makes the last rounding correction.
macro_rules! quotient_steps {
    () => {
        concat!(
            "nexp01.s {a}, {x}\n",
            "mkdadj.s {adj}, {x}\n",
            "neg.s {a}, {a}\n",
            "mov.s {rem}, {a}\n",
            "mul.s {q}, {a}, {seed}\n",
            "addexp.s {r3}, {adj}\n",
            "maddn.s {rem}, {negative}, {q}\n",
            "maddn.s {q}, {rem}, {r2}\n",
            "maddn.s {a}, {negative}, {q}\n",
            "addexpm.s {q}, {adj}\n",
            "divn.s {q}, {a}, {r3}\n",
        )
    };
}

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
            quotient_steps!(),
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
#[inline(never)]
pub fn normalize(values: &mut [f32], divisor: f32) -> bool {
    // A maximum contributes 1. Adding weights <= 1 stops at 2^24 in FP32.
    if !(1.0..=16_777_216.0).contains(&divisor) {
        return false;
    }
    let den = Divisor::new(divisor);
    let ptr = values.as_mut_ptr();
    // SAFETY: LOOPNEZ runs once per element. LSIP and SSIP advance two
    // distinct registers from the same base, reading each element before
    // replacing it. Both addresses remain within the exclusive slice for
    // every access. The divisor and its refinements are loop invariants.
    unsafe {
        asm!(
            "loopnez {count}, 2f",
            "lsip {x}, {src}, 4",
            "mov.s {adj}, {divisor}",
            "mov.s {r3}, {refined}",
            quotient_steps!(),
            "ssip {q}, {dst}, 4",
            "2:",
            count=in(reg) values.len(),
            src=inout(reg) ptr => _,
            dst=inout(reg) ptr => _,
            divisor=in(freg) den.value,
            negative=in(freg) den.negative,
            seed=in(freg) den.seed,
            r2=in(freg) den.r2,
            refined=in(freg) den.r3,
            adj=out(freg) _,
            r3=out(freg) _,
            x=out(freg) _,
            a=out(freg) _,
            rem=out(freg) _,
            q=out(freg) _,
            options(nostack)
        )
    }
    true
}

/// Ratios in the reduced exponential and erf polynomials. The numerator
/// may have either sign. The denominator is positive, finite and normal.
#[inline(always)]
pub fn quotient(value: f32, divisor: f32) -> f32 {
    Divisor::new(divisor).quotient(value)
}
