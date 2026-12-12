//! Power-of-two requantization for symmetric INT8 convolutions.
use crate::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Rounding {
    /// Ties go towards positive infinity (ESP32-S3).
    HalfUp,
    /// Ties go to the nearest even integer (ESP32-P4).
    HalfEven,
}

impl Rounding {
    /// Round to the target convention and saturate to the signed byte range.
    pub fn to_i8(self, value: f32) -> i8 {
        match self {
            Self::HalfUp => libm::floorf(value + 0.5) as i8,
            Self::HalfEven => nearest_i32(value).clamp(-128, 127) as i8,
        }
    }
}

#[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
pub(crate) use nomi_esp_kernels::accumulator_f32;

#[cfg(not(all(feature = "esp32p4-fp", target_arch = "riscv32")))]
#[inline]
pub(crate) fn accumulator_f32(value: i64) -> f32 {
    value as f32
}

#[inline]
pub(crate) fn nearest_i32(value: f32) -> i32 {
    #[cfg(all(feature = "esp32p4-fp", target_arch = "riscv32"))]
    {
        nomi_esp_kernels::nearest_i32(value)
    }
    #[cfg(not(all(feature = "esp32p4-fp", target_arch = "riscv32")))]
    {
        libm::rintf(value) as i32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requant {
    right_shift: i8,
    rounding: Rounding,
}

impl Requant {
    /// Positive shifts divide the accumulator by 2^shift, negative shifts multiply.
    pub fn new(right_shift: i8, rounding: Rounding) -> Result<Self, Error> {
        if !(-31..=31).contains(&right_shift) {
            return Err(Error::InvalidQuantization);
        }
        Ok(Self {
            right_shift,
            rounding,
        })
    }

    #[inline]
    pub fn apply(self, value: i32) -> i8 {
        requantize(value, self.right_shift, self.rounding)
    }
}

/// Apply a shift previously validated by `Requant::new`.
#[inline]
pub(crate) fn requantize(value: i32, shift: i8, rounding: Rounding) -> i8 {
    let rounded = if shift <= 0 {
        // Clamping before a left shift preserves saturation to the final byte.
        value.clamp(-128, 127) << (-shift).min(8)
    } else {
        let floor = value >> shift;
        let half = 1 << (shift - 1);
        let above_or_odd = (value & (half - 1)) != 0 || (floor & 1) != 0;
        floor + i32::from(value & half != 0 && (rounding == Rounding::HalfUp || above_or_odd))
    };
    rounded.clamp(-128, 127) as i8
}
