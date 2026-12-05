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
            Self::HalfEven => libm::rintf(value) as i8,
        }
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
        let value = i64::from(value);
        let shift = self.right_shift;
        let rounded = if shift <= 0 {
            value << (-shift as u32)
        } else {
            let floor = value >> shift;
            let remainder = value - (floor << shift);
            let half = 1_i64 << (shift - 1);
            let tie_up = self.rounding == Rounding::HalfUp || floor & 1 != 0;
            floor + i64::from(remainder > half || (remainder == half && tie_up))
        };
        rounded.clamp(-128, 127) as i8
    }
}
