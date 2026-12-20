//! INT8 convolution requantization and binary16 lookup operations.
use crate::Error;

/// Add the two binary16 prefix products in each table, in feature order.
///
/// `codes` holds consecutive feature planes, one byte per output row.
/// For each pair of planes, add `table[first]` followed by
/// `table[second | 64]` to each row, starting from zero. Bit 6 of either
/// binary16 high byte is clear for absolute values below two. If it is
/// set, return NaNs in all four lanes of that row to request an exact dot.
///
/// Reject empty or inconsistent shapes without modifying `sums`.
pub fn half_prefix_sums4(
    sums: &mut [[f32; 4]],
    codes: &[u8],
    pairs: &[[[f32; 4]; 256]],
) -> Result<(), crate::Error> {
    if sums.is_empty()
        || pairs.is_empty()
        || sums
            .len()
            .checked_mul(pairs.len())
            .and_then(|n| n.checked_mul(2))
            != Some(codes.len())
    {
        return Err(crate::Error::Length);
    }
    sums.fill([0.; 4]);
    #[cfg(any(
        all(feature = "esp32s3-fp", target_arch = "xtensa"),
        all(feature = "esp32p4-fp", target_arch = "riscv32")
    ))]
    if nomi_esp_kernels::half_prefix_sums4(sums, codes, pairs) {
        return Ok(());
    }
    let n = sums.len();
    for (block, table) in codes.chunks_exact(n * 2).zip(pairs) {
        let (left, right) = block.split_at(n);
        for ((sum, &a), &b) in sums.iter_mut().zip(left).zip(right) {
            if (a | b) & 64 != 0 {
                *sum = [f32::NAN; 4];
                continue;
            }
            let lo = &table[a as usize];
            let hi = &table[(b | 64) as usize];
            for lane in 0..4 {
                sum[lane] += lo[lane];
                sum[lane] += hi[lane];
            }
        }
    }
    Ok(())
}

/// Accumulate four independent queries over packed six-bit lookup indices.
/// See [`interval_sums`] for the table layout.
pub fn interval_sums4(
    sums: &mut [[f32; 4]],
    codes: &[u8],
    products: &[[[f32; 4]; 256]],
) -> Result<(), Error> {
    interval_sums(sums, codes, products)
}

/// Accumulate independent queries over packed six-bit lookup indices.
///
/// Each group contains a three-byte little-endian word per row. Its four
/// indices, low bits first, address consecutive 64-entry columns in one
/// product table. Addition order is the original feature order.
///
/// The ESP kernels handle four or eight lanes. Other widths and short
/// or unaligned rows use the same ordered additions on the scalar path.
pub fn interval_sums<const N: usize>(
    sums: &mut [[f32; N]],
    codes: &[u8],
    products: &[[[f32; N]; 256]],
) -> Result<(), Error> {
    if N == 0
        || sums.is_empty()
        || products.is_empty()
        || sums
            .len()
            .checked_mul(products.len())
            .and_then(|n| n.checked_mul(3))
            != Some(codes.len())
    {
        return Err(Error::Length);
    }
    sums.fill([0.; N]);
    #[cfg(any(
        all(feature = "esp32s3-fp", target_arch = "xtensa"),
        all(feature = "esp32p4-fp", target_arch = "riscv32")
    ))]
    if nomi_esp_kernels::interval_sums(sums, codes, products) {
        return Ok(());
    }
    let n = sums.len();
    for (plane, table) in codes.chunks_exact(3 * n).zip(products) {
        for (dst, &[a, b, c]) in sums.iter_mut().zip(plane.as_chunks::<3>().0) {
            let packed = u32::from_le_bytes([a, b, c, 0]);
            for (j, column) in table.as_chunks::<64>().0.iter().enumerate() {
                let row = &column[((packed >> (j * 6)) & 63) as usize];
                for (a, &b) in dst.iter_mut().zip(row) {
                    *a += b;
                }
            }
        }
    }
    Ok(())
}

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
