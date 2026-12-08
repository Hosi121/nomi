//! S3's 20-bit accumulator can consume a whole filter if the input energy
//! times the squared filter norm stays within the squared bias headroom.
use nomi::qgraph::{pack_s3_bias, rounded_bias};

pub(super) fn bias_records(bias: &[u8], weights: &[u8], shifts: &[u8], pointwise: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(bias.len() + shifts.len() / 4);
    let block_bytes = weights.len() / (shifts.len() / 16);
    for ((raw, filter), shifts) in bias
        .chunks_exact(64)
        .zip(weights.chunks_exact(block_bytes))
        .zip(shifts.chunks_exact(16))
    {
        let bias =
            core::array::from_fn(|i| i32::from_le_bytes(raw[i * 4..][..4].try_into().unwrap()));
        let mut limit = 0;
        let uniform = shifts.iter().all(|s| *s == shifts[0]);
        if uniform
            && !pointwise
            && pack_s3_bias(bytemuck::cast_slice(filter), &bias, shifts[0]).is_some()
        {
            // Every signed INT8 input fits, including clipped windows. The
            // existing energy field can therefore accept every u32 energy.
            limit = u32::MAX;
        } else if uniform && let Some((initial, _)) = rounded_bias(&bias, shifts[0]) {
            let mut squares = [[0u64; 2]; 16];
            for tap in filter.chunks_exact(16) {
                for (sum, &w) in squares.iter_mut().zip(tap) {
                    sum[usize::from((w as i8) < 0)] += i64::from(w as i8).pow(2) as u64;
                }
            }
            limit = u32::MAX;
            for ([positive, negative], bias) in squares.into_iter().zip(initial) {
                // A one-sign input can only increase a prefix with one sign of weight.
                let square = if pointwise {
                    positive.max(negative)
                } else {
                    positive + negative
                };
                let headroom = u64::from(524287 - bias.unsigned_abs());
                if let Some(max_energy) = headroom.pow(2).checked_div(square) {
                    limit = limit.min(max_energy.min(u64::from(u32::MAX)) as u32);
                }
            }
        }
        bytes.extend_from_slice(raw);
        bytes.extend(limit.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_filter_with_an_unconditional_bound_uses_the_existing_limit_word() {
        let mut bias = [0; 64];
        // At shift one the rounded bias leaves exactly 128 of headroom.
        bias[..4].copy_from_slice(&524_158i32.to_le_bytes());
        let mut weights = [0; 144];
        weights[0] = (-1i8) as u8;
        let limit = |b: &[u8], w: &[u8], s: &[u8], point| {
            let record = bias_records(b, w, s, point);
            assert_eq!(record.len(), 68);
            u32::from_le_bytes(record[64..].try_into().unwrap())
        };
        assert_eq!(limit(&bias, &weights, &[1; 16], false), u32::MAX);
        assert_eq!(limit(&bias, &weights, &[1; 16], true), 128 * 128);
        bias[..4].copy_from_slice(&524_159i32.to_le_bytes());
        assert_eq!(limit(&bias, &weights, &[1; 16], false), 127 * 127);
        let mut mixed = [1; 16];
        mixed[15] = 2;
        assert_eq!(limit(&bias, &weights, &mixed, false), 0);
    }

    #[test]
    fn threshold_matches_the_lane_with_the_least_remaining_headroom() {
        let mut bias = [0u8; 128];
        bias[..4].copy_from_slice(&524_276i32.to_le_bytes());
        let mut weights = [0u8; 64];
        weights[0] = (-3i8) as u8;
        weights[16] = 4;
        let records = bias_records(&bias, &weights, &[1; 32], false);
        // Rounded bias is 524277. At input energy 4, 4*(3²+4²) = 10².
        assert_eq!(&records[..64], &bias[..64]);
        assert_eq!(&records[64..68], &4u32.to_le_bytes());
        assert_eq!(&records[68..132], &bias[64..]);
        assert_eq!(&records[132..], &u32::MAX.to_le_bytes());
        let point = bias_records(&bias, &weights, &[1; 32], true);
        assert_eq!(&point[64..68], &6u32.to_le_bytes()); // floor(10² / max(3², 4²))
    }
}
