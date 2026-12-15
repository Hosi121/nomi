//! S3's 20-bit accumulator can consume a whole filter if the input energy
//! times the squared filter norm stays within the squared bias headroom.
use nomi::qgraph::{pack_s3_bias, rounded_bias};

// A single-pixel projection always starts at tap zero. Compute a shared
// QACC spill interval with no dependence on the sample or bias. Each
// partial starts from zero and is added to a separate i32 sum. At most
// 128 * 4095 fits all prefixes of either sign in a signed 20-bit lane.
pub(super) fn add_spill_interval(records: &mut Vec<u8>, weights: &[u8], channels: usize) {
    if records.chunks_exact(68).all(|r| r[64..] == [255; 4]) {
        return; // The complete layer fits including rounded bias.
    }
    let mut tiles = (channels / 16).min(4095);
    for filter in weights.chunks_exact(channels * 16) {
        // Find the shortest unsafe window of complete 16-tap tiles. Each
        // tile enters and leaves at most once. Even 16 * |-128| fits alone.
        let mut sums = [0u32; 16];
        let mut left = 0;
        for (right, tile) in filter.chunks_exact(256).enumerate() {
            for tap in tile.chunks_exact(16) {
                for (sum, &weight) in sums.iter_mut().zip(tap) {
                    *sum += u32::from((weight as i8).unsigned_abs());
                }
            }
            while sums.iter().any(|&n| n > 4095) {
                tiles = tiles.min(right - left);
                for tap in filter[left * 256..][..256].chunks_exact(16) {
                    for (sum, &weight) in sums.iter_mut().zip(tap) {
                        *sum -= u32::from((weight as i8).unsigned_abs());
                    }
                }
                left += 1;
            }
        }
    }
    records.extend((tiles as u32).to_le_bytes());
}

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
        if uniform && pack_s3_bias(bytemuck::cast_slice(filter), &bias, shifts[0]).is_some() {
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
    fn spill_interval_covers_every_lane_and_starting_tile() {
        let channels = 16 * 13;
        let mut weights = vec![0u8; channels * 32];
        let spill = |w: &[u8]| {
            let mut records = vec![0; 2 * 68];
            add_spill_interval(&mut records, w, channels);
            u32::from_le_bytes(records[136..].try_into().unwrap())
        };
        assert_eq!(spill(&weights), 13);
        // Only the last lane of the second block is large. 32 taps
        // at -128 times -128 overflow the positive end by exactly one.
        for w in weights[channels * 16 + 5 * 256 + 15..]
            .iter_mut()
            .step_by(16)
            .take(32)
        {
            *w = 128;
        }
        assert_eq!(spill(&weights), 1);
        weights[channels * 16 + 5 * 256 + 15] = 127;
        assert_eq!(spill(&weights), 13);
        let mut records = vec![255; 2 * 68];
        add_spill_interval(&mut records, &weights, channels);
        assert_eq!(records.len(), 136);
    }

    #[test]
    fn spill_interval_matches_exhaustive_window_search() {
        for count in [1, 2, 7, 19, 96] {
            let weights: Vec<u8> = (0..count * 256 * 3)
                .map(|i| (((i * 17 + i / 73) as i8) >> (i / 256 % 5)) as u8)
                .collect();
            let mut records = vec![0; 68 * 3];
            add_spill_interval(&mut records, &weights, count * 16);
            let tiles = u32::from_le_bytes(records[204..].try_into().unwrap()) as usize;
            let fits = |n: usize| {
                weights.chunks_exact(count * 256).all(|f| {
                    f.windows(n * 256).step_by(256).all(|window| {
                        (0..16).all(|lane| {
                            window[lane..]
                                .iter()
                                .step_by(16)
                                .map(|&w| usize::from((w as i8).unsigned_abs()))
                                .sum::<usize>()
                                <= 4095
                        })
                    })
                })
            };
            assert!(tiles > 0 && tiles <= count && fits(tiles));
            assert!(tiles == count || !fits(tiles + 1));
        }
    }

    #[test]
    fn unconditional_filters_use_the_existing_limit_word() {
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
        assert_eq!(limit(&bias, &weights, &[1; 16], true), u32::MAX);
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
