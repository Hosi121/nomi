//! Count inactive FP32 operations on the 518-pixel network, without saving
//! attention matrices. A change-free group is an observation after the
//! additions, not a condition that can safely predict them in advance.
use nomi_model_io::Error;

const N: usize = 1370;
const D: usize = 64;
const HIDDEN: usize = 1536;
const LAYERS: usize = 12;
const HEADS: usize = 6;
const PITCH: usize = N.next_multiple_of(8);

#[derive(Default)]
pub(super) struct Scan {
    inputs: Vec<Vec<f32>>,
    heads: Vec<Counts>,
    hidden_zeros: Vec<usize>,
    offset: usize,
}

#[derive(Default, Clone, Copy)]
struct Counts {
    zeros: u64,
    unchanged: u64,
    s3: u64,
    p4: u64,
}

impl Scan {
    pub(super) fn observe(&mut self, name: &str, data: &[f32]) -> Result<(), Error> {
        // The bounded host plan pads Q, K, output and the FFN to whole S3 strips.
        let pitch = PITCH;
        match name {
            "query" if self.inputs.is_empty() && data.len() == D * pitch => {
                self.inputs.push(data.to_vec())
            }
            "key" if self.inputs.len() == 1 && data.len() == D * pitch => {
                self.inputs.push(data.to_vec())
            }
            "value" if self.inputs.len() == 2 && data.len() == D * N => {
                self.inputs.push(data.to_vec())
            }
            "attended" if data.len() == D * pitch => {
                let [q, k, v] = self.inputs.as_slice() else {
                    return Err(Error::Format);
                };
                self.heads.push(check_head(q, k, v, data, pitch)?);
                self.inputs.clear();
            }
            "gelu"
                if (self.hidden_zeros.is_empty() || self.offset == pitch)
                    && self.heads.len() == (self.hidden_zeros.len() + 1) * HEADS =>
            {
                self.offset = 0;
                self.hidden_zeros.push(0);
            }
            "activated" if !data.is_empty() && data.len().is_multiple_of(HIDDEN) => {
                let width = data.len() / HIDDEN;
                if self.offset + width > pitch {
                    return Err(Error::Format);
                }
                let active = N.saturating_sub(self.offset).min(width);
                let zeros = self.hidden_zeros.last_mut().ok_or(Error::Format)?;
                for row in data.chunks_exact(width) {
                    *zeros += row[..active].iter().filter(|&&x| x == 0.).count();
                }
                self.offset += width;
            }
            "predict" | "bias" | "weights" => {}
            _ => return Err(Error::Format),
        }
        Ok(())
    }

    pub(super) fn report(self) -> std::io::Result<()> {
        if self.heads.len() != HEADS * LAYERS
            || self.hidden_zeros.len() != LAYERS
            || self.offset != PITCH
            || !self.inputs.is_empty()
        {
            return Err(std::io::Error::other("incomplete Depth activation scan"));
        }
        println!("layer,head,probabilities,zeros,pv_macs,unchanged,unchanged_1x8,unchanged_4x6");
        let mut total = Counts::default();
        for (i, c) in self.heads.iter().enumerate() {
            println!(
                "{},{},{},{},{},{},{},{}",
                i / HEADS,
                i % HEADS,
                N * N,
                c.zeros,
                N * N * D,
                c.unchanged,
                c.s3,
                c.p4
            );
            total.zeros += c.zeros;
            total.unchanged += c.unchanged;
            total.s3 += c.s3;
            total.p4 += c.p4;
        }
        let p = HEADS * LAYERS * N * N;
        eprintln!(
            "{} / {p} zero probabilities, {} / {} zero GELU outputs",
            total.zeros,
            self.hidden_zeros.iter().sum::<usize>(),
            N * HIDDEN * LAYERS
        );
        eprintln!(
            "{} / {} unchanged PV additions, {} in 1x8 groups, {} in 4x6 groups",
            total.unchanged,
            (p as u64) * D as u64,
            total.s3,
            total.p4
        );
        Ok(())
    }
}

// Each set bit marks a channel whose FP32 accumulator did not change for
// one query and key. Count only complete strips entirely inside the image.
fn strips(masks: &[u64], width: usize) -> u64 {
    masks
        .chunks_exact(width)
        .map(|strip| {
            let mask = strip.iter().fold(u64::MAX, |a, b| a & b);
            if width == 8 {
                u64::from(mask.count_ones()) * 8
            } else {
                let pairs = mask & (mask >> 1);
                let fours = pairs & (pairs >> 2) & 0x1111_1111_1111_1111;
                u64::from(fours.count_ones()) * 4 * 6
            }
        })
        .sum()
}

fn check_head(q: &[f32], k: &[f32], v: &[f32], out: &[f32], pitch: usize) -> Result<Counts, Error> {
    let mut c = Counts::default();
    let mut p = vec![0f32; N];
    // LCM of the two native query strip widths. No padded query is counted.
    const TILE: usize = 24;
    let mut masks = vec![0u64; N * TILE];
    for start in (0..N).step_by(TILE) {
        let count = (N - start).min(TILE);
        masks.fill(0);
        for lane in 0..count {
            let query = start + lane;
            p.fill(0.);
            for (x, keys) in q.chunks_exact(pitch).zip(k.chunks_exact(pitch)) {
                for (s, key) in p.iter_mut().zip(keys) {
                    *s += x[query] * key;
                }
            }
            let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max) * 0.125;
            let mut sum = 0.;
            for s in &mut p {
                *s = libm::expf(*s * 0.125 - max);
                sum += *s;
            }
            for s in &mut p {
                *s /= sum;
                c.zeros += u64::from(*s == 0.);
            }
            for (channel, values) in v.chunks_exact(N).enumerate() {
                let mut value = 0f32;
                for ((a, w), mask) in p
                    .iter()
                    .zip(values)
                    .zip(masks[lane..].iter_mut().step_by(TILE))
                {
                    let next = value + a * w;
                    *mask |= u64::from(next.to_bits() == value.to_bits()) << channel;
                    value = next;
                }
                if value.to_bits() != out[channel * pitch + query].to_bits() {
                    return Err(Error::Format);
                }
            }
        }
        for key in masks.chunks_exact(TILE) {
            c.unchanged += key.iter().map(|m| u64::from(m.count_ones())).sum::<u64>();
            c.s3 += strips(&key[..count], 8);
            c.p4 += strips(&key[..count], 6);
        }
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strips_need_all_lanes_and_aligned_channels() {
        let mut masks = [u64::MAX; 9];
        assert_eq!(strips(&masks, 8), 64 * 8);
        assert_eq!(strips(&masks, 6), 64 * 6);
        masks[0] ^= 1 << 3;
        masks[5] ^= 1 << 4;
        assert_eq!(strips(&masks, 8), 62 * 8);
        assert_eq!(strips(&masks, 6), 56 * 6);
        masks[6] = 0;
        assert_eq!(strips(&masks, 8), 0);
        assert_eq!(strips(&masks, 6), 56 * 6);
    }
}
