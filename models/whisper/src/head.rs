//! Full 1,500-position encoder self-attention. The self-K spool supplies
//! padding lanes for projection only; softmax sees exactly the recorded keys.
use crate::{HEAD, POSITIONS};
use alloc::{vec, vec::Vec};
use nomi::{
    attention::ProjectedHead,
    conv::{POINTWISE_FMA, PlaneExecutor},
};
use nomi_model_io::{Error, FeatureValues};

// 1,512 is divisible by both S3's 8-wide and P4's 14-wide pointwise kernel.
pub(super) const KEY_STRIDE: usize = if POINTWISE_FMA {
    POSITIONS
} else {
    POSITIONS.next_multiple_of(56)
};

pub(super) fn run(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    planes: &dyn PlaneExecutor,
) -> Result<Vec<f32>, Error> {
    if POINTWISE_FMA {
        // The trained attention keeps its separate multiply and add when an
        // independent layer requests fused pointwise convolution.
        return crate::transformer::attend(q, k, v, planes);
    }
    let shape = ProjectedHead {
        queries: POSITIONS,
        keys: POSITIONS,
        depth: HEAD,
        channels: HEAD,
        q_stride: POSITIONS,
        k_stride: KEY_STRIDE,
        out_stride: POSITIONS,
        tile: if cfg!(target_arch = "xtensa") { 16 } else { 56 },
    };
    let mut scratch = FeatureValues::zeros(shape.scratch_elements().map_err(|_| Error::Shape)?)?;
    let mut out = vec![0.; HEAD * POSITIONS];
    shape
        .run([q, k, v], &mut out, &mut scratch, 0.125, planes)
        .map_err(|_| Error::Shape)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nomi::{attention::Shape, conv::SerialPlanes};

    #[test]
    fn all_positions_match_the_ordered_attention_reference() {
        // Nontrivial finite keys, queries and values; 1,500 includes a partial last tile.
        let mut state = 412_957u32;
        let mut tensor = || -> Vec<f32> {
            (0..HEAD * POSITIONS)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 8) as f32 - 8_388_608.) / 4_194_304.
                })
                .collect()
        };
        let (q, k, v) = (tensor(), tensor(), tensor());
        let shape = Shape {
            heads: 1,
            depth: HEAD,
            channels: HEAD,
            queries: POSITIONS,
            keys: POSITIONS,
        };
        let mut expected = vec![0.; HEAD * POSITIONS];
        let mut scratch = vec![0.; shape.scratch_elements(&SerialPlanes).unwrap()];
        shape
            .run([&q, &k, &v], &mut expected, &mut scratch, 0.125, || {})
            .unwrap();
        let mut padded_k = vec![1000.; HEAD * KEY_STRIDE];
        for (row, values) in padded_k
            .chunks_exact_mut(KEY_STRIDE)
            .zip(k.chunks_exact(POSITIONS))
        {
            row[..POSITIONS].copy_from_slice(values);
        }
        let actual = run(&q, &padded_k, &v, &SerialPlanes).unwrap();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
        );
    }
}
