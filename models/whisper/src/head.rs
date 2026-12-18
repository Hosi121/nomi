//! Full 1,500-position encoder self-attention. The self-K spool supplies
//! padding lanes for projection only; softmax sees exactly the recorded keys.
use crate::{HEAD, POSITIONS};
#[cfg(test)]
use alloc::{vec, vec::Vec};
use nomi::{
    attention::ProjectedHead,
    conv::{POINTWISE_FMA, PlaneExecutor},
};
use nomi_model_io::{Error, FeatureValues};

// The full 1,500 keys already fill P4 six-position strips. The S3
// padded keys never enter softmax. Keep the fallback path compact.
const P4: bool = nomi::conv::pointwise_row_group(HEAD, POSITIONS) == 4;
pub(super) const KEY_STRIDE: usize = if POINTWISE_FMA || P4 {
    POSITIONS
} else if cfg!(target_arch = "xtensa") {
    POSITIONS.next_multiple_of(8)
} else {
    POSITIONS.next_multiple_of(56)
};

pub(super) fn run(
    q: &mut [f32],
    k: &[f32],
    v: &[f32],
    planes: &dyn PlaneExecutor,
) -> Result<(), Error> {
    if POINTWISE_FMA {
        // The trained attention keeps its separate multiply and add when an
        // independent layer requests fused pointwise convolution.
        let out = crate::transformer::attend(q, k, v, planes)?;
        q.copy_from_slice(&out);
        return Ok(());
    }
    let shape = ProjectedHead {
        queries: POSITIONS,
        keys: POSITIONS,
        depth: HEAD,
        channels: HEAD,
        q_stride: POSITIONS,
        k_stride: KEY_STRIDE,
        out_stride: POSITIONS,
        tile: if P4 {
            72
        } else if cfg!(target_arch = "xtensa") {
            16
        } else {
            56
        },
    };
    let mut scratch = FeatureValues::zeros(shape.scratch_elements().map_err(|_| Error::Shape)?)?;
    shape
        .run_in_place([k, v], q, &mut scratch, 0.125, planes)
        .map_err(|_| Error::Shape)?;
    Ok(())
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
        let mut actual = q;
        run(&mut actual, &padded_k, &v, &SerialPlanes).unwrap();
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
        );
    }
}
