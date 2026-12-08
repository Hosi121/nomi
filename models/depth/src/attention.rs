//! Express each DINOv2 head as two exact FP32 projections over a bounded query tile.
use super::{Error, Map, ModelIo, Result, conv};
use nomi::attention::ProjectedHead;
use nomi_model_io::FeatureValues;

const HEAD: usize = 64;
// Eight is the S3 assembly strip width. The portable target kernel reduces
// fourteen positions at once, so 56 also avoids its scalar tail on the P4.
const SMALL_TILE: usize = 16;
const LARGE_TILE: usize = 56;

// Large grids amortize the query and softmax transposes. Padding the position
// stride also allows the S3 kernel to load eight adjacent FP32 values at once.
pub(super) fn stride(io: &impl ModelIo, tokens: usize) -> usize {
    if tokens >= 128 && !conv::POINTWISE_FMA {
        tokens.next_multiple_of(if super::s3_layout(io) { 8 } else { 14 })
    } else {
        tokens
    }
}

pub(super) fn run(
    io: &impl ModelIo,
    q: &Map,
    k: &Map,
    v: &mut Map,
    out: &mut [f32],
    n: usize,
    spare: &mut [f32],
) -> Result<()> {
    let stride = q.image.width;
    let heads = q.image.channels / HEAD;
    if n < 128 || conv::POINTWISE_FMA {
        let shape = nomi::attention::Shape {
            heads,
            depth: HEAD,
            channels: HEAD,
            queries: n,
            keys: n,
        };
        let size = shape
            .scratch_elements(io.planes())
            .map_err(|_| Error::Shape)?;
        return shape
            .run_scheduled(
                [&q.data, &k.data, &v.data],
                out,
                &mut super::zeros(size)?,
                0.125,
                io.planes(),
                &mut || {},
            )
            .map_err(|_| Error::Shape);
    }

    let width = if io.external_ram_bytes() >= 16 << 20 {
        LARGE_TILE
    } else {
        SMALL_TILE
    };
    let head = ProjectedHead {
        queries: n,
        keys: n,
        depth: HEAD,
        channels: HEAD,
        q_stride: stride,
        k_stride: stride,
        out_stride: stride,
        tile: width,
    };
    let required = head.scratch_elements().map_err(|_| Error::Shape)?;
    let mut owned;
    let scratch = if let Some(s) = spare.get_mut(..required) {
        s
    } else {
        owned = FeatureValues::zeros(required)?;
        &mut owned
    };
    for i in 0..heads {
        let offset = i * HEAD * stride;
        let q = &q.data[offset..][..HEAD * stride];
        let k = &k.data[offset..][..HEAD * stride];
        let v = &mut v.data[offset..][..HEAD * stride];
        let out = &mut out[offset..][..HEAD * stride];
        // V is the second projection's [output channel, true key] weights.
        if stride != n {
            for channel in 1..HEAD {
                v.copy_within(channel * stride..channel * stride + n, channel * n);
            }
        }
        head.run([q, k, &v[..HEAD * n]], out, scratch, 0.125, io.planes())
            .map_err(|_| Error::Shape)?;
        if stride != n {
            for row in out.chunks_exact_mut(stride) {
                row[n..].fill(0.);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_attention_matches_each_real_query_and_excludes_stride_padding() {
        for (n, mib) in [127, 128, 135, 136]
            .into_iter()
            .flat_map(|n| [(n, 8), (n, 32)])
        {
            let pitch = stride(&super::super::TestIo(mib << 20), n);
            let heads = 2;
            let channels = HEAD * heads;
            let mut state = 31u32;
            let mut make = || {
                let mut m = Map::new(channels, 1, pitch).unwrap();
                let mut compact = alloc::vec::Vec::new();
                for row in m.data.chunks_exact_mut(pitch) {
                    row[n..].fill(1000.);
                    for v in &mut row[..n] {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        *v = ((state >> 16) as f32 / 65536. - 0.5) * 2.;
                        compact.push(*v);
                    }
                }
                (m, compact)
            };
            let (q, cq) = make();
            let (k, ck) = make();
            let (mut v, cv) = make();
            let mut actual = alloc::vec![0.; channels * pitch];
            run(
                &super::super::TestIo(mib << 20),
                &q,
                &k,
                &mut v,
                &mut actual,
                n,
                &mut [],
            )
            .unwrap();
            let reference = nomi::attention::Shape {
                heads,
                depth: HEAD,
                channels: HEAD,
                queries: n,
                keys: n,
            };
            let mut expect = alloc::vec![0.; channels * n];
            reference
                .run(
                    [&cq, &ck, &cv],
                    &mut expect,
                    &mut alloc::vec![0.; n * nomi::attention::QUERY_TILE],
                    0.125,
                    || {},
                )
                .unwrap();
            for (a, b) in actual.chunks_exact(pitch).zip(expect.chunks_exact(n)) {
                assert!(
                    a[..n]
                        .iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
        }
    }
}
