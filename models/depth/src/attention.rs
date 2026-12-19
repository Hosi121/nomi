//! Express each DINOv2 head as two exact FP32 projections over a bounded query tile.
use super::{Error, Map, ModelIo, Result, conv};
use nomi::attention::ProjectedHead;
use nomi_model_io::FeatureValues;

const HEAD: usize = 64;

// (Position strip, queries per tile). QK projects over the padded key
// stride, while the value projection runs over the query tile itself.
fn layout(io: &impl ModelIo) -> (usize, usize) {
    if let Some(tile) = ProjectedHead::preferred_tile_64() {
        return (if super::s3_layout(io) { 8 } else { 6 }, tile);
    }
    let large = io.external_ram_bytes() >= 16 << 20;
    let tile = if large { 56 } else { 16 };
    if super::s3_layout(io) {
        return (8, tile);
    }
    // Each P4 worker consumes 12 queries in two complete six-position
    // strips. Use the same layout when the encoder keeps only one head.
    if !cfg!(target_arch = "riscv32") {
        return (6, 24);
    }
    (14, tile)
}

pub(super) fn stride(io: &impl ModelIo, tokens: usize) -> usize {
    if tokens >= 128 && !conv::POINTWISE_FMA {
        let (strip, _) = layout(io);
        tokens.next_multiple_of(strip)
    } else {
        tokens
    }
}

pub(super) fn run(
    io: &impl ModelIo,
    k: &Map,
    v: &mut Map,
    out: &mut [f32],
    n: usize,
    spare: &mut [f32],
) -> Result<()> {
    let stride = k.image.width;
    let heads = k.image.channels / HEAD;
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
        let mut q = FeatureValues::zeros(out.len())?;
        q.copy_from_slice(out);
        return shape
            .run_scheduled(
                [&q, &k.data, &v.data],
                out,
                &mut super::zeros(size)?,
                0.125,
                io.planes(),
                &mut || {},
            )
            .map_err(|_| Error::Shape);
    }

    let (_, width) = layout(io);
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
        let k = &k.data[offset..][..HEAD * stride];
        let v = &mut v.data[offset..][..HEAD * stride];
        let out = &mut out[offset..][..HEAD * stride];
        // V is the second projection's [output channel, true key] weights.
        if stride != n {
            for channel in 1..HEAD {
                v.copy_within(channel * stride..channel * stride + n, channel * n);
            }
        }
        let v = &v[..HEAD * n];
        #[cfg(all(feature = "replay", not(target_os = "none")))]
        {
            io.observe_f32("query", out)?;
            io.observe_f32("key", k)?;
            io.observe_f32("value", v)?;
        }
        head.run_in_place([k, v], out, scratch, 0.125, io.planes())
            .map_err(|_| Error::Shape)?;
        #[cfg(all(feature = "replay", not(target_os = "none")))]
        io.observe_f32("attended", out)?;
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
    fn native_layouts_cover_the_224_and_518_grids() {
        for (mib, tile, padded) in [(8, 16, [264, 1376]), (32, 24, [258, 1374])] {
            let io = super::super::TestIo(mib << 20);
            let (strip, queries) = layout(&io);
            assert_eq!(queries, tile);
            assert_eq!(queries % strip, 0);
            for (n, pitch) in [257, 1370].into_iter().zip(padded) {
                assert_eq!(stride(&io, n), if conv::POINTWISE_FMA { n } else { pitch });
            }
        }
    }

    #[test]
    fn tiled_attention_matches_each_real_query_and_excludes_stride_padding() {
        for (n, mib) in [127, 128, 135, 136, 144, 145]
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
            let mut actual = q.data.to_vec();
            run(
                &super::super::TestIo(mib << 20),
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
