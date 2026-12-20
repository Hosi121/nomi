use alloc::{format, vec, vec::Vec};
use nomi::{
    attention::{ProjectedHead, Shape},
    conv::{self, PlaneExecutor},
};
use nomi_model_io::{Error, FeatureValues, ModelIo};

use crate::{
    D, HEAD, HEADS, LAYERS, MAX_STEPS, POSITIONS, TRANSFORMER_TILE,
    archive::{Archive, read_floats, write_floats},
    layers::{Linear, Norm, add, mlp},
};

const LAYER_BYTES: u64 = (POSITIONS * D * 4) as u64;

fn project_cross(
    archive: &Archive,
    io: &mut impl ModelIo,
    name: &str,
    source: &[f32],
) -> Result<FeatureValues, Error> {
    let projection = Linear::load(archive, io, name, D, D)?;
    let mut matrix = FeatureValues::zeros(POSITIONS * D)?;
    projection.project_into(source, POSITIONS, &mut matrix, io.planes())?;
    Ok(matrix)
}

mod storage;

pub struct Audio {
    last: [FeatureValues; 2],
    plan: storage::Plan,
}

/// All inputs are feature-major for one head. A single query needs one
/// score per key. The prompt can share K and V across four queries.
pub(super) fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    planes: &dyn PlaneExecutor,
) -> Result<Vec<f32>, Error> {
    attend_heads(1, q, k, v, planes)
}

fn attend_heads(
    heads: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    planes: &dyn PlaneExecutor,
) -> Result<Vec<f32>, Error> {
    let shape = Shape {
        heads,
        depth: HEAD,
        channels: HEAD,
        queries: q.len() / (heads * HEAD),
        keys: k.len() / (heads * HEAD),
    };
    let mut out = vec![0.; q.len()];
    let mut scratch = vec![0.; shape.scratch_elements(planes).map_err(|_| Error::Shape)?];
    shape
        .run_scheduled(
            [q, k, v],
            &mut out,
            &mut scratch,
            1. / libm::sqrtf(HEAD as f32),
            planes,
            &mut || {},
        )
        .map_err(|_| Error::Shape)?;
    Ok(out)
}

// Two heads fit beside the residual and the joined output on the 8 MiB plan.
// Their K and V buffers together use about 1.5 MiB.
const GROUP: usize = 2 * HEAD;

fn project_group(
    archive: &Archive,
    io: &mut impl ModelIo,
    block: &str,
    first: usize,
    source: &[f32],
    normalized: (&Norm, &[[f32; 2]]),
    mut planes: [&mut [f32]; 3],
) -> Result<(), Error> {
    let group_width = planes[0].len() / POSITIONS;
    let mut load = |name: &str| {
        Linear::load_rows(
            archive,
            io,
            &format!("{block}.attn.{name}"),
            D,
            D,
            first..first + group_width,
        )
    };
    let projections = [load("query")?, load("key")?, load("value")?];
    let (norm, stats) = normalized;
    if group_width == D {
        let packed = norm.pack(source, stats, io)?;
        for (projection, output) in projections.iter().zip(&mut planes) {
            projection.project_into(&packed, POSITIONS, output, io.planes())?;
        }
        return Ok(());
    }
    for (t, (rows, moments)) in source
        .chunks(TRANSFORMER_TILE * D)
        .zip(stats.chunks(TRANSFORMER_TILE))
        .enumerate()
    {
        let count = rows.len() / D;
        let packed = norm.pack(rows, moments, io)?;
        for (projection, output) in projections.iter().zip(&mut planes) {
            let stride = output.len() / GROUP;
            let tile = projection.project_planes(&packed, count, io.planes())?;
            for (src, dst) in tile
                .chunks_exact(count)
                .zip(output.chunks_exact_mut(stride))
            {
                dst[t * TRANSFORMER_TILE..][..count].copy_from_slice(src);
            }
        }
    }
    Ok(())
}

fn encoder_attention(
    archive: &Archive,
    io: &mut impl ModelIo,
    block: &str,
    x: &mut [f32],
) -> Result<(), Error> {
    use crate::head::KEY_STRIDE;
    const { assert!(D.is_multiple_of(GROUP)) }
    io.phase(c"encoder_projections");
    let norm = Norm::load(archive, io, &format!("{block}.attn_ln"))?;
    // If the full attention workspace fits, write the three matrices
    // in final head order with a single normalized input.
    let width = if KEY_STRIDE == POSITIONS
        && io.external_ram_bytes() >= 15 << 20
        && io.largest_external_block() >= POSITIONS * D * 4
    {
        D
    } else {
        GROUP
    };
    let mut joined = FeatureValues::zeros(POSITIONS * D)?;
    {
        let stats = Norm::statistics(x, io);
        let mut keys = FeatureValues::zeros(width * KEY_STRIDE)?;
        let mut values = FeatureValues::zeros(width * POSITIONS)?;
        // Attention overwrites Q in its final position. Recycle K and V for
        // the next pair once both heads have finished.
        for (group, queries) in joined.chunks_exact_mut(width * POSITIONS).enumerate() {
            project_group(
                archive,
                io,
                block,
                group * width,
                x,
                (&norm, &stats),
                [queries, &mut keys, &mut values],
            )?;
            io.phase(c"encoder_attention");
            for ((q, k), v) in queries
                .chunks_exact_mut(HEAD * POSITIONS)
                .zip(keys.chunks_exact(HEAD * KEY_STRIDE))
                .zip(values.chunks_exact(HEAD * POSITIONS))
            {
                crate::head::run(q, k, v, io.planes())?;
            }
            io.phase(c"encoder_projections");
        }
    }
    let out = Linear::load(archive, io, &format!("{block}.attn.out"), D, D)?;
    if width == D {
        return out.add_to(&joined, x, io.planes());
    }
    let mut tile = FeatureValues::zeros(TRANSFORMER_TILE * D)?;
    for (t, residual) in x.chunks_mut(TRANSFORMER_TILE * D).enumerate() {
        let count = residual.len() / D;
        let packed = &mut tile[..residual.len()];
        for (src, dst) in joined
            .chunks_exact(POSITIONS)
            .zip(packed.chunks_exact_mut(count))
        {
            dst.copy_from_slice(&src[t * TRANSFORMER_TILE..][..count]);
        }
        out.add_to(packed, residual, io.planes())?;
    }
    Ok(())
}

pub fn encode(
    archive: &Archive,
    io: &mut impl ModelIo,
    mut x: Vec<f32>,
) -> Result<FeatureValues, Error> {
    let pos = archive.tensor("encoder.positional_embedding", POSITIONS * D)?;
    let mut tile = vec![0.; TRANSFORMER_TILE * D];
    for (t, rows) in x.chunks_mut(TRANSFORMER_TILE * D).enumerate() {
        pos.read(io, t * TRANSFORMER_TILE * D, &mut tile[..rows.len()])?;
        add(rows, &tile[..rows.len()]);
    }
    drop(tile);
    for layer in 0..LAYERS {
        let block = format!("encoder.blocks.{layer}");
        encoder_attention(archive, io, &block, &mut x)?;
        io.phase(c"encoder_mlp");
        mlp(archive, io, &block, &mut x)?;
    }
    io.phase(c"cross_projections");
    // All eight cross-attention projections use the same normalized
    // audio. Write it directly in channel order and release the residual.
    let norm = Norm::load(archive, io, "encoder.ln_post")?;
    let stats = Norm::statistics(&x, io);
    norm.pack(&x, &stats, io)
}

pub fn project_audio(
    archive: &Archive,
    io: &mut impl ModelIo,
    source: FeatureValues,
) -> Result<Audio, Error> {
    let project = |layer: usize, name: &str, io: &mut _| {
        project_cross(
            archive,
            io,
            &format!("decoder.blocks.{layer}.cross_attn.{name}"),
            &source,
        )
    };
    // Earlier decoder layers can spill to files. Keep the final K/V pair
    // once the encoder has released its workspace.
    let mut plan = storage::Plan::default();
    for layer in 0..LAYERS - 1 {
        for (name, file) in [("key", 3), ("value", 4)] {
            let mut matrix = project(layer, name, io)?;
            #[cfg(feature = "verify-audio")]
            let expected = {
                let mut copy = FeatureValues::zeros(matrix.len())?;
                copy.copy_from_slice(&matrix);
                copy
            };
            plan.store(io, file, layer, &mut matrix)?;
            #[cfg(feature = "verify-audio")]
            {
                plan.check(io, file, layer, &expected)?;
                io.phase(c"cross_projections");
            }
        }
    }
    Ok(Audio {
        plan,
        last: [
            project(LAYERS - 1, "key", io)?,
            project(LAYERS - 1, "value", io)?,
        ],
    })
}

/// Store the entire proposal in token order. Read the committed suffix
/// once, before appending this batch. A rejected tail is never included
/// in the read and is overwritten before another query can see it.
fn self_history<'a>(
    io: &mut impl ModelIo,
    prefix: &'a mut [f32],
    layer: usize,
    pos: usize,
    key: &[f32],
    value: &[f32],
    spill: &'a mut Vec<f32>,
) -> Result<&'a [f32], Error> {
    const ROW: usize = 2 * D;
    let capacity = prefix.len() / (ROW * LAYERS);
    let local = &mut prefix[layer * capacity * ROW..][..capacity * ROW];
    let end = pos + key.len() / D;
    let append = |target: &mut [f32]| {
        for ((row, k), v) in target
            .chunks_exact_mut(ROW)
            .zip(key.chunks_exact(D))
            .zip(value.chunks_exact(D))
        {
            row[..D].copy_from_slice(k);
            row[D..].copy_from_slice(v);
        }
    };
    if end <= capacity {
        append(&mut local[pos * ROW..end * ROW]);
        return Ok(&local[..end * ROW]);
    }
    let start = (layer * MAX_STEPS * ROW * 4) as u64;
    spill.resize(end * ROW, 0.);
    let (old, new) = spill.split_at_mut(pos * ROW);
    let resident = old.len().min(local.len());
    old[..resident].copy_from_slice(&local[..resident]);
    if pos > capacity {
        read_floats(io, 5, start, &mut old[resident..])?;
    }
    append(new);
    let cached = local.len() - resident;
    local[resident..].copy_from_slice(&new[..cached]);
    let offset = start + (pos.saturating_sub(capacity) * ROW * 4) as u64;
    write_floats(io, 5, offset, &new[cached..])?;
    Ok(spill)
}

fn cached_self(
    io: &mut impl ModelIo,
    prefix: &mut [f32],
    layer: usize,
    pos: usize,
    [q, key, value]: [&[f32]; 3],
    joined: &mut [f32],
) -> Result<(), Error> {
    let queries = q.len() / D;
    let keys = pos + queries;
    let mut spill = Vec::new();
    let history = self_history(io, prefix, layer, pos, key, value, &mut spill)?;
    let shape = Shape {
        heads: HEADS,
        depth: HEAD,
        channels: HEAD,
        queries,
        keys,
    };
    let mut scores = vec![0.; queries * HEADS * keys];
    shape
        .run_cached(q, history, joined, &mut scores, 0.125, io.planes())
        .map_err(|_| Error::Shape)
}

// Process the preceding plane while reading its successor. The worker
// owns only the previous plane and the score or output rows. The first
// key and the last value have no predecessor or successor respectively.
fn stream_cross(
    io: &mut impl ModelIo,
    layer: usize,
    q: &[f32],
    plan: &storage::Plan,
) -> Result<Vec<f32>, Error> {
    use nomi::attention::{mix_values, query_weights};
    let count = q.len() / D;
    let mut k = FeatureValues::zeros(HEAD * POSITIONS)?;
    let mut v = FeatureValues::zeros(HEAD * POSITIONS)?;
    let mut scores = FeatureValues::zeros(count * POSITIONS)?;
    let mut joined = vec![0.; q.len()];
    // A single row of scratch can pack the probabilities by key, then
    // hold all projected channels. Preserve the single-query path when
    // the scratch does not fit or pointwise convolution uses fused MACs.
    let mut work = if count >= 8 && !conv::POINTWISE_FMA {
        FeatureValues::zeros(POSITIONS.max(HEAD * count)).unwrap_or_default()
    } else {
        FeatureValues::default()
    };
    let key = |h| plan.head(3, layer, h);
    let value = |h| plan.head(4, layer, h);
    key(0).read(io, &mut k)?;
    for h in 0..HEADS {
        let part = h * HEAD..(h + 1) * HEAD;
        let mut status = Ok(());
        value(h).read_while(io, &mut v, key(h), count, &mut || {
            key(h).expand(&mut k);
            if !work.is_empty() {
                let weights = &mut work[..POSITIONS];
                for (i, row) in q.chunks_exact(D).enumerate() {
                    status = query_weights(&row[part.clone()], &k, weights, 0.125);
                    if status.is_err() {
                        return;
                    }
                    for (&p, dst) in weights.iter().zip(scores.chunks_exact_mut(count)) {
                        dst[i] = p;
                    }
                }
                return;
            }
            for (row, weights) in q.chunks_exact(D).zip(scores.chunks_exact_mut(POSITIONS)) {
                if let Err(err) = query_weights(&row[part.clone()], &k, weights, 0.125) {
                    status = Err(err);
                    break;
                }
            }
        })?;
        status.map_err(|_| Error::Shape)?;
        let mut consume = || {
            value(h).expand(&mut v);
            if !work.is_empty() {
                let out = &mut work[..HEAD * count];
                out.fill(0.);
                // The reader owns the other core until this callback returns.
                status = conv::accumulate_pointwise(&scores, &v, out, count, &conv::SerialPlanes);
                for (i, row) in joined.chunks_exact_mut(D).enumerate() {
                    for (dst, channel) in row[part.clone()].iter_mut().zip(out.chunks_exact(count))
                    {
                        *dst = channel[i];
                    }
                }
                return;
            }
            for (weights, row) in scores
                .chunks_exact(POSITIONS)
                .zip(joined.chunks_exact_mut(D))
            {
                if let Err(err) = mix_values(weights, &v, &mut row[part.clone()]) {
                    status = Err(err);
                    break;
                }
            }
        };
        if h + 1 < HEADS {
            key(h + 1).read_while(io, &mut k, value(h), count, &mut consume)?;
        } else {
            consume();
        }
        status.map_err(|_| Error::Shape)?;
    }
    Ok(joined)
}

fn resident_audio(io: &impl ModelIo, layer: usize) -> Option<[&[f32]; 2]> {
    let start = layer * LAYER_BYTES as usize;
    let matrix = |file| {
        let raw = io
            .resident_bytes(file)?
            .get(start..start + LAYER_BYTES as usize)?;
        bytemuck::try_cast_slice(raw).ok()
    };
    Some([matrix(3)?, matrix(4)?])
}

fn cached_cross(
    io: &mut impl ModelIo,
    layer: usize,
    q: &[f32],
    audio: &Audio,
) -> Result<Vec<f32>, Error> {
    let count = q.len() / D;
    let pair = if layer + 1 == LAYERS {
        Some(audio.last.each_ref().map(|x| &x[..]))
    } else {
        resident_audio(io, layer)
    };
    if let Some([k, v]) = pair {
        if count == 1 {
            return attend_heads(HEADS, q, k, v, io.planes());
        }
        let mut query = crate::layers::transpose(q, D);
        if count >= 8 && !conv::POINTWISE_FMA {
            let shape = ProjectedHead {
                queries: count,
                keys: POSITIONS,
                depth: HEAD,
                channels: HEAD,
                q_stride: count,
                k_stride: POSITIONS,
                out_stride: count,
                tile: if cfg!(target_arch = "xtensa") {
                    8
                } else {
                    count
                },
            };
            let words = shape.scratch_elements().map_err(|_| Error::Shape)?;
            if let Ok(mut scratch) = FeatureValues::zeros(words) {
                for ((queries, keys), values) in query
                    .chunks_exact_mut(HEAD * count)
                    .zip(k.chunks_exact(HEAD * POSITIONS))
                    .zip(v.chunks_exact(HEAD * POSITIONS))
                {
                    shape
                        .run_in_place([keys, values], queries, &mut scratch, 0.125, io.planes())
                        .map_err(|_| Error::Shape)?;
                }
                return Ok(crate::layers::transpose(&query, count));
            }
        }
        let out = attend_heads(HEADS, &query, k, v, io.planes())?;
        return Ok(crate::layers::transpose(&out, count));
    }
    stream_cross(io, layer, q, &audio.plan)
}

pub fn decoder_step(
    archive: &Archive,
    io: &mut impl ModelIo,
    mut x: Vec<f32>,
    pos: usize,
    audio: &Audio,
    state: &mut crate::decoder::State,
) -> Result<Vec<f32>, Error> {
    for layer in 0..LAYERS {
        let block = format!("decoder.blocks.{layer}");
        for kind in ["attn", "cross_attn"] {
            let base = format!("{block}.{kind}");
            let mut input = x.clone();
            Norm::load(archive, io, &format!("{base}_ln"))?.apply(&mut input);
            let q = state.linear(archive, io, &format!("{base}.query"), [D, D], &input)?;
            let attended = if kind == "attn" {
                let k = state.linear(archive, io, &format!("{base}.key"), [D, D], &input)?;
                let v = state.linear(archive, io, &format!("{base}.value"), [D, D], &input)?;
                // Q, K and V have consumed the normalized rows.
                cached_self(io, &mut state.history, layer, pos, [&q, &k, &v], &mut input)?;
                input
            } else {
                drop(input);
                cached_cross(io, layer, &q, audio)?
            };
            drop(q);
            let out = state.linear(archive, io, &format!("{base}.out"), [D, D], &attended)?;
            add(&mut x, &out);
        }
        state.mlp(archive, io, &block, &mut x)?;
    }
    Norm::load(archive, io, "decoder.ln")?.apply(&mut x);
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{audio, test_io::Memory};

    #[test]
    fn wide_cross_attention_matches_single_queries_in_ram_and_on_disk() {
        let mut io = Memory {
            files: core::array::from_fn(|_| Vec::new()),
        };
        let mut state = 337u32;
        let mut features = |n| {
            let mut values = FeatureValues::zeros(n).unwrap();
            for v in values.iter_mut() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = ((state >> 8) as f32 - 8_388_608.) / 4_194_304.;
            }
            values
        };
        let audio = Audio {
            last: [features(D * POSITIONS), features(D * POSITIONS)],
            plan: storage::Plan::default(),
        };
        let [k, v] = &audio.last;
        io.files[3] = bytemuck::cast_slice(k).to_vec();
        io.files[4] = bytemuck::cast_slice(v).to_vec();
        let q = features(24 * D);
        let mut expected = Vec::new();
        for row in q.chunks_exact(D) {
            expected.extend(attend_heads(HEADS, row, k, v, io.planes()).unwrap());
        }
        for count in [4, 12, 16, 24] {
            let end = count * D;
            for layer in [0, LAYERS - 1] {
                let actual = cached_cross(&mut io, layer, &q[..end], &audio).unwrap();
                assert_eq!(actual.len(), end);
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{layer} {count} at {i}");
                }
            }
        }
    }

    #[test]
    fn causal_batches_read_only_the_committed_suffix_once() {
        struct Trace {
            data: Memory,
            reads: Vec<(u64, usize)>,
            writes: Vec<(u64, usize)>,
        }
        impl ModelIo for Trace {
            fn len(&mut self, id: u32) -> Result<u64, Error> {
                self.data.len(id)
            }
            fn read(&mut self, id: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
                assert_eq!(id, 5);
                self.reads.push((offset, out.len()));
                self.data.read(id, offset, out)
            }
            fn write(&mut self, id: u32, offset: u64, src: &[u8]) -> Result<(), Error> {
                assert_eq!(id, 5);
                self.writes.push((offset, src.len()));
                self.data.write(id, offset, src)
            }
        }
        let memory = || Memory {
            files: core::array::from_fn(|_| Vec::new()),
        };
        const ROW: usize = 2 * D * 4;
        for cap in [0, 5, 32] {
            let mut seq = memory();
            let mut batched = Trace {
                data: memory(),
                reads: Vec::new(),
                writes: Vec::new(),
            };
            let mut prefix = vec![0.; LAYERS * cap * 2 * D];
            // A proposal at position 3 is rejected after two rows. Replace
            // its tail with new rows across the RAM / file boundary.
            for (pos, count, salt) in [(0, 3, 1), (3, 4, 2), (5, 3, 3), (8, 4, 4)] {
                let generate = |delta| -> Vec<f32> {
                    (0..count * D)
                        .map(|i| ((delta + salt * 13 + 113 * i) % 397) as f32 / 127. - 1.)
                        .collect()
                };
                let (q, k, v) = (generate(11usize), generate(7), generate(22));
                let mut expected = vec![0.; q.len()];
                let mut got = vec![f32::NAN; q.len()];
                for i in 0..count {
                    let row = i * D..(i + 1) * D;
                    cached_self(
                        &mut seq,
                        &mut [],
                        0,
                        pos + i,
                        [&q[row.clone()], &k[row.clone()], &v[row.clone()]],
                        &mut expected[row],
                    )
                    .unwrap();
                }
                batched.reads.clear();
                batched.writes.clear();
                cached_self(&mut batched, &mut prefix, 0, pos, [&q, &k, &v], &mut got).unwrap();
                assert!(
                    expected
                        .iter()
                        .zip(&got)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                if pos > cap {
                    assert_eq!(batched.reads, [(0, (pos - cap) * ROW)]);
                } else {
                    assert!(batched.reads.is_empty());
                }
                if pos + count > cap {
                    assert_eq!(
                        batched.writes,
                        [(
                            (pos.saturating_sub(cap) * ROW) as u64,
                            (pos + count - pos.max(cap)) * ROW
                        )]
                    );
                } else {
                    assert!(batched.writes.is_empty());
                }
            }
        }
    }

    #[test]
    fn self_attention_history_crosses_memory_boundary_without_reordering() {
        use alloc::vec::Vec;
        fn memory() -> Memory {
            Memory {
                files: core::array::from_fn(|_| Vec::new()),
            }
        }
        let mut disk = memory();
        let mut hybrid = memory();
        let mut local = vec![0.; 2 * D * LAYERS * 5];
        for pos in 0..11 {
            for layer in 0..LAYERS {
                let latest = |factor: usize| -> Vec<f32> {
                    (0..D)
                        .map(|c| ((c * factor + 31 * pos + 13 * layer) % 983) as f32 / 267. - 1.39)
                        .collect()
                };
                let (q, k, v) = (latest(9), latest(31), latest(71));
                let mut reference = vec![0.; D];
                let mut actual = vec![f32::NAN; D];
                let inputs = [&q[..], &k[..], &v[..]];
                cached_self(&mut disk, &mut [], layer, pos, inputs, &mut reference).unwrap();
                cached_self(&mut hybrid, &mut local, layer, pos, inputs, &mut actual).unwrap();
                assert!(
                    reference
                        .iter()
                        .zip(&actual)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
                let start = layer * MAX_STEPS * D * 2 * 4;
                let length = (pos + 1) * 2 * D * 4;
                let dense = &disk.files[5][start..][..length];
                let prefix = bytemuck::cast_slice::<_, u8>(
                    &local[layer * 5 * 2 * D..][..(pos + 1).min(5) * 2 * D],
                );
                assert_eq!(prefix, &dense[..prefix.len()]);
                if pos < 5 {
                    assert!(hybrid.files[5].is_empty());
                } else {
                    assert_eq!(
                        &hybrid.files[5][start..][..length - prefix.len()],
                        &dense[prefix.len()..]
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires NOMI_WHISPER_MODEL and its companion input.bin"]
    fn paired_encoder_heads_match_full_projections_without_scratch_files() {
        let mut io = Memory::trained(true);
        let archive = Archive::open(&mut io).unwrap();
        let block = "encoder.blocks.0";
        let mut x = audio::frontend(&archive, &mut io).unwrap();
        let positions = archive
            .floats(&mut io, "encoder.positional_embedding", POSITIONS * D)
            .unwrap();
        add(&mut x, &positions);
        let mut normalized = x.clone();
        Norm::load(&archive, &mut io, &format!("{block}.attn_ln"))
            .unwrap()
            .apply(&mut normalized);
        let mut project = |name: &str| {
            Linear::load(&archive, &mut io, &format!("{block}.attn.{name}"), D, D)
                .unwrap()
                .run_planes(&normalized, io.planes())
                .unwrap()
        };
        let (queries, keys, values) = (project("query"), project("key"), project("value"));
        let mut expected = x.clone();
        let mut joined = vec![0.; POSITIONS * D];
        for h in 0..HEADS {
            let head = h * HEAD * POSITIONS..(h + 1) * HEAD * POSITIONS;
            let result = attend(
                &queries[head.clone()],
                &keys[head.clone()],
                &values[head],
                io.planes(),
            )
            .unwrap();
            for (c, plane) in result.chunks_exact(POSITIONS).enumerate() {
                for (row, &v) in joined.chunks_exact_mut(D).zip(plane) {
                    row[h * HEAD + c] = v;
                }
            }
        }
        let out = Linear::load(&archive, &mut io, &format!("{block}.attn.out"), D, D).unwrap();
        add(&mut expected, &out.run(&joined, io.planes()).unwrap());
        for file in &mut io.files[3..] {
            file.clear();
        }
        encoder_attention(&archive, &mut io, block, &mut x).unwrap();
        assert!(io.files[3..].iter().all(Vec::is_empty));
        assert!(
            x.iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
