use alloc::{format, vec, vec::Vec};
use nomi::{attention::Shape, conv::PlaneExecutor};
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

fn read_head(
    io: &mut impl ModelIo,
    file: u32,
    base: u64,
    head: usize,
    stride: usize,
) -> Result<FeatureValues, Error> {
    let offset = base + (head * HEAD * stride * 4) as u64;
    let mut values = FeatureValues::zeros(HEAD * stride)?;
    read_floats(io, file, offset, &mut values)?;
    Ok(values)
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
) -> Result<[FeatureValues; 2], Error> {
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
    for layer in 0..LAYERS - 1 {
        for (name, file) in [("key", 3), ("value", 4)] {
            let matrix = project(layer, name, io)?;
            write_floats(io, file, layer as u64 * LAYER_BYTES, &matrix)?;
        }
    }
    Ok([
        project(LAYERS - 1, "key", io)?,
        project(LAYERS - 1, "value", io)?,
    ])
}

/// Keep each layer's keys and values together in token order. A layer
/// writes two complete rows per step. Only the uncached suffix goes to file 5.
fn self_history<'a>(
    io: &mut impl ModelIo,
    prefix: &'a mut [f32],
    layer: usize,
    pos: usize,
    key: &[f32],
    value: &[f32],
    extra: &'a mut Vec<f32>,
) -> Result<&'a [f32], Error> {
    const ROW: usize = 2 * D;
    let capacity = prefix.len() / (ROW * LAYERS);
    let local = &mut prefix[layer * capacity * ROW..][..capacity * ROW];
    let count = pos + 1;
    if count <= capacity {
        local[pos * ROW..][..D].copy_from_slice(key);
        local[pos * ROW + D..][..D].copy_from_slice(value);
        return Ok(&local[..count * ROW]);
    }
    let start = (layer * MAX_STEPS * ROW * 4) as u64;
    let offset = start + ((pos - capacity) * ROW * 4) as u64;
    extra.resize(count * ROW, 0.);
    extra[..local.len()].copy_from_slice(local);
    let (old, row) = extra.split_at_mut(pos * ROW);
    row[..D].copy_from_slice(key);
    row[D..].copy_from_slice(value);
    write_floats(io, 5, offset, row)?;
    if pos > capacity {
        read_floats(io, 5, start, &mut old[local.len()..])?;
    }
    Ok(extra)
}

fn cached_self(
    io: &mut impl ModelIo,
    prefix: &mut [f32],
    layer: usize,
    pos: usize,
    [q, key, value]: [&[f32]; 3],
    joined: &mut [f32],
) -> Result<(), Error> {
    let count = pos + 1;
    let mut spill = Vec::new();
    let history = self_history(io, prefix, layer, pos, key, value, &mut spill)?;
    let mut k = vec![0.; HEAD * count];
    let mut v = vec![0.; HEAD * count];
    for h in 0..HEADS {
        let part = h * HEAD..(h + 1) * HEAD;
        for (t, row) in history.chunks_exact(2 * D).enumerate() {
            for c in 0..HEAD {
                k[c * count + t] = row[part.start + c];
                v[c * count + t] = row[D + part.start + c];
            }
        }
        let attention = attend(&q[part.clone()], &k, &v, io.planes())?;
        joined[part].copy_from_slice(&attention);
    }
    Ok(())
}

// Stream the two input planes independently. Only the caller accesses
// files. The worker always finishes the previous projection before its
// source is overwritten, so two head buffers serve the entire layer.
fn stream_cross(io: &mut impl ModelIo, layer: usize, q: &[f32]) -> Result<Vec<f32>, Error> {
    use nomi::attention::{mix_values, query_weights};
    const ELEMENTS: usize = HEAD * POSITIONS;
    let start = layer as u64 * LAYER_BYTES;
    let mut k = FeatureValues::zeros(ELEMENTS)?;
    let mut v = FeatureValues::zeros(ELEMENTS)?;
    let mut scores = FeatureValues::zeros(POSITIONS)?;
    let mut joined = vec![0.; D];
    read_floats(io, 3, start, &mut k)?;
    for (h, (query, dst)) in q
        .chunks_exact(HEAD)
        .zip(joined.chunks_exact_mut(HEAD))
        .enumerate()
    {
        let offset = start + (h * ELEMENTS * 4) as u64;
        let mut status = Ok(());
        // Both reductions consume one head. Stage only the prefix that
        // can be transferred while the worker is computing that reduction.
        const HEAD_PREFIX: usize = 32 * 1024;
        io.read_staged_while(
            4,
            offset,
            bytemuck::cast_slice_mut(&mut v),
            HEAD_PREFIX,
            &mut || {
                status = query_weights(query, &k, &mut scores, 0.125);
            },
        )?;
        status.map_err(|_| Error::Shape)?;
        if h + 1 < HEADS {
            io.read_staged_while(
                3,
                offset + (ELEMENTS * 4) as u64,
                bytemuck::cast_slice_mut(&mut k),
                HEAD_PREFIX,
                &mut || {
                    status = mix_values(&scores, &v, dst);
                },
            )?;
        } else {
            status = mix_values(&scores, &v, dst);
        }
        status.map_err(|_| Error::Shape)?;
    }
    Ok(joined)
}

// Keep the PSRAM file borrowed through the projection. A buffered file
// or byte slice without FP32 alignment instead takes the ordinary read path.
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
    last: &[FeatureValues; 2],
) -> Result<Vec<f32>, Error> {
    let count = q.len() / D;
    let pair = if layer + 1 == LAYERS {
        Some(last.each_ref().map(|x| &x[..]))
    } else {
        resident_audio(io, layer)
    };
    if let Some([k, v]) = pair {
        if count == 1 {
            return attend_heads(HEADS, q, k, v, io.planes());
        }
        let query = crate::layers::transpose(q, D);
        let out = attend_heads(HEADS, &query, k, v, io.planes())?;
        return Ok(crate::layers::transpose(&out, count));
    }
    if count == 1 {
        return stream_cross(io, layer, q);
    }
    let mut joined = vec![0.; q.len()];
    let start = layer as u64 * LAYER_BYTES;
    for h in 0..HEADS {
        let k = read_head(io, 3, start, h, POSITIONS)?;
        let v = read_head(io, 4, start, h, POSITIONS)?;
        let part = h * HEAD..(h + 1) * HEAD;
        // The known prompt queries all attend to exactly the same audio.
        // Channel-major packing lets each head read its K/V only once.
        let mut queries = vec![0.; count * HEAD];
        for (t, row) in q.chunks_exact(D).enumerate() {
            for (d, &val) in row[part.clone()].iter().enumerate() {
                queries[d * count + t] = val;
            }
        }
        let result = attend(&queries, &k, &v, io.planes())?;
        for (t, row) in joined.chunks_exact_mut(D).enumerate() {
            for (d, val) in row[part.clone()].iter_mut().enumerate() {
                *val = result[d * count + t];
            }
        }
    }
    Ok(joined)
}

pub fn decoder_step(
    archive: &Archive,
    io: &mut impl ModelIo,
    mut x: Vec<f32>,
    pos: usize,
    last: &[FeatureValues; 2],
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
                let mut joined = vec![0.; q.len()];
                for (t, (((query, key), value), output)) in q
                    .chunks_exact(D)
                    .zip(k.chunks_exact(D))
                    .zip(v.chunks_exact(D))
                    .zip(joined.chunks_exact_mut(D))
                    .enumerate()
                {
                    cached_self(
                        io,
                        &mut state.history,
                        layer,
                        pos + t,
                        [query, key, value],
                        output,
                    )?;
                }
                joined
            } else {
                cached_cross(io, layer, &q, last)?
            };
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
