use alloc::{format, vec, vec::Vec};
use nomi::{attention::Shape, conv::PlaneExecutor};
use nomi_model_io::{Error, FeatureValues, ModelIo};

use crate::{
    D, HEAD, HEADS, LAYERS, MAX_STEPS, POSITIONS, TRANSFORMER_TILE,
    archive::{Archive, read_floats, write_floats},
    layers::{Linear, Norm, add, mlp, transpose},
};

const LAYER_BYTES: u64 = (POSITIONS * D * 4) as u64;

fn project_cross(
    archive: &Archive,
    io: &mut impl ModelIo,
    name: &str,
    source: &[f32],
) -> Result<Vec<f32>, Error> {
    let projection = Linear::load(archive, io, name, D, D)?;
    // Cross-attention reuses the same audio at every decode step.
    let mut matrix = vec![0.; POSITIONS * D];
    for (t, rows) in source.chunks(TRANSFORMER_TILE * D).enumerate() {
        let projected = projection.run_planes(rows, io.planes())?;
        let count = rows.len() / D;
        for (src, dst) in projected
            .chunks_exact(count)
            .zip(matrix.chunks_exact_mut(POSITIONS))
        {
            dst[t * TRANSFORMER_TILE..][..count].copy_from_slice(src);
        }
    }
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

/// All inputs are feature-major for one head. Nomi tiles four queries at a
/// time, so scratch grows linearly with the number of keys.
pub(super) fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    planes: &dyn PlaneExecutor,
) -> Result<Vec<f32>, Error> {
    let shape = Shape {
        heads: 1,
        depth: HEAD,
        channels: HEAD,
        queries: q.len() / HEAD,
        keys: k.len() / HEAD,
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
    let mut load = |name: &str| {
        Linear::load_rows(
            archive,
            io,
            &format!("{block}.attn.{name}"),
            D,
            D,
            first..first + GROUP,
        )
    };
    let projections = [load("query")?, load("key")?, load("value")?];
    let (norm, stats) = normalized;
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
    let mut joined = FeatureValues::zeros(POSITIONS * D)?;
    {
        let stats = Norm::statistics(x, io);
        let mut keys = FeatureValues::zeros(GROUP * KEY_STRIDE)?;
        let mut values = FeatureValues::zeros(GROUP * POSITIONS)?;
        // Attention overwrites Q in its final position. Recycle K and V for
        // the next pair once both heads have finished.
        for (group, queries) in joined.chunks_exact_mut(GROUP * POSITIONS).enumerate() {
            project_group(
                archive,
                io,
                block,
                group * GROUP,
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
) -> Result<[Vec<f32>; 2], Error> {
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
    Norm::load(archive, io, "encoder.ln_post")?.apply(&mut x);
    // Earlier decoder layers are streamed. Keep the final pair once the
    // encoder has released its workspace. No decoder step needs another
    // copy of those 4,608,000 bytes.
    let project = |layer: usize, name: &str, io: &mut _| {
        project_cross(
            archive,
            io,
            &format!("decoder.blocks.{layer}.cross_attn.{name}"),
            &x,
        )
    };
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

fn cached_self(
    io: &mut impl ModelIo,
    layer: usize,
    pos: usize,
    q: &[f32],
    key: &[f32],
    value: &[f32],
    joined: &mut [f32],
) -> Result<(), Error> {
    let count = pos + 1;
    for h in 0..HEADS {
        let part = h * HEAD..(h + 1) * HEAD;
        let mut load = |which: usize, latest: &[f32]| -> Result<Vec<f32>, Error> {
            let start = (((layer * 2 + which) * HEADS + h) * MAX_STEPS * HEAD * 4) as u64;
            write_floats(
                io,
                5,
                start + (pos * HEAD * 4) as u64,
                &latest[part.clone()],
            )?;
            let mut history = vec![0.; count * HEAD];
            read_floats(io, 5, start, &mut history)?;
            Ok(transpose(&history, HEAD))
        };
        let k = load(0, key)?;
        let v = load(1, value)?;
        let attention = attend(&q[part.clone()], &k, &v, io.planes())?;
        joined[part].copy_from_slice(&attention);
    }
    Ok(())
}

fn cached_cross(
    io: &mut impl ModelIo,
    layer: usize,
    q: &[f32],
    last: &[Vec<f32>; 2],
) -> Result<Vec<f32>, Error> {
    let count = q.len() / D;
    let mut joined = vec![0.; q.len()];
    for h in 0..HEADS {
        let start = layer as u64 * LAYER_BYTES;
        let raw;
        let [k, v] = if layer + 1 == LAYERS {
            last.each_ref()
                .map(|values| &values[h * HEAD * POSITIONS..][..HEAD * POSITIONS])
        } else {
            raw = [
                read_head(io, 3, start, h, POSITIONS)?,
                read_head(io, 4, start, h, POSITIONS)?,
            ];
            raw.each_ref().map(|values| &values[..])
        };
        let part = h * HEAD..(h + 1) * HEAD;
        if count == 1 {
            let result = attend(&q[part.clone()], k, v, io.planes())?;
            joined[part].copy_from_slice(&result);
        } else {
            // The known prompt queries all attend to exactly the same audio.
            // Channel-major packing lets each head read its K/V only once.
            let mut queries = vec![0.; count * HEAD];
            for (t, row) in q.chunks_exact(D).enumerate() {
                for (d, &val) in row[part.clone()].iter().enumerate() {
                    queries[d * count + t] = val;
                }
            }
            let result = attend(&queries, k, v, io.planes())?;
            for (t, row) in joined.chunks_exact_mut(D).enumerate() {
                for (d, val) in row[part.clone()].iter_mut().enumerate() {
                    *val = result[d * count + t];
                }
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
    last: &[Vec<f32>; 2],
) -> Result<Vec<f32>, Error> {
    for layer in 0..LAYERS {
        let block = format!("decoder.blocks.{layer}");
        for kind in ["attn", "cross_attn"] {
            let base = format!("{block}.{kind}");
            let mut input = x.clone();
            Norm::load(archive, io, &format!("{base}_ln"))?.apply(&mut input);
            let q = Linear::load(archive, io, &format!("{base}.query"), D, D)?
                .run(&input, io.planes())?;
            let attended = if kind == "attn" {
                let k = Linear::load(archive, io, &format!("{base}.key"), D, D)?
                    .run(&input, io.planes())?;
                let v = Linear::load(archive, io, &format!("{base}.value"), D, D)?
                    .run(&input, io.planes())?;
                let mut joined = vec![0.; q.len()];
                for (t, (((query, key), value), output)) in q
                    .chunks_exact(D)
                    .zip(k.chunks_exact(D))
                    .zip(v.chunks_exact(D))
                    .zip(joined.chunks_exact_mut(D))
                    .enumerate()
                {
                    cached_self(io, layer, pos + t, query, key, value, output)?;
                }
                joined
            } else {
                cached_cross(io, layer, &q, last)?
            };
            let out = Linear::load(archive, io, &format!("{base}.out"), D, D)?
                .run(&attended, io.planes())?;
            add(&mut x, &out);
        }
        mlp(archive, io, &block, &mut x)?;
    }
    Norm::load(archive, io, "decoder.ln")?.apply(&mut x);
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{audio, test_io::Memory};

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
