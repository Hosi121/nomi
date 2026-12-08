use alloc::{format, vec, vec::Vec};
use nomi::{attention::Shape, conv::PlaneExecutor};
use nomi_model_io::{Error, FeatureValues, ModelIo};

use crate::{
    D, HEAD, HEADS, LAYERS, MAX_STEPS, POSITIONS, TRANSFORMER_TILE,
    archive::{Archive, read_floats, write_floats},
    layers::{Linear, Norm, add, mlp, transpose},
};

const LAYER_BYTES: u64 = (POSITIONS * D * 4) as u64;

fn project_heads(
    archive: &Archive,
    io: &mut impl ModelIo,
    name: &str,
    source: &[f32],
    norm: Option<&Norm>,
    (file, base): (u32, u64),
    stride: usize,
) -> Result<(), Error> {
    let projection = Linear::load(archive, io, name, D, D)?;
    // Each feature becomes one contiguous plane on the card. The decoder
    // can reread a head directly in the layout used by attention. This single
    // projection buffer is released before encoder attention or the MLP.
    let mut matrix = vec![0.; stride * D];
    for (t, rows) in source.chunks(TRANSFORMER_TILE * D).enumerate() {
        let mut normalized;
        let input = if let Some(norm) = norm {
            normalized = rows.to_vec();
            norm.apply(&mut normalized);
            &normalized[..]
        } else {
            rows
        };
        let projected = projection.run_planes(input, io.planes())?;
        let count = rows.len() / D;
        for (src, dst) in projected
            .chunks_exact(count)
            .zip(matrix.chunks_exact_mut(stride))
        {
            dst[t * TRANSFORMER_TILE..][..count].copy_from_slice(src);
        }
    }
    write_floats(io, file, base, &matrix)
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

fn encoder_attention(
    archive: &Archive,
    io: &mut impl ModelIo,
    block: &str,
    x: &mut [f32],
) -> Result<(), Error> {
    io.phase(c"encoder_projections");
    let norm = Norm::load(archive, io, &format!("{block}.attn_ln"))?;
    for (name, file, stride) in [
        ("query", 3, POSITIONS),
        ("key", 4, crate::head::KEY_STRIDE),
        ("value", 5, POSITIONS),
    ] {
        project_heads(
            archive,
            io,
            &format!("{block}.attn.{name}"),
            x,
            Some(&norm),
            (file, 0),
            stride,
        )?;
    }
    io.phase(c"encoder_attention");
    let mut all = vec![0.; POSITIONS * D];
    for h in 0..HEADS {
        let q = read_head(io, 3, 0, h, POSITIONS)?;
        let k = read_head(io, 4, 0, h, crate::head::KEY_STRIDE)?;
        let v = read_head(io, 5, 0, h, POSITIONS)?;
        let result = crate::head::run(&q, &k, &v, io.planes())?;
        for (channel, plane) in result.chunks_exact(POSITIONS).enumerate() {
            for (row, &val) in all.chunks_exact_mut(D).zip(plane) {
                row[h * HEAD + channel] = val;
            }
        }
    }
    io.phase(c"encoder_projections");
    let out = Linear::load(archive, io, &format!("{block}.attn.out"), D, D)?;
    for (row, residual) in all
        .chunks(TRANSFORMER_TILE * D)
        .zip(x.chunks_mut(TRANSFORMER_TILE * D))
    {
        add(residual, &out.run(row, io.planes())?);
    }
    Ok(())
}

pub fn encode(archive: &Archive, io: &mut impl ModelIo, mut x: Vec<f32>) -> Result<(), Error> {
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
    // The encoder Q/K/V files are no longer live. Reuse two of them for
    // decoder cross-attention caches, including all 1500 audio positions.
    for layer in 0..LAYERS {
        for (name, file) in [("key", 3), ("value", 4)] {
            project_heads(
                archive,
                io,
                &format!("decoder.blocks.{layer}.cross_attn.{name}"),
                &x,
                None,
                (file, layer as u64 * LAYER_BYTES),
                POSITIONS,
            )?;
        }
    }
    Ok(())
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

fn cached_cross(io: &mut impl ModelIo, layer: usize, q: &[f32]) -> Result<Vec<f32>, Error> {
    let count = q.len() / D;
    let mut joined = vec![0.; q.len()];
    for h in 0..HEADS {
        let start = layer as u64 * LAYER_BYTES;
        let k = read_head(io, 3, start, h, POSITIONS)?;
        let v = read_head(io, 4, start, h, POSITIONS)?;
        let part = h * HEAD..(h + 1) * HEAD;
        if count == 1 {
            let result = attend(&q[part.clone()], &k, &v, io.planes())?;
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
            let result = attend(&queries, &k, &v, io.planes())?;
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
                cached_cross(io, layer, &q)?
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
