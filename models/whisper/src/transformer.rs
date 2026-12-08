use alloc::{format, vec, vec::Vec};
use nomi::{attention::Shape, conv::PlaneExecutor};
use nomi_model_io::{Error, ModelIo};

use crate::{
    D, HEAD, HEADS, LAYERS, MAX_STEPS, POSITIONS, TILE,
    archive::{Archive, read_floats, write_floats},
    layers::{Linear, Norm, add, mlp, transpose},
};

const HEAD_FLOATS: usize = POSITIONS * HEAD;
const LAYER_BYTES: u64 = (POSITIONS * D * 4) as u64;

fn project_heads(
    archive: &Archive,
    io: &mut impl ModelIo,
    name: &str,
    source: &[f32],
    norm: Option<&Norm>,
    file: u32,
    base: u64,
) -> Result<(), Error> {
    let projection = Linear::load(archive, io, name, D, D)?;
    for (t, rows) in source.chunks(TILE * D).enumerate() {
        let mut input = rows.to_vec();
        if let Some(norm) = norm {
            norm.apply(&mut input);
        }
        let projected = projection.run(&input, io.planes())?;
        let mut packed = vec![0.; rows.len() / HEADS];
        for h in 0..HEADS {
            for (out, row) in packed.chunks_exact_mut(HEAD).zip(projected.chunks_exact(D)) {
                out.copy_from_slice(&row[h * HEAD..][..HEAD]);
            }
            let first = h * HEAD_FLOATS + t * TILE * HEAD;
            write_floats(io, file, base + (first * 4) as u64, &packed)?;
        }
    }
    Ok(())
}

fn read_head(io: &mut impl ModelIo, file: u32, offset: u64) -> Result<Vec<f32>, Error> {
    let mut head = vec![0.; HEAD_FLOATS];
    read_floats(io, file, offset, &mut head)?;
    Ok(transpose(&head, HEAD))
}

/// All inputs are feature-major for one head. Nomi tiles four queries at a
/// time, so scratch grows linearly with the number of keys.
fn attend(q: &[f32], k: &[f32], v: &[f32], planes: &dyn PlaneExecutor) -> Result<Vec<f32>, Error> {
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
    let norm = Norm::load(archive, io, &format!("{block}.attn_ln"))?;
    for (name, file) in [("query", 3), ("key", 4), ("value", 5)] {
        project_heads(
            archive,
            io,
            &format!("{block}.attn.{name}"),
            x,
            Some(&norm),
            file,
            0,
        )?;
    }
    let mut all = vec![0.; POSITIONS * D];
    for h in 0..HEADS {
        let offset = (h * HEAD_FLOATS * 4) as u64;
        let q = read_head(io, 3, offset)?;
        let k = read_head(io, 4, offset)?;
        let v = read_head(io, 5, offset)?;
        let result = attend(&q, &k, &v, io.planes())?;
        for (channel, plane) in result.chunks_exact(POSITIONS).enumerate() {
            for (row, &val) in all.chunks_exact_mut(D).zip(plane) {
                row[h * HEAD + channel] = val;
            }
        }
    }
    let out = Linear::load(archive, io, &format!("{block}.attn.out"), D, D)?;
    for (row, residual) in all.chunks(TILE * D).zip(x.chunks_mut(TILE * D)) {
        add(residual, &out.run(row, io.planes())?);
    }
    Ok(())
}

pub fn encode(archive: &Archive, io: &mut impl ModelIo, mut x: Vec<f32>) -> Result<(), Error> {
    let pos = archive.tensor("encoder.positional_embedding", POSITIONS * D)?;
    let mut tile = vec![0.; TILE * D];
    for (t, rows) in x.chunks_mut(TILE * D).enumerate() {
        pos.read(io, t * TILE * D, &mut tile[..rows.len()])?;
        add(rows, &tile[..rows.len()]);
    }
    drop(tile);
    for layer in 0..LAYERS {
        let block = format!("encoder.blocks.{layer}");
        encoder_attention(archive, io, &block, &mut x)?;
        mlp(archive, io, &block, &mut x)?;
    }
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
                file,
                layer as u64 * LAYER_BYTES,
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
) -> Result<Vec<f32>, Error> {
    let count = pos + 1;
    let mut joined = vec![0.; D];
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
    Ok(joined)
}

fn cached_cross(io: &mut impl ModelIo, layer: usize, q: &[f32]) -> Result<Vec<f32>, Error> {
    let mut joined = vec![0.; D];
    for h in 0..HEADS {
        let start = layer as u64 * LAYER_BYTES + (h * HEAD_FLOATS * 4) as u64;
        let k = read_head(io, 3, start)?;
        let v = read_head(io, 4, start)?;
        let part = h * HEAD..(h + 1) * HEAD;
        let result = attend(&q[part.clone()], &k, &v, io.planes())?;
        joined[part].copy_from_slice(&result);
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
                cached_self(io, layer, pos, &q, &k, &v)?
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
