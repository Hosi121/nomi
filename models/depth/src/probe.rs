//! Replay the first trained encoder head on the supplied RGB input.
//! Hosts produce an independent compact reference. ESP compares every
//! candidate byte for byte and returns the same tensor to the verifier.
use super::{Error, FeatureValues, Model, ModelIo, PATCH_KERNEL, Result, header, input};

const D: usize = 64;

pub fn run(io: &mut impl ModelIo) -> Result<()> {
    let (pos, _) = header(io)?;
    let end = io.len(0)?;
    let (image, _, _) = input(io)?;
    let n = (image.image.height / PATCH_KERNEL) * (image.image.width / PATCH_KERNEL) + 1;
    if n < 128 {
        return Err(Error::Shape);
    }
    io.phase(c"qkv");
    let buffers = Model { io, pos, end }.first_head(image, n)?;
    let qkv = buffers.each_ref().map(|buf| &buf[..D * n]);
    let mut output = FeatureValues::zeros(D * n)?;
    #[cfg(not(target_os = "none"))]
    {
        let head = nomi::attention::Shape {
            heads: 1,
            depth: D,
            channels: D,
            queries: n,
            keys: n,
        };
        io.phase(c"reference");
        head.run(
            qkv,
            &mut output,
            &mut FeatureValues::zeros(n * nomi::attention::QUERY_TILE)?,
            0.125,
            || {},
        )
        .map_err(|_| Error::Shape)?;
    }
    #[cfg(target_os = "none")]
    measure(io, n, qkv, &mut output)?;
    io.phase(c"output");
    io.write(2, 0, bytemuck::cast_slice(&output))
}

#[cfg(target_os = "none")]
fn measure(
    io: &mut impl ModelIo,
    n: usize,
    [q, k, v]: [&[f32]; 3],
    reference: &mut [f32],
) -> Result<()> {
    use nomi::attention::{
        AttentionPlan, ProjectedHead,
        ScoreOrder::{KeyMajor, QueryMajor},
    };
    let (strip, cases) = if cfg!(target_arch = "xtensa") {
        (
            8,
            [
                (c"query16", QueryMajor, 16),
                (c"key16", KeyMajor, 16),
                (c"query32", QueryMajor, 32),
                (c"key32", KeyMajor, 32),
                (c"query48", QueryMajor, 48),
                (c"key48", KeyMajor, 48),
                (c"query64", QueryMajor, 64),
                (c"key64", KeyMajor, 64),
            ],
        )
    } else {
        (
            6,
            [
                (c"query24", QueryMajor, 24),
                (c"key24", KeyMajor, 24),
                (c"query48", QueryMajor, 48),
                (c"key48", KeyMajor, 48),
                (c"query72", QueryMajor, 72),
                (c"key72", KeyMajor, 72),
                (c"query96", QueryMajor, 96),
                (c"key96", KeyMajor, 96),
            ],
        )
    };
    io.phase(c"setup");
    let stride = n.next_multiple_of(strip);
    let mut keys = FeatureValues::zeros(D * stride)?;
    let mut queries = FeatureValues::zeros(D * stride)?;
    let pad = |src: &[f32], dst: &mut [f32]| {
        for (row, values) in dst.chunks_exact_mut(stride).zip(src.chunks_exact(n)) {
            row[..n].copy_from_slice(values);
        }
    };
    pad(k, &mut keys);
    for (case, (name, order, tile)) in cases.into_iter().enumerate() {
        let plan = AttentionPlan {
            head: ProjectedHead {
                queries: n,
                keys: n,
                depth: D,
                channels: D,
                tile,
                q_stride: stride,
                k_stride: stride,
                out_stride: stride,
            },
            order,
        };
        pad(q, &mut queries);
        let mut scratch = FeatureValues::zeros(plan.scratch_elements().map_err(|_| Error::Shape)?)?;
        io.phase(name);
        plan.run_in_place([&keys, v], &mut queries, &mut scratch, 0.125, io.planes())
            .map_err(|_| Error::Shape)?;
        io.phase(c"check");
        for (row, expected) in queries
            .chunks_exact(stride)
            .zip(reference.chunks_exact_mut(n))
        {
            if case == 0 {
                expected.copy_from_slice(&row[..n]);
            } else if bytemuck::cast_slice::<_, u8>(expected)
                != bytemuck::cast_slice::<_, u8>(&row[..n])
            {
                return Err(Error::Format);
            }
        }
        io.phase(c"setup");
    }
    Ok(())
}
