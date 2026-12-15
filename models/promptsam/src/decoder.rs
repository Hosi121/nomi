use super::{
    Error, ModelIo, Result, Vec, filled,
    layers::{Features, Model, attend},
    masks::{Masks, mask_logits, shuffle_phases},
    try_map,
};

#[derive(Clone, Copy)]
/// Prompt coordinate in the original RGB image. Labels follow EfficientSAM's
/// convention: 1 foreground, 0 untyped position, 2/3 the opposing box corners.
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub label: i32,
}
pub const PAD: Point = Point {
    x: -1.,
    y: -1.,
    label: -1,
};

// The first layer projects the same image on every click. Save the
// projection only after its full filter read and computation succeed.
// A hit advances the stream to the recorded end of this exact operator.
struct Frozen {
    values: Features,
    ready: Option<(u64, u64)>,
}
impl Frozen {
    fn new(n: usize) -> Result<Self> {
        Ok(Self {
            values: Features::zeros(128, n)?,
            ready: None,
        })
    }
    fn run(
        &mut self,
        model: &mut Model<'_, impl ModelIo>,
        image: &Features,
        dense: Option<&Features>,
    ) -> Result<()> {
        let start = model.position;
        if let Some((at, end)) = self.ready {
            if start != at {
                return Err(Error::Format);
            }
            model.position = end;
        } else {
            let temp;
            let input = if let Some(dense) = dense {
                temp = image.plus(dense)?;
                &temp
            } else {
                image
            };
            model.conv_into(input, None, true, &mut self.values)?;
            self.ready = Some((start, model.position));
        }
        Ok(())
    }
    fn slice(&self) -> &[Features] {
        core::slice::from_ref(&self.values)
    }
}

pub(super) struct ImageProjections {
    key: Frozen,
    value: Frozen,
    query: Frozen,
}

pub struct Prompts {
    gaussian: Vec<f32>,
    labels: Vec<f32>,
    output_tokens: Vec<f32>,
    dense: Features,
    pub(super) reused: Option<ImageProjections>,
    grid: usize,
}

// The two halves are sine and cosine of the same bank of 128 Gaussian features.
fn position(x: f32, y: f32, gaussian: &[f32], output: &mut Features, token: usize) {
    let (x, y) = (2. * x - 1., 2. * y - 1.);
    for i in 0..128 {
        let angle = (x * gaussian[i] + y * gaussian[128 + i]) * core::f32::consts::TAU;
        output.values[i * output.positions + token] = libm::sinf(angle);
        output.values[(128 + i) * output.positions + token] = libm::cosf(angle);
    }
}

impl ImageProjections {
    pub fn bytes(positions: usize) -> Result<usize> {
        let n = 128usize.checked_mul(positions).ok_or(Error::Shape)?;
        nomi_model_io::FeatureValues::allocation_bytes(n)?
            .checked_mul(3)
            .ok_or(Error::Shape)
    }

    pub fn new(positions: usize) -> Result<Self> {
        Ok(Self {
            key: Frozen::new(positions)?,
            value: Frozen::new(positions)?,
            query: Frozen::new(positions)?,
        })
    }
}

impl Prompts {
    pub fn load(model: &mut Model<'_, impl ModelIo>, grid: usize) -> Result<Self> {
        let gaussian = model.floats(256)?;
        let labels = model.floats(4 * 256)?;
        let output_tokens = model.floats(5 * 256)?;
        let mut dense = Features::zeros(256, grid * grid)?;
        // Each output plane is independent. Preserve the point encoder's
        // coordinates and rounding, including non-power-of-two grids.
        let mut coords = [0f32; 64];
        let coords = coords.get_mut(..grid).ok_or(Error::Shape)?;
        for (i, x) in coords.iter_mut().enumerate() {
            *x = 2. * ((i as f32 + 0.5) / grid as f32) - 1.;
        }
        let n = grid * grid;
        model
            .io
            .planes()
            .for_each(&mut dense.values, n, n * 16, &mut || {}, &|plane, out| {
                let i = plane % 128;
                let (a, b) = (gaussian[i], gaussian[i + 128]);
                for (row, &y) in out.chunks_exact_mut(grid).zip(coords.iter()) {
                    for (v, &x) in row.iter_mut().zip(coords.iter()) {
                        let angle = (x * a + y * b) * core::f32::consts::TAU;
                        *v = if plane < 128 {
                            libm::sinf(angle)
                        } else {
                            libm::cosf(angle)
                        };
                    }
                }
            });
        Ok(Self {
            gaussian,
            labels,
            output_tokens,
            dense,
            reused: None,
            grid,
        })
    }

    fn tokens(&self, points: &[Point; 6], w: usize, h: usize) -> Result<Features> {
        let side = (self.grid * 16) as f32;
        let mut tokens = Features::zeros(256, 11)?;
        for i in 0..5 {
            for c in 0..256 {
                tokens.values[c * 11 + i] = self.output_tokens[i * 256 + c];
            }
        }
        for (i, point) in points.iter().enumerate() {
            let p = 5 + i;
            let rescale = |value: f32, n| {
                if value < 0. {
                    -1.
                } else {
                    value * side / n as f32
                }
            };
            position(
                (rescale(point.x, w) + 0.5) / side,
                (rescale(point.y, h) + 0.5) / side,
                &self.gaussian,
                &mut tokens,
                p,
            );
            // Upstream label 0 gets position features only. Labels -1, 1, 2 and 3
            // have trained padding, foreground, top-left and bottom-right vectors.
            let index = match point.label {
                -1 => Some(0),
                1 => Some(1),
                2 => Some(2),
                3 => Some(3),
                _ => None,
            };
            if let Some(index) = index {
                for c in 0..256 {
                    tokens.values[c * 11 + p] += self.labels[index * 256 + c];
                }
            }
        }
        Ok(tokens)
    }
}

// A singleton projection may serve every prompt until the first image-to-token
// attention updates the shared image. Subsequent image states are query-specific.
fn sample(inputs: &[Features], i: usize) -> &Features {
    &inputs[if inputs.len() == 1 { 0 } else { i }]
}

fn project_attention(
    model: &mut Model<'_, impl ModelIo>,
    q: &[Features],
    k: &[Features],
    v: &[Features],
    width: usize,
) -> Result<Vec<Features>> {
    let q = model.linear_batch(q, width)?;
    let k = model.linear_batch(k, width)?;
    let v = model.linear_batch(v, width)?;
    finish_attention(model, q, k, v, width)
}

fn finish_attention(
    model: &mut Model<'_, impl ModelIo>,
    q: impl AsRef<[Features]>,
    k: impl AsRef<[Features]>,
    v: impl AsRef<[Features]>,
    width: usize,
) -> Result<Vec<Features>> {
    let count = q.as_ref().len().max(k.as_ref().len());
    let mut output = Vec::new();
    output.try_reserve_exact(count).map_err(|_| Error::Memory)?;
    for i in 0..count {
        let (q, k, v) = (
            sample(q.as_ref(), i),
            sample(k.as_ref(), i),
            sample(v.as_ref(), i),
        );
        output.push(attend(
            model.io.planes(),
            [&q.values, &k.values, &v.values],
            q.positions,
            k.positions,
            width,
            8,
        )?);
    }
    drop((q, k, v));
    model.linear_batch(&output, 256)
}

// Materialize the position-adjusted source only while its matrix is read.
// Image keys are otherwise retained in their original form for the residual.
fn token_to_image(
    model: &mut Model<'_, impl ModelIo>,
    tokens: &[Features],
    pe: &[Features],
    images: &[Features],
    dense: &Features,
    stage_weights: bool,
    reuse: Option<&mut ImageProjections>,
) -> Result<Vec<Features>> {
    if stage_weights {
        let attention = super::staged::CrossAttention::load(model)?;
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(tokens.len())
            .map_err(|_| Error::Memory)?;
        for ((token, pos), image) in tokens.iter().zip(pe).zip(images) {
            outputs.push(attention.run(model.io.planes(), token, pos, image, dense)?);
        }
        return Ok(outputs);
    }
    let q = model.linear_batch(&positioned(tokens, pe)?, 128)?;
    if let Some(c) = reuse {
        let [image] = images else {
            return Err(Error::Shape);
        };
        c.key.run(model, image, Some(dense))?;
        c.value.run(model, image, None)?;
        return finish_attention(model, q, c.key.slice(), c.value.slice(), 128);
    }
    let k = model.linear_batch(&try_map(images, &mut |image| image.plus(dense))?, 128)?;
    let v = model.linear_batch(images, 128)?;
    finish_attention(model, q, k, v, 128)
}

fn image_to_token(
    model: &mut Model<'_, impl ModelIo>,
    images: &[Features],
    dense: &Features,
    tokens: &[Features],
    pe: &[Features],
    reuse: Option<&mut ImageProjections>,
) -> Result<Vec<Features>> {
    if let Some(c) = reuse {
        let [image] = images else {
            return Err(Error::Shape);
        };
        c.query.run(model, image, Some(dense))?;
        let k = model.linear_batch(&positioned(tokens, pe)?, 128)?;
        let v = model.linear_batch(tokens, 128)?;
        return finish_attention(model, c.query.slice(), k, v, 128);
    }
    let q = model.linear_batch(&try_map(images, &mut |image| image.plus(dense))?, 128)?;
    let k = model.linear_batch(&positioned(tokens, pe)?, 128)?;
    let v = model.linear_batch(tokens, 128)?;
    finish_attention(model, q, k, v, 128)
}

fn upscale(
    model: &mut Model<'_, impl ModelIo>,
    mut outputs: Vec<Features>,
    grid: usize,
    stage_weights: bool,
) -> Result<Vec<Features>> {
    let channels = 64;
    if stage_weights {
        let filter = super::staged::Projection::load(model, 256, channels * 4)?;
        for image in &mut outputs {
            *image = filter.run(model.io.planes(), image)?;
        }
    } else {
        outputs = model.linear_batch(&outputs, channels * 4)?;
    }
    let side = grid * 2;
    // The four phases of each output channel are consecutive. The scratch
    // stores one channel and is reused across all images in the batch.
    let mut phases = filled(side * side, 0f32)?;
    for out in &mut outputs {
        out.channels = channels;
        out.positions = side * side;
        for dest in out.values.chunks_exact_mut(out.positions) {
            shuffle_phases(dest, grid, &mut phases);
        }
    }
    drop(phases);
    model.group_norm_batch(&mut outputs)?;
    for x in &mut outputs {
        x.gelu(model.io.planes());
    }
    Ok(outputs)
}

fn add_each(lhs: &mut [Features], rhs: impl AsRef<[Features]>) -> Result<()> {
    let rhs = rhs.as_ref();
    if lhs.len() != rhs.len() {
        return Err(Error::Shape);
    }
    for (a, b) in lhs.iter_mut().zip(rhs) {
        a.add(b)?;
    }
    Ok(())
}

fn positioned(inputs: &[Features], pe: &[Features]) -> Result<Vec<Features>> {
    let mut features = try_map(inputs, &mut Features::copy)?;
    add_each(&mut features, pe)?;
    Ok(features)
}

pub(super) fn decode(
    model: &mut Model<'_, impl ModelIo>,
    prompts: &mut Prompts,
    image: &Features,
    points: &[[Point; 6]],
    w: usize,
    h: usize,
    stage_weights: bool,
) -> Result<Vec<Masks>> {
    let pe = try_map(points, &mut |p| prompts.tokens(p, w, h))?;
    let mut queries = try_map(&pe, &mut Features::copy)?;
    let mut keys = Vec::new();
    for layer in 0..2 {
        let image_states = if layer == 0 {
            core::slice::from_ref(image)
        } else {
            &keys
        };
        if layer != 0 {
            model.phase(c"decoder");
            add_each(&mut queries, &pe)?;
        }
        let update = project_attention(model, &queries, &queries, &queries, 256)?;
        add_each(&mut queries, update)?;
        model.norm_batch(&mut queries, 1e-5)?;
        let stage_conditioned = stage_weights && layer != 0;
        model.phase(c"token_to_image");
        let update = token_to_image(
            model,
            &queries,
            &pe,
            image_states,
            &prompts.dense,
            stage_conditioned,
            if layer == 0 {
                prompts.reused.as_mut()
            } else {
                None
            },
        )?;
        add_each(&mut queries, update)?;
        model.norm_batch(&mut queries, 1e-5)?;
        model.phase(c"query_mlp");
        let update = model.mlp_batch(&queries, 2048, 256, 1)?;
        add_each(&mut queries, update)?;
        model.norm_batch(&mut queries, 1e-5)?;
        model.phase(c"image_to_token");
        if stage_conditioned {
            let attention = super::staged::CrossAttention::load(model)?;
            for ((image, token), pos) in keys.iter_mut().zip(&queries).zip(&pe) {
                let update = attention.run(model.io.planes(), image, &prompts.dense, token, pos)?;
                image.add(&update)?;
            }
        } else {
            let mut image_updates = image_to_token(
                model,
                image_states,
                &prompts.dense,
                &queries,
                &pe,
                if layer == 0 {
                    prompts.reused.as_mut()
                } else {
                    None
                },
            )?;
            for (i, update) in image_updates.iter_mut().enumerate() {
                for (dst, &old) in update
                    .values
                    .iter_mut()
                    .zip(sample(image_states, i).values.iter())
                {
                    let delta = *dst;
                    *dst = old + delta;
                }
            }
            keys = image_updates;
        }
        model.norm_batch(&mut keys, 1e-5)?;
    }
    model.phase(c"token_to_image");
    let update = token_to_image(
        model,
        &queries,
        &pe,
        &keys,
        &prompts.dense,
        stage_weights,
        None,
    )?;
    add_each(&mut queries, update)?;
    drop(pe);
    model.norm_batch(&mut queries, 1e-5)?;
    model.phase(c"upscale");
    let features = upscale(model, keys, prompts.grid, stage_weights)?;
    // The four-phase transpose filter precedes the three hypernetworks in
    // the archive. Retain its 33,280 bytes so the stream remains sequential.
    model.phase(c"hypernet");
    let bias = model.floats(32 * 4)?;
    let weights = model.floats(32 * 4 * 64)?;
    let mut vectors = Vec::new();
    vectors.try_reserve_exact(3).map_err(|_| Error::Memory)?;
    for i in 0..3 {
        vectors.push(model.mlp_batch(&try_map(&queries, &mut |q| q.token(i + 2))?, 256, 32, 2)?);
    }
    let ious = model.mlp_batch(&try_map(&queries, &mut |q| q.token(0))?, 256, 4, 2)?;
    drop(queries);
    model.phase(c"mask_logits");
    let mut masks = Vec::new();
    masks
        .try_reserve_exact(features.len())
        .map_err(|_| Error::Memory)?;
    for (i, (input, iou)) in features.into_iter().zip(ious).enumerate() {
        let coefficients = [&vectors[0][i], &vectors[1][i], &vectors[2][i]];
        let low = mask_logits(
            model.io.planes(),
            &input,
            prompts.grid * 2,
            &bias,
            &weights,
            coefficients,
        )?;
        masks.push(Masks {
            low,
            scores: [iou.values[1], iou.values[2], iou.values[3]],
        });
    }
    Ok(masks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::staged::CrossAttention;

    // Position-dependent FP32 weights let us verify the entire stream is read
    // exactly once, as well as whether distinct prompt activations stay isolated.
    #[derive(Default)]
    struct Weights {
        bytes: usize,
    }

    impl ModelIo for Weights {
        fn len(&mut self, _file: u32) -> Result<u64> {
            Ok(u64::MAX)
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!(file, 0);
            assert_eq!(self.bytes as u64, offset);
            for (index, dest) in out.chunks_exact_mut(4).enumerate() {
                let word = offset as usize / 4 + index;
                let value = ((word * 17 % 53) as f32 - 26.) / 64.;
                dest.copy_from_slice(&value.to_le_bytes());
            }
            self.bytes += out.len();
            Ok(())
        }
        fn write(&mut self, _file: u32, _offset: u64, _data: &[u8]) -> Result<()> {
            Err(Error::Io)
        }
    }

    #[test]
    fn dense_planes_match_point_coordinates_on_odd_and_even_grids() {
        for grid in [4, 7, 16, 24, 64] {
            let mut io = Weights::default();
            let mut model = Model::new(&mut io, 0, u64::MAX).unwrap();
            let prompts = Prompts::load(&mut model, grid).unwrap();
            let mut expected = Features::zeros(256, grid * grid).unwrap();
            for y in 0..grid {
                for x in 0..grid {
                    position(
                        (x as f32 + 0.5) / grid as f32,
                        (y as f32 + 0.5) / grid as f32,
                        &prompts.gaussian,
                        &mut expected,
                        y * grid + x,
                    );
                }
            }
            assert!(
                expected
                    .values
                    .iter()
                    .zip(prompts.dense.values.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn shared_and_conditioned_image_projections_match_separate_attention() {
        let features = |positions, seed| {
            let mut x = Features::zeros(16, positions).unwrap();
            for (j, pixel) in x.values.iter_mut().enumerate() {
                *pixel = (((j + seed) * 29 % 61) as f32 - 30.) / 32.;
            }
            x
        };
        let prompts = [features(11, 0), features(11, 7), features(11, 2)];
        let shared = [features(5, 23)];
        let conditioned = [features(5, 23), features(5, 8), features(5, 3)];
        let verify = |q: &[Features], k: &[Features], v: &[Features]| {
            let project = |q: &[Features], k: &[Features], v: &[Features]| {
                let mut io = Weights::default();
                let mut model = Model::new(&mut io, 0, u64::MAX).unwrap();
                let features = project_attention(&mut model, q, k, v, 8).unwrap();
                (features, io.bytes)
            };
            let (actual, bytes) = project(q, k, v);
            for (i, result) in actual.iter().enumerate() {
                let (single, single_bytes) = project(
                    core::slice::from_ref(sample(q, i)),
                    core::slice::from_ref(sample(k, i)),
                    core::slice::from_ref(sample(v, i)),
                );
                assert_eq!(bytes, single_bytes);
                assert_eq!(&*result.values, &*single[0].values);
            }
            assert_ne!(&*actual[0].values, &*actual[1].values);
        };
        verify(&prompts, &shared, &shared);
        verify(&shared, &prompts, &prompts);
        verify(&prompts, &conditioned, &conditioned);
        verify(&conditioned, &prompts, &prompts);
    }

    #[test]
    fn image_projections_are_reused_across_distinct_prompts_only() {
        #[derive(Default)]
        struct ReadAt(usize);
        impl ModelIo for ReadAt {
            fn len(&mut self, _: u32) -> Result<u64> {
                Ok(u64::MAX)
            }
            fn read(&mut self, file: u32, at: u64, out: &mut [u8]) -> Result<()> {
                self.0 += out.len();
                Weights { bytes: at as usize }.read(file, at, out)
            }
            fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
                Err(Error::Io)
            }
        }
        let feature = |positions, seed| {
            let mut f = Features::zeros(256, positions).unwrap();
            for (i, x) in f.values.iter_mut().enumerate() {
                *x = (((i + seed) * 23 % 79) as f32 - 39.) / 64.;
            }
            f
        };
        let image = [feature(5, 11)];
        let dense = feature(5, 2);
        let mut cache = ImageProjections::new(5).unwrap();
        for (i, seed) in [7, 11, 3].into_iter().enumerate() {
            let tokens = [feature(11, seed)];
            let positions = [feature(11, seed + 9)];
            let project = |mut cache: Option<&mut ImageProjections>| {
                let mut file = ReadAt::default();
                let mut model = Model::new(&mut file, 0, u64::MAX).unwrap();
                let q = token_to_image(
                    &mut model,
                    &tokens,
                    &positions,
                    &image,
                    &dense,
                    false,
                    cache.as_deref_mut(),
                )
                .unwrap();
                let k =
                    image_to_token(&mut model, &image, &dense, &tokens, &positions, cache).unwrap();
                (q, k, model.position, file.0)
            };
            let (q, k, end, reads) = project(None);
            let (cq, ck, at, actual) = project(Some(&mut cache));
            assert_eq!(at, end);
            assert_eq!(reads - actual, if i == 0 { 0 } else { 3 * 128 * 257 * 4 });
            for (a, b) in q.iter().chain(&k).zip(cq.iter().chain(&ck)) {
                assert!(
                    a.values
                        .iter()
                        .zip(b.values.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
        let mut file = ReadAt::default();
        let mut wrong = Model::new(&mut file, 4, u64::MAX).unwrap();
        assert_eq!(
            cache.key.run(&mut wrong, &image[0], Some(&dense)),
            Err(Error::Format)
        );
    }

    #[test]
    fn staged_cross_attention_matches_tiled_projections_in_both_directions() {
        let feature = |positions, seed| {
            let mut f = Features::zeros(256, positions).unwrap();
            for (i, x) in f.values.iter_mut().enumerate() {
                *x = (((i + seed) * 23 % 79) as f32 - 39.) / 64.;
            }
            f
        };
        let tokens = [feature(11, 4), feature(11, 7)];
        let positions = [feature(11, 2), feature(11, 3)];
        let images = [feature(17, 11), feature(17, 19)];
        let dense = feature(17, 13);
        let mut source = Weights::default();
        let mut model = Model::new(&mut source, 0, u64::MAX).unwrap();
        let tiled = token_to_image(
            &mut model, &tokens, &positions, &images, &dense, false, None,
        )
        .unwrap();
        assert_eq!(source.bytes, CrossAttention::BYTES);
        let mut staged_source = Weights::default();
        let mut staged_model = Model::new(&mut staged_source, 0, u64::MAX).unwrap();
        let staged = token_to_image(
            &mut staged_model,
            &tokens,
            &positions,
            &images,
            &dense,
            true,
            None,
        )
        .unwrap();
        for (a, b) in tiled.iter().zip(&staged) {
            assert_eq!(&*a.values, &*b.values);
        }
        assert_eq!(staged_source.bytes, source.bytes);
        let mut source = Weights::default();
        let mut model = Model::new(&mut source, 0, u64::MAX).unwrap();
        let tiled = image_to_token(&mut model, &images, &dense, &tokens, &positions, None).unwrap();
        let mut source = Weights::default();
        let mut model = Model::new(&mut source, 0, u64::MAX).unwrap();
        let matrices = CrossAttention::load(&mut model).unwrap();
        for (i, expected) in tiled.iter().enumerate() {
            let staged = matrices
                .run(
                    model.io.planes(),
                    &images[i],
                    &dense,
                    &tokens[i],
                    &positions[i],
                )
                .unwrap();
            assert_eq!(&*expected.values, &*staged.values);
        }
        assert_eq!(source.bytes, CrossAttention::BYTES);
    }
}
