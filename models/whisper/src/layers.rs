mod sparse;

use alloc::{format, vec, vec::Vec};
use nomi::{
    Image,
    conv::{Conv2d, Layer},
};
use nomi_model_io::{Error, FeatureValues, ModelIo};

use crate::{D, FF, TRANSFORMER_TILE, archive::Archive};

pub fn transpose(values: &[f32], columns: usize) -> Vec<f32> {
    let rows = values.len() / columns;
    let mut out = vec![0.; values.len()];
    for (r, row) in values.chunks_exact(columns).enumerate() {
        for (c, &val) in row.iter().enumerate() {
            out[c * rows + r] = val;
        }
    }
    out
}

pub struct Linear {
    input: usize,
    output: usize,
    weights: Vec<f32>,
    biases: Vec<f32>,
}

impl Linear {
    pub fn load(
        archive: &Archive,
        io: &mut impl ModelIo,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self, Error> {
        Self::load_rows(archive, io, name, input, output, 0..output)
    }

    /// Read a complete range of output channels, retaining the file's input order.
    pub(super) fn load_rows(
        archive: &Archive,
        io: &mut impl ModelIo,
        name: &str,
        input: usize,
        output: usize,
        rows: core::ops::Range<usize>,
    ) -> Result<Self, Error> {
        if rows.is_empty() || rows.end > output {
            return Err(Error::Shape);
        }
        let mut weights = vec![0.; input * rows.len()];
        archive
            .tensor(&format!("{name}.weight"), input * output)?
            .read(io, input * rows.start, &mut weights)?;
        let mut biases = vec![0.; rows.len()];
        if !name.ends_with(".key") {
            archive
                .tensor(&format!("{name}.bias"), output)?
                .read(io, rows.start, &mut biases)?;
        }
        Ok(Self {
            weights,
            biases,
            input,
            output: rows.len(),
        })
    }

    pub fn run(
        &self,
        x: &[f32],
        executor: &dyn nomi::conv::PlaneExecutor,
    ) -> Result<Vec<f32>, Error> {
        let output = self.run_planes(x, executor)?;
        let rows = x.len() / self.input;
        Ok(if rows == 1 {
            output
        } else {
            transpose(&output, rows)
        })
    }

    /// Return channel-major activations for callers that consume projection
    /// planes. Other layers transpose the current token tile back to row order.
    pub fn run_planes(
        &self,
        x: &[f32],
        executor: &dyn nomi::conv::PlaneExecutor,
    ) -> Result<Vec<f32>, Error> {
        let rows = x.len() / self.input;
        let packed;
        let source = if rows == 1 {
            x
        } else {
            packed = transpose(x, self.input);
            &packed
        };
        self.project_planes(source, rows, executor)
    }

    pub(super) fn project_planes(
        &self,
        source: &[f32],
        rows: usize,
        executor: &dyn nomi::conv::PlaneExecutor,
    ) -> Result<Vec<f32>, Error> {
        let mut y = vec![0.; rows * self.output];
        self.project_into(source, rows, &mut y, executor)?;
        Ok(y)
    }

    pub(super) fn project_into(
        &self,
        source: &[f32],
        rows: usize,
        output: &mut [f32],
        executor: &dyn nomi::conv::PlaneExecutor,
    ) -> Result<(), Error> {
        let image = Image {
            channels: self.input,
            height: 1,
            width: rows,
        };
        let shape =
            Conv2d::new(image, self.output, [1, 1], [1, 1], [0, 0], 1).map_err(|_| Error::Shape)?;
        let layer =
            Layer::fp32(shape, &self.weights, &self.biases, false).map_err(|_| Error::Shape)?;
        layer
            .run_scheduled(source, output, executor)
            .map_err(|_| Error::Shape)
    }

    /// Add a channel-major projection directly to a token-major residual.
    pub(super) fn add_to(
        &self,
        source: &[f32],
        residual: &mut [f32],
        executor: &dyn nomi::conv::PlaneExecutor,
    ) -> Result<(), Error> {
        let count = residual.len() / self.output;
        let update = self.project_planes(source, count, executor)?;
        for (c, plane) in update.chunks_exact(count).enumerate() {
            for (row, &value) in residual.chunks_exact_mut(self.output).zip(plane) {
                row[c] += value;
            }
        }
        Ok(())
    }
}

pub struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    pub fn load(archive: &Archive, io: &mut impl ModelIo, name: &str) -> Result<Self, Error> {
        Ok(Self {
            weight: archive.floats(io, &format!("{name}.weight"), D)?,
            bias: archive.floats(io, &format!("{name}.bias"), D)?,
        })
    }

    fn moments(row: &[f32]) -> [f32; 2] {
        let mean = row.iter().sum::<f32>() / D as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / D as f32;
        [mean, 1. / libm::sqrtf(variance + 1e-5)]
    }

    pub fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(D) {
            let [mean, inv] = Self::moments(row);
            for ((v, &w), &b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * inv * w + b;
            }
        }
    }

    /// Each pair of encoder heads sees the same residual. Retain two
    /// statistics per position across pairs instead of the normalized tensor.
    pub(super) fn statistics(x: &[f32], io: &impl ModelIo) -> Vec<[f32; 2]> {
        let mut stats = vec![[0.; 2]; x.len() / D];
        io.planes()
            .for_each(stats.as_flattened_mut(), 2, D * 3, &mut || {}, &|r, out| {
                out.copy_from_slice(&Self::moments(&x[r * D..][..D]));
            });
        stats
    }

    pub(super) fn pack(
        &self,
        x: &[f32],
        stats: &[[f32; 2]],
        io: &impl ModelIo,
    ) -> Result<FeatureValues, Error> {
        let mut packed = FeatureValues::zeros(x.len())?;
        io.planes().for_each(
            &mut packed,
            stats.len(),
            stats.len() * 6,
            &mut || {},
            &|c, plane| {
                let w = self.weight[c];
                let b = self.bias[c];
                for ((src, &[mean, inv]), dst) in x.chunks_exact(D).zip(stats).zip(plane) {
                    *dst = (src[c] - mean) * inv * w + b;
                }
            },
        );
        Ok(packed)
    }
}

pub fn add(out: &mut [f32], delta: &[f32]) {
    for (v, &d) in out.iter_mut().zip(delta) {
        *v += d;
    }
}

pub fn gelu(io: &impl ModelIo, x: &mut [f32]) {
    let cost = x.len().saturating_mul(16);
    io.planes().for_ranges(x, cost, &mut || {}, &|_, chunk| {
        for v in chunk {
            *v = *v * 0.5 * (1. + nomi::erf(*v * core::f32::consts::FRAC_1_SQRT_2));
        }
    });
}

impl Linear {
    fn activate(
        &self,
        io: &impl ModelIo,
        input: &[f32],
        positions: usize,
        screen: bool,
    ) -> Result<Vec<f32>, Error> {
        let scratch_len = input.len() / 2 + 3;
        if screen
            && !nomi::conv::POINTWISE_FMA
            && positions.is_multiple_of(8)
            && io.largest_external_block() >= (positions * self.output + scratch_len) * 4
            && let Ok(mut scratch) = FeatureValues::zeros(scratch_len)
        {
            let mut out = vec![0.; positions * self.output];
            if nomi::conv::project_gelu384(
                input,
                &self.weights,
                &self.biases,
                &mut out,
                &mut scratch,
                io.planes(),
            ) {
                return Ok(out);
            }
        }
        let mut out = self.project_planes(input, positions, io.planes())?;
        gelu(io, &mut out);
        Ok(out)
    }
}

#[cfg(feature = "verify-ffn")]
fn compare(io: &mut impl ModelIo, expected: &[f32], actual: &[f32]) -> Result<(), Error> {
    io.phase(c"ffn_verify");
    if bytemuck::cast_slice::<_, u8>(expected) != bytemuck::cast_slice::<_, u8>(actual) {
        return Err(Error::Format);
    }
    Ok(())
}

pub fn mlp(
    archive: &Archive,
    io: &mut impl ModelIo,
    block: &str,
    x: &mut [f32],
) -> Result<(), Error> {
    let ln = Norm::load(archive, io, &format!("{block}.mlp_ln"))?;
    let up = Linear::load(archive, io, &format!("{block}.mlp.0"), D, FF)?;
    let down = format!("{block}.mlp.2");
    let down = Linear::load(archive, io, &down, FF, D)?;
    let finite = down
        .weights
        .iter()
        .chain(&down.biases)
        .all(|x| x.is_finite());
    let stats = Norm::statistics(x, io);
    // Use the observed sparsity of the previous tile to decide whether
    // an integer bound merits its cost. It never decides a GELU value.
    let mut screen = false;
    for (residual, moments) in x
        .chunks_mut(TRANSFORMER_TILE * D)
        .zip(stats.chunks(TRANSFORMER_TILE))
    {
        let input = ln.pack(residual, moments, io)?;
        #[cfg(feature = "verify-ffn")]
        io.phase(c"ffn_up");
        let mut activated = up.activate(io, &input, moments.len(), screen)?;
        #[cfg(feature = "verify-ffn")]
        let reference = {
            io.phase(c"ffn_dense_up");
            let mut dense = up.project_planes(&input, moments.len(), io.planes())?;
            gelu(io, &mut dense);
            compare(io, &dense, &activated)?;
            let mut target = residual.to_vec();
            io.phase(c"ffn_dense_down");
            down.add_to(&dense, &mut target, io.planes())?;
            io.phase(c"ffn_down");
            target
        };
        drop(input);
        if finite {
            screen = down.add_active(io, &mut activated, residual)?;
        } else {
            down.add_to(&activated, residual, io.planes())?;
        }
        #[cfg(feature = "verify-ffn")]
        {
            compare(io, &reference, residual)?;
            io.phase(c"encoder_mlp");
        }
    }
    Ok(())
}
