use alloc::{format, vec, vec::Vec};
use nomi::{
    Image,
    conv::{Conv2d, Layer},
};
use nomi_model_io::{Error, ModelIo};

use crate::{D, FF, TILE, archive::Archive};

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
        let weights = archive.floats(io, &format!("{name}.weight"), input * output)?;
        let biases = if name.ends_with(".key") {
            vec![0.; output]
        } else {
            archive.floats(io, &format!("{name}.bias"), output)?
        };
        Ok(Self {
            weights,
            biases,
            input,
            output,
        })
    }

    /// Tokens are contiguous in the surrounding model. Nomi's pointwise
    /// convolution expects planes, so transpose only the current token tile.
    pub fn run(
        &self,
        x: &[f32],
        executor: &dyn nomi::conv::PlaneExecutor,
    ) -> Result<Vec<f32>, Error> {
        let rows = x.len() / self.input;
        let image = Image {
            channels: self.input,
            height: 1,
            width: rows,
        };
        let shape =
            Conv2d::new(image, self.output, [1, 1], [1, 1], [0, 0], 1).map_err(|_| Error::Shape)?;
        let layer =
            Layer::fp32(shape, &self.weights, &self.biases, false).map_err(|_| Error::Shape)?;
        let mut y = vec![0.; rows * self.output];
        if rows == 1 {
            layer
                .run_scheduled(x, &mut y, executor)
                .map_err(|_| Error::Shape)?;
            Ok(y)
        } else {
            layer
                .run_scheduled(&transpose(x, self.input), &mut y, executor)
                .map_err(|_| Error::Shape)?;
            Ok(transpose(&y, rows))
        }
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

    pub fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(D) {
            let mean = row.iter().sum::<f32>() / D as f32;
            let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / D as f32;
            let inv = 1. / libm::sqrtf(variance + 1e-5);
            for ((v, &w), &b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * inv * w + b;
            }
        }
    }
}

pub fn add(out: &mut [f32], delta: &[f32]) {
    for (v, &d) in out.iter_mut().zip(delta) {
        *v += d;
    }
}

pub fn gelu(x: &mut [f32]) {
    for v in x {
        *v = *v * 0.5 * (1. + libm::erff(*v * core::f32::consts::FRAC_1_SQRT_2));
    }
}

pub fn mlp(
    archive: &Archive,
    io: &mut impl ModelIo,
    block: &str,
    x: &mut [f32],
) -> Result<(), Error> {
    let ln = Norm::load(archive, io, &format!("{block}.mlp_ln"))?;
    let up = Linear::load(archive, io, &format!("{block}.mlp.0"), D, FF)?;
    let down = Linear::load(archive, io, &format!("{block}.mlp.2"), FF, D)?;
    for residual in x.chunks_mut(TILE * D) {
        let mut input = residual.to_vec();
        ln.apply(&mut input);
        let mut activated = up.run(&input, io.planes())?;
        gelu(&mut activated);
        add(residual, &down.run(&activated, io.planes())?);
    }
    Ok(())
}
