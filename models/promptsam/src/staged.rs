//! Retain the four projection matrices of one cross-attention and update
//! higher-resolution prompt states individually when their temporaries would
//! otherwise require another full pass over the decoder archive.
use super::{
    Error, ModelIo, Result, Vec,
    layers::{Features, Model, attend},
};
use nomi::{
    Image,
    conv::{Conv2d, Layer, PlaneExecutor},
};

pub(super) struct Projection {
    bias: Vec<f32>,
    weights: Vec<f32>,
}

impl Projection {
    pub fn load(model: &mut Model<'_, impl ModelIo>, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            bias: model.floats(output)?,
            weights: model.floats(input * output)?,
        })
    }

    pub fn run(&self, executor: &dyn PlaneExecutor, input: &Features) -> Result<Features> {
        let width = self.bias.len();
        let shape = Conv2d::new(
            Image {
                channels: input.channels,
                height: 1,
                width: input.positions,
            },
            width,
            [1; 2],
            [1; 2],
            [0; 2],
            1,
        )
        .map_err(|_| Error::Shape)?;
        let layer =
            Layer::fp32(shape, &self.weights, &self.bias, false).map_err(|_| Error::Shape)?;
        let mut output = Features::zeros(width, input.positions)?;
        layer
            .run_scheduled(&input.values, &mut output.values, executor)
            .map_err(|_| Error::Shape)?;
        Ok(output)
    }
}

pub(super) struct CrossAttention {
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
}

impl CrossAttention {
    // Three 256-to-128 projections and one 128-to-256 output, including biases.
    pub const BYTES: usize = (3 * 128 * 257 + 256 * 129) * size_of::<f32>();

    pub fn load(model: &mut Model<'_, impl ModelIo>) -> Result<Self> {
        Ok(Self {
            q: Projection::load(model, 256, 128)?,
            k: Projection::load(model, 256, 128)?,
            v: Projection::load(model, 256, 128)?,
            out: Projection::load(model, 128, 256)?,
        })
    }

    pub fn run(
        &self,
        executor: &dyn PlaneExecutor,
        q: &Features,
        qpos: &Features,
        k: &Features,
        kpos: &Features,
    ) -> Result<Features> {
        let query = self.q.run(executor, &q.plus(qpos)?)?;
        let key = self.k.run(executor, &k.plus(kpos)?)?;
        let value = self.v.run(executor, k)?;
        let x = attend(
            executor,
            [&query.values, &key.values, &value.values],
            q.positions,
            k.positions,
            128,
            8,
        )?;
        drop((query, key, value));
        self.out.run(executor, &x)
    }
}
