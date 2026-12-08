//! Execute large DINOv2 grids one attention head and one feed-forward tile at a time.
use super::{EMBED, Error, Map, Model, ModelIo, Result, attention, conv, zeros};

const HEAD: usize = 64;
const MLP_TOKENS: usize = 448;

struct Projection {
    bias: u64,
    weights: u64,
}

impl<I: ModelIo> Model<'_, I> {
    fn projection(&mut self) -> Result<Projection> {
        Ok(Projection {
            bias: self.take(EMBED)?,
            weights: self.take(EMBED * EMBED)?,
        })
    }

    fn project_head(&mut self, input: &Map, table: &Projection, head: usize) -> Result<Map> {
        let mut result = Map::new(HEAD, 1, input.image.width)?;
        let mut bias = [0.; HEAD];
        self.read(table.bias + (head * HEAD * 4) as u64, &mut bias)?;
        // Two aligned 48 KiB reads cover one full head.
        let count = HEAD / 2;
        let mut weights = zeros(count * EMBED)?;
        let shape = conv::Conv2d::new(input.image, count, [1; 2], [1; 2], [0; 2], 1)
            .map_err(|_| Error::Shape)?;
        for (j, out) in result
            .data
            .chunks_exact_mut(count * input.image.width)
            .enumerate()
        {
            let first = head * HEAD + j * count;
            self.read(table.weights + (first * EMBED * 4) as u64, &mut weights)?;
            conv::Layer::fp32(shape, &weights, &bias[j * count..][..count], false)
                .and_then(|layer| layer.run_scheduled(&input.data, out, self.io.planes()))
                .map_err(|_| Error::Shape)?;
        }
        Ok(result)
    }

    pub(super) fn transformer_bounded(&mut self, x: &mut Map) -> Result<()> {
        let n = x.image.width;
        self.io.phase(c"projection");
        let attended = {
            let norm = self.norm_params()?.apply(x)?;
            let tables = [self.projection()?, self.projection()?, self.projection()?];
            let mut result = Map::new(EMBED, 1, n)?;
            let attention = attention::Shape {
                heads: 1,
                depth: HEAD,
                channels: HEAD,
                queries: n,
                keys: n,
            };
            let mut scratch = zeros(
                attention
                    .scratch_elements(self.io.planes())
                    .map_err(|_| Error::Shape)?,
            )?;
            for (head, out) in result.data.chunks_exact_mut(HEAD * n).enumerate() {
                self.io.phase(c"projection");
                let q = self.project_head(&norm, &tables[0], head)?;
                let k = self.project_head(&norm, &tables[1], head)?;
                let v = self.project_head(&norm, &tables[2], head)?;
                self.io.phase(c"attention");
                attention
                    .run_scheduled(
                        [&q.data, &k.data, &v.data],
                        out,
                        &mut scratch,
                        0.125,
                        self.io.planes(),
                        &mut || {},
                    )
                    .map_err(|_| Error::Shape)?;
            }
            result
        };
        self.io.phase(c"projection");
        let projected = self.point(&attended, EMBED)?;
        drop(attended);
        self.scaled_residual(x, projected)?;

        self.io.phase(c"feed_forward");
        let norm = self.norm_params()?;
        let weights = self.pos;
        for first in (0..n).step_by(MLP_TOKENS) {
            // After attention, normalization, GELU, and both residuals are token-local.
            self.pos = weights;
            let len = (n - first).min(MLP_TOKENS);
            let inputs = norm.apply_range(x, first..first + len)?;
            let mut hidden = self.point(&inputs, EMBED * 4)?;
            drop(inputs);
            for v in &mut hidden.data {
                *v *= 0.5 * (1.0 + libm::erff(*v * core::f32::consts::FRAC_1_SQRT_2));
            }
            let delta = self.point(&hidden, EMBED)?;
            drop(hidden);
            let scales = self.vector(EMBED)?;
            for ((dst, src), scale) in x
                .data
                .chunks_exact_mut(n)
                .zip(delta.data.chunks_exact(len))
                .zip(scales)
            {
                for (v, &d) in dst[first..][..len].iter_mut().zip(src) {
                    *v += d * scale;
                }
            }
        }
        Ok(())
    }
}
