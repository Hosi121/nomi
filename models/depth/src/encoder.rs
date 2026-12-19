//! Execute large DINOv2 grids one attention head and one feed-forward tile at a time.
use super::{
    EMBED, Error, FeatureValues, Image, Map, Model, ModelIo, Norm, Result, Vec, attention, conv,
    gelu, zeros,
};

const HEAD: usize = 64;
const MLP_TOKENS: usize = 448;
// Within the 32-token budget, fill five P4 strips or four S3 strips.
const RESIDENT_TILE: usize = if !conv::POINTWISE_FMA && conv::pointwise_row_group(EMBED, 30) == 4 {
    30
} else {
    32
};

fn resident_width(remaining: usize, tile: usize) -> usize {
    // The bounded P4 encoder pads to six positions. Shorten at most four
    // tiles by one strip so the final tile still qualifies for the 4x6 kernel.
    if tile == 30 && remaining > 30 && !remaining.is_multiple_of(30) {
        24
    } else {
        remaining.min(tile)
    }
}

// Keep one contiguous workspace above the residual and the three saved
// taps. The same region alternates between attention and both MLP matrices.
// The attention scores reuse the unfilled output heads or the last norm.
pub(super) fn workspace_bytes(stride: usize) -> usize {
    let attention = 2 * (EMBED + HEAD) * stride + (HEAD / 2) * EMBED;
    // Both matrices, narrow and wide activations, two biases, norm and scale.
    let mlp = EMBED * (8 * EMBED + 5 * RESIDENT_TILE + 8);
    attention.max(mlp) * size_of::<f32>()
}

struct Projection {
    bias: u64,
    weights: u64,
}

/// Whole output rows in separately allocated segments. The full FP32 matrix
/// stays resident while old attention allocations can leave PSRAM fragmented.
struct MatrixRows {
    bias: Vec<f32>,
    segments: Vec<Vec<f32>>,
    channels: usize,
    rows: usize,
}

impl MatrixRows {
    fn read(model: &mut Model<impl ModelIo>, channels: usize, output: usize) -> Result<Self> {
        let bias = model.vector(output)?;
        let rows = (48 * 1024 / channels).min(output);
        let mut segments = Vec::new();
        segments
            .try_reserve_exact(output.div_ceil(rows))
            .map_err(|_| Error::Memory)?;
        for first in (0..output).step_by(rows) {
            let mut weights = zeros((output - first).min(rows) * channels)?;
            for block in weights.chunks_mut(16 * 1024) {
                let at = model.take(block.len())?;
                model.read(at, block)?;
            }
            segments.push(weights);
        }
        Ok(Self {
            bias,
            segments,
            channels,
            rows,
        })
    }

    fn project(
        &self,
        io: &impl ModelIo,
        input: &[f32],
        width: usize,
        output: &mut [f32],
    ) -> Result<()> {
        let image = Image {
            channels: self.channels,
            height: 1,
            width,
        };
        for ((w, bias), out) in self
            .segments
            .iter()
            .zip(self.bias.chunks(self.rows))
            .zip(output.chunks_mut(self.rows * width))
        {
            let shape = conv::Conv2d::new(image, bias.len(), [1; 2], [1; 2], [0; 2], 1)
                .map_err(|_| Error::Shape)?;
            conv::Layer::fp32(shape, w, bias, false)
                .and_then(|l| l.run_scheduled(input, out, io.planes()))
                .map_err(|_| Error::Shape)?;
        }
        Ok(())
    }
}

impl<I: ModelIo> Model<'_, I> {
    #[cfg(feature = "attention-probe")]
    pub(super) fn first_head(&mut self, input: Map, tokens: usize) -> Result<[FeatureValues; 3]> {
        let x = self.embeddings(input)?;
        // The final encoder norm precedes the twelve layer records.
        let _ = self.norm_params()?;
        let norm = self.norm_params()?.apply(self.io, &x)?;
        drop(x);
        let stride = norm.image.width;
        let mut projection = || {
            let table = self.projection()?;
            let mut data = FeatureValues::zeros(HEAD * stride)?;
            self.project_head(&norm, &table, 0, &mut data)?;
            for c in 1..HEAD {
                data.copy_within(c * stride..c * stride + tokens, c * tokens);
            }
            Ok::<_, Error>(data)
        };
        Ok([projection()?, projection()?, projection()?])
    }

    fn projection(&mut self) -> Result<Projection> {
        Ok(Projection {
            bias: self.take(EMBED)?,
            weights: self.take(EMBED * EMBED)?,
        })
    }

    fn project_head(
        &mut self,
        input: &Map,
        table: &Projection,
        head: usize,
        result: &mut [f32],
    ) -> Result<()> {
        let mut bias = [0.; HEAD];
        self.read(table.bias + (head * HEAD * 4) as u64, &mut bias)?;
        // Two aligned 48 KiB reads cover one full head.
        let count = HEAD / 2;
        let mut weights = zeros(count * EMBED)?;
        let shape = conv::Conv2d::new(input.image, count, [1; 2], [1; 2], [0; 2], 1)
            .map_err(|_| Error::Shape)?;
        for (j, out) in result
            .chunks_exact_mut(count * input.image.width)
            .enumerate()
        {
            let first = head * HEAD + j * count;
            self.read(table.weights + (first * EMBED * 4) as u64, &mut weights)?;
            conv::Layer::fp32(shape, &weights, &bias[j * count..][..count], false)
                .and_then(|layer| layer.run_scheduled(&input.data, out, self.io.planes()))
                .map_err(|_| Error::Shape)?;
        }
        Ok(())
    }

    pub(super) fn transformer_bounded(&mut self, x: &mut Map, tokens: usize) -> Result<()> {
        let n = x.image.width;
        self.io.phase(c"projection");
        let attended = {
            // This is the surviving allocation. Keep short-lived maps
            // together above it for the following output projection.
            let mut result = Map::new(EMBED, 1, n)?;
            let mut norm = self.norm_params()?.apply(self.io, x)?;
            let tables = [self.projection()?, self.projection()?, self.projection()?];
            let mut k = Map::new(HEAD, 1, n)?;
            let mut v = Map::new(HEAD, 1, n)?;
            for head in 0..EMBED / HEAD {
                let (out, spare) = result.data[head * HEAD * n..].split_at_mut(HEAD * n);
                self.io.phase(c"projection");
                self.project_head(&norm, &tables[0], head, out)?;
                self.project_head(&norm, &tables[1], head, &mut k.data)?;
                self.project_head(&norm, &tables[2], head, &mut v.data)?;
                self.io.phase(c"attention");
                // Future heads have no result yet. The last head can
                // reuse the input normalization buffer after K and V.
                let spare = if spare.is_empty() {
                    &mut norm.data[..]
                } else {
                    spare
                };
                attention::run(self.io, &k, &mut v, out, tokens, spare)?;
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
        if n > MLP_TOKENS && self.io.external_ram_bytes() >= 8 << 20 {
            // All fallible allocations precede mutation of x. If fragments
            // cannot fit even these segments, replay weights on smaller tiles.
            match self.resident_mlp(x, &norm) {
                Err(Error::Memory) => self.pos = weights,
                result => return result,
            }
        }
        for first in (0..n).step_by(MLP_TOKENS) {
            // After attention, normalization, GELU, and both residuals are token-local.
            self.pos = weights;
            let len = (n - first).min(MLP_TOKENS);
            let inputs = norm.apply_range(self.io, x, first..first + len)?;
            let mut hidden = self.point(&inputs, EMBED * 4)?;
            drop(inputs);
            gelu(self.io, &mut hidden.data);
            let delta = self.point(&hidden, EMBED)?;
            drop(hidden);
            let scales = self.vector(EMBED)?;
            x.add_scaled_tile(self.io, first, len, &delta.data, &scales);
        }
        Ok(())
    }

    /// Keep both FP32 matrices while visiting token tiles. Together they occupy
    /// 4.5 MiB. Tiles of at most 32 tokens leave room for
    /// the residual and 208 saved channels at the largest 37×37 grid.
    fn resident_mlp(&mut self, x: &mut Map, norm: &Norm) -> Result<()> {
        // Allocate activation tiles first, then take the remaining space in
        // 192 KiB weight segments. The projection loop performs no allocations.
        let mut narrow = FeatureValues::zeros(EMBED * RESIDENT_TILE)?;
        let mut wide = FeatureValues::zeros(4 * EMBED * RESIDENT_TILE)?;
        let expand = MatrixRows::read(self, EMBED, 4 * EMBED)?;
        let contract = MatrixRows::read(self, 4 * EMBED, EMBED)?;
        let scales = self.vector(EMBED)?;
        let n = x.image.width;
        let mut first = 0;
        while first < n {
            let len = resident_width(n - first, RESIDENT_TILE);
            let narrow = &mut narrow[..EMBED * len];
            let wide = &mut wide[..4 * EMBED * len];
            norm.fill(self.io, x, first..first + len, narrow);
            expand.project(self.io, narrow, len, wide)?;
            #[cfg(all(feature = "replay", not(target_os = "none")))]
            if first == 0 {
                self.io.observe_f32("gelu", wide)?;
            }
            gelu(self.io, wide);
            #[cfg(all(feature = "replay", not(target_os = "none")))]
            self.io.observe_f32("activated", wide)?;
            contract.project(self.io, wide, len, narrow)?;
            x.add_scaled_tile(self.io, first, len, narrow, &scales);
            first += len;
        }
        Ok(())
    }
}

#[test]
fn bounded_mlp_keeps_full_strips_without_adding_tiles() {
    for (tile, strip) in [(30, 6), (32, 8)] {
        for n in (MLP_TOKENS + 1..=1370usize).map(|n| n.next_multiple_of(strip)) {
            let mut remaining = n;
            let mut visits = 0;
            while remaining != 0 {
                let len = resident_width(remaining, tile);
                assert!(len > 0 && len <= tile && len.is_multiple_of(strip));
                assert!(tile != 30 || len >= 24);
                remaining -= len;
                visits += 1;
            }
            assert_eq!(visits, n.div_ceil(tile));
        }
    }
}

impl Map {
    pub(super) fn add_scaled_tile(
        &mut self,
        io: &impl ModelIo,
        first: usize,
        len: usize,
        delta: &[f32],
        scales: &[f32],
    ) {
        io.planes().for_each(
            &mut self.data,
            self.image.width,
            len,
            &mut || {},
            &|c, dst| {
                let src = &delta[c * len..][..len];
                let scale = scales[c];
                for (v, &d) in dst[first..][..len].iter_mut().zip(src) {
                    *v += d * scale;
                }
            },
        );
    }
}
