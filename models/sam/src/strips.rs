//! Evaluate a single-consumer subpixel prototype head without its full hidden images.
use core::ops::Range;
use nomi_model_io::FeatureValues;

use super::{
    CONV, Error, Filters, Image, ModelIo, Record, SHUFFLE, Tensor, Vec, WeightReader, filled,
};

const ROWS: usize = 8;
type ReadBand<'a, I> = dyn FnMut(&mut I, Range<usize>, &mut [f32]) -> Result<(), Error> + 'a;
type WriteBand<'a, I> = dyn FnMut(&mut I, Range<usize>, &[f32]) -> Result<(), Error> + 'a;

pub(super) fn chain(
    ops: &[Record],
    first: usize,
    input: Image,
    ram: usize,
    single_consumer: bool,
) -> Option<&[Record; 4]> {
    let ops: &[Record; 4] = ops.get(..4)?.try_into().ok()?;
    let [expand, shuffle, spatial, project] = ops;
    let is_conv = |op: &Record, kernel| op[0] == CONV && op[4] == kernel && op[5] == 1;
    let phase_channels = expand[3] as usize;
    // Keep the tiled weight bank bounded even for a custom graph.
    let supported = is_conv(expand, 1)
        && shuffle[0] == SHUFFLE
        && is_conv(spatial, 3)
        && is_conv(project, 1)
        && shuffle[1] as usize == first
        && spatial[1] as usize == first + 1
        && project[1] as usize == first + 2
        && single_consumer
        && (4..=512).contains(&phase_channels)
        && phase_channels.is_multiple_of(4)
        && input.channels <= 128
        && spatial[3] <= 128
        && project[3] <= 32;
    if !supported {
        return None;
    }
    let hidden_bytes = phase_channels
        .checked_mul(input.width)?
        .checked_mul(input.height)?
        .checked_mul(4)?;
    (hidden_bytes > ram / 3).then_some(ops)
}

pub(super) struct Bank {
    pub(super) desc: Filters,
    pub(super) values: Vec<f32>,
}

impl Bank {
    pub(super) fn load(
        io: &mut WeightReader<'_, impl ModelIo>,
        input_channels: usize,
        op: Record,
    ) -> Result<Self, Error> {
        let desc = io.filters(input_channels, op)?;
        let mut values = filled(desc.row * desc.channels, 0.)?;
        let rows = (super::FILTER_TILE / desc.row).min(desc.channels);
        for (i, chunk) in values.chunks_mut(rows * desc.row).enumerate() {
            desc.read(io.io, i * rows, chunk)?;
        }
        Ok(Self { desc, values })
    }
}

impl<I: ModelIo> WeightReader<'_, I> {
    pub(super) fn shuffle_chain(&mut self, a: &Tensor, ops: &[Record; 4]) -> Result<Tensor, Error> {
        let shape = a.image();
        let side = shape.width * 2;
        let mut out = Tensor::new(ops[3][3] as usize, side)?;
        self.shuffle_bands(
            shape,
            ops,
            &mut |_, low, input| {
                let pixels = low.len() * a.side;
                for (src, dst) in a
                    .values
                    .chunks_exact(a.side * a.side)
                    .zip(input.chunks_exact_mut(pixels))
                {
                    dst.copy_from_slice(&src[low.start * a.side..][..pixels]);
                }
                Ok(())
            },
            &mut |_, rows, band| {
                let pixels = rows.len() * side;
                for (src, dst) in band
                    .chunks_exact(pixels)
                    .zip(out.values.chunks_exact_mut(side * side))
                {
                    dst[rows.start * side..][..pixels].copy_from_slice(src);
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    pub(super) fn shuffle_bands(
        &mut self,
        a: Image,
        ops: &[Record; 4],
        read: &mut ReadBand<'_, I>,
        write: &mut WriteBand<'_, I>,
    ) -> Result<(), Error> {
        let expand = Bank::load(self, a.channels, ops[0])?;
        let channels = expand.desc.channels / 4;
        let spatial = Bank::load(self, channels, ops[2])?;
        let project = Bank::load(self, spatial.desc.channels, ops[3])?;
        let side = a.width * 2;
        let shape = Image {
            channels,
            height: side,
            width: side,
        };
        let spatial_layer = spatial.desc.layer(shape, 0, &spatial.values)?;
        let nrows = ROWS.min(side);
        let halo = (nrows + 2).min(side);
        let low_rows = (halo + 1).div_ceil(2).min(a.width);
        let mut input = FeatureValues::zeros(a.channels * low_rows * a.width)?;
        let mut phases = FeatureValues::zeros(expand.desc.channels * low_rows * a.width)?;
        let mut shuffled = FeatureValues::zeros(channels * halo * side)?;
        let mut hidden = FeatureValues::zeros(spatial.desc.channels * nrows * side)?;
        let mut output_band = FeatureValues::zeros(project.desc.channels * nrows * side)?;
        for y in (0..side).step_by(ROWS) {
            let rows = y..(y + ROWS).min(side);
            let needed = spatial_layer
                .shape()
                .input_rows(rows.clone())
                .map_err(|_| Error::Shape)?;
            let low = needed.start / 2..needed.end.div_ceil(2);
            let low_plane = low.len() * a.width;
            let input = &mut input[..a.channels * low_plane];
            read(self.io, low.clone(), input)?;
            let phases = &mut phases[..expand.desc.channels * low_plane];
            expand
                .desc
                .layer(
                    Image {
                        height: low.len(),
                        ..a
                    },
                    0,
                    &expand.values,
                )?
                .run_scheduled(input, phases, self.io.planes())
                .map_err(|_| Error::Shape)?;
            let shuffled = &mut shuffled[..channels * needed.len() * side];
            for (c, plane) in shuffled.chunks_exact_mut(needed.len() * side).enumerate() {
                for (r, row) in plane.chunks_exact_mut(side).enumerate() {
                    let iy = needed.start + r;
                    let offset = (c * 4 + iy % 2 * 2) * low_plane + (iy / 2 - low.start) * a.width;
                    let even = &phases[offset..][..a.width];
                    let odd = &phases[offset + low_plane..][..a.width];
                    for ((pair, &left), &right) in
                        row.as_chunks_mut::<2>().0.iter_mut().zip(even).zip(odd)
                    {
                        *pair = [left, right];
                    }
                }
            }
            let pixels = rows.len() * side;
            let hidden = &mut hidden[..spatial.desc.channels * pixels];
            spatial_layer
                .run_band_with_scratch(shuffled, rows.clone(), hidden, phases, self.io.planes())
                .map_err(|_| Error::Shape)?;
            let final_shape = Image {
                height: rows.len(),
                width: side,
                channels: spatial.desc.channels,
            };
            let band = &mut output_band[..project.desc.channels * pixels];
            project
                .desc
                .layer(final_shape, 0, &project.values)?
                .run_scheduled(hidden, band, self.io.planes())
                .map_err(|_| Error::Shape)?;
            write(self.io, rows, band)?;
        }
        Ok(())
    }
}
