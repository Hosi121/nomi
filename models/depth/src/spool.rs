//! Store DPT feature maps on the SD card and evaluate spatially contiguous
//! row bands. Every halo uses coordinates in the complete feature map.
use super::head::Filter;
use super::{
    Error, Image, Map, Model, ModelIo, PATCH, Result, Vec, pyramid::Pyramid, resize::Bilinear,
    zeros,
};
use core::ops::Range;
use nomi_model_io::bands::RowFile;

const ROWS: usize = 8;

fn bands(height: usize) -> impl Iterator<Item = Range<usize>> {
    (0..height)
        .step_by(ROWS)
        .map(move |y| y..(y + ROWS).min(height))
}

/// On disk each scanline stores C rows of W floats. A band becomes a single
/// sequential SD transaction, independent of the full-map channel stride.
#[derive(Clone, Copy)]
struct DiskMap {
    file: u32,
    base: u64,
    image: Image,
}

impl DiskMap {
    fn new(file: u32, base: u64, channels: usize, height: usize, width: usize) -> Self {
        Self {
            file,
            base,
            image: Image {
                channels,
                height,
                width,
            },
        }
    }

    fn offset(&self, row: usize) -> u64 {
        self.base + (row * self.image.channels * self.image.width * 4) as u64
    }

    fn region(self) -> RowFile {
        RowFile {
            file: self.file,
            base: self.base,
            image: self.image,
        }
    }

    fn read(self, io: &mut impl ModelIo, rows: Range<usize>) -> Result<Map> {
        let mut band = Map::new(self.image.channels, rows.len(), self.image.width)?;
        let mut staging = zeros(band.data.len())?;
        self.region().read(io, rows, &mut band.data, &mut staging)?;
        Ok(band)
    }

    fn write(self, io: &mut impl ModelIo, y: usize, band: &Map) -> Result<()> {
        let mut staging = zeros(band.data.len())?;
        self.region()
            .write(io, y..y + band.image.height, &band.data, &mut staging)
    }

    fn resize(
        self,
        io: &mut impl ModelIo,
        plan: &Bilinear,
        rows: Range<usize>,
        width: usize,
    ) -> Result<Map> {
        let needed = plan.input_rows(rows.clone());
        let raw = self.read(io, needed.clone())?;
        let mut output = Map::new(self.image.channels, rows.len(), width)?;
        plan.fill_band(io, &raw, needed.start, rows, &mut output.data);
        Ok(output)
    }
}

impl Filter {
    fn input_rows(&self, image: Image, rows: Range<usize>) -> Result<Range<usize>> {
        self.layer(image)?
            .shape()
            .input_rows(rows)
            .map_err(|_| Error::Shape)
    }
}

impl<I: ModelIo> Model<'_, I> {
    /// Only the two finer levels still need pixel shuffle and a spatial filter.
    fn disk_reassemble(&mut self, projected: &Map, scale: usize, base: u64) -> Result<DiskMap> {
        let channels = projected.image.channels;
        let features = self.point(projected, channels * scale * scale)?;
        let sh = features.image.height;
        let sw = features.image.width;
        let (oh, ow) = (sh * scale, sw * scale);
        let src = DiskMap::new(5, 0, channels, oh, ow);
        let mut disk_row = zeros::<f32>(channels * ow)?;
        for y in 0..oh {
            for (c, out) in disk_row.chunks_exact_mut(ow).enumerate() {
                for (x, v) in out.iter_mut().enumerate() {
                    let sub = (c * scale + y % scale) * scale + x % scale;
                    *v = features.data[(sub * sh + y / scale) * sw + x / scale];
                }
            }
            self.io
                .write(src.file, src.offset(y), bytemuck::cast_slice(&disk_row))?;
        }
        drop((features, disk_row));
        let output = DiskMap::new(4, base, 64, oh, ow);
        let filter = Filter::with_bias(self, channels, 64, 3, false)?;
        for rows in bands(oh) {
            let input = src.read(self.io, filter.input_rows(src.image, rows.clone())?)?;
            let band = filter.band(self.io, src.image, rows.clone(), &input)?;
            output.write(self.io, rows.start, &band)?;
        }
        Ok(output)
    }

    /// Compute the two preactivated convolutions of a residual unit with
    /// nested halos. The optional fusion adds the previous stage to this skip.
    fn disk_residual(
        &mut self,
        src: DiskMap,
        fused: Option<DiskMap>,
        file: u32,
    ) -> Result<DiskMap> {
        let first = Filter::read(self, 64, 64, 3)?;
        let second = Filter::read(self, 64, 64, 3)?;
        let dest = DiskMap {
            file,
            base: 0,
            ..src
        };
        let image = src.image;
        let w = image.width;
        for rows in bands(image.height) {
            let middle_rows = second.input_rows(image, rows.clone())?;
            let input_rows = first.input_rows(image, middle_rows.clone())?;
            let mut input = src.read(self.io, input_rows.clone())?;
            let mut skip = Map::new(64, rows.len(), w)?;
            for (src, dst) in input
                .data
                .chunks_exact(input_rows.len() * w)
                .zip(skip.data.chunks_exact_mut(rows.len() * w))
            {
                dst.copy_from_slice(&src[(rows.start - input_rows.start) * w..][..dst.len()]);
            }
            input.relu();
            let mut middle = first.band(self.io, image, middle_rows, &input)?;
            drop(input);
            middle.relu();
            let mut output = second.band(self.io, image, rows.clone(), &middle)?;
            drop(middle);
            output.add(&skip)?;
            if let Some(previous) = fused {
                let mut prev = previous.read(self.io, rows.clone())?;
                prev.add(&output)?;
                output = prev;
            }
            dest.write(self.io, rows.start, &output)?;
        }
        Ok(dest)
    }

    fn disk_upsample(&mut self, src: DiskMap, h: usize, w: usize) -> Result<DiskMap> {
        let projection = Filter::read(self, 64, 64, 1)?;
        let resize = Bilinear::dimensions(src.image.height, src.image.width, h, w)?;
        let dest = DiskMap::new(3, 0, 64, h, w);
        for rows in bands(h) {
            let resized = src.resize(self.io, &resize, rows.clone(), w)?;
            let projected = projection.point(self.io, &resized)?;
            dest.write(self.io, rows.start, &projected)?;
        }
        Ok(dest)
    }

    fn disk_output(&mut self, src: DiskMap, h: usize, w: usize) -> Result<Map> {
        let hidden = DiskMap::new(3, 0, 32, 8 * h, 8 * w);
        {
            let projection = Filter::read(self, 64, 64, 1)?;
            let reduce = Filter::read(self, 64, 32, 3)?;
            let shape = Image {
                channels: 64,
                ..hidden.image
            };
            let resize =
                Bilinear::dimensions(src.image.height, src.image.width, shape.height, shape.width)?;
            for rows in bands(shape.height) {
                let needed = reduce.input_rows(shape, rows.clone())?;
                let resized = src.resize(self.io, &resize, needed, shape.width)?;
                let projected = projection.point(self.io, &resized)?;
                drop(resized);
                let band = reduce.band(self.io, shape, rows.clone(), &projected)?;
                hidden.write(self.io, rows.start, &band)?;
            }
        }
        let predict = Filter::read(self, 32, 32, 3)?;
        let project = Filter::read(self, 32, 1, 1)?;
        let shape = Image {
            channels: 32,
            height: PATCH * h,
            width: PATCH * w,
        };
        let resize = Bilinear::dimensions(
            hidden.image.height,
            hidden.image.width,
            shape.height,
            shape.width,
        )?;
        let mut depth = Map::new(1, shape.height, shape.width)?;
        for rows in bands(shape.height) {
            let needed = predict.input_rows(shape, rows.clone())?;
            let resized = hidden.resize(self.io, &resize, needed, shape.width)?;
            let mut band = predict.band(self.io, shape, rows.clone(), &resized)?;
            drop(resized);
            band.relu();
            let result = project.point(self.io, &band)?;
            depth.data[rows.start * shape.width..rows.end * shape.width]
                .copy_from_slice(&result.data);
        }
        Ok(depth)
    }

    /// After the last tap is read, file 3 can hold an upsampled feature
    /// map. File 4 is the skip pyramid. Files 5 and 6 alternate fusion operands.
    pub(super) fn disk_head(&mut self, h: usize, w: usize, pyramid: &Pyramid) -> Result<Map> {
        let mut skips = Vec::new();
        skips.try_reserve_exact(4).map_err(|_| Error::Memory)?;
        let mut base = 0;
        for stage in 0..4 {
            let mut local = None;
            let (mut block, tap) = pyramid.block(self.io, stage, &mut local)?;
            let skip = if stage < 2 {
                block.disk_reassemble(tap, 4 >> stage, base)?
            } else {
                let map = DiskMap::new(4, base, 64, tap.image.height, tap.image.width);
                map.write(block.io, 0, tap)?;
                map
            };
            if block.pos != block.end {
                return Err(Error::Format);
            }
            base = skip.offset(skip.image.height);
            skips.push(skip);
        }
        let mut fused = skips.pop().ok_or(Error::Shape)?;
        loop {
            fused = self.disk_residual(fused, None, 6)?;
            let Some(skip) = skips.pop() else {
                return self.disk_output(fused, h, w);
            };
            fused = self.disk_upsample(fused, skip.image.height, skip.image.width)?;
            fused = self.disk_residual(skip, Some(fused), 5)?;
        }
    }
}
