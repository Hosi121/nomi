//! Stream an RGB image through the two stride-two stem convolutions.
//! Reuse overlapping camera rows and keep the intermediate in CHW bands.
use super::{CONV, Error, Image, Input, ModelIo, Record, Vec, WeightReader, filled, strips::Bank};
use core::ops::Range;
use nomi_model_io::bands::RowFile;

pub(super) fn eligible(plan: &[Record], last: &[usize]) -> bool {
    let [a, b, ..] = plan else { return false };
    let stride_two = |op: &Record| op[0] == CONV && op[4] == 3 && op[5] == 2;
    stride_two(a)
        && stride_two(b)
        && a[1] == 0
        && b[1] == 1
        && a[3] <= 64
        && b[3] <= 128
        && last[..2] == [1, 2]
}

pub(super) struct RgbRows {
    bytes: Vec<u8>,
    cached: Range<usize>,
}

impl RgbRows {
    pub(super) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cached: 0..0,
        }
    }

    pub(super) fn read(
        &mut self,
        io: &mut impl ModelIo,
        input: &Input,
        rows: Range<usize>,
        dst: &mut [f32],
    ) -> Result<(), Error> {
        let pitch = input.side * 3;
        let n = rows.len() * pitch;
        if rows.is_empty() || rows.end > input.side || dst.len() != n {
            return Err(Error::Shape);
        }
        let kept = if self.cached.contains(&rows.start) {
            let count = self.cached.end.min(rows.end) - rows.start;
            let start = (rows.start - self.cached.start) * pitch;
            self.bytes.copy_within(start..start + count * pitch, 0);
            count
        } else {
            0
        };
        if n > self.bytes.len() {
            self.bytes
                .try_reserve_exact(n - self.bytes.len())
                .map_err(|_| Error::Memory)?;
            self.bytes.resize(n, 0);
        }
        if kept < rows.len() {
            io.read(
                1,
                input.rgb_at + ((rows.start + kept) * pitch) as u64,
                &mut self.bytes[kept * pitch..n],
            )?;
        }
        self.cached = rows;
        for (c, plane) in dst.chunks_exact_mut(n / 3).enumerate() {
            for (value, rgb) in plane.iter_mut().zip(self.bytes[..n].chunks_exact(3)) {
                *value = f32::from(rgb[c]) / 255.;
            }
        }
        Ok(())
    }
}

impl<I: ModelIo> WeightReader<'_, I> {
    pub(super) fn camera_stem(
        &mut self,
        input: &Input,
        ops: &[Record],
        out: RowFile,
    ) -> Result<(), Error> {
        let shape = Image {
            channels: 3,
            height: input.side,
            width: input.side,
        };
        let first = Bank::load(self, 3, ops[0])?;
        let first = first.desc.layer(shape, 0, &first.values)?;
        let middle = first.shape().output();
        let second = Bank::load(self, middle.channels, ops[1])?;
        let second = second.desc.layer(middle, 0, &second.values)?;
        let mut reader = RgbRows::new();
        let mut rgb = Vec::new();
        let mut hidden = Vec::new();
        let n = out.image.channels * out.image.width * super::disk::ROWS.min(out.image.height);
        let mut result = filled(n, 0.)?;
        let mut staging = filled(n, 0.)?;
        for y in (0..out.image.height).step_by(super::disk::ROWS) {
            let rows = y..(y + super::disk::ROWS).min(out.image.height);
            let halo = second
                .shape()
                .input_rows(rows.clone())
                .map_err(|_| Error::Shape)?;
            let source = first
                .shape()
                .input_rows(halo.clone())
                .map_err(|_| Error::Shape)?;
            let rgb = super::disk::resized(&mut rgb, 3 * input.side * source.len())?;
            reader.read(self.io, input, source, rgb)?;
            let band =
                super::disk::resized(&mut hidden, middle.channels * middle.width * halo.len())?;
            first
                .run_band_scheduled(rgb, halo, band, self.io.planes())
                .map_err(|_| Error::Shape)?;
            let result = &mut result[..out.image.channels * out.image.width * rows.len()];
            second
                .run_band_scheduled(band, rows.clone(), result, self.io.planes())
                .map_err(|_| Error::Shape)?;
            out.write(self.io, rows, result, &mut staging)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Camera {
        rgb: Vec<u8>,
        offsets: Vec<Range<usize>>,
    }

    impl ModelIo for Camera {
        fn len(&mut self, _: u32) -> Result<u64, Error> {
            Ok(self.rgb.len() as u64)
        }

        fn read(&mut self, file: u32, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
            assert_eq!(file, 1);
            let range = offset as usize..offset as usize + dst.len();
            dst.copy_from_slice(&self.rgb[range.clone()]);
            self.offsets.push(range);
            Ok(())
        }

        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), Error> {
            Err(Error::Io)
        }
    }

    #[test]
    fn overlapping_rgb_bands_share_all_camera_bytes() {
        let mut camera = Camera {
            rgb: (0..3 * 8 * 8).map(|x| x as u8).collect(),
            offsets: Vec::new(),
        };
        let input = Input {
            side: 8,
            points: Vec::new(),
            rgb_at: 0,
        };
        let mut source = RgbRows::new();
        for rows in [0..5, 3..7, 4..6, 6..8] {
            let mut data = filled(rows.len() * 8 * 3, 0.).unwrap();
            source
                .read(&mut camera, &input, rows.clone(), &mut data)
                .unwrap();
            for (c, plane) in data.chunks_exact(rows.len() * 8).enumerate() {
                for (i, &value) in plane.iter().enumerate() {
                    assert_eq!(
                        value,
                        camera.rgb[(rows.start * 8 + i) * 3 + c] as f32 / 255.
                    );
                }
            }
        }
        // A request wholly inside a preceding band can evict rows beyond its end.
        // Monotone stem windows keep their complete overlap.
        let mut reader = RgbRows::new();
        camera.offsets.clear();
        for rows in [0..5, 3..7, 6..8] {
            let mut data = filled(rows.len() * 8 * 3, 0.).unwrap();
            reader.read(&mut camera, &input, rows, &mut data).unwrap();
        }
        assert_eq!(camera.offsets, [0..120, 120..168, 168..192]);
    }
}
