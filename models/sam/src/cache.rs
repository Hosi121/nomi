//! Lossless FastSAM masks, ordered by proposal priority. Only pixels
//! near a proposal's crop can be set. Store those rows at one bit per
//! pixel with a byte-aligned horizontal origin.
use super::{
    Error, ModelIo, Vec, filled,
    mask::{MAX_MASKS, check_points},
    valid_side, word,
};
use core::ops::Range;
use nomi_model_io::CACHE_FILE;

const MAGIC: &[u8; 8] = b"SAMMSK01";
const HEADER: usize = 20;

/// A point-query index for one image. No model or prototype tensors
/// are needed to answer additional clicks, including after a restart.
pub struct MaskCache {
    side: usize,
    // Left byte, top row, bytes per row, number of rows.
    windows: Vec<[u16; 4]>,
    bits: Vec<u8>,
}

/// Borrowed crop of a selected mask. Pixels outside this rectangle are zero.
/// The left and right edges are rounded out to whole bytes.
#[derive(Clone, Copy)]
pub struct MaskView<'a> {
    x: usize,
    y: usize,
    row_bytes: usize,
    bits: &'a [u8],
}

impl<'a> MaskView<'a> {
    /// [left, top, width, height] in image pixels.
    pub fn crop(self) -> [usize; 4] {
        [
            self.x,
            self.y,
            self.row_bytes * 8,
            self.bits.len() / self.row_bytes,
        ]
    }

    /// Top to bottom, with the leftmost pixel in the low bit of each byte.
    pub fn rows(self) -> core::slice::ChunksExact<'a, u8> {
        self.bits.chunks_exact(self.row_bytes)
    }

    /// Test a pixel in the original image coordinate system.
    pub fn contains(self, [x, y]: [u32; 2]) -> bool {
        let x = (x as usize).wrapping_sub(self.x);
        let y = (y as usize).wrapping_sub(self.y);
        x / 8 < self.row_bytes
            && y < self.bits.len() / self.row_bytes
            && self.bits[y * self.row_bytes + x / 8] & (1 << (x % 8)) != 0
    }
}

impl MaskCache {
    pub(super) fn new(side: usize) -> Self {
        Self {
            side,
            windows: Vec::new(),
            bits: Vec::new(),
        }
    }

    /// Append one candidate. If every positive pixel was covered by an
    /// earlier candidate, no point could ever select this mask. For a
    /// reachable candidate we must keep even the overlapping pixels.
    pub(super) fn append(
        &mut self,
        covered: &mut [u8],
        xs: Range<usize>,
        ys: Range<usize>,
        mut pixel: impl FnMut(usize, usize) -> bool,
    ) -> Result<(), Error> {
        let left = xs.start / 8;
        let width = xs.end.div_ceil(8) - left;
        let offset = self.bits.len();
        self.bits
            .try_reserve(width * ys.len())
            .map_err(|_| Error::Memory)?;
        let mut visible = false;
        for y in ys.clone() {
            let row = y * (self.side / 8) + left;
            for (i, prev) in covered[row..][..width].iter_mut().enumerate() {
                let mut byte = 0;
                for bit in 0..8 {
                    byte |= u8::from(pixel((left + i) * 8 + bit, y)) << bit;
                }
                visible |= byte & !*prev != 0;
                *prev |= byte;
                self.bits.push(byte);
            }
        }
        if visible {
            self.windows.try_reserve(1).map_err(|_| Error::Memory)?;
            self.windows
                .push([left as u16, ys.start as u16, width as u16, ys.len() as u16]);
        } else {
            self.bits.truncate(offset);
        }
        Ok(())
    }

    /// The side in pixels, also the row stride of a returned binary mask.
    pub fn side(&self) -> usize {
        self.side
    }

    /// Borrow the first matching mask without allocating, copying pixels
    /// or reading storage. A valid background point returns `Ok(None)`.
    pub fn select(&self, point: [u32; 2]) -> Result<Option<MaskView<'_>>, Error> {
        if point.iter().any(|&x| x as usize >= self.side) {
            return Err(Error::Format);
        }
        let mut bits = self.bits.as_slice();
        for window in &self.windows {
            let [left, top, width, height] = window.map(usize::from);
            let (current, rest) = bits.split_at(width * height);
            bits = rest;
            let view = MaskView {
                x: 8 * left,
                y: top,
                row_bytes: width,
                bits: current,
            };
            if view.contains(point) {
                return Ok(Some(view));
            }
        }
        Ok(None)
    }

    /// Fill a caller-owned side × side binary byte mask. This makes no allocations.
    pub fn predict_into(&self, point: [u32; 2], mask: &mut [u8]) -> Result<(), Error> {
        if mask.len() != self.side * self.side {
            return Err(Error::Shape);
        }
        let selected = self.select(point)?;
        mask.fill(0);
        if let Some(view) = selected {
            for (dy, src) in view.rows().enumerate() {
                let first = (view.y + dy) * self.side + view.x;
                for (dst, &value) in mask[first..][..8 * src.len()].chunks_exact_mut(8).zip(src) {
                    for (bit, v) in dst.iter_mut().enumerate() {
                        *v = (value >> bit) & 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Write the first matching mask for each point to file 2 in input order.
    pub fn predict_many(
        &self,
        io: &mut impl ModelIo,
        points: &[[u32; 2]],
        offset: u64,
    ) -> Result<(), Error> {
        let side = self.side;
        let stride = check_points(side, points, offset)?;
        io.phase(c"point_masks");
        let mut mask = filled(side * side, 0u8)?;
        for (i, &point) in points.iter().enumerate() {
            self.predict_into(point, &mut mask)?;
            io.write(2, offset + i as u64 * stride, &mask)?;
        }
        Ok(())
    }

    /// Write a single mask without reading any input files.
    pub fn predict(
        &self,
        io: &mut impl ModelIo,
        point: [u32; 2],
        offset: u64,
    ) -> Result<(), Error> {
        self.predict_many(io, &[point], offset)
    }

    fn fields(&self) -> [&[u8]; 2] {
        [bytemuck::cast_slice(&self.windows), &self.bits]
    }

    fn header(&self) -> [u8; HEADER] {
        let mut bytes = [0; HEADER];
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..12].copy_from_slice(&(self.side() as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&(self.windows.len() as u32).to_le_bytes());
        // FNV-1a detects accidental damage or a mix-up between two images.
        let mut hash = 0x811c9dc5_u32;
        for field in core::iter::once(&bytes[..16]).chain(self.fields()) {
            for &b in field {
                hash = (hash ^ u32::from(b)).wrapping_mul(0x01000193);
            }
        }
        bytes[16..].copy_from_slice(&hash.to_le_bytes());
        bytes
    }

    /// Exact number of bytes written by `save`, including the header.
    pub fn serialized_size(&self) -> usize {
        HEADER + self.fields().iter().map(|v| v.len()).sum::<usize>()
    }

    /// Store this predictor in output file 2. Keep the returned checksum
    /// with the image and checkpoint identity for later calls to `load`.
    pub fn save(&self, io: &mut impl ModelIo) -> Result<u32, Error> {
        io.phase(c"cache_write");
        let header = self.header();
        let mut offset = 0;
        for bytes in core::iter::once(header.as_slice()).chain(self.fields()) {
            if !bytes.is_empty() {
                io.write(2, offset, bytes)?;
                offset += bytes.len() as u64;
            }
        }
        Ok(word(&header, 16) as u32)
    }

    /// Restore a saved predictor from the read-only cache file. The
    /// checksum guards against accidental substitution. It is non-cryptographic.
    pub fn load(io: &mut impl ModelIo, key: u32) -> Result<Self, Error> {
        io.phase(c"cache_read");
        let mut header = [0; HEADER];
        io.read(CACHE_FILE, 0, &mut header)?;
        let side = word(&header, 8);
        let count = word(&header, 12);
        if !cfg!(target_endian = "little")
            || &header[..8] != MAGIC
            || !valid_side(side)
            || count > MAX_MASKS
            || word(&header, 16) as u32 != key
        {
            return Err(Error::Format);
        }
        let mut windows = filled(count, [0u16; 4])?;
        let at = HEADER + 8 * count;
        if !windows.is_empty() {
            io.read(
                CACHE_FILE,
                HEADER as u64,
                bytemuck::cast_slice_mut(&mut windows),
            )?;
        }
        // Bound every window before sizing the allocation. At most 300
        // windows of 640 x 640 bits fit in the supported geometry.
        let mut size = 0;
        for window in &windows {
            let [x, y, w, h] = window.map(usize::from);
            if w == 0 || h == 0 || x + w > side / 8 || y + h > side {
                return Err(Error::Format);
            }
            size += w * h;
        }
        if io.len(CACHE_FILE)? != (at + size) as u64 {
            return Err(Error::Format);
        }
        let mut bits = filled(size, 0u8)?;
        if !bits.is_empty() {
            io.read(CACHE_FILE, at as u64, &mut bits)?;
        }
        let cache = Self {
            side,
            windows,
            bits,
        };
        if cache.header() != header {
            return Err(Error::Format);
        }
        Ok(cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Predictor, Tensor};
    use alloc::{vec, vec::Vec};

    #[derive(Default)]
    struct Files {
        request: Vec<u8>,
        cache: Vec<u8>,
        output: Vec<u8>,
    }

    impl Files {
        fn bytes(&self, file: u32) -> &[u8] {
            match file {
                1 => &self.request,
                CACHE_FILE => &self.cache,
                _ => panic!("unexpected access to file {file}"),
            }
        }
    }

    impl ModelIo for Files {
        fn len(&mut self, file: u32) -> Result<u64, Error> {
            Ok(self.bytes(file).len() as u64)
        }
        fn read(&mut self, file: u32, offset: u64, out: &mut [u8]) -> Result<(), Error> {
            let i = offset as usize;
            out.copy_from_slice(self.bytes(file).get(i..i + out.len()).ok_or(Error::Io)?);
            Ok(())
        }
        fn write(&mut self, file: u32, offset: u64, data: &[u8]) -> Result<(), Error> {
            assert_eq!(file, 2);
            let i = offset as usize;
            self.output.resize(self.output.len().max(i + data.len()), 0);
            self.output[i..i + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    fn image() -> Predictor {
        let mut proto = Tensor::new(32, 8).unwrap();
        proto.values[..64].fill(1.);
        let mut coeff = [0.; 32];
        coeff[0] = 1.;
        Predictor {
            proto,
            boxes: vec![[0., 0., 12., 12.], [4., 4., 20., 24.]],
            coefficients: vec![coeff; 2],
        }
    }

    #[test]
    fn later_clicks_only_need_the_saved_image() {
        let mut io = Files::default();
        let image = image();
        let masks = image.pack_masks().unwrap();
        let key = masks.save(&mut io).unwrap();
        io.cache = core::mem::take(&mut io.output);
        assert_eq!(io.cache.len(), masks.serialized_size());
        let points = [[31, 31], [5, 5], [16, 17], [5, 5]];
        for (i, &point) in points.iter().enumerate() {
            image.predict(&mut io, point, (1024 * i) as u64).unwrap();
        }
        let expected = core::mem::take(&mut io.output);
        assert_eq!(expected.len(), 4096);
        assert_eq!(expected[..1024], [0; 1024]);
        assert_eq!(expected[1024], 1);
        assert_eq!(expected[2048], 0);
        assert_eq!(expected[2048 + 32 * 17 + 16], 1);
        assert_eq!(expected[1024..2048], expected[3072..]);

        io.request.extend_from_slice(b"SAMDEC01");
        io.request
            .extend_from_slice(bytemuck::cast_slice(&[32, 4, key]));
        io.request.extend_from_slice(bytemuck::cast_slice(&points));
        crate::run(&mut io).unwrap();
        assert_eq!(io.output, expected);
        io.output.clear();
        io.request[16] ^= 1;
        assert_eq!(crate::run(&mut io), Err(Error::Format));
        io.request[16] ^= 1;
        io.request[8] = 64;
        assert_eq!(crate::run(&mut io), Err(Error::Format));
        io.request[8] = 32;
        io.request[20] = 32;
        assert_eq!(crate::run(&mut io), Err(Error::Format));
        assert!(io.output.is_empty());
    }

    #[test]
    fn borrowed_crop_preserves_coordinates_bit_order_and_misses() {
        let mut cache = MaskCache::new(32);
        cache
            .append(&mut [0; 128], 9..20, 4..6, |x, y| {
                matches!((x, y), (9, 4) | (15, 4) | (19, 5))
            })
            .unwrap();
        let view = cache.select([19, 5]).unwrap().unwrap();
        assert_eq!(view.crop(), [8, 4, 16, 2]);
        assert_eq!(view.rows().collect::<Vec<_>>(), [&[130, 0], &[0, 8]]);
        let mut expanded = [0xff; 1024];
        cache.predict_into([9, 4], &mut expanded).unwrap();
        for (i, &v) in expanded.iter().enumerate() {
            assert_eq!(
                v,
                u8::from(view.contains([(i % 32) as u32, (i / 32) as u32]))
            );
        }
        assert!(!view.contains([u32::MAX, u32::MAX]));
        assert!(cache.select([8, 4]).unwrap().is_none());
        assert!(matches!(cache.select([32, 0]), Err(Error::Format)));
        assert_eq!(
            cache.predict_into([9, 4], &mut expanded[..1023]),
            Err(Error::Shape)
        );
        assert_eq!(
            cache.predict_into([32, 4], &mut expanded),
            Err(Error::Format)
        );
        assert_eq!(expanded[4 * 32 + 9], 1);
        cache.predict_into([0, 0], &mut expanded).unwrap();
        assert_eq!(expanded, [0; 1024]);
    }

    #[test]
    fn every_point_keeps_the_entire_first_matching_mask() {
        let mut image = image();
        // The first two masks overlap, and the third one is fully hidden.
        image.boxes.push([0., 0., 8., 8.]);
        image.coefficients.push(image.coefficients[0]);
        let masks = image.pack_masks().unwrap();
        assert_eq!(masks.windows.len(), 2);
        let points: Vec<_> = (0..1024).map(|i| [i % 32, i / 32]).collect();
        let mut io = Files::default();
        image.predict_many(&mut io, &points, 7).unwrap();
        let reference = core::mem::take(&mut io.output);
        masks.predict_many(&mut io, &points, 7).unwrap();
        assert_eq!(io.output.len(), 7 + 1024 * 1024);
        assert!(io.output == reference);
        assert_eq!(masks.predict(&mut io, [32, 0], 0), Err(Error::Format));
        assert_eq!(masks.predict(&mut io, [0, 0], u64::MAX), Err(Error::Shape));
    }

    #[test]
    fn reject_corruption_and_invalid_requests_before_writing() {
        let mut io = Files::default();
        let mut image = image();
        let masks = image.pack_masks().unwrap();
        let key = masks.save(&mut io).unwrap();
        io.cache = core::mem::take(&mut io.output);
        for i in [0, 8, 12, 16, HEADER, HEADER + 32, io.cache.len() - 1] {
            io.cache[i] ^= 1;
            assert!(matches!(MaskCache::load(&mut io, key), Err(Error::Format)));
            io.cache[i] ^= 1;
        }
        io.cache.pop();
        assert!(matches!(MaskCache::load(&mut io, key), Err(Error::Format)));
        assert_eq!(image.predict_many(&mut io, &[], 0), Err(Error::Format));
        assert_eq!(image.predict(&mut io, [0, 32], 0), Err(Error::Format));
        assert_eq!(image.predict(&mut io, [0, 0], u64::MAX), Err(Error::Shape));
        assert!(io.output.is_empty());

        image.boxes.clear();
        image.coefficients.clear();
        let masks = image.pack_masks().unwrap();
        let key = masks.save(&mut io).unwrap();
        io.cache = core::mem::take(&mut io.output);
        MaskCache::load(&mut io, key)
            .unwrap()
            .predict(&mut io, [0, 0], 0)
            .unwrap();
        assert_eq!(io.output, [0; 1024]);
    }
}
