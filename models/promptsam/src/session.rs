//! Keep image features in memory or on storage for subsequent prompts.
use super::{
    Error, ModelIo, Result, decoder, encoder,
    layers::{Features, Model},
    word,
};
pub use decoder::Point;

const CACHE_HEADER: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backbone {
    Tiny,
    Small,
}

impl Backbone {
    fn width(self) -> usize {
        match self {
            Self::Tiny => 192,
            Self::Small => 384,
        }
    }

    fn cache_magic(self) -> &'static [u8; 8] {
        match self {
            Self::Tiny => b"ESAMEMB1",
            Self::Small => b"ESAMEMS1",
        }
    }
}

fn model_bounds(io: &mut impl ModelIo) -> Result<(Backbone, u64, u64)> {
    if !cfg!(target_endian = "little") {
        return Err(Error::Format);
    }
    let mut header = [0u8; 16];
    io.read(0, 0, &mut header)?;
    let decoder_at = word(&header, 8) as u64;
    let model_size = word(&header, 12) as u64;
    let backbone = match &header[..8] {
        b"EFFSAMT1" => Backbone::Tiny,
        b"EFFSAMS1" => Backbone::Small,
        _ => return Err(Error::Format),
    };
    if model_size != io.len(0)? || !(16..model_size).contains(&decoder_at) {
        return Err(Error::Format);
    }
    Ok((backbone, decoder_at, model_size))
}

#[derive(Clone, Copy)]
pub(super) struct Dimensions {
    pub width: usize,
    pub height: usize,
    pub side: usize,
}
impl Dimensions {
    pub fn new(width: usize, height: usize, side: usize) -> Result<Self> {
        let n = width.checked_mul(height).ok_or(Error::Shape)?;
        if !(1..=1 << 20).contains(&n) || !(64..=1024).contains(&side) || !side.is_multiple_of(16) {
            return Err(Error::Shape);
        }
        Ok(Self {
            width,
            height,
            side,
        })
    }
    pub fn pixels(self) -> usize {
        self.width * self.height
    }
    pub fn grid(self) -> usize {
        self.side / 16
    }
    pub fn bytes_per_query(self) -> usize {
        12 + 3 * self.pixels().div_ceil(8)
    }
}

// Non-cryptographic integrity check over little-endian payload bytes. The
// cache magic identifies the checkpoint and CHW layout used by prepare.py.
fn checksum(bytes: &[u8]) -> u32 {
    bytes.iter().fold(2166136261u32, |hash, &b| {
        (hash ^ u32::from(b)).wrapping_mul(16777619)
    })
}

/// FP32 image features and their original coordinate system. Encoding needs no
/// prompt. Keep this value for future clicks on the same image, or call save.
pub struct EncodedImage {
    pub(super) dims: Dimensions,
    features: Features,
    backbone: Backbone,
}

impl EncodedImage {
    pub fn encode(
        io: &mut impl ModelIo,
        rgb888: &[u8],
        width: usize,
        height: usize,
        side: usize,
    ) -> Result<Self> {
        let dims = Dimensions::new(width, height, side)?;
        if rgb888.len() != dims.pixels() * 3 {
            return Err(Error::Shape);
        }
        let (backbone, decoder_at, _) = model_bounds(io)?;
        let mut model = Model::new(io, 16, decoder_at)?;
        let features = encoder::encode(&mut model, rgb888, width, height, side, backbone.width())?;
        if model.position != decoder_at {
            return Err(Error::Format);
        }
        Ok(Self {
            dims,
            features,
            backbone,
        })
    }

    /// Number of bytes written by save, including its versioned geometry header.
    pub fn serialized_size(&self) -> usize {
        CACHE_HEADER + 4 * self.features.values.len()
    }

    /// Store this checkpoint-specific cache at an arbitrary I/O offset.
    pub fn save(&self, io: &mut impl ModelIo, file: u32, offset: u64) -> Result<()> {
        let data = bytemuck::cast_slice(&self.features.values);
        offset
            .checked_add(self.serialized_size() as u64)
            .ok_or(Error::Shape)?;
        let mut header = [0u8; CACHE_HEADER];
        header[..8].copy_from_slice(self.backbone.cache_magic());
        for (word, field) in header[8..].chunks_exact_mut(4).zip([
            self.dims.width as u32,
            self.dims.height as u32,
            self.dims.side as u32,
            checksum(data),
        ]) {
            word.copy_from_slice(&field.to_le_bytes());
        }
        io.write(file, offset, &header)?;
        io.write(file, offset + CACHE_HEADER as u64, data)
    }

    /// Reload a saved embedding without the source photograph or an encoder pass.
    pub fn load(io: &mut impl ModelIo, file: u32, offset: u64) -> Result<Self> {
        if !cfg!(target_endian = "little") {
            return Err(Error::Format);
        }
        let mut header = [0u8; CACHE_HEADER];
        io.read(file, offset, &mut header)?;
        let backbone = [Backbone::Tiny, Backbone::Small]
            .into_iter()
            .find(|kind| header[..8] == *kind.cache_magic())
            .ok_or(Error::Format)?;
        let dims = Dimensions::new(word(&header, 8), word(&header, 12), word(&header, 16))?;
        let grid = dims.grid();
        let end = offset
            .checked_add((CACHE_HEADER + grid * grid * 256 * 4) as u64)
            .ok_or(Error::Shape)?;
        if end > io.len(file)? {
            return Err(Error::Format);
        }
        let mut features = Features::zeros(256, grid * grid)?;
        let data = bytemuck::cast_slice_mut(&mut features.values);
        io.read(file, offset + CACHE_HEADER as u64, data)?;
        if checksum(data) != word(&header, 20) as u32 {
            return Err(Error::Format);
        }
        Ok(Self {
            dims,
            features,
            backbone,
        })
    }
}

/// Retains image features and their dense position encoding across clicks. Only
/// decoder weights are read while answering a new query.
pub struct Predictor<'a, I> {
    image: EncodedImage,
    prompts: decoder::Prompts,
    model: Model<'a, I>,
    start: u64,
    retained: usize,
}

impl<'a, I: ModelIo> Predictor<'a, I> {
    pub fn new(io: &'a mut I, image: EncodedImage) -> Result<Self> {
        let (backbone, start, end) = model_bounds(io)?;
        if backbone != image.backbone {
            return Err(Error::Format);
        }
        let mut model = Model::new(io, start, end)?;
        model.io.phase(c"prompt_encoder");
        let prompts = decoder::Prompts::load(&mut model, image.dims.grid())?;
        let start = model.position;
        Ok(Self {
            image,
            prompts,
            model,
            start,
            retained: 0,
        })
    }

    /// Retain image-only projections and then as many decoder weights as
    /// fit in this extra heap budget. Returns the number of bytes requested
    /// from the allocator, excluding allocator overhead. Data is populated
    /// during prediction. The model file must remain unchanged for the session.
    ///
    /// Call with zero to release retained data. A failed reservation preserves
    /// the current cache. Replacing one nonempty cache can temporarily need
    /// both allocations. Leave space for the ordinary per-query workspace.
    pub fn reserve_reuse(&mut self, bytes: usize) -> Result<usize> {
        let positions = self.image.features.positions;
        let projection_bytes = decoder::ImageProjections::bytes(positions)?;
        let use_images = bytes >= projection_bytes;
        let image_bytes = if use_images { projection_bytes } else { 0 };
        let weights =
            super::weights::Weights::reserve(self.start, self.model.end, bytes - image_bytes)?;
        let retained = image_bytes + weights.bytes();
        let images = if use_images {
            Some(decoder::ImageProjections::new(positions)?)
        } else {
            None
        };
        self.prompts.reused = images;
        self.model.weights = weights;
        self.retained = retained;
        Ok(retained)
    }

    fn working_ram(&self) -> usize {
        self.model
            .io
            .external_ram_bytes()
            .min(32 << 20)
            .saturating_sub(self.retained)
    }

    pub(super) fn begin_query(&mut self, first: bool) {
        self.model.trace_parts = false;
        self.model
            .io
            .phase(if first { c"first_query" } else { c"next_query" });
    }

    /// Write the three scores and masks for a fresh query at the specified offset.
    pub fn predict(&mut self, points: &[Point], output_offset: u64) -> Result<()> {
        self.predict_many(&[points], output_offset)
    }

    /// Evaluate independent prompts against this image, writing one ordinary
    /// three-mask record per prompt in order. Each microbatch streams the
    /// decoder's matrices once. A later call may use entirely new prompts.
    pub fn predict_many(&mut self, queries: &[&[Point]], output_offset: u64) -> Result<()> {
        if queries.is_empty() {
            return Err(Error::Format);
        }
        let stride = self.image.dims.bytes_per_query() as u64;
        (queries.len() as u64)
            .checked_mul(stride)
            .and_then(|bytes| output_offset.checked_add(bytes))
            .ok_or(Error::Shape)?;
        let mut offset = output_offset;
        for group in queries.chunks(self.batch_capacity()) {
            let padded = super::try_map(group, &mut |points| self.pad(points))?;
            self.predict_padded(&padded, offset)?;
            offset = offset
                .checked_add(group.len() as u64 * stride)
                .ok_or(Error::Shape)?;
        }
        Ok(())
    }

    pub(super) fn pad(&self, points: &[Point]) -> Result<[Point; 6]> {
        let shape = self.image.dims;
        if !(1..=6).contains(&points.len())
            || points.iter().any(|p| {
                !(0. ..shape.width as f32).contains(&p.x)
                    || !(0. ..shape.height as f32).contains(&p.y)
                    || !(0..=3).contains(&p.label)
            })
        {
            return Err(Error::Format);
        }
        let mut padded = [decoder::PAD; 6];
        padded[..points.len()].copy_from_slice(points);
        Ok(padded)
    }

    fn projection_capacity(&self) -> usize {
        let tokens = self.image.features.positions;
        // Shared image features and position encoding have 256 channels each.
        // Each prompt can also own an image state (256), positioned input or
        // residual output (256), and attention projection (128) concurrently.
        // The fixed margins cover the weight tile and sparse-token MLPs.
        let shared = 2 * 256 * tokens * size_of::<f32>() + (256 << 10);
        let per_query = 640 * tokens * size_of::<f32>() + (256 << 10);
        // The largest supported board has 32 MiB. Also bound native callers
        // that use the default, unspecified RAM budget.
        let ram = self.working_ram();
        (ram.saturating_sub(shared) / per_query).max(1)
    }

    pub(super) fn batch_capacity(&self) -> usize {
        let tiled = self.projection_capacity();
        let positions = self.image.features.positions;
        if positions < 1024 {
            return tiled;
        }
        let bytes = positions * size_of::<f32>();
        let ram = self.working_ram();
        // The first shared-image projection retains input and output for all
        // prompts; subsequent layers project one conditioned image at a time.
        let shared = 512 * bytes + (256 << 10);
        let first = ram.saturating_sub(shared) / (384 * bytes + (32 << 10));
        let workspace = 384 * bytes + super::staged::CrossAttention::BYTES;
        let later = ram.saturating_sub(shared + workspace) / (256 * bytes + (32 << 10));
        tiled.max(first.min(later))
    }

    pub(super) fn predict_padded(
        &mut self,
        mut queries: &[[Point; 6]],
        mut offset: u64,
    ) -> Result<()> {
        let shape = self.image.dims;
        let stride = shape.bytes_per_query() as u64;
        offset
            .checked_add(queries.len() as u64 * stride)
            .ok_or(Error::Shape)?;
        let mut batch = queries.len();
        while !queries.is_empty() {
            let n = batch.min(queries.len());
            self.model.position = self.start;
            self.model.phase(c"decoder");
            let stage_weights = n > self.projection_capacity();
            let masks = match decoder::decode(
                &mut self.model,
                &mut self.prompts,
                &self.image.features,
                &queries[..n],
                shape.width,
                shape.height,
                stage_weights,
            ) {
                Err(Error::Memory) if n > 1 => {
                    // No outputs were published. Retry from the first decoder
                    // weight if another application allocation limits this run.
                    batch = n.div_ceil(2);
                    continue;
                }
                other => other?,
            };
            if self.model.position != self.model.end {
                return Err(Error::Format);
            }
            self.model.phase(c"output");
            for m in masks {
                m.write(
                    self.model.io,
                    offset,
                    shape.grid(),
                    shape.width,
                    shape.height,
                )?;
                offset += stride;
            }
            queries = &queries[n..];
        }
        Ok(())
    }

    pub(super) fn io(&mut self) -> &mut I {
        self.model.io
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 16 + 10_240 + (4 << 20);
    struct File;

    impl ModelIo for File {
        fn len(&mut self, _file: u32) -> Result<u64> {
            Ok(END.into())
        }
        fn read(&mut self, file: u32, at: u64, out: &mut [u8]) -> Result<()> {
            assert_eq!(file, 0);
            if at == 0 {
                out[..8].copy_from_slice(b"EFFSAMT1");
                out[8..12].copy_from_slice(&16u32.to_le_bytes());
                out[12..].copy_from_slice(&END.to_le_bytes());
            } else {
                out.fill(0);
            }
            Ok(())
        }
        fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<()> {
            Err(Error::Io)
        }
        fn external_ram_bytes(&self) -> usize {
            8 << 20
        }
    }

    #[test]
    fn reserving_reuse_accounts_for_working_ram_and_can_be_undone() {
        let image = EncodedImage {
            dims: Dimensions::new(64, 64, 64).unwrap(),
            features: Features::zeros(256, 16).unwrap(),
            backbone: Backbone::Tiny,
        };
        let mut file = File;
        let mut p = Predictor::new(&mut file, image).unwrap();
        let capacity = p.batch_capacity();
        let projections = decoder::ImageProjections::bytes(16).unwrap();
        assert_eq!(p.reserve_reuse(11).unwrap(), 8);
        assert!(p.prompts.reused.is_none());
        assert_eq!(p.reserve_reuse(projections).unwrap(), projections);
        assert!(p.prompts.reused.is_some());
        assert_eq!(p.model.weights.bytes(), 0);
        let retained = projections + (4 << 20);
        assert_eq!(p.reserve_reuse(8 << 20).unwrap(), retained);
        assert_eq!(p.working_ram(), (8 << 20) - retained);
        assert!(p.batch_capacity() < capacity);

        // Force a capacity overflow without depending on system memory limits.
        p.model.end = u64::MAX;
        assert_eq!(p.reserve_reuse(usize::MAX), Err(Error::Memory));
        p.model.end = END.into();
        assert!(p.prompts.reused.is_some());
        assert_eq!(p.model.weights.bytes(), 4 << 20);
        assert_eq!(p.working_ram(), (8 << 20) - retained);
        assert_eq!(p.reserve_reuse(0).unwrap(), 0);
        assert!(p.prompts.reused.is_none());
        assert_eq!(p.model.weights.bytes(), 0);
        assert_eq!(p.batch_capacity(), capacity);
    }
}
