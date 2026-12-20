//! Bounded-memory Llama weight reads. Matrices are row-major and all offsets
//! are 64-bit so external media can address files larger than the device RAM.
use crate::{
    Error,
    conv::{PlaneExecutor, SerialPlanes},
    llm::{Config, Tensor, Weights},
};

pub const MAGIC: &[u8; 8] = b"NOMILM01";
pub const HEADER_BYTES: usize = 64;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    F32,
    /// 32 symmetric integers per block, one BF16 scale.
    W4,
    W8,
}

impl Precision {
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::Bf16 => (1, 2),
            Self::F32 => (1, 4),
            Self::W4 => (32, 18),
            Self::W8 => (32, 34),
        }
    }
    pub fn tensor(self, t: Tensor) -> Self {
        if matches!(self, Self::W4 | Self::W8)
            && matches!(
                t,
                Tensor::FinalNorm | Tensor::AttentionNorm(_) | Tensor::FfnNorm(_)
            )
        {
            Self::F32
        } else {
            self
        }
    }
    fn row_bytes(self, cols: usize) -> Result<u64, Error> {
        let (n, bytes) = self.block();
        mul(cols.div_ceil(n) as u64, bytes as u64)
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Header {
    pub config: Config,
    pub precision: Precision,
    pub tied: bool,
    pub split_rope: bool,
    pub qkv_bias: bool,
    pub theta: f32,
    pub epsilon: f32,
}

impl Header {
    pub fn encode(self) -> Result<[u8; HEADER_BYTES], Error> {
        self.validate()?;
        let c = self.config;
        let mut h = [0; HEADER_BYTES];
        h[..8].copy_from_slice(MAGIC);
        for (buf, d) in h[8..36].chunks_exact_mut(4).zip([
            c.dim,
            c.hidden,
            c.layers,
            c.heads,
            c.kv_heads,
            c.vocab,
            c.max_context,
        ]) {
            buf.copy_from_slice(
                &u32::try_from(d)
                    .map_err(|_| Error::SizeOverflow)?
                    .to_le_bytes(),
            );
        }
        h[36] = match self.precision {
            Precision::Bf16 => 2,
            Precision::F32 => 4,
            Precision::W4 => 0x14,
            Precision::W8 => 0x18,
        };
        h[37] =
            u8::from(self.tied) | (u8::from(self.split_rope) << 1) | (u8::from(self.qkv_bias) << 2);
        h[40..44].copy_from_slice(&self.theta.to_le_bytes());
        h[44..48].copy_from_slice(&self.epsilon.to_le_bytes());
        Ok(h)
    }
    pub fn decode(h: &[u8; HEADER_BYTES]) -> Result<Self, Error> {
        if &h[..8] != MAGIC || h[37] & !7 != 0 || h[38..40] != [0; 2] || h[48..] != [0; 16] {
            return Err(Error::InvalidModel);
        }
        let u = |i| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        let config = Config {
            dim: u(8) as usize,
            hidden: u(12) as usize,
            layers: u(16) as usize,
            heads: u(20) as usize,
            kv_heads: u(24) as usize,
            vocab: u(28) as usize,
            max_context: u(32) as usize,
        };
        let ans = Self {
            config,
            precision: match h[36] {
                2 => Precision::Bf16,
                4 => Precision::F32,
                0x14 => Precision::W4,
                0x18 => Precision::W8,
                _ => return Err(Error::InvalidModel),
            },
            tied: h[37] & 1 != 0,
            split_rope: h[37] & 2 != 0,
            qkv_bias: h[37] & 4 != 0,
            theta: f32::from_bits(u(40)),
            epsilon: f32::from_bits(u(44)),
        };
        ans.validate()?;
        Ok(ans)
    }
    fn validate(self) -> Result<(), Error> {
        self.config.validate()?;
        if !(self.theta.is_finite()
            && self.theta > 0.
            && self.epsilon.is_finite()
            && self.epsilon > 0.)
        {
            return Err(Error::InvalidModel);
        }
        Ok(())
    }
}

/// The checkpoint stores an embedding, blocks in inference order, a final RMS
/// vector and (only for untied models) the output projection.
pub fn layer_tensors(l: usize) -> [Tensor; 9] {
    [
        Tensor::AttentionNorm(l),
        Tensor::Query(l),
        Tensor::Key(l),
        Tensor::Value(l),
        Tensor::AttentionOut(l),
        Tensor::FfnNorm(l),
        Tensor::Gate(l),
        Tensor::Up(l),
        Tensor::Down(l),
    ]
}

#[derive(Debug, Copy, Clone)]
pub struct Region {
    pub offset: u64,
    pub rows: usize,
    pub cols: usize,
}

impl Region {
    // A partial first row still goes through read_at. All absolute positions
    // stay 64-bit even on devices with a 32-bit address space.
    fn resident_rows(self, size: u64, stride: u64, tail: &[u8]) -> Result<(usize, &[u8]), Error> {
        let base = size.checked_sub(tail.len() as u64).ok_or(Error::Length)?;
        let pending = if self.offset >= base {
            0
        } else {
            (base - self.offset).div_ceil(stride)
        };
        if pending >= self.rows as u64 {
            return Ok((self.rows, &[]));
        }
        let offset = add(self.offset, mul(pending, stride)?)? - base;
        let len = mul(self.rows as u64 - pending, stride)?;
        let start = usize::try_from(offset).map_err(|_| Error::SizeOverflow)?;
        let len = usize::try_from(len).map_err(|_| Error::SizeOverflow)?;
        let rows = tail
            .get(start..)
            .and_then(|s| s.get(..len))
            .ok_or(Error::Length)?;
        Ok((pending as usize, rows))
    }
}

pub struct Layout {
    header: Header,
    first_block: u64,
    within: [u64; 10],
    block_bytes: u64,
    final_norm: u64,
    classifier: u64,
    size: u64,
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::SizeOverflow)
}
fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::SizeOverflow)
}

impl Layout {
    pub fn new(header: Header) -> Result<Self, Error> {
        header.validate()?;
        let c = header.config;
        let embed = mul(c.vocab as u64, header.precision.row_bytes(c.dim)?)?;
        let first_block = add(HEADER_BYTES as u64, embed)?;
        let mut within = [0; 10];
        for (i, t) in layer_tensors(0).into_iter().enumerate() {
            let (_, _, rows, cols) = Self::dims(c, t);
            within[i + 1] = add(
                within[i],
                mul(rows as u64, header.precision.tensor(t).row_bytes(cols)?)?,
            )?;
        }
        let block_bytes = if header.qkv_bias {
            add(
                within[9],
                mul(4, add(c.dim as u64, mul(2, c.kv() as u64)?)?)?,
            )?
        } else {
            within[9]
        };
        let final_norm = add(first_block, mul(block_bytes, c.layers as u64)?)?;
        let end = add(
            final_norm,
            header
                .precision
                .tensor(Tensor::FinalNorm)
                .row_bytes(c.dim)?,
        )?;
        let (classifier, size) = if header.tied {
            (HEADER_BYTES as u64, end)
        } else {
            (end, add(end, embed)?)
        };
        Ok(Self {
            header,
            first_block,
            within,
            block_bytes,
            final_norm,
            classifier,
            size,
        })
    }
    fn dims(c: Config, t: Tensor) -> (usize, usize, usize, usize) {
        let (d, k, h) = (c.dim, c.kv(), c.hidden);
        match t {
            Tensor::Embedding | Tensor::Classifier => (0, 0, c.vocab, d),
            Tensor::FinalNorm => (0, 0, 1, d),
            Tensor::AttentionNorm(l) => (l, 0, 1, d),
            Tensor::Query(l) => (l, 1, d, d),
            Tensor::Key(l) => (l, 2, k, d),
            Tensor::Value(l) => (l, 3, k, d),
            Tensor::AttentionOut(l) => (l, 4, d, d),
            Tensor::FfnNorm(l) => (l, 5, 1, d),
            Tensor::Gate(l) => (l, 6, h, d),
            Tensor::Up(l) => (l, 7, h, d),
            Tensor::Down(l) => (l, 8, d, h),
        }
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    /// External weight payload read by one ordinary decode step with a full
    /// vocabulary projection. Excludes opening the header, tokenizer and KV.
    pub fn decode_read_bytes(&self) -> Result<u64, Error> {
        let embedding_row = self.header.precision.row_bytes(self.header.config.dim)?;
        // With tied embeddings the complete table is read by the classifier.
        // Otherwise only the selected input row of the initial table is used.
        let start = if self.header.tied {
            HEADER_BYTES as u64
        } else {
            self.first_block
        };
        add(self.size - start, embedding_row)
    }
    pub fn header(&self) -> Header {
        self.header
    }
    /// Qwen2 stores three FP32 bias vectors after each layer's matrices.
    pub fn bias_region(&self, t: Tensor) -> Result<Option<Region>, Error> {
        if !self.header.qkv_bias {
            return Ok(None);
        }
        let c = self.header.config;
        let (layer, prior, cols) = match t {
            Tensor::Query(l) => (l, 0, c.dim),
            Tensor::Key(l) => (l, c.dim as u64, c.kv()),
            Tensor::Value(l) => (l, c.dim as u64 + c.kv() as u64, c.kv()),
            _ => return Ok(None),
        };
        if layer >= c.layers {
            return Err(Error::InvalidShape);
        }
        let offset =
            self.first_block + layer as u64 * self.block_bytes + self.within[9] + prior * 4;
        Ok(Some(Region {
            offset,
            rows: 1,
            cols,
        }))
    }

    pub fn region(&self, t: Tensor) -> Result<Region, Error> {
        let (l, i, rows, cols) = Self::dims(self.header.config, t);
        if l >= self.header.config.layers {
            return Err(Error::InvalidShape);
        }
        let offset = match t {
            Tensor::Embedding => HEADER_BYTES as u64,
            Tensor::Classifier => self.classifier,
            Tensor::FinalNorm => self.final_norm,
            _ => self.first_block + l as u64 * self.block_bytes + self.within[i],
        };
        Ok(Region { offset, rows, cols })
    }
}

/// Fill the complete destination from a byte address. A short read is an error.
pub trait ReadAt {
    /// Expose the last bytes of the same checkpoint as `read_at`. Complete
    /// projection rows in this slice can run directly on the supplied executor.
    /// All other reads, including a row crossing the boundary, use `read_at`.
    fn resident_tail(&self) -> Option<(&[u8], &dyn PlaneExecutor)> {
        None
    }

    /// Account for bytes consumed without `read_at`, on the calling task.
    fn resident_progress(&self, _bytes: usize) {}

    /// Opt in to BF16 projection over complete rows. The caller reads each
    /// tile. Workers access only memory. With overlap enabled a worker
    /// can consume the previous tile while the caller reads the next one.
    fn projection_executor(&self) -> Option<&dyn PlaneExecutor> {
        None
    }

    fn read_at(&mut self, offset: u64, dest: &mut [u8]) -> Result<(), Error>;

    /// Read the new tile, then project a disjoint part of the previous
    /// tile on the caller while the worker finishes its part. Both jobs
    /// borrow only the preceding tile, and must join before returning.
    fn read_and_share(
        &mut self,
        offset: u64,
        dest: &mut [u8],
        remote: &mut (dyn FnMut() + Send),
        local: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        self.read_while(offset, dest, remote)?;
        local();
        Ok(())
    }

    /// Split the caller's I/O buffer into two alternating weight tiles.
    /// Leave this disabled for synchronous readers and small transfers.
    fn overlap_reads(&self) -> bool {
        false
    }

    /// Read the next tile on the calling task. Run `consume` exactly once
    /// on the previous tile and join it before returning, even on error.
    /// Neither the reader nor a borrowed output may escape this call.
    fn read_while(
        &mut self,
        offset: u64,
        dest: &mut [u8],
        consume: &mut (dyn FnMut() + Send),
    ) -> Result<(), Error> {
        consume();
        self.read_at(offset, dest)
    }
}

/// Read a checkpoint whose last `tail.len()` bytes are already resident.
/// Only the portion before the resident range is requested from storage.
pub fn read_cached_tail(
    reader: &mut impl ReadAt,
    file_bytes: u64,
    tail: &[u8],
    offset: u64,
    dest: &mut [u8],
) -> Result<(), Error> {
    let start = file_bytes
        .checked_sub(tail.len() as u64)
        .ok_or(Error::Length)?;
    if offset > file_bytes || dest.len() as u64 > file_bytes - offset {
        return Err(Error::Length);
    }
    let from_file = start.saturating_sub(offset).min(dest.len() as u64) as usize;
    let (stored, resident) = dest.split_at_mut(from_file);
    if !stored.is_empty() {
        reader.read_at(offset, stored)?;
    }
    if !resident.is_empty() {
        let at = offset.saturating_sub(start) as usize;
        resident.copy_from_slice(&tail[at..at + resident.len()]);
    }
    Ok(())
}

enum Storage<'a, R> {
    Stream { reader: R, buffer: &'a mut [u8] },
    Mapped(&'a [u8]),
}

impl ReadAt for &[u8] {
    fn read_at(&mut self, offset: u64, dest: &mut [u8]) -> Result<(), Error> {
        let start = usize::try_from(offset).map_err(|_| Error::SizeOverflow)?;
        let data = self
            .get(start..)
            .and_then(|r| r.get(..dest.len()))
            .ok_or(Error::Length)?;
        dest.copy_from_slice(data);
        Ok(())
    }
}

pub struct StreamWeights<'a, R, E = SerialPlanes> {
    executor: E,
    layout: Layout,
    storage: Storage<'a, R>,
}

/// Access packed flash/ROM weights in place, with no read buffer.
pub type MappedWeights<'a, E = SerialPlanes> = StreamWeights<'a, &'a [u8], E>;
impl<'a> MappedWeights<'a> {
    pub fn mapped(data: &'a [u8]) -> Result<Self, Error> {
        Self::mapped_scheduled(data, SerialPlanes)
    }
    /// Schedule independent rows of each mapped projection. All readers,
    /// token callbacks and batched prefill remain on the inference task.
    pub fn mapped_scheduled<E: PlaneExecutor>(
        data: &'a [u8],
        executor: E,
    ) -> Result<MappedWeights<'a, E>, Error> {
        let h = data.first_chunk::<HEADER_BYTES>().ok_or(Error::Length)?;
        let layout = Layout::new(Header::decode(h)?)?;
        if layout.size() != data.len() as u64 {
            return Err(Error::Length);
        }
        Ok(StreamWeights {
            layout,
            executor,
            storage: Storage::Mapped(data),
        })
    }
}

impl<'a, R: ReadAt> StreamWeights<'a, R> {
    pub fn open(mut reader: R, size: u64, buffer: &'a mut [u8]) -> Result<Self, Error> {
        let mut raw = [0; HEADER_BYTES];
        reader.read_at(0, &mut raw)?;
        let layout = Layout::new(Header::decode(&raw)?)?;
        if layout.size() != size {
            return Err(Error::Length);
        }
        if reader
            .resident_tail()
            .is_some_and(|(tail, _)| tail.len() as u64 > size)
        {
            return Err(Error::Length);
        }
        let width = layout.header.precision.block().1;
        if buffer.len() < width {
            return Err(Error::ScratchTooSmall { required: width });
        }
        Ok(Self {
            layout,
            storage: Storage::Stream { reader, buffer },
            executor: SerialPlanes,
        })
    }
}

impl<R: ReadAt, E: PlaneExecutor> StreamWeights<'_, R, E> {
    fn chunks(
        &mut self,
        offset: u64,
        bytes: u64,
        unit: usize,
        mut f: impl FnMut(&[u8]) + Send,
    ) -> Result<(), Error> {
        let (reader, buffer) = match &mut self.storage {
            Storage::Mapped(data) => {
                let off = usize::try_from(offset).map_err(|_| Error::SizeOverflow)?;
                let n = usize::try_from(bytes).map_err(|_| Error::SizeOverflow)?;
                f(data
                    .get(off..)
                    .and_then(|r| r.get(..n))
                    .ok_or(Error::Length)?);
                return Ok(());
            }
            Storage::Stream { reader, buffer } => (reader, buffer),
        };
        Self::stream_chunks(reader, buffer, offset, bytes, unit, f)
    }

    fn stream_chunks(
        reader: &mut R,
        buffer: &mut [u8],
        mut offset: u64,
        mut bytes: u64,
        unit: usize,
        mut f: impl FnMut(&[u8]) + Send,
    ) -> Result<(), Error> {
        let capacity = buffer.len() / unit * unit;
        if capacity == 0 {
            return Err(Error::ScratchTooSmall { required: unit });
        }
        if bytes > capacity as u64 && reader.overlap_reads() {
            // Preserve word alignment between tile bases even for 18- and
            // 34-byte blocks. Never split a scale from its weights.
            let half = buffer.len() / 2 / 4 * 4;
            let tile = half / unit * unit;
            if tile > 0 {
                let (mut front, mut back) = buffer.split_at_mut(half);
                reader.read_at(offset, &mut front[..tile])?;
                offset += tile as u64;
                bytes -= tile as u64;
                // This transfer exceeds the entire buffer. After priming
                // there is always a second read, possibly a short one.
                loop {
                    let n = bytes.min(tile as u64) as usize;
                    reader.read_while(offset, &mut back[..n], &mut || f(&front[..tile]))?;
                    if bytes == n as u64 {
                        f(&back[..n]);
                        return Ok(());
                    }
                    core::mem::swap(&mut front, &mut back);
                    offset += n as u64;
                    bytes -= n as u64;
                }
            }
        }
        while bytes > 0 {
            let n = bytes.min(capacity as u64) as usize;
            let buf = &mut buffer[..n];
            reader.read_at(offset, buf)?;
            f(buf);
            offset += n as u64;
            bytes -= n as u64;
        }
        Ok(())
    }
    fn add_bias(&mut self, t: Tensor, out: &mut [f32]) -> Result<(), Error> {
        let Some(r) = self.layout.bias_region(t)? else {
            return Ok(());
        };
        let mut col = 0;
        self.chunks(r.offset, r.cols as u64 * 4, 4, |data| {
            let values = data.as_chunks::<4>().0;
            for row in out.chunks_exact_mut(r.cols) {
                for (v, &b) in row[col..].iter_mut().zip(values) {
                    *v += f32::from_le_bytes(b);
                }
            }
            col += values.len();
        })
    }
    fn vector(&mut self, t: Tensor, row: usize, out: &mut [f32]) -> Result<(), Error> {
        let r = self.layout.region(t)?;
        if row >= r.rows || out.len() != r.cols {
            return Err(Error::Length);
        }
        let dtype = self.layout.header.precision.tensor(t);
        let bytes = dtype.row_bytes(r.cols)?;
        let mut written = 0;
        let (n, unit) = dtype.block();
        self.chunks(r.offset + row as u64 * bytes, bytes, unit, |b| {
            let count = (b.len() / unit * n).min(out.len() - written);
            let dest = &mut out[written..written + count];
            match dtype {
                Precision::F32 => {
                    for (v, b) in dest.iter_mut().zip(b.as_chunks::<4>().0) {
                        *v = f32::from_le_bytes(*b);
                    }
                }
                Precision::Bf16 => {
                    for (v, b) in dest.iter_mut().zip(b.as_chunks::<2>().0) {
                        *v = bf16(*b);
                    }
                }
                Precision::W4 | Precision::W8 => {
                    for (values, block) in dest.chunks_mut(32).zip(b.chunks_exact(unit)) {
                        let scale = bf16([block[0], block[1]]);
                        unpack_quantized(values, &block[2..], dtype, |q| q * scale);
                    }
                }
            }
            written += count;
        })
    }
    // Compute the resident suffix independently and return the number of
    // leading rows still to stream. Only slice-relative offsets must fit usize.
    fn mapped_rows(
        &self,
        region: Region,
        row_bytes: u64,
        out: &mut [f32],
        dot: impl Fn(&[u8]) -> f32 + Sync,
    ) -> Result<usize, Error> {
        let reader = match &self.storage {
            Storage::Mapped(data) => {
                // Keep the executor statically dispatched for mapped flash.
                let stride = usize::try_from(row_bytes).map_err(|_| Error::SizeOverflow)?;
                let start = usize::try_from(region.offset).map_err(|_| Error::SizeOverflow)?;
                let len = stride.checked_mul(region.rows).ok_or(Error::SizeOverflow)?;
                let rows = data
                    .get(start..)
                    .and_then(|s| s.get(..len))
                    .ok_or(Error::Length)?;
                self.executor
                    .for_each(out, 1, region.cols, &mut || {}, &|row, dest| {
                        dest[0] = dot(&rows[row * stride..(row + 1) * stride]);
                    });
                return Ok(0);
            }
            Storage::Stream { reader, .. } => reader,
        };
        let Some((tail, executor)) = reader.resident_tail() else {
            return Ok(region.rows);
        };
        let (pending, rows) = region.resident_rows(self.layout.size(), row_bytes, tail)?;
        if rows.is_empty() {
            return Ok(pending);
        }
        let out = &mut out[pending..];
        let stride = row_bytes as usize; // At least one complete row fits the slice.
        // Give the reader a chance to yield even for a fully resident model.
        let group = ((1 << 20) / stride).max(1);
        for (dst, raw) in out.chunks_mut(group).zip(rows.chunks(group * stride)) {
            executor.for_each(dst, 1, region.cols, &mut || {}, &|row, dest| {
                dest[0] = dot(&raw[row * stride..(row + 1) * stride]);
            });
            reader.resident_progress(raw.len());
        }
        Ok(pending)
    }
    // Reuse the idle I/O buffer for [row, token] sums so that each packed
    // weight serves the entire prompt. Scatter once to [token, row] after
    // joining the two workers. The streamed prefix uses the same buffer later.
    fn resident_prompt(
        &mut self,
        r: Region,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
        row_bytes: u64,
    ) -> Result<usize, Error> {
        let Storage::Stream { reader, buffer } = &mut self.storage else {
            return Ok(r.rows);
        };
        let Some((tail, executor)) = reader.resident_tail() else {
            return Ok(r.rows);
        };
        let Ok(tile) = bytemuck::try_cast_slice_mut::<u8, f32>(buffer) else {
            return Ok(r.rows);
        };
        let (first, rows) = r.resident_rows(self.layout.size(), row_bytes, tail)?;
        if rows.is_empty() || tile.len() < batch {
            return Ok(r.rows);
        }
        let dtype = self.layout.header.precision;
        let unit = dtype.block().1;
        let stride = row_bytes as usize; // A complete row fits the slice.
        let capacity = (tile.len() / batch).min(((1 << 20) / stride).max(1));
        let mut offset = first;
        for raw in rows.chunks(capacity * stride) {
            let count = raw.len() / stride;
            let sums = &mut tile[..count * batch];
            executor.for_each(
                sums,
                batch,
                r.cols.saturating_mul(batch),
                &mut || {},
                &|row, dst| {
                    let blocks = raw[row * stride..(row + 1) * stride].chunks_exact(unit);
                    let inputs = x.chunks_exact(r.cols).map(|v| v.as_chunks::<32>().0);
                    dst.fill(0.);
                    add_prompt_blocks(batch, blocks, dtype, inputs, dst.iter_mut());
                },
            );
            for (token, dst) in out.chunks_exact_mut(r.rows).enumerate() {
                for (v, row) in dst[offset..offset + count]
                    .iter_mut()
                    .zip(sums.chunks_exact(batch))
                {
                    *v = row[token];
                }
            }
            reader.resident_progress(raw.len());
            offset += count;
        }
        Ok(first)
    }
    // On a long W4 prompt the arithmetic can outlast the SD read.
    // Assign whole rows to the caller so both tasks can work after the
    // transfer, keeping every short reduction and its scale in order.
    fn shared_prompt(
        &mut self,
        r: Region,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
        pending: usize,
        row_bytes: u64,
    ) -> Result<bool, Error> {
        let Storage::Stream { reader, buffer } = &mut self.storage else {
            return Ok(false);
        };
        if !reader.overlap_reads() || row_bytes > (buffer.len() / 8) as u64 {
            return Ok(false);
        }
        let stride = row_bytes as usize;
        let capacity = buffer.len() / (2 * stride.next_multiple_of(4) + 4 * batch);
        if capacity < 4 || pending <= 2 * capacity {
            return Ok(false);
        }
        let (space, raw) = buffer.split_at_mut(capacity * stride.next_multiple_of(4) * 2);
        let Ok(sums) = bytemuck::try_cast_slice_mut::<u8, f32>(&mut raw[..capacity * batch * 4])
        else {
            return Ok(false);
        };
        let (mut front, mut back) = space.split_at_mut(space.len() / 2);
        reader.read_at(r.offset, &mut front[..capacity * stride])?;
        let run = |weights: &[u8], results: &mut [f32]| {
            for (w, y) in weights
                .chunks_exact(stride)
                .zip(results.chunks_exact_mut(batch))
            {
                let blocks = w.chunks_exact(18);
                let inputs = x.chunks_exact(r.cols).map(|xs| xs.as_chunks::<32>().0);
                y.fill(0.);
                add_prompt_blocks(batch, blocks, Precision::W4, inputs, y.iter_mut());
            }
        };
        for first in (0..pending).step_by(capacity) {
            let rows = capacity.min(pending - first);
            let after = first + rows;
            let count = capacity.min(pending - after);
            if count > 0 {
                let split = rows - (rows + 2) / 4;
                let (heavy, rest) = sums.split_at_mut(split * batch);
                let (left, right) = front[..stride * rows].split_at(split * stride);
                reader.read_and_share(
                    r.offset + after as u64 * row_bytes,
                    &mut back[..count * stride],
                    &mut || run(left, heavy),
                    &mut || run(right, rest),
                )?;
                core::mem::swap(&mut front, &mut back);
            } else {
                run(&front[..stride * rows], sums);
            }
            for (token, dst) in out.chunks_exact_mut(r.rows).enumerate() {
                for (v, row) in dst[first..after].iter_mut().zip(sums.chunks_exact(batch)) {
                    *v = row[token];
                }
            }
        }
        Ok(true)
    }

    fn scheduled_bf16_rows(
        &mut self,
        r: Region,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> Result<bool, Error> {
        let Storage::Stream { reader, buffer } = &mut self.storage else {
            return Ok(false);
        };
        if reader.projection_executor().is_none() {
            return Ok(false);
        }
        if batch == 1 {
            // A decode row is consumed once. Let each worker expand its own BF16
            // values while accumulating, so the entire read buffer holds weights.
            let row_bytes = r.cols.checked_mul(2).ok_or(Error::SizeOverflow)?;
            let capacity = buffer.len() / row_bytes;
            if capacity == 0 {
                return Ok(false);
            }
            // The resident part can retain both workers. Leave any split row
            // to the reader so it can stitch the SD prefix to the cached tail.
            let out = if let Some((tail, executor)) = reader.resident_tail() {
                let (first, raw) = r.resident_rows(self.layout.size(), row_bytes as u64, tail)?;
                let (pending, direct) = out.split_at_mut(first);
                if !direct.is_empty() {
                    decode_bf16(raw, x, direct, executor);
                    reader.resident_progress(raw.len());
                }
                pending
            } else {
                out
            };
            // Use the slack after the last whole row to align the tile.
            // Never trade away a row or increase the number of reads.
            let bytes = capacity * row_bytes;
            let pad = buffer.as_ptr().align_offset(16);
            let start = if pad <= buffer.len() - bytes { pad } else { 0 };
            // Two row-aligned tiles share the existing I/O buffer. Consume
            // one on the worker while the calling task refills the other.
            if reader.overlap_reads()
                && row_bytes.is_multiple_of(16)
                && capacity >= 2
                && out.len() > capacity
            {
                let bytes = mul(out.len() as u64, row_bytes as u64)?;
                let buffer = &mut buffer[start..][..(capacity & !1) * row_bytes];
                let mut written = 0;
                Self::stream_chunks(reader, buffer, r.offset, bytes, row_bytes, |raw| {
                    let n = raw.len() / row_bytes;
                    decode_bf16(raw, x, &mut out[written..][..n], &SerialPlanes);
                    written += n;
                })?;
                return Ok(true);
            }
            for (tile, dst) in out.chunks_mut(capacity).enumerate() {
                let raw = &mut buffer[start..][..dst.len() * row_bytes];
                let offset = add(r.offset, mul((tile * capacity) as u64, row_bytes as u64)?)?;
                reader.read_at(offset, raw)?;
                let executor = reader.projection_executor().unwrap_or(&SerialPlanes);
                decode_bf16(raw, x, dst, executor);
            }
            return Ok(true);
        }
        let Ok(words) = bytemuck::try_cast_slice_mut::<u8, f32>(buffer) else {
            return Ok(false);
        };
        // Keep packed and expanded rows in disjoint parts of the reader's
        // buffer. Odd row lengths require rounding the packed storage up.
        let words_per_row = r
            .cols
            .checked_add(r.cols.div_ceil(2))
            .ok_or(Error::SizeOverflow)?;
        // For long prompts use X [tokens, input] as the pointwise filters
        // and Wᵀ [input, rows] as the planes. Pack Wᵀ while expanding BF16.
        // The reader's buffer also holds the result, so neither X nor the
        // whole output needs to be transposed or copied to another arena.
        let strip = if cfg!(target_arch = "riscv32") { 12 } else { 8 };
        let capacity = (words.len() / words_per_row.saturating_add(batch)).min(r.rows);
        let tile = capacity / strip * strip;
        if batch >= 16 && tile >= 24 && !crate::conv::POINTWISE_FMA {
            // Once expanded, the packed bytes can hold the next tile. Fixed
            // offsets keep a short final read valid without a second buffer.
            let (bank, rest) = words.split_at_mut(tile * r.cols);
            let (scratch, packed) = rest.split_at_mut(batch * tile);
            let raw = bytemuck::cast_slice_mut::<_, u8>(packed);
            let row = 2 * r.cols;
            reader.read_at(r.offset, &mut raw[..tile * row])?;
            for first in (0..r.rows).step_by(tile) {
                let count = (r.rows - first).min(tile);
                let weights = &mut bank[..count * r.cols];
                let result = &mut scratch[..batch * count];
                for (i, bytes) in raw[..count * row]
                    .as_chunks::<2>()
                    .0
                    .chunks_exact(r.cols)
                    .enumerate()
                {
                    for (column, &bits) in weights.chunks_exact_mut(count).zip(bytes) {
                        column[i] = bf16(bits);
                    }
                }
                result.fill(0.);
                let end = first + count;
                let mut prefix = 0;
                if end < r.rows {
                    let next = (r.rows - end).min(tile);
                    let offset = add(r.offset, mul(row as u64, end as u64)?)?;
                    let target = &mut raw[..next * row];
                    if reader.overlap_reads() {
                        // One worker projects ~12 S3 or ~17 P4 tokens per
                        // sequential BF16 read. Balance the rest across both.
                        let wave = 2 * crate::conv::pointwise_row_group(r.cols, count);
                        let coverage = if cfg!(target_arch = "riscv32") {
                            17
                        } else {
                            12
                        };
                        let hidden = (coverage * next + count / 2) / count;
                        prefix = batch.saturating_sub(
                            (batch.saturating_sub(hidden) + wave / 2) / wave * wave,
                        );
                    }
                    if prefix != 0 {
                        let mut status = Ok(());
                        reader.read_while(offset, target, &mut || {
                            status = crate::conv::accumulate_pointwise(
                                weights,
                                &x[..prefix * r.cols],
                                &mut result[..prefix * count],
                                count,
                                &SerialPlanes,
                            );
                        })?;
                        status?;
                    } else {
                        reader.read_at(offset, target)?;
                    }
                }
                if prefix < batch {
                    let executor = reader.projection_executor().unwrap_or(&SerialPlanes);
                    crate::conv::accumulate_pointwise(
                        weights,
                        &x[prefix * r.cols..],
                        &mut result[prefix * count..],
                        count,
                        executor,
                    )?;
                }
                for (dst, y) in out.chunks_exact_mut(r.rows).zip(result.chunks_exact(count)) {
                    dst[first..first + count].copy_from_slice(y);
                }
            }
            return Ok(true);
        }
        let capacity = (words.len() / words_per_row).min(r.rows);
        if capacity == 0 {
            return Ok(false);
        }
        for first in (0..r.rows).step_by(capacity) {
            let count = (r.rows - first).min(capacity);
            let elements = count * r.cols;
            let (packed, rest) = words.split_at_mut(elements.div_ceil(2));
            let raw = &mut bytemuck::cast_slice_mut(packed)[..2 * elements];
            let offset = add(r.offset, mul(2 * r.cols as u64, first as u64)?)?;
            reader.read_at(offset, raw)?;
            let weights = &mut rest[..elements];
            for (value, &bits) in weights.iter_mut().zip(raw.as_chunks::<2>().0) {
                *value = bf16(bits);
            }
            let executor = reader.projection_executor().unwrap_or(&SerialPlanes);
            // Each worker owns a token. Four neighboring output rows share the
            // same input loads while retaining four independent, ordered sums.
            executor.for_each(out, r.rows, elements, &mut || {}, &|token, y| {
                let a = &x[token * r.cols..(token + 1) * r.cols];
                let mut rows = weights.chunks_exact(r.cols);
                let (groups, tail) = y[first..first + count].as_chunks_mut::<4>();
                for result in groups {
                    let (w0, w1, w2, w3) = (
                        rows.next().unwrap(),
                        rows.next().unwrap(),
                        rows.next().unwrap(),
                        rows.next().unwrap(),
                    );
                    let mut sums = [0.; 4];
                    for i in 0..a.len() {
                        let v = a[i];
                        sums[0] += w0[i] * v;
                        sums[1] += w1[i] * v;
                        sums[2] += w2[i] * v;
                        sums[3] += w3[i] * v;
                    }
                    *result = sums;
                }
                for (dst, w) in tail.iter_mut().zip(rows) {
                    *dst = w.iter().zip(a).fold(0., |s, (&w, &v)| s + w * v);
                }
            });
        }
        Ok(true)
    }

    fn project_region(&mut self, r: Region, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        if self.layout.header.precision == Precision::Bf16
            && self.scheduled_bf16_rows(r, x, out, 1)?
        {
            return Ok(());
        }
        match self.layout.header.precision {
            Precision::F32 => self.matrix(r, x, out, f32::from_le_bytes),
            Precision::Bf16 => self.matrix(r, x, out, bf16),
            Precision::W4 => self.quantized_matrix::<18>(r, x, out, dot_w4),
            Precision::W8 => {
                const GROUPED: bool = cfg!(any(target_arch = "riscv32", target_arch = "xtensa"));
                self.quantized_matrix::<34>(r, x, out, dot_w8::<GROUPED>)
            }
        }
    }
    fn quantized_matrix<const UNIT: usize>(
        &mut self,
        r: Region,
        x: &[f32],
        out: &mut [f32],
        block_dot: impl Fn(&[f32], &[u8]) -> f32 + Sync,
    ) -> Result<(), Error> {
        let row_bytes = mul(r.cols.div_ceil(32) as u64, UNIT as u64)?;
        // Expose the 32-element dot to the compiler. Only the last block
        // of a non-multiple can be partial, independent of the row index.
        let (full, tail) = x.as_chunks::<32>();
        let pending = self.mapped_rows(r, row_bytes, out, |raw| {
            let (blocks, last) = raw.as_chunks::<UNIT>().0.split_at(full.len());
            let mut sum = 0.;
            for (values, block) in full.iter().zip(blocks) {
                sum += block_dot(values, &block[2..]) * bf16([block[0], block[1]]);
            }
            if let [block] = last {
                sum += block_dot(tail, &block[2..]) * bf16([block[0], block[1]]);
            }
            sum
        })?;
        if pending == 0 {
            return Ok(());
        }
        let bytes = mul(pending as u64, row_bytes)?;
        let (mut row, mut col, mut sum) = (0, 0, 0.);
        self.chunks(r.offset, bytes, UNIT, |data| {
            for block in data.as_chunks::<UNIT>().0 {
                let n = (x.len() - col).min(32);
                let dot = block_dot(&x[col..col + n], &block[2..]);
                sum += dot * bf16([block[0], block[1]]);
                col += n;
                if col == x.len() {
                    out[row] = sum;
                    row += 1;
                    col = 0;
                    sum = 0.;
                }
            }
        })
    }
    fn matrix<const N: usize>(
        &mut self,
        r: Region,
        x: &[f32],
        out: &mut [f32],
        decode: impl Fn([u8; N]) -> f32 + Sync,
    ) -> Result<(), Error> {
        let row_bytes = mul(r.cols as u64, N as u64)?;
        let pending = self.mapped_rows(r, row_bytes, out, |raw| {
            raw.as_chunks::<N>()
                .0
                .iter()
                .zip(x)
                .fold(0., |sum, (&v, &a)| sum + decode(v) * a)
        })?;
        if pending == 0 {
            return Ok(());
        }
        let bytes = mul(pending as u64, row_bytes)?;
        let (mut row, mut col, mut sum) = (0, 0, 0.);
        self.chunks(r.offset, bytes, N, |b| {
            let mut vals = b.as_chunks::<N>().0;
            while !vals.is_empty() {
                let take = vals.len().min(x.len() - col);
                let (part, rest) = vals.split_at(take);
                for (&v, &a) in part.iter().zip(&x[col..col + take]) {
                    sum += decode(v) * a;
                }
                col += take;
                if col == x.len() {
                    out[row] = sum;
                    row += 1;
                    col = 0;
                    sum = 0.;
                }
                vals = rest;
            }
        })
    }
}

// The ESP compilers otherwise emit a loop branch for every signed byte.
// Keep the plain fold on hosts, where forcing eight lanes can slow decode.
#[inline(always)]
fn dot_w8<const GROUPED: bool>(values: &[f32], bytes: &[u8]) -> f32 {
    let mut dot = 0.;
    let (values, bytes) = if GROUPED {
        let (groups, tail) = values.as_chunks::<8>();
        let (weights, remaining) = bytes.split_at(groups.len() * 8);
        for (inputs, packed) in groups.iter().zip(weights.as_chunks::<8>().0) {
            for (&a, &byte) in inputs.iter().zip(packed) {
                dot += a * f32::from(byte as i8);
            }
        }
        (tail, remaining)
    } else {
        (values, bytes)
    };
    values
        .iter()
        .zip(bytes)
        .fold(dot, |sum, (&v, &b)| sum + v * f32::from(b as i8))
}

// One byte supplies a consecutive pair of signed four-bit weights.
#[inline]
const fn signed_pair(byte: u8) -> (f32, f32) {
    (
        (((byte << 4) as i8) >> 4) as f32,
        ((byte as i8) >> 4) as f32,
    )
}

#[inline]
fn w4_pair(byte: u8) -> (f32, f32) {
    if cfg!(any(target_arch = "xtensa", target_arch = "riscv32", test)) {
        // The 2 KiB table replaces two sign extensions and conversions per
        // byte. Both products and the block scale still round in FP32.
        static PAIRS: [(f32, f32); 256] = {
            let mut table = [(0., 0.); 256];
            let mut i = 0;
            while i < table.len() {
                table[i] = signed_pair(i as u8);
                i += 1;
            }
            table
        };
        PAIRS[usize::from(byte)]
    } else {
        signed_pair(byte)
    }
}

// Apply the block scale only after the ordered FP32 dot product.
#[inline(always)]
fn dot_w4(values: &[f32], bytes: &[u8]) -> f32 {
    #[inline]
    fn add_pair(dot: &mut f32, [a, b]: [f32; 2], byte: u8) {
        let (lo, hi) = w4_pair(byte);
        *dot += a * lo;
        *dot += b * hi;
    }
    let (pairs, tail) = values.as_chunks::<2>();
    let (blocks, remainder) = pairs.as_chunks::<4>();
    let (weights, remaining_bytes) = bytes.split_at(blocks.len() * 4);
    let mut dot = 0.;
    for (inputs, packed) in blocks.iter().zip(weights.as_chunks::<4>().0) {
        for (&pair, &byte) in inputs.iter().zip(packed) {
            add_pair(&mut dot, pair, byte);
        }
    }
    for (&pair, &byte) in remainder.iter().zip(remaining_bytes) {
        add_pair(&mut dot, pair, byte);
    }
    if let Some(&last) = tail.first() {
        dot += last * w4_pair(bytes[pairs.len()]).0;
    }
    dot
}

#[inline]
fn unpack_quantized(out: &mut [f32], bytes: &[u8], dtype: Precision, scale: impl Fn(f32) -> f32) {
    if dtype == Precision::W8 {
        for (v, &b) in out.iter_mut().zip(bytes) {
            *v = scale(f32::from(b as i8));
        }
    } else {
        let (pairs, last) = out.as_chunks_mut::<2>();
        for (pair, &b) in pairs.iter_mut().zip(bytes) {
            let (lo, hi) = w4_pair(b);
            pair[0] = scale(lo);
            pair[1] = scale(hi);
        }
        if let Some(v) = last.first_mut() {
            *v = scale(w4_pair(bytes[pairs.len()]).0);
        }
    }
}

#[inline]
fn bf16(b: [u8; 2]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
}

fn decode_bf16(raw: &[u8], x: &[f32], out: &mut [f32], executor: &dyn PlaneExecutor) {
    let cols = x.len();
    let single = |row: usize| {
        raw.as_chunks::<2>().0[row * cols..][..cols]
            .iter()
            .zip(x)
            .fold(0., |s, (&b, &v)| s + bf16(b) * v)
    };
    // One aligned 32-bit load holds two consecutive BF16 weights. Share
    // each activation load between rows, retaining both sums in order.
    if out.len() >= 2
        && cols.is_multiple_of(8)
        && let Ok(words) = bytemuck::try_cast_slice::<u8, u32>(raw)
    {
        let (pairs, tail) = out.split_at_mut(out.len() & !1);
        executor.for_each(pairs, 2, 2 * cols, &mut || {}, &|i, dst| {
            let w = &words[i * cols..][..cols];
            #[cfg(all(feature = "esp32s3-fp", target_arch = "xtensa"))]
            if w.as_ptr().align_offset(16) == 0 {
                nomi_esp_kernels::bf16_pair(dst, x, w);
                return;
            }
            let (u, v) = w.split_at(cols / 2);
            let (mut a, mut b) = (0., 0.);
            for ((lo, hi), inputs) in u
                .as_chunks::<4>()
                .0
                .iter()
                .zip(v.as_chunks::<4>().0)
                .zip(x.as_chunks::<8>().0)
            {
                for j in 0..4 {
                    let p = u32::from_le(lo[j]);
                    let q = u32::from_le(hi[j]);
                    a += f32::from_bits(p << 16) * inputs[2 * j];
                    b += f32::from_bits(q << 16) * inputs[2 * j];
                    a += f32::from_bits(p & 0xffff_0000) * inputs[2 * j + 1];
                    b += f32::from_bits(q & 0xffff_0000) * inputs[2 * j + 1];
                }
            }
            dst[0] = a;
            dst[1] = b;
        });
        if let [last] = tail {
            *last = single(pairs.len());
        }
    } else {
        executor.for_each(out, 1, cols, &mut || {}, &|i, dst| dst[0] = single(i));
    }
}

#[inline]
fn add_prompt_blocks<'a, 'b, 'c>(
    batch: usize,
    blocks: impl Iterator<Item = &'a [u8]>,
    dtype: Precision,
    inputs: impl Iterator<Item = &'b [[f32; 32]]>,
    outputs: impl Iterator<Item = &'c mut f32>,
) {
    match batch {
        2 => add_packed_blocks::<2>(blocks, dtype, inputs, outputs),
        3 => add_packed_blocks::<3>(blocks, dtype, inputs, outputs),
        4 => add_packed_blocks::<4>(blocks, dtype, inputs, outputs),
        5 => add_packed_blocks::<5>(blocks, dtype, inputs, outputs),
        _ => unreachable!(),
    }
}

// A read can end part way through a row. Save each token's partial sum only
// at that boundary or at the row end. The FP32 order inside and across
// 32-weight blocks stays the same as in the single-token projection.
fn add_packed_blocks<'a, 'b, 'c, const TOKENS: usize>(
    blocks: impl Iterator<Item = &'a [u8]>,
    dtype: Precision,
    mut inputs: impl Iterator<Item = &'b [[f32; 32]]>,
    mut outputs: impl Iterator<Item = &'c mut f32>,
) {
    let x: [_; TOKENS] = core::array::from_fn(|_| inputs.next().unwrap());
    let y: [_; TOKENS] = core::array::from_fn(|_| outputs.next().unwrap());
    let mut totals: [_; TOKENS] = core::array::from_fn(|j| *y[j]);
    for (block, raw) in blocks.enumerate() {
        let tile: [_; TOKENS] = core::array::from_fn(|j| &x[j][block]);
        let mut dots = [0.; TOKENS];
        let mut pair = |i: usize, lo: f32, hi: f32| {
            for j in 0..TOKENS {
                dots[j] += tile[j][2 * i] * lo;
                dots[j] += tile[j][2 * i + 1] * hi;
            }
        };
        // Both formats carry 16 pairs after the BF16 scale. Each conversion
        // serves all the tokens in this tile.
        let weights = &raw[2..];
        if dtype == Precision::W4 {
            for (i, &byte) in weights.iter().take(16).enumerate() {
                // P4 amortizes both conversions across the prompt. Keeping
                // these values in registers avoids extra loads in this loop.
                let (lo, hi) = if cfg!(target_arch = "riscv32") {
                    signed_pair(byte)
                } else {
                    w4_pair(byte)
                };
                pair(i, lo, hi);
            }
        } else {
            for (i, &[lo, hi]) in weights.as_chunks::<2>().0.iter().take(16).enumerate() {
                pair(i, f32::from(lo as i8), f32::from(hi as i8));
            }
        }
        let scale = bf16([raw[0], raw[1]]);
        for j in 0..TOKENS {
            totals[j] += dots[j] * scale;
        }
    }
    for (dest, value) in y.into_iter().zip(totals) {
        *dest = value;
    }
}

// Keep four independent token sums in registers. The weights are already
// unpacked for this block, so each load serves four ordered dot products.
fn add_quantized_block(
    weights: &[f32; 32],
    scale: f32,
    x: &[f32],
    out: &mut [f32],
    region: Region,
    row: usize,
    col: usize,
) {
    let mut inputs = x.chunks_exact(region.cols).map(|input| {
        input[col..]
            .first_chunk::<32>()
            .expect("full quantized block")
    });
    let mut outputs = out.chunks_exact_mut(region.rows);
    while inputs.len() >= 4 {
        let tile: [&[f32; 32]; 4] = core::array::from_fn(|_| inputs.next().unwrap());
        let mut sums = [0.; 4];
        for (i, &weight) in weights.iter().enumerate() {
            for j in 0..4 {
                sums[j] += tile[j][i] * weight;
            }
        }
        for sum in sums {
            outputs.next().unwrap()[row] += sum * scale;
        }
    }
    for (input, output) in inputs.zip(outputs) {
        let sum = input.iter().zip(weights).fold(0., |s, (&a, &w)| s + a * w);
        output[row] += sum * scale;
    }
}

impl<R: ReadAt, E: PlaneExecutor> Weights for StreamWeights<'_, R, E> {
    fn config(&self) -> Config {
        self.layout.header.config
    }
    fn rope_theta(&self) -> f32 {
        self.layout.header.theta
    }
    fn split_rope(&self) -> bool {
        self.layout.header.split_rope
    }
    fn embedding(&mut self, token: usize, out: &mut [f32]) -> Result<(), Error> {
        self.vector(Tensor::Embedding, token, out)
    }
    fn rms(&mut self, t: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        if x.len() != self.config().dim {
            return Err(Error::Length);
        }
        self.rms_many(t, x, out)
    }
    fn rms_many(&mut self, t: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        let dim = self.config().dim;
        if !matches!(
            t,
            Tensor::AttentionNorm(_) | Tensor::FfnNorm(_) | Tensor::FinalNorm
        ) || x.is_empty()
            || x.len() != out.len()
            || !x.len().is_multiple_of(dim)
        {
            return Err(Error::InvalidShape);
        }
        // The last output row holds the unmodified weights until all other
        // rows are complete. Single-token decode goes straight to that row.
        let (xs, last) = x.split_at(x.len() - dim);
        let (prefix, weights) = out.split_at_mut(xs.len());
        self.vector(t, 0, weights)?;
        let scale = |row: &[f32]| {
            let sum = row.iter().fold(0., |sum, &a| sum + a * a);
            1. / libm::sqrtf(sum / dim as f32 + self.layout.header.epsilon)
        };
        for (row, dest) in xs.chunks_exact(dim).zip(prefix.chunks_exact_mut(dim)) {
            let rs = scale(row);
            for ((v, &a), &w) in dest.iter_mut().zip(row).zip(weights.iter()) {
                *v = w * (rs * a);
            }
        }
        let rs = scale(last);
        for (v, &a) in weights.iter_mut().zip(last) {
            *v *= rs * a;
        }
        Ok(())
    }
    fn project(&mut self, t: Tensor, x: &[f32], out: &mut [f32]) -> Result<(), Error> {
        let r = self.layout.region(t)?;
        if x.len() != r.cols || out.len() != r.rows {
            return Err(Error::Length);
        }
        self.project_region(r, x, out)?;
        self.add_bias(t, out)
    }
    fn classifier_rows(&mut self, x: &[f32], first: usize, out: &mut [f32]) -> Result<(), Error> {
        let mut r = self.layout.region(Tensor::Classifier)?;
        if x.len() != r.cols || out.is_empty() || first > r.rows || out.len() > r.rows - first {
            return Err(Error::Length);
        }
        r.offset = add(
            r.offset,
            mul(
                first as u64,
                self.layout.header.precision.row_bytes(r.cols)?,
            )?,
        )?;
        r.rows = out.len();
        self.project_region(r, x, out)
    }
    fn project_many(
        &mut self,
        t: Tensor,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> Result<(), Error> {
        if batch == 1 {
            return self.project(t, x, out);
        }
        let r = self.layout.region(t)?;
        if batch == 0
            || r.cols.checked_mul(batch) != Some(x.len())
            || r.rows.checked_mul(batch) != Some(out.len())
        {
            return Err(Error::Length);
        }
        let dtype = self.layout.header.precision;
        if dtype == Precision::Bf16 && self.scheduled_bf16_rows(r, x, out, batch)? {
            return self.add_bias(t, out);
        }
        let (values_per_unit, unit) = dtype.block();
        let quant = values_per_unit > 1;
        // Share packed pairs across short prompts. Larger batches reuse an
        // expanded block across groups of four. The expanded path was also
        // faster on x86-64 for three-token W8 prompts.
        let packed = quant
            && batch <= 5
            && !(cfg!(target_arch = "x86_64") && dtype == Precision::W8 && batch == 3);
        let row_bytes = dtype.row_bytes(r.cols)?;
        out.fill(0.);
        let pending = if packed && r.cols.is_multiple_of(32) {
            self.resident_prompt(r, x, out, batch, row_bytes)?
        } else {
            r.rows
        };
        if pending == 0
            || (dtype == Precision::W4
                && (4..=5).contains(&batch)
                && r.cols.is_multiple_of(32)
                && self.shared_prompt(r, x, out, batch, pending, row_bytes)?)
        {
            return self.add_bias(t, out);
        }
        let nbytes = mul(pending as u64, row_bytes)?;
        let (mut row, mut col) = (0, 0);
        self.chunks(r.offset, nbytes, unit, |mut bytes| {
            while !bytes.is_empty() {
                if packed && r.cols - col >= 32 {
                    let count = ((r.cols - col) / 32).min(bytes.len() / unit);
                    let (blocks, rest) = bytes.split_at(count * unit);
                    let blocks = blocks.chunks_exact(unit);
                    let end = col + count * 32;
                    let inputs = x
                        .chunks_exact(r.cols)
                        .map(|a| a[col..end].as_chunks::<32>().0);
                    let outputs = out.chunks_exact_mut(r.rows).map(|y| &mut y[row]);
                    add_prompt_blocks(batch, blocks, dtype, inputs, outputs);
                    col = end;
                    if col == r.cols {
                        row += 1;
                        col = 0;
                    }
                    bytes = rest;
                    continue;
                }
                let n = (r.cols - col)
                    .min(32)
                    .min(if quant { 32 } else { bytes.len() / unit });
                let used = if quant { unit } else { n * unit };
                let (raw, rest) = bytes.split_at(used);
                let mut w = [0.; 32];
                let scale = match dtype {
                    Precision::W4 | Precision::W8 => {
                        unpack_quantized(&mut w[..n], &raw[2..], dtype, |q| q);
                        bf16([raw[0], raw[1]])
                    }
                    Precision::F32 => {
                        for (v, b) in w.iter_mut().zip(raw.as_chunks::<4>().0) {
                            *v = f32::from_le_bytes(*b);
                        }
                        1.
                    }
                    Precision::Bf16 => {
                        for (v, b) in w.iter_mut().zip(raw.as_chunks::<2>().0) {
                            *v = bf16(*b);
                        }
                        1.
                    }
                };
                if quant && n == 32 {
                    add_quantized_block(&w, scale, x, out, r, row, col);
                } else {
                    for (a, y) in x.chunks_exact(r.cols).zip(out.chunks_exact_mut(r.rows)) {
                        let mut sum = if quant { 0. } else { y[row] };
                        for (&w, &a) in w[..n].iter().zip(&a[col..col + n]) {
                            sum += w * a;
                        }
                        if quant {
                            y[row] += sum * scale;
                        } else {
                            y[row] = sum;
                        }
                    }
                }
                col += n;
                if col == r.cols {
                    row += 1;
                    col = 0;
                }
                bytes = rest;
            }
        })?;
        self.add_bias(t, out)
    }
}

#[cfg(test)]
mod tests {
    use super::{Precision, dot_w4, dot_w8, unpack_quantized};

    #[test]
    fn grouped_w8_matches_the_scalar_fold_for_all_signed_bytes_and_tails() {
        let x: [f32; 32] = core::array::from_fn(|i| ((i * 23 % 41) as f32 - 18.) / 13.);
        for offset in 0..=255u8 {
            let w: [u8; 32] = core::array::from_fn(|i| offset.wrapping_add((i * 29) as u8));
            for n in 1..=32 {
                assert_eq!(
                    dot_w8::<true>(&x[..n], &w).to_bits(),
                    dot_w8::<false>(&x[..n], &w).to_bits(),
                );
            }
        }
    }

    #[test]
    fn every_packed_nibble_and_odd_row_tail_preserves_ordered_dots() {
        let x: [f32; 32] = core::array::from_fn(|i| ((i * 23 % 41) as f32 - 18.) / 13.);
        for offset in 0..=255u8 {
            let packed: [u8; 16] = core::array::from_fn(|i| offset.wrapping_add((i * 29) as u8));
            let signed = |i: usize| {
                let code = (packed[i / 2] >> (i % 2 * 4)) & 15;
                if code >= 8 {
                    f32::from(code) - 16.
                } else {
                    f32::from(code)
                }
            };
            for n in 1..=32 {
                let mut decoded = [0.; 32];
                unpack_quantized(&mut decoded[..n], &packed, Precision::W4, |q| q);
                let mut sum = 0.;
                for i in 0..n {
                    assert_eq!(decoded[i], signed(i));
                    sum += x[i] * signed(i);
                }
                assert_eq!(dot_w4(&x[..n], &packed).to_bits(), sum.to_bits());
            }
        }
    }
}
