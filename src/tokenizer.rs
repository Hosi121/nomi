//! Flash-backed ByteLevel and SentencePiece BPE tokenizer profiles.
use crate::Error;
pub mod qwen;

pub const MAGIC: &[u8; 8] = b"NOMIBP01";
pub const SENTENCEPIECE_MAGIC: &[u8; 8] = b"NOMISP01";
pub const HEADER: usize = 32;
pub const CODEPOINT_MASK: u32 = (1 << 21) - 1;
pub const LETTER: u32 = 1;
pub const NUMBER: u32 = 2;
pub const SPACE: u32 = 3;

pub struct Tokenizer<'a> {
    sentencepiece: bool,
    initial: &'a [u16],
    added: &'a [u16],
    offsets: &'a [u32],
    merges: &'a [[u16; 4]],
    classes: &'a [u32],
    pool: &'a [u8],
    eos: u32,
}

fn take<'a, T: bytemuck::Pod>(bytes: &mut &'a [u8], count: usize) -> Result<&'a [T], Error> {
    let n = count
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(Error::SizeOverflow)?;
    let (data, rem) = bytes.split_at_checked(n).ok_or(Error::Length)?;
    *bytes = rem;
    bytemuck::try_cast_slice(data).map_err(|_| Error::InvalidModel)
}

impl<'a> Tokenizer<'a> {
    pub fn load(bytes: &'a [u8]) -> Result<Self, Error> {
        let sentencepiece = bytes.get(..8) == Some(SENTENCEPIECE_MAGIC);
        if !cfg!(target_endian = "little") || (!sentencepiece && bytes.get(..8) != Some(MAGIC)) {
            return Err(Error::InvalidModel);
        }
        let mut bytes = &bytes[8..];
        let words = take::<u32>(&mut bytes, 6)?;
        let n = words[0] as usize;
        if n == 0 || n > 65535 || words[1] > 65536 || words[5] as usize >= n {
            return Err(Error::InvalidModel);
        }
        let initial = take(&mut bytes, 256)?;
        let added = take::<u16>(&mut bytes, words[3] as usize)?;
        if !added.len().is_multiple_of(2) {
            take::<u16>(&mut bytes, 1)?;
        }
        let offsets = take::<u32>(&mut bytes, n + 1)?;
        let merges = take::<[u16; 4]>(&mut bytes, words[1] as usize)?;
        let classes = take::<u32>(&mut bytes, words[2] as usize)?;
        let eos = words[5];
        if bytes.len() != words[4] as usize
            || offsets[0] != 0
            || offsets[n] != words[4]
            || offsets.windows(2).any(|w| w[0] >= w[1])
            || initial
                .iter()
                .any(|&v| v != u16::MAX && usize::from(v) >= n)
            || added.iter().any(|&v| usize::from(v) >= n)
            || merges.iter().any(|m| {
                m[..3].iter().any(|&v| usize::from(v) >= n) || usize::from(m[3]) >= merges.len()
            })
            || merges.windows(2).any(|w| w[0][..2] >= w[1][..2])
        {
            return Err(Error::InvalidModel);
        }
        if sentencepiece {
            let (singles, remaining) = classes.as_chunks::<2>();
            if n < 3
                || !remaining.is_empty()
                || singles.windows(2).any(|w| w[0][0] >= w[1][0])
                || singles
                    .iter()
                    .any(|&[ch, id]| char::from_u32(ch).is_none() || id as usize >= n)
                || initial.contains(&u16::MAX)
            {
                return Err(Error::InvalidModel);
            }
        } else if classes
            .windows(2)
            .any(|w| w[0] & CODEPOINT_MASK >= w[1] & CODEPOINT_MASK)
            || classes
                .iter()
                .any(|&v| v >> 21 > SPACE || (v & CODEPOINT_MASK) > 0x10ffff)
        {
            return Err(Error::InvalidModel);
        }
        let t = Self {
            sentencepiece,
            initial,
            added,
            offsets,
            merges,
            classes,
            pool: bytes,
            eos,
        };
        for &id in added {
            core::str::from_utf8(t.piece(u32::from(id))?).map_err(|_| Error::InvalidModel)?;
        }
        Ok(t)
    }
    pub fn vocab(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn eos(&self) -> u32 {
        self.eos
    }
    /// Concatenate pieces before interpreting output as UTF-8; tokens can split a scalar.
    pub fn piece(&self, id: u32) -> Result<&'a [u8], Error> {
        let i = id as usize;
        if i >= self.vocab() {
            return Err(Error::Length);
        }
        Ok(&self.pool[self.offsets[i] as usize..self.offsets[i + 1] as usize])
    }
    fn class(&self, c: char) -> u32 {
        let index = self
            .classes
            .partition_point(|&v| (v & CODEPOINT_MASK) <= c as u32);
        if index == 0 {
            0
        } else {
            self.classes[index - 1] >> 21
        }
    }
    fn merge(&self, a: u16, b: u16) -> Option<(u16, u16)> {
        let index = self
            .merges
            .binary_search_by_key(&(a, b), |m| (m[0], m[1]))
            .ok()?;
        let m = self.merges[index];
        Some((m[3], m[2]))
    }
    fn bpe(&self, bytes: &[u8], scratch: &mut [u16], output: &mut [u32]) -> Result<usize, Error> {
        let work = scratch
            .get_mut(..bytes.len())
            .ok_or(Error::ScratchTooSmall {
                required: bytes.len(),
            })?;
        let mut len = 0;
        for &b in bytes {
            let id = self.initial[usize::from(b)];
            // With unk_token=None the reference BPE skips a missing byte.
            if id != u16::MAX {
                work[len] = id;
                len += 1;
            }
        }
        self.merge_ids(work, len, output)
    }

    fn merge_ids(
        &self,
        work: &mut [u16],
        mut len: usize,
        output: &mut [u32],
    ) -> Result<usize, Error> {
        while len > 1 {
            let mut best = None;
            for p in work[..len].windows(2) {
                if let Some((rank, id)) = self.merge(p[0], p[1])
                    && best.is_none_or(|(r, _, _, _)| rank < r)
                {
                    best = Some((rank, id, p[0], p[1]));
                }
            }
            let Some((_, joined, a, b)) = best else { break };
            let (mut read, mut write) = (0, 0);
            while read < len {
                if read + 1 < len && work[read] == a && work[read + 1] == b {
                    work[write] = joined;
                    read += 2;
                } else {
                    work[write] = work[read];
                    read += 1;
                }
                write += 1;
            }
            len = write;
        }
        let dest = output.get_mut(..len).ok_or(Error::Length)?;
        for (o, &id) in dest.iter_mut().zip(&work[..len]) {
            *o = u32::from(id);
        }
        Ok(len)
    }
    // ByteLevel's ordered alternatives apply inside the fragments emitted by Digits.
    fn pretoken(&self, text: &str) -> usize {
        for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if text.starts_with(suffix) {
                return suffix.len();
            }
        }
        let mut chars = text.char_indices();
        let (_, first) = chars.next().unwrap();
        let mut class = self.class(first);
        let mut end = first.len_utf8();
        if first == ' '
            && let Some((i, c)) = chars.clone().next()
            && self.class(c) != SPACE
        {
            chars.next();
            class = self.class(c);
            end = i + c.len_utf8();
        }
        let mut previous = 0;
        for (i, c) in chars {
            if self.class(c) != class {
                // A whitespace run before a nonspace leaves its last scalar
                // for the next alternative, which can attach a literal space.
                if class == SPACE && previous > 0 {
                    return previous;
                }
                break;
            }
            previous = i;
            end = i + c.len_utf8();
        }
        end
    }
    fn sp_plain(
        &self,
        text: &str,
        output: &mut [u32],
        scratch: &mut [u16],
    ) -> Result<usize, Error> {
        if text.is_empty() {
            return Ok(0);
        }
        let need = text.len().checked_add(1).ok_or(Error::SizeOverflow)?;
        let work = scratch
            .get_mut(..need)
            .ok_or(Error::ScratchTooSmall { required: need })?;
        let mut n = 0;
        let singles = self.classes.as_chunks::<2>().0;
        for ch in core::iter::once('▁').chain(text.chars().map(|c| if c == ' ' { '▁' } else { c }))
        {
            if let Ok(i) = singles.binary_search_by_key(&(ch as u32), |v| v[0]) {
                work[n] = singles[i][1] as u16;
                n += 1;
            } else {
                if ch == '▁' {
                    return Err(Error::InvalidModel);
                }
                let mut b = [0; 4];
                for &byte in ch.encode_utf8(&mut b).as_bytes() {
                    work[n] = self.initial[byte as usize];
                    n += 1;
                }
            }
        }
        self.merge_ids(work, n, output)
    }

    fn plain(
        &self,
        mut text: &str,
        output: &mut [u32],
        scratch: &mut [u16],
    ) -> Result<usize, Error> {
        if self.sentencepiece {
            return self.sp_plain(text, output, scratch);
        }
        let mut n = 0;
        while !text.is_empty() {
            let c = text.chars().next().unwrap();
            let split = if self.class(c) == NUMBER {
                c.len_utf8()
            } else {
                text.char_indices()
                    .find(|&(_, c)| self.class(c) == NUMBER)
                    .map_or(text.len(), |(i, _)| i)
            };
            let (mut part, rest) = text.split_at(split);
            while !part.is_empty() {
                let (piece, remaining) = part.split_at(self.pretoken(part));
                n += self.bpe(piece.as_bytes(), scratch, &mut output[n..])?;
                part = remaining;
            }
            text = rest;
        }
        Ok(n)
    }
    /// Reserve text.len() elements for ByteLevel, or text.len()+2 for the
    /// SentencePiece prefix and BOS. Literal added tokens split normalization.
    pub fn encode(
        &self,
        mut text: &str,
        output: &mut [u32],
        scratch: &mut [u16],
    ) -> Result<usize, Error> {
        let mut n = 0;
        if self.sentencepiece {
            *output.first_mut().ok_or(Error::Length)? = 1;
            n = 1;
        }
        while !text.is_empty() {
            let mut special = None;
            for &id in self.added {
                let literal = core::str::from_utf8(self.piece(u32::from(id))?)
                    .map_err(|_| Error::InvalidModel)?;
                if let Some(at) = text.find(literal)
                    && special.is_none_or(|(i, len, _)| at < i || (at == i && literal.len() > len))
                {
                    special = Some((at, literal.len(), id));
                }
            }
            let Some((at, len, id)) = special else {
                return Ok(n + self.plain(text, &mut output[n..], scratch)?);
            };
            n += self.plain(&text[..at], &mut output[n..], scratch)?;
            *output.get_mut(n).ok_or(Error::Length)? = u32::from(id);
            n += 1;
            text = &text[at + len..];
        }
        Ok(n)
    }
}

/// Load any supported text profile, preserving the compact tables for small models.
pub enum Encoder<'a> {
    Compact(Tokenizer<'a>),
    Qwen(qwen::Qwen<'a>),
}
impl<'a> Encoder<'a> {
    pub fn load(data: &'a [u8]) -> Result<Self, Error> {
        if data.starts_with(qwen::MAGIC) {
            qwen::Qwen::load(data).map(Self::Qwen)
        } else {
            Tokenizer::load(data).map(Self::Compact)
        }
    }
    pub fn capacity(&self, text: &str) -> Result<(usize, usize), Error> {
        match self {
            Self::Compact(_) => {
                let n = text.len().checked_add(2).ok_or(Error::SizeOverflow)?;
                Ok((n, n.div_ceil(2)))
            }
            Self::Qwen(q) => q.capacity(text),
        }
    }
    pub fn encode(&self, text: &str, ids: &mut [u32], work: &mut [u32]) -> Result<usize, Error> {
        match self {
            Self::Compact(t) => t.encode(text, ids, bytemuck::cast_slice_mut(work)),
            Self::Qwen(q) => q.encode(text, ids, work),
        }
    }
    pub fn piece(&self, id: u32) -> Result<&'a [u8], Error> {
        match self {
            Self::Compact(t) => t.piece(id),
            Self::Qwen(t) => t.piece(id),
        }
    }
    pub fn eos(&self) -> u32 {
        match self {
            Self::Compact(t) => t.eos(),
            Self::Qwen(t) => t.eos(),
        }
    }
}

/// Read individual output pieces from external storage after releasing the
/// mapped encoding dictionary. Only the requested piece is copied into RAM.
#[derive(Debug, Copy, Clone)]
pub struct StoredVocab {
    vocab: u32,
    limit: u32,
    eos: u32,
    offsets: u64,
    pool: u64,
    bytes: u32,
}

impl StoredVocab {
    pub fn open(r: &mut impl crate::stream::ReadAt, file_bytes: u64) -> Result<Self, Error> {
        let mut h = [0u8; HEADER];
        r.read_at(0, &mut h)?;
        let field = |i| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        let (n, merges, classes, added, bytes, eos) = (
            field(8),
            field(12),
            field(16),
            field(20),
            field(24),
            field(28),
        );
        if &h[..8] == qwen::MAGIC {
            let mut rest = [0u8; qwen::HEADER - HEADER];
            r.read_at(HEADER as u64, &mut rest)?;
            let word = |i| u32::from_le_bytes(rest[i..i + 4].try_into().unwrap());
            let vocab = field(8);
            let limit = field(12);
            let bytes = word(12);
            let offsets = qwen::HEADER as u64;
            let pool = file_bytes
                .checked_sub(u64::from(bytes))
                .ok_or(Error::Length)?;
            if vocab == 0
                || vocab > limit
                || word(16) >= vocab
                || offsets + 4 * (u64::from(vocab) + 1) > pool
            {
                return Err(Error::InvalidModel);
            }
            return Ok(Self {
                vocab,
                limit,
                eos: word(16),
                offsets,
                pool,
                bytes,
            });
        }
        if (&h[..8] != MAGIC && &h[..8] != SENTENCEPIECE_MAGIC)
            || !(1..=65535).contains(&n)
            || merges > 65536
            || eos >= n
        {
            return Err(Error::InvalidModel);
        }
        // Header counts are u32, so these section offsets fit in u64.
        let offsets = HEADER as u64 + 512 + u64::from(added).div_ceil(2) * 4;
        let pool =
            offsets + (u64::from(n) + 1) * 4 + u64::from(merges) * 8 + u64::from(classes) * 4;
        if pool + u64::from(bytes) != file_bytes {
            return Err(Error::Length);
        }
        Ok(Self {
            vocab: n,
            limit: n,
            eos,
            offsets,
            pool,
            bytes,
        })
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }

    fn piece_range(
        &self,
        r: &mut impl crate::stream::ReadAt,
        id: u32,
    ) -> Result<(u64, usize), Error> {
        if id >= self.limit {
            return Err(Error::Length);
        }
        if id >= self.vocab {
            return Ok((self.pool, 0));
        }
        let mut span = [0u8; 8];
        r.read_at(self.offsets + u64::from(id) * 4, &mut span)?;
        let start = u32::from_le_bytes(span[..4].try_into().unwrap());
        let end = u32::from_le_bytes(span[4..].try_into().unwrap());
        if end <= start || end > self.bytes {
            return Err(Error::InvalidModel);
        }
        Ok((self.pool + u64::from(start), (end - start) as usize))
    }

    pub fn read_piece(
        &self,
        r: &mut impl crate::stream::ReadAt,
        id: u32,
        dest: &mut [u8],
    ) -> Result<usize, Error> {
        let (offset, n) = self.piece_range(r, id)?;
        let out = dest
            .get_mut(..n)
            .ok_or(Error::ScratchTooSmall { required: n })?;
        if n != 0 {
            r.read_at(offset, out)?;
        }
        Ok(n)
    }

    /// Deliver a token as raw bytes, including pieces larger than scratch.
    pub fn visit_piece(
        &self,
        r: &mut impl crate::stream::ReadAt,
        id: u32,
        scratch: &mut [u8],
        mut write: impl FnMut(&[u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (mut offset, mut remaining) = self.piece_range(r, id)?;
        if remaining > 0 && scratch.is_empty() {
            return Err(Error::ScratchTooSmall { required: 1 });
        }
        while remaining > 0 {
            let n = remaining.min(scratch.len());
            r.read_at(offset, &mut scratch[..n])?;
            write(&scratch[..n])?;
            offset += n as u64;
            remaining -= n;
        }
        Ok(())
    }
}
