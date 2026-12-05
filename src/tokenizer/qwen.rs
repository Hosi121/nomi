//! Qwen2 ByteLevel BPE with NFC tables carried in the vocabulary file.
use super::{CODEPOINT_MASK, LETTER, NUMBER, SPACE, take};
use crate::Error;

pub const MAGIC: &[u8; 8] = b"NOMIQT01";
pub const HEADER: usize = 64;
pub struct Qwen<'a> {
    offsets: &'a [u32],
    initial: &'a [u32],
    merges: &'a [[u32; 3]],
    classes: &'a [u32],
    ccc: &'a [u32],
    decomp: &'a [[u32; 2]],
    scalars: &'a [u32],
    composition: &'a [[u32; 3]],
    pool: &'a [u8],
    first_added: usize,
    limit: u32,
    eos: u32,
}

impl<'a> Qwen<'a> {
    pub fn load(data: &'a [u8]) -> Result<Self, Error> {
        if !cfg!(target_endian = "little") || data.get(..8) != Some(MAGIC) {
            return Err(Error::InvalidModel);
        }
        let mut rest = &data[8..];
        let h = take::<u32>(&mut rest, 14)?;
        let n = h[0] as usize;
        if n == 0 || h[0] > h[1] || h[3] > h[0] || h[10] >= h[0] || h[11..] != [0; 3] {
            return Err(Error::InvalidModel);
        }
        let offsets = take::<u32>(&mut rest, n.checked_add(1).ok_or(Error::SizeOverflow)?)?;
        let initial = take::<u32>(&mut rest, 256)?;
        let merges = take::<[u32; 3]>(&mut rest, h[2] as usize)?;
        let classes = take::<u32>(&mut rest, h[4] as usize)?;
        let ccc = take::<u32>(&mut rest, h[5] as usize)?;
        let decomp = take::<[u32; 2]>(&mut rest, h[6] as usize)?;
        let scalars = take::<u32>(&mut rest, h[7] as usize)?;
        let composition = take::<[u32; 3]>(&mut rest, h[8] as usize)?;
        let first_added = n - h[3] as usize;
        if rest.len() != h[9] as usize
            || offsets[0] != 0
            || offsets[n] != h[9]
            || offsets.windows(2).any(|w| w[0] >= w[1])
            || initial.iter().any(|&id| id as usize >= first_added)
            || merges
                .iter()
                .any(|m| m.iter().any(|&v| v as usize >= first_added))
            || merges.windows(2).any(|w| w[0][..2] >= w[1][..2])
            || classes
                .windows(2)
                .any(|w| (w[0] & CODEPOINT_MASK) >= (w[1] & CODEPOINT_MASK))
            || classes
                .iter()
                .any(|&v| v >> 21 > SPACE || v & CODEPOINT_MASK > 0x10ffff)
            || ccc.windows(2).any(|w| w[0] >> 8 >= w[1] >> 8)
            || decomp.windows(2).any(|w| w[0][0] >= w[1][0])
            || scalars.iter().any(|&c| char::from_u32(c).is_none())
            || decomp.iter().any(|&[_, v]| {
                (v >> 24) == 0 || (v & 0xffffff) as usize + (v >> 24) as usize > scalars.len()
            })
            || composition.windows(2).any(|w| w[0][..2] >= w[1][..2])
            || composition.iter().any(|v| char::from_u32(v[2]).is_none())
        {
            return Err(Error::InvalidModel);
        }
        let model = Self {
            offsets,
            initial,
            merges,
            classes,
            ccc,
            decomp,
            scalars,
            composition,
            pool: rest,
            first_added,
            limit: h[1],
            eos: h[10],
        };
        for id in first_added..n {
            core::str::from_utf8(model.piece(id as u32)?).map_err(|_| Error::InvalidModel)?;
        }
        Ok(model)
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }
    pub fn vocab(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn piece(&self, id: u32) -> Result<&'a [u8], Error> {
        if id >= self.limit {
            return Err(Error::Length);
        }
        let i = id as usize;
        if i >= self.vocab() {
            return Ok(&[]);
        }
        Ok(&self.pool[self.offsets[i] as usize..self.offsets[i + 1] as usize])
    }

    fn decompose(&self, c: u32, mut emit: impl FnMut(u32)) {
        // UAX #15 algorithmic Hangul decomposition.
        if (0xac00..0xac00 + 11172).contains(&c) {
            let s = c - 0xac00;
            emit(0x1100 + s / 588);
            emit(0x1161 + (s % 588) / 28);
            if !s.is_multiple_of(28) {
                emit(0x11a7 + s % 28);
            }
        } else if let Ok(i) = self.decomp.binary_search_by_key(&c, |v| v[0]) {
            let span = self.decomp[i][1];
            for &v in &self.scalars[(span & 0xffffff) as usize..][..(span >> 24) as usize] {
                emit(v);
            }
        } else {
            emit(c);
        }
    }
    fn combining(&self, c: u32) -> u8 {
        self.ccc
            .binary_search_by_key(&c, |v| v >> 8)
            .map_or(0, |i| self.ccc[i] as u8)
    }
    fn compose(&self, a: u32, b: u32) -> Option<u32> {
        if (0x1100..0x1100 + 19).contains(&a) && (0x1161..0x1161 + 21).contains(&b) {
            return Some(0xac00 + 588 * (a - 0x1100) + 28 * (b - 0x1161));
        }
        if (0xac00..0xac00 + 11172).contains(&a)
            && (a - 0xac00).is_multiple_of(28)
            && (0x11a8..0x11a8 + 27).contains(&b)
        {
            return Some(a + b - 0x11a7);
        }
        self.composition
            .binary_search_by_key(&(a, b), |v| (v[0], v[1]))
            .ok()
            .map(|i| self.composition[i][2])
    }
    /// Count the canonical decomposition so arbitrary combining sequences never need a heap.
    pub fn capacity(&self, text: &str) -> Result<(usize, usize), Error> {
        let mut count = 0usize;
        for ch in text.chars() {
            self.decompose(ch as u32, |_| count = count.saturating_add(1));
        }
        // A composed scalar may occupy more UTF-8 bytes than the inputs together.
        let max = count.checked_mul(4).ok_or(Error::SizeOverflow)?;
        Ok((max, count))
    }
    fn normalize<'b>(&self, text: &str, work: &'b mut [u32]) -> Result<&'b str, Error> {
        let need = self.capacity(text)?.1;
        if work.len() < need {
            return Err(Error::ScratchTooSmall { required: need });
        }
        let mut n = 0;
        for ch in text.chars() {
            self.decompose(ch as u32, |c| {
                let class = self.combining(c);
                let mut i = n;
                if class != 0 {
                    while i > 0 && self.combining(work[i - 1]) > class {
                        work[i] = work[i - 1];
                        i -= 1;
                    }
                }
                work[i] = c;
                n += 1;
            });
        }
        let mut starter = None;
        let mut last = 0;
        let mut len = 0;
        for i in 0..n {
            let c = work[i];
            let class = self.combining(c);
            if (last == 0 || last < class)
                && let Some(index) = starter
                && let Some(v) = self.compose(work[index], c)
            {
                work[index] = v;
                continue;
            }
            work[len] = c;
            if class == 0 {
                starter = Some(len);
            }
            last = class;
            len += 1;
        }
        let bytes = bytemuck::cast_slice_mut::<u32, u8>(&mut work[..len]);
        let mut written = 0;
        for i in 0..len {
            let ch = char::from_u32(u32::from_le_bytes(
                bytes[4 * i..4 * i + 4].try_into().unwrap(),
            ))
            .ok_or(Error::InvalidModel)?;
            written += ch.encode_utf8(&mut bytes[written..]).len();
        }
        core::str::from_utf8(&bytes[..written]).map_err(|_| Error::InvalidModel)
    }
    fn category(&self, c: char) -> u32 {
        let i = self
            .classes
            .partition_point(|&x| (x & CODEPOINT_MASK) <= c as u32);
        if i == 0 { 0 } else { self.classes[i - 1] >> 21 }
    }
    /// Order of alternatives in the checkpoint's Split regular expression.
    fn pretoken(&self, text: &str) -> usize {
        let mut chars = text.char_indices();
        let (_, first) = chars.next().unwrap();
        if first == '\'' {
            for suffix in ["re", "ve", "ll", "s", "t", "m", "d"] {
                let mut tail = text[1..].chars();
                let mut len = 1;
                if suffix.chars().all(|want| {
                    tail.next().is_some_and(|c| {
                        len += c.len_utf8();
                        c.eq_ignore_ascii_case(&want) || (want == 's' && c == 'ſ')
                    })
                }) {
                    return len;
                }
            }
        }
        let kind = self.category(first);
        let newline = |c: char| matches!(c, '\r' | '\n');
        let mut end = first.len_utf8();
        let next = chars.clone().next();
        if kind == LETTER
            || (kind != NUMBER
                && !newline(first)
                && next.is_some_and(|(_, c)| self.category(c) == LETTER))
        {
            for (i, c) in chars {
                if self.category(c) != LETTER {
                    break;
                }
                end = i + c.len_utf8();
            }
            return end;
        }
        if kind == NUMBER {
            return end;
        }
        if kind == 0 || (first == ' ' && next.is_some_and(|(_, c)| self.category(c) == 0)) {
            for (i, c) in chars.clone() {
                if self.category(c) != 0 {
                    break;
                }
                end = i + c.len_utf8();
            }
            for c in text[end..].chars().take_while(|&c| newline(c)) {
                end += c.len_utf8();
            }
            return end;
        }
        let mut last_newline = if newline(first) { end } else { 0 };
        let mut previous = 0;
        for (i, c) in chars {
            if self.category(c) != SPACE {
                break;
            }
            previous = i;
            end = i + c.len_utf8();
            if newline(c) {
                last_newline = end;
            }
        }
        if last_newline > 0 {
            last_newline
        } else if end < text.len() && previous > 0 {
            previous
        } else {
            end
        }
    }
    fn bpe(&self, bytes: &[u8], out: &mut [u32]) -> Result<usize, Error> {
        let work = out.get_mut(..bytes.len()).ok_or(Error::Length)?;
        for (tok, &b) in work.iter_mut().zip(bytes) {
            *tok = self.initial[b as usize];
        }
        let mut n = work.len();
        while n > 1 {
            let mut best = None;
            for pair in work[..n].windows(2) {
                if let Ok(i) = self
                    .merges
                    .binary_search_by_key(&(pair[0], pair[1]), |v| (v[0], v[1]))
                {
                    let m = self.merges[i];
                    if best.is_none_or(|prev: [u32; 3]| m[2] < prev[2]) {
                        best = Some(m);
                    }
                }
            }
            let Some([a, b, id]) = best else {
                break;
            };
            let (mut read, mut write) = (0, 0);
            while read < n {
                if read + 1 < n && work[read] == a && work[read + 1] == b {
                    work[write] = id;
                    read += 2;
                } else {
                    work[write] = work[read];
                    read += 1;
                }
                write += 1;
            }
            n = write;
        }
        Ok(n)
    }
    fn plain(&self, text: &str, out: &mut [u32], work: &mut [u32]) -> Result<usize, Error> {
        let mut s = self.normalize(text, work)?;
        let mut n = 0;
        while !s.is_empty() {
            let (piece, tail) = s.split_at(self.pretoken(s));
            n += self.bpe(piece.as_bytes(), &mut out[n..])?;
            s = tail;
        }
        Ok(n)
    }
    pub fn encode(
        &self,
        mut text: &str,
        out: &mut [u32],
        work: &mut [u32],
    ) -> Result<usize, Error> {
        let mut n = 0;
        while !text.is_empty() {
            let mut special = None;
            for id in self.first_added..self.vocab() {
                let piece = core::str::from_utf8(self.piece(id as u32)?)
                    .map_err(|_| Error::InvalidModel)?;
                if let Some(at) = text.find(piece)
                    && special.is_none_or(|(i, len, _)| at < i || (at == i && piece.len() > len))
                {
                    special = Some((at, piece.len(), id as u32));
                }
            }
            let Some((i, len, id)) = special else {
                return Ok(n + self.plain(text, &mut out[n..], work)?);
            };
            n += self.plain(&text[..i], &mut out[n..], work)?;
            *out.get_mut(n).ok_or(Error::Length)? = id;
            n += 1;
            text = &text[i + len..];
        }
        Ok(n)
    }
}
