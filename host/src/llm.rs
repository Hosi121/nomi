use anyhow::{Context, Result, anyhow, ensure};
use nomi::llm::Llama;
use std::{
    fs,
    io::{self, Write},
};

/// Read the llama2.c tokenizer. The host keeps a search index for BPE merges.
struct Vocab {
    entries: Vec<(f32, Vec<u8>)>,
    ids: std::collections::HashMap<Vec<u8>, u32>,
}

impl Vocab {
    fn read(bytes: &[u8], size: usize) -> Result<Self> {
        let mut data = bytes.get(4..).context("missing tokenizer header")?;
        let mut entries = Vec::with_capacity(size);
        let mut ids = std::collections::HashMap::new();
        for i in 0..size {
            let (hdr, rest) = data.split_at_checked(8).context("truncated entry")?;
            let score = f32::from_le_bytes(hdr[..4].try_into()?);
            let len = u32::from_le_bytes(hdr[4..].try_into()?) as usize;
            let (piece, rest) = rest.split_at_checked(len).context("truncated piece")?;
            ids.insert(piece.to_vec(), i as u32);
            entries.push((score, piece.to_vec()));
            data = rest;
        }
        ensure!(data.is_empty());
        Ok(Self { entries, ids })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut tokens = vec![1];
        if !text.is_empty() {
            tokens.push(*self.ids.get(&b" "[..]).context("missing space")?);
        }
        for ch in text.chars() {
            let mut buf = [0; 4];
            let b = ch.encode_utf8(&mut buf).as_bytes();
            if let Some(&id) = self.ids.get(b) {
                tokens.push(id);
            } else {
                for &v in b {
                    let id = u32::from(v) + 3;
                    ensure!((id as usize) < self.entries.len(), "missing byte fallback");
                    tokens.push(id);
                }
            }
        }
        let mut joined = Vec::new();
        loop {
            let mut best = None;
            let mut score = f32::NEG_INFINITY;
            for (i, pair) in tokens.windows(2).enumerate() {
                joined.clear();
                joined.extend_from_slice(&self.entries[pair[0] as usize].1);
                joined.extend_from_slice(&self.entries[pair[1] as usize].1);
                if let Some(&id) = self.ids.get(&joined)
                    && self.entries[id as usize].0 > score
                {
                    score = self.entries[id as usize].0;
                    best = Some((i, id));
                }
            }
            let Some((i, id)) = best else {
                break;
            };
            tokens[i] = id;
            tokens.remove(i + 1);
        }
        Ok(tokens)
    }

    fn write_piece(&self, prev: u32, id: u32, out: &mut impl Write) -> Result<()> {
        let mut piece = self.entries[id as usize].1.as_slice();
        if prev == 1 {
            piece = piece.strip_prefix(b" ").unwrap_or(piece);
        }
        if piece.len() == 6
            && piece.starts_with(b"<0x")
            && piece.ends_with(b">")
            && let Ok(s) = core::str::from_utf8(&piece[3..5])
            && let Ok(b) = u8::from_str_radix(s, 16)
        {
            out.write_all(&[b])?;
        } else {
            out.write_all(piece)?;
        }
        Ok(())
    }
}

pub fn generate(path: &str, tokenizer: &str, text: &str, count: usize) -> Result<()> {
    let data = fs::read(path)?;
    let m = Llama::load_v0(&data).map_err(|e| anyhow!("{e:?}"))?;
    let c = m.config();
    let v = Vocab::read(&fs::read(tokenizer)?, c.vocab)?;
    let prompt = v.encode(text)?;
    let capacity = prompt
        .len()
        .checked_add(count.saturating_sub(1))
        .context("context size")?;
    let size = c
        .arena_elements(capacity)
        .map_err(|e| anyhow!("context {capacity}: {e:?}"))?;
    let mut arena = vec![0.; size];
    let mut session = m
        .session(capacity, &mut arena)
        .map_err(|e| anyhow!("{e:?}"))?;
    let mut logits = session.prefill(&prompt).map_err(|e| anyhow!("{e:?}"))?;
    let mut prev = *prompt.last().unwrap();
    let mut stdout = io::stdout().lock();
    stdout.write_all(text.as_bytes())?;
    for i in 0..count {
        let token = logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(best, max), (j, &v)| {
                if v > max { (j, v) } else { (best, max) }
            })
            .0 as u32;
        if token == 1 || token == 2 {
            break;
        }
        v.write_piece(prev, token, &mut stdout)?;
        prev = token;
        if i + 1 < count {
            logits = session.step(token).map_err(|e| anyhow!("{e:?}"))?;
        }
    }
    writeln!(stdout)?;
    eprintln!(
        "FP32 checkpoint {} bytes; context {} tokens; arena {} bytes (KV {} bytes)",
        data.len(),
        capacity,
        size * 4,
        c.kv_elements(capacity).unwrap() * 4
    );
    Ok(())
}

pub fn logits(path: &str, tokens: &str, dest: &str) -> Result<()> {
    let data = fs::read(path)?;
    let m = Llama::load_v0(&data).map_err(|e| anyhow!("{e:?}"))?;
    let ids = tokens
        .split(',')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let mut arena = vec![
        0.;
        m.config()
            .arena_elements(ids.len())
            .map_err(|e| anyhow!("{e:?}"))?
    ];
    let mut s = m
        .session(ids.len(), &mut arena)
        .map_err(|e| anyhow!("{e:?}"))?;
    let mut output = Vec::new();
    for id in ids {
        for &v in s.step(id).map_err(|e| anyhow!("{e:?}"))? {
            output.extend(v.to_le_bytes());
        }
    }
    fs::write(dest, output)?;
    Ok(())
}
