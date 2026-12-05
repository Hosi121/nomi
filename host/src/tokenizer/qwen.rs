//! Pack the Qwen2 tokenizer and the Unicode tables needed for device-side NFC.
use super::{byte_chars, classes, error};
use anyhow::{Context, Result, ensure};
use nomi::tokenizer::qwen::{MAGIC, Qwen};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::Path,
};
use unicode_normalization_alignments::char::{
    canonical_combining_class, compose, decompose_canonical,
};

const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

struct Normalization {
    combining: Vec<u32>,
    index: Vec<[u32; 2]>,
    scalars: Vec<u32>,
    composition: Vec<[u32; 3]>,
}
impl Normalization {
    fn build() -> Result<Self> {
        let mut table = Self {
            combining: vec![],
            index: vec![],
            scalars: vec![],
            composition: vec![],
        };
        let mut candidates = BTreeSet::new();
        let mut seq = Vec::new();
        for ch in (0..=0x10ffff).filter_map(char::from_u32) {
            let c = ch as u32;
            let cc = canonical_combining_class(ch);
            if cc != 0 {
                table.combining.push((c << 8) | u32::from(cc));
            }
            if (0xac00..0xac00 + 11172).contains(&c) {
                continue;
            }
            seq.clear();
            decompose_canonical(ch, |v| seq.push(v));
            if seq == [ch] {
                continue;
            }
            ensure!(table.scalars.len() < 1 << 24 && seq.len() < 256);
            table
                .index
                .push([c, table.scalars.len() as u32 | (seq.len() as u32) << 24]);
            table.scalars.extend(seq.iter().map(|&v| v as u32));
            candidates.insert(ch);
            candidates.extend(seq.iter().copied());
        }
        for &a in &candidates {
            for &b in &candidates {
                if let Some(c) = compose(a, b) {
                    table.composition.push([a as u32, b as u32, c as u32]);
                }
            }
        }
        Ok(table)
    }
}

pub fn pack(j: &Value, c: &Value, dest: &Path) -> Result<()> {
    let m = &j["model"];
    let bytelevel =
        json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
    ensure!(
        j["normalizer"] == json!({"type":"NFC"})
            && j["decoder"] == bytelevel
            && j["post_processor"] == bytelevel
            && j["pre_tokenizer"]
                == json!({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":SPLIT},"behavior":"Isolated","invert":false},bytelevel]}),
        "unsupported Qwen2 text normalization or split profile"
    );
    ensure!(
        m["type"] == "BPE"
            && m["dropout"].is_null()
            && m["unk_token"].is_null()
            && (m["continuing_subword_prefix"].is_null() || m["continuing_subword_prefix"] == "")
            && (m["end_of_word_suffix"].is_null() || m["end_of_word_suffix"] == "")
            && m["byte_fallback"] != true
            && m["ignore_merges"] != true,
        "unsupported BPE model"
    );
    let vocab = m["vocab"].as_object().context("vocabulary")?;
    let id = |s: &str| -> Result<u32> {
        Ok(vocab
            .get(s)
            .and_then(Value::as_u64)
            .with_context(|| format!("unknown BPE token {s:?}"))?
            .try_into()?)
    };
    let bytes = byte_chars();
    let inverse: HashMap<_, _> = bytes
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i as u8))
        .collect();
    let mut pieces = vec![Vec::new(); vocab.len()];
    for key in vocab.keys() {
        let slot = pieces.get_mut(id(key)? as usize).context("BPE id")?;
        ensure!(
            slot.is_empty() && !key.is_empty(),
            "duplicate or empty token"
        );
        for c in key.chars() {
            slot.push(*inverse.get(&c).context("byte alphabet")?);
        }
    }
    let added = j["added_tokens"].as_array().context("added tokens")?;
    for entry in added {
        ensure!(
            entry["id"] == pieces.len()
                && ["single_word", "lstrip", "rstrip", "normalized"]
                    .iter()
                    .all(|k| entry[*k] == false),
            "expected consecutive literal added tokens"
        );
        let literal = entry["content"].as_str().context("added literal")?;
        ensure!(!literal.is_empty());
        pieces.push(literal.as_bytes().to_vec());
    }
    let mut merges = Vec::new();
    for (rank, m) in m["merges"]
        .as_array()
        .context("merge ranks")?
        .iter()
        .enumerate()
    {
        let (a, b) = if let Some(s) = m.as_str() {
            s.split_once(' ').context("merge")?
        } else {
            let pair = m.as_array().context("merge pair")?;
            ensure!(pair.len() == 2);
            (
                pair[0].as_str().context("left token")?,
                pair[1].as_str().context("right token")?,
            )
        };
        let joined = id(&format!("{a}{b}"))?;
        ensure!(
            joined as usize == 256 + rank,
            "token IDs must follow merge rank"
        );
        merges.push([id(a)?, id(b)?, joined]);
    }
    merges.sort_unstable();
    let classes = classes();
    let norm = Normalization::build()?;
    let model_vocab: u32 = c["vocab_size"]
        .as_u64()
        .context("model vocabulary")?
        .try_into()?;
    let eos: u32 = c["eos_token_id"].as_u64().context("EOS")?.try_into()?;
    let mut offsets = vec![0u32];
    for piece in &pieces {
        offsets.push(
            offsets
                .last()
                .unwrap()
                .checked_add(piece.len().try_into()?)
                .context("piece table overflow")?,
        );
    }
    let mut out = MAGIC.to_vec();
    let mut word = |v: u32| out.extend(v.to_le_bytes());
    for n in [
        pieces.len(),
        model_vocab as usize,
        merges.len(),
        added.len(),
        classes.len(),
        norm.combining.len(),
        norm.index.len(),
        norm.scalars.len(),
        norm.composition.len(),
        *offsets.last().unwrap() as usize,
        eos as usize,
        0,
        0,
        0,
    ] {
        word(n.try_into()?);
    }
    for off in offsets {
        word(off);
    }
    for ch in bytes {
        word(id(&ch.to_string())?);
    }
    for v in merges
        .into_iter()
        .flatten()
        .chain(classes)
        .chain(norm.combining)
        .chain(norm.index.into_iter().flatten())
        .chain(norm.scalars)
        .chain(norm.composition.into_iter().flatten())
    {
        word(v);
    }
    for piece in pieces {
        out.extend(piece);
    }
    let profile = Qwen::load(&out).map_err(error)?;
    eprintln!(
        "{} tokens, {} bytes mapped tokenizer",
        profile.vocab(),
        out.len()
    );
    fs::write(dest, out)?;
    Ok(())
}
