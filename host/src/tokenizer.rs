mod qwen;
use anyhow::{Context, Result, anyhow, ensure};
use nomi::tokenizer::{LETTER, MAGIC, NUMBER, SENTENCEPIECE_MAGIC, SPACE, Tokenizer};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    io::{self, BufRead, Write},
    path::Path,
};
use unicode_general_category::{GeneralCategory, get_general_category};

fn error(e: nomi::Error) -> anyhow::Error {
    anyhow!("{e:?}")
}

fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0u8..=255 {
        let code = if matches!(b,33..=126|161..=172|174..=255) {
            u32::from(b)
        } else {
            let n = next;
            next += 1;
            n
        };
        table[b as usize] = char::from_u32(code).unwrap();
    }
    table
}
fn classes() -> Vec<u32> {
    use GeneralCategory::*;
    let mut data = vec![];
    let mut prev = 0;
    for n in 0..=0x10ffff {
        let Some(c) = char::from_u32(n) else {
            continue;
        };
        let kind = if c.is_numeric() {
            NUMBER
        } else if c.is_whitespace() {
            SPACE
        } else if matches!(
            get_general_category(c),
            UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
        ) {
            LETTER
        } else {
            0
        };
        if kind != prev {
            data.push(n | (kind << 21));
            prev = kind;
        }
    }
    data
}

pub fn pack(root: &Path, dest: &Path) -> Result<()> {
    let j: Value = serde_json::from_slice(&fs::read(root.join("tokenizer.json"))?)?;
    let c: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    if c["model_type"] == "qwen2" {
        return qwen::pack(&j, &c, dest);
    }
    let m = &j["model"];
    let sp = m["byte_fallback"] == true;
    ensure!(
        m["type"] == "BPE"
            && m["dropout"].is_null()
            && m["continuing_subword_prefix"].is_null()
            && m["end_of_word_suffix"].is_null()
            && m["ignore_merges"] != true,
        "unsupported BPE configuration"
    );
    if sp {
        ensure!(
            m["unk_token"] == "<unk>"
                && j["pre_tokenizer"].is_null()
                && j["normalizer"]
                    == json!({"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]})
                && j["decoder"]
                    == json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]})
                && j["post_processor"]["single"]
                    == json!([{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}])
                && m["vocab"]["<s>"] == 1
                && m["vocab"]["▁"].is_number(),
            "expected Llama SentencePiece BPE with BOS"
        );
    } else {
        ensure!(
            j["normalizer"].is_null()
                && j["post_processor"].is_null()
                && j["decoder"]["type"] == "ByteLevel"
                && m["unk_token"].is_null()
                && j["pre_tokenizer"]
                    == json!({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]}),
            "expected Digits followed by ByteLevel"
        );
    }
    let vocab = m["vocab"].as_object().context("vocabulary")?;
    ensure!(!vocab.is_empty() && vocab.len() <= 65535);
    let id = |name: &str| -> Result<u16> {
        u16::try_from(
            vocab
                .get(name)
                .and_then(Value::as_u64)
                .with_context(|| format!("undefined token {name:?}"))?,
        )
        .context("token exceeds u16")
    };
    let mut added = Vec::new();
    let mut literal = HashMap::new();
    for t in j["added_tokens"].as_array().context("added tokens")? {
        let piece = t["content"].as_str().context("added token text")?;
        let index = id(piece)?;
        ensure!(
            !piece.is_empty()
                && t["id"] == u64::from(index)
                && ["single_word", "lstrip", "rstrip", "normalized"]
                    .iter()
                    .all(|k| t[*k] == false),
            "unsupported added token {piece}"
        );
        added.push(index);
        literal.insert(index, piece.as_bytes());
    }
    let chars = byte_chars();
    let inverse: HashMap<_, _> = chars
        .iter()
        .enumerate()
        .map(|(b, &c)| (c, b as u8))
        .collect();
    let mut pieces = vec![Vec::new(); vocab.len()];
    let mut singles = Vec::new();
    for name in vocab.keys() {
        let tok = id(name)?;
        let part = pieces
            .get_mut(usize::from(tok))
            .context("token id out of range")?;
        ensure!(part.is_empty(), "duplicate token ID");
        if let Some(s) = literal.get(&tok) {
            part.extend_from_slice(s);
        } else if sp {
            if name.len() == 6 && name.starts_with("<0x") && name.ends_with('>') {
                let code = name.get(3..5).context("invalid byte token")?;
                part.push(u8::from_str_radix(code, 16)?);
            } else {
                part.extend(name.replace('▁', " ").as_bytes());
                let mut chars = name.chars();
                if let Some(ch) = chars.next()
                    && chars.next().is_none()
                {
                    singles.push([ch as u32, u32::from(tok)]);
                }
            }
        } else {
            for c in name.chars() {
                part.push(*inverse.get(&c).context("invalid ByteLevel character")?);
            }
        }
        ensure!(!part.is_empty());
    }
    let mut merges = Vec::new();
    for (rank, v) in m["merges"]
        .as_array()
        .context("merge list")?
        .iter()
        .enumerate()
    {
        let (a, b) = if let Some(s) = v.as_str() {
            s.split_once(' ').context("merge")?
        } else {
            let pair = v.as_array().context("merge pair")?;
            ensure!(pair.len() == 2);
            (
                pair[0].as_str().context("left token")?,
                pair[1].as_str().context("right token")?,
            )
        };
        merges.push([
            id(a)?,
            id(b)?,
            id(&format!("{a}{b}"))?,
            u16::try_from(rank)?,
        ]);
    }
    merges.sort_unstable_by_key(|m| (m[0], m[1]));
    let categories = if sp {
        singles.sort_unstable();
        singles.into_iter().flatten().collect()
    } else {
        classes()
    };
    let eos = c["eos_token_id"].as_u64().context("EOS token")?;
    let mut data = if sp { SENTENCEPIECE_MAGIC } else { MAGIC }.to_vec();
    let bytes: usize = pieces.iter().map(Vec::len).sum();
    for n in [
        pieces.len(),
        merges.len(),
        categories.len(),
        added.len(),
        bytes,
        eos.try_into()?,
    ] {
        data.extend(u32::try_from(n)?.to_le_bytes());
    }
    for (byte, ch) in chars.into_iter().enumerate() {
        let key = if sp {
            format!("<0x{byte:02X}>")
        } else {
            ch.to_string()
        };
        let v = if vocab.contains_key(&key) {
            id(&key)?
        } else {
            u16::MAX
        };
        data.extend(v.to_le_bytes());
    }
    for &tok in &added {
        data.extend(tok.to_le_bytes());
    }
    if !added.len().is_multiple_of(2) {
        data.extend([0; 2]);
    }
    let mut offset = 0u32;
    for p in &pieces {
        data.extend(offset.to_le_bytes());
        offset += u32::try_from(p.len())?;
    }
    data.extend(offset.to_le_bytes());
    for pair in merges {
        for v in pair {
            data.extend(v.to_le_bytes());
        }
    }
    for p in categories {
        data.extend(p.to_le_bytes());
    }
    for p in pieces {
        data.extend(p);
    }
    let tokenizer = Tokenizer::load(&data).map_err(error)?;
    eprintln!(
        "{} tokens, {} bytes mapped tokenizer",
        tokenizer.vocab(),
        data.len()
    );
    fs::write(dest, data)?;
    Ok(())
}

pub fn ids(t: &nomi::tokenizer::Encoder<'_>, text: &str) -> Result<Vec<u32>> {
    let (capacity, scratch) = t.capacity(text).map_err(error)?;
    let mut ids = vec![0; capacity];
    let mut work = vec![0; scratch];
    let n = t.encode(text, &mut ids, &mut work).map_err(error)?;
    ids.truncate(n);
    Ok(ids)
}
pub fn tokenize(path: &str, text: Option<&str>) -> Result<()> {
    let bytes = fs::read(path)?;
    let t = nomi::tokenizer::Encoder::load(&bytes).map_err(error)?;
    if let Some(text) = text {
        let ids = ids(&t, text)?;
        println!(
            "{}",
            ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
        );
    } else {
        // JSON Lines transports arbitrary Unicode, newlines and empty prompts.
        let mut out = io::BufWriter::new(io::stdout().lock());
        for line in io::stdin().lock().lines() {
            let prompt: String = serde_json::from_str(&line?)?;
            serde_json::to_writer(&mut out, &ids(&t, &prompt)?)?;
            writeln!(out)?;
        }
    }
    Ok(())
}
