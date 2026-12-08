use crate::model_file::{ModelFile, PartWriter};
use anyhow::{Context, Result, anyhow, bail, ensure};
use nomi::{
    Error,
    llm::{Config, Decoder, KvPrecision, Llama, Tensor, Weights},
    stream::{Header, Layout, Precision, ReadAt, StreamWeights, layer_tensors},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};
use tempfile::NamedTempFile;

fn error(e: Error) -> anyhow::Error {
    anyhow!("{e:?}")
}

fn hf_name(t: Tensor) -> String {
    let (layer, name) = match t {
        Tensor::Embedding => return "model.embed_tokens.weight".into(),
        Tensor::FinalNorm => return "model.norm.weight".into(),
        Tensor::Classifier => return "lm_head.weight".into(),
        Tensor::AttentionNorm(l) => (l, "input_layernorm"),
        Tensor::Query(l) => (l, "self_attn.q_proj"),
        Tensor::Key(l) => (l, "self_attn.k_proj"),
        Tensor::Value(l) => (l, "self_attn.v_proj"),
        Tensor::AttentionOut(l) => (l, "self_attn.o_proj"),
        Tensor::FfnNorm(l) => (l, "post_attention_layernorm"),
        Tensor::Gate(l) => (l, "mlp.gate_proj"),
        Tensor::Up(l) => (l, "mlp.up_proj"),
        Tensor::Down(l) => (l, "mlp.down_proj"),
    };
    format!("model.layers.{layer}.{name}.weight")
}

fn header(config: &Value, dtype: &str) -> Result<Header> {
    ensure!(
        matches!(config["model_type"].as_str(), Some("llama" | "qwen2"))
            && config["hidden_act"] == "silu",
        "expected Llama or Qwen2 with SiLU"
    );
    for key in ["attention_bias", "mlp_bias"] {
        ensure!(
            config[key].is_null() || config[key] == false,
            "unsupported {key}"
        );
    }
    ensure!(
        config["rope_scaling"].is_null() && config["rope_parameters"].is_null(),
        "scaled RoPE is unsupported"
    );
    ensure!(
        config["use_sliding_window"] != true
            && (config["layer_types"].is_null()
                || config["layer_types"]
                    .as_array()
                    .is_some_and(|v| v.iter().all(|t| t == "full_attention"))),
        "sliding-window or hybrid attention unsupported"
    );
    let integer = |k: &str| -> Result<usize> {
        Ok(config[k]
            .as_u64()
            .with_context(|| format!("missing {k}"))?
            .try_into()?)
    };
    let c = Config {
        dim: integer("hidden_size")?,
        hidden: integer("intermediate_size")?,
        layers: integer("num_hidden_layers")?,
        heads: integer("num_attention_heads")?,
        kv_heads: integer("num_key_value_heads")?,
        vocab: integer("vocab_size")?,
        max_context: integer("max_position_embeddings")?,
    };
    ensure!(
        c.heads > 0 && (config["head_dim"].is_null() || integer("head_dim")? == c.dim / c.heads),
        "unsupported head dimension"
    );
    Ok(Header {
        config: c,
        precision: match dtype {
            "BF16" => Precision::Bf16,
            "F32" => Precision::F32,
            _ => bail!("unsupported safetensors dtype {dtype}"),
        },
        tied: config["tie_word_embeddings"].as_bool().unwrap_or(false),
        qkv_bias: config["model_type"] == "qwen2",
        split_rope: !config["rope_interleaved"].as_bool().unwrap_or(false),
        theta: config["rope_theta"].as_f64().unwrap_or(10000.) as f32,
        epsilon: config["rms_norm_eps"].as_f64().context("RMS epsilon")? as f32,
    })
}

// Original BF16 or F32 rows are consumed in groups of up to 32 weights.
fn write_quantized(
    input: &mut impl Read,
    out: &mut impl Write,
    rows: usize,
    cols: usize,
    src: Precision,
    dst: Precision,
) -> Result<()> {
    let width = src.block().1;
    let limit = if dst == Precision::W4 { 7. } else { 127. };
    let mut bytes = [0u8; 128];
    for _ in 0..rows {
        for start in (0..cols).step_by(32) {
            let n = (cols - start).min(32);
            input.read_exact(&mut bytes[..n * width])?;
            let mut values = [0f32; 32];
            for (v, b) in values[..n]
                .iter_mut()
                .zip(bytes[..n * width].chunks_exact(width))
            {
                *v = if src == Precision::Bf16 {
                    f32::from_bits(u32::from(u16::from_le_bytes(b.try_into()?)) << 16)
                } else {
                    f32::from_le_bytes(b.try_into()?)
                };
                ensure!(v.is_finite(), "non-finite weight");
            }
            if dst == Precision::F32 {
                for &v in &values[..n] {
                    out.write_all(&v.to_le_bytes())?;
                }
                continue;
            }
            let max = values.iter().fold(0f32, |m, v| m.max(v.abs()));
            let raw = (max / limit).to_bits();
            let round = (raw + 0x7fff + ((raw >> 16) & 1)) >> 16;
            let bits = if max > 0. { round.max(1) } else { 0 };
            let scale = f32::from_bits(bits << 16);
            out.write_all(&(bits as u16).to_le_bytes())?;
            let mut packed = [0u8; 32];
            if scale != 0. {
                for (i, &v) in values[..n].iter().enumerate() {
                    let q = (v / scale).round().clamp(-limit, limit) as i8 as u8;
                    if dst == Precision::W8 {
                        packed[i] = q;
                    } else {
                        packed[i / 2] |= (q & 15) << ((i % 2) * 4);
                    }
                }
            }
            out.write_all(&packed[..dst.block().1 - 2])?;
        }
    }
    Ok(())
}

fn packed_tensors(h: Header) -> Vec<Tensor> {
    let mut tensors = vec![Tensor::Embedding];
    for l in 0..h.config.layers {
        tensors.extend(layer_tensors(l));
    }
    tensors.push(Tensor::FinalNorm);
    if !h.tied {
        tensors.push(Tensor::Classifier);
    }
    tensors
}

pub fn pack_v0(source: &Path, dest: &Path, mode: Option<&str>) -> Result<()> {
    let bytes = fs::read(source)?;
    let m = Llama::load_v0(&bytes).map_err(error)?;
    let precision = match mode {
        None | Some("f32") => Precision::F32,
        Some("w4") => Precision::W4,
        Some("w8") => Precision::W8,
        _ => bail!("expected f32, w4 or w8"),
    };
    let h = Header {
        config: m.config(),
        precision,
        tied: m.tied(),
        split_rope: false,
        qkv_bias: false,
        theta: 10000.,
        epsilon: 1e-5,
    };
    let layout = Layout::new(h).map_err(error)?;
    let mut tmp = NamedTempFile::new_in(
        dest.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    {
        let mut out = BufWriter::new(tmp.as_file_mut());
        out.write_all(&h.encode().map_err(error)?)?;
        for t in packed_tensors(h) {
            let r = layout.region(t).map_err(error)?;
            let data = m.tensor(t).map_err(error)?;
            let mut raw = bytemuck::cast_slice::<f32, u8>(data);
            let dst = h.precision.tensor(t);
            if dst == Precision::F32 {
                out.write_all(raw)?;
            } else {
                write_quantized(&mut raw, &mut out, r.rows, r.cols, Precision::F32, dst)?;
            }
        }
        out.flush()?;
    }
    ensure!(tmp.as_file().metadata()?.len() == layout.size());
    tmp.persist(dest)?;
    eprintln!(
        "{precision:?} weights, {} bytes, tied embeddings={}",
        layout.size(),
        h.tied
    );
    Ok(())
}

/// Read tensor headers up front. Payloads are copied one tensor at a time.
struct Shard {
    file: File,
    payload: u64,
    bytes: u64,
}
struct Checkpoint {
    shards: Vec<Shard>,
    index: HashMap<String, (usize, Value)>,
}
impl Checkpoint {
    fn open(root: &Path) -> Result<Self> {
        let mut files = BTreeMap::<String, Vec<String>>::new();
        let manifest = root.join("model.safetensors.index.json");
        if manifest.try_exists()? {
            let index: Value = serde_json::from_slice(&fs::read(manifest)?)?;
            for (name, path) in index["weight_map"]
                .as_object()
                .context("missing shard weight_map")?
            {
                let path = path.as_str().context("invalid shard name")?;
                ensure!(
                    !path.is_empty()
                        && Path::new(path)
                            .components()
                            .all(|c| matches!(c, std::path::Component::Normal(_))),
                    "expected relative checkpoint shard path"
                );
                files.entry(path.into()).or_default().push(name.clone());
            }
        } else {
            files.insert("model.safetensors".into(), Vec::new());
        }
        let mut result = Self {
            shards: vec![],
            index: HashMap::new(),
        };
        for (name, tensors) in files {
            let mut file =
                File::open(root.join(&name)).with_context(|| format!("open shard {name}"))?;
            let total = file.metadata()?.len();
            let mut size = [0; 8];
            file.read_exact(&mut size)?;
            let len = u64::from_le_bytes(size);
            ensure!(
                len <= 100_000_000 && len <= total.saturating_sub(8),
                "invalid safetensors header length"
            );
            let mut bytes = vec![0; len.try_into()?];
            file.read_exact(&mut bytes)?;
            let mut index: HashMap<String, Value> = serde_json::from_slice(&bytes)?;
            index.remove("__metadata__");
            let assigned = if tensors.is_empty() {
                index.keys().cloned().collect()
            } else {
                tensors
            };
            for tensor in assigned {
                let meta = index
                    .remove(&tensor)
                    .with_context(|| format!("missing {tensor} in {name}"))?;
                ensure!(
                    result
                        .index
                        .insert(tensor, (result.shards.len(), meta))
                        .is_none(),
                    "duplicate tensor in checkpoint"
                );
            }
            result.shards.push(Shard {
                file,
                payload: 8 + len,
                bytes: total - 8 - len,
            });
        }
        Ok(result)
    }
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub fn pack(root: &Path, dest: &Path, mode: Option<&str>) -> Result<()> {
    let mut file = NamedTempFile::new_in(parent(dest))?;
    let expected = pack_to(root, mode, file.as_file_mut())?;
    ensure!(
        file.as_file().metadata()?.len() == expected,
        "incomplete packed checkpoint"
    );
    file.persist(dest)?;
    Ok(())
}

pub fn pack_parts(root: &Path, dest: &Path, part_mib: u64, mode: Option<&str>) -> Result<()> {
    ensure!(!dest.try_exists()?, "output directory already exists");
    ensure!(
        (1..=1024).contains(&part_mib),
        "expected a part size in 1..=1024 MiB"
    );
    let temp = tempfile::tempdir_in(parent(dest))?;
    let mut out = PartWriter::new(temp.path(), part_mib << 20)?;
    let expected = pack_to(root, mode, &mut out)?;
    ensure!(out.bytes == expected, "incomplete packed checkpoint");
    drop(out);
    fs::rename(temp.path(), dest)?;
    Ok(())
}

fn pack_to(root: &Path, mode: Option<&str>, writer: impl Write) -> Result<u64> {
    let config: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let mut checkpoint = Checkpoint::open(root)?;
    let dtype = checkpoint
        .index
        .get("model.embed_tokens.weight")
        .context("missing embedding")?
        .1["dtype"]
        .as_str()
        .context("embedding dtype")?;
    let mut h = header(&config, dtype)?;
    let source_precision = h.precision;
    if let Some(mode) = mode {
        h.precision = match mode {
            "w4" => Precision::W4,
            "w8" => Precision::W8,
            _ => bail!("expected w4 or w8"),
        };
    }

    let layout = Layout::new(h).map_err(error)?;
    let mut ranges = vec![];
    let mut add_tensor =
        |name: String, r: nomi::stream::Region, vector: bool, precision: Precision| -> Result<()> {
            let expected = if vector {
                vec![r.cols]
            } else {
                vec![r.rows, r.cols]
            };
            let (shard, value) = checkpoint
                .index
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            let source = &checkpoint.shards[*shard];
            ensure!(value["dtype"] == dtype, "{name}: inconsistent dtype");
            let shape = value["shape"].as_array().context("tensor shape")?;
            ensure!(
                shape.len() == expected.len()
                    && shape
                        .iter()
                        .zip(expected)
                        .all(|(n, s)| n.as_u64() == Some(s as u64)),
                "{name}: tensor shape"
            );
            let pair = value["data_offsets"].as_array().context("tensor offsets")?;
            ensure!(pair.len() == 2);
            let (from, to) = (
                pair[0].as_u64().context("offset")?,
                pair[1].as_u64().context("offset")?,
            );
            let width = source_precision.block().1 as u64;
            let bytes = r.rows as u64 * r.cols as u64 * width;
            ensure!(
                to <= source.bytes && to.checked_sub(from) == Some(bytes),
                "{name}: payload extent"
            );
            ranges.push((*shard, source.payload + from, bytes, r, precision));
            Ok(())
        };
    for t in packed_tensors(h) {
        let r = layout.region(t).map_err(error)?;
        let vector = matches!(
            t,
            Tensor::FinalNorm | Tensor::AttentionNorm(_) | Tensor::FfnNorm(_)
        );
        add_tensor(hf_name(t), r, vector, h.precision.tensor(t))?;
        if let Tensor::Down(l) = t
            && h.qkv_bias
        {
            for proj in [Tensor::Query(l), Tensor::Key(l), Tensor::Value(l)] {
                let bias = layout
                    .bias_region(proj)
                    .map_err(error)?
                    .context("QKV bias")?;
                let name = hf_name(proj).replace(".weight", ".bias");
                add_tensor(name, bias, true, Precision::F32)?;
            }
        }
    }
    {
        let mut out = BufWriter::with_capacity(65536, writer);
        out.write_all(&h.encode().map_err(error)?)?;
        for (shard, start, bytes, r, dest_precision) in ranges {
            let f = &mut checkpoint.shards[shard].file;
            f.seek(SeekFrom::Start(start))?;
            let mut input = f.take(bytes);
            if source_precision == dest_precision {
                ensure!(
                    io::copy(&mut input, &mut out)? == bytes,
                    "truncated tensor data"
                );
            } else {
                write_quantized(
                    &mut BufReader::with_capacity(65536, input),
                    &mut out,
                    r.rows,
                    r.cols,
                    source_precision,
                    dest_precision,
                )?;
            }
        }
        out.flush()?;
    }
    eprintln!(
        "{:?} weights, {} bytes, {} layers, tied embeddings={}",
        h.precision,
        layout.size(),
        h.config.layers,
        h.tied
    );
    Ok(layout.size())
}

struct Reader {
    file: ModelFile,
    count: u64,
    reads: u64,
}
impl ReadAt for &mut Reader {
    fn read_at(&mut self, offset: u64, dest: &mut [u8]) -> Result<(), Error> {
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|_| Error::ReadFailed)?;
        self.file.read_exact(dest).map_err(|_| Error::ReadFailed)?;
        self.count += dest.len() as u64;
        self.reads += 1;
        Ok(())
    }
}

pub enum LogitsOutput<'a> {
    Prompt(&'a str),
    Generation(Option<&'a str>),
}

fn write_logits(writer: &mut impl Write, logits: &[f32]) -> io::Result<()> {
    for &value in logits {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

pub fn run(
    kv: KvPrecision,
    path: &str,
    csv: &str,
    output: LogitsOutput<'_>,
    tokens: usize,
    batch: usize,
) -> Result<()> {
    let ids = csv
        .split(',')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    run_ids(kv, path, &ids, output, tokens, batch, |id| {
        println!("{id}");
        Ok(true)
    })
}

pub fn text(
    kv: KvPrecision,
    path: &str,
    tokenizer: &str,
    prompt: &str,
    tokens: usize,
    batch: usize,
) -> Result<()> {
    let bytes = fs::read(tokenizer)?;
    let t = nomi::tokenizer::Encoder::load(&bytes).map_err(error)?;
    let ids = crate::tokenizer::ids(&t, prompt)?;
    ensure!(!ids.is_empty(), "prompt must have at least one token");
    let mut stdout = io::stdout().lock();
    stdout.write_all(prompt.as_bytes())?;
    run_ids(
        kv,
        path,
        &ids,
        LogitsOutput::Generation(None),
        tokens,
        batch,
        |id| {
            if id == t.eos() {
                return Ok(false);
            }
            stdout.write_all(t.piece(id).map_err(error)?)?;
            stdout.flush()?;
            Ok(true)
        },
    )?;
    writeln!(stdout)?;
    Ok(())
}

fn run_ids(
    kv: KvPrecision,
    path: &str,
    ids: &[u32],
    output: LogitsOutput<'_>,
    tokens: usize,
    batch: usize,
    mut emit: impl FnMut(u32) -> Result<bool>,
) -> Result<()> {
    let mut reader = Reader {
        file: ModelFile::open(path.as_ref())?,
        count: 0,
        reads: 0,
    };
    let size = reader.file.len();
    let mut io_buffer = [0u8; 8192];
    let m = StreamWeights::open(&mut reader, size, &mut io_buffer).map_err(error)?;
    let c = m.config();
    let capacity = ids
        .len()
        .checked_add(tokens.saturating_sub(1))
        .context("context size")?;
    let mut arena = vec![0.; c.arena_elements_with_kv(capacity, kv).map_err(error)?];
    ensure!(batch > 0, "expected a positive prefill tile");
    let actual_batch = batch.min(ids.len());
    let mut scratch = if actual_batch > 1 {
        vec![0.; c.batch_elements(actual_batch).map_err(error)?]
    } else {
        vec![]
    };
    let mut s = Decoder::with_kv(m, capacity, &mut arena, kv).map_err(error)?;
    match output {
        LogitsOutput::Prompt(output) => {
            let mut f = BufWriter::new(File::create(output)?);
            for &id in ids {
                write_logits(&mut f, s.step(id).map_err(error)?)?;
            }
            f.flush()?;
        }
        LogitsOutput::Generation(output) => {
            ensure!(tokens > 0, "expected a positive token count");
            let mut writer = if let Some(path) = output.map(Path::new) {
                ensure!(!path.try_exists()?, "logits output already exists");
                Some(BufWriter::new(NamedTempFile::new_in(parent(path))?))
            } else {
                None
            };
            let mut logits = s
                .prefill_batched(ids, actual_batch, &mut scratch)
                .map_err(error)?;
            for i in 0..tokens {
                let mut best = 0;
                for j in 1..logits.len() {
                    if logits[j] > logits[best] {
                        best = j;
                    }
                }
                if let Some(f) = &mut writer {
                    write_logits(f, logits)?;
                }
                if !emit(best as u32)? {
                    break;
                }
                if i + 1 < tokens {
                    logits = s.step(best as u32).map_err(error)?;
                }
            }
            if let (Some(f), Some(path)) = (writer, output) {
                f.into_inner()?.persist_noclobber(path)?;
            }
        }
    }
    eprintln!(
        "{} B checkpoint, {} B inference arena ({} B KV), {} B I/O buffer, {} B prefill scratch, {} B in {} reads",
        size,
        arena.len() * 4,
        c.kv_elements(capacity).map_err(error)? * if kv == KvPrecision::F32 { 4 } else { 2 },
        io_buffer.len(),
        scratch.len() * 4,
        reader.count,
        reader.reads
    );
    Ok(())
}

/// Teacher-forced next-token likelihood over independent windows. Per-window
/// totals allow interrupted evaluations to resume at any window boundary.
pub fn score(
    kv: KvPrecision,
    path: &str,
    input: &str,
    window: usize,
    start: usize,
    stop: usize,
) -> Result<()> {
    ensure!(
        window >= 2 && start < stop,
        "invalid evaluation window or range"
    );
    let raw = fs::read(input)?;
    ensure!(
        raw.len().is_multiple_of(4),
        "expected little-endian u32 token IDs"
    );
    let ids: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|a| u32::from_le_bytes(*a))
        .collect();
    let mut reader = Reader {
        file: ModelFile::open(path.as_ref())?,
        count: 0,
        reads: 0,
    };
    let size = reader.file.len();
    let mut buffer = [0u8; 8192];
    let model = StreamWeights::open(&mut reader, size, &mut buffer).map_err(error)?;
    let c = model.config();
    ensure!(
        ids.iter().all(|&id| (id as usize) < c.vocab),
        "token ID exceeds vocabulary"
    );
    let capacity = window - 1;
    let mut arena = vec![0.; c.arena_elements_with_kv(capacity, kv).map_err(error)?];
    let mut s = Decoder::with_kv(model, capacity, &mut arena, kv).map_err(error)?;
    let mut output = io::stdout().lock();
    for (index, block) in ids.chunks(window).enumerate().take(stop).skip(start) {
        if block.len() < 2 {
            break;
        }
        s.reset();
        let (mut nll, mut correct) = (0f64, 0usize);
        for pair in block.windows(2) {
            let logits = s.step(pair[0]).map_err(error)?;
            let true_id = pair[1] as usize;
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            let top = f64::from(logits[best]);
            let total: f64 = logits.iter().map(|&v| (f64::from(v) - top).exp()).sum();
            nll += total.ln() + top - f64::from(logits[true_id]);
            correct += usize::from(best == true_id);
        }
        writeln!(output, "{index} {} {nll:.12} {correct}", block.len() - 1)?;
        output.flush()?;
    }
    Ok(())
}
