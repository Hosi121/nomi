mod arena;
mod compile;
mod detect;
mod espdl;
mod inspect;
mod llm;
mod model_file;
mod onnx;
use anyhow::{Context, Result, anyhow, bail, ensure};
mod stream;
mod tokenizer;
use nomi::graph::Model;
use prost::Message;
use std::{env, fs, time::Instant};
use stream::RunMode;

fn report_path<'a>(
    options: &'a [String],
    src: &str,
    dst: &str,
) -> Result<Option<&'a std::path::Path>> {
    let report = match options {
        [] => None,
        [flag, path] if flag == "--arena-report" => Some(std::path::Path::new(path)),
        _ => bail!("expected --arena-report FILE"),
    };
    ensure!(
        report != Some(std::path::Path::new(dst)) && report != Some(std::path::Path::new(src)),
        "arena report requires its own path"
    );
    Ok(report)
}

fn generation_options(args: &[String]) -> Result<(usize, RunMode<'_>)> {
    let (batch, args) = match args {
        [n, rest @ ..] if !n.starts_with("--") => (n.parse()?, rest),
        _ => (1, args),
    };
    let mode = match args {
        [] => RunMode::Generation(None),
        [flag, path] if flag == "--logits-out" => RunMode::Generation(Some(path)),
        [flag, count] if flag == "--prompt-lookup" => {
            let n = count.parse()?;
            ensure!(n > 0, "expected a positive draft length");
            RunMode::PromptLookup {
                draft: n,
                eos: None,
            }
        }
        _ => bail!("expected [PREFILL_BATCH] [--prompt-lookup N | --logits-out NEW_FILE]"),
    };
    Ok((batch, mode))
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let (kv, args) = match args.as_slice() {
        [flag, mode, cmd, ..] if flag == "--kv" => {
            ensure!(
                matches!(
                    cmd.as_str(),
                    "stream-text" | "stream-score" | "stream-logits" | "stream-generate"
                ),
                "--kv applies to streaming inference"
            );
            let precision = match mode.as_str() {
                "bf16" => nomi::llm::KvPrecision::Bf16,
                "f32" => nomi::llm::KvPrecision::F32,
                _ => bail!("expected f32 or bf16 for KV cache"),
            };
            (precision, &args[2..])
        }
        args => (nomi::llm::KvPrecision::F32, args),
    };
    match args {
        [cmd, path] if cmd == "inspect" => inspect::run(path, None)?,
        [cmd, path, option] if cmd == "inspect" => inspect::run(path, Some(option))?,
        [cmd, model, input, index, output] if cmd == "isolate-quant" => {
            inspect::isolate(model, input, index.parse()?, output)?
        }
        [cmd, src, dst, options @ ..]
            if matches!(
                cmd.as_str(),
                "compile"
                    | "compile-small"
                    | "compile-budget"
                    | "compile-stream"
                    | "compile-stream-budget"
            ) =>
        {
            let (mode, options) = match (cmd.as_str(), options) {
                ("compile-budget", [bytes, rest @ ..]) => {
                    (compile::Mode::Budget(bytes.parse()?), rest)
                }
                ("compile-stream-budget", [bytes, rest @ ..]) => {
                    (compile::Mode::StreamBudget(bytes.parse()?), rest)
                }
                ("compile-budget" | "compile-stream-budget", _) => {
                    bail!("expected arena budget in bytes")
                }
                ("compile-stream", rest) => (compile::Mode::StreamInput, rest),
                ("compile-small", rest) => (compile::Mode::Compact, rest),
                (_, rest) => (compile::Mode::Standard, rest),
            };
            let report = report_path(options, src, dst)?;
            let model = onnx::Model::decode(fs::read(src)?.as_slice()).context("decode ONNX")?;
            fs::write(dst, compile::compile(model, mode, report)?)?;
        }
        [cmd, path, input, dst] if cmd == "run" => {
            let bytes = fs::read(path)?;
            let model = Model::load(&bytes).map_err(|e| anyhow!("model: {e:?}"))?;
            let mut arena = vec![0.; model.arena_elements()];
            use std::io::{Read, Seek, SeekFrom};
            let mut source = fs::File::open(input)?;
            let n = model.input_elements().map_err(|e| anyhow!("{e:?}"))?;
            ensure!(
                source.metadata()?.len() == 4 * n as u64,
                "input file must contain {n} FP32 values"
            );
            let start = Instant::now();
            model
                .run_from_reader(
                    &mut arena,
                    |offset, values| {
                        source
                            .seek(SeekFrom::Start(offset as u64 * 4))
                            .and_then(|_| source.read_exact(bytemuck::cast_slice_mut(values)))
                            .map_err(|_| nomi::Error::ReadFailed)
                    },
                    || {},
                    || {},
                )
                .map_err(|e| anyhow!("run: {e:?}"))?;
            eprintln!(
                "host inference {:.2?}; {} bytes arena",
                start.elapsed(),
                arena.len() * 4
            );
            let mut result = vec![];
            for i in 0..model.output_count() {
                let o = model
                    .output(i)
                    .and_then(|s| s.read(&arena))
                    .map_err(|e| anyhow!("{e:?}"))?;
                for v in o {
                    result.extend(v.to_le_bytes());
                }
            }
            fs::write(dst, result)?;
        }
        [cmd, model, width, height, rgb] if cmd == "detect" => {
            detect::run(model, width.parse()?, height.parse()?, rgb)?;
        }
        [cmd, model, tokenizer, prompt, count] if cmd == "generate" => {
            llm::generate(model, tokenizer, prompt, count.parse()?)?
        }
        [cmd, model, tokens, dest] if cmd == "logits" => llm::logits(model, tokens, dest)?,
        [cmd, chip, src, dst, options @ ..]
            if matches!(
                cmd.as_str(),
                "compile-espdl"
                    | "compile-espdl-small"
                    | "compile-espdl-stream"
                    | "compile-espdl-budget"
                    | "compile-espdl-stream-budget"
            ) =>
        {
            let (mode, options) = match cmd.as_str() {
                "compile-espdl-small" => (espdl::PlanMode::Small, options),
                "compile-espdl-stream" => (espdl::PlanMode::Stream, options),
                "compile-espdl-budget" | "compile-espdl-stream-budget" => {
                    let (amount, extra) = options
                        .split_first()
                        .context("expected activation budget in bytes")?;
                    let limit = amount.parse()?;
                    let mode = if cmd == "compile-espdl-stream-budget" {
                        espdl::PlanMode::StreamBudget(limit)
                    } else {
                        espdl::PlanMode::Budget(limit)
                    };
                    (mode, extra)
                }
                _ => (espdl::PlanMode::Full, options),
            };
            fs::write(
                dst,
                espdl::compile(&fs::read(src)?, chip, mode, report_path(options, src, dst)?)?,
            )?;
        }
        [cmd, src, dst] if cmd == "pack-v0" => stream::pack_v0(src.as_ref(), dst.as_ref(), None)?,
        [cmd, src, dst, mode] if cmd == "pack-v0" => {
            stream::pack_v0(src.as_ref(), dst.as_ref(), Some(mode))?
        }
        [cmd, root, dst] if cmd == "pack-llm" => stream::pack(root.as_ref(), dst.as_ref(), None)?,
        [cmd, root, dst, mode] if cmd == "pack-llm" => {
            stream::pack(root.as_ref(), dst.as_ref(), Some(mode))?
        }
        [cmd, root, dst, mib, mode @ ..] if cmd == "pack-llm-parts" && mode.len() <= 1 => {
            stream::pack_parts(
                root.as_ref(),
                dst.as_ref(),
                mib.parse()?,
                mode.first().map(String::as_str),
            )?
        }
        [cmd, path, ids, window, start, end] if cmd == "stream-score" => {
            stream::score(kv, path, ids, window.parse()?, start.parse()?, end.parse()?)?
        }
        [cmd, path, ids, dest] if cmd == "stream-logits" => {
            stream::run(kv, path, ids, RunMode::Prompt(dest), 0, 1, None)?
        }
        [cmd, path, ids, count, options @ ..] if cmd == "stream-generate" => {
            let (options, eos) = match options {
                [rest @ .., flag, id] if flag == "--eos-id" => (rest, Some(id.parse()?)),
                _ => (options, None),
            };
            let (batch, mode) = generation_options(options)?;
            stream::run(kv, path, ids, mode, count.parse()?, batch, eos)?
        }
        [cmd, path, tok, prompt, count, options @ ..] if cmd == "stream-text" => {
            let (batch, mode) = generation_options(options)?;
            ensure!(
                !matches!(mode, RunMode::Generation(Some(_))),
                "--logits-out applies to stream-generate"
            );
            stream::text(kv, path, tok, prompt, count.parse()?, batch, mode)?
        }
        [cmd, root, dst] if cmd == "pack-tokenizer" => {
            tokenizer::pack(root.as_ref(), dst.as_ref())?
        }
        [cmd, path, text] if cmd == "tokenize" => tokenizer::tokenize(path, Some(text))?,
        [cmd, path] if cmd == "tokenize-jsonl" => tokenizer::tokenize(path, None)?,
        [cmd, path, input, dst, rest @ ..]
            if matches!(cmd.as_str(), "run-i8" | "run-quant" | "run-quant-sequence") =>
        {
            ensure!(
                rest.is_empty() || matches!(rest, [opt] if opt == "--emit-ops"),
                "expected --emit-ops"
            );
            let bytes = fs::read(path)?;
            let model = nomi::qgraph::Model::load(&bytes).map_err(|e| anyhow!("load: {e:?}"))?;
            let mut arena = vec![0; model.arena_bytes()];
            let data = fs::read(input)?;
            let chunk = model.input_bytes() as usize;
            let sequence = cmd == "run-quant-sequence";
            ensure!(
                chunk != 0
                    && !data.is_empty()
                    && if sequence {
                        data.len().is_multiple_of(chunk)
                    } else {
                        chunk == data.len()
                    },
                "input extent"
            );
            let mut output = vec![];
            let mut elapsed = std::time::Duration::ZERO;
            for data in data.chunks_exact(chunk) {
                if rest.is_empty() && !model.streams_input() {
                    model
                        .input_mut(&mut arena)
                        .map_err(|e| anyhow!("input: {e:?}"))?
                        .copy_from_slice(bytemuck::cast_slice(data));
                }
                let start = Instant::now();
                let read = |offset: usize, dst: &mut [i8]| {
                    dst.copy_from_slice(bytemuck::cast_slice(&data[offset..][..dst.len()]));
                    Ok(())
                };
                let result = if !rest.is_empty() {
                    use std::io::{self, Write};
                    // Binary stdout contains the concatenated operator destinations
                    // in inspect --json order. Never retain an arena view.
                    let mut sink = io::BufWriter::new(io::stdout().lock());
                    let mut writes = Ok(());
                    let result = model.run_observed(
                        &mut arena,
                        read,
                        |output| {
                            if writes.is_ok() {
                                writes = sink.write_all(bytemuck::cast_slice(output));
                            }
                            Ok(())
                        },
                        &nomi::qgraph::Portable,
                        &nomi::qgraph::Serial,
                    );
                    writes?;
                    sink.flush()?;
                    result
                } else if model.streams_input() {
                    model.run_from_reader(&mut arena, read)
                } else {
                    model.run(&mut arena)
                };
                result.map_err(|e| anyhow!("run: {e:?}"))?;
                elapsed += start.elapsed();
                for i in 0..model.output_count() {
                    let (s, _) = model.output(i).map_err(|e| anyhow!("{e:?}"))?;
                    output.extend_from_slice(bytemuck::cast_slice::<_, u8>(
                        s.read(&arena).map_err(|e| anyhow!("{e:?}"))?,
                    ));
                }
            }
            eprintln!(
                "host quantized inference {elapsed:.2?}, {} bytes arena",
                arena.len()
            );
            fs::write(dst, output)?;
        }
        _ => bail!(
            "usage: nomi-host inspect MODEL [--ops|--json|CONTEXT] | [--kv f32|bf16] compile MODEL.onnx MODEL.nomi | compile-stream MODEL.onnx MODEL.nomi | compile-stream-budget MODEL.onnx MODEL.nomi ARENA_BYTES | compile-small MODEL.onnx MODEL.nomi | compile-budget MODEL.onnx MODEL.nomi ARENA_BYTES [--arena-report FILE] | run MODEL.nomi INPUT.f32 OUTPUT.f32 | detect MODEL.nomi WIDTH HEIGHT IMAGE.rgb | generate MODEL.bin TOKENIZER.bin PROMPT TOKENS | logits MODEL.bin TOKEN_IDS_CSV OUTPUT.f32 | compile-espdl[-small|-stream] s3|p4 MODEL.espdl MODEL.q8 [--arena-report FILE] | compile-espdl[-stream]-budget s3|p4 MODEL.espdl MODEL.q8 ARENA_BYTES [--arena-report FILE] | run-quant[-sequence] MODEL.q8 INPUT.bin OUTPUT.bin [--emit-ops] | isolate-quant MODEL.q8 INPUT.bin OP NEW_DIR | pack-v0 INPUT.bin MODEL.lm [f32|w4|w8] | pack-llm HF_DIR MODEL.lm [w4|w8] | pack-llm-parts HF_DIR NEW_DIR PART_MIB [w4|w8] | stream-score MODEL.lm TOKENS.u32 WINDOW START END | stream-logits MODEL.lm TOKEN_IDS_CSV OUTPUT.f32 | stream-generate MODEL.lm TOKEN_IDS_CSV COUNT [PREFILL_BATCH] [--logits-out NEW_FILE | --prompt-lookup N] [--eos-id ID] | stream-text MODEL.lm TOKENIZER.tok PROMPT COUNT [PREFILL_BATCH] [--prompt-lookup N] | pack-tokenizer HF_DIR TOKENIZER.tok | tokenize TOKENIZER.tok TEXT | tokenize-jsonl TOKENIZER.tok"
        ),
    }
    Ok(())
}
