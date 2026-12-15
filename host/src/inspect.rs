//! Print model resource requirements without allocating the activation arena.
use anyhow::{Result, anyhow, ensure};
use nomi::{Error, graph, llm::KvPrecision, qgraph, stream};
use std::{
    fmt::Debug,
    io::{Read, Seek},
};

fn error(e: Error) -> anyhow::Error {
    anyhow!("{e:?}")
}

/// Run the original prefix on the host, then turn the whole pre-op arena
/// into a resident byte input. Preserve aliases, clipping, strides, parameter
/// offsets and the target rounding mode. No quantization is performed here.
pub fn isolate(path: &str, input: &str, index: usize, directory: &str) -> Result<()> {
    use std::{fs, path::Path};
    let bytes = fs::read(path)?;
    let model = qgraph::Model::load(&bytes).map_err(error)?;
    ensure!(
        !model.is_stateful(),
        "isolating a temporal operator requires its history"
    );
    let source = fs::read(input)?;
    ensure!(source.len() == model.input_bytes() as usize, "input extent");
    let mut arena = vec![0i8; model.arena_bytes()];
    if !model.streams_input() {
        model
            .input_mut(&mut arena)
            .map_err(error)?
            .copy_from_slice(bytemuck::cast_slice(&source));
    }
    let mut ops = model.operations();
    for _ in 0..index {
        let op = ops
            .next()
            .ok_or_else(|| anyhow!("invalid operator index {index}"))?
            .map_err(error)?;
        if let qgraph::Op::ReadInput { dst, offset } = op {
            ensure!(model.streams_input(), "unexpected streamed input");
            let src = graph::Span {
                start: offset,
                len: dst.len,
            }
            .read(&source)
            .map_err(error)?;
            dst.read(&arena).map_err(error)?;
            arena[dst.start as usize..][..src.len()].copy_from_slice(bytemuck::cast_slice(src));
        } else {
            op.execute(model.parameters(), model.rounding(), &mut arena)
                .map_err(error)?;
        }
    }
    let op = ops
        .next()
        .ok_or_else(|| anyhow!("invalid operator index {index}"))?
        .map_err(error)?;
    ensure!(
        !matches!(op, qgraph::Op::ReadInput { .. }),
        "cannot isolate the input reader"
    );
    let dst = op.destination();
    let operations = postcard::to_allocvec(&op)?;
    let size = u32::try_from(arena.len())?;
    let mut pack = qgraph::MAGIC.to_vec();
    let flags = 2 | u32::from(model.rounding() == nomi::quant::Rounding::HalfEven);
    for word in [
        size,
        0,
        size,
        0,
        1,
        operations.len().try_into()?,
        model.parameters().len().try_into()?,
        flags,
        dst.start,
        dst.len,
        0,
    ] {
        pack.extend(word.to_le_bytes());
    }
    pack.extend(operations);
    pack.resize(pack.len().next_multiple_of(16), 0);
    pack.extend(model.parameters());
    let dir = Path::new(directory);
    fs::create_dir(dir)?;
    fs::write(
        dir.join("input.bin"),
        bytemuck::cast_slice::<i8, u8>(&arena),
    )?;
    op.execute(model.parameters(), model.rounding(), &mut arena)
        .map_err(error)?;
    fs::write(
        dir.join("output.bin"),
        bytemuck::cast_slice::<i8, u8>(dst.read(&arena).map_err(error)?),
    )?;
    fs::write(dir.join("model.q8"), pack)?;
    Ok(())
}

fn operations<T: Debug>(ops: impl Iterator<Item = Result<T, Error>>, verbose: bool) -> Result<()> {
    let mut count = 0;
    for item in ops {
        let op = item.map_err(error)?;
        if verbose {
            println!("op[{count}] {op:?}");
        }
        count += 1;
    }
    println!("operations={count}");
    Ok(())
}

pub fn run(path: &str, option: Option<&str>) -> Result<()> {
    let mut file = crate::model_file::ModelFile::open(path.as_ref())?;
    let file_bytes = file.len();
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    file.rewind()?;
    if option == Some("--json") {
        ensure!(&magic == qgraph::MAGIC, "--json requires a quantized pack");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let m = qgraph::Model::load(&bytes).map_err(error)?;
        let ops = m
            .operations()
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        let mut outputs = Vec::new();
        for i in 0..m.output_count() {
            let (span, exponent) = m.output(i).map_err(error)?;
            outputs.push(serde_json::json!({
                "bytes": span.len,
                "element_bytes": m.output_element_bytes(i).map_err(error)?,
                "exponent": exponent,
            }));
        }
        let mut report = serde_json::json!({
            "format": "nomi-quant-v1",
            "file_bytes": file_bytes,
            "rounding": format!("{:?}", m.rounding()),
            "arena_bytes": m.arena_bytes(),
            "input_bytes": m.input_bytes(),
            "input_element_bytes": m.input_element_bytes(),
            "streams_input": m.streams_input(),
            "outputs": outputs,
            "ops": ops,
        });
        if m.is_stateful() {
            report["stateful"] = true.into();
        }
        serde_json::to_writer(std::io::stdout().lock(), &report)?;
        return Ok(());
    }
    println!("file_bytes={file_bytes}");
    if &magic == stream::MAGIC {
        let mut raw = [0; stream::HEADER_BYTES];
        file.read_exact(&mut raw)?;
        let h = stream::Header::decode(&raw).map_err(error)?;
        let layout = stream::Layout::new(h).map_err(error)?;
        ensure!(
            layout.size() == file_bytes,
            "file size differs from model header"
        );
        println!(
            "decode_weight_bytes_per_token={}",
            layout.decode_read_bytes().map_err(error)?
        );
        let c = h.config;
        let context = option.map(str::parse).transpose()?.unwrap_or(1);
        println!(
            "weights={:?} layers={} dim={} vocab={} max_context={}",
            h.precision, c.layers, c.dim, c.vocab, c.max_context
        );
        for kv in [KvPrecision::F32, KvPrecision::Bf16] {
            let full = c.workspace(context, kv, c.vocab).map_err(error)?;
            let tiled = c.workspace(context, kv, 256.min(c.vocab)).map_err(error)?;
            println!(
                "context={context} kv={kv:?} arena_bytes={} tiled_arena_bytes={} logit_tile_rows={}",
                4 * full as u64,
                4 * tiled as u64,
                256.min(c.vocab)
            );
        }
        return Ok(());
    }
    ensure!(
        option.is_none_or(|s| s == "--ops"),
        "graph inspection accepts --ops"
    );
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    if &magic == qgraph::MAGIC {
        let m = qgraph::Model::load(&bytes).map_err(error)?;
        println!(
            "format=quantized rounding={:?} arena_bytes={} input_bytes={} outputs={}",
            m.rounding(),
            m.arena_bytes(),
            m.input_bytes(),
            m.output_count()
        );
        println!("input_element_bytes={}", m.input_element_bytes());
        for i in 0..m.output_count() {
            println!(
                "output[{i}] element_bytes={} bytes={} exponent={}",
                m.output_element_bytes(i).map_err(error)?,
                m.output(i).map_err(error)?.0.len,
                m.output(i).map_err(error)?.1
            );
        }
        if m.streams_input() {
            println!("input_mode=stream");
        }
        if m.is_stateful() {
            println!("stateful=true");
        }
        operations(m.operations(), option.is_some())
    } else {
        let m = graph::Model::load(&bytes).map_err(error)?;
        println!(
            "weights=F32 arena_bytes={} input_floats={} outputs={}",
            4 * m.arena_elements() as u64,
            m.input_elements().map_err(error)?,
            m.output_count()
        );
        if m.input().len == 0 {
            println!("input_mode=stream");
            if let Ok(elements) = m.video_cache_elements(1) {
                println!("video_window_cache_bytes_per_frame={}", elements as u64 * 4);
            }
        }
        operations(m.operations(), option.is_some())
    }
}
