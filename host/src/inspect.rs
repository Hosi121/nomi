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
