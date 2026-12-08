//! Export the executed row-file layout in the format accepted by tools/verify_arena.py.
use nomi_model_io::{Error, ModelIo};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

struct Pack(File);
impl ModelIo for Pack {
    fn len(&mut self, _: u32) -> Result<u64, Error> {
        self.0.metadata().map(|m| m.len()).map_err(|_| Error::Io)
    }
    fn read(&mut self, id: u32, at: u64, data: &mut [u8]) -> Result<(), Error> {
        if id != 0 {
            return Err(Error::Io);
        }
        self.0
            .seek(SeekFrom::Start(at))
            .and_then(|_| self.0.read_exact(data))
            .map_err(|_| Error::Io)
    }
    fn write(&mut self, _: u32, _: u64, _: &[u8]) -> Result<(), Error> {
        Err(Error::Io)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let (Some(path), Some(side), None) = (args.next(), args.next(), args.next()) else {
        return Err("usage: spill_plan MODEL.BIN SIDE".into());
    };
    let mut pack = Pack(File::open(path)?);
    let mut rows = Vec::new();
    nomi_sam::inspect_storage(
        &mut pack,
        side.to_str().ok_or("invalid side")?.parse()?,
        |first, last, region| {
            rows.push((first, last, region.start / 4, region.end / 4));
        },
    )
    .map_err(|e| format!("invalid storage plan: {e:?}"))?;
    let capacity = rows.iter().map(|r| r.3).max().unwrap_or(0);
    let peak = (0..rows.len())
        .map(|step| {
            rows.iter()
                .filter(|r| r.0 <= step && step <= r.1)
                .map(|r| r.3 - r.2)
                .sum::<u64>()
        })
        .max()
        .unwrap_or(0);
    println!(r#"{{"unit":"f32","capacity":{capacity},"peak_live":{peak},"bindings":["#);
    for (i, &(first, last, start, end)) in rows.iter().enumerate() {
        let len = end - start;
        let comma = if i + 1 == rows.len() { "" } else { "," };
        println!(
            r#"{{"owner":{i},"offset":0,"start":{start},"length":{len},"reserved":{len},"first":{first},"last":{last}}}{comma}"#
        );
    }
    println!("]}}");
    Ok(())
}
