#[cfg(feature = "heap-profile")]
mod host_heap;

use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let only: Vec<_> = [
        ("sam", cfg!(feature = "sam")),
        ("depth", cfg!(feature = "depth")),
        ("depth-replay", cfg!(feature = "depth-replay")),
        ("attention", cfg!(feature = "attention")),
        ("whisper", cfg!(feature = "whisper")),
        ("whisper-encode", cfg!(feature = "whisper-replay")),
        ("whisper-replay", cfg!(feature = "whisper-replay")),
        ("vilt", cfg!(feature = "vilt")),
        ("promptsam", cfg!(feature = "promptsam")),
        ("smolvlm", cfg!(feature = "smolvlm")),
    ]
    .into_iter()
    .filter(|(_, on)| *on)
    .map(|(name, _)| name)
    .collect();
    let mut args = args.as_slice();
    let mut external_ram = usize::MAX;
    let mut profile = false;
    loop {
        match args {
            [flag, rest @ ..] if flag == "--profile-io" => {
                profile = true;
                args = rest;
            }
            [flag, value, rest @ ..] if flag == "--psram-mib" => {
                let Some(bytes) = value
                    .to_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|n| n.checked_mul(1 << 20))
                else {
                    eprintln!("--psram-mib requires a nonnegative MiB count");
                    std::process::exit(2);
                };
                external_ram = bytes;
                args = rest;
            }
            _ => break,
        }
    }
    let (model, path) = match args {
        [path] if only.len() == 1 => (only[0], path),
        [name, path] if name.to_str().is_some_and(|s| only.contains(&s)) => {
            (name.to_str().unwrap(), path)
        }
        _ => {
            eprintln!(
                "usage: nomi-model-runner [--profile-io] [--psram-mib N] [MODEL] DIR (built with {only:?})"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = nomi_model_io::host::run_with_ram(Path::new(path), external_ram, |io| {
        #[cfg(not(feature = "heap-profile"))]
        nomi_model_runner::run(model, io)?;
        #[cfg(feature = "heap-profile")]
        host_heap::run(model, io, profile)?;
        if profile {
            for (id, f) in io.stats().iter().enumerate() {
                if f.read_calls + f.write_calls != 0 {
                    println!(
                        "file={id} read_bytes={} write_bytes={} read_calls={} write_calls={} written_extent={}",
                        f.read_bytes,
                        f.written_bytes,
                        f.read_calls,
                        f.write_calls,
                        f.written_extent
                    );
                }
            }
        }
        Ok(())
    }) {
        eprintln!("{model}: {e:?}");
        std::process::exit(1);
    }
}
