use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let only: Vec<_> = [
        ("sam", cfg!(feature = "sam")),
        ("depth", cfg!(feature = "depth")),
        ("whisper", cfg!(feature = "whisper")),
        ("vilt", cfg!(feature = "vilt")),
        ("promptsam", cfg!(feature = "promptsam")),
        ("smolvlm", cfg!(feature = "smolvlm")),
    ]
    .into_iter()
    .filter(|(_, on)| *on)
    .map(|(name, _)| name)
    .collect();
    let (external_ram, args) = match args.as_slice() {
        [flag, value, args @ ..] if flag == "--psram-mib" => {
            let Some(bytes) = value
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .and_then(|n| n.checked_mul(1 << 20))
            else {
                eprintln!("--psram-mib requires a nonnegative MiB count");
                std::process::exit(2);
            };
            (bytes, args)
        }
        args => (usize::MAX, args),
    };
    let (model, path) = match args {
        [path] if only.len() == 1 => (only[0], path),
        [name, path] if name.to_str().is_some_and(|s| only.contains(&s)) => {
            (name.to_str().unwrap(), path)
        }
        _ => {
            eprintln!("usage: nomi-model-runner [--psram-mib N] [MODEL] DIR (built with {only:?})");
            std::process::exit(2);
        }
    };
    if let Err(e) = nomi_model_io::host::run_with_ram(Path::new(path), external_ram, |io| {
        nomi_model_runner::run(model, io)
    }) {
        eprintln!("{model}: {e:?}");
        std::process::exit(1);
    }
}
