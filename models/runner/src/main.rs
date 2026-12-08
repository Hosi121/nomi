use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let only: Vec<_> = [
        ("sam", cfg!(feature = "sam")),
        ("depth", cfg!(feature = "depth")),
        ("whisper", cfg!(feature = "whisper")),
        ("vilt", cfg!(feature = "vilt")),
    ]
    .into_iter()
    .filter(|(_, on)| *on)
    .map(|(name, _)| name)
    .collect();
    let (model, path) = match args.as_slice() {
        [path] if only.len() == 1 => (only[0], path),
        [name, path] if name.to_str().is_some_and(|s| only.contains(&s)) => {
            (name.to_str().unwrap(), path)
        }
        _ => {
            eprintln!("usage: nomi-model-runner [MODEL] DIR (built with {only:?})");
            std::process::exit(2);
        }
    };
    if let Err(e) =
        nomi_model_io::host::run(Path::new(path), |io| nomi_model_runner::run(model, io))
    {
        eprintln!("{model}: {e:?}");
        std::process::exit(1);
    }
}
