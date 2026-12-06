mod trace;

use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::BTreeMap,
    env,
    io::{self, Read, Write},
    path::Path,
    process::{Command, Stdio},
};

const USAGE: &str = "esp-profile record OUT.json --chip CHIP --firmware FLASH.bin --elf APP.elf --exit-on MARKER [ESP-EMU options]\nesp-profile functions TRACE.json\nesp-profile pcs TRACE.json SYMBOL\nesp-profile wall TRACE.json PID TID [name|category]";

fn option<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().enumerate().find_map(|(i, a)| {
        if a == key {
            args.get(i + 1).map(String::as_str)
        } else {
            a.strip_prefix(key)?.strip_prefix('=')
        }
    })
}

// UARTs may emit binary data, split a marker between reads, or omit a
// newline. Keep only the suffix that could begin a subsequent match.
fn forward_uart(mut uart: impl Read, mut output: impl Write, marker: &[u8]) -> io::Result<bool> {
    let mut chunk = [0; 8192];
    let mut window = Vec::new();
    let mut seen = false;
    let mut mirror = true;
    loop {
        let count = uart.read(&mut chunk)?;
        if count == 0 {
            return Ok(seen);
        }
        let bytes = &chunk[..count];
        if mirror && let Err(e) = output.write_all(bytes) {
            if e.kind() != io::ErrorKind::BrokenPipe {
                return Err(e);
            }
            mirror = false;
        }
        if !seen {
            window.extend_from_slice(bytes);
            seen = window.windows(marker.len()).any(|part| part == marker);
            let drop = window.len().saturating_sub(marker.len() - 1);
            window.drain(..drop);
        }
    }
}

fn record(path: &Path, args: &[String]) -> Result<()> {
    ensure!(!path.exists(), "{} already exists", path.display());
    let marker = option(args, "--exit-on").context("record needs a UART --exit-on marker")?;
    ensure!(
        !marker.is_empty() && option(args, "--elf").is_some(),
        "provide the application ELF and a nonempty marker"
    );
    ensure!(
        option(args, "--trace").is_none(),
        "record supplies --trace from its output path"
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let tmp = tempfile::NamedTempFile::new_in(parent)?;
    let mut child = Command::new(env::var_os("ESP_EMU").unwrap_or_else(|| "esp-emu".into()))
        .args(args)
        .arg("--trace")
        .arg(tmp.path())
        .stdout(Stdio::piped())
        .spawn()
        .context("launching esp-emu")?;
    let uart = child.stdout.take().context("guest UART")?;
    let captured = forward_uart(uart, io::stdout().lock(), marker.as_bytes());
    if captured.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let seen = captured?;
    ensure!(
        status.success() && seen,
        "emulator exited {status}, UART marker observed={seen}"
    );
    let mut events = 0;
    trace::events(tmp.path(), |_| {
        events += 1;
        Ok(())
    })?;
    ensure!(events > 0, "emulator produced an empty trace");
    tmp.persist_noclobber(path)?;
    Ok(())
}

fn samples(path: &Path, symbol: Option<&str>) -> Result<()> {
    let mut counts = BTreeMap::<String, u64>::new();
    let mut histogram = false;
    let mut pcs = 0;
    trace::events(path, |e| {
        if e["ph"] != "M" || e["name"] != "esp_emu_pc_histogram" {
            return Ok(());
        }
        ensure!(!histogram, "multiple PC histograms in one capture");
        histogram = true;
        for sample in e["args"]["samples"].as_array().context("PC sample list")? {
            let name = sample["fn"].as_str().context("PC symbol")?;
            if symbol.is_some_and(|wanted| name != wanted) {
                continue;
            }
            let key = if symbol.is_some() {
                sample["pc"].as_str().context("sampled PC")?
            } else {
                name
            };
            let n = sample["n"].as_u64().context("PC count")?;
            let bucket = counts.entry(key.into()).or_default();
            *bucket = bucket.checked_add(n).context("sample count overflow")?;
            pcs += 1;
        }
        Ok(())
    })?;
    let total = counts
        .values()
        .try_fold(0u64, |sum, n| sum.checked_add(*n))
        .context("sample total overflow")?;
    if let Some(name) = symbol {
        ensure!(total > 0, "no retained PC samples for {name}");
    }
    ensure!(
        total > 0,
        "no PC samples; pass the matching ELF and a nonzero --trace-pc-period"
    );
    let mut rows: Vec<_> = counts.into_iter().collect();
    rows.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let mut out = io::stdout().lock();
    let key = if symbol.is_some() { "PC" } else { "function" };
    writeln!(
        out,
        "{pcs} reported PCs, {total} retained samples\nsamples\t% retained\t{key}"
    )?;
    for (name, n) in rows {
        writeln!(out, "{n}\t{:.2}\t{name}", 100.0 * n as f64 / total as f64)?;
    }
    Ok(())
}

struct Span {
    start: f64,
    end: f64,
    label: String,
}

fn exclusive(mut spans: Vec<Span>) -> Result<(f64, BTreeMap<String, f64>)> {
    ensure!(
        !spans.is_empty(),
        "no positive-duration complete events on this lane"
    );
    spans.sort_by(|a, b| a.start.total_cmp(&b.start).then(b.end.total_cmp(&a.end)));
    let first = spans[0].start;
    let mut end = first;
    let mut stack: Vec<Span> = Vec::new();
    let mut own = BTreeMap::<String, f64>::new();
    for s in spans {
        while stack.last().is_some_and(|p| p.end <= s.start) {
            stack.pop();
        }
        let duration = s.end - s.start;
        if let Some(p) = stack.last() {
            ensure!(s.end <= p.end, "overlapping non-nested spans on this lane");
            *own.get_mut(&p.label).unwrap() -= duration;
        }
        *own.entry(s.label.clone()).or_default() += duration;
        end = end.max(s.end);
        stack.push(s);
    }
    Ok((end - first, own))
}

fn wall(path: &Path, pid: i64, tid: i64, group: &str) -> Result<()> {
    ensure!(
        matches!(group, "name" | "category"),
        "group by name or category"
    );
    let mut spans = Vec::new();
    let mut open = Vec::new();
    trace::events(path, |e| {
        if e["pid"].as_i64() != Some(pid) || e["tid"].as_i64() != Some(tid) {
            return Ok(());
        }
        let phase = e["ph"].as_str().unwrap_or("");
        if !matches!(phase, "B" | "E" | "X") {
            return Ok(());
        }
        let ts = e["ts"].as_f64().context("event timestamp")?;
        let (start, end, label) = if phase == "E" {
            let (start, label) = open.pop().context("end without matching begin")?;
            (start, ts, label)
        } else {
            let label = if group == "category" {
                e["cat"].as_str().unwrap_or("(uncategorized)")
            } else {
                e["name"].as_str().context("event name")?
            }
            .to_owned();
            if phase == "B" {
                open.push((ts, label));
                return Ok(());
            }
            (ts, ts + e["dur"].as_f64().context("event duration")?, label)
        };
        ensure!(end >= start && end.is_finite(), "invalid event duration");
        if end > start {
            spans.push(Span { start, end, label });
        }
        Ok(())
    })?;
    ensure!(open.is_empty(), "unterminated begin events on this lane");
    let (elapsed, own) = exclusive(spans)?;
    let gap = (elapsed - own.values().sum::<f64>()).max(0.0);
    let mut rows: Vec<_> = own.into_iter().collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "lane {pid}/{tid}, window {elapsed:.1} us, uncovered {gap:.1} us\nself us\t% wall\tus saved at 2x\twhole speedup at 2x\t{group}"
    )?;
    for (label, us) in rows {
        let f = us / elapsed;
        writeln!(
            out,
            "{us:.1}\t{:.2}\t{:.1}\t{:.4}\t{label}",
            100.0 * f,
            us / 2.0,
            1.0 / (1.0 - f / 2.0)
        )?;
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, out, flags @ ..] if cmd == "record" => record(Path::new(out), flags),
        [cmd, path] if cmd == "functions" => samples(Path::new(path), None),
        [cmd, path, symbol] if cmd == "pcs" => samples(Path::new(path), Some(symbol)),
        [cmd, path, pid, tid, group @ ..] if cmd == "wall" && group.len() <= 1 => wall(
            Path::new(path),
            pid.parse()?,
            tid.parse()?,
            group.first().map_or("name", String::as_str),
        ),
        [cmd] if cmd == "--help" || cmd == "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        _ => bail!("{USAGE}"),
    }
}

fn main() -> Result<()> {
    match run() {
        Err(e)
            if e.downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            Ok(())
        }
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn span(start: f64, end: f64, label: &str) -> Span {
        Span {
            start,
            end,
            label: label.into(),
        }
    }
    #[test]
    fn nested_regions_and_gaps_do_not_double_count() {
        let spans = vec![
            span(11., 13., "child"),
            span(0., 10., "outer"),
            span(2., 7., "child"),
            span(4., 5., "outer"),
        ];
        let (elapsed, own) = exclusive(spans).unwrap();
        assert_eq!((elapsed, own["outer"], own["child"]), (13., 6., 6.));
    }
    #[test]
    fn marker_can_cross_reads_without_a_newline() {
        let mut bytes = vec![0xff; 8190];
        bytes.extend_from_slice(b"SUCCESS");
        let mut output = Vec::new();
        assert!(forward_uart(&bytes[..], &mut output, b"SUCCESS").unwrap());
        assert_eq!(bytes, output);
    }
    #[test]
    fn reject_crossing_regions() {
        assert!(exclusive(vec![span(0., 3., "a"), span(1., 4., "b")]).is_err());
    }
}
