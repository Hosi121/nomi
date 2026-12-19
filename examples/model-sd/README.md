# Stream models from SD

Run a verified host request in ESP-EMU. Start with the [Depth Anything recipe](../../models/README.md#depth-anything-v2-small) to create `target/depth/model.bin`, `input.bin` and `output.bin`. The example reads 512×512 RGB, runs a 518×518 network and writes a 512×512 FP32 depth map.

Use ESP-IDF 5.5.2, ESP-EMU 1.5.0, Python 3.11+, `mkfs.fat` and `mcopy`. S3 needs the `esp` Rust toolchain with Rust sources. P4 rev3 uses `riscv32imafc-unknown-none-elf`. The runner configures 8 MiB PSRAM on S3 and 32 MiB on P4.

## Build and run

Activate ESP-IDF and run from the repository root. Choose one chip. This build enables file I/O and phase timing for the [profile](#profile) below.

```sh
chip=esp32s3   # or esp32p4
build="$PWD/target/models/depth-$chip"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
```

For one boot, run the following commands. To collect three verified boots, skip directly to [Profile](#profile).

```sh
python3 tools/run_model_sd.py depth target/depth "$chip" "$build" --cores 2 --timeout 43200 && \
  cmp target/depth/output.bin "target/depth/$chip-2c.bin"
```

The two-core run writes `$chip-2c.log` and `$chip-2c.bin` under `target/depth`. The default single-core run writes `$chip.log` and `$chip.bin`. Only a successful run replaces the previous output. For the per-pixel Transformers check, run `python3 models/depth/compare.py target/depth --output "target/depth/$chip-2c.bin"` with NumPy installed.

## Profile

Use the same `chip` and `build` variables. Each boot gets a private SD image and must match the host `output.bin` byte for byte. The timeout is in host seconds per boot. The report shows guest time.

```sh
before="target/depth-$chip-before"
python3 tools/bench_model_sd.py depth target/depth "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$before" > "$before.json"
python3 tools/profile_sd.py "$before" --cores 2
```

Repeat the benchmark command to resume. Each completed boot keeps its UART log and output bytes. The tool rechecks both and requires the same fixture, firmware, emulator, build settings, rounds and core list. Choose a fresh directory for a different build. A JSON report alone can be read without the raw files.

If a boot fails, look in `failed-round-<round>-<cores>c-*` for `failure.json`, the UART log, the runner's error output and any output bytes recovered from that attempt. The next run retries that boot. Only verified `round-*` directories contribute to timings.

After changing the code, rebuild and save the new boots separately.

```sh
idf.py -C examples/model-sd -B "$build" build merge-bin
after="target/depth-$chip-after"
python3 tools/bench_model_sd.py depth target/depth "$chip" "$build" \
  --cores 2 --rounds 3 --timeout 43200 --capture "$after" > "$after.json"
python3 tools/profile_sd.py "$after" --baseline "$before" --cores 2 \
  --csv "$after.csv" --html "$after.html" --max-regression-pct 2
```

The example fails if median guest time regresses by more than 2%. Phase deltas compare the boot nearest each median. Positive deltas mean more time. CSV times are in microseconds. The optional `--max-heap-bytes` limit covers each measured peak of live Rust allocations and excludes RTOS stacks. For a repacked model, `--allow-model-change` permits a different archive while retaining the input, cache and host output checks.

With `NOMI_MODEL_IO_PROFILE=ON`, each phase also records its maximum live Rust heap in bytes, including allocations carried over from earlier phases. The verifier checks the largest phase peak against the whole inference peak on every boot. Older captures leave the phase heap columns blank in CSV. The [Depth example](../../docs/profile-sd.ja.md#工程別にヒープのピークを調べる) shows how to check the same allocation plan on the host.

## Select another request

Use the same adapter name in `-D NOMI_MODELS=...` and the first argument to the runner. A fresh build defaults to all six adapters. To include several, separate their names with commas. Follow the [model recipes](../../models/README.md) to produce each directory.

| Adapter | Request directory | Contents |
| --- | --- | --- |
| `depth` | `target/depth` | RGB to relative depth |
| `sam` | `target/sam-run` or its `replay/` subdirectory | RGB with points or saved masks in `cache.bin` |
| `promptsam` | `target/promptsam-run/batch` | Saved embedding and three queries together in `input.bin` |
| `smolvlm` | `target/smolvlm-512/rgb` or `target/smolvlm-512/cached` | RGB and a question or a question with features in `cache.bin` |
| `whisper` | `target/whisper-ja` | Japanese transcription |
| `vilt` | `target/vilt-batch` | Two questions on one image |

For a [Whisper decoder replay](../../docs/profile-sd.ja.md#whisper-のデコーダーを同じ音声特徴量で比較する), use `NOMI_MODELS=whisper-replay` and the `whisper-replay` adapter. This profiling build takes saved FP32 encoder features as input. Use `whisper` with PCM audio for end-to-end measurements.

The optional [attention replay](../../docs/profile-sd.ja.md#先頭ヘッドで配置を選ぶ) uses `NOMI_MODELS=attention` and a separate `target/attention` directory. It compares eight layouts for the first Depth encoder head and returns the compact FP32 head output. Keep the original depth map in `target/depth`.

Use [`NOMI_MODELS=depth-replay`](../../docs/profile-sd.ja.md#depth-の中間値で比較する) to compare GELU and the final 3×3 convolution with ReLU against their references on recorded activations. The host recorder checks the original depth map before exporting the samples to a new directory.

The runner copies `cache.bin` whenever present. Keep direct and cached inputs in separate directories. [Phase timing and image reuse (日本語)](../../docs/profile-sd.ja.md)

## Card layout

For a board, match the SDMMC pins in [main.c](main/main.c). Place `MODEL.TXT` (adapter name), `MODEL.BIN` and `INPUT.BIN` in the card root. Add `CORES.TXT` containing `2` for dual-core execution and `CACHE.BIN` for requests that read it. Reserve `OUTPUT.BIN` and `TMP3.BIN`–`TMP7.BIN` for the app. Each FAT file must be smaller than 2 GiB.
