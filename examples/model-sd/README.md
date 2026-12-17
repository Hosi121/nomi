# Stream models from SD

Build one ESP-IDF app for FastSAM (`sam`), Depth Anything (`depth`), Whisper (`whisper`), ViLT (`vilt`), EfficientSAM (`promptsam`) or SmolVLM (`smolvlm`). Follow the [model recipes](../../models/README.md) to prepare weights, input and a host reference. Each FAT file must be smaller than 2 GiB.

## Build and run

Activate ESP-IDF 5.5.2. S3 needs the `esp` Rust toolchain with Rust sources. P4 rev3 uses `riscv32imafc-unknown-none-elf`. From the repository root, after preparing the depth fixture in `target/depth`, run

```sh
for chip in esp32s3 esp32p4; do
  build="$PWD/target/models/build-$chip"
  idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
    -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth build merge-bin
  python3 tools/run_model_sd.py depth target/depth "$chip" "$build"
  python3 models/depth/compare.py target/depth --output "target/depth/$chip.bin"
done
```

`NOMI_MODELS` accepts a comma-separated list and defaults to all six on a fresh build. The emulator runner needs ESP-EMU, mkfs.fat and mcopy. It configures 8 MiB PSRAM on S3 and 32 MiB on P4. Pass `--cores 2` for dual-core inference. On a board, match the SDMMC pins in [main.c](main/main.c). Place `MODEL.TXT` (adapter name), `MODEL.BIN` and `INPUT.BIN` in the card root. Optional files are `CORES.TXT` containing `2` and SmolVLM visual features in `CACHE.BIN`. Reserve `OUTPUT.BIN` and `TMP3.BIN`–`TMP7.BIN` for the app.

## Profile

Build with `-D NOMI_MODEL_IO_PROFILE=ON` and prepare a host `output.bin`. The [SD profiling guide (日本語)](../../docs/profile-sd.ja.md) covers the build commands, phase timings and image reuse.

```sh
python3 tools/bench_model_sd.py depth target/depth esp32s3 target/models/build-esp32s3 \
  --cores 2 --capture target/depth-before > target/run.json
python3 tools/profile_sd.py target/depth-before --cores 2
```

Repeat the benchmark command to resume. Each completed boot keeps its UART log and output bytes. The tool rechecks both and requires the same fixture, firmware, emulator, build settings, rounds and core list. Choose a fresh directory for a different build. A JSON report alone can be read without the raw files.

If a boot fails, look in `failed-round-<round>-<cores>c-*` for `failure.json`, the UART log, the runner's error output and any output bytes recovered from that attempt. The next run retries that boot. Only verified `round-*` directories contribute to timings.

After measuring a new build under `target/depth-after`, compare it with the first run.

```sh
python3 tools/profile_sd.py target/depth-after --baseline target/depth-before \
  --cores 2 --csv target/phase-change.csv --max-regression-pct 2
```

The time limit applies to each core count's median guest time. Phase deltas compare one actual boot nearest each median. Positive deltas mean more time. CSV times are in microseconds. The optional `--max-heap-bytes` limit covers every measured peak of live Rust allocations and excludes RTOS stacks. For a repacked model, `--allow-model-change` permits a different archive while retaining the input, cache and host output checks.
