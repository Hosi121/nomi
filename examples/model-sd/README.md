# Stream models from SD

Build one ESP-IDF app for FastSAM (`sam`), Depth Anything (`depth`), Whisper (`whisper`), ViLT (`vilt`), EfficientSAM (`promptsam`) or SmolVLM (`smolvlm`). Follow the [model guides](../../models) to prepare weights, input and a host reference. Each FAT file must be smaller than 2 GiB.

## Build and run

Activate ESP-IDF 5.5.2. S3 needs the `esp` Rust toolchain with Rust sources. P4 rev3 uses `riscv32imafc-unknown-none-elf`. From the repository root:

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

Build with `-D NOMI_MODEL_IO_PROFILE=ON` and prepare a host `output.bin`:

```sh
python3 tools/bench_model_sd.py depth target/depth esp32s3 target/models/build-esp32s3 --cores 2 > run.json
python3 tools/profile_sd.py run.json --cores 2
```

Add `--baseline previous.json` to compare matched requests. Results include guest time, file traffic and peak live Rust heap (excludes RTOS stacks). [Firmware sizes and boots](../../verification/sd_firmware.json) · [Compiler flags](../../verification/sd_build_profiles.json)
