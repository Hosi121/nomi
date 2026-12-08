# Stream pretrained models from SD

This ESP-IDF application runs [FastSAM-s](../../models/sam/README.md), [Depth Anything V2 Small](../../models/depth/README.md), [Whisper tiny.en](../../models/whisper/README.md) and [ViLT VQA](../../models/vilt/README.md) on ESP32-S3 or ESP32-P4 rev3. The firmware contains the Rust code. Weights, input and output stay on a FAT SD card. Signed 32-bit seek offsets limit each file to less than 2 GiB. The model-specific instructions create a pack, one input and an independent reference.

## Build and run

Use ESP-IDF 5.5.2 with its environment activated, the Espressif Rust toolchain named `esp` with Rust sources for Xtensa, and the Rust `riscv32imafc-unknown-none-elf` target for P4. The following builds only Depth Anything. Omit `-D NOMI_MODELS=depth` on a fresh build to include all four. The valid comma-separated names are `sam,depth,whisper,vilt`.

```sh
for chip in esp32s3 esp32p4; do
  build="$PWD/target/models/build-$chip"
  idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
    -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth build merge-bin
  python3 tools/run_model_sd.py depth target/depth "$chip" "$build"
  python3 models/depth/compare.py target/depth --output "target/depth/$chip.bin"
done
```

The emulator runner requires esp-emu, mkfs.fat and mcopy. It copies the firmware, model and input into a private run directory, runs the firmware with 8 MiB of PSRAM on S3 or 32 MiB on P4, and extracts the completed output as `esp32s3.bin` or `esp32p4.bin`. The corresponding `.log` records guest time, bytes read and peak live allocations by the Rust allocator. Timing includes inference and file accesses through the output write. File close and SD unmount follow the timed region. The runner removes its temporary SD image on exit.

For a physical board with PSRAM and a four-bit SDMMC slot, put `MODEL.TXT` (one model name), `MODEL.BIN` and `INPUT.BIN` in the root of a writable card. Match the SDMMC slot configuration in `main/main.c` to your board wiring. The application owns `OUTPUT.BIN` and `TMP3.BIN` through `TMP7.BIN` on that card. After the UART reports `model output ready`, compare the output with the model's reference on the host. The published timings in this repository are from emulators.
