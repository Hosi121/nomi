# Stream pretrained models from SD

This ESP-IDF application runs [FastSAM-s](../../models/sam/README.md), [Depth Anything V2 Small (relative and metric)](../../models/depth/README.md), [Whisper tiny.en and tiny](../../models/whisper/README.md), [ViLT VQA](../../models/vilt/README.md), [EfficientSAM-Ti and S](../../models/promptsam/README.md) and [SmolVLM-256M](../../models/smolvlm/README.md) on ESP32-S3 or ESP32-P4 rev3. The firmware contains the Rust code. Weights, input and output stay on a FAT SD card. Signed 32-bit seek offsets limit each file to less than 2 GiB. The model-specific instructions create a pack, one input and an independent reference.

## Build and run

Use ESP-IDF 5.5.2 with its environment activated, the Espressif Rust toolchain named `esp` with Rust sources for Xtensa, and the Rust `riscv32imafc-unknown-none-elf` target for P4. The following builds only Depth Anything. Omit `-D NOMI_MODELS=depth` on a fresh build to include all six families. The valid comma-separated names are `sam,depth,whisper,vilt,promptsam,smolvlm`.

```sh
for chip in esp32s3 esp32p4; do
  build="$PWD/target/models/build-$chip"
  idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
    -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=depth build merge-bin
  python3 tools/run_model_sd.py depth target/depth "$chip" "$build"
  python3 models/depth/compare.py target/depth --output "target/depth/$chip.bin"
done
```

The example builds the ESP-IDF C code with `-Os` and the Rust kernels with `opt-level=3`. A three-way build comparison on the same six-adapter source reduced the application by 26,336 bytes on S3 and 32,272 bytes on P4 compared with IDF’s default `-Og`. All three requests on both targets reproduced the same output bytes. The sizes below use ESP-IDF 5.5.2 with profiling disabled. [Compiler flags, firmware hashes, elapsed times and heap peaks](../../verification/sd_build_profiles.json) The merged flash image includes the bootloader and partition table. The model weights stay on the SD card.

| Target | Depth only, application | Six families, application | Six families, merged flash image |
| --- | ---: | ---: | ---: |
| ESP32-S3 | 361,872 B | 606,912 B | 672,448 B |
| ESP32-P4 rev3 | 384,720 B | 602,288 B | 667,824 B |

Both depth-only images ran a depth map. Both six-family images ran FastSAM, answered a ViLT question, and returned nine EfficientSAM-S masks from RGB and from saved image features. Each output matched its host reference byte for byte. [Build hashes, sizes and boot checks](../../verification/sd_firmware.json)

The emulator runner requires esp-emu, mkfs.fat and mcopy. It copies the firmware, model and input into a private run directory, runs the firmware with 8 MiB of PSRAM on S3 or 32 MiB on P4, and extracts the completed output as `esp32s3.bin` or `esp32p4.bin`. The corresponding `.log` records guest time, bytes read and peak live allocations by the Rust allocator. Timing includes inference and file accesses through the output write. File close and SD unmount follow the timed region. The runner removes its temporary SD image on exit.

Pass `--cores 2` to run supported convolutions and projections with both cores. The worker and caller write disjoint output regions and share the same weight and activation buffers. This mode writes `esp32s3-2c.bin` or `esp32p4-2c.bin` with a matching log. The firmware reports the number of dispatched jobs. Add `-D NOMI_MODEL_IO_PROFILE=ON` to the IDF build for per-file bytes and microseconds spent inside read and write calls. With profiling enabled, models also report cumulative time and SD read/write time for named phases such as attention and feed-forward layers. These times aggregate visits during a complete inference. The peak live Rust heap size excludes the FreeRTOS worker and its 4 KiB stack.

For a physical board with PSRAM and a four-bit SDMMC slot, put `MODEL.TXT` (one model name), `MODEL.BIN` and `INPUT.BIN` in the root of a writable card. Set `CORES.TXT` to `2` to enable the worker. A card without that file uses one core. Match the SDMMC slot configuration in `main/main.c` to your board wiring. For a SmolVLM follow-up question, also copy the saved visual features to `CACHE.BIN`. The application opens that file read-only. The application owns `OUTPUT.BIN` and `TMP3.BIN` through `TMP7.BIN` on that card. After the UART reports `model output ready`, compare the output with the model's reference on the host. The published timings in this repository are from emulators.

To compare one and two cores, create a host `output.bin` first and run three paired measurements. Each pair uses the same firmware, input and model. The script alternates the run order and verifies every target output against the host. The JSON contains individual guest timings, byte counts, hashes and medians.

```sh
python3 tools/bench_model_sd.py sam target/sam-run esp32s3 target/models/build-esp32s3 >target/sam-s3.json
```

On S3 the runner reads the model file through the FatFS file descriptor. Depth Anything at 42×28 fell from 20.822 to 14.116 guest seconds across three two-core runs. FastSAM at 64×64 fell from 12.674 to 11.098 s across two runs. Both comparisons produced identical output bytes and peak Rust heap on each path. P4 uses buffered reads. [Individual samples and firmware hashes](../../verification/sd_io.json)

Build the native runner with the additional Cargo feature `heap-profile` to print peak live Rust bytes above the pre-inference baseline. This counter uses the native system allocator and excludes runtime allocations already live when inference starts. The native runner accepts `--profile-io` to print each file’s read/write byte and call counts and its highest written byte offset plus one. This includes the private scratch files used during inference. For example, `nomi-model-runner --profile-io --psram-mib 8 sam target/sam-640` reports the SD traffic and scratch capacity of the S3 placement policy.

The host runner accepts `--psram-mib 8` or `--psram-mib 32` before the model name to exercise the corresponding activation-placement policy. This selects a plan for native output comparisons. The emulator checks whether the allocations actually fit in the configured chip.

On a board, `-D NOMI_MODEL_PLAN_MIB=2` lets the placement planner choose a path for a 2 MiB external working budget. The default value of zero reports the detected PSRAM capacity. The allocator can still use the whole physical heap, and the UART reports the actual peak live Rust allocation. FastSAM, Depth Anything and EfficientSAM use the reported capacity to choose their activation plans. For a portable S3 pointwise-kernel control, configure `-D NOMI_MODEL_S3_FP=OFF` in a separate build directory.

### Find the phase that limits an SD request

Save the benchmark output and inspect one core count at a time. A baseline comparison checks the chip, model name and byte hashes of the input, optional image cache and output. The report flags a change in the model archive.

```sh
python3 tools/bench_model_sd.py smolvlm target/smolvlm-ask esp32s3 target/models/build-esp32s3 --cores 2 > run.json
python3 tools/profile_sd.py run.json --cores 2
python3 tools/profile_sd.py run.json --cores 2 --baseline previous.json
```

The phase table uses the measured boot closest to the median and ranks phases by time outside file callbacks, including synchronization. Each projection halves just that component and keeps the rest of the measured inference interval fixed. For the S3 cached cup-color question, the updated decoder took 246.22 s. Halving its decode work outside file callbacks projects a 1.061× whole-request speedup. Halving all timed file callbacks projects 1.420×. The measured speedup over the previous language kernels was 1.280×. [Measurement conditions and outputs](../../verification/smolvlm_storage.json)
