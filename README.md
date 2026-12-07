# Nomi

Nomi is a Rust inference framework for the ESP32-S3 and ESP32-P4. Its compiler runs on your PC and puts the weights, execution order and tensor addresses in one model file. The `no_std` runtime maps the file from flash and executes it in a caller-owned arena. C and C++ applications can use the ESP-IDF component.

On the ESP32-P4 rev3 emulator, Nomi runs the published INT8 YOLO11n 320 detector in **98.4 ms** on two cores. ESP-DL takes **121.4 ms** on the same image and returns the same 302,400 output bytes. On the S3 emulator the times are **308.6 ms** and **375.3 ms**. These are inference times for a prepared input. Physical-board timing and power measurements are still open. [Benchmark details](verification/README.md#conv-filter-reuse) · [日本語の使い方](docs/guide.ja.md)

## Why Nomi?

**Find out whether a model fits before flashing it.** The host compiler assigns an address and a lifetime to every temporary tensor. The firmware borrows one arena of that size. YOLO11n 320 INT8 uses 700 KiB with a resident image, 500 KiB with tiled convolutions, or 475 KiB when it reads the image in bands. The 475 KiB plan reads each of the 307,200 input bytes once. It keeps the three rows shared by neighboring bands in the arena. The weights and integer rounding stay the same. Quint checks that live reservations and their views fit the exported layout. [Memory planner](host/src/arena.rs) · [Placement checks](verification/README.md)

**Skip work that a faster kernel would still have to do.** Consider a channel concatenation feeding a 1×1 convolution. The convolution can read the original branches in order and accumulate their contributions directly. This saves a write of the combined tensor and a read of the same bytes. At a channel split, the compiler can send groups of output filters straight to their consumers. S3 and P4 have separate 128-bit PIE kernels for these paths. On YOLO11n 320, the full plan executes 153 operations from a 252-operation import. You can inspect the count with the command below. [INT8 compiler](host/src/espdl) · [PIE kernels](esp-idf/isa)

**Use the second core without a second arena.** The caller and a persistent FreeRTOS worker share weights and write to disjoint output regions. A one-row temporal convolution can split along its width. A 7×7 pointwise projection can give the cores 24 and 25 pixels, instead of 21 and 28. In the eight trained MobileNetV2 layers with that geometry, the sum of the individual two-core timings fell from 9.62 to 8.49 ms on the P4 emulator. Enable `CONFIG_NOMI_DUAL_CORE` and reuse one worker across frames. The detector sample measured **4,748 bytes** of extra internal heap, including the stack, on both chips. The same worker API also handles full-precision convolution and mapped language-model projections. [Layer benchmarks](verification/README.md#int8-column-benchmark) · [C API](esp-idf/include/nomi.h) · [Worker protocol](verification/dual_rows.qnt)

**Run the detector at a higher resolution in FP32.** Keeping the same weights and raising the input resolution to 704×704 pushed the row-fed plan to 8,425,472 bytes. The largest available block on the 8 MiB S3 emulator was 8,257,536 bytes. Given an 8,200,000-byte budget, the compiler reordered independent detection heads and let three convolutions overwrite their final input after copying the pixels they still needed. The resulting **7,953,088-byte** plan ran on both one and two cores. All 1,463,616 raw outputs matched the ordered FP32 reference bit for bit and met the ONNX Runtime tolerance. The test uses 32 MiB of flash to hold the model and reference outputs. [Reproduce the memory limit](verification/README.md#fp32-budget-test)

## Benchmark

### YOLO11n image detection

To profile an ESP-IDF application, `esp-profile` samples program counters against its ELF and ranks hot functions. Its wall-time report also accepts named spans from other programs. On YOLO11n 320, the profiler identified dense 3×3 convolution as the largest cost. The kernels now retain two 16-byte filter vectors across neighboring pixels and fetch the next row’s weights during the current row’s final multiply-adds. Two-core inference fell from 313.6 to 308.6 ms on S3 and from 100.3 to 98.4 ms on P4 in ESP-EMU. Dense 3×3 convolutions still account for 42.0% and 47.1% of total time. [Standalone profiler](tools/esp-profile) · [Operator timings](verification/README.md#yolo-operator-profile) · [Kernel comparison](verification/README.md#conv-filter-reuse)

YOLO11n INT8, 320×320. Each chip runs its corresponding Espressif export with its own quantization scales and rounding. The input is the same letterboxed bus photograph. Both programs run under ESP-EMU 1.4.0 and ESP-IDF 5.5.2. The tables use Nomi at `8d5bae7` and report median guest milliseconds for three inferences per core mode, with input preparation, output comparison and NMS outside the timer.

| Target | ESP-DL 3.3.16, 1 core | Nomi, 1 core | ESP-DL, 2 cores | Nomi, 2 cores | Nomi 1→2 cores |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESP32-S3 | 690.8 ms | 581.9 ms | 375.3 ms | **308.6 ms** | 1.89× |
| ESP32-P4 rev3 | 225.9 ms | 190.6 ms | 121.4 ms | **98.4 ms** | 1.94× |

Nomi uses the 700 KiB plan and flash-mapped weights here. ESP-DL uses its default parameter placement and its explicit single- or multi-core execution mode. ESP-DL also supports static memory planning and dual-core convolutions. S3 kernel selection depends on activation ranges. The tests also cover signed random values, extremes, zeros and a deterministic pattern. [Nomi measurements](verification/conv_filter_results.json) · [ESP-DL measurements and conditions](verification/multicore_results.json) · [Reproduce the timing](verification/README.md#dual-core-benchmark) · [ESP-DL verifier](verification/espdl) · [ESP-DL design](https://github.com/espressif/esp-dl/blob/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/README.md)

For applications with a tighter RAM budget, the compiler can tile the first two convolutions and accept the image a band at a time. On the same two-core photo test, this saves 225 KiB and adds 9.7 ms on S3 or 2.4 ms on P4.

| Input plan | Arena | S3 | P4 rev3 |
| --- | ---: | ---: | ---: |
| Full, resident image | 700 KiB | 308.6 ms | 98.4 ms |
| Tiled, resident image | 500 KiB | 312.5 ms | 99.3 ms |
| Tiled, forward-only input | **475 KiB** | 318.3 ms | 100.8 ms |

The streamed times include copying input bands from flash. The resident plans receive the image before the timer starts. ESP-DL reports 1,024,000 B of variable tensor storage for this model. [Reproduce the streamed comparison](verification/README.md#int8-stream)

The full-plan model files are 2.66 MB on both targets. With the default release profile, the dual-core verifier apps for this benchmark are 232,928 B on S3 and 241,744 B on P4, including ESP-IDF and the comparison code. Weights live in a separate partition. [Linked app sizes, pack hashes and timings](verification/conv_filter_results.json)

### YOWOv2-Nano video inference

The trained 3D backbone takes 16 RGB frames at 224×224. A one-frame shift can reuse features from the first convolution. A live camera at 30 fps advances by more than 16 frames during inference on either target, so the **full clip** column applies to an application that always picks the latest frames.

| Two-core emulator | Full clip, default FP32 | One-frame shift | Full clip, pointwise FMA | One-frame shift, FMA | Cached frames | Arena + cache + RGB ring |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESP32-S3, 8 MiB PSRAM | 10.35 s | 8.24 s | **9.40 s** | **7.22 s** | 5 | 7.75 MiB |
| ESP32-P4 rev3, 32 MiB PSRAM | 3.66 s | 2.03 s | **3.24 s** | **1.61 s** | 13 | 10.05 MiB |

The default keeps the original FP32 results. At `eaeda7c` a full clip took 12.35 s on S3 and 3.94 s on P4. The experimental `CONFIG_NOMI_POINTWISE_FMA` setting rounds each multiply-add once in unit-stride, unpadded FP32 1×1 projections. Both modes read the same model file. To generate a matching host reference for FMA, build with `cargo build --release -p nomi-host --features pointwise-fma`.

These are ESP-EMU 1.4.0 guest-time medians for three clips after warm-up. Both chips matched their mode’s host reference for all 22,736 outputs on each of four clips. Camera capture, the 2D backbone, the detection head and physical-board timing remain unmeasured. [Reproduce the comparison](verification/README.md#fp32-pointwise-fma) · [Timings, numerical differences and firmware sizes](verification/fp32_pointwise_results.json)

## Try it on your computer

From the repository root, build the host tools and check all six output tensors of the S3 detector against a reference digest obtained from ESP-DL. This example uses Cargo, Python 3 and curl.

```sh
cargo build --release --locked -p nomi-host
mkdir -p target/fixtures
curl -fL https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl -o target/fixtures/s3.espdl
python3 tools/verify_int8.py s3 target/fixtures/s3.espdl target/int8
target/release/nomi-host inspect target/int8/s3.q8
```

Pass `--small` for a resident image or `--stream` for a forward-only image source. To inspect the streamed reservations, run the compiler directly.

```sh
target/release/nomi-host compile-espdl-stream s3 target/fixtures/s3.espdl target/int8/s3-stream.q8 --arena-report target/int8/placement.json
```

On an ESP, add `esp-idf/` to the application's `EXTRA_COMPONENT_DIRS`, map the model partition, and allocate the arena size reported by `nomi_i8_info`. The example calls `nomi_i8_run` or `nomi_i8_run_dual` for resident images. For a streamed pack, the corresponding `_from_reader` functions request NHWC bytes in order on the calling task. Both paths return the same six raw heads. Flash usage for the linked app and the model partition is reported separately. [ESP-IDF example](examples/esp-idf) · [Board and emulator instructions](docs/guide.ja.md)

## Models and precision

Nomi runs all 52 model files distributed for ESP32-S3 and ESP32-P4 in ESP-DL 3.3.16. With a fixed input, the Rust host and emulated target firmware reproduced every output byte from ESP-DL for all 22 S3 exports and all 30 P4 exports. These include mixed-precision YOLO26, PP-OCR recognition and speaker verification. P4 applications that run LTDETRv2 enable `CONFIG_NOMI_ESPDL_TRANSFORMER`. Its 512 and 640 exports use 3.23 and 5.05 MiB of activation arena, respectively. [Model hashes, memory and reproduction](verification/README.md#espdl-model-catalog)

| Workload | Verified configuration | Reference |
| --- | --- | --- |
| YOLO11n, INT8 | S3 and P4 rev3, 320×320. Resident, tiled and streamed input plans, one or two cores | ESP-DL, all six raw heads |
| YOWOv2-Nano, complete FP32 3D backbone | All 16 ShuffleNet blocks on S3 and P4. Streaming a 16-frame 224×224 clip cuts the arena from 28,901,376 to 4,214,784 B | [Trained backbone](verification/README.md#yowo-backbone) · [Overlapping video benchmark](#yowov2-nano-video-inference) |
| YOLO11n-seg, INT8 | 640×640 on S3 and P4 rev3, one or two cores, 4,710,400 B arena | [ESP-DL, all ten raw outputs](verification/README.md#yolo11n-seg) |
| YOLO11n, FP32 | Row-fed 320×320 and 640×640 on both chips. Budgeted 704×704 on S3 | [Ordered FP32, ONNX Runtime and projection timings](verification/README.md#fp32-yolo-projections) |
| TinyStories 15M | S3 and P4, W4 or W8 in mapped flash. Four generated tokens use 122,592 B of internal arena and no PSRAM | Independently quantized llama2.c, all vocabulary logits |
| SmolLM2-135M | S3 and P4, BF16 weights streamed from SD | PyTorch, 245,760 logits |
| Qwen2.5-0.5B-Instruct | Host, BF16 and W4, Japanese chat prompt | PyTorch, 12 greedy tokens per format |

The ONNX importer covers the fixed-shape FP32 operators used by the detector. The ESP-DL importer preserves the signed 8-bit and 16-bit tensor types in supported exports. On the P4 emulator, the TinyStories W4 example took 1.71 s on one core and 0.88 s on two for a five-token prompt, four generated tokens and verification of all 128,000 logits. For SD-backed models, reading the weights for each token can dominate latency. [Model recipes, accuracy and storage requirements](docs/guide.ja.md) · [Reference results](verification/kernel_results.json)
