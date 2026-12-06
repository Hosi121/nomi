# Nomi

Nomi is a Rust inference framework for the ESP32-S3 and ESP32-P4. Its compiler runs on your PC and puts the weights, execution order and tensor addresses in one model file. The `no_std` runtime maps the file from flash and executes it in a caller-owned arena. C and C++ applications can use the ESP-IDF component.

On the ESP32-P4 rev3 emulator, Nomi runs the published INT8 YOLO11n 320 detector in **101 ms** on two cores. ESP-DL takes **121 ms** on the same image and returns the same 302,400 output bytes. On the S3 emulator the times are **322 ms** and **375 ms**. These are inference times for a prepared input. Physical-board timing and power measurements are still open. [Benchmark details](verification/multicore_results.json) · [日本語の使い方](docs/guide.ja.md)

## Why Nomi?

**Find out whether a model fits before flashing it.** The host compiler assigns an address and a lifetime to every temporary tensor. The firmware borrows one arena of that size. For YOLO11n 320 INT8 you can choose a 700 KiB plan, or a 500 KiB plan that runs adjacent convolutions a few rows at a time. The weights and integer rounding are the same. For both chips, a Quint check on the exported plans found that the largest set of simultaneously live reservations fills the arena exactly. Reducing it further requires changing what runs together. [Memory planner](host/src/arena.rs) · [Placement checks](verification/README.md)

**Skip work that a faster kernel would still have to do.** Consider a channel concatenation feeding a 1×1 convolution. The convolution can read the original branches in order and accumulate their contributions directly. This saves a write of the combined tensor and a read of the same bytes. At a channel split, the compiler can send groups of output filters straight to their consumers. S3 and P4 have separate 128-bit PIE kernels for these paths. On YOLO11n 320, the full plan executes 153 operations from a 252-operation import. You can inspect the count with the command below. [INT8 compiler](host/src/espdl) · [PIE kernels](esp-idf/isa)

**Use the second core without a second arena.** The caller and a persistent FreeRTOS worker share read-only weights and take disjoint rows or output planes. They join before the next operator can reuse the storage. Enable `CONFIG_NOMI_DUAL_CORE` and reuse one worker across frames. The detector sample measured **4,748 bytes** of extra internal heap, including the worker stack, on both chips. The same worker API also handles full-precision convolution and mapped language-model projections. [C API](esp-idf/include/nomi.h) · [Worker protocol](verification/dual_rows.qnt)

**Run the detector at a higher resolution in FP32.** Keeping the same weights and raising the input resolution to 704×704 pushed the row-fed plan to 8,425,472 bytes. The largest available block on the 8 MiB S3 emulator was 8,257,536 bytes. Given an 8,200,000-byte budget, the compiler reordered independent detection heads and let three convolutions overwrite their final input after copying the pixels they still needed. The resulting **7,953,088-byte** plan ran on both one and two cores. All 1,463,616 raw outputs matched the ordered FP32 reference bit for bit and met the ONNX Runtime tolerance. The test uses 32 MiB of flash to hold the model and reference outputs. [Reproduce the memory limit](verification/README.md#fp32-budget-test)

## Benchmark

YOLO11n INT8, 320×320. Each chip runs its corresponding Espressif export with its own quantization scales and rounding. The input is the same letterboxed bus photograph. Both programs run under ESP-EMU 1.4.0 and ESP-IDF 5.5.2. Entries are median guest milliseconds for three inferences per core mode, with input preparation, output comparison and NMS outside the timer.

| Target | ESP-DL 3.3.16, 1 core | Nomi, 1 core | ESP-DL, 2 cores | Nomi, 2 cores | Nomi 1→2 cores |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESP32-S3 | 690.8 ms | 599.8 ms | 375.3 ms | **321.6 ms** | 1.87× |
| ESP32-P4 rev3 | 225.9 ms | 194.8 ms | 121.4 ms | **100.6 ms** | 1.94× |

Nomi uses the 700 KiB plan and flash-mapped weights here. ESP-DL uses its default parameter placement and its explicit single- or multi-core execution mode. ESP-DL also supports static memory planning and dual-core convolutions. S3 kernel selection depends on activation ranges. The measurement record includes signed random values, extremes, zeros and a deterministic pattern as well as the photo. [Measurements and conditions](verification/multicore_results.json) · [Reproduce the timing](verification/README.md#dual-core-benchmark) · [ESP-DL verifier](verification/espdl) · [ESP-DL design](https://github.com/espressif/esp-dl/blob/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/README.md)

The smaller INT8 plan saves **200 KiB** of arena. It uses 512,000 B for activations and scratch. ESP-DL reports 1,024,000 B of variable tensor storage for this model. Before the final nearest-neighbor kernel change, the 500 KiB plan took 326.3 ms on S3 and 101.7 ms on P4 in the two-core photo test. The table above uses the final kernel. The full-plan model files are 2.66 MB on both targets. The dual-core verifier apps are 230,848 B and 238,704 B respectively, an increase of 4,464 B and 2,800 B over the current single-core builds. Weights are stored in a separate partition. [Flash sizes and raw timings](verification/multicore_results.json)

## Try it on your computer

From the repository root, build the host tools and check all six output tensors of the S3 detector against a reference digest obtained from ESP-DL. This example uses Cargo, Python 3 and curl.

```sh
cargo build --release --locked -p nomi-host
mkdir -p target/fixtures
curl -fL https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl -o target/fixtures/s3.espdl
python3 tools/verify_int8.py s3 target/fixtures/s3.espdl target/int8
target/release/nomi-host inspect target/int8/s3.q8
```

For the smaller arena, pass `--small` to the verifier. To inspect every reservation, run the compiler directly.

```sh
target/release/nomi-host compile-espdl-small s3 target/fixtures/s3.espdl target/int8/s3-small.q8 --arena-report target/int8/placement.json
```

On an ESP, add `esp-idf/` to the application's `EXTRA_COMPONENT_DIRS`, map the model partition, and allocate the arena size reported by `nomi_i8_info`. The example restores the input for each frame, calls `nomi_i8_run` or `nomi_i8_run_dual`, and reads the six heads in order. Flash usage for the linked app and the model partition is reported separately. [ESP-IDF example](examples/esp-idf) · [Board and emulator instructions](docs/guide.ja.md)

## Models and precision

| Workload | Verified configuration | Reference |
| --- | --- | --- |
| YOLO11n, INT8 | S3 and P4 rev3, 320×320. Both arena sizes and core counts | ESP-DL, all six raw heads |
| YOLO11n, FP32 | Row-fed 320×320 and 640×640 on both chips. Budgeted 704×704 on S3 | Ordered scalar Rust and ONNX Runtime |
| TinyStories 15M | S3 and P4, W4 or W8 in mapped flash. Four generated tokens use 122,592 B of internal arena and no PSRAM | Independently quantized llama2.c, all vocabulary logits |
| SmolLM2-135M | S3 and P4, BF16 weights streamed from SD | PyTorch, 245,760 logits |
| Qwen2.5-0.5B-Instruct | Host, BF16 and W4, Japanese chat prompt | PyTorch, 12 greedy tokens per format |

The ONNX importer covers the fixed-shape FP32 operators used by the detector. The INT8 importer accepts the supported subset of Espressif's model format. On the P4 emulator, the TinyStories W4 example took 1.71 s on one core and 0.88 s on two for a five-token prompt, four generated tokens and verification of all 128,000 logits. For SD-backed models, reading the weights for each token can dominate latency. [Model recipes, accuracy and storage requirements](docs/guide.ja.md) · [Reference results](verification/kernel_results.json)
