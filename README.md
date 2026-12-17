# Nomi

Nomi is a Rust inference framework for ESP32-S3 and ESP32-P4. Its host compiler plans tensor storage before flashing. The `no_std` runtime executes that plan from flash using a caller-owned arena. Larger models can stream weights from SD.

[日本語ガイド](docs/guide.ja.md) · [ESP-EMU verifier](docs/verify-profile.ja.md) · [Benchmarks](#benchmark) · [C API](esp-idf/include/nomi.h)

## Run a detector on your computer

Run the INT8 export of YOLO11n 320 on the host with Rust, Cargo, Python 3.10+ and curl. Start in the repository root. This check uses the Python standard library and requires no ESP hardware or emulator.

```sh
cargo build --release --locked -p nomi-host
chip=s3   # or p4
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798
curl -fL "$url/models/coco_detect/models/$chip/coco_detect_yolo11n_320_s8_v1.espdl" -o "target/$chip.espdl"
python3 tools/verify_int8.py "$chip" "target/$chip.espdl" target/int8 --stream
```

For S3, look for `s3: matched 302400 output bytes`. The [check](tools/verify_int8.py) verifies the model hash, compiles a plan that reads image rows on demand, and compares the output hash for one fixed input with the recorded ESP-DL result. Inspect the plan with `target/release/nomi-host inspect target/int8/s3-stream.q8`.

## Choose a workflow

| Goal | Where to start |
| --- | --- |
| Find slow operators | [Run the verifier in ESP-EMU](docs/verify-profile.ja.md), replay a single operator and compare two builds. [Speaker verification from WAV](docs/profile-audio.ja.md#話者照合を公式-wav-から再現する) |
| Fit an arena budget | [Choose a memory plan](docs/profile-memory.ja.md) and [check buffer lifetimes](tools/verify_arena.py). FP32 YOLO11n at 704×704 used a 7,953,088-byte arena on the 8 MiB S3 emulator. |
| Run other models | [Check the ESP-DL catalog](tools/verify_espdl_catalog.py), [compare multiple models](docs/profile-matrix.ja.md) or [verify FP32 YOLO against ONNX Runtime](docs/guide.ja.md#fp32-の出力を-onnx-runtime-と照合する). |
| Stream weights from SD | [Prepare a model](models/README.md), [build the SD firmware](examples/model-sd/README.md) and [measure each phase](docs/profile-sd.ja.md). For text generation, see the [language model guide](docs/llm-profile.ja.md). |
| Integrate Nomi into an app | [ESP-IDF example](examples/esp-idf) · [C API](esp-idf/include/nomi.h) · [INT8 compiler](host/src/espdl) · [ESP kernels](esp-idf/isa) |

The importer matched ESP-DL on a fixed input for all [22 S3 and 30 P4 catalog exports](tests/fixtures/espdl_catalog.json). A [separate test of ten models](docs/espdl-holdout.ja.md) records which exports needed compatibility changes and which failed.

## Benchmark

### Two-core ESP-DL catalog

On ESP-EMU 1.5.0, Nomi at `a7ca1f5` matched ESP-DL 3.3.16 byte for byte on all 264 model and input pairs. The table gives geometric means across models for 50 photograph inputs and six audio clips. Each timing is the median of three runs after warm-up. Input transfer starts at the quantized tensor in flash. Image and audio preprocessing are outside both intervals.

| Target | Models faster in inference | Inference speedup | Speedup including input transfer | Real inputs at least 1.2× faster including transfer |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 22 / 22 | 1.666× | 1.657× | 22 / 22 |
| ESP32-P4 rev3 | 30 / 30 | 1.402× | 1.397× | 24 / 34 |

[Measurement details and model results (日本語)](docs/benchmarks.ja.md) · [Reproduce the comparison](docs/profile-matrix.ja.md#入力を作って同じ条件で測り直す) · [Speaker verification timings](docs/benchmarks.ja.md#話者照合で差がついた処理)

### Nomi and ESP-DL on two INT8 models

This earlier baseline used Nomi at `23b0bd2`, ESP-IDF 5.5.2 and ESP-EMU 1.4.0. S3 ran at 160 MHz with 8 MiB PSRAM and P4 rev3 at 400 MHz with 32 MiB. Times are median **guest milliseconds** over three runs of each model's quantized photograph with operator timing disabled. Physical-board latency and power remain unmeasured.

| Model | Target | ESP-DL 3.3.16, 1 core | Nomi, 1 core | ESP-DL, 2 cores | Nomi, 2 cores | 2-core speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n 320 | S3 | 690.51 | 571.87 | 374.84 | **301.52** | 1.24× |
| YOLO11n 320 | P4 rev3 | 225.72 | 188.66 | 121.00 | **97.34** | 1.24× |
| MobileNetV2 224 | S3 | 275.85 | 236.17 | 143.84 | **134.01** | 1.07× |
| MobileNetV2 224 | P4 rev3 | 95.80 | 87.69 | 50.52 | **46.95** | 1.08× |

Nomi used resident inputs and flash-mapped weights. ESP-DL used default parameter placement. Timing excludes preprocessing, postprocessing and output checks. All 302,400 detector bytes and 1,000 classifier bytes matched ESP-DL. The second Nomi worker used 4,748 additional bytes of internal heap in the detector example.

Across five inputs Nomi finished sooner in 19 of 20 two-core pairs. S3 MobileNetV2 on zeros took 150.3 ms versus ESP-DL's 143.8 ms. [Reproduce the MobileNetV2 comparison](docs/guide.ja.md#mobilenetv2-と-esp-dl-を比較する) · [Original timing samples](https://github.com/Hosi121/nomi/tree/15454f6059cdf3c82d65c212b255959920849593/verification)

### YOLO11n memory versus latency

The same INT8 detector can accept a full image or request rows on demand. All three plans matched ESP-DL on five inputs. The table shows median times for the photograph over three two-core runs with Nomi at `8d5bae7` on ESP-EMU 1.4.0. Row-fed timings include copying the image bands during inference.

| Input plan | Arena | S3 | P4 rev3 |
| --- | ---: | ---: | ---: |
| Resident | 700 KiB | 308.6 ms | 98.4 ms |
| Resident, tiled convolutions | 500 KiB | 312.5 ms | 99.3 ms |
| Rows on demand | **475 KiB** | 318.3 ms | 100.8 ms |

### YOWOv2-Nano video inference

The trained 3D backbone processes 16 RGB frames at 224×224. A one-frame shift reuses stem features from the preceding clip. Times are medians over three windows after the first on two cores in ESP-EMU 1.4.0. Capture, the 2D backbone and detection head are outside this measurement.

| Target | FP32 full clip | FP32 one-frame shift | Pointwise FMA full clip | Pointwise FMA one-frame shift |
| --- | ---: | ---: | ---: | ---: |
| S3 | 10.35 s | 8.24 s | 9.40 s | 7.22 s |
| P4 rev3 | 3.66 s | 2.03 s | 3.24 s | 1.61 s |

FMA rounds each pointwise multiply-add once. Both modes matched their respective host references. At 30 fps a camera produces more than a full clip during each inference, so the full-clip column applies when sampling the newest frames. [Backbone export](tools/yowo_stage.py) · [Window reference](tools/yowo_windows.py)

### Models streamed from SD

The December 2026 benchmarks report **guest seconds per request** on two cores in ESP-EMU 1.5.0. Timing includes SD reads and writes and excludes card mounting and file close. Physical-board latency remains unmeasured.

The first four rows show medians over three boots per chip with I/O profiling enabled. All 24 outputs matched the host byte for byte. The last two rows each report one earlier run per chip.

| Workload | S3 | P4 rev3 |
| --- | ---: | ---: |
| FastSAM-s, 640×640 RGB to two masks | 265.84 s | 75.82 s |
| EfficientSAM-Ti, three queries on a cached 256-side embedding | 5.99 s | 3.21 s |
| Depth Anything V2 Small, 512×512 RGB to 512×512 relative depth (518×518 network input) | 538.78 s | 209.69 s |
| ViLT-B/32, two questions on one 192×128 image | 84.72 s | 53.61 s |
| Whisper tiny, Japanese JSUT clip through end of text | 288.36 s | 149.28 s |
| SmolVLM-256M, caption from cached 512-side features | 391.72 s | 203.49 s |

FastSAM (FS8) used local changes on top of `c2adb4f`. EfficientSAM and ViLT used `0e0e2d7`. Depth Anything used `fa8ab99`. [Build details and reproduction steps (日本語)](docs/benchmarks.ja.md)

Depth Anything streamed the 98,847,436-byte FP32 model once per request. Attention and feed-forward layers took 62.6% of guest time on S3 and 64.1% on P4. File I/O across all phases took 5.1% on S3 and 3.9% on P4.

SmolVLM also produced the same caption directly from 512×512 RGB on S3 in 1,409.61 s with 7.50 MB peak Rust heap. The P4 RGB run has no completed timing. [Prepare and compare model outputs](models/README.md) · [Measure a request](examples/model-sd/README.md#profile)

### Language model decoding

SmolLM2-135M W8 ran from SD with one inference task and FP32 KV. Caching 4 MiB of weights on S3 reduced median time per token after the first from 33.64 to 32.96 s. On P4 a 16 MiB cache reduced it from 16.29 to 14.85 s. All logits matched the host. For Qwen2.5-0.5B W4 on P4, batching prompt projections reduced time to the first token on the Japanese capital question from 302.16 to 228.36 s. [Qwen benchmark and expected tokens](tools/bench_llm_qa.py) · [Test prompts](tests/fixtures/qwen_qa.json)

TinyStories ran from flash and SmolLM2-135M streamed from SD on both emulated chips. Qwen2.5-0.5B W4 was verified on P4 rev3. [SD language-model example](examples/llm-sd)
