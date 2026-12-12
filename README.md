# Nomi

Nomi is a Rust inference framework for ESP32-S3 and ESP32-P4. Its host compiler lays out tensors before flashing. Its `no_std` runtime executes that plan from flash using a caller-owned arena.

## Why Nomi?

- **Know whether a model fits before flashing.** The compiler assigns temporary buffers by their last use. It fits FP32 YOLO11n at 704×704 in a 7,953,088-byte arena on the 8 MiB S3 emulator. [Memory planner](host/src/arena.rs) · [Check a memory plan](tools/verify_arena.py)
- **Find the next operator to speed up.** Measure clean inference separately from operator timings, verify each destination against the host, and replay a slow operator with its original inputs. Compare two builds, rank costs across models, or open an offline HTML report. [Simulator guide (日本語)](docs/verify-profile.ja.md) · [Verifier](tools/verify_profile.py)
- **Share work across two cores.** Both cores read the same weights and write separate output regions. A convolution can read its input branches directly, saving a copy. The second worker adds 4,748 bytes of internal heap in the detector example. [INT8 compiler](host/src/espdl) · [ESP kernels](esp-idf/isa)
- **Run models larger than RAM.** The SD adapters stream weights for models including Depth Anything, Whisper and SmolVLM. A saved image embedding can serve later prompts. [Model recipes](models/README.md) · [SD firmware](examples/model-sd/README.md)

## Benchmark

### Nomi and ESP-DL on two INT8 models

The table records the earlier ESP-EMU 1.4.0 baseline. For measurements of your current build, follow the [profile and verification guide](docs/verify-profile.ja.md).

Median inference time in **milliseconds** over three runs of each model's quantized photograph. Both runtimes used ESP-IDF 5.5.2 and ESP-EMU 1.4.0. S3 ran at 160 MHz with 8 MiB PSRAM and P4 rev3 at 400 MHz with 32 MiB. These are emulator guest times. Physical-board latency and power remain unmeasured.

| Model | Target | ESP-DL 3.3.16, 1 core | Nomi, 1 core | ESP-DL, 2 cores | Nomi, 2 cores | 2-core speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n 320 | S3 | 690.51 | 571.87 | 374.84 | **301.52** | 1.24× |
| YOLO11n 320 | P4 rev3 | 225.72 | 188.66 | 121.00 | **97.34** | 1.24× |
| MobileNetV2 224 | S3 | 275.85 | 236.17 | 143.84 | **134.01** | 1.07× |
| MobileNetV2 224 | P4 rev3 | 95.80 | 87.69 | 50.52 | **46.95** | 1.08× |

Nomi used resident inputs and flash-mapped weights. ESP-DL used default parameter placement. Timing excludes preprocessing, postprocessing and output checks. All 302,400 detector bytes and 1,000 classifier bytes matched ESP-DL. Across five inputs Nomi finished sooner in 19 of 20 two-core pairs. S3 MobileNetV2 on zeros took 150.3 ms versus ESP-DL's 143.8 ms. [Reproduce the comparison](docs/guide.ja.md#mobilenetv2-と-esp-dl-を比較する) · [Original timing samples](https://github.com/Hosi121/nomi/tree/15454f6059cdf3c82d65c212b255959920849593/verification)

### YOLO11n memory versus latency

The same INT8 detector can accept a full image or request rows on demand. All three plans return identical outputs. This two-core comparison used Nomi at `8d5bae7`. Row-fed timings include copying the image bands during inference.

| Input plan | Arena | S3 | P4 rev3 |
| --- | ---: | ---: | ---: |
| Resident | 700 KiB | 308.6 ms | 98.4 ms |
| Resident, tiled convolutions | 500 KiB | 312.5 ms | 99.3 ms |
| Rows on demand | **475 KiB** | 318.3 ms | 100.8 ms |

### YOWOv2-Nano video inference

Two-core guest times for the trained 3D backbone on 16 RGB frames at 224×224. A one-frame shift reuses stem features from the preceding clip. Capture, the 2D backbone and detection head are outside this measurement.

| Target | FP32 full clip | FP32 one-frame shift | Pointwise FMA full clip | Pointwise FMA one-frame shift |
| --- | ---: | ---: | ---: | ---: |
| S3 | 10.35 s | 8.24 s | 9.40 s | 7.22 s |
| P4 rev3 | 3.66 s | 2.03 s | 3.24 s | 1.61 s |

FMA rounds each pointwise multiply-add once. Both modes matched their respective host references. At 30 fps a camera produces more than a full clip during each inference, so the full-clip column applies when sampling the newest frames. [Backbone export](tools/yowo_stage.py) · [Window reference](tools/yowo_windows.py)

### Models streamed from SD

The December 2026 benchmarks report **guest seconds per request** on two cores in ESP-EMU 1.5.0. The firmware timer includes SD reads and writes. It starts after mounting the card and stops before closing the files. Physical-board latency remains unmeasured.

| Workload | S3 | P4 rev3 |
| --- | ---: | ---: |
| FastSAM-s, 640×640 RGB to two masks | 313.48 s | 98.97 s |
| EfficientSAM-Ti, three queries on a cached 256-side embedding | 6.73 s | 4.07 s |
| Depth Anything V2 Small, 512×512 RGB to 512×512 relative depth (518×518 network input) | 639.88 s | 304.11 s |
| ViLT-B/32, two questions on one 192×128 image | 84.72 s | 53.88 s |
| Whisper tiny, Japanese JSUT clip through end of text | 288.36 s | 149.28 s |
| SmolVLM-256M, caption from cached 512-side features | 391.72 s | 203.49 s |

Depth Anything streamed the 98.85 MB FP32 model once per request with I/O profiling enabled. Attention and feed-forward layers took 64% of guest time on S3 and 67% on P4. File I/O across all phases took 4.3% on S3 and 2.9% on P4. [Phase timings and output checks](https://github.com/Hosi121/nomi/blob/dbd5a0ed4bf3258f65b9b28503b874190ee54cf0/models/depth/results.json)

SmolVLM also produced the same caption directly from 512×512 RGB on S3 in 1,409.61 s with 7.50 MB peak Rust heap. The P4 RGB run has no completed timing. [Prepare and compare model outputs](models/README.md) · [Measure a request](examples/model-sd/README.md#profile)

### Language model decoding

SmolLM2-135M W8 ran from SD with one inference task and FP32 KV. Caching 4 MiB of weights on S3 reduced median time per token after the first from 33.64 to 32.96 s. On P4 a 16 MiB cache reduced it from 16.29 to 14.85 s. All logits matched the host. For Qwen2.5-0.5B W4 on P4, batching prompt projections reduced time to the first token on the Japanese capital question from 302.16 to 228.36 s. [Qwen benchmark and expected tokens](tools/bench_llm_qa.py) · [Test prompts](tests/fixtures/qwen_qa.json)

## Run a detector on your computer

From the repository root, verify the 475 KiB plan against ESP-DL.

```sh
cargo build --release --locked -p nomi-host
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798
curl -fL "$url/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl" -o target/s3.espdl
python3 tools/verify_int8.py s3 target/s3.espdl target/int8 --stream
```

The importer matched the fixed-input ESP-DL outputs for all 22 S3 and 30 P4 catalog exports. The FP32 ONNX path runs the tested fixed-shape YOLO operators with the original floating-point weights. For text generation, TinyStories runs from flash and SmolLM2-135M streams from SD on both chips. Qwen2.5-0.5B W4 was verified on P4 rev3. [Catalog check](tools/verify_espdl_catalog.py) · [SD language-model example](examples/llm-sd)

[ESP-IDF example](examples/esp-idf) · [C API](esp-idf/include/nomi.h) · [日本語ガイド](docs/guide.ja.md)
