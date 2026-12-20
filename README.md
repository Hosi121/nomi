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
| Choose an FP32 attention layout | [Replay eight variants on the first Depth encoder head](docs/profile-sd.ja.md#先頭ヘッドで配置を選ぶ) and rank verified timings within a scratch budget |
| Check a Depth kernel change | [Compare GELU and 3×3 convolution with ReLU](docs/profile-sd.ja.md#depth-の中間値で比較する) on recorded activations and fail on a byte mismatch or a slowdown |
| Integrate Nomi into an app | [ESP-IDF example](examples/esp-idf) · [C API](esp-idf/include/nomi.h) · [INT8 compiler](host/src/espdl) · [ESP kernels](esp-idf/isa) |

The importer matched ESP-DL on a fixed input for all [22 S3 and 30 P4 catalog exports](tests/fixtures/espdl_catalog.json). A [separate test of ten models](docs/espdl-holdout.ja.md) records which exports needed compatibility changes and which failed.

## Benchmark

### Two-core ESP-DL catalog

**Nomi ran all 52 catalog exports faster than ESP-DL 3.3.16 in ESP-EMU.** The geometric mean speedup was **1.579×** for inference and **1.571×** including input transfer. All 56 real inputs matched ESP-DL's output length and SHA-256.

| Target | Faster exports | Inference | Including transfer | Inputs at or above 1.20× including transfer |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 22 / 22 | 1.718× | 1.709× | 22 / 22 |
| ESP32-P4 rev3 | 30 / 30 | 1.483× | 1.477× | 34 / 34 |
| **Combined** | **52 / 52** | **1.579×** | **1.571×** | **56 / 56** |

Compared with `a7ca1f5`, Nomi at [`266e643`](https://github.com/Hosi121/nomi/tree/266e64348407c2e24339e6c7310ca5a68811534d) used **4.4% less time** including transfer on the same inputs. The number reaching 1.20× rose from 46 to 56. The smallest margin was 1.205× on P4 speaker verification.

The [catalog](tests/fixtures/espdl_catalog.json) counts each chip and resolution separately. We used 50 photograph inputs and three WAV clips for each of two speaker models. Speedup is ESP-DL time divided by Nomi time. We take the geometric mean within each export, then across exports, giving each export equal weight.

All **264 outputs** matched ESP-DL byte for byte. The table uses the 56 real inputs. In a separate check, Nomi also ran faster on all 208 synthetic inputs with four patterns per export.

### Example latencies

Median **guest milliseconds including input transfer** from a quantized tensor in flash. Image preprocessing, WAV feature extraction, postprocessing and output checks are outside the timed interval.
The two [LT-DETRv2 measurements](docs/benchmarks.ja.md#lt-detrv2-の追加計測) use `1c64a1b`. The other rows and the full catalog summary above use `266e643`.

| Model | Target | Nomi | ESP-DL | Speedup |
| --- | --- | ---: | ---: | ---: |
| MobileNetV2 224 | S3 | 98.256 | 144.430 | 1.470× |
| MobileNetV2 224 | P4 | 35.936 | 50.766 | 1.413× |
| YOLO11n 320 | S3 | 231.544 | 376.084 | 1.624× |
| YOLO11n 320 | P4 | 87.583 | 121.512 | 1.387× |
| YOLO26n 640 | S3 | 1,065.681 | 1,626.549 | 1.526× |
| YOLO26n 640 | P4 | 370.287 | 542.199 | 1.464× |
| LT-DETRv2 S 512 | P4 | 2,249.719 | 2,816.540 | 1.252× |
| LT-DETRv2 S 640 | P4 | 3,606.526 | 4,593.040 | 1.274× |
| Speaker verification, 3 s | P4 | 23.523 | 28.340 | 1.205× |
| Speaker verification, 6 s | P4 | 46.713 | 56.791 | 1.216× |

We used Nomi's `full` plan, ESP-IDF 5.5.2 and ESP-EMU 1.5.0 on two cores. S3 ran at 160 MHz with 8 MiB PSRAM and P4 rev3 at 400 MHz with 32 MiB. For each input we warmed up once, then timed three runs with operator profiling disabled. Physical-board latency and power remain unmeasured.

[Measurement details (日本語)](docs/benchmarks.ja.md) · [Reproduce the comparison](docs/profile-matrix.ja.md#入力を作って同じ条件で測り直す) · [Speaker verification from WAV](docs/benchmarks.ja.md#公式-wav-から埋め込みまで) · [Earlier one- and two-core measurements](https://github.com/Hosi121/nomi/blob/2b99ddb110b4f272bf15a9ed0bf44b88f49151cd/README.md#nomi-and-esp-dl-on-two-int8-models)

### Arena limits

At 75% of each export's [baseline arena](tests/fixtures/espdl_arena.csv), the compiler at `6f891e9` fit all 52 exports with resident inputs. At 50%, 24 fit with resident inputs and 42 fit when the compiler could also request rows on demand. We verified the resulting plans on the host against the fixed ESP-DL outputs.

For ESPDet-Pico 224 cat detection, reading rows on demand cut the arena by 58.4%. Including input transfer, the same photograph took 31.293 → 36.896 ms on S3 and 11.471 → 13.660 ms on P4. [Memory and latency by plan](docs/benchmarks.ja.md#メモリ上限と実行方法の選択)

### YOWOv2-Nano video inference

The trained 3D backbone processes 16 RGB frames at 224×224. A one-frame shift reuses stem features from the preceding clip. Times are medians over three windows after the first on two cores in ESP-EMU 1.4.0. Capture, the 2D backbone and detection head are outside this measurement.

| Target | FP32 full clip | FP32 one-frame shift | Pointwise FMA full clip | Pointwise FMA one-frame shift |
| --- | ---: | ---: | ---: | ---: |
| S3 | 10.35 s | 8.24 s | 9.40 s | 7.22 s |
| P4 rev3 | 3.66 s | 2.03 s | 3.24 s | 1.61 s |

FMA rounds each pointwise multiply-add once. Both modes matched their respective host references. At 30 fps a camera produces more than a full clip during each inference, so the full-clip column applies when sampling the newest frames. [Backbone export](tools/yowo_stage.py) · [Window reference](tools/yowo_windows.py)

Use the [pinned ShuffleNetV2 source](https://github.com/yjh0410/YOWOv2/blob/9e8d23c11ad26ef5e6cfc01e3f4f1112dee634bf/models/backbone/backbone_3d/cnn_3d/shufflnetv2.py) and [16-frame UCF24 checkpoint](https://github.com/yjh0410/YOWOv2/releases/download/yowo_v2_weight/yowo_v2_nano_ucf24.pth) for all three exports. To reproduce the original standalone stem and final block, fold batch normalization in PyTorch before exporting.

```sh
python3 tools/yowo_stage.py shufflnetv2.py yowo_v2_nano_ucf24.pth target/yowo/full --backbone
python3 tools/yowo_stage.py shufflnetv2.py yowo_v2_nano_ucf24.pth target/yowo/stem --stem --fold-bn
python3 tools/yowo_stage.py shufflnetv2.py yowo_v2_nano_ucf24.pth target/yowo/last --first 15 --fold-bn
```

### Models streamed from SD

The December 2026 benchmarks report **guest seconds per request** on two cores in ESP-EMU 1.5.0. Timing includes SD reads and writes and excludes card mounting and file close. Physical-board latency remains unmeasured.

Each row shows the median over three boots per chip with I/O profiling enabled. All 42 outputs matched the host byte for byte.

| Workload | S3 | P4 rev3 |
| --- | ---: | ---: |
| FastSAM-s, 640×640 RGB to two masks | 191.65 s | 64.44 s |
| EfficientSAM-Ti, three queries on a cached 256-side embedding | 5.66 s | 2.83 s |
| Depth Anything V2 Small, 512×512 RGB to 512×512 relative depth (518×518 network input) | 460.11 s | 193.37 s |
| ViLT-B/32, two questions on one 192×128 image | 67.54 s | 34.33 s |
| Whisper tiny, 2.08 s of Japanese speech (JSUT), 6 predictions | 171.21 s | 69.35 s |
| Whisper tiny.en, 11 s of English speech (JFK), 25 predictions | 223.04 s | 83.60 s |
| SmolVLM-256M, caption from cached 512-side features | 243.07 s | 132.54 s |

[FastSAM](docs/benchmarks.ja.md#fastsam-s) used `b00e031`, EfficientSAM used `bb8b096`, Depth Anything used `54464b0`, ViLT used the projection changes through `8a11fc2`, Whisper used `f3d5121`, and SmolVLM used the BF16 projection changes in `f01e575`. [Build details and reproduction steps (日本語)](docs/benchmarks.ja.md#sd-上のモデル)

Both Whisper rows use the [lossless `NWHISP05` layout](models/README.md#repack-a-whisper-vocabulary) and include all 1,500 positions in the 30-second window through the end-of-text prediction. Compared with `6178fad`, the Japanese clip took 4.4% less time on S3 and 2.6% less on P4. The English clip took 12.0% and 5.7% less, respectively. [Timings with the original `NWHISP03` files](docs/benchmarks.ja.md#whisper-tiny) also improved on both chips.

Depth Anything took **14.6% less time on S3 and 7.8% less on P4** than at `fa8ab99` with identical output. Each boot read 98,847,436 bytes from the FP32 model and recorded zero temporary file I/O. Attention and feed-forward layers took 67.4% of guest time on S3 and 66.7% on P4. File I/O took 2.1% on S3 and 3.2% on P4.

With 512×512 RGB input, SmolVLM produced the same 121-byte result on both chips. One boot per chip at `9bac4c9` took 1,172.81 s on S3 and 592.98 s on P4, including the image encoder. The cached-feature result in the table also uses a 24 MiB weight cache on P4. [Prepare and compare model outputs](models/README.md) · [Measure a request](examples/model-sd/README.md#profile)

### Language model decoding

The SD benchmarks below stream weights from `/sd/MODEL.LM` through an 8 KiB internal SRAM buffer. PSRAM holds the KV cache and working tensors. With weight caching off, SmolLM2 W4 reads about 75.8 MB per token after the prompt. [Weight placement and caching options (日本語)](docs/llm-profile.ja.md#重みを置く場所)

Sharing W4 prompt rows between the reader and the second core reduced **time to first token by 21.5% on S3 and 12.5% on P4** for SmolLM2-135M-Instruct with the weight cache off. Both builds used the same five-token prompt, two cores, FP32 KV and the same cache limit per row below.

| SmolLM2 W4 | Weight cache | First token | Later token, new build | Five tokens |
| --- | ---: | ---: | ---: | ---: |
| S3 | 0 MiB | 18.300 → 14.357 s | 9.875 s | 57.759 → 53.845 s |
| S3 | 6 MiB | 18.325 → 14.785 s | 9.362 s | 55.756 → 52.216 s |
| P4 rev3 | 0 MiB | 7.751 → 6.779 s | 5.587 s | 30.100 → 29.108 s |
| P4 rev3 | 24 MiB | 8.010 → 7.510 s | 4.222 s | 24.881 → 24.381 s |

Each row compares three alternating boots per build on ESP-EMU. All 24 boots matched all 245,760 host logits. The first token includes setup. Five-token inference includes loading the weight cache and excludes setup and logit checks. With the cache off, S3 took 0.10% longer per later token. [Full W4 comparison from `1c3f57f` to `84e96cc` (日本語)](docs/llm-profile.ja.md#w4-のプロンプト処理を分担する)

#### TinyStories 15M

With weight caching off, the same change cut five-token W4 inference from 5.858 to 5.648 s on S3 and 3.184 to 3.164 s on P4. With caching on, first-token time was unchanged on both chips. All 24 boots matched all 160,000 host logits.

An earlier change let both cores use complete rows directly from PSRAM. At fixed cache limits, W4 inference fell by **36.9% on S3 and 37.3% on P4**. Only P4 held the full model. [W4 and W8 at fixed cache limits (日本語)](docs/llm-profile.ja.md#psram-上の射影行を直接使う)

| Chip | Cache limit | W4, five tokens | W8, five tokens |
| --- | ---: | ---: | ---: |
| S3 | 6 MiB | 6.350 → 4.005 s | 8.910 → 7.745 s |
| P4 rev3 | 24 MiB | 2.468 → 1.548 s | 2.866 → 2.025 s |

Processing complete 32-weight blocks separately from the final partial block cut [TinyStories W4 decode time per token](docs/llm-profile.ja.md#常駐行の-32-重み単位の処理) from 566 to 516 ms on S3 and from 171 to 163 ms on P4. With the same cache limits, five tokens took 3.755 s and 1.526 s respectively. SmolLM2 W4 improved by less than 1% overall. Its first token on P4 took 7 µs longer.

#### Other language model configurations

SmolLM2-135M W8 ran from SD with one inference task and FP32 KV. Caching 4 MiB of weights on S3 reduced median time per token after the first from 33.64 to 32.96 s. On P4 a 16 MiB cache reduced it from 16.29 to 14.85 s. All logits matched the host. For Qwen2.5-0.5B W4 on P4, batching prompt projections reduced time to the first token on the Japanese capital question from 302.16 to 228.36 s. [Qwen benchmark and expected tokens](tools/bench_llm_qa.py) · [Test prompts](tests/fixtures/qwen_qa.json)

TinyStories also runs [directly from memory-mapped flash](examples/esp-idf/main/llm_flash.c) on both emulated chips. Qwen2.5-0.5B W4 was verified on P4 rev3. [SD language-model example](examples/llm-sd)
