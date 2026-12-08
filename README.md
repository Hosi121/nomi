# Nomi

Nomi is a Rust inference framework for the ESP32-S3 and ESP32-P4. Its compiler runs on your PC and puts the weights, execution order and tensor addresses in one model file. The `no_std` runtime maps the file from flash and executes it in a caller-owned arena. C and C++ applications can use the ESP-IDF component.

On two emulated ESP32-P4 cores, Nomi runs INT8 MobileNetV2 224 in **47.5 ms** and YOLO11n 320 in **98.1 ms**. ESP-DL takes **50.5 ms** and **121.0 ms** on the same prepared photographs. Both runtimes return identical raw outputs. [S3 and P4 benchmarks](#nomi-and-esp-dl-on-two-int8-models) · [日本語の使い方](docs/guide.ja.md)

## Why Nomi?

**Find out whether a model fits before flashing it.** The host compiler assigns an address and a lifetime to every temporary tensor. The firmware borrows one arena of that size. YOLO11n 320 INT8 uses 700 KiB with a resident image, 500 KiB with tiled convolutions, or 475 KiB when it reads the image in bands. The 475 KiB plan reads each of the 307,200 input bytes once. It keeps the three rows shared by neighboring bands in the arena. The weights and integer rounding stay the same. Quint checks that live reservations and their views fit the exported layout. [Memory planner](host/src/arena.rs) · [Placement checks](verification/README.md)

**Skip work that a faster kernel would still have to do.** Consider a channel concatenation feeding a 1×1 convolution. The convolution can read the original branches in order and accumulate their contributions directly. This saves a write of the combined tensor and a read of the same bytes. At a channel split, the compiler can send groups of output filters straight to their consumers. S3 and P4 have separate 128-bit PIE kernels for these paths. On YOLO11n 320, the full plan executes 153 operations from a 252-operation import. You can inspect the count with the command below. [INT8 compiler](host/src/espdl) · [PIE kernels](esp-idf/isa)

**Use the second core without a second arena.** The caller and a persistent FreeRTOS worker share weights and write to disjoint output regions. A one-row temporal convolution can split along its width. A 7×7 pointwise projection can give the cores 24 and 25 pixels, instead of 21 and 28. In the eight trained MobileNetV2 layers with that geometry, the sum of the individual two-core timings fell from 9.62 to 8.49 ms on the P4 emulator. Enable `CONFIG_NOMI_DUAL_CORE` and reuse one worker across frames. The detector sample measured **4,748 bytes** of extra internal heap, including the stack, on both chips. The same worker API also handles full-precision convolution and mapped language-model projections. [Layer benchmarks](verification/README.md#int8-column-benchmark) · [C API](esp-idf/include/nomi.h) · [Worker protocol](verification/dual_rows.qnt)

**Run the detector at a higher resolution in FP32.** Keeping the same weights and raising the input resolution to 704×704 pushed the row-fed plan to 8,425,472 bytes. The largest available block on the 8 MiB S3 emulator was 8,257,536 bytes. Given an 8,200,000-byte budget, the compiler reordered independent detection heads and let three convolutions overwrite their final input after copying the pixels they still needed. The resulting **7,953,088-byte** plan ran on both one and two cores. All 1,463,616 raw outputs matched the ordered FP32 reference bit for bit and met the ONNX Runtime tolerance. The test uses 32 MiB of flash to hold the model and reference outputs. [Reproduce the memory limit](verification/README.md#fp32-budget-test)

**Keep a large model on SD and reuse its image features.** Both chips ran the 513.5 MB SmolVLM-256M checkpoint from a card. The firmware loads weights as it evaluates each layer. With EfficientSAM-Ti you can save the image embedding and issue a new point or box prompt later. A new box on the same 256-pixel encoder input took **7.94 s on S3 and 3.37 s on P4**, down from 72.57 s and 26.25 s starting from RGB. Both paths returned identical masks and scores. [Interactive segmentation](models/promptsam/README.md) · [SD model runner](examples/model-sd/README.md)

## Benchmark

### Nomi and ESP-DL on two INT8 models

Each pair runs the same Espressif model export, quantized photograph and core count. These are median guest inference times across three runs per mode in ESP-EMU 1.4.0 with ESP-IDF 5.5.2. The last column divides ESP-DL time by Nomi time. Across the two models, two targets and five inputs, Nomi finished sooner in 19 of 20 two-core comparisons.

| Model | Target | ESP-DL 3.3.16, 1 core | Nomi, 1 core | ESP-DL, 2 cores | Nomi, 2 cores | ESP-DL / Nomi, 2 cores |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n 320 | S3 | 690.51 ms | 571.87 ms | 374.84 ms | **301.52 ms** | 1.24× |
| YOLO11n 320 | P4 rev3 | 225.72 ms | 188.66 ms | 121.00 ms | **97.34 ms** | 1.24× |
| MobileNetV2 224 | S3 | 275.85 ms | 236.17 ms | 143.84 ms | **134.01 ms** | 1.07× |
| MobileNetV2 224 | P4 rev3 | 95.80 ms | 87.69 ms | 50.52 ms | **46.95 ms** | 1.08× |

Every run checks all 302,400 detector output bytes or all 1,000 classifier output bytes. The timer excludes image preparation, class selection, NMS and output comparison. Nomi uses flash-mapped weights and a resident-input arena of 700 KiB for YOLO11n or 1,470 KiB for MobileNetV2. ESP-DL uses its default parameter placement. S3 timing depends on the input. With an all-zero classifier input, Nomi took 150.3 ms and ESP-DL took 143.8 ms. Physical-board latency and power remain unmeasured for Nomi. [Both models across five inputs](verification/dense_certificate_results.json) · [Matched ESP-DL samples](verification/mobilenetv2_kernel_results.json) · [Reproduction](verification/README.md#mobilenetv2-benchmark)

MobileNetV2 took 256.43 ms on S3 and 68.10 ms on P4 at `ecd937e`. Direct output stores, depthwise filter reuse and a tighter bound on the S3 accumulator brought it to 138.01 and 48.47 ms. Moving the hardware loop across pixels in 16-input ReLU projections saved another **2.49 ms on S3 and 0.94 ms on P4**. The RGB and dense kernels at `3aa26f9` saved a further **1.34 ms and 0.58 ms** on the classifier photo. A 10× lead over ESP-DL on the classifier would require 14.38 ms and 5.05 ms, respectively. [Whole-model comparison and MAC reduction trials](verification/mac_trials/README.md)

### YOLO11n image detection

On S3 the host compiler checks whether every signed INT8 input fits the accumulator for each block of 16 output channels. In YOLO11n it proves this for 47 of the 124 dense 3×3 filter blocks. The firmware skips those range checks. Together the compiler and runtime changes save **1.77 ms per two-core detection**. Recompile the S3 model to use these thresholds. Its pack is still 2,657,344 bytes. Across the 32 dense 3×3 operators, the two-core photo profile now spends 126.22 ms on S3 and 45.60 ms on P4. Halving those times would speed up the whole detector by 1.26× and 1.31×. [Accumulator checks and timings](verification/README.md#dense-filter-certificate) · [RGB and dense strip kernels](verification/README.md#conv-rgb-cursor) · [Standalone profiler](tools/esp-profile)

For applications with a tighter RAM budget, the compiler can tile the first two convolutions and accept the image a band at a time. The following input-plan comparison used Nomi at `8d5bae7`. Streaming saved 225 KiB and added 9.7 ms on S3 or 2.4 ms on P4 in that run.

| Input plan | Arena | S3 | P4 rev3 |
| --- | ---: | ---: | ---: |
| Full, resident image | 700 KiB | 308.6 ms | 98.4 ms |
| Tiled, resident image | 500 KiB | 312.5 ms | 99.3 ms |
| Tiled, forward-only input | **475 KiB** | 318.3 ms | 100.8 ms |

The streamed times include copying input bands from flash. The resident plans receive the image before the timer starts. ESP-DL reports 1,024,000 B of variable tensor storage for this model. [Reproduce the streamed comparison](verification/README.md#int8-stream)

The full-plan model files at `8d5bae7` are 2.66 MB on both targets. With the default release profile, its dual-core verifier apps are 232,928 B on S3 and 241,744 B on P4, including ESP-IDF and the comparison code. Weights live in a separate partition. [Linked app sizes, pack hashes and timings](verification/conv_filter_results.json)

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
| MobileNetV2, INT8 | S3 and P4 rev3, 224×224, one or two cores | [ESP-DL, all 1,000 classifier outputs](verification/README.md#mobilenetv2-benchmark) |
| YOWOv2-Nano, complete FP32 3D backbone | All 16 ShuffleNet blocks on S3 and P4. Streaming a 16-frame 224×224 clip cuts the arena from 28,901,376 to 4,214,784 B | [Trained backbone](verification/README.md#yowo-backbone) · [Overlapping video benchmark](#yowov2-nano-video-inference) |
| YOLO11n-seg, INT8 | 640×640 on S3 and P4 rev3, one or two cores, 4,710,400 B arena | [ESP-DL, all ten raw outputs](verification/README.md#yolo11n-seg) |
| YOLO11n, FP32 | Row-fed 320×320 and 640×640 on both chips. Budgeted 704×704 on S3 | [Ordered FP32, ONNX Runtime and projection timings](verification/README.md#fp32-yolo-projections) |
| TinyStories 15M | S3 and P4, W4 or W8 in mapped flash. Four generated tokens use 122,592 B of internal arena and no PSRAM | Independently quantized llama2.c, all vocabulary logits |
| SmolLM2-135M | S3 and P4, BF16 or W8 weights streamed from SD | PyTorch reference. W8 firmware matches host logits bit for bit on both chips |
| Qwen2.5-0.5B-Instruct | Host BF16 and W4. P4 rev3 emulator, W4 from SD, Japanese chat prompt tokenized on-device | All 12 P4 greedy tokens matched the host and quantized PyTorch. All 1,823,232 P4 logits passed the PyTorch tolerance |
| FastSAM-s | Two clicks at 640×640 return 819,200 PyTorch-matching mask bytes on both chips. S3 took 313.5 guest seconds with 17.20 MB of SD scratch. P4 took 99.0 seconds with resident activations. Each reads the 23.63 MB pack once | [Masks, guest timings and SD placement](models/sam/README.md) |
| EfficientSAM-Ti and S | Both chips ran the Ti encoder at sides 256 and 512 and the S encoder at 256 and 384. P4 also ran the full S model at 512. The S checkpoint reproduces nine PyTorch masks across 129,600 pixels. P4 also ran the Ti 1024-side decoder from a host-computed image embedding | [Mask quality, cache and timings](models/promptsam/README.md) |
| Depth Anything V2 Small | Both chips completed the relative model at its nominal 518×518 network input, plus the indoor (20 m) and outdoor (80 m) checkpoints at smaller grids. A separate 112×140 network run returned 874,800 camera-resolution depths with 1.47 MB of peak Rust heap | [Depth maps, memory and reference errors](models/depth/README.md) |
| ViLT-B/32 VQA | Both chips answer two questions about one photograph, “cats” and “outdoors”. Sharing a weight sweep cuts SD reads from 753.02 to 376.56 MB, with identical bits in all 6,258 answer scores | [Batch timings and answers](models/vilt/README.md) |
| SmolVLM-256M-Instruct | Both chips generate “Cat” and “Coffee” from different 256×256 photographs and the same prompt. A 36,900-byte image embedding can be saved for follow-up questions. Both chips produced identical embeddings | [Generated tokens, peak heap and timings](models/smolvlm/README.md) |
| Whisper tiny.en and multilingual tiny | Both chips transcribed English and Japanese through end of text with the original 30-second encoder context. On 11 seconds of JFK audio, the exact vocabulary search cuts reads from 1.45 GB to 949 MB and preserves all 25 tokens | [Transcripts, storage and elapsed times](models/whisper/README.md) |

The six SD adapters share an optional Rust workspace. Their combined release application is 606,912 bytes on S3 and 602,288 on P4. Select the families to link with `NOMI_MODELS`. The firmware reads weights and inputs from SD and writes the final outputs back to the card. [Build and run on S3 or P4](examples/model-sd/README.md)

The ONNX importer covers the fixed-shape FP32 operators used by the detector. The ESP-DL importer preserves the signed 8-bit and 16-bit tensor types in supported exports. On the P4 emulator, the TinyStories W4 example took 1.71 s on one core and 0.88 s on two for a five-token prompt, four generated tokens and verification of all 128,000 logits. For SD-backed models, reading the weights for each token can dominate latency. [Model recipes, accuracy and storage requirements](docs/guide.ja.md) · [Reference results](verification/kernel_results.json)

SmolLM2-135M W8 reads 143.0 MB of weights per generated token. On a 32 MiB P4 emulator, keeping 16 MiB of the checkpoint in PSRAM reduced the file reads to 126.2 MB and the median time after the first token from **16.29 s to 14.85 s**. On an 8 MiB S3 emulator, a 4 MiB cache reduced that time from **33.64 s to 32.96 s**. The SD example defaults to zero cache and reports time spent reading, yielding and running the rest of each step. [Per-token measurements and reproduction](verification/README.md#llm-sd-profile)

On the P4 emulator, Qwen2.5-0.5B-Instruct W4 answered “日本の首都はどこですか？” with “日本の首都は、東京です。” With 16 MiB of resident weights, sharing each unpacked weight block across four prompt tokens reduced time to the first token from **302.16 s to 228.36 s**. On three Japanese questions, time to the first end-of-sequence token fell by **10.7–14.7%**, with the same generated IDs as greedy PyTorch. Decode after the first token still takes 36.58 s per token at the median, including 25.40 s reading weights from SD. Enable `CONFIG_NOMI_STREAM_RESPONSE` to print the answer over UART as tokens arrive and stop at EOS. [Per-question timings and memory use](verification/README.md#qwen-qa)

The host CLI also supports speculative decoding with `--prompt-lookup 3`. On the same Qwen pack, reusing phrases from the token history reduced model bytes read after the first token by **18.1%** on the capital question and **28.9%** on the color question. The arithmetic question accepted none of its nine candidates and took **24.4% longer** to decode on the host. All three greedy answers matched through EOS. [Host measurements and reproduction](verification/README.md#llm-prompt-lookup)
