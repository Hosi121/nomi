# Nomi

Nomi runs neural networks on ESP32-S3 and ESP32-P4. Its Rust host compiler packs weights, operations and tensor addresses into one file. The `no_std` runtime maps it from flash and uses a caller-owned arena. Dedicated model adapters also stream weights from SD. C and C++ callers can use the ESP-IDF component.

## Why Nomi?

- **Size the arena before flashing.** INT8 YOLO11n 320 needs 700 KiB with a resident input, 500 KiB with tiled convolutions, or 475 KiB when the application supplies image rows on demand. All three plans return the same six detector heads. [Memory plans](verification/int8_stream_results.json)
- **Save copies and share work between cores.** A convolution can consume channel branches directly. Two cores share weights and write separate output regions in one arena. The compiler fit FP32 YOLO11n 704 into 7,953,088 bytes on the 8 MiB S3 emulator. [Memory planner](host/src/arena.rs) · [FP32 kernels and comparisons](verification/fp32_register_tiles.json)
- **Use checkpoints larger than RAM.** SmolVLM's lossless BF16 archive occupies 390.1 MB versus 513.5 MB. EfficientSAM decoded three prompts from one saved 1024-side embedding on P4 with 15.68 MB of model reads. [SD runner](examples/model-sd/README.md)

## Run a detector on your computer

From the repository root, verify all six detector outputs against ESP-DL using Rust, Python 3 and curl.

```sh
cargo build --release --locked -p nomi-host
mkdir -p target/fixtures
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798
curl -fL "$url/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl" -o target/fixtures/s3.espdl
python3 tools/verify_int8.py s3 target/fixtures/s3.espdl target/int8
target/release/nomi-host inspect target/int8/s3.q8
```

On ESP-IDF, add `esp-idf/` to `EXTRA_COMPONENT_DIRS`, map the model partition and allocate the arena size reported by `nomi_i8_info`. [C API](esp-idf/include/nomi.h) · [Example application](examples/esp-idf) · [Japanese guide](docs/guide.ja.md)

## Nomi and ESP-DL on two INT8 models

Median guest inference time in milliseconds for the same quantized photograph, model export and core count. Each configuration ran three times in ESP-EMU 1.4.0 with ESP-IDF 5.5.2 and ESP-DL 3.3.16.

| Model | Target | ESP-DL, 1 core | Nomi, 1 core | ESP-DL, 2 cores | Nomi, 2 cores |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLO11n 320 | S3 | 690.51 | 571.87 | 374.84 | 301.52 |
| YOLO11n 320 | P4 rev3 | 225.72 | 188.66 | 121.00 | 97.34 |
| MobileNetV2 224 | S3 | 275.85 | 236.17 | 143.84 | 134.01 |
| MobileNetV2 224 | P4 rev3 | 95.80 | 87.69 | 50.52 | 46.95 |

All 302,400 detector bytes or 1,000 classifier bytes matched. Timing excludes image preparation and postprocessing. Nomi used resident inputs and flash-mapped weights. ESP-DL used default parameter placement. Across five inputs, Nomi was faster in 19 of 20 two-core pairs. S3 MobileNetV2 on zeros took 150.3 ms versus ESP-DL's 143.8 ms. Physical-board validation, latency and power measurements remain open. [Nomi samples](verification/dense_certificate_results.json) · [ESP-DL samples](verification/mobilenetv2_kernel_results.json)

## Model support

The importer reproduced all output bytes for the 22 S3 and 30 P4 model files in the ESP-DL 3.3.16 catalog on fixed inputs. The fixed-shape FP32 ONNX path covers the tested YOLO operators. YOWOv2-Nano coverage is the 3D backbone only. Default FP32 projections round multiplication and addition separately. Optional 1×1 FMA rounds once and uses its own reference. TinyStories runs W4/W8 from flash and SmolLM2-135M runs BF16/W8 from SD on both chips. Qwen2.5-0.5B supports BF16/W4 on the host, with W4 verified on P4 rev3. [Catalog](verification/espdl_catalog.json) · [Verified workloads](verification/README.md) · [Design](DESIGN.md)

The SD adapters cover [FastSAM](models/sam), [EfficientSAM](models/promptsam), [Depth Anything V2](models/depth), [ViLT](models/vilt), [SmolVLM](models/smolvlm) and [Whisper](models/whisper). On a Japanese Whisper request, encoder and decoder changes reduced S3 time from 373.20 to 288.36 guest seconds with identical tokens.
