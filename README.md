# Nomi

Nomi is a Rust inference framework for ESP32-S3 and ESP32-P4. Its host compiler lays out tensors before flashing. Both cores share weights and a single arena in the `no_std` runtime.

## Why Nomi?

- INT8 YOLO11n 320 uses 475 KiB of arena when fed image rows, down from 700 KiB with a resident input. All six outputs match ESP-DL. [Memory plans](verification/int8_stream_results.json)
- Nomi also runs FP32 YOLO without quantization and streams larger models such as Whisper and SmolVLM from SD. [Verified models](verification/README.md) · [SD guide](examples/model-sd/README.md)

### Two-core INT8 inference

Median of three ESP-EMU runs on the same photo, in milliseconds. Nomi used resident inputs. All output bytes matched. Hardware latency is unmeasured.

| Model | S3 ESP-DL | S3 Nomi | P4 rev3 ESP-DL | P4 rev3 Nomi |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n 320 | 374.84 | 301.52 | 121.00 | 97.34 |
| MobileNetV2 224 | 143.84 | 134.01 | 50.52 | 46.95 |

Across five inputs Nomi was faster in 19 of 20 pairs. ESP-DL won on S3 MobileNetV2 with all-zero input. [Nomi timings](verification/dense_certificate_results.json) · [ESP-DL timings](verification/mobilenetv2_kernel_results.json)

## Run a detector on your computer

From the repository root, verify the 475 KiB plan against ESP-DL.

```sh
cargo build --release --locked -p nomi-host
url=https://raw.githubusercontent.com/espressif/esp-dl/1fedcc4a67ce1dcedb7132526df2e089d2d6f798
curl -fL "$url/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl" -o target/s3.espdl
python3 tools/verify_int8.py s3 target/s3.espdl target/int8 --stream
```

[ESP-IDF example](examples/esp-idf) · [Design](DESIGN.md) · [日本語ガイド](docs/guide.ja.md)
