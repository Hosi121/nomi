# Depth Anything V2 Small

Run a pretrained DINOv2 encoder and DPT head on RGB8 input. Use the default checkpoint for relative depth or `--variant indoor` / `--variant outdoor` for metric depth (20 m / 80 m). The output is a row-major little-endian FP32 value for every source pixel. [Pinned checkpoints, archive layout and preparation](prepare.py)

## Run the astronaut photograph

Run from the repository root with PyTorch, Transformers, safetensors, NumPy, Pillow and scikit-image. The converter verifies the checkpoint and creates the independent reference. The smoke test defaults to 42×28. For the nominal grid and original 512×512 photo, run

```sh
python3 models/depth/prepare.py --dir target/depth-518 --source-size 512 512 --net-size 518 518
cargo run --release --manifest-path models/runner/Cargo.toml --features depth -- --psram-mib 8 target/depth-518
python3 models/depth/compare.py target/depth-518
```

To test another photo, pass `--image FILE --source-size W H --net-size W H`. Network dimensions must be multiples of 14 from 14 to 518. Source dimensions range from 1 to 4,096. To reuse an existing pack, pass `--model-dir DIR`. The device streams FP32 weights and RGB rows and resizes depth to the source dimensions.

## Emulator verification

Use a depth-enabled firmware. For P4, substitute `esp32p4` in both commands. [Firmware build and card layout](../../examples/model-sd/README.md)

```sh
python3 tools/run_model_sd.py depth target/depth-518 esp32s3 target/models/build-esp32s3 --cores 2
python3 models/depth/compare.py target/depth-518 --output target/depth-518/esp32s3-2c.bin
```

ESP-EMU 1.5.0 and ESP-IDF 5.5.2 ran the photograph on two cores with 8 MiB PSRAM on S3 (160 MHz) and 32 MiB on P4 rev3 (400 MHz). Both nominal-grid outputs matched the native runner bit for bit. The maximum difference from Transformers was 0.00018144 across 262,144 values. The per-pixel acceptance bound is `1e-4 + 1e-4 × abs(reference)`. Indoor and outdoor checkpoints were checked at 140×98 and 98×140. [Inputs, target timings and output hashes](../../verification/sd_spatial_models.json)

At the nominal grid the encoder attends to 1,369 patches and one class token. The 8 MiB plan keeps the two feed-forward matrices in 192 KiB segments, with a reread fallback on allocation failure. This reduced host weight traffic from 275,356,876 to 98,847,436 bytes, one full archive. The host peak was 7,449,824 bytes. S3 streams intermediate DPT bands through SD. [Encoder](src/encoder.rs) · [Band schedule](src/spool.rs)
