# Depth Anything V2 Small

The Rust model reads RGB8 pixels, normalizes them with ImageNet statistics, and runs the 12-block DINOv2 encoder and DPT relative-depth head. It reads FP32 weights from external storage in blocks of up to 64 KiB. The four encoder feature maps feed the reassembly, residual fusion, and output stages. Bilinear interpolation inside the head and bicubic interpolation back to the source dimensions run on the device.

The fixture uses the scikit-image astronaut photograph at 63 × 42 pixels, resized to 42 × 28 for inference. The encoder receives six image patches and a class token. This reduced-resolution comparison tests numerical agreement. The original checkpoint uses a nominal 518-pixel resolution. [Checkpoint and model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) · [Photograph](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

Run from the repository root. The reference was generated using Python 3.12, torch 2.10.0, transformers 5.2.0, safetensors 0.7.0, numpy 2.4.2, Pillow 12.1.1, and scikit-image 0.26.0.

```sh
python3 models/depth/prepare.py
cargo run --release --manifest-path models/runner/Cargo.toml --features depth -- target/depth
python3 models/depth/compare.py target/depth
```

The conversion script verifies both upstream file digests and creates the model, input, and reference under `target/depth`. The runner creates the output.

| File | Contents |
| --- | --- |
| `model.bin` | `NDPTH001`, followed by little-endian FP32 parameters in evaluation order. Metric packs use `NDPTH002` and one additional FP32 depth range in meters. The two non-overlapping transposed convolutions use projection weights ordered by output channel and subpixel. |
| `input.bin` | `NDRGB001`, four little-endian u32 values (source width, source height, network width, network height), then interleaved RGB8 source pixels. |
| `reference.bin` | PyTorch depth computed with the original Transformers checkpoint and resized to the source dimensions. |
| `output.bin` | Row-major little-endian float32, one value per source pixel. The relative checkpoint produces relative depth. The indoor and outdoor checkpoints produce meters. |

Use `--image PATH --source-size W H --net-size W H` with the conversion script for a different image. Each network dimension must be a multiple of 14 between 14 and the nominal 518 pixels. The runtime prepares the aligned bilinear coordinates once and keeps only row bands for the last two resizes and convolutions. Large grids can stream attention heads, token-local feed-forward tiles and DPT feature maps through scratch files when the external RAM estimate calls for it. Source dimensions are between 1 and 4,096 pixels each. The RGB input reader caches the two rows needed for bilinear sampling. The final bicubic resize reuses four horizontal rows and writes the result in blocks of up to 16 KiB. Both runtimes use bilinear input resizing with half-pixel coordinates and bicubic output resizing with the same coordinate convention. Reference comparisons use maximum per-pixel tolerance `1e-4 + 1e-4 × abs(reference)`. Pass a separately retrieved output to `compare.py` with `--output FILE`.

To prepare the 70-patch fixture with the same photograph and existing checkpoint, run the following commands. Both fixture directories share one `model.bin`.

```sh
python3 models/depth/prepare.py --dir target/depth-large --model-dir target/depth --source-size 210 147 --net-size 140 98
cargo run --release --manifest-path models/runner/Cargo.toml --features depth -- target/depth-large
python3 models/depth/compare.py target/depth-large
```

## Emulator verification

ESP-EMU v1.5.0 ran both sizes of the photograph through ESP-IDF v5.5.2 firmware. Both emulated chips produced byte-identical results to the native Rust runner at both sizes. The large run read 98,335,948 bytes from the 98,847,436-byte model. The DINOv2 position embedding lookup only reads the rows needed for its patch grid.

| Network | Source / output | Maximum absolute error vs PyTorch | Mean absolute error | Peak Rust heap on both targets | S3 guest time | P4 guest time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 42 × 28 | 63 × 42 | 0.000006795 | 0.000001922 | 355,328 B | 24.798 s | 12.027 s |
| 140 × 98 | 210 × 147 | 0.000024200 | 0.000004103 | 3,717,120 B | 86.798 s | 33.634 s |

S3 used 8 MiB of emulated PSRAM and P4 used 32 MiB. The 140 × 98 run compares 30,870 source-resolution depth pixels. The 98 × 140 and 112 × 112 network shapes also passed the host reference comparison.

For an existing merged build, run `python3 tools/run_model_sd.py depth target/depth esp32s3 target/models/build-esp32s3` and `python3 models/depth/compare.py target/depth --output target/depth/esp32s3.bin`. Substitute `esp32p4` in both commands for the P4 build.

## Larger grids and working memory

The 224×224 network (256 image patches) produced a 336×336 depth map of the astronaut on both emulators. All 112,896 FP32 values match the native output byte for byte. The maximum absolute difference from Transformers was 0.00008762. The two-core runs took 169.085 s on S3 and 61.151 s on P4, with the same peak live Rust heap of 4,864,352 bytes. The two runs each read 100,381,900 bytes of original FP32 weights.

At 518×518 the encoder has 1,369 image patches and a class token. The smaller-memory plan writes four encoder taps to SD as they are produced. It evaluates the DPT decoder in full-width bands, reusing scratch offsets after their last consumer. On the host, both activation plans returned identical bits at all 262,144 source pixels. Maximum absolute error against Transformers was 0.00018144 and mean absolute error was 0.00000150, within the same per-pixel tolerance as the smaller grids. The measured host peak with the 8 MiB placement policy was 7,439,456 bytes. The four scratch files reached 29,881,856 bytes in total. On the 8 MiB S3 emulator the complete 518×518 model took 1,464.619 guest seconds on two cores with 7,439,360 bytes of peak live Rust allocations. The 32 MiB P4 completed in 465.714 guest seconds using 25,717,520 bytes of peak live Rust allocations. Its resident plan read 105,155,788 model bytes, compared with 275,356,876 on the S3 streaming plan. Both full 512×512 depth maps matched native Rust byte for byte. [Run records and Transformers comparison](../../verification/sd_spatial_models.json)

```sh
python3 models/depth/prepare.py --dir target/depth-518 --model-dir target/depth --source-size 512 512 --net-size 518 518
cargo run --release --manifest-path models/runner/Cargo.toml --features depth -- --psram-mib 8 target/depth-518
python3 models/depth/compare.py target/depth-518
```

## Metric depth

Select `--variant indoor` for the model trained for indoor scenes with a 20 m depth range, or `--variant outdoor` for the model trained for outdoor scenes with an 80 m depth range. Each pack stores 98,847,440 bytes of original FP32 parameters and metadata. The metric head applies its learned prediction, sigmoid and meter scale before the common output resize. [Indoor checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f) · [Outdoor checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf/tree/fd2c22027eaf20374204f14099b8341e1925ad39)

| Checkpoint and photograph | Network → source (width × height) | Max absolute difference vs Transformers | S3 / P4 guest seconds, 2 cores |
| --- | --- | ---: | ---: |
| Indoor, coffee cup | 140×98 → 300×200 | 0.00003970 m | 48.379 / 22.302 |
| Outdoor, bus | 98×140 → 324×432 | 0.00013161 m | 48.729 / 22.264 |

Both targets matched the native implementation exactly at every source pixel. The error column compares two implementations of each pretrained checkpoint. To reproduce the first row, run the following commands from the repository root.

```sh
python3 -c 'from skimage import data; from PIL import Image; Image.fromarray(data.coffee()).save("target/coffee.png")'
python3 models/depth/prepare.py --variant indoor --image target/coffee.png --source-size 300 200 --net-size 140 98
cargo run --release --manifest-path models/runner/Cargo.toml --features depth -- target/depth-indoor
python3 models/depth/compare.py target/depth-indoor
```

## Camera-sized RGB input

The relative checkpoint ran on the original 810×1080 bus photograph with a 112×140 network input. All 874,800 depth values matched the host exactly on both chips. Maximum absolute difference from Transformers was 0.00000763. Reading only sampled RGB rows reduced input traffic from 2,624,424 to 680,424 bytes and peak live Rust heap from 2,812,560 to 1,471,648 bytes. The baseline used the same network with its original source-size guard lifted.

| Two-core guest measurement | S3 before → after | P4 before → after |
| --- | ---: | ---: |
| Bicubic interpolation and output write | 20.533 → 0.518 s | 0.828 → 0.267 s |
| Complete inference including SD I/O | 84.019 → 56.612 s | 26.222 → 25.521 s |

The S3 end-to-end comparison also includes the model-file read change in the SD runner. The core count, image, model and outputs are identical. [Individual phase timings, byte counts and hashes](../../verification/sd_spatial_models.json) · [Row-cache bounds in Quint](../../verification/resize_rows.qnt)
