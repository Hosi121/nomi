# FastSAM-s on ESP32

A packed FastSAM-s takes a square RGB888 image and one or more independent
foreground points. The Rust runtime computes the image features, three sets of detection and mask
coefficient heads, and 32 mask prototypes. It decodes the 16-bin box
distributions, applies confidence filtering at 0.25 and non-maximum suppression
at IoU 0.7, then returns the highest-confidence mask containing each point.
Ultralytics can return several matching proposals for a positive point. This
one-mask-per-point interface selects the first match in descending confidence.
A point outside all accepted masks returns an empty mask. The FastSAM authors
provide the trained weights and explain the proposal-and-prompt design in
their [project repository](https://github.com/CASIA-IVA-Lab/FastSAM).

The default pack stores the pretrained filters in their original binary16 format wherever their fused FP32 weights can be reconstructed exactly. The converter verifies every fused weight by its FP32 bits, including signed zero. The firmware expands one convolution tile at a time into a 64 KiB buffer and uses Nomi's FP32 convolutions. The runtime releases activation buffers after their last consumer. One pack accepts square inputs from 32 to 640 pixels in steps of 32. The 64×64 example checks that the full network runs within
the board's memory budget. It supplies no dataset-level estimate of segmentation
quality at that resolution.

## Reproduce the bus example

From the repository root, use Python with PyTorch, torchvision, NumPy, OpenCV
and `ultralytics==8.3.175`. The reference ran with PyTorch 2.10.0, NumPy 2.4.2
and OpenCV 4.13.0.

```sh
mkdir -p target/sam-src
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt -o target/sam-src/FastSAM-s.pt
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.175/ultralytics/assets/bus.jpg -o target/sam-src/bus.jpg
python3 models/sam/prepare.py target/sam-src/FastSAM-s.pt target/sam-src/bus.jpg target/sam-run --side 64 --point 12 34
cargo run --release --manifest-path models/runner/Cargo.toml --features sam -- target/sam-run
cmp target/sam-run/reference.bin target/sam-run/output.bin
```

The preparation script verifies the checkpoint SHA-256 before loading. OpenCV
resizes the whole photograph to the selected square using area interpolation.
The point is specified as `x y` in that square. The reference runs the original
PyTorch checkpoint, Ultralytics NMS and Ultralytics prototype mask processing.
The 64×64 photo at point (12, 34) has 256 foreground pixels, all 4,096 bytes
matching the reference on the host. The same image at (32, 22) yields 320
foreground pixels, and (2, 2) yields zero. Pass `--input-only` to regenerate
the input and reference while reusing the same model pack at any supported side length.

| File | Contents |
| --- | --- |
| `model.bin` | 129 operation records and weights. The default checkpoint pack is 23,629,476 bytes. The expanded FP32 pack is 47,125,604 bytes. |
| `input.bin` (one point) | ASCII `SAMRGB01`, three little-endian u32 values (side, x, y), then interleaved RGB888 |
| `input.bin` (multiple points) | ASCII `SAMRGB02`, little-endian u32 side and positive point count, that many little-endian u32 (x, y) pairs, then one RGB888 image |
| `reference.bin` | Independent Python reference mask |
| `output.bin` | One row-major mask per input point in the same order, concatenated without a header. Each pixel is a byte, 0 for background and 1 for foreground |

Only `model.bin` and `input.bin` are needed for inference. For this sample
the reference mask SHA-256 is
`c02db0158b31d85b280e196fc56ba8f7ff3968933e7630bbc3c8cbfaed3491aa`.

## ESP emulator results

ESP-EMU 1.5.0 and ESP-IDF 5.5.2 ran the bus example from a writable FAT SD
image with the expanded FP32 pack (`--storage fp32`). Both extracted masks matched all 4,096 reference bytes. Each run read
47,125,604 model bytes and 12,308 input bytes. The firmware timer covers the
model call, including SD reads and the output write, with file close and SD
unmount following the call. Each time below is a single guest measurement.

| Target | PSRAM | Guest elapsed | Peak Rust heap |
| --- | ---: | ---: | ---: |
| ESP32-S3 | 8 MiB | 20.137123 s | 392,532 bytes |
| ESP32-P4 rev3 | 32 MiB | 8.379528 s | 392,532 bytes |

With the shared ESP-IDF model runner built for each chip, reproduce and compare
the SD card outputs from the repository root.

```sh
for chip in esp32s3 esp32p4; do
  python3 tools/run_model_sd.py sam target/sam-run "$chip" "target/models/build-$chip"
  cmp "target/sam-run/$chip.bin" target/sam-run/reference.bin
done
```

## Reuse the image network for independent prompts

Pass `--point` once for each desired mask. Points are independent requests.
The image network and non-maximum suppression run once. When several points
fall in the same surviving proposal, the runtime renders its full-size mask
once and writes it at each point's output offset. It keeps one full-size mask
buffer regardless of the number of prompts.

On the same 64×64 image, point (12, 34) matched one proposal and point (32, 22)
matched four. The two selected masks had 256 and 320 foreground pixels. Both
emulated chips reproduced all 8,192 concatenated PyTorch bytes, also matching
the concatenated outputs of two independent single-prompt calls.

| Target | (12, 34) alone | (32, 22) alone | Separate total | Both in one call | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESP32-S3 | 20.137123 s | 20.138196 s | 40.275319 s | 20.141754 s | 1.9996× |
| ESP32-P4 rev3 | 8.379528 s | 8.379880 s | 16.759408 s | 8.381174 s | 1.9996× |

Each chip used the same firmware for all three measurements. Sending both
prompts together reduced model reads from 94,251,208 to 47,125,604 bytes and
input reads from 24,616 to 12,320 bytes. Peak live Rust heap grew by 8 bytes
to 392,540 bytes. The output SHA-256 for the combined masks was
`7e35d579f08d5477b8e48a0f0a16b546b6f4118875e67c813d655e15430bb1e8`.

Prepare the legacy single-point inputs and a two-point input for the same
photograph and weights. Each directory can reuse the model prepared above.

```sh
for variant in sam-base-a sam-base-b sam-multi; do
  mkdir -p "target/$variant"
  test -e "target/$variant/model.bin" || ln -s ../sam-run/model.bin "target/$variant/model.bin"
done
prepare_sam() {
  python3 models/sam/prepare.py target/sam-src/FastSAM-s.pt target/sam-src/bus.jpg "$@" --input-only
}
prepare_sam target/sam-base-a --point 12 34
prepare_sam target/sam-base-b --point 32 22
prepare_sam target/sam-multi --point 12 34 --point 32 22
for chip in esp32s3 esp32p4; do
  for variant in sam-base-a sam-base-b sam-multi; do
    python3 tools/run_model_sd.py sam "target/$variant" "$chip" "target/models/build-$chip"
    cmp "target/$variant/$chip.bin" "target/$variant/reference.bin"
  done
  cat "target/sam-base-a/$chip.bin" "target/sam-base-b/$chip.bin" | cmp - "target/sam-multi/$chip.bin"
done
```

The bounded Quint check enumerates every ordered triple of candidate masks over
three point locations and all nine ordered pairs of prompts (4,608 cases).
It compares one pass over the confidence-ordered candidates with two independent
first-match selections after NMS. Run `quint test verification/sam_points.qnt`
from the repository root.

## Exact checkpoint storage and two-core convolution

The exporter checks each convolution against the fused PyTorch implementation. It stores a convolution's original binary16 filters and one FP32 batch-normalization multiplier per output channel when their product exactly reproduces every deployed FP32 weight. It stores filters that already have an exact binary16 representation directly and falls back to FP32 for the remaining cases. The bias stays in FP32. The runtime reads each tile once and dispatches independent output planes to the available cores.

Both chips returned the same 8,192 mask bytes for the two bus prompts in every run below. These are median elapsed guest seconds across three fresh runs of each combination, including SD reads and the output write. Each chip used one profiled firmware for both weight formats and core counts.

| Target | Expanded, 1 core | Expanded, 2 cores | Checkpoint, 1 core | Checkpoint, 2 cores |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 20.142 | 14.693 | 18.406 | 12.957 |
| ESP32-P4 rev3 | 8.382 | 6.356 | 7.196 | 5.170 |

Each inference read the entire pack. The checkpoint format cuts model storage and reads by 49.86%. Peak live Rust heap was 393,052 bytes, up 512 bytes from the expanded format. Use `--storage fp32` when preparing a fixture to reproduce the expanded comparison. [Individual samples, hashes and timings](../../verification/sd_model_performance.json) · [Benchmark command](../../examples/model-sd/README.md)


## Larger inputs

At 320×320 the two prompts on the bus photo select masks of 3,435 and 4,024 pixels. Both emulators reproduced all 204,800 PyTorch output bytes. The P4 resident plan used 8,060,764 bytes of peak live Rust heap and took 38.967 s on two cores. The same plan failed an allocation on the 8 MiB S3. Its prototype head now evaluates the pointwise expansion, pixel shuffle, spatial convolution and final projection in full-width bands. The S3 completed in 107.120 s with a peak of 5,602,140 bytes. Both read the 23,629,476-byte pack once.

For larger activations the runtime can keep live tensors on SD. A full-width band occupies a contiguous region of the scratch file. Each convolution loads its weights once and fetches the input rows needed for its output band. Scratch ranges are reused after the last consumer. The 640×640 plan combines the two RGB stem convolutions and the four-operation prototype chain in row bands. It reads each source row once, keeps five intermediates off SD and tries both chronological and largest-first placement. The planner also replaces a join of both ordered channel halves with the original convolution output. It preserves separately used halves and exported outputs. This eliminates 16 of the original 130 tensor records. The disk plan passes 13 single-consumer channel joins straight to the following convolution. It retains both source tensors through the final input band. The resulting 114 tensor records fit in 17,203,200 bytes of scratch. This equals the maximum volume of simultaneously live tensors for this execution order. The native runner with the S3 placement policy matched all 819,200 reference bytes for points (120, 340) and (320, 220).

To reproduce the larger fixture using the pack and photograph above, run these commands from the repository root.

```sh
mkdir -p target/sam-640
ln -sf ../sam-run/model.bin target/sam-640/model.bin
python3 models/sam/prepare.py target/sam-src/FastSAM-s.pt target/sam-src/bus.jpg target/sam-640 \
  --input-only --side 640 --point 120 340 --point 320 220
cargo run --release --manifest-path models/runner/Cargo.toml --features sam -- --profile-io --psram-mib 8 target/sam-640
cmp target/sam-640/reference.bin target/sam-640/output.bin
cargo run --release --manifest-path models/sam/Cargo.toml --example spill_plan -- \
  target/sam-640/model.bin 640 >target/sam-640/plan.json
python3 tools/verify_arena.py target/sam-640/plan.json
```

The final command checks the actual allocation bounds and live-range overlaps with Quint. For a board run, use the same pack and input and select two cores with `tools/run_model_sd.py --cores 2`.

The scratch planner inserts tensor IDs in descending size and last-use order. The graph permits at most 513 slots including the input. This avoids linking a general sorting network. In matched six-family release builds the change saved 26,608 bytes of application flash on S3 and 28,160 bytes on P4. All 114 lifetime and address records matched the previous planner at input sides 64, 320, 448 and 640. At side 640 the verified peak and scratch extent both equal 17,203,200 bytes. [Firmware sizes and plan hashes](../../verification/sd_planner_size.json)

On the native 8 MiB placement path, the complete 640×640 inference read the original 1,228,832-byte input and the 23,629,476-byte model once in each case. Scratch transfers below come from the file callbacks during the inference.

| 640×640 SD plan | Scratch capacity | Scratch read | Scratch written |
| --- | ---: | ---: | ---: |
| Full intermediate tensors | 35,225,600 B | 367,109,440 B | 281,275,200 B |
| Banded prototype chain | 24,576,000 B | 326,231,360 B | 241,953,600 B |
| Banded camera stem and prototype chain | 22,118,400 B | 307,131,200 B | 223,931,200 B |
| Elide redundant splits and joins | 22,118,400 B | 267,809,600 B | 194,440,000 B |
| Read joined bands directly into the convolution | 17,203,200 B | 215,790,400 B | 142,420,800 B |

For sparse prompts the mask selector evaluates the four neighboring prototype samples needed for the interpolated click. It expands a proposal inside its crop only after a click hits. At 320×320 the bus example with three clicks produced 3,435, 4,024 and zero foreground pixels, matching all 307,200 PyTorch bytes on both chips. The prompt stage fell from 1.293 to 0.187 guest seconds on S3 and from 0.433 to 0.068 on P4. Whole-model times fell from 108.173 to 107.067 s and from 39.307 to 38.942 s respectively. Convolution still accounts for most of each run. [Timings, traffic and output digests](../../verification/sd_spatial_models.json)

At 640×640 the original resident P4 graph with a banded prototype head took 146.695 guest seconds and used 22,190,940 bytes of peak live Rust heap. With the revised spatial kernel and separate pointwise inputs, the release build took 98.969 seconds and peaked at 19,733,852 bytes. Both runs returned all 819,200 PyTorch mask bytes on the same two bus prompts.


## Convolution and SD placement

On the same 320×320 image with three clicks, replacing the four-pixel loop's row mapping with direct slices cut the full two-core S3 run from 105.474 to 79.423 guest seconds and the P4 run from 38.943 to 27.217. Each run produced the same 307,200 mask bytes. The application shrank by 1,488 bytes on S3 and 1,792 bytes on P4. The resident pointwise kernel can also read a pair of input branches without allocating their concatenation. The S3 firmware uses aligned FP register loads when the tile permits them. [Controlled kernel and allocator comparisons](../../verification/sd_kernel_performance.json)

At 448×448 the original S3 disk plan took 240.497 seconds; the updated kernels and joined input bands took 159.554 seconds with 5,879,444 bytes of peak Rust allocations. The resident P4 completed in 72.632 seconds. Both produced identical 401,408-byte masks. At 640×640 the S3 fell from 472.620 seconds with the earlier banded camera and prototype plan to 313.479 seconds with the joined-input disk plan and updated kernels. Peak Rust allocations were 7,107,972 and 7,108,244 bytes respectively. The final plan read 215,790,400 scratch bytes and wrote 142,420,800, matching the host placement counts exactly. All 819,200 mask bytes matched PyTorch. [Spatial model run records](../../verification/sd_spatial_models.json)
