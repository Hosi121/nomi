# EfficientSAM-Ti and EfficientSAM-S

Predict three candidate masks and three learned mask-quality scores for each query
on a photograph. The Rust runtime executes the 12-block ViT, the Fourier prompt
encoder, and both layers of the two-way mask decoder. It keeps the image embedding
across queries and can persist it for clicks supplied after the image was encoded.
Both checkpoints come from [EfficientSAM](https://github.com/yformer/EfficientSAM/tree/d525f622e6f640acf5a0fc37c7ca1f243da5bde0).

## Run the two-dogs example

The packer uses PyTorch, NumPy and OpenCV. From the repository root, obtain the
pinned upstream Python sources, the two-dogs example and its 41 MB checkpoint.

```sh
src=target/efficient-sam-upstream
git clone --filter=blob:none --no-checkout https://github.com/yformer/EfficientSAM.git "$src"
git -C "$src" sparse-checkout set --no-cone '/efficient_sam/' '/weights/efficient_sam_vitt.pt' '/figs/examples/dogs.jpg'
git -C "$src" checkout d525f622e6f640acf5a0fc37c7ca1f243da5bde0
python3 models/promptsam/prepare.py "$src" "$src/weights/efficient_sam_vitt.pt" \
  "$src/figs/examples/dogs.jpg" target/promptsam-run
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- target/promptsam-run
python3 models/promptsam/verify.py target/promptsam-run/{input,reference,output}.bin
```

The example transports a 160×90 RGB888 photograph. The runtime bilinearly resizes
it to a 256×256 encoder input, normalizes it with the checkpoint's ImageNet mean
and standard deviation, and bicubically interpolates the trained positional table.
The runtime accepts encoder sides from 64 through 1024 in multiples of 16
and source images of up to 1,048,576 pixels. Upstream uses 1024. The
reference runs the upstream checkpoint at the same chosen side, including
upstream bicubic interpolation of all three logits back to the original 160×90.
Smaller sides change predictions. The comparison measures implementation parity
at a given side.

Queries may each contain one to six entries of the form `[x, y, label]` in original
image coordinates. Label 1 is a foreground point. Label 0 uses only the Fourier
position encoding, following upstream. Labels 2 and 3 are the top-left and
bottom-right box corners. The runtime produces the trained padding embedding for
unused entries. The example includes two positive points on the pale dog, a point
on the dark dog with label 0 on the pale dog, and a box on the dark dog. Supply
`--queries` with a JSON array to change them. The highest score selects the
preferred mask. All candidates are returned.

## Use the Small checkpoint

EfficientSAM-S has 384 channels and six attention heads in its image encoder. Ti uses 192 channels and three heads. The checkpoints each supply their own decoder weights. Both use the same prompt interface. The predictor checks the saved embedding's backbone before decoding.

To run the Small checkpoint with the same photograph and queries, extend the sparse checkout above and use a separate output directory.

```sh
git -C "$src" sparse-checkout add --no-cone '/weights/efficient_sam_vits.pt.zip'
unzip -p "$src/weights/efficient_sam_vits.pt.zip" 'efficient_sam_vits.pt' > target/efficient_sam_vits.pt
python3 models/promptsam/prepare.py "$src" target/efficient_sam_vits.pt \
  "$src/figs/examples/dogs.jpg" target/promptsam-small-256
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- target/promptsam-small-256
python3 models/promptsam/verify.py target/promptsam-small-256/{input,reference,output}.bin
```

At encoder side 256, both emulators returned all nine masks and scores byte for byte as computed by native Rust. All 129,600 mask decisions agreed with upstream PyTorch. The maximum absolute score error was 0.00000209. With two cores, the first S3 and P4 implementations used 83.069 and 47.920 guest seconds, with 2,862,784 bytes of peak Rust heap. The release measured in that encoder comparison used 83.144 and 47.934 seconds. Peak heap fell to 2,474,212 bytes on S3 and 2,474,176 on P4. At side 512 the P4 completed the full RGB request in 196.171 guest seconds using 11,120,320 bytes of peak live Rust allocations with the original resident implementation. The S3 completed the same full 512-side request using the head-by-head and token-strip plan in 597.154 guest seconds with 5,921,472 bytes of peak live Rust allocations. Both outputs matched native Rust and all nine PyTorch masks, with maximum score error 0.00000075. These comparisons use upstream inference at the same resolution. [Small checkpoint, input and device measurements](../../verification/promptsam_small.json)

At encoder side 384, both emulators completed the full RGB-to-mask request using 5,423,296 bytes of peak Rust heap. S3 took 279.724 guest seconds and P4 took 101.405. All nine masks matched the same-resolution PyTorch reference, with maximum score error 0.00000126. At side 256 with a 2 MiB placement budget, the head and token strips reduced peak Rust heap to 1,571,520 bytes on both emulators. These low-memory runs read 193,186,000 model bytes.

The Small encoder can process Q/K/V one head at a time. It reads each head's original matrix rows once and stores its result directly in that head's output channels. When a full feed-forward expansion exceeds the planner's budget, it divides independent image tokens into strips. Each strip rereads the same two feed-forward matrices. In both modes the normalized-input allocation also holds the contraction output.

At encoder side 512 on the native host, the 8 MiB placement reduced measured peak live allocations from 11,120,320 to 5,896,896 bytes. Model traffic increased from 136,433,872 to 193,186,000 bytes on this three-query input. Both outputs matched at every byte. The 32 MiB plan kept the model traffic at 136,433,872 bytes and used 9,552,064 peak bytes after reuse. The Rust comparison covers an uneven last token strip and checks the weight cursor after both operations. The bounded Quint check verifies ownership of output channels and token positions. [Placement checks](../../verification/prompt_tiles.qnt)

To measure both native allocation peaks and file traffic, export the same 512-side fixture into `target/promptsam-small-512` using `prepare.py --side 512`. With the model and input in place, compare the two runs below.

```sh
for ram in 8 32; do
  cargo run --release --locked --manifest-path models/runner/Cargo.toml \
    --features promptsam,heap-profile -- --profile-io --psram-mib "$ram" target/promptsam-small-512
  python3 models/promptsam/verify.py target/promptsam-small-512/{input,reference,output}.bin
done
```

For later questions, both devices can encode the image at 256, save the Small embedding and use it in a new boot. The saved 262,168 bytes were identical between chips and to the native encoder. At side 512 both emulators also decoded three queries from a host-generated embedding, matching the nine PyTorch masks. The latter measurement covers the decoder and prompt encoder. [Cache producers, hashes, timings and heap](../../verification/promptsam_small.json)

## Ask a new question after encoding

With the Rust API, call `EncodedImage::encode` with RGB888 and the source geometry.
Construct a `Predictor` with that value and call `predict` each time new points
or a box arrive. Call `predict_many` with a slice of independent queries when several
are available together. Each writes the same three-mask record at consecutive offsets.
The predictor retains the image and its dense positional encoding.
An application can call `EncodedImage::save` and later `EncodedImage::load` when
the image and the first process have gone away.

The SD example exposes the same operations as separate requests. In this example
the first invocation receives only the RGB input. The second invocation receives
its saved embedding and a box on the pale dog.

```sh
mkdir -p target/promptsam-encode target/promptsam-click
for job in promptsam-encode promptsam-click; do
  test -e "target/$job/model.bin" || ln -s ../promptsam-run/model.bin "target/$job/model.bin"
done
python3 models/promptsam/cache.py encode target/promptsam-run/input.bin target/promptsam-encode/input.bin
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- target/promptsam-encode
python3 models/promptsam/cache.py decode target/promptsam-encode/output.bin \
  '[[[69,27,2],[89,85,3]]]' target/promptsam-click/input.bin
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- target/promptsam-click
```

To reproduce the two-boot device cycle, prepare an independent RGB-to-mask
reference for the new question, then run the example below for each chip.
`build` points to the ESP-IDF directory containing its merged firmware.

```sh
query='[[[69,27,2],[89,85,3]]]'
python3 models/promptsam/prepare.py "$src" "$src/weights/efficient_sam_vitt.pt" \
  "$src/figs/examples/dogs.jpg" target/promptsam-click-full --input-only --queries "$query"
test -e target/promptsam-click-full/model.bin || ln -s ../promptsam-run/model.bin target/promptsam-click-full/model.bin
for chip in esp32s3 esp32p4; do
  build="target/models/build-$chip"
  later="target/promptsam-click-$chip"
  mkdir -p "$later"
  test -e "$later/model.bin" || ln -s ../promptsam-run/model.bin "$later/model.bin"
  python3 tools/run_model_sd.py promptsam target/promptsam-encode "$chip" "$build"
  python3 models/promptsam/cache.py decode "target/promptsam-encode/$chip.bin" "$query" "$later/input.bin"
  python3 tools/run_model_sd.py promptsam "$later" "$chip" "$build"
  python3 tools/run_model_sd.py promptsam target/promptsam-click-full "$chip" "$build"
  cmp "$later/$chip.bin" "target/promptsam-click-full/$chip.bin"
  python3 models/promptsam/verify.py "$later/input.bin" target/promptsam-click-full/reference.bin "$later/$chip.bin"
done
```

The packer verifies the pinned upstream checkpoint SHA-256 before exporting.
The version-one cache checksum covers its feature floats. Its geometry, source
image and producer weights need an application-level association. For a stored
image, index its cache by the SHA-256 of its encode request and the pinned
model pack. The encode request covers the source RGB, width, height and selected
encoder side. Keep the expected key with the image in the application and
compare it on later cache selection. This allows future prompts without reading
the original image again. For file-based verification, record the association
at encoding time and check the saved manifest before decoding.

```sh
printf '%s  %s\n' dc9d94c3c23c672be63c92eb352840cc9e2171c8b5f469339e336592d643a1c3 target/promptsam-run/model.bin | sha256sum -c -
sha256sum target/promptsam-run/model.bin target/promptsam-encode/input.bin \
  target/promptsam-encode/esp32s3.bin > target/promptsam-encode/esp32s3.sha256
sha256sum -c target/promptsam-encode/esp32s3.sha256
```

## Binary formats

All scalars are little-endian. The Ti pack starts with `EFFSAMT1` and holds 40,335,008 bytes. The S pack starts with `EFFSAMS1` and holds 105,093,536 bytes. It uses
the trained FP32 parameters, removes the unused class-position row and omits
the discarded first mask's output-only hypernetwork. All four mask tokens
participate in the transformer. Ordinary convolutions stream tiles of up to
64 KiB. A memory-constrained multi-prompt decoder can stage the projection
weights for one high-resolution cross-attention layer. Attention uses four
query rows of score scratch at a time.

| Payload | Binary layout in order |
| --- | --- |
| RGB inference | `ESAMRGB1`, four u32 values (width, height, encoder side, query count), interleaved RGB888 pixels, then each query |
| Encode only | `ESAMENC1`, the same geometry with a query count of zero, RGB888 pixels |
| Saved embedding | `ESAMEMB1` for Ti or `ESAMEMS1` for S, u32 width, height, encoder side, FNV-1a checksum of payload, then 256 planar FP32 channels with (side/16)² positions each |
| Decode saved embedding | `ESAMDEC1`, u32 query count, complete saved embedding, then each query |
| Query | u32 entry count followed by that many (f32 x, f32 y, i32 label) triples |
| Result per query | Three FP32 IoU predictions, then three masks in model order. Each mask contains ceil(width×height/8) bytes, least-significant bit first, in row-major order, with a foreground bit for logits ≥ 0 |

## Verification

On the 256-side example, the host and the ESP32-S3 and P4 emulators returned
identical output bytes, including scores. Compared with upstream PyTorch, all
nine masks matched at all 129,600 pixel positions. The maximum absolute error
over nine quality scores was 2.921×10⁻⁶. The preferred masks for the three
prompts contained 519, 1,171 and 898 pixels.

For the separate pale-dog box, the host matched all three PyTorch masks at
encoder sides of 256, 512 and the upstream default 1024. At 1024 the largest
score error was 1.371×10⁻⁶. Resolution changes had a measurable effect. Relative
to the preferred 1024-side mask for this box, the preferred masks at 256 and
512 had IoUs of 0.810 and 0.940 respectively. These IoUs compare resolutions
on a single image.

The official checkpoint SHA-256 is
`dff858b19600a46461cbb7de98f796b23a7a888d9f5e34c0b033f7d6eb9e4e6a`.
The exported pack SHA-256 is
`dc9d94c3c23c672be63c92eb352840cc9e2171c8b5f469339e336592d643a1c3`.

With ESP-EMU 1.5.0 and ESP-IDF 5.5.2, each chip ran its three single-query
inputs and its shared three-query input using the same firmware and one core.
The shared outputs were byte-identical to the concatenated single-query outputs.

| Target | Three separate RGB runs | One RGB run with three queries | Speedup |
| --- | ---: | ---: | ---: |
| ESP32-S3, 8 MiB PSRAM | 217.461699 s | 87.488901 s | 2.486× |
| ESP32-P4 rev3, 32 MiB PSRAM | 77.729960 s | 31.922016 s | 2.435× |

In the persisted-cache comparison, each emulator encoded the photo without
any prompts and wrote a 262,168-byte embedding. It rebooted and decoded a new
box from its own saved embedding. A separate RGB run on the same firmware
received this box as its first prompt. Both paths returned bit-identical
scores and all three masks on each chip. The saved feature payloads were
also identical on the two chips and the host.

| Target | Encode photo and save | First query from RGB | New query from saved cache | First / new |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 64.738682 s | 72.573903 s | 7.943903 s | 9.136× |
| ESP32-P4 rev3 | 22.937894 s | 26.251722 s | 3.368640 s | 7.793× |

For the persisted comparison, peak live Rust allocations were 1,485,760 bytes
for encoding and 1,552,384 bytes for the full RGB or cached query. The
new query read 15,680,416 model bytes and 262,208 input bytes, including its
saved embedding. Timings are single guest measurements of the model call
including SD reads and output writes. Physical-board timings and power were
outside this test.

Higher-resolution runs use the same source image and explicit pale-dog box. Pass
`--side 512 --queries '[[[69,27,2],[89,85,3]]]'` to the packer for the 512
fixture, or change the side to 1024 for native resolution. The one-core
512-side RGB-to-mask call took 417.518902 guest seconds on ESP32-S3 and
142.480741 on ESP32-P4, peaking at 5,877,760 bytes of live Rust allocations
on both. All 5,412 output bytes matched the Rust host. All 43,200 mask pixels
across the three candidates matched upstream PyTorch. The maximum absolute
score error was 9.537×10⁻⁷.

At native 1024 resolution the Rust host ran the complete RGB-to-mask model
and also saved the image encoder's 4,194,328-byte feature cache. The two-core
P4 emulator loaded this cache, encoded the box prompt and decoded its three
masks in 15.589703 guest seconds with 23,179,264 bytes of peak Rust allocations.
Its 5,412 output bytes matched the full host run. All 43,200 mask pixels
matched native PyTorch and the largest score error was 1.371×10⁻⁶. A separate
full RGB-to-mask P4 run was stopped after the second global-attention block
under the emulator time budget. End-to-end comparisons on both chips cover
the 256 and 512 sides.

## Two-core attention

The two-core path gives each worker consecutive four-query tiles. Each worker
accumulates scores and values in the single-core FP32 order. After the workers
join, the caller copies their results to the output channels. For the 256-side
encoder the two workers use 16 KiB of attention scratch. One core uses 4 KiB.

The comparison below ran the 256-side pale-dog box twice on each profiled
firmware, with both targets set to two cores and the SD DMA buffer disabled.
Both firmwares split projection and convolution work across the two cores.
The baseline processed attention serially. The second firmware also split
attention query tiles. The table reports guest seconds for the encoder attention phase and the full RGB request.
Both rounds gave the same timings. Every output byte matched the Rust host
and peak live Rust allocations stayed at 1,552,384 bytes.

| Target | Baseline encoder attention | Parallel encoder attention | Baseline full run | Parallel full run |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 13.059283 s | 6.353586 s | 50.743868 s | 43.958866 s |
| ESP32-P4 rev3 | 4.352177 s | 2.016947 s | 18.659858 s | 16.299402 s |

The single-core control kept the same output and 1,552,384-byte peak on both
chips. One baseline/final pair measured 72.533902/72.063901 seconds on S3 and
26.226889/25.852700 seconds on P4.

Run `tools/bench_model_sd.py` with `--cores 2 --rounds 2` for each firmware.
The Rust test `parallel_attention_covers_partial_query_tiles_and_odd_work_groups`
compares all FP32 output bits across real host threads. The bounded index check
covers 444 combinations of heads, queries, channels and keys. Run it with
`quint test verification/attention_queries.qnt --backend typescript`.

The machine-readable run record includes checksums, UART receipts, scopes and upstream comparisons. [EfficientSAM verification](../../verification/promptsam.json)

## Decode several independent prompts in one weight pass

Both `ESAMRGB1` and `ESAMDEC1` accept several queries about one image.
For each group that fits in memory, the decoder reads a learned filter tile
once and applies it to every query. Each two-way attention softmax sees only
that query's tokens. The first token-to-image layer shares the projected
image keys and values, and the first image-to-token layer shares its projected
image queries. After the first image update every query has its own image state.
The eleven sparse prompt and output tokens use complete projection strips.
Padding lanes are discarded before the following attention or normalization.

The layer scheduler reserves memory for the stored image, dense positional
encoding and live decoder tensors. It releases the position-adjusted image
after each projection. For the final 2× upsampling it keeps the 33,280-byte
filter while reading the hypernetworks. Four output channels at a time
contribute to the three mask logits in training order. The decoder rearranges
only the three accumulated planes into image coordinates.

At encoder side 256 the group limit is eight for an 8 MiB S3 and 35 for a
32 MiB P4. At sides of 512 and above the planner also considers retaining the
four projection matrices and biases of one cross-attention layer (526,848
bytes). After the first image update, this lets it project and update one
prompt's dense image tokens at a time. It also retains one 263,168-byte
upsampling projection while replacing each prompt's input. The filters are
released at the end of their respective operations. This path runs when it
allows a larger group to fit. The 512-side group limits are three on S3 and
19 on P4. With a 32 MiB placement budget on the native host, 19 queries at
side 512 took one weight pass and 32,491,416 peak bytes. A twentieth query
started a second pass. P4 can group three prompts at the upstream 1024 side.

Longer requests continue with the remaining queries in order. If a decoder
allocation fails, the predictor retries a smaller group before publishing
its masks. The output scaler caches four horizontal bicubic rows in strips of
up to 256 columns. The horizontal and vertical
sums retain the original order at edges and between strips.

The full-size output fixture uses the original 1072×603 dog photograph,
a 256×256 image encoder and the same three prompts rescaled to the source
coordinates. Use the pinned checkout and checkpoint from the first example
to reproduce the independent reference and compare the native result.

```sh
qs='[[[522.6,335,1],[549.4,395.3,1]],[[616.4,381.9,1],[522.6,348.4,0]],[[569.5,234.5,2],[770.5,576.2,3]]]'
dir=target/promptsam-photo
mkdir -p "$dir"
ln -sf ../promptsam-run/model.bin "$dir/model.bin"
python3 models/promptsam/prepare.py "$src" "$src/weights/efficient_sam_vitt.pt" \
  "$src/figs/examples/dogs.jpg" "$dir" --size 1072 603 --side 256 --queries "$qs" --input-only
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- "$dir"
python3 models/promptsam/verify.py "$dir"/{input,reference,output}.bin
```

A decoder-only request uses the same `qs` with the encode/save/decode procedure
above. The output file contains nine mask planes and nine FP32 quality scores.

To collect a two-core result from either checkout, run the following with an
ESP-IDF 5.5.2 environment. `dir` must contain `model.bin`, `input.bin` and
its verified native `output.bin`. Use an independent build directory for each
checkout and chip. The benchmark checks every extracted output byte.

```sh
chip=esp32s3
build="$PWD/target/promptsam-profile-$chip"
idf.py -C examples/model-sd -B "$build" -D IDF_TARGET="$chip" \
  -D SDKCONFIG="$build/sdkconfig" -D NOMI_MODELS=promptsam \
  -D NOMI_MODEL_IO_PROFILE=ON build merge-bin
python3 tools/bench_model_sd.py promptsam "$dir" "$chip" "$build" --cores 2 --rounds 2
```
