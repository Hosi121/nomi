# EfficientSAM-Ti

Predict three candidate masks and three learned mask-quality scores for each query
on a photograph. The Rust runtime executes the 12-block ViT, the Fourier prompt
encoder, and both layers of the two-way mask decoder. It keeps the image embedding
across queries and can persist it for clicks supplied after the image was encoded.
The upstream model is [EfficientSAM-Ti](https://github.com/yformer/EfficientSAM/tree/d525f622e6f640acf5a0fc37c7ca1f243da5bde0).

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
The encoder side is selectable in multiples of 16. Upstream uses 1024. The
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

## Ask a new question after encoding

With the Rust API, call `EncodedImage::encode` with RGB888 and the source geometry.
Construct a `Predictor` with that value and call `predict` each time new points
or a box arrive. The predictor retains the image and its dense positional encoding.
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

For ESP verification, use `python3 tools/run_model_sd.py promptsam DIR CHIP BUILD`.
It extracts the firmware result as `DIR/CHIP.bin`. Use the chip's own extracted
embedding when constructing that chip's later decode request.

## Binary formats

All scalars are little-endian. The model pack holds 40,335,008 bytes. It uses
the trained FP32 parameters, removes the unused class-position row and omits
the discarded first mask's output-only hypernetwork. All four mask tokens
participate in the transformer. Convolution weights stream in tiles of at most
64 KiB. Attention uses four query rows of score scratch at a time.

| Payload | Binary layout in order |
| --- | --- |
| RGB inference | `ESAMRGB1`, four u32 values (width, height, encoder side, query count), interleaved RGB888 pixels, then each query |
| Encode only | `ESAMENC1`, the same geometry with a query count of zero, RGB888 pixels |
| Saved embedding | `ESAMEMB1`, u32 width, height, encoder side, FNV-1a checksum of payload, then 256 planar FP32 channels with (side/16)² positions each |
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
fixture, or change the side to 1024 for native resolution. On ESP32-S3 the
512-side RGB-to-mask call took 417.518902 guest seconds and peaked at 5,877,760
bytes of live Rust allocations. All 43,200 mask pixels across the three
candidates matched the upstream 512-side reference. The maximum absolute score
error was 9.537×10⁻⁷.
