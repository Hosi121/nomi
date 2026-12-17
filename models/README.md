# Run an SD model

From the repository root, prepare a checkpoint and input on your computer, then run the Rust adapter and compare its output with the independent reference. Each recipe below uses `target/` for downloads and results. The same files work with the [ESP-IDF SD runner](../examples/model-sd/README.md).

## Depth Anything V2 Small

Use PyTorch, Transformers, safetensors, NumPy, Pillow and scikit-image. The example produces a relative depth for each source pixel. Add `--variant indoor` (20 m) or `--variant outdoor` (80 m) for metric depth. Network dimensions must be multiples of 14, up to 518.

```sh
python3 models/depth/prepare.py --dir target/depth --source-size 512 512 --net-size 518 518
cargo run --release --manifest-path models/runner/Cargo.toml --features depth -- --psram-mib 8 target/depth
python3 models/depth/compare.py target/depth
```

## FastSAM-s

Use PyTorch, torchvision, NumPy, OpenCV and `ultralytics==8.3.175`. Each click returns one mask. Supply resized-image coordinates and a square RGB image from 32 to 640 pixels per side in steps of 32.

```sh
src=target/sam-src
d=target/sam-run
mkdir -p "$src"
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt -o "$src/FastSAM-s.pt"
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.175/ultralytics/assets/bus.jpg -o "$src/bus.jpg"
python3 models/sam/prepare.py "$src/FastSAM-s.pt" "$src/bus.jpg" "$d" --side 640 --point 120 340 --point 320 220
cargo run --release --manifest-path models/runner/Cargo.toml --features sam -- sam "$d"
cmp "$d/reference.bin" "$d/output.bin"
```

For later clicks on the same image, `nomi_sam::Predictor::encode(io, side, rgb_at)`
reads the square RGB888 image from file 1 and retains its prototypes and
post-NMS proposals. Pass new points to `predict` or `predict_many`. Neither call
reads the model. If the points are known together, the single RGB request
above avoids the cost of saving the image.

For reuse after restart, `predictor.pack_masks()` builds a `MaskCache`. It
stores one bit per pixel inside each cropped proposal and omits proposals
that no click could select. Size varies with the scene. Packing needs extra
working memory and may return `Error::Memory`. The original predictor remains
usable. `MaskCache::save` writes file 2 and returns a checksum. Keep the saved
file and checksum with the source image and checkpoint. `MaskCache::load`
reads the saved file through `nomi_model_io::CACHE_FILE`.

Once loaded, `cache.select([x, y])?` returns a borrowed `MaskView` for a hit
and `None` for background. Use `view.crop()` for the origin and dimensions
in pixels. Iterate over `view.rows()` for packed bytes, leftmost pixel in
bit 0, or test another pixel with `view.contains([x, y])`. An overlay can
read the crop directly. For a dense byte mask, pass a reusable
`side * side` buffer to `cache.predict_into([x, y], &mut buffer)?`.
Both paths work without heap allocations or file I/O.

To test the SD workflow with the same two points, run the following after
the RGB example. `verify` compares the complete response for **every possible
point** against PyTorch. The encoder takes no points. To try new coordinates,
repeat the `decode` and replay commands. The final `cmp` applies to the original
pair of points.

```sh
enc="$d/encode"
replay="$d/replay"
mkdir -p "$enc" "$replay"
cp "$d/model.bin" "$enc/"
cp "$d/model.bin" "$replay/"
python3 models/sam/cache.py encode "$d/input.bin" "$enc/input.bin"
cargo run --release --manifest-path models/runner/Cargo.toml --features sam -- sam "$enc"
cp "$enc/output.bin" "$replay/cache.bin"
python3 models/sam/cache.py verify "$replay/cache.bin" "$d/input.bin" "$src/FastSAM-s.pt"
python3 models/sam/cache.py decode "$replay/cache.bin" "$replay/input.bin" --point 120 340 --point 320 220
cargo run --release --manifest-path models/runner/Cargo.toml --features sam -- sam "$replay"
cmp "$d/output.bin" "$replay/output.bin"
```

The SD benchmark expects `model.bin` in every fixture. The mask replay
reads only `input.bin` and `cache.bin`. See the [image reuse comparison](../docs/profile-sd.ja.md#画像の保存にかかる時間と再利用の効果).

## EfficientSAM-Ti and S

Use Git, PyTorch, NumPy and OpenCV. Each point or box query returns three masks and FP32 quality scores. Encoder sides range from 64 to 1024 in steps of 16. Reuse the embedding for the same image and checkpoint with `models/promptsam/cache.py encode` and `decode`.

```sh
src=target/efficient-sam-upstream
d=target/promptsam-run
git clone --filter=blob:none --no-checkout https://github.com/yformer/EfficientSAM.git "$src"
git -C "$src" sparse-checkout set --no-cone '/efficient_sam/' '/weights/efficient_sam_vitt.pt' '/figs/examples/dogs.jpg'
git -C "$src" checkout d525f622e6f640acf5a0fc37c7ca1f243da5bde0
python3 models/promptsam/prepare.py "$src" "$src/weights/efficient_sam_vitt.pt" "$src/figs/examples/dogs.jpg" "$d"
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$d"
python3 models/promptsam/verify.py "$d/input.bin" "$d/reference.bin" "$d/output.bin"
```

If you have all prompts at once, use `Predictor::predict_many` or the default
`cache.py decode` to share work within each batch. For interactive use, call
`Predictor::reserve_reuse(bytes)` once and then call `predict` for each click.
The predictor keeps three image projections if they fit and uses the remaining
budget for decoder weights. The first prediction fills the cache. Keep the
checkpoint unchanged and allow room for the usual working set in addition to
the returned allocation size. Reuse defaults to zero. Pass zero to release it.

Replay the three example queries one at a time with and without 4 MiB of extra
RAM. Each response is written before the following query is read. Both runs
must match the original, batched output.

```sh
enc="$d/encode"
mkdir -p "$enc"
cp "$d/model.bin" "$enc/"
python3 models/promptsam/cache.py encode "$d/input.bin" "$enc/input.bin"
cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$enc"
queries='[[[78,50,1],[82,59,1]],[[92,57,1],[78,52,0]],[[85,35,2],[115,86,3]]]'
for bytes in 0 4194304; do
  run="$d/clicks-$bytes"
  mkdir -p "$run"
  cp "$d/model.bin" "$run/"
  python3 models/promptsam/cache.py decode "$enc/output.bin" "$queries" "$run/input.bin" \
    --interactive --reuse-bytes "$bytes"
  cargo run --release --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$run"
  cmp "$d/output.bin" "$run/output.bin"
  python3 models/promptsam/verify.py "$run/input.bin" "$d/reference.bin" "$run/output.bin"
done
```

To compare the first response with later ones, follow the [per-query timing guide](../docs/profile-sd.ja.md#同じ画像に続けて指示したときの応答時間).

## Whisper tiny and tiny.en

Use a 16 kHz mono PCM16 clip of up to 30 seconds. Allow 76.2 MB for the weights and 24 MiB for scratch. The examples use JFK and JSUT audio. For your own audio add `--wav FILE`. [JSUT audio terms](https://huggingface.co/datasets/FluidInference/JSUT-basic5000/blob/cd13cc9c9fe70d8d4f62ffe6fbbb872aef79835c/README_en.txt)

```sh
python3 -m pip install openai-whisper==20250625 scipy
python3 models/whisper/prepare.py target/whisper-en
python3 models/whisper/prepare.py target/whisper-ja --model tiny --language ja
for d in target/whisper-en target/whisper-ja; do
  cargo run --release --manifest-path models/runner/Cargo.toml --features whisper -- "$d"
  cmp "$d/reference.bin" "$d/output.bin"
done
```

## ViLT-B/32

The two questions share one image and one pass over the weights. Compare all 6,258 answer scores against Transformers. The example answers are “cats” and “outdoors”.

```sh
python3 -m pip install torch torchvision transformers==5.2.0 pillow numpy
d=target/vilt-batch
mkdir -p "$d"
url=https://huggingface.co/datasets/huggingface/documentation-images/resolve/88a9d47487e2c66f846e4fb9726346cd4858ab41
curl -fL "$url/coco_sample.png" -o "$d/cats.png"
python3 models/vilt/prepare.py "$d" "$d/cats.png" 'What animals are these?' 'Is this indoors or outdoors?'
cargo run --release --manifest-path models/runner/Cargo.toml --features vilt -- "$d"
python3 models/vilt/compare.py "$d/reference.bin" "$d/output.bin"
```

## SmolVLM-256M

Use PyTorch, Transformers, safetensors, Pillow, NumPy and scikit-image. Pass `--image` and `--question` to change the input. Image sides are 64 to 512 in steps of 64. Prompt and generation together must fit 112 tokens, including the image tokens. Use `--encode-only` and `--cache` for follow-up questions. [Lossless archive converter](smolvlm/compact.py)

```sh
d=target/smolvlm-cat
python3 models/smolvlm/prepare.py "$d"
cargo run --release --manifest-path models/runner/Cargo.toml --features smolvlm -- smolvlm "$d"
python3 models/smolvlm/compare.py "$d"
```
