# Run an SD model

Run these commands from the repository root with Rust, Cargo and Python 3.11+. Install the Python packages for the model you choose in a virtual environment. Start with [Depth Anything](#depth-anything-v2-small) for a complete host check, then run the same files in the [ESP-EMU SD example](../examples/model-sd/README.md).

Each request has its own directory under `target/`. Preparation writes `model.bin`, `input.bin` and, for inference, an independent reference. The Rust runner writes `output.bin`. Verify that file before using it as the expected output for [SD profiling](../docs/profile-sd.ja.md). The host option `--psram-mib` selects the memory budget the adapter uses for planning.

To save disk space, the cache examples share one read-only `model.bin` per model through relative symbolic links. Use fresh subdirectories when preparing a different checkpoint. Keep the parent directory in place until the runs finish.

## Depth Anything V2 Small

The example uses the scikit-image astronaut photograph. The adapter reads **512×512 RGB**, resizes it to **518×518** for the network and writes **512×512 relative depth** as little-endian FP32 values. Set both dimensions explicitly. The preparation script defaults to a smaller test image.

```sh
python3 -m pip install torch transformers==5.2.0 safetensors numpy pillow scikit-image
python3 models/depth/prepare.py --dir target/depth --source-size 512 512 --net-size 518 518
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features depth -- --psram-mib 8 target/depth
python3 models/depth/compare.py target/depth
```

Look for `"passed": true`. The check compares all 262,144 pixels with Transformers using `atol=1e-4` and `rtol=1e-4`. Use `--psram-mib 32` for the P4 memory plan. [Run the same request on two emulated cores](../examples/model-sd/README.md#build-and-run)

For your own photo, pass `--image FILE`. Both size options take width then height. Network dimensions must be multiples of 14 up to 518. For metric depth choose `--variant indoor` (20 m) or `--variant outdoor` (80 m) and a separate `--dir` for each checkpoint.

## FastSAM-s

Use PyTorch, torchvision, NumPy, OpenCV and `ultralytics==8.3.175`. Each click returns one mask. Supply resized-image coordinates and a square RGB image from 32 to 640 pixels per side in steps of 32.

```sh
src=target/sam-src
d=target/sam-run
mkdir -p "$src"
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt -o "$src/FastSAM-s.pt"
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.175/ultralytics/assets/bus.jpg -o "$src/bus.jpg"
python3 models/sam/prepare.py "$src/FastSAM-s.pt" "$src/bus.jpg" "$d" --side 640 --point 120 340 --point 320 220
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features sam -- sam "$d"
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
ln -s ../model.bin "$enc/model.bin"
ln -s ../model.bin "$replay/model.bin"
python3 models/sam/cache.py encode "$d/input.bin" "$enc/input.bin"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features sam -- sam "$enc"
cp "$enc/output.bin" "$replay/cache.bin"
python3 models/sam/cache.py verify "$replay/cache.bin" "$d/input.bin" "$src/FastSAM-s.pt"
python3 models/sam/cache.py decode "$replay/cache.bin" "$replay/input.bin" --point 120 340 --point 320 220
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features sam -- sam "$replay"
cmp "$d/output.bin" "$replay/output.bin"
```

The SD benchmark expects `model.bin` in every fixture. The mask replay
reads only `input.bin` and `cache.bin`. See the [image reuse comparison](../docs/profile-sd.ja.md#画像の保存にかかる時間と再利用の効果).

## EfficientSAM-Ti and S

Use Git, PyTorch, NumPy and OpenCV. This example uses EfficientSAM-Ti, a **160×90** view of the dogs photograph and a **256×256** encoder input. The three queries use coordinates in the 160×90 image. Each returns three masks and three FP32 quality scores. Encoder sides range from 64 to 1024 in steps of 16.

### Run all three queries from RGB

```sh
src=target/efficient-sam-upstream
d=target/promptsam-run
git clone --filter=blob:none --no-checkout https://github.com/yformer/EfficientSAM.git "$src"
git -C "$src" sparse-checkout set --no-cone '/efficient_sam/' '/weights/efficient_sam_vitt.pt' '/figs/examples/dogs.jpg'
git -C "$src" checkout d525f622e6f640acf5a0fc37c7ca1f243da5bde0
queries='[[[78,50,1],[82,59,1]],[[92,57,1],[78,52,0]],[[85,35,2],[115,86,3]]]'
python3 models/promptsam/prepare.py "$src" "$src/weights/efficient_sam_vitt.pt" "$src/figs/examples/dogs.jpg" "$d" \
  --size 160 90 --side 256 --queries "$queries"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$d"
python3 models/promptsam/verify.py "$d/input.bin" "$d/reference.bin" "$d/output.bin"
```

### Run a batch from a saved embedding

Continue in the same shell. First encode the image once, then pass the saved embedding and all three queries to `cache.py decode`. It embeds the features in `batch/input.bin`. The [SD benchmark](../docs/profile-sd.ja.md#画像の保存にかかる時間と再利用の効果) for the cached batch times only the request in `batch/`. The encoder runs separately.

```sh
enc="$d/encode"
batch="$d/batch"
mkdir -p "$enc" "$batch"
ln -s ../model.bin "$enc/model.bin"
ln -s ../model.bin "$batch/model.bin"
python3 models/promptsam/cache.py encode "$d/input.bin" "$enc/input.bin"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$enc"
python3 models/promptsam/cache.py decode "$enc/output.bin" "$queries" "$batch/input.bin"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$batch"
cmp "$d/output.bin" "$batch/output.bin"
python3 models/promptsam/verify.py "$batch/input.bin" "$d/reference.bin" "$batch/output.bin"
```

### Answer one query at a time

Replay the three example queries one at a time with and without 4 MiB of extra
RAM. Each response is written before the following query is read. Both runs
must match the original, batched output.

```sh
for bytes in 0 4194304; do
  run="$d/clicks-$bytes"
  mkdir -p "$run"
  ln -s ../model.bin "$run/model.bin"
  python3 models/promptsam/cache.py decode "$enc/output.bin" "$queries" "$run/input.bin" \
    --interactive --reuse-bytes "$bytes"
  cargo run --release --locked --manifest-path models/runner/Cargo.toml --features promptsam -- promptsam "$run"
  cmp "$d/output.bin" "$run/output.bin"
  python3 models/promptsam/verify.py "$run/input.bin" "$d/reference.bin" "$run/output.bin"
done
```

In Rust, use `Predictor::predict_many` when all queries are known. For interactive input, call `Predictor::reserve_reuse(bytes)` once and `predict` for each click. The first prediction caches three image projections if they fit and uses the remaining budget for decoder weights. Keep the checkpoint unchanged and leave room for the working set in addition to the returned allocation size. The default budget is zero. Pass zero to release it. [Compare first and later responses](../docs/profile-sd.ja.md#同じ画像に続けて指示したときの応答時間)

## Whisper tiny and tiny.en

Use a 16 kHz mono PCM16 clip of up to 30 seconds. Allow 76.2 MB for the weights and 24 MiB for scratch. The examples use JFK and JSUT audio. For your own audio add `--wav FILE`. [JSUT audio terms](https://huggingface.co/datasets/FluidInference/JSUT-basic5000/blob/cd13cc9c9fe70d8d4f62ffe6fbbb872aef79835c/README_en.txt)

The Japanese tiny benchmark uses JSUT `BASIC5000_4622` (33,269 samples, 2.0793125 s). The English tiny.en benchmark uses JFK (176,000 samples, 11 s). Both clips use the full 30-second window. The frontend skips Fourier transforms on zero padding and reuses identical convolution results. Positional embeddings make the padded positions distinct, so all 1,500 positions participate in attention.

```sh
python3 -m pip install openai-whisper==20250625 scipy
python3 models/whisper/prepare.py target/whisper-en
python3 models/whisper/prepare.py target/whisper-ja --model tiny --language ja
for d in target/whisper-en target/whisper-ja; do
  cargo run --release --locked --manifest-path models/runner/Cargo.toml --features whisper -- "$d"
  cmp "$d/reference.bin" "$d/output.bin"
done
```

Whisper reserves 8 MiB of the planning budget for live tensors. The frontend streams both convolutions without a temporary file. The encoder shares normalization statistics across head pairs on the 8 MiB plan. When the full workspace fits, it projects all six heads together. Each position still sees the same keys in the same order.

For [decoder profiling](../docs/profile-sd.ja.md#whisper-のデコーダーを同じ音声特徴量で比較する), enable `whisper-replay`. The host command `whisper-encode` saves all 1,500 normalized positions. The `whisper-replay` command loads them and runs the original audio projections and greedy decoder. Compare its output with the PCM reference and use `whisper` to measure end-to-end latency.

In a sparse encoder MLP, an integer upper bound can prove that eight consecutive GELU results are exactly negative zero. Uncertain groups use the ordered FP32 projection. The following projection can skip an input channel when every position in its tile is zero. The [Whisper verifier](../docs/profile-sd.ja.md#whisper-の-ffn-をビット単位で照合する) recomputes both projections and compares every GELU value and residual against the dense path.

The decoder keeps the last layer’s audio keys and values in RAM (4,608,000 bytes). Each of temporary files 3 and 4 holds 18 head planes from the first three layers. Files that fit in PSRAM stay in their original layout (6,912,000 bytes each). With at least 8 MiB left in the plan, the decoder can shrink each SD-backed plane from 384,000 to 336,384 bytes. It preserves all FP32 bits, keeping exceptional high bytes in RAM. A plane stays unpacked if its exception list exceeds 512 entries or cannot be allocated. The worker restores one plane while the caller reads the next. The [verification build](../docs/profile-sd.ja.md#whisper-の-ffn-をビット単位で照合する) rereads every plane and checks it against the original projection.

When memory permits, the decoder caches the first 32 positions of self-attention history across all four layers (393,216 bytes). File 5 holds the remaining history, or the entire history if the prefix allocation fails. The decoder keeps frequently reused weights in their archive representation and streams uncached matrices in tiles. Its optional conversion table takes 128 KiB for `NWHISP05` and 256 KiB for ordinary binary16 weights.

Repeated phrases can supply up to 23 tentative inputs for a single decoder pass. Each input must win the previous greedy prediction before its result can be used. At the first mismatch the decoder emits the actual winner and discards the rest of the batch. A long pass can expand a 48 KiB tile for the ordered FP32 pointwise kernels. The interval formats (`NWHISP04` and `NWHISP05`) can share a vocabulary scan across eight predictions. Smaller free blocks allow four queries per scan or individual scans. The [SD profiler](../docs/profile-sd.ja.md#whisper-の音声長と実時間係数を読む) checks the pass counts against the emitted IDs.

With split embeddings, the classifier scans the high bytes of the vocabulary and fetches low bytes only for candidates that could win. The two-core SD runner can open a second read-only cursor on the same archive so those lookups leave the sequential scan in place. It uses an optional internal DMA buffer of 16 KiB on S3 or 24 KiB on P4, outside the Rust heap. Ordinary reads still work with one core, a single cursor or limited internal RAM. Both paths use the same packed weights, FP32 addition order and token tie-breaking.

Use `--psram-mib 8` or `--psram-mib 32` with `--profile-io` before the directory argument in the host command to compare file traffic. The [SD verifier](../docs/profile-sd.ja.md#一時ファイルを-ram-に置く候補を調べる) also measures time spent on each temporary file in ESP-EMU.

### Repack a Whisper vocabulary

The default `--split-embedding` archive (`NWHISP03`) works as before. To reduce sequential vocabulary reads, convert it once on the host. The following example uses a fresh directory and leaves the source intact.

```sh
src=target/whisper-en
dst=target/whisper-en-intervals
mkdir "$dst"
python3 models/whisper/intervals.py "$src/model.bin" "$dst/model.bin"
cp "$src/input.bin" "$src/reference.bin" "$dst/"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features whisper -- "$dst"
cmp "$dst/reference.bin" "$dst/output.bin"
```

The converter checks every binary16 encoding and every other archive member before writing `NWHISP04`. The embedding must have magnitudes below two. A six-bit code specifies the sign and one of 32 intervals chosen from the weight histogram. The remaining ten bits recover the exact magnitude. Each vocabulary scan reads 288 bytes per token, down from 384, then reads 480 bytes for each candidate that still has a chance to win. The directory and interval boundaries add 138 bytes to the model.

To reduce repeated decoder reads as well, use `--pack-decoder` on the original `NWHISP03` file. The following commands create and recheck an `NWHISP05` archive. Both conversions require NumPy. The destination file must be new.

```sh
src=target/whisper-en
dst=target/whisper-en-packed
mkdir "$dst"
python3 models/whisper/intervals.py "$src/model.bin" "$dst/model.bin" --pack-decoder
python3 models/whisper/intervals.py "$src/model.bin" "$dst/model.bin" --verify
cp "$src/input.bin" "$src/reference.bin" "$dst/"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features whisper -- "$dst"
cmp "$dst/reference.bin" "$dst/output.bin"
```

In the two tiny checkpoints the 8,257,536 weights in the 32 recurring decoder matrices all have magnitude below two. This leaves bit 14 of their binary16 representation clear. Packing the other 15 bits preserves the original values, including signed zeros, and saves 1,032,054 bytes relative to `NWHISP03` after accounting for the interval table. The one-time audio key and value projections retain their original layout. If any selected matrix uses bit 14, conversion stops. Use `--verify` to check either archive format against its source and [paired archive profiling](../docs/profile-sd.ja.md#重みの格納形式を交互に比較する) to measure total latency.

## ViLT-B/32

The two questions share one image and one pass over the weights. Compare all 6,258 answer scores against Transformers. The example answers are “cats” and “outdoors”.

```sh
python3 -m pip install torch torchvision transformers==5.2.0 pillow numpy
d=target/vilt-batch
mkdir -p "$d"
url=https://huggingface.co/datasets/huggingface/documentation-images/resolve/88a9d47487e2c66f846e4fb9726346cd4858ab41
curl -fL "$url/coco_sample.png" -o "$d/cats.png"
python3 models/vilt/prepare.py "$d" "$d/cats.png" 'What animals are these?' 'Is this indoors or outdoors?'
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features vilt -- "$d"
python3 models/vilt/compare.py "$d/reference.bin" "$d/output.bin"
```

## SmolVLM-256M

The default request uses a 256×256 cat photograph. Supply `--image` and `--question` for your own input. Image sides range from 64 to 512 in steps of 64. The prompt, including image tokens, plus the generation limit must fit 112 tokens.

The decoder processes the entire prompt in one pass through the language layers. For requests that allow more than one generated token, it can reuse the last weight rows between tokens. It reserves the first 8 MiB of the planning budget for the model and runtime. It can use up to 24 MiB of the remaining budget to cache language weights as it reads them. If the allocation cannot fit, reads continue from the model file. This weight cache lasts for one request. The separate `cache.bin` stores image features across requests.

Use `--psram-mib 8` on the host or `-D NOMI_MODEL_PLAN_MIB=8` when building the SD example to leave the weight cache off. Use `--psram-mib 32` on the host to exercise the full weight cache. The SD firmware uses detected PSRAM by default.

```sh
python3 -m pip install torch==2.10.0 transformers==5.2.0 safetensors pillow numpy scikit-image==0.26.0
d=target/smolvlm-cat
python3 models/smolvlm/prepare.py "$d"
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features smolvlm -- smolvlm "$d"
python3 models/smolvlm/compare.py "$d"
```

### Compare direct and cached captions

Use the same 512×512 coffee image, question and model for both paths. The direct request reads RGB and produces a caption. The encoder produces reusable features. The cached request reads those features from `cache.bin` and answers the question.

The 512×512 comparison uses the `NSMOL001` weight layout from `463bece`. The script below uses that revision only to prepare the first request and pack the shared model. To test the current `NSMOL002` layout, start with a fresh directory, skip `git show` and run `models/smolvlm/prepare.py` in place of `"$d/prepare-rows.py"`. Both layouts support the [lossless archive converter](smolvlm/compact.py).

```sh
d=target/smolvlm-512
mkdir -p "$d"
python3 - "$d/coffee.png" <<'PY'
import sys
from PIL import Image
from skimage.data import coffee
Image.fromarray(coffee()).save(sys.argv[1])
PY
question='What is in this picture? Answer briefly.'
git show 463bece:models/smolvlm/prepare.py > "$d/prepare-rows.py"
python3 "$d/prepare-rows.py" "$d/rgb" --model-dir "$d" --image "$d/coffee.png" \
  --side 512 --question "$question" --limit 22
python3 models/smolvlm/prepare.py "$d/encode" --model-dir "$d" --image "$d/coffee.png" \
  --side 512 --encode-only
for mode in rgb encode; do
  cargo run --release --locked --manifest-path models/runner/Cargo.toml --features smolvlm -- \
    --psram-mib 8 smolvlm "$d/$mode"
done
python3 models/smolvlm/compare.py "$d/rgb"
```

Keep `encode/output.bin` in place. The preparation script links it to `cached/cache.bin` and checks that the image used for the Transformers reference matches the saved features.

```sh
python3 models/smolvlm/prepare.py "$d/cached" --model-dir "$d" --image "$d/coffee.png" \
  --cache "$d/encode/output.bin" --question "$question" --limit 22
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features smolvlm -- \
  --psram-mib 8 smolvlm "$d/cached"
python3 models/smolvlm/compare.py "$d/cached"
cmp "$d/rgb/output.bin" "$d/cached/output.bin"
```

Each `compare.py` checks the generated token IDs and text against Transformers and allows an absolute error of `5e-4` for the two highest logits per step. The final `cmp` checks that both Rust requests produced identical bytes. For a different question, prepare a new directory with the same `--cache` and image. [Time the three requests separately](../docs/profile-sd.ja.md#smolvlm-の直接入力と保存済み特徴量を測る)
