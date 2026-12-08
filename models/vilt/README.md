# ViLT visual question answering

ViLT-B/32 scores 3,129 trained VQAv2 answers for each English question about one RGB image. A batch shares SD weight reads while keeping each question's attention separate. The FP32 pack is 470,388,314 B. Images use 32×32 patches (at most 200). Allow up to 40 text IDs per question and 320 joint positions across the batch, counting visual CLS and patches per question.

From the repository root, prepare the pinned photograph at 192×128 and compare all scores and answer strings against Transformers.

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

The answers are **cats** and **outdoors**. All 6,258 FP32 logits matched the single-question runs bit for bit on both emulators. With two cores the release took 84.72 s on S3 and 53.88 s on P4, down from 135.11 and 63.88 s. [Projection comparison](../../verification/vilt_projection.json) · [Batch vs. separate calls](../../verification/vilt_batch.json) · [SD firmware](../../examples/model-sd/README.md)
