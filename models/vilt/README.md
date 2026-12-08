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

The answers are **cats** and **outdoors**. Both ESP emulators matched the 6,258 single-question logit bits. The revised projection layout took 84.411 s on two S3 cores and 57.166 s on two P4 cores, down from 135.111 and 63.883 s. [Projection comparison](../../verification/vilt_projection.json) · [Batch vs. separate calls](../../verification/vilt_batch.json) · [SD firmware](../../examples/model-sd/README.md)
