# SmolVLM-256M-Instruct

This adapter takes one image and a question, then generates a greedy UTF-8 answer. The SigLIP encoder, pixel-shuffle connector and Llama decoder use the original BF16 weights with FP32 arithmetic. Image sides are 64 to 512 in steps of 64. Prompt length plus generation limit must fit 112 tokens, including `(side/64)²` image tokens. The generation limit is 1 to 32.

Run the default 256×256 cat fixture from the repository root with PyTorch, Transformers, safetensors, Pillow, NumPy and scikit-image. Preparation downloads the pinned checkpoint and tokenizer and generates the independent Transformers reference.

```sh
d=target/smolvlm-cat
python3 models/smolvlm/prepare.py "$d"
cargo run --release --manifest-path models/runner/Cargo.toml --features smolvlm -- smolvlm "$d"
python3 models/smolvlm/compare.py "$d"
```

Use `--image` and `--question` for another example. `--encode-only` saves features for subsequent questions with `--cache`. The ordinary pack is 513.5 MB. `python3 models/smolvlm/compact.py "$d/model.bin" compact.bin` produces a lossless 390.1 MB archive. At side 512, blocking the vision projections saved 793.4 MB of model reads on the native 8 MiB caption test.

Both emulators answered “Cat” and “Coffee” on distinct photographs. Given cached coffee features, the two-core S3 returned “The cup is red.” in 246.22 guest seconds using 3.12 MB peak Rust heap. All six tokens matched Transformers, with maximum top-two logit error 0.000031. [Run from SD](../../examples/model-sd/README.md) · [Reference comparisons](../../verification/smolvlm.json) · [Storage and timing](../../verification/smolvlm_storage.json)
