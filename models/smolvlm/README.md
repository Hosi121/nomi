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

On two ESP-EMU cores the 256-side encoder fell from 429.56 to 224.83 s on S3 and from 157.31 to 111.06 s on P4. Both wrote the same 36,900 feature bytes with 2.79 MB peak Rust heap. With cached coffee features, the raw BF16 decoder returned “The cup is red.” in 246.22 s on S3 and 166.28 s on P4, down from 315.10 and 193.27 s. The compact archive took 259.50 and 152.73 s on the same query. All six tokens matched Transformers. With cached 512-side features, both returned “Coffee in a red cup.” using 7.17 MB peak Rust heap (391.72 s on S3, 203.49 s on P4). The S3 also produced the same caption directly from 512×512 RGB in 1,409.61 s with 7.50 MB peak Rust heap. [Run from SD](../../examples/model-sd/README.md) · [Reference](../../verification/smolvlm.json) · [Storage and timing](../../verification/smolvlm_storage.json)
