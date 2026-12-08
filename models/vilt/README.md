# ViLT visual question answering

The Rust runner takes one RGB image and a WordPiece-encoded question. It runs ViLT-B/32's image patch projection, text embeddings, 12 joint attention layers and VQAv2 answer head on the device. The result includes all 3,129 FP32 answer scores and the text of the best label. The available answers come from the trained classifier vocabulary. [Model card and weights](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa/tree/d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08)

The checkpoint is stored on SD in FP32. For a question the runner reads only the word embedding rows it uses. Each linear projection streams complete output channels in tiles of at most 64 KiB, using Nomi's pointwise convolution kernel over token positions. All tokens contribute keys and values to the last attention layer. Only the first text token needs a final query, residual and feed-forward output for the answer head.

## Reproduce the example

Run from the repository root with PyTorch, Transformers, NumPy and Pillow installed.

```sh
mkdir -p target/models/vilt
curl -fL https://huggingface.co/datasets/huggingface/documentation-images/resolve/88a9d47487e2c66f846e4fb9726346cd4858ab41/coco_sample.png -o target/models/vilt/cats.png
python3 models/vilt/prepare.py target/models/vilt target/models/vilt/cats.png 'What animals are these?'
cargo run --locked --release --manifest-path models/runner/Cargo.toml --features vilt -- target/models/vilt
python3 models/vilt/compare.py target/models/vilt/reference.bin target/models/vilt/output.bin
```

The photograph has SHA-256 `cf6f3c4befa148732c7453e0de5afab00f682427435fead2d88b07a9615cdac2`. The preparation script takes any image path and English question, resizes the image to 192×128 by default and tokenizes the question on the host. Use `--size WIDTH HEIGHT` for a different resolution and `--skip-pack` to reuse the pack for another request. Dimensions must be multiples of 32 with at most 200 patches. Text, including the special tokens, must fit the 40 learned positions.

| File | Encoding |
| --- | --- |
| model.bin | `NOMIVQA1` followed by little-endian FP32 checkpoint tensors, answer offsets and UTF-8 spellings |
| input.bin | `VQAIMAGE`, little-endian u32 width, height and text length, little-endian u32 WordPiece IDs, then row-major RGB888 |
| output.bin | Little-endian u32 answer ID, 3,129 little-endian FP32 scores, then the UTF-8 answer to EOF |

The reference uses Transformers 5.2.0 in evaluation mode with the same normalized pixels and token IDs. At 192×128 the model answers **cats**. At 96×64 the same checkpoint answers **dogs** for this photograph and question. The comparison checks the answer ID and text exactly and every score with `atol=0.001`, `rtol=0.00005`.

On the 192×128 photograph the host and both emulators produced the same 3,129
scores byte-for-byte. The maximum difference from Transformers was 0.00005723.
The single-run guest times were 153.129 s on S3 and 65.693 s on P4 rev3.
Both read 376,507,640 model bytes and reached 1,047,580 B of live Rust heap.
The complete reusable pack, including all word embeddings, is 470,388,314 B.
