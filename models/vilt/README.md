# ViLT visual question answering

The Rust runner takes one RGB image and one or more WordPiece-encoded questions. It runs ViLT-B/32's image patch projection, text embeddings, 12 joint attention layers and VQAv2 answer head on the device. For each question the result includes all 3,129 FP32 answer scores and the text of the best label. The available answers come from the trained classifier vocabulary. [Model card and weights](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa/tree/d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08)

The checkpoint is stored on SD in FP32. For a question the runner reads only the word embedding rows it uses. Each linear projection streams complete output channels in tiles of at most 64 KiB, using Nomi's pointwise convolution kernel over token positions. All tokens contribute keys and values to the last attention layer. Only the first text token of each question needs a final query, residual and feed-forward output for its answer head.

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
| Batched input.bin | `VQABAT01`, little-endian u32 width, height and question count, then each question as a u32 token count plus u32 WordPiece IDs, followed by one row-major RGB888 image |
| Single output.bin | Little-endian u32 answer ID, 3,129 little-endian FP32 scores, then the UTF-8 answer to EOF |
| Batched output.bin | `VQAOUT01`, little-endian u32 answer count, then for each answer a u32 byte length and a complete single-answer record |

The reference uses Transformers 5.2.0 in evaluation mode with the same normalized pixels and token IDs. At 192×128 the model answers **cats**. At 96×64 the same checkpoint answers **dogs** for this photograph and question. The comparison checks the answer ID and text exactly and every score with `atol=0.001`, `rtol=0.00005`.

On the 192×128 photograph the host and both emulators produced the same 3,129
scores byte-for-byte. The maximum difference from Transformers was 0.00005723.
The original single-question firmware recorded 153.129 s on S3 and 65.693 s on P4 rev3.
Both read 376,507,640 model bytes and reached 1,047,580 B of live Rust heap.
The complete reusable pack, including all word embeddings, is 470,388,314 B.

## Several questions about one photograph

Supply all questions for the photograph in one request, each as a separate
quoted argument. ViLT jointly contextualizes the image and text, so visual
tokens become question-specific after the first attention layer. From the repository root,
the following reproduces the two-question fixture from the same photograph
and pinned model used above.

```sh
mkdir -p target/vilt-batch/both
test -e target/vilt-batch/both/model.bin || ln -s ../../models/vilt/model.bin target/vilt-batch/both/model.bin
python3 models/vilt/prepare.py target/vilt-batch/both target/models/vilt/cats.png \
  'What animals are these?' 'Is this indoors or outdoors?' --skip-pack
cargo run --release --locked --manifest-path models/runner/Cargo.toml --features vilt -- target/vilt-batch/both
python3 models/vilt/compare.py target/vilt-batch/both/{reference,output}.bin
```

The two questions have 7 and 8 WordPiece IDs. Each gets a visual CLS token
and the same 24 projected image patches. Linear projections and the
feed-forward layers process all 65 positions together, reading each weight
tile once. Attention gathers one question and one attention head at a time.
Each softmax sees exactly the keys for that question. The final transformer
layer computes one text CLS query and one classifier output per question.

The sum of the joint sequence lengths must fit 320 positions. A joint length
is the number of text IDs plus one visual CLS plus the number of image patches.
The original limits of 40 text IDs and 200 patches apply individually. A
ten-question host case used all 320 positions and 5,975,120 bytes of peak
Rust allocation, and returned all ten complete single-answer records
byte-for-byte. A 321-position request returned a shape error.

The host returns **cats** and **outdoors**, matching the independently run
Transformers questions. Compared to PyTorch, the largest absolute logit errors
were 0.00005723 and 0.00005531 respectively. The Rust batched output matched
all 6,258 logits from its two single-question runs bit-for-bit. Separate host
checks covered reversed question order, repeated questions, a one-question
framed batch and a batch with text lengths 2, 40 and 7. The bus, red and
blue image fixtures also reproduced their original single-answer files.

A host trace counted every model read. Each separate invocation and the
combined invocation read the same contiguous 340,217,856 bytes of transformer
weights in 5,508 sequential reads. The combined run read 376,556,808 model
bytes overall and saved 376,464,620 bytes over the two separate calls.

Both ESP-EMU targets returned the same 25,072-byte batch. On each chip it
matched the two individually computed device results byte-for-byte, including
all logits, both labels and both answer strings. Each row uses the same
two-core firmware for one run of each fixture. Guest time covers model I/O
and inference. [Firmware and UART checksums, phase timings and reference scores](../../verification/vilt_batch.json)

| ESP-EMU target | First question | Second question | Two calls | Batched call | Speedup | Batched peak Rust heap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESP32-S3, 8 MiB | 113.132 s | 115.666 s | 228.798 s | 160.890 s | 1.422× | 1,274,888 B |
| ESP32-P4 rev3, 32 MiB | 51.234 s | 52.153 s | 103.387 s | 67.588 s | 1.530× | 1,274,888 B |

Model-file reads accounted for 62.007 s in the S3 batch and 32.974 s in
the P4 batch, saving 61.988 s and 32.956 s respectively versus both separate
calls. The individual questions used 1,013,792 B and 1,019,940 B of peak
Rust heap on each target.

### Projection layout for both cores

On ESP32-S3 each CHW plane can pad the end of the whole batch to an eight-position boundary. The two questions still have 32 and 33 real tokens, and neither sees padding or the other question in attention. ESP32-P4 streams groups of four projection rows per worker so that the 3,072-channel feed-forward projection can use the register kernel with both cores.

| ESP-EMU target | Two questions with earlier projection layout | Updated layout |
| --- | ---: | ---: |
| ESP32-S3 | 135.111 s | 84.411 s |
| ESP32-P4 | 63.883 s | 57.166 s |

These single two-core runs used the same model file, inputs and output reference. The earlier layout already used the updated general projection kernels at 48 positions. The updated P4 layout also enables the register kernel at 24 positions. All 6,258 logit bit patterns, labels and answer strings matched. Native checks forcing the eight-position stride included reversed and repeated questions, both single inputs and the maximum ten-question batch. Releasing the consumed attention projection before the feed-forward layer brought the maximum batch back to 5,975,120 bytes of native peak heap. [Request hashes, timing and allocation records](../../verification/vilt_projection.json)

To reproduce the device comparison, prepare `one` and `two` directories by
running the same command with each question individually. Link the same
`model.bin` into each directory. With the two firmware builds available,
run the following from the repository root.

```sh
for chip in esp32s3 esp32p4; do
  for fixture in one two both; do
    python3 tools/run_model_sd.py vilt "target/vilt-batch/$fixture" "$chip" \
      "target/models/vilt-batch-$chip" --cores 2
  done
done
```

A bounded Quint check covers image/text span ownership, per-head gather indices
and in-place final CLS compaction for 336 small shapes at each of the compact and eight-position strides. Run it with
`quint test verification/vilt_batch.qnt --backend typescript`.
