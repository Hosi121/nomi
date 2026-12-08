# SmolVLM-256M-Instruct

This model takes one RGB image and a question. It runs the pretrained 12-layer SigLIP vision encoder, the 4×4 pixel-shuffle connector and the 30-layer Llama decoder. Greedy generation scores all 49,280 vocabulary entries at each step and stops on the model's end-of-utterance token (49279) or the requested token limit. The firmware decodes the answer to UTF-8.

The archive contains all original weights in BF16. The Rust kernels expand them to FP32 and use FP32 activations and KV caches. The model and tokenizer revision is `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`. [SmolVLM-256M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)

## Run from the repository root

The preparation script uses Python 3.12, PyTorch 2.10.0, Transformers 5.2.0, safetensors, Pillow, NumPy and scikit-image 0.26.0. It downloads and checks the pinned model, packages the tensors, applies the upstream chat template and tokenizer, and runs Hugging Face's FP32 Idefics3 implementation to produce an independent greedy reference. Subsequent fixtures can reuse the same archive and local model directory.

```sh
python3 models/smolvlm/prepare.py target/smolvlm-cat
python3 -c 'from PIL import Image; from skimage.data import coffee; Image.fromarray(coffee()).save("target/coffee.png")'
python3 models/smolvlm/prepare.py target/smolvlm-coffee --model-dir target/smolvlm-cat --image target/coffee.png
cargo run --release --manifest-path models/runner/Cargo.toml --features smolvlm -- smolvlm target/smolvlm-coffee
python3 models/smolvlm/compare.py target/smolvlm-coffee
```

For additional questions or images, pass `--input-only --offline --model-dir target/smolvlm-cat` to create a fixture using the existing model archive and tokenizer. This mode skips host generation and works with the local tokenizer files after the original safetensors file has been removed. Repeating independent Transformers generation requires the upstream safetensors. Running preparation without `--input-only` or `--offline` fetches and verifies them again.

The default input is a 256×256 Chelsea cat photograph and the question “What is shown? Cat, coffee, or a person?” The same question produces “Cat” on the cat photograph and “Coffee” on the coffee photograph. Both responses finish with EOS. At the checkpoint's native 512×512 resolution the coffee photograph also supports an open-ended question.

```sh
python3 models/smolvlm/prepare.py target/smolvlm-caption --model-dir target/smolvlm-cat --image target/coffee.png --side 512 --question 'What is in this picture? Answer briefly.' --limit 22
```

To run a fixture on an emulated ESP after building the model SD firmware, pass its ESP-IDF build directory to the SD runner. Use `esp32s3` for the 8 MiB S3 and `esp32p4` for the 32 MiB P4.

```sh
python3 tools/run_model_sd.py smolvlm target/smolvlm-coffee esp32s3 target/models/build-esp32s3 --cores 2
python3 models/smolvlm/compare.py target/smolvlm-coffee --output target/smolvlm-coffee/esp32s3-2c.bin
```

## Input, output and limits

- The default `NSMOL002` and the earlier `NSMOL001` archives each occupy 513,499,218 bytes. Both start with the eight-byte marker and two little-endian u64 offsets for the text model and tokenizer. The second version stores the vision feedforward down-projection weights in blocks of 256 hidden channels. Both preserve the checkpoint’s BF16 bits. The source safetensors SHA-256 is `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e`.
- `input.bin` starts with `SMINPUT1`, followed by the square image side, prompt token count and generation limit as little-endian u32 values. Little-endian u32 prompt IDs and interleaved RGB8 pixels follow. The host resizes the source to a square using Lanczos. The device normalizes the pixels, computes every image embedding and replaces the contiguous image slots in the prompt. The input supports a single global image and sides from 64 through 512 in steps of 64.
- The decoder selects the largest prefill tile that fits its 7 MiB budget for the reader, KV and activations. The 84-token caption prompt fits in one tile. Its language-model reads fall from 2,102,345,920 bytes at 80 tokens per tile to 1,890,009,280 bytes, with identical generated results. The total prompt length plus the generation limit must fit 112 tokens. The generation limit is 1 to 32. An image occupies `(side / 64)²` prompt slots. The vision encoder processes every 16×16 patch and uses the checkpoint's 32×32 positional embedding grid. With the new archive the encoder expands 256 hidden channels at a time and reduces them into the output in original channel order. Each vision weight serves all image positions on one read. The residual uses RAM when its peak working set fits and SD scratch otherwise.
- `output.bin` starts with `SMGENER1` and two little-endian u32 values giving the number of generated tokens and decoded UTF-8 bytes. Each prediction is a u32 token ID and the best two FP32 logits in descending order. The UTF-8 answer follows, including any leading space. The comparator checks every generated token including any EOS, the exact text, and both logits at each step with an absolute tolerance of 0.0005.

## Model storage

New preparations produce the blocked archive. To convert an existing verified archive, or to make a smaller copy for SD, run the following commands on the host. Set the final file name on the card to `MODEL.BIN`. The image cache and input formats are shared by all layouts.

```sh
python3 models/smolvlm/pack_vision.py old/model.bin blocked.bin
python3 models/smolvlm/compact.py blocked.bin compact.bin
```

The optional compact file occupies **390,058,796 bytes**, saving 123,440,422 bytes (24.0%). A 16 KiB logical page has 128 blocks. Within a block of 64 BF16 values, the encoder keeps every low byte and stores the sign and relative high byte in four bits when their range fits. Wider blocks store all 128 original bytes. The reader loads one page and a window of file offsets on demand. This also preserves the header, tokenizer and all text weights byte for byte.

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| Original rows | 513,499,218 | `14c794a7db4084c3a6215b13e3007d10b395b06953d6bd17ab3aa382682232fc` |
| Hidden-channel blocks | 513,499,218 | `b6d1669668bf32d38090b9e89128afb11a5cccbfcea94a0b131a910bfd1061f0` |
| Compact blocks | 390,058,796 | `5726b88ea7df92a3205eb15b4fcacd4c2c20d1342886a1be76290f0ecb644382` |

## Reuse one photograph for multiple questions

The encode-only job writes the image's projected FP32 connector rows to `OUTPUT.BIN`. Keep this file as `CACHE.BIN` on the SD card. Every subsequent question supplies only prompt IDs and the cached image's identifier. The reader validates the cache before passing its contents to the language decoder. Each question starts a fresh language context.

This example uses a cache generated on the S3 to answer a new question on that same target. The query preparation reads only the tokenizer and cache. It works after the original photograph and source safetensors are removed. To regenerate a Transformers reference, supply the source photograph using `--image` and omit `--input-only`. The host-side SD runner copies the feature file to the private card for each invocation.

```sh
python3 models/smolvlm/prepare.py target/smolvlm-encode --encode-only --model-dir target/smolvlm-cat --image target/coffee.png --offline
python3 tools/run_model_sd.py smolvlm target/smolvlm-encode esp32s3 target/models/build-esp32s3 --cores 2
python3 models/smolvlm/prepare.py target/smolvlm-ask --model-dir target/smolvlm-cat --cache target/smolvlm-encode/esp32s3-2c.bin --question 'What color is the cup?' --input-only --offline
python3 tools/run_model_sd.py smolvlm target/smolvlm-ask esp32s3 target/models/build-esp32s3 --cores 2
python3 models/smolvlm/compare.py target/smolvlm-ask --show --output target/smolvlm-ask/esp32s3-2c.bin
```

To reproduce the exact RGB comparison, prepare a second fixture with the same question, token limit and `--image target/coffee.png`, run it on the same chip and compare the two generated `esp32s3-2c.bin` files with `cmp`. This compares the token IDs and FP32 score bits as well as the text.

The `SMFEAT01` cache identifies the pinned SmolVLM checkpoint and works across these weight layouts. Preparation verifies the complete archive digest. Firmware checks the cache marker, model tag, geometry, RGB identifier and payload checksum. Supplying an image with `--cache` also checks its resized RGB identifier, including in `--input-only` mode.

The encode-only input is `SMIMAGE1`, a little-endian u32 side and interleaved RGB8 pixels. The cache is `SMFEAT01`, the upstream checkpoint SHA-256's first eight bytes and five little-endian u32 values giving the image side, row count, row width, FNV-1a of the RGB and FNV-1a of the payload. The payload stores little-endian FP32 rows in image-token order. A 256×256 image uses 16 rows × 576 channels, or 36,900 bytes including the header. A cached query uses `SMQUERY1` with the same three length fields as a raw question, the RGB identifier as a u32, then prompt IDs. The 39-token example requires 180 bytes, and the 33-token color question requires 156 bytes.

## Reference comparisons

Native cache reuse on the coffee photograph returned byte-identical outputs to the raw RGB mode for the default question (“Coffee”) and “What color is the cup?” (“The cup is red.”). Equality covers every token, both FP32 scores per token and the decoded answer including EOS handling.

The native Rust runner matched Transformers on these photographs. A 128×128 probe returned “Cat” for both photos when asked to choose between a cat and a person. The 256×256 pair uses an identical prompt and gives distinct, correct answers.

| Image and question | Prompt tokens (image slots) | Generated IDs including EOS | Maximum absolute error, top two logits |
| --- | ---: | --- | ---: |
| Cat, 256×256, default question | 39 (16) | 9497, 49279 | 0.00003434 |
| Coffee, 256×256, default question | 39 (16) | 27232, 49279 | 0.00002099 |
| Coffee, 256×256, “What color is the cup?” | 33 (16) | 378, 7118, 314, 2382, 30, 49279 | 0.00003052 |
| Coffee, 512×512, “What is in this picture? Answer briefly.” | 84 (64) | 27232, 281, 253, 2382, 7118, 30, 49279 | 0.00007630 |

The color question decodes to “The cup is red.” The final row decodes to “Coffee in a red cup.” The host reference uses the same resized RGB data for both implementations. These examples measure inference agreement on individual inputs.

## ESP emulator measurements

Per-input hashes, independent reference tokens, target timings, heap peaks and cache comparisons are recorded together. [Checked run receipt](../../verification/smolvlm.json)

The 128×128 Chelsea smoke test asked “Is this a cat or a person? Answer in one word.” Both targets generated token 9497 (“ Cat”) followed by EOS and matched the native Rust output byte for byte. The initial compact archive used the same trained weights and an earlier tokenizer table. The recorded ordinary token and EOS decode identically with both tables. These one-core runs read 725,797,356 model bytes and peaked at 2,418,272 bytes of requested Rust heap. Elapsed guest time was 501.689 s on the 8 MiB ESP32-S3 and 193.672 s on the 32 MiB ESP32-P4 using ESP-EMU 1.5.0.

Both emulators returned “Cat” and “Coffee” for the same 256×256 question on the two photographs. Their generation files matched the native files byte for byte. With vision projections scheduled over two cores and serial language matrices, the coffee run took 825.328 s on S3 and 302.177 s on P4.

The following comparison uses the identical 256×256 cat input, two cores and the same BF16 model bytes. The scheduled language kernel expands complete BF16 row tiles into one read buffer, then dispatches independent rows or prompt positions to the two cores. Both code paths accumulate in the same FP32 order. The peak was 5,618,844 bytes in every row. I/O includes instrumented reads and writes.

| Target | Serial language, guest s | Scheduled language, guest s | Serial I/O, s | Scheduled I/O, s | Elapsed reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESP32-S3 | 825.324 | 700.365 | 122.337 | 122.052 | 15.14% |
| ESP32-P4 | 302.176 | 257.753 | 59.433 | 59.288 | 14.70% |

## 512×512 caption

The 84-token prompt generated “Coffee in a red cup.” followed by EOS. The original, blocked and compact layouts reproduce the same seven IDs, 14 FP32 scores and UTF-8 bytes. The 121-byte result has SHA-256 `9792cca5e4a7d55667222144b916f2105b764116a7494f7574df02887de55721`. The largest difference from Transformers' top two logits was 0.0000763.

The table uses the serial native runner and the same 512×512 RGB input. Peak heap counts live bytes requested by Rust. Model reads include image encoding, generation and token decoding. The ordinary language weights account for 1,890,009,280 bytes of these reads.

| Placement and archive | Peak heap | Model bytes read | Scratch bytes written / read |
| --- | ---: | ---: | ---: |
| 8 MiB, original runtime and rows | 7,192,144 | 2,870,399,781 | 75,497,472 / 75,497,472 |
| 8 MiB, blocked | 7,507,280 | 2,077,031,205 | 75,497,472 / 75,497,472 |
| 8 MiB, compact blocked | 7,524,308 | 1,599,246,688 | 75,497,472 / 75,497,472 |
| 32 MiB, original runtime and rows | 22,134,096 | 2,077,031,205 | 0 / 0 |
| 32 MiB, blocked | 10,653,008 | 2,077,031,205 | 0 / 0 |

At 8 MiB, each block of 256 hidden channels serves all 1,024 image patches on its only weight read. This removes 793,368,576 bytes of model traffic, at a cost of 315,136 bytes of additional peak heap. At 32 MiB, the previous plan already read each weight once. Keeping one hidden-channel block live at a time saves 11,481,088 bytes of heap. The native encoder also reproduced the original feature bytes at every supported image side from 64 to 512. [Archive hashes, memory and target measurements](../../verification/smolvlm_storage.json)

## Repeated questions on the emulators

Each target independently encoded the 256×256 coffee photograph. The S3, P4 and native feature files matched byte for byte across the header and all 9,216 FP32 values. Their SHA-256 is `503a31c2ef3dca4c51c693a81ddb027d5d84c411ebde37f543d967b6d12a9351`. Both target encoders read 185,842,200 model bytes and peaked at 5,618,688 bytes of requested Rust heap. The one-time encode took 436.195 guest seconds on S3 and 157.314 on P4.

Feedforward layers used 270.235 s on S3 and 97.218 s on P4. The three attention input projections used 98.301 s and 35.884 s. The attention calculation itself used 25.421 s and 8.067 s. Cached questions skip these vision operations and read 36,900 bytes from `CACHE.BIN`.

Both chips produced exactly the same token IDs, top-two FP32 score bits and decoded text in the raw and cached modes for both questions. The maximum absolute difference from the independent Transformers scores was 0.00002099 for “Coffee” and 0.00003052 for “The cup is red.” Each cached question used two cores. The P4 answered the object question from its own encoder output. For the color question, it used the S3-generated file. The S3 used its own encoder output for both questions.

| Cached question on the coffee photograph | Generated answer | S3 guest s | P4 guest s | Peak requested heap on either chip |
| --- | --- | ---: | ---: | ---: |
| What is shown? Cat, coffee, or a person? | Coffee + EOS | 182.745 | 91.723 | 3,339,704 B |
| What color is the cup? | The cup is red. + EOS | 314.955 | 193.265 | 3,117,000 B |

For a repeat of the 39-token coffee question, the same S3 firmware took 618.818 s from RGB and 182.745 s from its stored features. The generated files were identical. Reusing the feature file removed 185,842,176 bytes of model reads and 436.073 s of elapsed time (70.47%). Instrumented file I/O accounted for 16.918 s of the saving, and execution outside file I/O for 419.155 s. These repeat-query timings exclude the one-time encode shown above.

The full RGB color question took 914.737 s on S3 and 360.218 s on P4 with the earlier scheduled-language firmware. The matched-firmware timing control above was completed on S3.
