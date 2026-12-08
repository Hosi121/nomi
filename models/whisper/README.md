# Whisper tiny and tiny.en

This crate runs the trained OpenAI Whisper tiny multilingual and tiny.en checkpoints on single utterances. It accepts 1 through 480,000 signed little-endian PCM16 samples at 16 kHz, mono. The Rust model computes the 80-bin log-mel spectrogram, both convolutions, all four encoder and four decoder blocks, and greedy predictions with the default OpenAI suppress list and no-timestamps prompt. The encoder always processes the standard 3,000 mel frames and 1,500 audio positions. Nomi provides the FP32 convolution, linear projection and attention kernels. Encoder attention spans the entire clip. Decoder self-attention uses keys and values up to the current token.

## Prepare and verify on the host

From the repository root, install the reference package in a Python environment, then run the converter and the shared runner. The converter checks SHA-256 of its downloaded checkpoint and sample. It runs OpenAI's FP32 decoder independently and records the IDs produced by the greedy step, including the predicted end-of-text token.

```sh
python3 -m pip install openai-whisper==20250625
python3 models/whisper/prepare.py target/model-fixtures/whisper
cargo run --release --manifest-path models/runner/Cargo.toml --features whisper -- target/model-fixtures/whisper
cmp target/model-fixtures/whisper/reference.bin target/model-fixtures/whisper/output.bin
```

The default fixture is the 11-second JFK recording distributed with whisper.cpp. It produces 24 text tokens followed by token 50256. The transcript is “And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.” The SHA-256 of the complete reference output is `78f05fd397db50f03d902e9ea5fe27fed8ee6617a0ee1d6a8e4c870bc9730ecf`. [Source recording](https://github.com/ggml-org/whisper.cpp/blob/45acbbae461c975622bdb6093176b6ddabd1b9ff/samples/jfk.wav) · [OpenAI reference implementation](https://github.com/openai/whisper/tree/v20250625)

Use `--wav PATH` for another recording. Reusing the same output directory overwrites its input and reference. Add `--skip-pack` when the directory already contains the matching converted weights.

## Multilingual Japanese example

The multilingual pack records the vocabulary size, EOT, timestamp boundary, initial blank suppression and ordered language/task prompt from OpenAI's tokenizer. The tiny.en archives without the metadata retain the English decoding defaults. Specify a language at pack time. The runtime uses that language for every input on the card.

```sh
d=target/whisper-ja
python3 models/whisper/prepare.py "$d" --model tiny --language ja --task transcribe --split-embedding
cargo run --release --manifest-path models/runner/Cargo.toml --features whisper -- "$d"
cmp "$d/reference.bin" "$d/output.bin"
```

The default Japanese fixture uses JSUT BASIC5000_4622, a 2.079 s human recording of 「経緯を確認する。」. Preparation verifies the source WAV checksum and resamples 48 kHz to 16 kHz using SciPy's polyphase filter. Both implementations receive the same PCM16 bytes. The tiny model renders the opening word as “K” and predicts `Kを確認する`. Its six greedy IDs are `42, 5998, 24293, 22041, 22570, 50257`, including the selected EOT. The complete output's SHA-256 is `f88731a4e3fbac22a1c8057eaccad66d744015fbb9efb6024b9d12e223c59e3b`. The converter downloads the recording for local evaluation. JSUT's audio terms cover academic or noncommercial research and personal use and provide a contact for commercial use. [Recording](https://huggingface.co/datasets/FluidInference/JSUT-basic5000/blob/cd13cc9c9fe70d8d4f62ffe6fbbb872aef79835c/basic5000/BASIC5000_4622.wav) · [JSUT audio terms](https://huggingface.co/datasets/FluidInference/JSUT-basic5000/blob/cd13cc9c9fe70d8d4f62ffe6fbbb872aef79835c/README_en.txt)

## SD files and output

The packer stores trained weights in their checkpoint's original little-endian binary16 representation, mel filters, the suppression list and token spellings in `model.bin`. The default `NWHISP03` layout splits the vocabulary bytes for greedy classification. Use `--no-split-embedding` to produce dense binary16 (`NWHISP02`). Both layouts store the same number of bytes. The tiny.en archive contains 76,120,498 bytes and the Japanese tiny archive contains 76,107,609. Weight loads expand binary16 exactly to FP32, using the same buffer for both representations. The runtime reads weight matrices or row tiles from SD and stages attention caches in the three reserved scratch files numbered 3 through 5. The input in `input.bin` is raw PCM16. The model requires a writable card with room for model, input and at least 24 MiB of scratch storage.

The result in `output.bin` starts with `NWHOUT01`, followed by two little-endian u32 lengths giving the number of token IDs and the number of text bytes. The payload contains that many little-endian u32 token IDs followed by UTF-8 text. A leading space in decoded text is preserved. The limit is 224 predictions. The final ID indicates whether the model actually selected EOT. The implementation handles one segment per run.

## Padded audio and attention

Every STFT frame beyond the last overlapping audio sample has the same normalized log-mel vector. Each convolution reuses one post-GELU output vector for tiles whose three-tap windows lie entirely inside this constant region. The two tiles at its boundaries use the ordinary convolution. All 1,500 encoder positions still receive their distinct positional embeddings and participate in attention. For the Japanese fixture this skips 2,768 of the first layer's 3,000 output positions and 1,376 of the second layer's 1,500.

The two-core executor partitions encoder self-attention by query tiles with private scratch. Each query sees every key and accumulates in the original order. A decoder attention head has one active query and uses the serial plan. The trained-weight check below compares every FP32 bit at both convolution outputs across nine padding boundaries. It also runs the exhaustive three-tap window and classifier tests.

```sh
NOMI_WHISPER_MODEL="$PWD/target/whisper-ja/model.bin" cargo test --locked --release \
  --manifest-path models/whisper/Cargo.toml --all-features -- --include-ignored
```

On the JSUT fixture, both core counts used the same profiled Whisper firmware per chip. All four runs generated the same six IDs and UTF-8 transcript as OpenAI, read 289,902,308 model bytes, and peaked at 7,288,562 bytes of Rust heap. The earlier dense-convolution firmware took 129.613 s on S3 and 51.352 s on P4 in the single-core frontend stage. The table gives guest seconds for the padded frontend and scheduled attention. To reproduce the firmware settings, select `NOMI_MODELS=whisper` and `NOMI_MODEL_IO_PROFILE=ON`, with `NOMI_MODEL_S3_FP=OFF` on S3. [Measurement receipt](results.json) · [Firmware build](../../examples/model-sd/README.md)

| Chip | Cores | Frontend | Encoder | Complete transcription |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 1 | 12.696 s | 773.411 s | 872.300 s |
| ESP32-S3 | 2 | 7.577 s | 406.990 s | 498.378 s |
| ESP32-P4 | 1 | 5.062 s | 271.736 s | 326.280 s |
| ESP32-P4 | 2 | 3.036 s | 144.336 s | 195.896 s |

## Vocabulary projection

Tiny.en has 51,864 vocabulary rows. The split format groups them in tiles of 128 rows. It stores the high bytes of each tile by feature and the low bytes of the embedding by row. Together these reproduce every original binary16 bit. All other tensors retain the dense format.

For a query component and a high byte, the classifier tabulates the maximum FP32 product over the 256 possible low bytes. For a finite interval this maximum occurs at an endpoint, selected according to the signs of the query and weight. FP32 multiplication and addition are monotonic for ordered operands. Adding the products' upper bounds in the dense dot product's reduction order therefore gives an upper bound on that score. The classifier reads a candidate's low bytes and computes its exact score whenever the bound could exceed the current winner. Token order breaks ties. Unordered bounds from nonfinite operands trigger exact evaluation.

### Classifier benchmark

The following captures decoder states at steps 0, 6, 12 and 24 of the JFK transcript, including the predicted EOT. The query input stores a first-step flag to apply the same token suppression as the full decoder. The `classifier-bench` feature enables this fixture on the host and the target.

```sh
d=target/whisper-profile
python3 models/whisper/prepare.py "$d" --split-embedding --queries 0,6,12,24
mkdir -p "$d/scoring"
ln -f "$d/model.bin" "$d/scoring/model.bin"
cp "$d/queries.bin" "$d/scoring/input.bin"
cargo run --release --manifest-path models/runner/Cargo.toml --features whisper,nomi-whisper/classifier-bench -- "$d/scoring"
cmp "$d/query-ids.bin" "$d/scoring/output.bin"
```

Using ESP-EMU 1.5.0 and the same four reference queries, the split classifier read 79,757,580 model bytes. The dense classifier read 159,338,892. Elapsed guest times include input, tables, initial model lookups, SD reads, projection and output. Both classifiers returned identical IDs on each chip. The full encoder sets the higher end-to-end memory requirement.

| Chip | Dense elapsed | Split elapsed | Dense classifier peak heap | Split classifier peak heap |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3, 8 MiB PSRAM | 42.554 s | 18.641 s | 259,404 B | 506,700 B |
| ESP32-P4, 32 MiB PSRAM | 17.871 s | 8.590 s | 259,404 B | 506,700 B |

### Full JFK transcription

All eight runs produced the 25 reference IDs and the same decoded text. Elapsed guest seconds include the full 30-second encoder context, SD I/O and final output write. Each archive version used its corresponding firmware revision. The two core counts used the same split firmware per chip. These runs used the dense audio frontend and serial attention, with linear and convolution projections eligible for two-core scheduling. The split firmware read eight additional input bytes to identify the optional classifier fixture. Each layout reached the same 7,288,514-byte peak Rust heap. The split layout reduced model reads from 1,445,394,935 to 949,039,223 bytes compared with dense binary16. [Measurement receipt](results.json)

| Chip | Expanded FP32, 1 core | Dense binary16, 1 core | Split binary16, 1 core | Split binary16, 2 cores |
| --- | ---: | ---: | ---: | ---: |
| ESP32-S3 | 1,527.347 s | 1,402.090 s | 1,252.277 s | 960.702 s |
| ESP32-P4 | 624.368 s | 543.266 s | 486.502 s | 375.430 s |
