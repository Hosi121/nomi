# Whisper tiny.en

This crate transcribes one English utterance with the trained OpenAI Whisper tiny.en checkpoint. It accepts 1 through 480,000 signed little-endian PCM16 samples at 16 kHz, mono. The Rust model computes the 80-bin log-mel spectrogram, both convolutions, all four encoder and four decoder blocks, and greedy predictions with the default OpenAI suppress list and no-timestamps prompt. The encoder always processes the standard 3,000 mel frames and 1,500 audio positions. Nomi provides the FP32 convolution, linear projection and attention kernels. Encoder attention spans the entire clip. Decoder self-attention uses keys and values up to the current token.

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

## SD files and output

The packer stores trained weights in their checkpoint's original little-endian binary16 representation, mel filters, the suppression list and token spellings in `model.bin`. The format marker is `NWHISP02`. Weight loads expand binary16 exactly to FP32, using the same buffer for both representations. The runtime reads weight matrices or row tiles from SD and stages attention caches in the three reserved scratch files numbered 3 through 5. The input in `input.bin` is raw PCM16. The model requires a writable card with room for model, input and at least 24 MiB of scratch storage.

The result in `output.bin` starts with `NWHOUT01`, followed by two little-endian u32 lengths giving the number of token IDs and the number of text bytes. The payload contains that many little-endian u32 token IDs followed by UTF-8 text. A leading space in decoded text is preserved. The limit is 224 predictions. The final ID indicates whether the model actually selected EOT. The implementation handles one segment per run.
