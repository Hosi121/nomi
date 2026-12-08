# Whisper tiny and tiny.en

Transcribe one 16 kHz mono PCM16 clip of up to 30 s. Both models use all 1,500 encoder positions. The SD pack stores the original binary16 weights, expanded exactly for FP32 inference. Allow 76.2 MB for the pack and 24 MiB for scratch. Output contains greedy token IDs and UTF-8 text, with a limit of 224 predictions.

From the repository root, prepare JFK (English) and JSUT BASIC5000_4622 (Japanese). For another recording add `--wav PATH`. The multilingual pack fixes the language and task. [JSUT audio terms](https://huggingface.co/datasets/FluidInference/JSUT-basic5000/blob/cd13cc9c9fe70d8d4f62ffe6fbbb872aef79835c/README_en.txt)

```sh
python3 -m pip install openai-whisper==20250625 scipy
python3 models/whisper/prepare.py target/whisper-en
python3 models/whisper/prepare.py target/whisper-ja --model tiny --language ja
for d in target/whisper-en target/whisper-ja; do
  cargo run --release --manifest-path models/runner/Cargo.toml --features whisper -- "$d"
  cmp "$d/reference.bin" "$d/output.bin"
done
```

The independent OpenAI reference produces 25 IDs for JFK and six for JSUT, including EOT. The Japanese model predicts `Kを確認する`. On two emulator cores, projected attention and batched prompts reduced complete JSUT time from 373.20 to 288.36 s on S3 and 195.87 to 149.28 s on P4, preserving every output byte. Both used under 7.2 MB of peak Rust heap. [Encoder measurements and transcripts](encoder-results.json) · [Storage and classifier comparisons](results.json) · [ESP build and comparison](../../examples/model-sd/README.md)
