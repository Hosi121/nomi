"""Pack Whisper tiny or tiny.en and one 16 kHz mono PCM utterance. Requires openai-whisper==20250625."""

import argparse
import hashlib
import pathlib
import struct
import urllib.request
import wave

import numpy as np
import torch
import whisper
from whisper.decoding import DecodingTask, GreedyDecoder

MODEL_DIGEST = "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03"
MULTILINGUAL_DIGEST = "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9"
JAPANESE_WAV_DIGEST = "a8cd3de4874ce88ff69c92ceafd1077babb65f101dec1cc236e6bb46f0488f10"
JAPANESE_WAV_URL = "https://huggingface.co/datasets/FluidInference/JSUT-basic5000/resolve/cd13cc9c9fe70d8d4f62ffe6fbbb872aef79835c/basic5000/BASIC5000_4622.wav"
WAV_DIGEST = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
WAV_URL = "https://raw.githubusercontent.com/ggml-org/whisper.cpp/45acbbae461c975622bdb6093176b6ddabd1b9ff/samples/jfk.wav"


def fetch(path, url, digest):
    if not path.exists():
        temp = path.with_suffix(".download")
        urllib.request.urlretrieve(url, temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {url}")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {path}")


def write_archive(path, entries, magic):
    # Names and byte lengths are checked again by the embedded reader.
    offset = 12 + len(entries) * 72
    with path.open("wb") as f:
        f.write(struct.pack("<8sI", magic, len(entries)))
        for name, data in entries.items():
            assert len(name.encode()) < 64
            f.write(struct.pack("<64sII", name.encode(), offset, len(data)))
            offset += len(data)
        for data in entries.values():
            f.write(data)


def pack_weights(path, checkpoint, task, split):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    assert all(tensor.dtype == torch.float16 for tensor in state.values())
    entries = {
        name: tensor.numpy().astype("<f2", copy=False).tobytes()
        for name, tensor in state.items()
    }
    if split:
        name = "decoder.token_embedding.weight"
        words = state[name].numpy().view("<u2")
        high = (words >> 8).astype("u1")
        entries[name] = (
            b"".join(high[i : i + 128].T.tobytes() for i in range(0, len(high), 128))
            + (words & 255).astype("u1").tobytes()
        )
    entries["mel"] = (
        whisper.audio.mel_filters(torch.device("cpu"), 80)
        .numpy()
        .astype("<f4")
        .tobytes()
    )
    tokenizer = task.tokenizer
    entries["suppressed"] = np.array(task._get_suppress_tokens(), dtype="<u4").tobytes()
    # Token spellings are arbitrary bytes. Individual BPE tokens can split UTF-8.
    pieces = [
        tokenizer.encoding.decode_single_token_bytes(i)
        for i in range(tokenizer.timestamp_begin)
    ]
    starts = np.concatenate(([0], np.cumsum([len(p) for p in pieces]))).astype("<u4")
    entries["bpe.starts"] = starts.tobytes()
    entries["bpe.bytes"] = b"".join(pieces)
    if task.model.is_multilingual:
        (blank,) = tokenizer.encode(" ")
        controls = [
            task.model.dims.n_vocab,
            tokenizer.eot,
            tokenizer.timestamp_begin,
            blank,
            *task.initial_tokens,
        ]
        entries["decoding"] = np.array(controls, dtype="<u4").tobytes()
    else:
        assert task.initial_tokens == (50257, 50362)
        assert (
            tokenizer.eot == 50256
            and tokenizer.timestamp_begin == 50363
            and tokenizer.encode(" ") == [220]
        )
    write_archive(path, entries, b"NWHISP03" if split else b"NWHISP02")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--model", choices=("tiny.en", "tiny"), default="tiny.en")
    parser.add_argument(
        "--language",
        help="Language encoded in the multilingual prefix, default ja for tiny",
    )
    parser.add_argument(
        "--task", choices=("transcribe", "translate"), default="transcribe"
    )
    parser.add_argument(
        "--wav", type=pathlib.Path, help="Use another 16 kHz mono PCM16 WAV (max 30 s)"
    )
    parser.add_argument(
        "--skip-pack", action="store_true", help="Reuse model.bin from a previous run"
    )
    parser.add_argument(
        "--split-embedding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use losslessly split vocabulary bytes for exact bounded argmax (default on)",
    )
    parser.add_argument(
        "--queries",
        metavar="STEPS",
        nargs="?",
        const="all",
        help="Emit cached queries and IDs for all predictions or comma-separated zero-based steps",
    )
    args = parser.parse_args()
    d = args.directory
    d.mkdir(parents=True, exist_ok=True)
    multilingual = args.model == "tiny"
    language = args.language or ("ja" if multilingual else "en")
    if not multilingual and (language != "en" or args.task != "transcribe"):
        parser.error("tiny.en accepts English transcription only")
    if multilingual and not args.wav and language != "ja":
        parser.error("pass --wav for a language other than the Japanese example")
    ckpt = d / f"{args.model}.pt"
    fetch(
        ckpt,
        whisper._MODELS[args.model],
        MULTILINGUAL_DIGEST if multilingual else MODEL_DIGEST,
    )
    if args.wav:
        wav_path = args.wav
    elif multilingual:
        wav_path = d / "jsut4622.wav"
        fetch(wav_path, JAPANESE_WAV_URL, JAPANESE_WAV_DIGEST)
    else:
        wav_path = d / "jfk.wav"
        fetch(wav_path, WAV_URL, WAV_DIGEST)
    with wave.open(str(wav_path), "rb") as wav:
        rate = wav.getframerate()
        if (
            wav.getnchannels() != 1
            or wav.getsampwidth() != 2
            or (args.wav and rate != 16000)
        ):
            raise ValueError("WAV must have mono 16000 Hz signed 16-bit PCM")
        if not 0 < wav.getnframes() <= rate * 30:
            raise ValueError("WAV must contain at most 30 seconds")
        pcm = wav.readframes(wav.getnframes())
    if rate != 16000:
        # The pinned JSUT original is mono 48 kHz. Resample before both Rust
        # and OpenAI consume exactly the same signed 16-bit input waveform.
        from scipy.signal import resample_poly

        assert rate == 48000
        samples = resample_poly(
            np.frombuffer(pcm, dtype="<i2").astype(np.float64), 1, 3
        )
        pcm = np.rint(samples).clip(-32768, 32767).astype("<i2").tobytes()
    (d / "input.bin").write_bytes(pcm)
    torch.set_num_threads(4)
    model = whisper.load_model(str(ckpt), device="cpu").float().eval()
    task = DecodingTask(
        model,
        whisper.DecodingOptions(
            language=language,
            task=args.task,
            temperature=0,
            without_timestamps=True,
            fp16=False,
        ),
    )
    if not args.skip_pack:
        pack_weights(d / "model.bin", ckpt, task, args.split_embedding)
    # Inspect actual greedy selections including EOT. DecodingTask.run normally
    # strips EOT, and finalize() appends it even when a length limit ends decoding.
    selected = []
    queries = []
    if args.queries:

        def capture(_module, _inputs, output):
            queries.append(output[0, -1].detach().numpy().astype("<f4", copy=True))

        model.decoder.ln.register_forward_hook(capture)

    class Trace(GreedyDecoder):
        def update(self, tokens, logits, sum_logprobs):
            tokens, done = super().update(tokens, logits, sum_logprobs)
            selected.append(tokens[0, -1].item())
            return tokens, done

    task.decoder = Trace(0, task.tokenizer.eot)
    audio = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768)
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio))
    with torch.inference_mode():
        (result,) = task.run(mel.unsqueeze(0))
    if args.queries:
        assert len(queries) == len(selected)
        steps = (
            range(len(selected))
            if args.queries == "all"
            else [int(i) for i in args.queries.split(",")]
        )
        if not steps or any(not 0 <= i < len(selected) for i in steps):
            parser.error(f"--queries steps must be between 0 and {len(selected) - 1}")
        (d / "queries.bin").write_bytes(
            b"NWHQRY01"
            + b"".join(bytes([i == 0]) + queries[i].tobytes() for i in steps)
        )
        (d / "query-ids.bin").write_bytes(
            np.array([selected[i] for i in steps], dtype="<u4").tobytes()
        )
    assert selected
    ended = selected[-1] == task.tokenizer.eot
    if not args.wav:
        assert ended, "The pinned fixture must reach a selected EOT"
    text_ids = selected[:-1] if ended else selected
    assert list(result.tokens) == text_ids
    text = task.tokenizer.decode(text_ids).encode()
    assert text.decode().strip() == result.text
    (d / "reference.bin").write_bytes(
        struct.pack("<8sII", b"NWHOUT01", len(selected), len(text))
        + np.asarray(selected, dtype="<u4").tobytes()
        + text
    )
    reason = "selected EOT" if ended else "prediction limit"
    print(f"{len(selected)} greedy tokens ({reason}): {selected}\n{result.text}")


if __name__ == "__main__":
    main()
