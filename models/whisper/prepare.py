"""Pack tiny.en and one 16 kHz mono PCM utterance. Requires openai-whisper==20250625."""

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


def write_archive(path, entries):
    # Names and byte lengths are checked again by the embedded reader.
    offset = 12 + len(entries) * 72
    with path.open("wb") as f:
        f.write(struct.pack("<8sI", b"NWHISP02", len(entries)))
        for name, data in entries.items():
            assert len(name.encode()) < 64
            f.write(struct.pack("<64sII", name.encode(), offset, len(data)))
            offset += len(data)
        for data in entries.values():
            f.write(data)


def pack_weights(path, checkpoint, task):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    assert all(tensor.dtype == torch.float16 for tensor in state.values())
    entries = {
        name: tensor.numpy().astype("<f2", copy=False).tobytes()
        for name, tensor in state.items()
    }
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
    assert task.initial_tokens == (50257, 50362)
    assert (
        tokenizer.eot == 50256
        and tokenizer.timestamp_begin == 50363
        and tokenizer.encode(" ") == [220]
    )
    write_archive(path, entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument(
        "--wav", type=pathlib.Path, help="Use another 16 kHz mono PCM16 WAV (max 30 s)"
    )
    parser.add_argument(
        "--skip-pack", action="store_true", help="Reuse model.bin from a previous run"
    )
    args = parser.parse_args()
    d = args.directory
    d.mkdir(parents=True, exist_ok=True)
    ckpt = d / "tiny.en.pt"
    fetch(ckpt, whisper._MODELS["tiny.en"], MODEL_DIGEST)
    wav_path = args.wav or (d / "jfk.wav")
    if args.wav is None:
        fetch(wav_path, WAV_URL, WAV_DIGEST)
    with wave.open(str(wav_path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (
            1,
            16000,
            2,
        ):
            raise ValueError("WAV must have mono 16000 Hz signed 16-bit PCM")
        if not 0 < wav.getnframes() <= 480000:
            raise ValueError("WAV must contain at most 30 seconds")
        pcm = wav.readframes(wav.getnframes())
    (d / "input.bin").write_bytes(pcm)
    torch.set_num_threads(4)
    model = whisper.load_model(str(ckpt), device="cpu").float().eval()
    task = DecodingTask(
        model,
        whisper.DecodingOptions(
            language="en", temperature=0, without_timestamps=True, fp16=False
        ),
    )
    if not args.skip_pack:
        pack_weights(d / "model.bin", ckpt, task)
    # Inspect actual greedy selections including EOT. DecodingTask.run normally
    # strips EOT, and finalize() appends it even when a length limit ends decoding.
    selected = []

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
    assert selected and selected[-1] == task.tokenizer.eot
    assert list(result.tokens) == selected[:-1]
    text = task.tokenizer.decode(selected[:-1]).encode()
    assert text.decode().strip() == result.text
    (d / "reference.bin").write_bytes(
        struct.pack("<8sII", b"NWHOUT01", len(selected), len(text))
        + np.asarray(selected, dtype="<u4").tobytes()
        + text
    )
    print(f"{len(selected)} greedy tokens including EOT: {selected}\n{result.text}")


if __name__ == "__main__":
    main()
