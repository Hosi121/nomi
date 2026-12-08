"""Prepare original BF16 SmolVLM weights, RGB/chat input and a Transformers generation."""

import argparse
import hashlib
import json
import os
import struct
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from compact import COMPACT_SHA256
from pack_vision import BAND_ARCHIVE_SHA256, ROW_ARCHIVE_SHA256, write_down
from PIL import Image
from safetensors import safe_open
from transformers import AutoProcessor, Idefics3ForConditionalGeneration
from transformers.models.idefics3.processing_idefics3 import _prompt_single_image

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
MODEL_SHA256 = "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.json",
    "special_tokens_map.json",
    "processor_config.json",
    "preprocessor_config.json",
    "model.safetensors",
]
VOCAB = 49280
EOS = 49279


def verify(path, *expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() not in expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def checkpoint(folder, weights, offline):
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not weights and name == "model.safetensors":
            continue
        path = folder / name
        if not path.is_file():
            if offline:
                raise FileNotFoundError(f"missing cached checkpoint file {path}")
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                local = Path(tmp) / name
                urllib.request.urlretrieve(
                    f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", local
                )
                os.replace(local, path)
    if weights:
        verify(folder / "model.safetensors", MODEL_SHA256)


def decoder_table(f, tokenizer):
    # Inverse byte-to-unicode alphabet used by the checkpoint's ByteLevel BPE.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    raw = {chr(i): i for i in direct}
    for j, byte in enumerate(x for x in range(256) if x not in direct):
        raw[chr(256 + j)] = byte
    special = {
        i for i, token in tokenizer.added_tokens_decoder.items() if token.special
    }
    pieces = [
        b""
        if i in special
        else bytes(raw[c] for c in tokenizer.convert_ids_to_tokens(i))
        for i in range(VOCAB)
    ]
    offsets = [0]
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))
    np.array(offsets, dtype="<u4").tofile(f)
    f.writelines(pieces)


def pack(folder, path, tokenizer):
    with (
        safe_open(folder / "model.safetensors", framework="pt") as state,
        path.open("wb") as f,
    ):
        f.write(bytes(24))

        def tensor(name):
            w = state.get_tensor(name)
            if w.dtype != torch.bfloat16:
                raise ValueError(f"unexpected checkpoint precision for {name}")
            values = w.view(torch.uint16).numpy().astype("<u2", copy=False)
            if name.startswith("model.vision_model.") and name.endswith(
                ".mlp.fc2.weight"
            ):
                write_down(f, values)
            else:
                values.tofile(f)

        def pair(name):
            tensor(name + ".bias")
            tensor(name + ".weight")

        vision = "model.vision_model."
        pair(vision + "embeddings.patch_embedding")
        tensor(vision + "embeddings.position_embedding.weight")
        for i in range(12):
            pre = vision + f"encoder.layers.{i}."
            for name in (
                "layer_norm1",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
                "layer_norm2",
                "mlp.fc1",
                "mlp.fc2",
            ):
                pair(pre + name)
        pair(vision + "post_layernorm")
        tensor("model.connector.modality_projection.proj.weight")

        text = f.tell()
        # NOMILM01 stores native HF split-half RoPE with flag 2; BF16 dtype is 2.
        header = bytearray(64)
        struct.pack_into(
            "<8s7I2B", header, 0, b"NOMILM01", 576, 1536, 30, 9, 3, VOCAB, 8192, 2, 2
        )
        struct.pack_into("<ff", header, 40, 100000.0, 1e-5)
        f.write(header)
        tensor("model.text_model.embed_tokens.weight")
        for i in range(30):
            prefix = f"model.text_model.layers.{i}."
            for name in (
                "input_layernorm",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "post_attention_layernorm",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                tensor(prefix + name + ".weight")
        tensor("model.text_model.norm.weight")
        tensor("lm_head.weight")
        table = f.tell()
        decoder_table(f, tokenizer)
        f.seek(0)
        f.write(struct.pack("<8sQQ", b"NSMOL002", text, table))


def link_file(link, source):
    if not os.path.lexists(link):
        link.symlink_to(os.path.relpath(source, link.parent))
    elif not link.exists() or not link.samefile(source):
        raise ValueError(f"{link} points to a different file")


def fingerprint(data):
    value = 0x811C9DC5
    for byte in data:
        value = ((value ^ byte) * 0x01000193) & 0xFFFFFFFF
    return value


def read_cache(path):
    with path.open("rb") as file:
        header = file.read(36)
        if len(header) != 36:
            raise ValueError("incomplete feature cache header")
        magic, model, side, rows, dim, key, checksum = struct.unpack("<8s8s5I", header)
        if magic != b"SMFEAT01" or model != bytes.fromhex(MODEL_SHA256[:16]):
            raise ValueError("cache has a different model or marker")
        if side not in range(64, 513, 64) or rows != (side // 64) ** 2 or dim != 576:
            raise ValueError("invalid feature cache dimensions")
        data = file.read(4 * rows * dim)
        if (
            len(data) != 4 * rows * dim
            or file.read(1)
            or fingerprint(data) != checksum
            or not np.isfinite(np.frombuffer(data, dtype="<f4")).all()
        ):
            raise ValueError("incomplete or corrupt features")
    return side, key


def prepare(args):
    folder = (args.model_dir or args.directory).resolve()
    args.directory.mkdir(parents=True, exist_ok=True)
    archive = folder / "model.bin"
    needs_pack = not archive.is_file() or args.repack
    checkpoint(
        folder / "hf",
        weights=needs_pack or not (args.input_only or args.encode_only),
        offline=args.offline,
    )
    proc = AutoProcessor.from_pretrained(folder / "hf", local_files_only=True)
    if needs_pack:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp) / "model.bin"
            pack(folder / "hf", temp, proc.tokenizer)
            verify(temp, BAND_ARCHIVE_SHA256)
            temp.replace(archive)
    else:
        verify(
            archive, BAND_ARCHIVE_SHA256, ROW_ARCHIVE_SHA256, *COMPACT_SHA256.values()
        )
    if folder != args.directory.resolve():
        link_file(args.directory / "model.bin", archive)
    side = args.side or 256
    key = None
    if args.cache:
        cache = args.cache.resolve(strict=True)
        side, key = read_cache(cache)
        if args.side is not None and args.side != side:
            raise ValueError("requested image side differs from feature cache")
        link_file(args.directory / "cache.bin", cache)
    rgb = None
    if not args.cache or not args.input_only or args.image is not None:
        if args.image:
            image = Image.open(args.image).convert("RGB")
        else:
            from skimage.data import chelsea

            image = Image.fromarray(chelsea())
        rgb = np.array(image.resize((side, side), Image.Resampling.LANCZOS))
        if key is not None and key != fingerprint(rgb.tobytes()):
            raise ValueError("reference RGB differs from the image named by the cache")
    if args.encode_only:
        with (args.directory / "input.bin").open("wb") as f:
            f.write(struct.pack("<8sI", b"SMIMAGE1", side))
            f.write(rgb.tobytes())
        print(f"Prepared {side}×{side} RGB for connector caching")
        return
    message = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": args.question}],
        }
    ]
    prompt = proc.apply_chat_template(
        message, add_generation_prompt=True, tokenize=False
    )
    tag = _prompt_single_image(
        (side // 64) ** 2,
        proc.fake_image_token,
        proc.image_token,
        proc.global_image_tag,
    )
    ids = proc.tokenizer(prompt.replace("<image>", tag), return_tensors="pt").input_ids
    if ids.shape[1] + args.limit > 112:
        raise ValueError("prompt and generation limit must total at most 112 tokens")
    with (args.directory / "input.bin").open("wb") as f:
        tag = b"SMQUERY1" if args.cache else b"SMINPUT1"
        f.write(struct.pack("<8sIII", tag, side, ids.shape[1], args.limit))
        if key is not None:
            f.write(struct.pack("<I", key))
        ids[0].numpy().astype("<u4").tofile(f)
        if not args.cache:
            f.write(rgb.tobytes())
    if args.input_only:
        print(f"Prepared {ids.shape[1]} prompt tokens for a {side}×{side} image")
        return
    torch.set_num_threads(4)
    model = Idefics3ForConditionalGeneration.from_pretrained(
        folder / "hf",
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    pixels = torch.from_numpy(rgb).permute(2, 0, 1).float()[None, None] / 127.5 - 1
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids,
            pixel_values=pixels,
            do_sample=False,
            max_new_tokens=args.limit,
            return_dict_in_generate=True,
            output_scores=True,
        )
    tokens = generated.sequences[0, ids.shape[1] :].tolist()
    text = proc.tokenizer.decode(
        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    scores = [row[0].topk(2).values.tolist() for row in generated.scores]
    ref = {
        "checkpoint": f"{REPO}@{REV}",
        "input_sha256": hashlib.sha256(
            (args.directory / "input.bin").read_bytes()
        ).hexdigest(),
        "side": side,
        "question": args.question,
        "prompt_tokens": ids.shape[1],
        "image_tokens": (side // 64) ** 2,
        "ids": tokens,
        "text": text,
        "scores": scores,
        "eos": tokens[-1] == EOS,
    }
    (args.directory / "reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps(ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--question", default="What is shown? Cat, coffee, or a person?"
    )
    parser.add_argument(
        "--image", type=Path, help="defaults to the scikit-image Chelsea cat photograph"
    )
    parser.add_argument(
        "--side",
        type=int,
        choices=range(64, 513, 64),
        help="default 256, or the side recorded in a feature cache",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--encode-only",
        action="store_true",
        help="prepare an RGB input whose output is a reusable connector feature cache",
    )
    mode.add_argument(
        "--cache", type=Path, help="prepare a question for an existing connector output"
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--input-only",
        action="store_true",
        help="prepare RGB and token IDs without running the host reference model",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use only locally cached model and tokenizer files",
    )
    parser.add_argument("--repack", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 32:
        parser.error("limit must be 1..32")
    prepare(args)


if __name__ == "__main__":
    main()
