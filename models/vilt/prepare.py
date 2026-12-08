"""Pack dandelin/vilt-b32-finetuned-vqa and prepare a real image/question reference."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import ViltForQuestionAnswering, ViltProcessor


def pack(model, path):
    weights = model.state_dict()
    with path.open("wb") as f:
        f.write(b"NOMIVQA1")

        def tensor(key):
            a = weights[key].detach().cpu().numpy()
            f.write(a.astype("<f4", copy=False).tobytes())

        def pair(prefix):
            tensor(prefix + ".bias")
            tensor(prefix + ".weight")

        e = "vilt.embeddings."
        tensor(e + "text_embeddings.word_embeddings.weight")
        tensor(e + "text_embeddings.position_embeddings.weight")
        tensor(e + "text_embeddings.token_type_embeddings.weight")
        pair(e + "text_embeddings.LayerNorm")
        tensor(e + "token_type_embeddings.weight")
        tensor(e + "cls_token")
        tensor(e + "position_embeddings")
        pair(e + "patch_embeddings.projection")
        for i in range(12):
            prefix = f"vilt.encoder.layer.{i}."
            for key in [
                "layernorm_before",
                "attention.attention.query",
                "attention.attention.key",
                "attention.attention.value",
                "attention.output.dense",
                "layernorm_after",
                "intermediate.dense",
                "output.dense",
            ]:
                pair(prefix + key)
        for key in [
            "vilt.layernorm",
            "vilt.pooler.dense",
            "classifier.0",
            "classifier.1",
            "classifier.3",
        ]:
            pair(key)
        answers = [
            model.config.id2label[i].encode() for i in range(model.config.num_labels)
        ]
        pos = 0
        for text in answers:
            f.write(struct.pack("<I", pos))
            pos += len(text)
        f.write(struct.pack("<I", pos))
        f.writelines(answers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("questions", nargs="+", metavar="QUESTION")
    p.add_argument("--source", help="local snapshot of the pinned checkpoint")
    p.add_argument(
        "--size", type=int, nargs=2, default=[192, 128], metavar=("WIDTH", "HEIGHT")
    )
    p.add_argument(
        "--skip-pack", action="store_true", help="reuse an existing model.bin"
    )
    args = p.parse_args()
    w, h = args.size
    if min(w, h) < 32 or w % 32 or h % 32 or w * h > 200 * 32 * 32:
        p.error("use multiples of 32, at most 200 patches")
    source = args.source or "dandelin/vilt-b32-finetuned-vqa"
    revision = "d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08"
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = ViltForQuestionAnswering.from_pretrained(source, revision=revision).eval()
    processor = ViltProcessor.from_pretrained(source, revision=revision)
    args.directory.mkdir(parents=True, exist_ok=True)
    if not args.skip_pack:
        pack(model, args.directory / "model.bin")
    rgb = Image.open(args.image).convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    questions = [
        processor.tokenizer(question, return_tensors="pt")["input_ids"]
        for question in args.questions
    ]
    if any(ids.shape[1] > 40 for ids in questions):
        p.error("each question must fit the model's 40 learned text positions")
    vision_tokens = 1 + (w // 32) * (h // 32)
    if sum(ids.shape[1] + vision_tokens for ids in questions) > 320:
        p.error("combined text, visual CLS and patch positions must fit 320 tokens")
    data = np.asarray(rgb)
    batch = len(questions) > 1
    with (args.directory / "input.bin").open("wb") as f:
        if batch:
            f.write(struct.pack("<8sIII", b"VQABAT01", w, h, len(questions)))
        else:
            f.write(struct.pack("<8sIII", b"VQAIMAGE", w, h, questions[0].shape[1]))
        for ids in questions:
            if batch:
                f.write(struct.pack("<I", ids.shape[1]))
            f.write(ids.numpy().astype("<u4").tobytes())
        f.write(data.tobytes())
    pixels = (
        torch.tensor(data.copy())
        .permute(2, 0, 1)[None]
        .float()
        .div(255)
        .sub(0.5)
        .div(0.5)
    )
    # HF samples a patch permutation even in eval mode. Restore the state a
    # separate, identically seeded one-question process would use for each call.
    reference_rng = torch.random.get_rng_state()
    with torch.inference_mode(), (args.directory / "reference.bin").open("wb") as f:
        if batch:
            f.write(struct.pack("<8sI", b"VQAOUT01", len(questions)))
        for question, ids in zip(args.questions, questions):
            torch.random.set_rng_state(reference_rng)
            logits = model(
                input_ids=ids, pixel_values=pixels, pixel_mask=torch.ones(1, h, w)
            ).logits[0]
            idx = logits.argmax().item()
            answer = model.config.id2label[idx]
            packet = (
                struct.pack("<I", idx)
                + logits.numpy().astype("<f4").tobytes()
                + answer.encode()
            )
            if batch:
                f.write(struct.pack("<I", len(packet)))
            f.write(packet)
            print(
                json.dumps(
                    {
                        "question": question,
                        "size": [w, h],
                        "answer": answer,
                        "argmax": idx,
                        "logits": logits.numel(),
                    }
                )
            )


if __name__ == "__main__":
    main()
