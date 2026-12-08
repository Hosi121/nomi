"""Compare every logit and a greedy continuation against the local Hugging Face checkpoint."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("hf_dir", type=Path)
p.add_argument("pack", type=Path)
p.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
prompt_input = p.add_mutually_exclusive_group()
prompt_input.add_argument("--prompt", default="The capital of France is")
prompt_input.add_argument("--prompt-file", type=Path,
                          help="Use the exact UTF-8 prompt bytes from the firmware's PROMPT.TXT")
p.add_argument("--quant", choices=["w4","w8"], help="Apply matching symmetric weight blocks to the PyTorch reference")
p.add_argument("--kv", choices=["f32","bf16"], default="f32")
p.add_argument("--prefill-batch", type=int, default=1)
p.add_argument("--check-prefill-bits", action="store_true",
               help="Check every generated logit against PyTorch and bit-compare batched and sequential Nomi prefill")
p.add_argument("--new-tokens", type=int, default=5)
p.add_argument("--emit-prompt", type=Path, help="Write prompt token IDs as little-endian u32")
p.add_argument("--emit-tokens", type=Path, help="Write reference greedy token IDs as little-endian u32")
p.add_argument("--emit-reference", type=Path, help="Write logits for each generated token to a file for firmware verification")
args = p.parse_args()
if args.prefill_batch < 1 or args.new_tokens < 1:
    p.error("--prefill-batch and --new-tokens must be positive")
if args.check_prefill_bits and args.prefill_batch < 2:
    p.error("--check-prefill-bits requires --prefill-batch >= 2")
torch.set_num_threads(1)
tokenizer = AutoTokenizer.from_pretrained(args.hf_dir, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(args.hf_dir, dtype=torch.float32,
                                            attn_implementation="eager", local_files_only=True).eval()
if args.quant:
    from quant_reference import quantize_matrices
    quantize_matrices(model,args.quant)
if args.kv == "bf16":
    from quant_reference import use_bf16_kv
    use_bf16_kv()
binary = [args.binary, "--kv", args.kv]
text = args.prompt_file.read_bytes().decode("utf-8") if args.prompt_file else args.prompt
ids = tokenizer.encode(text)
csv = ",".join(map(str, ids))
if args.emit_prompt:
    np.asarray(ids,dtype="<u4").tofile(args.emit_prompt)
with torch.inference_mode():
    prompt = torch.tensor([ids])
    expected = model(prompt, use_cache=False).logits[0].numpy()
    all_ids = ids.copy()
    generation_rows = []
    for step in range(args.new_tokens):
        row = expected[-1] if step == 0 else model(torch.tensor([all_ids]), use_cache=False).logits[0,-1].numpy().copy()
        all_ids.append(int(row.argmax()))
        generation_rows.append(row)
    if args.emit_tokens:
        np.asarray(all_ids[len(ids):],dtype="<u4").tofile(args.emit_tokens)
    if args.emit_reference:
        np.asarray(generation_rows, dtype="<f4").tofile(args.emit_reference)
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)/"actual.f32"
    subprocess.run([*binary, "stream-logits", args.pack, csv, out], check=True)
    actual = np.fromfile(out, dtype="<f4").reshape(expected.shape)
    generate = [*binary, "stream-generate", args.pack, csv, str(args.new_tokens)]
    batched_file = Path(tmp)/"batched.f32"
    dump = ["--logits-out", batched_file] if args.check_prefill_bits else []
    process = subprocess.run([*generate, str(args.prefill_batch), *dump],
                             check=True, stdout=subprocess.PIPE, text=True)
    generated = list(map(int,process.stdout.splitlines()))
    if generated != all_ids[len(ids):]:
        raise SystemExit(f"Greedy continuation differs: {generated} vs {all_ids[len(ids):]}")
    if args.check_prefill_bits:
        scalar_file = Path(tmp)/"scalar.f32"
        subprocess.run([*generate, "1", "--logits-out", scalar_file], check=True, stdout=subprocess.DEVNULL)
        max_abs = 0.
        with scalar_file.open("rb") as scalar, batched_file.open("rb") as batched:
            for step, reference in enumerate(generation_rows):
                packed = batched.read(reference.nbytes)
                if len(packed) != reference.nbytes or packed != scalar.read(reference.nbytes):
                    raise SystemExit(f"Sequential and batched generation logits differ or are incomplete at step {step}")
                row = np.frombuffer(packed, dtype="<f4")
                np.testing.assert_allclose(row, reference, atol=1e-3, rtol=5e-5)
                max_abs = max(max_abs, float(np.abs(row-reference).max()))
            if scalar.read(1) or batched.read(1):
                raise SystemExit("Extra generation logits after the last step")
        count = args.new_tokens * expected.shape[1]
        print(f"generation_logits={count} bit_differences=0 pytorch_max_abs={max_abs:.7g}")
print(f"{actual.size} logits, max_abs={np.abs(actual-expected).max():.7g}, token IDs={generated}")
print(tokenizer.decode(ids + generated))

np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=5e-5)
np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
