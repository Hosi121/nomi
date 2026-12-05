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
p.add_argument("--prompt", default="The capital of France is")
p.add_argument("--new-tokens", type=int, default=5)
args = p.parse_args()
torch.set_num_threads(1)
tokenizer = AutoTokenizer.from_pretrained(args.hf_dir, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(args.hf_dir, dtype=torch.float32,
                                            attn_implementation="eager", local_files_only=True).eval()
ids = tokenizer.encode(args.prompt)
csv = ",".join(map(str, ids))
with torch.inference_mode():
    prompt = torch.tensor([ids])
    expected = model(prompt, use_cache=False).logits[0].numpy()
    all_ids = model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                             min_new_tokens=args.new_tokens, max_new_tokens=args.new_tokens,
                             use_cache=True)[0].tolist()
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)/"actual.f32"
    subprocess.run([args.binary, "stream-logits", args.pack, csv, out], check=True)
    actual = np.fromfile(out, dtype="<f4").reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=5e-5)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    process = subprocess.run([args.binary,"stream-generate",args.pack,csv,str(args.new_tokens)],
                             check=True, stdout=subprocess.PIPE, text=True)
    generated = list(map(int,process.stdout.splitlines()))
    if generated != all_ids[len(ids):]:
        raise SystemExit(f"Greedy continuation differs: {generated} vs {all_ids[len(ids):]}")
print(f"{actual.size} logits, max_abs={np.abs(actual-expected).max():.7g}, token IDs={generated}")
print(tokenizer.decode(ids + generated))
