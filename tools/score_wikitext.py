"""Evaluate fixed-context, teacher-forced next-token probabilities on WikiText-2 raw test."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hf_dir", type=Path)
    p.add_argument("parquet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pack", type=Path, help="Omit for the PyTorch FP32 reference")
    p.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
    p.add_argument("--kv", choices=["f32","bf16"], default="f32")
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    a = p.parse_args()
    if digest(a.parquet) != "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91":
        p.error("Expected WikiText-2 raw test from Salesforce/wikitext at b08601e")
    if a.window < 2:
        p.error("window must be at least two")
    text = "\n\n".join(pq.read_table(a.parquet, columns=["text"])["text"].to_pylist())
    tok = Tokenizer.from_file(str(a.hf_dir / "tokenizer.json"))
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype="<u4")
    count = (len(ids) + a.window-1) // a.window - int(len(ids) % a.window == 1)
    end = count if a.end is None else min(count, a.end)
    if not 0 <= a.start < end:
        p.error("invalid window range")
    a.output.mkdir(parents=True, exist_ok=True)
    sig = {"kv":a.kv,"config":digest(a.hf_dir / "config.json"),"tokens":hashlib.sha256(ids.tobytes()).hexdigest(),"window":a.window,"start":a.start,"end":end,
           "model":digest(a.pack or a.hf_dir/"model.safetensors"),
           "engine":digest(a.binary) if a.pack else "transformers-fp32-eager",
           "evaluator":digest(Path(__file__))}
    sigpath = a.output/"signature.json"
    if sigpath.exists() and json.loads(sigpath.read_text()) != sig:
        raise SystemExit("Evaluation inputs changed; select a fresh output directory.")
    sigpath.write_text(json.dumps(sig,indent=2))
    cache = a.output/"scores.txt"
    begin = a.start
    if cache.exists():
        for row in cache.read_text().splitlines():
            i, n, nll, correct = row.split()
            if int(i)!=begin or not math.isfinite(float(nll)) or not 0<=int(correct)<=int(n):
                raise ValueError("invalid saved window")
            begin += 1
    print(f"{len(ids)} tokens, {count} windows; evaluating [{begin}, {end})", flush=True)
    with cache.open("a", buffering=1) as f:
        if begin < end and a.pack:
            tokens = a.output/"tokens.u32"
            ids.tofile(tokens)
            subprocess.run([a.binary,"--kv",a.kv,"stream-score",a.pack,tokens,str(a.window),str(begin),str(end)], stdout=f,check=True)
        elif begin < end:
            import torch
            import transformers
            torch.set_num_threads(2)
            net=transformers.AutoModelForCausalLM.from_pretrained(a.hf_dir,dtype=torch.float32,attn_implementation="eager",local_files_only=True).eval()
            if a.kv == "bf16":
                from quant_reference import use_bf16_kv
                use_bf16_kv()
            with torch.inference_mode():
                for i in range(begin,end):
                    block=torch.tensor(ids[i*a.window:(i+1)*a.window].astype(np.int64))
                    logits=net(block[:-1][None],use_cache=False).logits[0]
                    nll=torch.nn.functional.cross_entropy(logits.double(),block[1:],reduction="sum").item()
                    correct=(logits.argmax(1)==block[1:]).sum().item()
                    print(i,len(block)-1,nll,correct,file=f)
    scored,hits,loss=0,0,0.
    rows=cache.read_text().splitlines()
    if len(rows)!=end-a.start:
        raise ValueError("incomplete window range")
    for row in rows:
        _, n, nll, correct=row.split()
        scored+=int(n)
        hits+=int(correct)
        loss+=float(nll)
    print(json.dumps({"scored":scored,"top1":hits/scored,"nll":loss/scored,"perplexity":math.exp(loss/scored)}))

if __name__=="__main__":
    main()
