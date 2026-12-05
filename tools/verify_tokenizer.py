"""Compare the Rust byte-level tokenizer to Hugging Face tokenizers on text and edge cases."""
import argparse
import json
from pathlib import Path
import random
import subprocess
from tokenizers import Tokenizer

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("hf_dir",type=Path)
p.add_argument("pack",type=Path)
p.add_argument("--parquet",type=Path,help="Additional UTF-8 rows in a text column")
p.add_argument("--normalization",type=Path,help="Unicode NormalizationTest.txt conformance cases")
p.add_argument("--binary",type=Path,default=Path("target/release/nomi-host"))
args=p.parse_args()
reference=Tokenizer.from_file(str(args.hf_dir/"tokenizer.json"))
texts=["", "The capital of France is", "日本語で、ESPの上で動く？", "🤖🧠👩🏾‍💻", "\t \n  café",
       "<|im_start|>user\nHello!<|im_end|>","we're I'LL it's 've", "a\x00b", "１２3٤५Ⅳ二二", "a\u0301",
       " ".join(reference.get_added_tokens_decoder()[i].content for i in reference.get_added_tokens_decoder())]
rng=random.Random(769)
pieces=["猫","人","🤖","'s","\u0301","!","   ","\r\n","\t","\u00a0","١"," ","a","2","123","Ⅲ","é","<file_sep>"]
texts.extend("".join(rng.choices(pieces,k=rng.randrange(1,80))) for _ in range(1000))
if args.parquet:
    import pyarrow.parquet as pq
    texts.extend(pq.read_table(args.parquet,columns=["text"])["text"].to_pylist())
if args.normalization:
    for line in args.normalization.read_text().splitlines():
        line=line.partition("#")[0].strip()
        if not line or line.startswith("@"):
            continue
        for codes in line.split(";")[:5]:
            texts.append("".join(chr(int(cp,16)) for cp in codes.split()))
proc=subprocess.run([args.binary,"tokenize-jsonl",args.pack],input="".join(json.dumps(s)+"\n" for s in texts),
                    text=True,capture_output=True,check=True)
lines=proc.stdout.splitlines()
assert len(lines)==len(texts)
total=0
for text,line in zip(texts,lines):
    a=json.loads(line)
    b=reference.encode(text,add_special_tokens=True).ids
    if a!=b:
        raise SystemExit(f"Mismatch on {text!r}\nRust {a}\nHF {b}")
    total+=len(b)
print(f"exact token IDs on {len(texts)} strings, {total} tokens")

# Inspect the serialized piece table independently. An anchor token retains
# legitimate leading spaces in the next piece under SentencePiece's Strip.
import struct
raw=args.pack.read_bytes()
vocab,_,_,added,_,_=struct.unpack_from("<6I",raw,8)
offset=64 if raw[:8] == b"NOMIQT01" else 32+512+4*((added+1)//2)
offsets=struct.unpack_from(f"<{vocab+1}I",raw,offset)
pool=len(raw)-offsets[-1]
anchor_id=reference.encode("A",add_special_tokens=False).ids[-1]
anchor=reference.decode([anchor_id],skip_special_tokens=False)
for i in range(vocab):
    piece=raw[pool+offsets[i]:pool+offsets[i+1]].decode(errors="replace")
    want=reference.decode([anchor_id,i],skip_special_tokens=False)
    if anchor+piece!=want:
        raise SystemExit(f"Piece {i}: actual {piece!r}, reference {want!r} after {anchor!r}")
print(f"decoded all {vocab} vocabulary entries")
