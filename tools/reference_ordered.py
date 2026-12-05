"""FP32 scalar-order reference for BF16 KV, reading the original SmolLM2 safetensors.

Rounding keys/values removes low mantissa bits at each attention layer. Tiny
differences between GEMM reduction orders can therefore change a later BF16
rounding decision. This implementation uses NumPy's ordered FP32 scans.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch


def sum32(x,axis=-1):
    return np.take(np.add.accumulate(x,axis=axis,dtype=np.float32),-1,axis=axis)


def mat(w,x):
    # Bound host temporary storage when projecting the 49k-token vocabulary.
    return np.concatenate([sum32(w[i:i+128]*x) for i in range(0,len(w),128)])


def round_bf16(x):
    return torch.from_numpy(x).bfloat16().float().numpy()


class Reference:
    def __init__(self, root, context):
        config=json.loads((root/"config.json").read_text())
        self.dim=config["hidden_size"]
        self.heads=config["num_attention_heads"]
        self.kvheads=config["num_key_value_heads"]
        self.layers=config["num_hidden_layers"]
        self.eps=np.float32(config["rms_norm_eps"])
        self.theta=np.float32(config["rope_theta"])
        self.width=self.dim//self.heads
        self.weights={}
        with safe_open(str(root/"model.safetensors"),framework="pt") as f:
            for name in f.keys():
                self.weights[name]=f.get_tensor(name).float().numpy()
        self.keys=np.empty((self.layers,context,self.kvheads,self.width),dtype=np.float32)
        self.values=np.empty_like(self.keys)
        self.pos=0

    def norm(self,x,w):
        inv=np.float32(1)/np.sqrt(sum32(x*x)/np.float32(len(x))+self.eps)
        return (x*inv)*w

    def step(self,token):
        w=self.weights
        x=w["model.embed_tokens.weight"][token].copy()
        p=self.pos
        angles=np.float32(p)/(self.theta**(np.arange(0,self.width,2,dtype=np.float32)/np.float32(self.width)))
        cos,sin=np.cos(angles),np.sin(angles)
        def rope(v):
            a,b=np.split(v.reshape(-1,self.width),2,axis=1)
            return np.concatenate((a*cos-b*sin,a*sin+b*cos),axis=1)
        for l in range(self.layers):
            prefix=f"model.layers.{l}."
            get=lambda name:w[prefix+name+".weight"]
            n=self.norm(x,get("input_layernorm"))
            q=rope(mat(get("self_attn.q_proj"),n))
            self.keys[l,p]=round_bf16(rope(mat(get("self_attn.k_proj"),n)))
            self.values[l,p]=round_bf16(mat(get("self_attn.v_proj"),n).reshape(-1,self.width))
            ctx=np.empty_like(q)
            for h in range(self.heads):
                k=h//(self.heads//self.kvheads)
                scores=sum32(self.keys[l,:p+1,k]*q[h])/np.sqrt(np.float32(self.width))
                scores=np.exp(scores-scores.max())
                scores/=sum32(scores)
                ctx[h]=sum32(self.values[l,:p+1,k]*scores[:,None],axis=0)
            x+=mat(get("self_attn.o_proj"),ctx.ravel())
            n=self.norm(x,get("post_attention_layernorm"))
            gate=mat(get("mlp.gate_proj"),n)
            # Stable SiLU, using FP32 for both signs.
            e=np.exp(-abs(gate))
            act=gate*np.where(gate>=0,1/(1+e),e/(1+e))
            x+=mat(get("mlp.down_proj"),act*mat(get("mlp.up_proj"),n))
        self.pos+=1
        n=self.norm(x,w["model.norm.weight"])
        return mat(w.get("lm_head.weight",w["model.embed_tokens.weight"]),n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("hf_dir",type=Path)
    p.add_argument("pack",type=Path)
    p.add_argument("--binary",type=Path,default=Path("target/release/nomi-host"))
    p.add_argument("--prompt",default="The capital of France is")
    p.add_argument("--new-tokens",default=5,type=int)
    p.add_argument("--emit-reference",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    ids=Tokenizer.from_file(str(a.hf_dir/"tokenizer.json")).encode(a.prompt,add_special_tokens=False).ids
    ref=Reference(a.hf_dir,len(ids)+a.new_tokens-1)
    expected=np.stack([ref.step(i) for i in ids])
    rows=[expected[-1]]
    for _ in range(a.new_tokens-1):
        rows.append(ref.step(int(rows[-1].argmax())))
    if a.emit_reference:
        np.asarray(rows,dtype="<f4").tofile(a.emit_reference)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/"actual.f32"
        cli=[a.binary,"--kv","bf16"]
        csv=",".join(map(str,ids))
        subprocess.run([*cli,"stream-logits",a.pack,csv,out],check=True)
        actual=np.fromfile(out,dtype="<f4").reshape(expected.shape)
        diff=np.abs(expected-actual)
        generated=subprocess.check_output([*cli,"stream-generate",a.pack,csv,str(a.new_tokens),str(len(ids))],text=True)
        np.testing.assert_array_equal(list(map(int,generated.splitlines())), np.argmax(rows,axis=1))
        print(f"{actual.size} logits, max_abs={diff.max():.8g}, mean_abs={diff.mean():.8g}, per-position max={diff.max(1).tolist()}",flush=True)
        np.testing.assert_allclose(actual,expected,rtol=5e-5,atol=1e-3)
        np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))

if __name__=="__main__":
    main()
