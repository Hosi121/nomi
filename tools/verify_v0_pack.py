"""Compare packed v0 checkpoints to independent llama2.c, including W4/W8 quantization."""
import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import numpy as np
import torch


def reference_checkpoint(src,dest,mode):
    shutil.copyfile(src,dest)
    with src.open("rb") as f:
        d,h,l,heads,kh,v,seq=struct.unpack("<7i",f.read(28))
    kv=d*kh//heads
    rows=np.memmap(dest,mode="r+",offset=28,dtype="<f4")
    pos=0
    matrices=[(abs(v),d,True),(l,d,False),(l*d,d,True),(l*kv,d,True),(l*kv,d,True),
              (l*d,d,True),(l,d,False),(l*h,d,True),(l*d,h,True),(l*h,d,True),
              (1,d,False),(seq,d//heads,False)]
    if v<0:
        matrices.append((-v,d,True))
    for nr,nc,quant in matrices:
        x=rows[pos:pos+nr*nc].reshape(nr,nc)
        pos+=nr*nc
        if mode!="f32" and quant:
            limit={"w4":7,"w8":127}[mode]
            for i in range(0,nr,128):
                part=x[i:i+128]
                a=np.pad(part,((0,0),(0,(-nc)%32))).reshape(len(part),-1,32)
                scale=torch.from_numpy(np.abs(a).max(-1,keepdims=True)/np.float32(limit)).bfloat16().float().numpy()
                q=a/np.where(scale==0,1,scale)
                q=np.clip(np.sign(q)*np.floor(abs(q)+.5),-limit,limit)
                part[:]=(q*scale).reshape(len(a),-1)[:,:nc]
    assert len(rows)==pos
    rows.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("v0",type=Path)
    p.add_argument("run_c",type=Path)
    p.add_argument("pack",type=Path)
    p.add_argument("--mode",choices=["f32","w4","w8"],default="f32")
    p.add_argument("--prompt",default="1,9038,2501,263,931")
    p.add_argument("--new-tokens",type=int,default=16)
    p.add_argument("--binary",type=Path,default=Path("target/release/nomi-host"))
    p.add_argument("--emit-reference",type=Path)
    a=p.parse_args()
    ids=list(map(int,a.prompt.split(",")))
    with a.v0.open("rb") as f:
        _,_,_,_,_,vocab,seq=struct.unpack("<7i",f.read(28))
    assert ids and a.new_tokens>0 and len(ids)+a.new_tokens-1<=seq
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        reference_checkpoint(a.v0,tmp/"reference.bin",a.mode)
        shutil.copyfile(a.run_c,tmp/"run.c")
        (tmp/"oracle.c").write_text(r'''
#define TESTING
#include "run.c"
int main(int argc,char**argv) {
    Transformer t;
    build_transformer(&t,argv[1]);
    int steps=atoi(argv[2]), n=argc-3, id=0;
    for(int i=0;i<n+steps-1;i++) {
        if(i<n) id=atoi(argv[3+i]);
        float *logits=forward(&t,id,i);
        if(fwrite(logits,sizeof(float),t.config.vocab_size,stdout)!=(size_t)t.config.vocab_size) return 1;
        id=0;
        for(int j=1;j<t.config.vocab_size;j++) if(logits[j]>logits[id]) id=j;
    }
    free_transformer(&t);
    return 0;
}
''')
        exe=tmp/"oracle"
        subprocess.run(["cc","-O2",tmp/"oracle.c","-lm","-o",exe],check=True)
        raw=subprocess.check_output([exe,tmp/"reference.bin",str(a.new_tokens),*map(str,ids)])
        ref=np.frombuffer(raw,dtype="<f4").reshape(-1,abs(vocab))
        rows=ref[len(ids)-1:]
        if a.emit_reference:
            rows.tofile(a.emit_reference)
        expected=rows.argmax(1)
        csv=",".join(map(str,ids+expected[:-1].tolist()))
        out=tmp/"actual.f32"
        subprocess.run([a.binary,"stream-logits",a.pack,csv,out],check=True)
        actual=np.fromfile(out,dtype="<f4").reshape(ref.shape)
        np.testing.assert_allclose(actual,ref,rtol=5e-5,atol=.001)
        np.testing.assert_array_equal(actual.argmax(1),ref.argmax(1))
        generated=subprocess.check_output([a.binary,"stream-generate",a.pack,a.prompt,str(a.new_tokens),"5"],text=True)
        np.testing.assert_array_equal(list(map(int,generated.splitlines())),expected)
        print(f"{a.mode}: {ref.size} logits, max_abs={np.abs(actual-ref).max():.8g}, greedy={expected.tolist()}")

if __name__=="__main__":
    main()
