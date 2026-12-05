"""Compare the Rust v0 decoder to a supplied upstream llama2.c run.c on fixed tokens."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("run_c", type=Path)
parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
args = parser.parse_args()
tokens = [1, 260, 34, 419, 300, 512 - 1, 2]
with tempfile.TemporaryDirectory(prefix="nomi-llama-") as tmp:
    tmp = Path(tmp)
    (tmp / "run.c").write_bytes(args.run_c.read_bytes())
    (tmp / "oracle.c").write_text(r'''
#define TESTING
#include "run.c"
int main(int argc, char **argv) {
    Transformer t;
    build_transformer(&t, argv[1]);
    FILE *f = fopen(argv[2], "wb");
    if (!f) return 1;
    for (int i = 3; i < argc; ++i) {
        int id = atoi(argv[i]);
        if (id < 0 || id >= t.config.vocab_size || i-3 >= t.config.seq_len) return 2;
        float *r = forward(&t, id, i-3);
        if (fwrite(r, sizeof(float), t.config.vocab_size, f) != (size_t)t.config.vocab_size) return 3;
    }
    fclose(f);
    free_transformer(&t);
    return 0;
}
''')
    subprocess.run(["cc", "-O2", tmp / "oracle.c", "-lm", "-o", tmp / "oracle"], check=True)
    ref, actual = tmp / "reference.f32", tmp / "actual.f32"
    subprocess.run([tmp / "oracle", args.model, ref, *map(str, tokens)], check=True)
    subprocess.run([args.binary, "logits", args.model, ",".join(map(str, tokens)), actual], check=True)
    a, b = (np.fromfile(p, dtype="<f4").reshape(len(tokens), -1) for p in (actual, ref))
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-5)
    np.testing.assert_array_equal(a.argmax(1), b.argmax(1))
    print(f"{a.size} logits; max_abs={np.abs(a-b).max():.7g}; argmax={a.argmax(1).tolist()}")
