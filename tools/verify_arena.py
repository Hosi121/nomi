"""Check a Rust compiler --arena-report with Quint, including every pair of allocations."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("report", type=Path)
p.add_argument("--quint", default="quint")
args = p.parse_args()
report = json.loads(args.report.read_text())
fields = ("owner", "offset", "start", "length", "reserved", "first", "last")
rows = report["bindings"]
if report["unit"] not in ("f32", "i8") or not rows or any(type(report[k]) is not int for k in ("capacity", "peak_live")):
    p.error("expected an FP32 or INT8 arena certificate")
def quint_records(records, keys):
    if any(type(r.get(f)) is not int for r in records for f in keys):
        p.error("expected integer certificate fields")
    return ",\n".join("{" + ", ".join(f"{f}: {r[f]}" for f in keys) + "}" for r in records)


data = quint_records(rows, fields)
writes = quint_records(report.get("donations", []), ("src", "dst", "last_read", "start", "length"))
extra = (f"  pure val writes = [{writes}]\n"
         "  run scratchTest = assert(writes.indices().forall(i => safeWrite(rows,writes[i])))\n"
         if writes else "")
shuffles = quint_records(report.get("shuffles", []), ("src", "dst", "scratch", "last_read"))
if shuffles:
    extra += (f"  pure val shuffles = [{shuffles}]\n"
              "  run shuffleTest = assert(shuffles.indices().forall(i => safeShuffle(rows,shuffles[i])))\n")
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    shutil.copy(Path(__file__).resolve().parents[1] / "verification/arena_certificate.qnt", directory)
    spec = directory / "plan.qnt"
    spec.write_text("module plan {\n  import arena_certificate.* from \"./arena_certificate\"\n"
                    + f"  pure val rows = [{data}]\n"
                    + f"  run placementTest = assert(valid({report['capacity']}, rows))\n"
                    + f"  run boundTest = assert(peakIs(rows, {report['peak_live']}))\n" + extra + "}\n")
    subprocess.run([args.quint, "test", str(spec), "--backend", "typescript"], check=True)
width = 4 if report["unit"] == "f32" else 1
print(f"{len(rows)} bindings, {report['capacity'] * width} arena bytes, "
      f"{report['peak_live'] * width} bytes required simultaneously")
