"""Export MobileNetV2's 7x7 pointwise layers and independent INT8 references."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def raw(tensor):
    return bytes(v for block in tensor["raw_data"] for v in block["bytes"])


def reference(chip, x, y, weights, bias, activation):
    _, _, channels, filters = weights["dims"]
    # Decode ESP-DL's groups of 16 output channels into a dense matrix.
    bank = np.frombuffer(raw(weights), dtype=np.int8).reshape(filters // 16, channels, 16)
    matrix = bank.transpose(1, 0, 2).reshape(channels, filters)
    image = (np.arange(49 * channels, dtype=np.int64) * 37 % 65).reshape(49, channels)
    acc = image @ matrix + np.frombuffer(raw(bias), dtype="<i4", count=filters)
    shift = y["exponents"][0] - x["exponents"][0] - np.array(weights["exponents"])
    assert np.all((shift > 0) & (shift < 32))
    denom = 1 << shift
    floor, rem = np.divmod(acc, denom)
    up = (2 * rem > denom) | ((2 * rem == denom) & ((chip == "s3") | ((floor & 1) != 0)))
    assert activation in ("Relu", "Linear")
    return (floor + up).clip(0 if activation == "Relu" else -128, 127).astype(np.int8).tobytes()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chip", choices=["s3", "p4"])
parser.add_argument("model", type=Path)
parser.add_argument("schema", type=Path, help="espdl.fbs from the same ESP-DL revision")
parser.add_argument("output", type=Path)
parser.add_argument("--binary", type=Path, default=Path("target/release/nomi-host"))
args = parser.parse_args()
with tempfile.TemporaryDirectory() as scratch:
    work = Path(scratch)
    source = args.model.read_bytes()
    if source[:8] != b"EDL2\0\0\0\0" or len(source) - 16 != int.from_bytes(source[8:12], "little"):
        raise ValueError("expected a plaintext ESP-DL model")
    (work / "mobile.bin").write_bytes(source[16:])
    subprocess.run(["flatc", "-t", "--strict-json", "--raw-binary", "-o", work,
                    args.schema, "--", work / "mobile.bin"], check=True)
    graph = json.loads((work / "mobile.json").read_text())["graph"]
    values = {v["name"]: v for v in graph["input"] + graph["value_info"] + graph["output"]}
    tensors = {t["name"]: t for t in graph["initializer"]}
    count = 0
    for node in graph["node"]:
        if node["op_type"] != "Conv":
            continue
        x, w, b = node["input"]
        y, = node["output"]
        dims = values[x]["value_info_type"]["value"]["shape"]["dim"]
        shape = [d["value"]["dim_value"] for d in dims]
        weights, bias = tensors[w], tensors[b]
        if shape[:3] != [1, 7, 7] or weights["dims"][:2] != [1, 1]:
            continue
        directory = args.output / str(count)
        directory.mkdir(parents=True, exist_ok=True)
        # The verifier checks six descriptors after each frame. They all refer
        # to the same tensor produced by one timed convolution.
        layer = {"graph": {"node": [node], "initializer": [weights, bias],
                           "input": [values[x]], "output": [values[y]] * 6}}
        (work / "layer.json").write_text(json.dumps(layer))
        subprocess.run(["flatc", "-b", "-o", work, args.schema, work / "layer.json"], check=True)
        payload = (work / "layer.bin").read_bytes()
        model = work / "layer.espdl"
        model.write_bytes(source[:8] + struct.pack("<I", len(payload)) + source[12:16] + payload)
        subprocess.run([args.binary, "compile-espdl", args.chip, model, directory / "model.q8"], check=True)
        attrs = {a["name"]: a for a in node["attribute"]}
        activation = bytes(attrs["activation"]["s"]).decode()
        expected = reference(args.chip, values[x], values[y], weights, bias, activation)
        (directory / "reference.i8").write_bytes(expected * 6)
        print(count, node["name"], weights["dims"], activation)
        count += 1
    if count != 8:
        raise ValueError(f"expected eight projections in the pinned export, got {count}")
