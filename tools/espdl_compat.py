"""Prepare a separate compatibility export and compare it to the original on four inputs."""

import argparse
import importlib.metadata
import json
import tempfile
from copy import deepcopy
from pathlib import Path

from inference_profile import require
from int8_inputs import pattern_bytes
from prepare_profile_holdout import SPEC, check_destination, file_sha, save_export
from verify_profile import execute, inspect_pack, sha

PATTERNS = ("fixed", "random", "edges", "zeros")


def scalar_exp(info):
    values = info.exponents
    if values is not None and len(values) == 1:
        return int(values[0])
    return None


def byte_shape(info):
    tensor = info.valueInfoType.value
    if tensor.elemType != 3 or tensor.shape is None or not tensor.shape.dim:
        return None
    dims = tuple(d.value.dimValue for d in tensor.shape.dim if d.value and d.value.dimType == 1)
    return dims if len(dims) == len(tensor.shape.dim) and min(dims) > 0 else None


def pinned_source(record, model, spec):
    rows = [m for m in spec["models"] if m["file"] == record["file"]]
    name, version = spec["quantizer"].split("==")
    require(
        len(rows) == 1
        and record["chip"] in ("p4", "s3")
        and record["source_sha256"] == rows[0]["sha256"]
        and record["outputs"] == rows[0]["outputs"]
        and record["model_sha256"] == sha(model)
        and record["spec_sha256"] == file_sha(SPEC)
        and record["versions"][name] == version
        and "transform" not in record,
        "need a matching original export and quantizer",
    )


def text_attribute(node, name):
    matches = [a.s for a in node.attribute or () if a.name == name and a.attrType == 3]
    return bytes(matches[0]) if len(matches) == 1 else None


def earlier_add(graph):
    """Prefer the older allocation when ESP-DL aliases an Add to its first input."""
    values = {t.name: t for t in graph.input + graph.valueInfo + graph.output}
    produced = {t.name: -1 for t in graph.input}
    changed = []
    for i, node in enumerate(graph.node):
        if node.opType == b"Add" and len(node.input) == 2 and all(x in produced for x in node.input):
            a, b = node.input
            if (
                produced[a] > produced[b]
                and a in values
                and b in values
                and text_attribute(node, b"quant_type") == b"S8"
                and byte_shape(values[a]) is not None
                and byte_shape(values[a]) == byte_shape(values[b])
                and scalar_exp(values[a]) is not None
                and scalar_exp(values[a]) == scalar_exp(values[b])
            ):
                node.input = [b, a]
                changed.append(node.name.decode())
        for output in node.output:
            produced[output] = i
    return changed


def split_shifts(graph):
    """For k > 0, sat8(sat8(a) * 2**k) equals sat8(a * 2**k), including negative a."""
    values = {t.name: t for t in graph.input + graph.valueInfo + graph.output}
    constants = {t.name: t for t in graph.initializer}
    names = {n.name for n in graph.node}
    nodes, changed = [], []
    for node in graph.node:
        nodes.append(node)
        if (
            node.opType != b"Conv"
            or len(node.input) not in (2, 3)
            or len(node.output) != 1
            or text_attribute(node, b"quant_type") != b"S8"
            or text_attribute(node, b"activation") != b"Linear"
        ):
            continue
        x = values.get(node.input[0])
        w = constants.get(node.input[1])
        y = values.get(node.output[0])
        if x is None or w is None or y is None or w.dataType != 3 or not byte_shape(x) or not byte_shape(y):
            continue
        a, b, c = map(scalar_exp, (x, w, y))
        if None in (a, b, c) or c >= a + b:
            continue
        acc = deepcopy(y)
        acc.name = y.name + b"_acc"
        post = deepcopy(node)
        post.name += b"_rq"
        require(acc.name not in values and acc.name not in constants and post.name not in names, "name collision")
        names.add(post.name)
        acc.exponents = acc.exponents.copy()
        acc.exponents[0] = a + b
        graph.valueInfo.append(acc)
        values[acc.name] = acc
        node.output = [acc.name]
        post.input = [acc.name]
        post.opType = b"RequantizeLinear"
        post.attribute = [attr for attr in post.attribute if attr.name == b"quant_type"]
        nodes.append(post)
        changed.append(node.name.decode())
    graph.node = nodes
    return changed


def rewrite(raw, transform):
    import flatbuffers
    from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import ModelT

    require(raw[:8] == b"EDL2\0\0\0\0" and int.from_bytes(raw[8:12], "little") == len(raw) - 16, "invalid EDL2")
    model = ModelT.InitFromPackedBuf(raw, 16)
    changed = transform(model.graph)
    require(changed, "no supported rewrite")
    builder = flatbuffers.Builder(len(raw))
    builder.Finish(model.Pack(builder))
    body = builder.Output()
    return raw[:8] + len(body).to_bytes(4, "little") + raw[12:16] + body, changed


def compare_host(host, chip, original, rewritten):
    with tempfile.TemporaryDirectory(prefix="nomi-equivalence-") as tmp:
        root = Path(tmp)
        x, y = root / "input", root / "output"
        packs = []
        previous = None
        for i, data in enumerate((original, rewritten)):
            model, pack = root / f"{i}.espdl", root / f"{i}.q8"
            model.write_bytes(data)
            execute(host, "compile-espdl", chip, model, pack)
            meta = inspect_pack(host, pack)
            signature = meta["input_bytes"], meta["input_element_bytes"], meta["outputs"]
            if previous is not None:
                require(previous == signature, "shape change")
            previous = signature
            packs.append(pack)
        digests = {}
        for pattern in PATTERNS:
            x.write_bytes(pattern_bytes(pattern, *signature[:2]))
            outputs = []
            for pack in packs:
                execute(host, "run-quant", pack, x, y)
                outputs.append(y.read_bytes())
            expected = sum(o["bytes"] for o in signature[2])
            require(outputs[0] == outputs[1] and len(outputs[0]) == expected, f"{pattern} outputs differ")
            digests[pattern] = sha(outputs[0])
        return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transforms = {"split-shifts": split_shifts, "earlier-add": earlier_add}
    parser.add_argument("transform", choices=transforms)
    parser.add_argument("source", type=Path, help="Unmodified holdout export with its .json sidecar")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--host", type=Path, default=Path("target/release/nomi-host"))
    args = parser.parse_args()
    check_destination(args.destination)
    spec = json.loads(SPEC.read_text())
    name, version = spec["quantizer"].split("==")
    record = json.loads(args.source.with_suffix(".json").read_text())
    raw = args.source.read_bytes()
    pinned_source(record, raw, spec)
    require(version == importlib.metadata.version(name), f"need {spec['quantizer']}")
    if args.transform == "split-shifts":
        require(record["chip"] == "s3", "split-shifts targets PIE v1")
    model, changes = rewrite(raw, transforms[args.transform])
    record.update(
        transform=args.transform,
        parent_sha256=sha(raw),
        changes=changes,
        host_sha256=file_sha(args.host),
        parent_outputs=compare_host(args.host, record["chip"], raw, model),
    )
    save_export(args.destination, model, record)


if __name__ == "__main__":
    main()
