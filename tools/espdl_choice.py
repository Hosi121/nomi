"""Experimental static lowering of the holdout's scalar classifier choice."""

import argparse
import hashlib
from pathlib import Path

from espdl_compat import byte_shape, scalar_exp, text_attribute
from inference_profile import require


def branch_inputs():
    """Two frozen probes with distinct branch scores on both S3 and P4."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(20261215))
    high = rng.integers(0, 128, (512, 16, 96), dtype=np.int8)[501]
    low = rng.integers(0, 128, (512, 16, 96), dtype=np.int8)[507, :, :1]
    return {"high": high.tobytes(), "low": np.repeat(low, 96, axis=1).tobytes()}


def float_audit(source, static, calibration):
    """Measure FP32 drift separately from equality of the quantized outputs."""
    import numpy as np
    import onnx
    import onnxruntime as rt

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL

    def session(data):
        return rt.InferenceSession(data, opts, providers=["CPUExecutionProvider"])

    model = onnx.load_model_from_string(source)
    score = model.graph.node[-5].output[0]
    model.graph.output.append(onnx.helper.make_tensor_value_info(score, onnx.TensorProto.FLOAT, [1, 1]))
    original = session(model.SerializeToString())
    rewritten = session(static)
    name = original.get_inputs()[0].name
    errors, probes = [], {}

    def measure(x):
        y, gate = original.run(None, {name: x})
        pred = rewritten.run(None, {name: x})[0]
        errors.append(abs(y.item() - pred.item()))
        return gate.item()

    for x in calibration:
        measure(x.numpy())
    for label, data in branch_inputs().items():
        x = np.frombuffer(data, dtype=np.int8).reshape(1, 16, 96).astype(np.float32) / 128
        gate = measure(x)
        require(0 <= gate <= 1 and (gate >= 0.5) == (label == "high"), "probe no longer exercises intended branch")
        probes[label] = {"input_sha256": hashlib.sha256(data).hexdigest(), "gate": gate}
    require(np.isfinite(errors).all(), "nonfinite classifier output")
    return {
        "samples": len(errors),
        "different": sum(e != 0 for e in errors),
        "max_abs": max(errors),
        "onnxruntime": rt.__version__,
        "probes": probes,
    }


def attributes(node):
    from onnx.helper import get_attribute_value

    return {attr.name: get_attribute_value(attr) for attr in node.attribute}


def constant(node):
    from onnx.numpy_helper import to_array

    require(node.op_type == "Constant", "expected a constant")
    return to_array(attributes(node)["value"]).item()


def normalized(nodes):
    """Recognize the opset-13 decomposition of last-axis LayerNormalization."""
    from onnx import helper

    pos = 0
    while pos < len(nodes):
        first = nodes[pos]
        if first.op_type != "ReduceMean":
            yield first
            pos += 1
            continue
        chain = nodes[pos : pos + 11]
        require(
            [n.op_type for n in chain]
            == ["ReduceMean", "Sub", "Constant", "Pow", "ReduceMean", "Constant", "Add", "Sqrt", "Div", "Mul", "Add"],
            "unexpected reduction in classifier",
        )
        for mean in (first, chain[4]):
            attrs = attributes(mean)
            require(attrs["axes"] == [-1] and attrs.get("keepdims", 1) == 1, "expected last-axis mean")
        x = first.input[0]
        gain, bias = chain[9].input[1], chain[10].input[1]
        v = [n.output[0] for n in chain]
        require(
            [list(n.input) for n in chain]
            == [
                [x],
                [x, v[0]],
                [],
                [v[1], v[2]],
                [v[3]],
                [],
                [v[4], v[5]],
                [v[6]],
                [v[1], v[7]],
                [v[8], gain],
                [v[9], bias],
            ]
            and constant(chain[2]) == 2,
            "unexpected normalization formula",
        )
        yield helper.make_node(
            "LayerNormalization", [x, gain, bias], [v[10]], axis=-1, epsilon=constant(chain[5]), name=first.name
        )
        pos += len(chain)


def static_if(model):
    """If sigmoid(a) >= 1/2 return sigmoid(b), otherwise return sigmoid(a)."""
    import onnx
    from onnx import TensorProto, helper

    g = model.graph
    require(
        len(model.opset_import) == 1
        and model.opset_import[0].version == 13
        and len(g.output) == 1
        and len(g.node) >= 5,
        "expected a single opset-13 classifier output",
    )
    a, threshold, compare, cast, choice = g.node[-5:]
    require(
        [n.op_type for n in g.node[-5:]] == ["Sigmoid", "Constant", "GreaterOrEqual", "Cast", "If"]
        and constant(threshold) == 0.5
        and list(compare.input) == [a.output[0], threshold.output[0]]
        and cast.input == compare.output
        and attributes(cast)["to"] == TensorProto.BOOL
        and choice.input == cast.output
        and list(choice.output) == [g.output[0].name],
        "expected a terminal sigmoid >= 0.5 condition",
    )
    branches = attributes(choice)
    yes, no = branches["then_branch"], branches["else_branch"]
    for branch in (yes, no):
        require(
            not branch.input
            and not branch.initializer
            and len(branch.node) > 0
            and len(branch.output) == 1
            and [dim.dim_value for dim in branch.output[0].type.tensor_type.shape.dim] == [1, 1]
            and list(branch.node[-1].output) == [branch.output[0].name],
            "expected a pure scalar branch",
        )
    b = yes.node[-1]
    require(
        len(no.node) == 1
        and no.node[0].op_type == "Identity"
        and no.node[0].input == a.output
        and b.op_type == "Sigmoid",
        "expected a second classifier and a passthrough branch",
    )
    layers = [*g.node[:-5], *yes.node[:-1]]
    pure = ["Flatten", "Gemm", "ReduceMean", "Sub", "Constant", "Pow", "Add", "Sqrt", "Div", "Mul", "Relu"]
    require(all(n.op_type in pure and not n.domain for n in layers), "unexpected branch operation")
    layers = list(normalized(layers))
    logits = [a.input[0], b.input[0]]
    del g.node[:]
    g.node.extend(layers)

    def emit(kind, inputs, name, **options):
        g.node.append(helper.make_node(kind, inputs, [name], name=name + "_op", **options))
        return name

    # One sigmoid table means both branches use the same probability scale.
    joined = emit("Concat", logits, "logits", axis=1)
    scores = emit("Sigmoid", [joined], "probs")
    g.initializer.append(helper.make_tensor("sizes", TensorProto.INT64, [2], [1, 1]))
    g.node.append(helper.make_node("Split", [scores, "sizes"], ["p1", "p2"], axis=1, name="pair"))
    # Adjacent FP32 values immediately below 1/2 are 2^-25 apart.
    inv = emit("HardSigmoid", ["p1"], "inv", alpha=-33554432.0, beta=16777216.0)
    sign = emit("Constant", [], "minus_one", value=helper.make_tensor("minus_one", TensorProto.FLOAT, [1, 1], [-1.0]))
    neg = emit("Mul", ["p2", sign], "neg")
    delta = emit("Add", ["p1", neg], "diff")
    selected = emit("Mul", [inv, delta], "sel")
    emit("Add", [selected, "p2"], g.output[0].name)
    model.opset_import[0].version = 17
    onnx.checker.check_model(model)
    return model


def select_codes(graph):
    """Preserve either 7-bit probability code exactly, even for an unobserved branch."""
    import numpy as np

    values = {t.name: t for t in graph.valueInfo + graph.output}
    constants = {t.name: t for t in graph.initializer}
    ops = {n.output[0]: n for n in graph.node}
    out = graph.output[0]
    add = ops[out.name]
    requant = ops[add.input[1]]
    gate = ops[b"inv"]
    table = constants[text_attribute(gate, b"lut")]
    pair = ops[b"p1"]
    split = constants[b"sizes"]
    sign = constants[b"minus_one"]
    scores = ops[b"probs"]
    sigmoid = constants[text_attribute(scores, b"lut")]

    def data(tensor):
        return b"".join(bytes(chunk.bytes) for chunk in tensor.rawData)

    require(
        scores.opType == b"Sigmoid"
        and scores.input == [b"logits"]
        and byte_shape(values[b"probs"]) == (1, 2)
        and scalar_exp(values[b"probs"]) == -7
        and sigmoid.dataType == 3
        and scalar_exp(sigmoid) == -7
        and len(data(sigmoid)) == 256
        and max(data(sigmoid)) <= 127
        and pair.opType == b"Split"
        and pair.input == [b"probs", b"sizes"]
        and pair.output == [b"p1", b"p2"]
        and [a.i.i for a in pair.attribute if a.name == b"axis" and a.attrType == 2] == [1]
        and split.dataType == 7
        and list(split.dims) == [2]
        and data(split) == (1).to_bytes(8, "little") * 2,
        "expected two nonnegative Q7 probabilities",
    )
    require(
        ops[b"neg"].opType == b"Mul"
        and ops[b"neg"].input == [b"p2", b"minus_one"]
        and sign.dataType == 3
        and list(sign.dims) == [1, 1]
        and scalar_exp(sign) == -6
        and data(sign)[:1] == bytes([192]),
        "expected exact negation of the second score",
    )
    for name in (b"p1", b"p2", b"neg", b"diff"):
        require(byte_shape(values[name]) == (1, 1) and scalar_exp(values[name]) == -7, "need Q7 scores")
    require(
        gate.opType == b"HardSigmoid"
        and gate.input == [b"p1"]
        and table.dataType == 3
        and scalar_exp(table) == -7
        and scalar_exp(values[b"inv"]) == -7
        and ops[b"diff"].input == [b"p1", b"neg"]
        and ops[b"diff"].opType == b"Add"
        and ops[b"sel"].input == [b"inv", b"diff"]
        and ops[b"sel"].opType == b"Mul"
        and add.opType == b"Add"
        and add.input[0] == b"sel"
        and requant.opType == b"RequantizeLinear"
        and requant.input[0] == b"p2"
        and sum(n.input.count(requant.output[0]) for n in graph.node) == 1,
        "unexpected quantized selection graph",
    )
    # A Q7 mask saturates at 127/128. A Q6 mask encodes unity exactly.
    codes = data(table)
    require(codes == bytes([127]) * 192 + bytes(64), "threshold table changed")
    for info in (values[b"inv"], table, values[b"sel"], out, values[requant.output[0]]):
        info.exponents = np.array([-6 if info.name in (b"inv", table.name) else -7], dtype=info.exponents.dtype)
    for chunk in table.rawData:
        chunk.bytes = np.where(chunk.bytes > 0, 64, 0).astype(chunk.bytes.dtype)
    # p1 and p2 are nonnegative. Their difference fits in a signed byte.
    graph.node.remove(requant)
    add.input[1] = b"p2"
    verify_selection(data(table))
    return [gate.name.decode(), add.name.decode()]


def verify_selection(table):
    """Check all 16,384 input pairs, including ties and both saturation endpoints."""
    require(len(table) == 256, "incomplete condition table")
    for first in range(128):
        mask = table[first + 128]
        for second in range(128):
            selected, remainder = divmod(mask * (first - second), 64)
            result = second + selected
            expected = second if first >= 64 else first
            require(remainder == 0 and -128 <= selected <= 127 and result == expected, "inexact choice")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the two pinned scalar If branch probes.")
    parser.add_argument("destination", type=Path, help="New directory for high.raw and low.raw")
    directory = parser.parse_args().destination
    probes = branch_inputs()
    directory.mkdir(parents=True)
    for label, data in probes.items():
        path = directory / f"{label}.raw"
        path.write_bytes(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {path}")
