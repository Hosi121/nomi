"""Change the input resolution of the pinned FP32 YOLO11n raw-head export."""

import argparse
import hashlib
from pathlib import Path
import onnx
from onnx import numpy_helper
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("side", type=int)
p.add_argument("output", type=Path)
a = p.parse_args()
raw = a.source.read_bytes()
if (
    hashlib.sha256(raw).hexdigest()
    != "32373f60890c1be333e78eed4e707296dbc44b13c7291fae8f595a7cff68d1b5"
):
    p.error("expected the pinned Espressif FP32 YOLO11n 320 export")
if a.side < 32 or a.side % 32:
    p.error("side must be a positive multiple of 32")
m = onnx.load_from_string(raw)
g = m.graph
inputs = {t.name: t for t in g.initializer}
inputs.update(
    {n.output[0]: n.attribute[0].t for n in g.node if n.op_type == "Constant"}
)
spatial = a.side // 32
for n in g.node:
    if n.op_type != "Reshape":
        continue
    param = inputs[n.input[1]]
    old = numpy_helper.to_array(param)
    if old.tolist() == [-1, 2, 128, 100]:
        values = [-1, 2, 128, spatial**2]
    elif old.tolist() == [-1, 128, 10, 10]:
        values = [-1, 128, spatial, spatial]
    elif old.tolist() == [-1, 128, spatial, spatial]:
        continue  # Shared shape initializer already updated.
    else:
        raise ValueError(f"unknown reshape {n.name}")
    param.CopyFrom(
        numpy_helper.from_array(np.asarray(values, dtype=old.dtype), param.name)
    )
for d in g.input[0].type.tensor_type.shape.dim[2:]:
    d.dim_value = a.side
for index, v in enumerate(g.output):
    for d in v.type.tensor_type.shape.dim[2:]:
        d.dim_value = a.side // (8 << (index // 2))
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True, data_prop=True)
onnx.checker.check_model(m)
onnx.save_model(m, a.output)
print(f"saved YOLO11n {a.side} with six raw heads")
