"""Export one pinned ONNX or Torchvision source for ESP-DL parity tests."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import tempfile
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1] / "tests/fixtures/espdl_holdout.json"


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_source(path, spec):
    rows = [row for row in spec["models"] if row["file"] == path.name]
    if len(rows) != 1:
        raise ValueError(f"unknown or ambiguous holdout file: {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != rows[0]["sha256"]:
        raise ValueError(f"source digest differs from holdout: {path}")
    return rows[0], data


def check_destination(destination):
    if destination.suffix != ".espdl" or destination.exists() or destination.with_suffix(".json").exists():
        raise ValueError("choose a new .espdl destination with room for a .json sidecar")


def save_export(destination, model, record):
    check_destination(destination)
    if model[:8] != b"EDL2\0\0\0\0" or int.from_bytes(model[8:12], "little") != len(model) - 16:
        raise ValueError("expected a complete plaintext EDL2 model")
    record = dict(record, model_sha256=hashlib.sha256(model).hexdigest())
    metadata = json.dumps(record, indent=2) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as out, destination.with_suffix(".json").open("x") as sidecar:
        out.write(model)
        sidecar.write(metadata)
    print(f"{record['model_sha256']}  {destination}")


def prepare_onnx(row, data, path):
    import onnx

    if "torchvision" in row:
        import io

        import torch
        from torchvision import models

        model = models.get_model(row["torchvision"], weights=None).eval()
        model.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
        torch.onnx.export(
            model,
            torch.zeros(row["shape"]),
            str(path),
            opset_version=13,
            dynamo=False,
            input_names=["image"],
            output_names=["logits"],
        )
        graph = onnx.load(path, load_external_data=False)
    else:
        graph = onnx.load_model_from_string(data)

    # Some exporters also list weights as graph inputs.
    weights = {w.name for w in graph.graph.initializer}
    inputs = [v for v in graph.graph.input if v.name not in weights]
    if len(inputs) != 1 or len(graph.graph.output) != row["outputs"]:
        raise ValueError("unexpected ONNX input or output count")
    dims = inputs[0].type.tensor_type.shape.dim
    if len(dims) != len(row["shape"]):
        raise ValueError("unexpected input rank")
    for dim, size in zip(dims, row["shape"]):
        if dim.HasField("dim_value") and dim.dim_value != size:
            raise ValueError("unexpected static input dimension")
        dim.dim_value = size
    onnx.save(graph, path)


def export(spec, row, data, chip, destination, *, static_choice=False):
    import numpy as np
    import torch
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model

    torch.set_num_threads(1)
    seed = spec["calibration_seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    lo, hi = row["calibration_range"]
    shape = row["shape"]
    steps = spec["calibration_steps"]
    samples = [torch.from_numpy(rng.uniform(lo, hi, shape).astype("float32")) for _ in range(steps)]
    # ESP-PPQ simplifies its input ONNX in place. Never give it the source file.
    with tempfile.TemporaryDirectory(prefix="nomi-ppq-") as tmp:
        source = Path(tmp) / "input.onnx"
        target = Path(tmp) / "model.espdl"
        extra = {}
        if static_choice:
            import onnx
            from espdl_choice import float_audit, static_if

            original = data
            data = static_if(onnx.load_model_from_string(original)).SerializeToString()
            extra["static_onnx_sha256"] = hashlib.sha256(data).hexdigest()
            extra["fp32"] = float_audit(original, data, samples)
        prepare_onnx(row, data, source)
        espdl_quantize_onnx(
            onnx_import_file=str(source),
            espdl_export_file=str(target),
            calib_dataloader=samples,
            calib_steps=steps,
            input_shape=shape,
            target=f"esp32{chip}",
            quant_type=spec["quant_type"],
            device="cpu",
            error_report=False,
            export_config=False,
        )
        model = target.read_bytes()
        if static_choice:
            from espdl_choice import select_codes
            from espdl_compat import rewrite

            extra.update(transform="static-choice", intermediate_sha256=hashlib.sha256(model).hexdigest())
            model, extra["changes"] = rewrite(model, select_codes)
    graph = Model.GetRootAs(model, 16).Graph()
    if graph.InputLength() != 1 or graph.OutputLength() != row["outputs"]:
        raise ValueError("quantization changed the number of inputs or outputs")
    record = {
        **extra,
        "chip": chip,
        "file": row["file"],
        "source_sha256": row["sha256"],
        "outputs": graph.OutputLength(),
        "spec_sha256": file_sha(SPEC),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("esp-ppq", "onnx", "onnxsim", "numpy", "torch", "torchvision")
        },
    }
    save_export(destination, model, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=["s3", "p4"])
    parser.add_argument("source", type=Path, help="Named source file in tests/fixtures/espdl_holdout.json")
    parser.add_argument("destination", type=Path, help="New .espdl file")
    parser.add_argument("--static-choice", action="store_true", help="Lower a scalar sigmoid If and run both branches")
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    row, data = read_source(args.source, spec)
    check_destination(args.destination)
    name, version = spec["quantizer"].split("==")
    if importlib.metadata.version(name) != version:
        parser.error(f"expected {spec['quantizer']}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    export(spec, row, data, args.chip, args.destination, static_choice=args.static_choice)


if __name__ == "__main__":
    main()
