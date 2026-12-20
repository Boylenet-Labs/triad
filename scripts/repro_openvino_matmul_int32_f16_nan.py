#!/usr/bin/env python3
"""Minimal repro: OpenVINO f16 compression overflows MatMulInteger int32->f16."""

import tempfile

import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


def build_model(k: int = 1024, scale1: float = 1.0 / 122880.0) -> onnx.ModelProto:
    w1 = np.ones((k, 2), dtype=np.int8)
    w1[:, 1] = -1
    w2 = np.array([[100, 0], [0, 100]], dtype=np.int8)
    nodes = [
        h.make_node("MatMulInteger", ["x", "w1"], ["m1"]),
        h.make_node("Cast", ["m1"], ["f1"], to=T.FLOAT),
        h.make_node("Mul", ["f1", "s1"], ["y1"]),
        h.make_node("Cast", ["y1"], ["q2"], to=T.INT8),
        h.make_node("MatMulInteger", ["q2", "w2"], ["m2"]),
        h.make_node("Cast", ["m2"], ["f2"], to=T.FLOAT),
        h.make_node("Mul", ["f2", "s2"], ["y2"]),
        h.make_node("Add", ["y1", "y2"], ["z"]),
        h.make_node("MatMul", ["z", "wsum"], ["out"]),
    ]
    inits = [
        nh.from_array(w1, "w1"), nh.from_array(np.array([scale1], np.float32), "s1"),
        nh.from_array(w2, "w2"), nh.from_array(np.array([0.01], np.float32), "s2"),
        nh.from_array(np.array([[1.5], [1.0]], np.float32), "wsum"),
    ]
    g = h.make_graph(
        nodes, "mm_int32_f16_nan", [h.make_tensor_value_info("x", T.INT8, [1, k])],
        [h.make_tensor_value_info("y1", T.FLOAT, [1, 2]),
         h.make_tensor_value_info("out", T.FLOAT, [1, 1])], inits,
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)])


def main() -> None:
    x = np.full((1, 1024), 120, dtype=np.int8)  # int32 accum = +-122,880 (>65,504)
    core = ov.Core()
    print(f"OpenVINO {ov.__version__} | unscaled int32=+-{1024 * 120}")
    with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
        onnx.save(build_model(), f.name)
        for label, dev, cfg in [("CPU f32", "CPU", {"INFERENCE_PRECISION_HINT": "f32"}),
                                ("CPU f16", "CPU", {"INFERENCE_PRECISION_HINT": "f16"}),
                                ("GPU default", "GPU", {}),
                                ("GPU f32", "GPU", {"INFERENCE_PRECISION_HINT": "f32"}),
                                ("GPU ACCURACY", "GPU", {"EXECUTION_MODE_HINT": "ACCURACY"})]:
            out = core.compile_model(f.name, dev, cfg)({"x": x})
            print(f"{label:12s} | y1={out['y1'].tolist()} out={out['out'].tolist()}")


if __name__ == "__main__":
    main()
