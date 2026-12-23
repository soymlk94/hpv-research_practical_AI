"""Export a frozen regression head as a portable ONNX graph."""

import json

import numpy as np

from .inference import RESULTS


def export_model() -> None:
    """Store the fitted affine map on ordered polynomial features."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    fit = json.loads((RESULTS / "fit.json").read_text())
    weights = np.asarray(fit["coefficients"], dtype=np.float32).reshape(-1, 1)
    bias = np.array([fit["intercept"]], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["features", "weights", "bias"], ["onset"])],
        "onset",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", len(weights)])],
        [helper.make_tensor_value_info("onset", TensorProto.FLOAT, ["batch", 1])],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(RESULTS / "onset.onnx"))


if __name__ == "__main__":
    export_model()
