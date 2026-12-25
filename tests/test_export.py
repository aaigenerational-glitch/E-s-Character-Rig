"""Tests for the ONNX export / INT8 quantization module
(training/export_onnx.py, loop cycle 36, PLAN_v08 Step 5).

The module's heavy imports (torch, onnx, onnxruntime) are lazy, so
these tests stay light: the FP32 export itself is exercised only
through its missing-checkpoint guard (a real export needs torch +
a checkpoint and belongs to the training round), while quantize and
verify are exercised functionally on a tiny helper-built MatMul
graph. Run: python tests/test_export.py
"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from training import export_onnx as expmod  # noqa: E402


def _tiny_matmul_model(path):
    """A small FP32 ONNX graph: y = Relu(x @ W + b), x [1, 4]."""
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(7)
    w = rng.normal(size=(4, 4)).astype(np.float32)
    b = rng.normal(size=(4,)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["m"]),
         helper.make_node("Add", ["m", "b"], ["a"]),
         helper.make_node("Relu", ["a"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[
            helper.make_tensor("W", TensorProto.FLOAT, [4, 4],
                               w.flatten().tolist()),
            helper.make_tensor("b", TensorProto.FLOAT, [4],
                               b.flatten().tolist())])
    model = helper.make_model(graph, opset_imports=[
        helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


def test_export_fp32_missing_checkpoint_raises():
    try:
        expmod.export_fp32("/tmp/does_not_exist_cycle36.pt",
                           "/tmp/does_not_exist_cycle36.onnx")
    except FileNotFoundError:
        return
    raise AssertionError("missing checkpoint did not raise")


def test_quantize_missing_fp32_raises():
    try:
        expmod.quantize_int8("/tmp/does_not_exist_cycle36.onnx",
                             "/tmp/does_not_exist_cycle36_int8.onnx")
    except FileNotFoundError:
        return
    raise AssertionError("missing FP32 model did not raise")


def test_verify_missing_model_raises():
    try:
        expmod.verify_pair("/tmp/does_not_exist_cycle36.onnx",
                           "/tmp/does_not_exist_cycle36_int8.onnx")
    except FileNotFoundError:
        return
    raise AssertionError("missing model did not raise")


def test_write_sidecar():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "segment_unet.onnx")
        sidecar = expmod.write_sidecar(out, tag="cycle36-test")
        with open(sidecar) as f:
            data = json.load(f)
        assert data["classes"][1] == "back hair", data["classes"]
        assert data["input_size"] == 192, data["input_size"]
        assert data["tag"] == "cycle36-test", data["tag"]
        assert len(data["classes"]) == 17, len(data["classes"])


def test_quantize_tiny_matmul_model():
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as d:
        fp32 = _tiny_matmul_model(os.path.join(d, "tiny.onnx"))
        int8 = os.path.join(d, "tiny_int8.onnx")
        before, after = expmod.quantize_int8(fp32, int8)
        assert os.path.exists(int8), "INT8 output missing"
        # No size assertion on the toy: a 4x4 weight matrix is 64 bytes
        # FP32, and the scale/zero-point tensors + Q/DQ nodes cost more
        # than they save. The size win is a real-model property --
        # measured on the shipped U-Net: 474,478 -> 167,931 bytes.
        assert before == os.path.getsize(fp32), "FP32 size misreported"
        sess = ort.InferenceSession(
            int8, sess_options=expmod.fp32_session_options(),
            providers=["CPUExecutionProvider"])
        x = np.ones((1, 4), dtype=np.float32)
        y = sess.run(None, {"x": x})[0]
        assert y.shape == (1, 4), y.shape
        assert np.isfinite(y).all(), "non-finite INT8 output"


def test_verify_pair_tiny_model():
    with tempfile.TemporaryDirectory() as d:
        fp32 = _tiny_matmul_model(os.path.join(d, "tiny.onnx"))
        int8 = os.path.join(d, "tiny_int8.onnx")
        expmod.quantize_int8(fp32, int8)
        report = expmod.verify_pair(fp32, int8, seed=0, size=4)
        assert 0.0 <= report["agreement"] <= 1.0, report
        assert report["max_abs_diff"] >= 0.0, report
        assert report["mean_abs_diff"] <= report["max_abs_diff"], report
        assert report["shape"] == [1, 4], report["shape"]
        # Weight-only INT8 on a 4-wide toy stays close to FP32.
        assert report["max_abs_diff"] < 0.5, report


def test_quantize_copies_fp32_sidecar():
    # Loop cycle 43: the INT8 file must carry its own sidecar (same
    # input_size / tag -- it is a quantization of that FP32 file),
    # and no sidecar is invented when the FP32 has none.
    with tempfile.TemporaryDirectory() as d:
        fp32 = _tiny_matmul_model(os.path.join(d, "tiny.onnx"))
        with open(fp32 + ".json", "w") as f:
            json.dump({"input_size": 192, "tag": "cycle43-test"}, f)
        int8 = os.path.join(d, "tiny_int8.onnx")
        expmod.quantize_int8(fp32, int8)
        with open(int8 + ".json") as f:
            data = json.load(f)
        assert data["tag"] == "cycle43-test", data
        assert data["input_size"] == 192, data
    with tempfile.TemporaryDirectory() as d:
        fp32 = _tiny_matmul_model(os.path.join(d, "tiny.onnx"))
        int8 = os.path.join(d, "tiny_int8.onnx")
        expmod.quantize_int8(fp32, int8)
        assert not os.path.exists(int8 + ".json"), "sidecar invented"


def test_parse_args_defaults():
    args = expmod._parse_args([])
    assert args.export is False and args.quantize is False
    assert args.verify is False and args.seed == 0 and args.size == 192
    assert args.fp32.endswith("segment_unet.onnx"), args.fp32


def test_main_noop_returns_zero():
    # No flags -> prints the hint and returns 0 (no files touched).
    assert expmod.main([]) == 0




def test_checkpoint_classes_head_width():
    # Cycle 5350 (item 6 step 8): export must read the
    # checkpoint head width -- a student-v2 (20) checkpoint
    # in a 17-class UNet died on shape mismatch, and its
    # sidecar must carry the 20 names split.py validates.
    import torch

    v2 = {"head.weight": torch.zeros(20, 4, 1, 1)}
    names = expmod.checkpoint_classes(v2)
    assert len(names) == 20
    assert names[17:] == ["bottomwear", "eyewear", "headwear"]
    v1 = {"head.weight": torch.zeros(17, 4, 1, 1)}
    assert len(expmod.checkpoint_classes(v1)) == 17
    for bad in ({}, {"head.weight": torch.zeros(19, 4, 1, 1)}):
        try:
            expmod.checkpoint_classes(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("bad head width accepted")
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "candidate.onnx")
        sidecar = expmod.write_sidecar(out, tag="v2-test",
                                       classes=names)
        with open(sidecar) as f:
            data = json.load(f)
        assert data["classes"] == names


def test_shipped_export_guard_refuses_unjudged_v2():
    # A v2 candidate may export to a candidate path freely,
    # but overwriting the shipped model without an eligible
    # promotion verdict is refused before any file is
    # written (the shipped model must stay byte-identical).
    import hashlib

    import torch

    shipped = expmod.SHIPPED_FP32
    with open(shipped, "rb") as f:
        before = hashlib.sha256(f.read()).hexdigest()
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "student_v2.pt")
        torch.save({"head.weight": torch.zeros(20, 4, 1, 1)},
                   ckpt)
        for tag in (None, "no_such_round_5350"):
            try:
                expmod.export_fp32(ckpt, shipped, tag=tag)
            except ValueError:
                pass
            else:
                raise AssertionError(
                    "unjudged v2 shipped export allowed")
    with open(shipped, "rb") as f:
        after = hashlib.sha256(f.read()).hexdigest()
    assert before == after


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
