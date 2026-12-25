"""Export the trained AMVCharSplit U-Net to ONNX (FP32) and INT8.

PLAN_v08 Step 5, the last remaining export item: the split pipeline
reads ``amvcharsplit/models/segment_unet.onnx`` (see
``amvcharsplit.split.model_classmap``), and ``training/train_unet.py
--export_onnx`` writes the FP32 graph -- but there was no INT8 path
at all, and the FP32 export itself was broken in this venv because
the ``onnx`` package was missing (requirements.txt listed only
``onnxruntime``; ``torch.onnx.export`` needs ``onnx``). This module
is the single export entry point:

- ``export_fp32(checkpoint, out, tag)`` -- load a ``.pt`` state dict
  into the ``train_unet.UNet`` and export FP32 ONNX with the same
  settings train_unet.py uses (opset 13, dynamic h/w axes, input
  ``"input"``, output ``"logits"``), plus the ``.json`` sidecar
  (classes / input_size / tag) that ``model_classmap`` reads.
- ``quantize_int8(fp32_path, out_path)`` -- onnxruntime dynamic
  (weight-only) quantization, QInt8, over MatMul / Gemm / Conv /
  ConvTranspose. Measured on the shipped round-4 model (cycle 36):
  474,478 -> 167,931 bytes (2.83x smaller); argmax agreement vs
  FP32 95.5% on random RGBA input (a pessimistic probe -- real
  inputs are structured, not noise), mean |logit| diff 0.077.
- ``verify_pair(fp32_path, int8_path, seed, size)`` -- run both
  graphs in memory-frugal ORT sessions on the same random input
  and report argmax agreement + logit diffs, so a quantized model
  is never adopted blind.

All heavy imports (torch, onnx, onnxruntime) are lazy, inside the
functions that need them, so importing this module stays cheap and
the test suite does not pay for torch. The INT8 file IS wired into
``split.py`` (loop cycle 43): ``split._segment_model_path`` prefers
it with FP32 fallback and a staleness guard, on the cycle-38
real-image evidence (argmax agreement 0.96-0.99, mean mIoU delta
-0.013, inside val-sample noise). ``quantize_int8`` carries the FP32
sidecar along to the INT8 file so it stays self-describing; when a
training round ships a new FP32 it must re-export INT8, or the
staleness guard falls back to FP32.

Student-v2 (20-class) checkpoints export with their own
sidecar class list (head width decides, cycle 5350); a v2
export over the shipped model path must pass
distill.promotion_judge (scorecard vs round4 baseline)
or it is refused with reasons -- candidate exports to
any other path are unguarded.

Usage:
  python -m training.export_onnx --checkpoint training/checkpoints/round4.pt
  python -m training.export_onnx --quantize --verify
      --fp32 amvcharsplit/models/segment_unet.onnx
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Op types whose weights dynamic quantization can shrink. The U-Net
# is almost entirely Conv / ConvTranspose, so those two carry the
# size win; MatMul / Gemm are included for completeness.
QUANT_OP_TYPES = ["MatMul", "Gemm", "Conv", "ConvTranspose"]


def fp32_session_options():
    """Memory-frugal ORT options (same as split.model_classmap)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return opts


SHIPPED_FP32 = os.path.join(
    ROOT, "amvcharsplit", "models", "segment_unet.onnx")


def write_sidecar(out_path, tag=None, classes=None):
    """Write the ``<model>.json`` sidecar split.py reads.

    classes defaults to the v1 list; a student-v2 export
    must pass its 20 names or split.py's sidecar guard
    (cycle 5347) refuses the model as mislabelled.
    """
    sys.path.insert(0, ROOT)
    from training.train_unet import CLASS_NAMES, IMG

    sidecar = out_path + ".json"
    with open(sidecar, "w") as f:
        json.dump({"classes": classes or CLASS_NAMES,
                   "input_size": IMG, "tag": tag}, f, indent=2)
    return sidecar


def checkpoint_classes(state):
    """Class names from a checkpoint's head width.

    Queue item 6 step 8: export used to build UNet()
    (17-class) unconditionally, so a student-v2 (20)
    checkpoint died on load_state_dict shape mismatch --
    and train_unet --export-onnx bypassed this module
    and overwrote the shipped model with no verdict at
    all.  Unknown widths raise, never guess.
    """
    sys.path.insert(0, ROOT)
    from training.train_unet import class_setup

    head = state.get("head.weight") if hasattr(
        state, "get") else None
    if head is None:
        raise ValueError("checkpoint has no head.weight -- "
                         "not a train_unet checkpoint")
    names, _w = class_setup(int(head.shape[0]))
    return names


def _promotion_guard(out, tag, classes):
    """Refuse a v2 export over the shipped model unjudged.

    Exporting a 20-class candidate anywhere else (a
    candidate path beside its checkpoint) is always
    allowed; replacing amvcharsplit/models/
    segment_unet.onnx requires distill.promotion_judge
    eligible on training/scorecards/unet_<tag>.json vs
    the shipped round4 baseline.  v1 exports keep the
    legacy path (re-exporting the shipped round itself).
    """
    if len(classes) != 20:
        return
    if os.path.abspath(out) != os.path.abspath(SHIPPED_FP32):
        return
    if not tag:
        raise ValueError(
            "student-v2 export over the shipped model "
            "needs --tag naming its scorecard for the "
            "promotion judge")
    sys.path.insert(0, ROOT)
    from amvcharsplit.distill import promotion_judge

    cards = os.path.join(ROOT, "training", "scorecards")
    cand_path = os.path.join(cards, f"unet_{tag}.json")
    base_path = os.path.join(cards, "unet_round4.json")
    for path in (cand_path, base_path):
        if not os.path.isfile(path):
            raise ValueError(
                f"promotion judge: scorecard missing: "
                f"{path} -- refusing to overwrite the "
                "shipped model unscored")
    with open(cand_path) as f:
        candidate = json.load(f)
    with open(base_path) as f:
        baseline = json.load(f)
    verdict = promotion_judge(candidate, baseline)
    if verdict["verdict"] != "eligible":
        raise ValueError(
            "promotion judge withholds shipped-model "
            "export: " + "; ".join(verdict["reasons"]))


def export_fp32(checkpoint, out, tag=None):
    """Export a ``.pt`` U-Net checkpoint to FP32 ONNX + sidecar.

    Head width decides v1 (17) vs student-v2 (20); the
    sidecar carries the matching class list.  A v2
    export over the shipped model path must first pass
    the promotion judge (see _promotion_guard).
    Raises FileNotFoundError if the checkpoint is missing (checked
    before torch is imported, so the error stays cheap).
    """
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    import torch

    sys.path.insert(0, ROOT)
    from training.train_unet import IMG, UNet

    state = torch.load(checkpoint, map_location="cpu")
    classes = checkpoint_classes(state)
    _promotion_guard(out, tag, classes)
    model = UNet(nclass=len(classes))
    model.load_state_dict(state)
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 4, IMG, IMG), out,
                      input_names=["input"], output_names=["logits"],
                      opset_version=13, dynamo=False,
                      dynamic_axes={"input": {2: "h", 3: "w"},
                                    "logits": {2: "h", 3: "w"}})
    write_sidecar(out, tag=tag, classes=classes)
    return out


def quantize_int8(fp32_path, out_path):
    """Dynamic (weight-only) QInt8 quantization of an FP32 ONNX model.

    Returns (fp32_bytes, int8_bytes). Raises FileNotFoundError if the
    FP32 model is missing. The FP32 sidecar (``<fp32>.json``, classes
    / input_size / tag) is copied to ``<int8>.json`` when present, so
    the INT8 file is self-describing -- split.py reads the chosen
    model's sidecar first.
    """
    if not os.path.exists(fp32_path):
        raise FileNotFoundError(f"FP32 model not found: {fp32_path}")
    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(os.path.dirname(os.path.abspath(out_path)),
                exist_ok=True)
    quantize_dynamic(model_input=fp32_path, model_output=out_path,
                     weight_type=QuantType.QInt8,
                     op_types_to_quantize=QUANT_OP_TYPES)
    fp32_sidecar = fp32_path + ".json"
    if os.path.exists(fp32_sidecar):
        import shutil

        shutil.copyfile(fp32_sidecar, out_path + ".json")
    return os.path.getsize(fp32_path), os.path.getsize(out_path)


def _input_array(sess, seed, size):
    """Random RGBA input matching a session's declared input shape.

    Dynamic (symbolic/string) dims become ``size`` for h/w and 1 for
    batch; fixed dims are honoured.
    """
    import numpy as np

    shape = sess.get_inputs()[0].shape
    dims = []
    for i, d in enumerate(shape):
        if isinstance(d, int):
            dims.append(d)
        elif i in (2, 3):
            dims.append(size)
        else:
            dims.append(1)
    rng = np.random.default_rng(seed)
    return rng.random(tuple(dims), dtype=np.float32)


def verify_pair(fp32_path, int8_path, seed=0, size=192):
    """Run both graphs on the same random input; report agreement.

    Returns {"agreement", "max_abs_diff", "mean_abs_diff", "shape"}.
    Raises FileNotFoundError if either model is missing.
    """
    import numpy as np
    import onnxruntime as ort

    for p in (fp32_path, int8_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"model not found: {p}")
    sess32 = ort.InferenceSession(fp32_path,
                                  sess_options=fp32_session_options(),
                                  providers=["CPUExecutionProvider"])
    sess8 = ort.InferenceSession(int8_path,
                                 sess_options=fp32_session_options(),
                                 providers=["CPUExecutionProvider"])
    name = sess32.get_inputs()[0].name
    x = _input_array(sess32, seed, size)
    y32 = sess32.run(None, {name: x})[0]
    y8 = sess8.run(None, {name: x})[0]
    if y32.shape != y8.shape:
        raise ValueError(f"shape mismatch: {y32.shape} vs {y8.shape}")
    return {
        "agreement": float((y32.argmax(1) == y8.argmax(1)).mean()),
        "max_abs_diff": float(np.abs(y32 - y8).max()),
        "mean_abs_diff": float(np.abs(y32 - y8).mean()),
        "shape": [int(d) for d in y32.shape],
    }


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Export the AMVCharSplit U-Net to ONNX (FP32) "
                    "and optionally quantize to INT8.")
    p.add_argument("--checkpoint", default=os.path.join(
        ROOT, "training", "checkpoints", "round4.pt"),
        help="U-Net .pt checkpoint for the FP32 export")
    p.add_argument("--fp32", default=os.path.join(
        ROOT, "amvcharsplit", "models", "segment_unet.onnx"),
        help="FP32 ONNX path (export destination / quantize source)")
    p.add_argument("--int8-out", default=None,
                   help="INT8 output path (default: <fp32 stem>_int8.onnx)")
    p.add_argument("--tag", default=None, help="tag for the sidecar")
    p.add_argument("--export", action="store_true",
                   help="run the FP32 export from --checkpoint")
    p.add_argument("--quantize", action="store_true",
                   help="quantize --fp32 to INT8")
    p.add_argument("--verify", action="store_true",
                   help="compare FP32 vs INT8 on random input")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=192)
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    int8_path = args.int8_out or args.fp32.replace(".onnx", "_int8.onnx")
    if args.export:
        export_fp32(args.checkpoint, args.fp32, tag=args.tag)
        print(f"FP32 exported -> {args.fp32} "
              f"({os.path.getsize(args.fp32)} bytes)")
    if args.quantize:
        before, after = quantize_int8(args.fp32, int8_path)
        print(f"INT8 quantized -> {int8_path} "
              f"({before} -> {after} bytes, {before / after:.2f}x)")
    if args.verify:
        report = verify_pair(args.fp32, int8_path,
                             seed=args.seed, size=args.size)
        print(f"verify: argmax agreement {report['agreement']:.4f}, "
              f"max |logit| diff {report['max_abs_diff']:.4f}, "
              f"mean |logit| diff {report['mean_abs_diff']:.4f}")
    if not (args.export or args.quantize or args.verify):
        print("nothing to do: pass --export, --quantize and/or --verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
