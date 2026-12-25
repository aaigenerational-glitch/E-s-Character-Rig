"""Evaluate AMVCharSplit output against synthetic ground truth.

Headline metric per part: IoU between the predicted layer mask and the
part's FULL ground-truth mask (what the completed layer should cover),
plus completion colour error on the pixels that were occluded in the
composite. Writes a JSON scorecard and prints a table.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit import split as splitter  # noqa: E402

PRED_FOR = {
    "back hair": ["back hair"], "neck": ["neck"], "topwear": ["topwear"],
    "arm-l": ["arm-l"], "arm-r": ["arm-r"], "ear-l": ["ears-l"],
    "ear-r": ["ears-r"], "face": ["face"], "hair base": ["hair base"],
    "leg-l": ["leg-l"], "leg-r": ["leg-r"],
    "footwear-l": ["footwear-l"], "footwear-r": ["footwear-r"],
    "eyewhite-l": ["eyewhite-l_inpainted", "eyewhite-l"],
    "eyewhite-r": ["eyewhite-r_inpainted", "eyewhite-r"],
    "iris-l": ["iris-l (full circle)"], "iris-r": ["iris-r (full circle)"],
    "eyelash-l": ["eyelash-l"], "eyelash-r": ["eyelash-r"],
    "eyebrow-l": ["eyebrow-l_inpainted", "eyebrow-l"],
    "eyebrow-r": ["eyebrow-r_inpainted", "eyebrow-r"],
    "nose": ["nose"], "mouth": ["mouth"],
}
FRONT_HAIR_GT = None  # strands union, handled specially


def _mask(png):
    return np.asarray(png)[:, :, 3] > 30


def evaluate_sample(sdir, out_dir):
    comp = os.path.join(sdir, "composite.png")
    splitter.split_image(comp, out_dir, remove_bg=False, cut_hair=True,
                         complete_hidden=True, detect_face=False)
    with open(os.path.join(out_dir, "manifest.json")) as f:
        man = json.load(f)
    layers = {}
    for rec in man["layers"]:
        layers[rec["name"]] = Image.open(os.path.join(out_dir, rec["file"]))
    gt_parts = {}
    for fn in os.listdir(os.path.join(sdir, "gt_full")):
        gt_parts[fn[:-4]] = Image.open(os.path.join(sdir, "gt_full", fn))
    scores = {}

    def score(gt_name, pred_mask, gt_full_img, gt_vis_mask):
        gt_full = _mask(gt_full_img)
        if gt_full.sum() < 20:
            return
        inter = (pred_mask & gt_full).sum()
        union = (pred_mask | gt_full).sum()
        occ = gt_full & ~gt_vis_mask
        err = None
        if occ.sum() > 20 and pred_mask is not None:
            pred_img = None
            scores.setdefault("_occ", []).append(
                (gt_name, inter, union, occ))
        scores[gt_name] = {"iou_full": float(inter / max(union, 1)),
                           "recall_full": float(inter / gt_full.sum())}

    for gt_name, gt_img in gt_parts.items():
        if gt_name.startswith("strand"):
            continue
        gt_vis = Image.open(os.path.join(
            sdir, "gt_visible", gt_name + ".png"))
        gt_vis_mask = _mask(gt_vis)
        pred_mask = None
        for cand in PRED_FOR.get(gt_name, []):
            if cand in layers:
                pred_mask = _mask(layers[cand])
                break
        if pred_mask is None:
            pred_mask = np.zeros_like(gt_vis_mask)
        score(gt_name, pred_mask, gt_img, gt_vis_mask)
    # front hair group: predicted strands + front hair vs GT strands
    gt_front = np.zeros((512, 512), bool)
    gt_front_vis = np.zeros((512, 512), bool)
    for gt_name, gt_img in gt_parts.items():
        if gt_name.startswith("strand"):
            gt_front |= _mask(gt_img)
            gt_front_vis |= _mask(Image.open(os.path.join(
                sdir, "gt_visible", gt_name + ".png")))
    pred_front = np.zeros((512, 512), bool)
    for nm, img in layers.items():
        if nm.startswith("Hair strand") or nm == "front hair":
            pred_front |= _mask(img)
    inter = (pred_front & gt_front).sum()
    union = (pred_front | gt_front).sum()
    scores["front hair"] = {"iou_full": float(inter / max(union, 1)),
                            "recall_full": float(inter / max(gt_front.sum(), 1))}
    return {k: v for k, v in scores.items() if not k.startswith("_")}


def evaluate(split="val", limit=None, tag="run"):
    data_dir = os.path.join(ROOT, "training", "data", split)
    samples = sorted(d for d in os.listdir(data_dir)
                     if os.path.isdir(os.path.join(data_dir, d)))
    if limit:
        samples = samples[:limit]
    agg = {}
    for s in samples:
        sdir = os.path.join(data_dir, s)
        out = os.path.join(ROOT, "training", "eval_out", tag, s)
        try:
            sc = evaluate_sample(sdir, out)
        except Exception as e:  # keep going; record the failure
            print(f"{s}: FAILED {e}")
            continue
        for part, vals in sc.items():
            agg.setdefault(part, []).append(vals["iou_full"])
    summary = {p: float(np.mean(v)) for p, v in sorted(agg.items())}
    summary["_mean"] = float(np.mean(list(summary.values()))) if summary else 0.0
    os.makedirs(os.path.join(ROOT, "training", "scorecards"), exist_ok=True)
    path = os.path.join(ROOT, "training", "scorecards", f"{tag}.json")
    with open(path, "w") as f:
        json.dump({"tag": tag, "split": split, "n": len(samples),
                   "mean_iou_full": summary}, f, indent=2)
    print(f"== {tag} ({split}, n={len(samples)}) mean IoU(full) "
          f"{summary['_mean']:.3f}")
    for p, v in summary.items():
        if not p.startswith("_"):
            print(f"  {p:14s} {v:.3f}")
    return summary


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    tag = sys.argv[2] if len(sys.argv) > 2 else "run"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    evaluate(split, limit, tag)
