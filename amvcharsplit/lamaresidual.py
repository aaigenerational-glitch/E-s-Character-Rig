"""Clean/redraw AnimeLaMa ROI residual judge (queue
item 4, step 5).

Steps 1-4 landed line extraction, trapped-ball cel
regions, palette-band flat fill and line-stub
continuation.  The research queue reserves
AnimeLaMa/manga-LaMa for residual gradients, shine
bands and patterned cloth only -- generic LaMa smears
screentone and flat colour, so flat-cel stays the
default and a learned inpainter may only ever see a
small ROI around px the flat fill cannot honestly
represent.  This judge names those ROIs; it runs no
inference, downloads no weights and uploads nothing.

Licence verdict (fresh scan 2026-12-22, appended to
research-refresh-2026-12-19.md): the manga fine-tune
weights (dreMaz/AnimeMangaInpainting,
lama_large_512px) are declared MIT, the LaMa code
(advimman/lama) Apache-2.0; ONNX conversions exist
at 59-197 MB (INT8/fp16/fp32, dynamic or fixed-512).
Weights are NOT vendored here; a later wiring cycle
must pin a conversion by hash and keep both notices.

Crop-level defect this names (stored probe, cycle
5341): palette fill snaps every eligible region to
its own bands, but px far from every band (>35
units) are shine/gradient/pattern residual the snap
erases.  Full-body arm/topwear regions carry
2.3-8.9% far px (108-430px per region), but the
crop shows diffuse skin/dress shadow gradient, not
a shine stripe: far-px density inside its own bbox
is <=9.7% everywhere stored, so a region-bbox ROI
would redraw the whole torso.  Every schoolgirl
filled region is <=1.9% far (flat-cel sufficient)
and no stored region was withheld-gradient-or-
foreign.  Stored verdict: no safe LaMa ROI exists
on these outputs; only concentrated residual
(density >= 10%, e.g. a shine stripe or pattern
patch) is ever proposed.

Verdicts, counted, never silently proposed:
- lama-roi-candidate: filled region with far_share
  > 2%, >= 20 far px and far-px density >= 10%
  inside the far bbox (concentrated shine/pattern),
  or a region withheld only for mean shift > 15
  with far_share <= 10% and the same density; ROI
  is the far bbox padded max(16px, 25%) and snapped
  outward to a multiple of 8 (ONNX dynamic-shape
  convention), clipped to canvas.
- withheld-diffuse-residual: far_share > 2% but
  density < 10% -- shadow gradient spread over the
  piece; an ROI would redraw the whole piece and
  smear the shading flat-cel bands already name.
- flat-cel-sufficient: filled, far_share <= 2%.
- withheld-residual-too-small: far_share > 2% but
  < 20 far px -- ROI overhead on a speck.
- withheld-far-from-band: far_share > 10% --
  foreign-art suspect; LaMa would paint over it.
- withheld-<section reason>: colour-leak /
  fragmented / undivided / unseeded / feature
  sections from the palette judge -- fused or
  detail-bearing art an inpainter must not redraw.
"""

import json
import os

from .palettefill import FAR_SHARE_MAX, judge_palette_fill

LAMARESIDUAL_VERSION = 1
RESIDUAL_FAR_SHARE = 0.02
MIN_RESIDUAL_PX = 20
MIN_RESIDUAL_DENSITY = 0.10
ROI_PAD_MIN = 16
ROI_PAD_SHARE = 0.25
LICENCE = {
    "weights": "dreMaz/AnimeMangaInpainting "
               "lama_large_512px, declared MIT",
    "code": "advimman/lama, Apache-2.0",
    "onnx_conversions_mb": "59-197 (INT8/fp16/fp32)",
    "vendored": False,
    "note": "judge only: no download, no inference, "
            "no upload; pin hash + keep both notices "
            "before any wiring",
}
DISCLAIMER = ("AnimeLaMa ROI residual proposals from "
              "palette-band far px; named ROIs only, "
              "no inpainting run, NOT redrawn art")


def residual_density(row):
    """Far px per px of their own bbox (0 if none)."""
    fb = row.get("far_bbox")
    far_px = row.get("far_px") or 0
    if not fb or not far_px:
        return 0.0
    area = max(1, (fb[2] - fb[0]) * (fb[3] - fb[1]))
    return far_px / area


def classify_region(row):
    """Verdict for one palette-fill region row."""
    far_share = row.get("far_share") or 0.0
    far_px = row.get("far_px")
    if far_px is None:
        far_px = round(far_share * (row.get("px") or 0))
    if far_share > FAR_SHARE_MAX:
        return "withheld-far-from-band"
    if far_share <= RESIDUAL_FAR_SHARE and \
            row.get("fill") != \
            "withheld-gradient-or-foreign":
        return "flat-cel-sufficient"
    if far_px < MIN_RESIDUAL_PX:
        return "withheld-residual-too-small"
    if residual_density(row) < MIN_RESIDUAL_DENSITY:
        return "withheld-diffuse-residual"
    return "lama-roi-candidate"


def roi_for_bbox(bbox, canvas_w, canvas_h):
    """Padded, multiple-of-8 ROI around a region bbox
    ([x0, y0, x1, y1] exclusive), clipped to canvas."""
    x0, y0, x1, y1 = bbox
    pad_x = max(ROI_PAD_MIN,
                round(ROI_PAD_SHARE * (x1 - x0)))
    pad_y = max(ROI_PAD_MIN,
                round(ROI_PAD_SHARE * (y1 - y0)))
    rx0 = max(0, x0 - pad_x)
    ry0 = max(0, y0 - pad_y)
    rx1 = min(canvas_w, x1 + pad_x)
    ry1 = min(canvas_h, y1 + pad_y)
    rx0 -= rx0 % 8
    ry0 -= ry0 % 8
    rx1 = min(canvas_w, rx1 + (-rx1) % 8)
    ry1 = min(canvas_h, ry1 + (-ry1) % 8)
    return [rx0, ry0, rx1, ry1]


def judge_lama_residual(result_dir, out_dir):
    """Name LaMa ROI candidates on a stored result.

    Writes lamaresidual.json + overlay.png under
    ``out_dir``; returns the report dict.  The result
    folder is only read."""
    import numpy as np
    from PIL import Image, ImageDraw

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": LAMARESIDUAL_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "licence": LICENCE,
              "problems": [], "views": {},
              "candidate_px": 0, "candidate_rois": 0,
              "withheld_px": 0}
    palette = judge_palette_fill(
        result_dir, os.path.join(out_dir, "palettefill"))
    if palette["problems"]:
        report["problems"].extend(palette["problems"])
        _write(report, out_dir)
        return report
    with open(os.path.join(result_dir, "manifest.json")) as f:
        manifest = json.load(f)
    source = Image.open(manifest["source"]).convert("RGB")
    canvas_w, canvas_h = source.size
    overlay = source.copy()
    draw = ImageDraw.Draw(overlay)

    for view, v in sorted(palette["views"].items()):
        sections = {}
        for name, judged in sorted(v["sections"].items()):
            entry = {"fill": judged.get("fill"),
                     "regions": [], "candidate_px": 0,
                     "withheld_px": 0}
            sections[name] = entry
            if not judged["regions"]:
                entry["verdict"] = (
                    "withheld-" + str(judged.get("fill"))
                    .removeprefix("withheld-"))
                entry["withheld_px"] = \
                    judged.get("withheld_px") or 0
                report["withheld_px"] += entry["withheld_px"]
                continue
            for row in judged["regions"]:
                verdict = classify_region(row)
                out_row = {
                    "px": row["px"], "bbox": row.get("bbox"),
                    "far_px": row.get("far_px"),
                    "far_share": row.get("far_share"),
                    "far_bbox": row.get("far_bbox"),
                    "density": round(
                        residual_density(row), 4),
                    "mean_shift": row.get("mean_shift"),
                    "fill": row.get("fill"),
                    "verdict": verdict}
                if verdict == "lama-roi-candidate":
                    roi = roi_for_bbox(row["far_bbox"],
                                       canvas_w, canvas_h)
                    out_row["roi"] = roi
                    out_row["roi_px"] = ((roi[2] - roi[0])
                                         * (roi[3] - roi[1]))
                    entry["candidate_px"] += row["far_px"] or 0
                    report["candidate_px"] += row["far_px"] or 0
                    report["candidate_rois"] += 1
                    draw.rectangle(
                        [roi[0], roi[1], roi[2] - 1, roi[3] - 1],
                        outline=(255, 0, 255), width=3)
                    b = row["far_bbox"]
                    draw.rectangle(
                        [b[0], b[1], b[2] - 1, b[3] - 1],
                        outline=(255, 0, 255), width=1)
                elif verdict.startswith("withheld-"):
                    entry["withheld_px"] += row["px"]
                    report["withheld_px"] += row["px"]
                else:
                    b = row.get("bbox")
                    if b:
                        draw.rectangle(
                            [b[0], b[1], b[2] - 1, b[3] - 1],
                            outline=(0, 200, 200), width=1)
                entry["regions"].append(out_row)
            entry["verdict"] = (
                "lama-roi-candidate"
                if any(r["verdict"] == "lama-roi-candidate"
                       for r in entry["regions"])
                else "flat-cel-sufficient"
                if all(r["verdict"] == "flat-cel-sufficient"
                       for r in entry["regions"])
                else "withheld-diffuse-residual"
                if any(r["verdict"] ==
                       "withheld-diffuse-residual"
                       for r in entry["regions"])
                else "withheld")
        report["views"][view] = {"sections": sections}
    overlay.save(os.path.join(out_dir, "overlay.png"))
    _write(report, out_dir)
    return report


def _write(report, out_dir):
    with open(os.path.join(out_dir, "lamaresidual.json"),
              "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"AnimeLaMa ROI residual: "
             f"{report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    for view, v in sorted(report["views"].items()):
        lines.append(f"{view}:")
        for name, s in sorted(v["sections"].items()):
            detail = ""
            cand = [r for r in s["regions"]
                    if r["verdict"] == "lama-roi-candidate"]
            if cand:
                detail = " " + "; ".join(
                    f"far{r['far_px']}px/"
                    f"{r['far_share']:.1%} roi{r['roi']}"
                    for r in cand)
            lines.append(
                f"  {name}: {s['verdict']} "
                f"candidate {s['candidate_px']}px "
                f"withheld {s['withheld_px']}px{detail}")
    lines.append(
        f"total: {report['candidate_rois']} ROIs, "
        f"{report['candidate_px']} residual px, "
        f"{report['withheld_px']} withheld px")
    return "\n".join(lines)
