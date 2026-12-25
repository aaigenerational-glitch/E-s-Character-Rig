"""Clean/redraw line-extraction judge (queue item 4, step 1).

Queue item 4 builds the clean/redraw stage: line
extraction, trapped-ball cel regions, palette-band flat
fill, line-stub continuation, AnimeLaMa ROI residual only
(research-refresh-2026-12-19.md).  The named line sources
are MangaLineExtraction ONNX (MIT lineage, ~86 MB fp16)
and TEED-class cheap edge priors; neither is vendored
here yet, so this step lands the classical local prior
and the measurement ruler any learned extractor must
beat on the stored baselines.

Crop-level defect found this cycle: there is no line
layer at all, and the naive global-luminance line test
the cel stage uses per layer cannot work canvas-wide --
the schoolgirl palette is dark fill (median luminance
75 inside the silhouette; skirt/hair/topwear are mostly
lum<=70, so "dark" is fill, not line), while the sheet
is pale (only 96px at lum<=70; its real lines sit at
lum 80-100).  A blackhat transform (grey closing minus
source: dark valleys narrower than the kernel) separates
structural line from dark fill on both: full-body k=5,
threshold 45 gives 13,974px (6.0% of silhouette) tracing
hair strands, dress seams and boot laces in the overlay;
sheet needs k=3 at its 188px canvas height (835px, 9.6%,
outline fragments); schoolgirl k=5/th=45 gives 4,725px
(10.4%).  Kernel is scale-chosen (3 below 400px canvas
height, else 5); threshold 45 luminance units.

The judge extracts the candidate line mask inside the
stored silhouette, censuses it per section (line px,
share, components, dark-fill share), and names:
- dark-fill-not-line: a section mostly lum<=70 whose
  blackhat line share is far below its dark share --
  dark cloth/hair fill a luminance test would eat.
- line-absent / line-present / line-heavy (>=25% of the
  section: feature sections and shading confusion).
- shared-boundary components: line components >=20px
  claimed by >=2 sections -- the boundary line two
  pieces both carry, which clean/redraw must assign to
  one owner or redraw on both plates deliberately.
- double-claimed and outside-silhouette line px.
Judge only: writes linework.json, line_mask.png and an
overlay; creates and moves no layer.  A later apply
step wires a line plate / stub continuation behind a
flag once trapped-ball regions exist to receive it.
"""

import json
import os

from .taxonomy import parse_layer_name

LINEWORK_VERSION = 1
BLACKHAT_THRESHOLD = 45.0
DARK_LUM = 70.0
SHARED_MIN_PX = 20
DISCLAIMER = ("candidate structural line from a classical "
              "blackhat prior against source pixels; a "
              "measurement ruler for learned extractors, "
              "NOT recovered line art")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def kernel_for_height(height):
    return 3 if height < 400 else 5


def extract_line_mask(source_rgb, silhouette):
    """Blackhat candidate line inside the silhouette.

    Returns (line_mask, outside_mask, kernel)."""
    import numpy as np
    from scipy import ndimage
    lum = source_rgb.astype(np.float64) @ np.array(
        [0.299, 0.587, 0.114])
    k = kernel_for_height(lum.shape[0])
    blackhat = ndimage.grey_closing(lum, size=(k, k)) - lum
    cand = blackhat >= BLACKHAT_THRESHOLD
    return cand & silhouette, cand & ~silhouette, k, lum


def judge_linework(result_dir, out_dir):
    """Judge candidate line ownership of a stored result.
    Returns the report dict; the result folder is only
    read."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": LINEWORK_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "problems": [], "views": {}}
    try:
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        _write(report, out_dir)
        return report
    source_path = manifest.get("source")
    if not source_path or not os.path.exists(source_path):
        report["problems"].append(
            f"source image missing: {source_path!r}; "
            "linework not judged")
        _write(report, out_dir)
        return report
    source = np.array(Image.open(source_path).convert("RGB"))
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) or not layer.get("file"):
            continue
        try:
            mask = np.array(Image.open(os.path.join(
                result_dir, layer["file"])).convert("RGBA")
            )[:, :, 3] > 10
        except Exception as e:
            report["problems"].append(
                f"{layer.get('name')}: unreadable: {e}")
            continue
        if mask.shape != source.shape[:2]:
            report["problems"].append(
                f"{layer['name']}: canvas {mask.shape} != "
                f"source {source.shape[:2]}")
            continue
        layers[layer["name"]] = mask
    if not layers:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report

    silhouette = np.logical_or.reduce(list(layers.values()))
    line, outside, kernel, lum = extract_line_mask(
        source, silhouette)
    report["kernel"] = kernel
    report["threshold"] = BLACKHAT_THRESHOLD
    report["silhouette_px"] = int(silhouette.sum())
    report["line_px"] = int(line.sum())
    report["line_share"] = round(
        float(line.sum()) / max(1, silhouette.sum()), 4)
    report["outside_line_px"] = int(outside.sum())
    claims = np.zeros(line.shape, dtype=np.int32)
    for mask in layers.values():
        claims += mask
    report["double_claimed_line_px"] = int(
        (line & (claims >= 2)).sum())

    labels, ncomp = ndimage.label(line, np.ones((3, 3), int))
    report["line_components"] = int(ncomp)
    shared = []
    if ncomp:
        sizes = np.bincount(labels.ravel())
        for i in range(1, ncomp + 1):
            if sizes[i] < SHARED_MIN_PX:
                continue
            comp = labels == i
            owners = {name: int((comp & mask).sum())
                      for name, mask in layers.items()}
            owners = {k2: v for k2, v in owners.items() if v}
            if len(owners) >= 2:
                ys, xs = np.nonzero(comp)
                shared.append({
                    "px": int(sizes[i]),
                    "bbox": [int(xs.min()), int(ys.min()),
                             int(xs.max()) + 1,
                             int(ys.max()) + 1],
                    "owners": dict(sorted(
                        owners.items(),
                        key=lambda kv: -kv[1]))})
    shared.sort(key=lambda e: -e["px"])
    report["shared_boundary_components"] = shared[:50]
    report["shared_boundary_count"] = len(shared)
    report["shared_boundary_px"] = sum(
        e["px"] for e in shared)

    views = {}
    for name in layers:
        p = _parse(name)
        if p["base"] is None:
            report["problems"].append(f"{name}: unknown layer")
            continue
        views.setdefault(p["view"] or "single", []).append(name)
    for view, names in sorted(views.items()):
        sections = {}
        for name in sorted(names):
            mask = layers[name]
            total = int(mask.sum())
            line_px = int((line & mask).sum())
            dark_px = int((mask & (lum <= DARK_LUM)).sum())
            line_share = line_px / total if total else 0.0
            dark_share = dark_px / total if total else 0.0
            _, comps = ndimage.label(line & mask,
                                     np.ones((3, 3), int))
            verdicts = []
            if total == 0:
                verdicts.append("empty")
            else:
                if dark_share >= 0.5 and \
                        line_share < 0.5 * dark_share:
                    verdicts.append("dark-fill-not-line")
                if line_share < 0.005:
                    verdicts.append("line-absent")
                elif line_share >= 0.25:
                    verdicts.append("line-heavy")
                else:
                    verdicts.append("line-present")
            sections[name] = {
                "px": total, "line_px": line_px,
                "line_share": round(line_share, 4),
                "dark_share": round(dark_share, 4),
                "line_components": int(comps),
                "verdicts": verdicts}
        report["views"][view] = {
            "verdict": "judged", "sections": sections}

    Image.fromarray((line * 255).astype(np.uint8)).save(
        os.path.join(out_dir, "line_mask.png"))
    overlay = (source.astype(np.float64) * 0.45).astype(
        np.uint8)
    overlay[line] = [255, 0, 255]
    Image.fromarray(overlay).save(
        os.path.join(out_dir, "line_overlay.png"))
    _write(report, out_dir)
    return report


def _write(report, out_dir):
    with open(os.path.join(out_dir, "linework.json"), "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"linework judge: {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    if "line_px" in report:
        lines.append(
            f"kernel {report['kernel']} threshold "
            f"{report['threshold']}: line "
            f"{report['line_px']}px "
            f"({report['line_share']:.1%} of silhouette), "
            f"{report['line_components']} components, "
            f"double-claimed "
            f"{report['double_claimed_line_px']}px, "
            f"outside {report['outside_line_px']}px, "
            f"shared-boundary "
            f"{report['shared_boundary_count']} comps / "
            f"{report['shared_boundary_px']}px")
    for view, v in sorted(report["views"].items()):
        lines.append(f"{view}: {v['verdict']}")
        for name, s in sorted(v["sections"].items()):
            lines.append(
                f"  {name}: {s['px']}px line "
                f"{s['line_px']}px ({s['line_share']:.1%}) "
                f"dark {s['dark_share']:.1%} "
                f"{','.join(s['verdicts'])}")
    return "\n".join(lines)
