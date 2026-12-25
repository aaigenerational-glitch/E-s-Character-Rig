"""Clean/redraw trapped-ball cel-region judge (queue
item 4, step 2).

Queue item 4 builds the clean/redraw stage: line
extraction (step 1, linework.py), trapped-ball cel
regions, palette-band flat fill, line-stub continuation,
AnimeLaMa ROI residual only (research-refresh-2026-12-19
.md: "trapped-ball / leak-resistant region segmentation
gives enclosed cel regions; fill occluded area from the
part's palette bands, then continue boundary lines").

A trapped ball of radius r rolling in the non-line
interior of a section cannot pass a gap narrower than
its diameter, so cel chambers joined only by a 1-2px
break in the line stay separate regions where naive
connected components leak and merge them.  Seeds are
the interior eroded by r; every interior px is then
assigned to a seed by geodesic flood inside the
interior (never across line px).  Interior components
too thin to hold the ball are unseeded px, counted,
never silently assigned to a distant region.

Radius probed on stored copies cycle 5327: r=1 (3px
ball) on all three baselines; r=2 starves thin
sections (full-body front hair 879/943px unseeded,
schoolgirl hair base 2,089px) while barely changing
major-region counts on large pieces, so r=1 is the
ruler until a learned line extractor lands.

Crop-level defects this names (stored measurement,
cycle 5327): schoolgirl skirt is 5 enclosed pleat
chambers (largest 37% of interior, colour spread 1% --
real multi-cel, one palette); schoolgirl face largest
region colour spread 48% and full-body back hair
piece 01 52% -- one region spanning palette bands,
the line leaked or foreign art is baked in, flat fill
from one band would paint over it; full-body back
hair largest region 14% (fused locks/debris, not cel
chambers); back hair pieces 03-06 are single regions
with ~no line -- undivided overdraw plates, not
enclosed cel; full-body front hair 68% unseeded --
feather scraps thinner than the ball.

Verdicts per section: single-cel / multi-cel /
fragmented (largest region <35% of interior) /
colour-leak-suspect (largest region >25% of px far
from its median colour) / unseeded-heavy (>=25%
interior too thin for the ball) / undivided-plate
(single region, line share <0.5%) / no-interior.
Judge only: writes trappedball.json and a region
overlay; creates and moves no layer.  Palette-band
flat fill (step 3) consumes the major regions.
"""

import json
import os
from collections import deque

from .linework import extract_line_mask
from .taxonomy import parse_layer_name

TRAPPEDBALL_VERSION = 1
BALL_RADIUS = 1
MAJOR_MIN_PX = 50
MAJOR_MIN_SHARE = 0.05
FRAGMENTED_TOP = 0.35
LEAK_SPREAD = 0.25
LEAK_COLOUR_DIST = 60.0
UNSEEDED_HEAVY = 0.25
UNDIVIDED_LINE_SHARE = 0.005
DISCLAIMER = ("candidate cel regions from a trapped "
              "ball on the classical blackhat line "
              "prior; a measurement ruler for the "
              "clean/redraw fill, NOT recovered cel art")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def trapped_regions(free, radius=BALL_RADIUS):
    """Label interior px by trapped-ball region.

    Returns (labels, n_seeds); label 0 = unseeded
    interior (too thin for the ball) or non-interior.
    Assignment floods geodesically inside `free`, so a
    region never crosses line px."""
    import numpy as np
    from scipy import ndimage
    if radius:
        seeds = ndimage.binary_erosion(
            free, structure=np.ones((3, 3), bool),
            iterations=radius)
    else:
        seeds = free
    labels, n = ndimage.label(seeds, np.ones((3, 3), int))
    out = np.zeros(free.shape, dtype=np.int32)
    out[seeds] = labels[seeds]
    queue = deque(zip(*np.nonzero(seeds)))
    height, width = free.shape
    while queue:
        y, x = queue.popleft()
        value = out[y, x]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width \
                        and free[ny, nx] \
                        and out[ny, nx] == 0:
                    out[ny, nx] = value
                    queue.append((ny, nx))
    return out, int(n)


def judge_trappedball(result_dir, out_dir):
    """Judge cel regions of a stored result.  Returns
    the report dict; the result folder is only read."""
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": TRAPPEDBALL_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "ball_radius": BALL_RADIUS,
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
            "trapped-ball not judged")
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
    line, _, kernel, _ = extract_line_mask(source,
                                           silhouette)
    report["kernel"] = kernel
    overlay = (source.astype(np.float64) * 0.35).astype(
        np.uint8)
    palette = [(255, 80, 80), (80, 255, 80), (80, 80, 255),
               (255, 255, 80), (80, 255, 255),
               (255, 80, 255), (255, 160, 80),
               (160, 80, 255)]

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
            line_share = line_px / total if total else 0.0
            free = mask & ~line
            free_px = int(free.sum())
            entry = {"px": total, "line_px": line_px,
                     "line_share": round(line_share, 4),
                     "interior_px": free_px,
                     "unseeded_px": 0, "regions": [],
                     "major_regions": 0,
                     "largest_share": 0.0, "verdicts": []}
            if free_px < MAJOR_MIN_PX:
                entry["verdicts"].append("no-interior")
                entry["unseeded_px"] = free_px
                sections[name] = entry
                continue
            labels, n = trapped_regions(free)
            sizes = np.bincount(labels[free].ravel(),
                                minlength=n + 1)
            unseeded = int(sizes[0])
            entry["unseeded_px"] = unseeded
            entry["unseeded_share"] = round(
                unseeded / free_px, 4)
            order = np.argsort(-sizes[1:]) + 1
            major_min = max(MAJOR_MIN_PX,
                            MAJOR_MIN_SHARE * free_px)
            regions = []
            for rank, label in enumerate(order):
                size = int(sizes[label])
                if size < major_min:
                    break
                region = labels == label
                ys, xs = np.nonzero(region)
                colours = source[region].astype(np.float64)
                median = np.median(colours, axis=0)
                dist = np.sqrt(
                    ((colours - median) ** 2).sum(axis=1))
                regions.append({
                    "px": size,
                    "share": round(size / free_px, 4),
                    "bbox": [int(xs.min()), int(ys.min()),
                             int(xs.max()) + 1,
                             int(ys.max()) + 1],
                    "median_colour": [int(round(c))
                                      for c in median],
                    "colour_spread": round(
                        float((dist > LEAK_COLOUR_DIST)
                              .mean()), 4)})
                overlay[region] = palette[
                    rank % len(palette)]
            entry["regions"] = regions
            entry["major_regions"] = len(regions)
            largest = regions[0]["share"] if regions else 0.0
            entry["largest_share"] = largest
            verdicts = []
            if not regions:
                verdicts.append("no-interior")
            elif len(regions) == 1 and largest >= 0.85:
                verdicts.append("single-cel")
                if line_share < UNDIVIDED_LINE_SHARE:
                    verdicts.append("undivided-plate")
            elif len(regions) >= 2:
                verdicts.append("multi-cel")
            else:
                verdicts.append("one-major-plus-minors")
            if regions and largest < FRAGMENTED_TOP:
                verdicts.append("fragmented")
            if regions and regions[0]["colour_spread"] \
                    > LEAK_SPREAD:
                verdicts.append("colour-leak-suspect")
            if unseeded / free_px >= UNSEEDED_HEAVY:
                verdicts.append("unseeded-heavy")
            entry["verdicts"] = verdicts or ["multi-cel"]
            sections[name] = entry
        report["views"][view] = {
            "verdict": "judged", "sections": sections}

    overlay[line] = [255, 0, 255]
    Image.fromarray(overlay).save(
        os.path.join(out_dir, "region_overlay.png"))
    _write(report, out_dir)
    return report


def _write(report, out_dir):
    with open(os.path.join(out_dir, "trappedball.json"),
              "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"trapped-ball judge: {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    if "kernel" in report:
        lines.append(
            f"ball radius {report['ball_radius']} on "
            f"kernel-{report['kernel']} line prior")
    for view, v in sorted(report["views"].items()):
        lines.append(f"{view}: {v['verdict']}")
        for name, s in sorted(v["sections"].items()):
            lines.append(
                f"  {name}: {s['px']}px interior "
                f"{s['interior_px']}px major "
                f"{s['major_regions']} largest "
                f"{s['largest_share']:.1%} unseeded "
                f"{s['unseeded_px']}px "
                f"{','.join(s['verdicts'])}")
    return "\n".join(lines)
