"""Clean/redraw palette-band flat fill (queue item 4,
step 3).

Steps 1-2 landed the line prior (linework.py) and the
trapped-ball cel regions (trappedball.py).  This step
consumes the major regions: each eligible region's
interior px are snapped to that region's own palette
shade bands (celcomplete._palette, <= 5 bands, minor
bands under 4% excluded), so a piece interior reads as
flat cel bands instead of gradient smear.  Line px,
minor regions and unseeded px are byte-identical;
alpha is untouched.  Filled plates are proposals
written under ``out_dir/filled/`` by the judge (the
result folder is only read); ``apply_palette_fill``
(step 3 wiring, cycle 5329) copies validated filled
plates over the written layers behind
``--clean-palette-fill`` (default off).

Crop-level defect this changes (stored probe, cycle
5328): stored piece interiors are not flat cel --
schoolgirl skirt chambers carry 359-485 unique
colours each, full-body skirt's largest region 1,407
unique colours in 52,242px, leg regions 697-903 --
JPEG/gradient noise through what should be one or two
shade bands.  Snapping moves px a mean 5-12 colour
units on eligible regions; that is also exactly what
painted shading looks like, so the fill is a proposal
to crop-inspect, not recovered art.

Withholds, counted, never silently filled:
- sections judged colour-leak-suspect / fragmented /
  unseeded-heavy / undivided-plate / no-interior by
  the trapped-ball judge (a leaked region spanning
  palette bands, a fused/debris section, feather
  scraps thinner than the ball, or a plate with no
  line evidence of chambers);
- feature sections (iris/eyewhite/eyelash/eyebrow/
  nose/mouth/blush/glasses): detail-bearing, band
  snapping flattens the eye gradient and feature
  strokes the head-crop pass recovered;
- individual regions whose px sit far from every
  band (>10% beyond 35 units) or whose mean shift
  exceeds 15 -- gradient/foreign art a flat fill
  would paint over, named per region.
"""

import json
import os
import re

from .celcomplete import (MINOR_BAND_SHARE, _nearest_band_dist,
                          _palette)
from .linework import extract_line_mask
from .taxonomy import parse_layer_name
from .trappedball import (MAJOR_MIN_PX, MAJOR_MIN_SHARE,
                          judge_trappedball, trapped_regions)

PALETTEFILL_VERSION = 1
WITHHOLD_VERDICTS = ("colour-leak-suspect", "fragmented",
                     "unseeded-heavy", "undivided-plate",
                     "no-interior")
FEATURE_BASES = ("iris", "eyewhite", "eyelash", "eyebrow",
                 "nose", "mouth", "blush", "glasses")
FAR_DIST = 35.0
FAR_SHARE_MAX = 0.10
MEAN_SHIFT_MAX = 15.0
DISCLAIMER = ("palette-band flat fill proposals from "
              "trapped-ball regions on the classical "
              "blackhat line prior; redrawn proposals, "
              "NOT recovered cel art")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def judge_palette_fill(result_dir, out_dir):
    """Fill eligible major regions of a stored result.

    Writes filled/ plates + palettefill.json under
    ``out_dir``; returns the report dict.  The result
    folder is only read."""
    import numpy as np
    from PIL import Image

    os.makedirs(os.path.join(out_dir, "filled"), exist_ok=True)
    report = {"version": PALETTEFILL_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "problems": [], "views": {}}
    trapped = judge_trappedball(
        result_dir, os.path.join(out_dir, "trappedball"))
    if trapped["problems"]:
        report["problems"].extend(trapped["problems"])
        _write(report, out_dir)
        return report
    with open(os.path.join(result_dir, "manifest.json")) as f:
        manifest = json.load(f)
    source = np.array(Image.open(
        manifest["source"]).convert("RGB"))
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) or not layer.get("file"):
            continue
        name = layer.get("name")
        if name in layers:
            report["problems"].append(
                f"{name}: duplicate layer name; keeping "
                "the first plate")
            continue
        try:
            rgba = np.array(Image.open(os.path.join(
                result_dir, layer["file"])).convert("RGBA"))
        except Exception as e:
            report["problems"].append(
                f"{name}: unreadable: {e}")
            continue
        if rgba.shape[:2] != source.shape[:2]:
            report["problems"].append(
                f"{name}: canvas {rgba.shape[:2]} != "
                f"source {source.shape[:2]}")
            continue
        layers[name] = rgba
    if not layers:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report

    silhouette = np.logical_or.reduce(
        [rgba[:, :, 3] > 10 for rgba in layers.values()])
    line, _, kernel, _ = extract_line_mask(source, silhouette)
    report["kernel"] = kernel
    used_stems = {}

    def stem(name):
        if name not in used_stems:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", name) \
                or "layer"
            candidate, n = base, 2
            while candidate in used_stems.values():
                candidate = f"{base}_{n}"
                n += 1
            used_stems[name] = candidate
        return used_stems[name]

    for view, v in sorted(trapped["views"].items()):
        sections = {}
        for name, judged in sorted(v["sections"].items()):
            rgba = layers.get(name)
            if rgba is None:
                continue
            entry = {"verdicts": judged["verdicts"],
                     "regions": [], "repainted_px": 0,
                     "withheld_px": 0}
            sections[name] = entry
            base = _parse(name)["base"]
            bad = [x for x in WITHHOLD_VERDICTS
                   if x in judged["verdicts"]]
            if base in FEATURE_BASES:
                entry["fill"] = "withheld-feature-section"
                entry["withheld_px"] = judged["interior_px"]
                continue
            if bad:
                entry["fill"] = "withheld-" + bad[0]
                entry["withheld_px"] = judged["interior_px"]
                continue
            mask = rgba[:, :, 3] > 10
            free = mask & ~line
            free_px = int(free.sum())
            if free_px < MAJOR_MIN_PX:
                entry["fill"] = "withheld-no-interior"
                entry["withheld_px"] = free_px
                continue
            labels, n = trapped_regions(free)
            sizes = np.bincount(labels[free].ravel(),
                                minlength=n + 1)
            major_min = max(MAJOR_MIN_PX,
                            MAJOR_MIN_SHARE * free_px)
            out = rgba.copy()
            for label in np.argsort(-sizes[1:]) + 1:
                size = int(sizes[label])
                if size < major_min:
                    break
                region = labels == label
                colours = rgba[:, :, :3][region]
                bands_all = _palette(colours)
                bands = [b for b in bands_all
                         if b[1] >= MINOR_BAND_SHARE] \
                    or bands_all[:1]
                dist, band_idx = _nearest_band_dist(
                    colours, bands)
                far_share = float((dist > FAR_DIST).mean())
                mean_shift = float(dist.mean())
                ys, xs = np.nonzero(region)
                row = {"px": size,
                       "bbox": [int(xs.min()), int(ys.min()),
                                int(xs.max()) + 1,
                                int(ys.max()) + 1],
                       "far_px": int((dist > FAR_DIST).sum()),
                       "far_bbox": (
                           [int(xs[dist > FAR_DIST].min()),
                            int(ys[dist > FAR_DIST].min()),
                            int(xs[dist > FAR_DIST].max()) + 1,
                            int(ys[dist > FAR_DIST].max()) + 1]
                           if (dist > FAR_DIST).any()
                           else None),
                       "bands": [{"rgb": list(c), "share": s}
                                 for c, s in bands],
                       "unique_before": int(len(
                           np.unique(colours, axis=0))),
                       "mean_shift": round(mean_shift, 2),
                       "far_share": round(far_share, 4)}
                entry["regions"].append(row)
                if far_share > FAR_SHARE_MAX \
                        or mean_shift > MEAN_SHIFT_MAX:
                    row["fill"] = "withheld-gradient-or-foreign"
                    entry["withheld_px"] += size
                    continue
                centres = np.array(
                    [b[0] for b in bands], dtype=np.uint8)
                out[:, :, :3][region] = centres[band_idx]
                row["fill"] = "filled"
                row["unique_after"] = int(len(np.unique(
                    out[:, :, :3][region], axis=0)))
                row["changed_px"] = int((dist > 10).sum())
                entry["repainted_px"] += size
            if entry["repainted_px"]:
                # Only filled-region px may differ; line,
                # minor, unseeded and alpha byte-identical.
                assert (out[:, :, 3] == rgba[:, :, 3]).all()
                fname = stem(name) + ".png"
                Image.fromarray(out).save(os.path.join(
                    out_dir, "filled", fname))
                entry["fill"] = "filled"
                entry["filled_file"] = f"filled/{fname}"
            else:
                entry["fill"] = "withheld-all-regions"
        report["views"][view] = {"sections": sections}
    _write(report, out_dir)
    return report


def apply_palette_fill(result_dir):
    """Copy judged filled plates over the written layers.

    Behind ``--clean-palette-fill`` (default off, cycle
    5329).  The judge runs into a temp dir first; a
    judge problem, a filled section with no manifest
    layer, or an alpha mismatch on any filled plate
    applies NOTHING (every plate is validated before
    the first copy).  Withheld sections keep their
    stored colours whole and are counted by reason;
    alpha, line px and section shapes never change --
    only eligible region interiors flatten to their
    own palette bands.  Returns a summary dict;
    ``applied`` False means no file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "filled_sections": {},
               "repainted_px": 0, "withheld_px": 0,
               "withheld": {}, "problems": [],
               "defects": []}
    tmp = tempfile.mkdtemp(prefix="palettefill_")
    try:
        report = judge_palette_fill(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        plan = []  # (name, filled_path, layer_path, entry)
        for view, v in sorted(report["views"].items()):
            for name, entry in sorted(v["sections"].items()):
                if entry.get("fill") == "filled":
                    if name not in files:
                        summary["problems"].append(
                            f"{name}: filled plate has no "
                            "manifest layer; applying nothing")
                        continue
                    plan.append((name,
                                 os.path.join(
                                     tmp, entry["filled_file"]),
                                 os.path.join(result_dir,
                                              files[name]),
                                 entry))
                elif entry.get("withheld_px"):
                    w = summary["withheld"].setdefault(
                        name, {"px": 0, "reasons": []})
                    w["px"] += entry["withheld_px"]
                    reason = entry.get("fill") or "withheld"
                    if reason not in w["reasons"]:
                        w["reasons"].append(reason)
                    summary["withheld_px"] += \
                        entry["withheld_px"]
        if summary["problems"]:
            return summary
        # Validate every plate before copying any: alpha
        # must be byte-identical to the stored layer.
        for name, filled_path, layer_path, entry in plan:
            filled = np.array(Image.open(filled_path)
                              .convert("RGBA"))
            stored = np.array(Image.open(layer_path)
                              .convert("RGBA"))
            if filled.shape != stored.shape or not (
                    filled[:, :, 3] == stored[:, :, 3]).all():
                summary["problems"].append(
                    f"{name}: filled plate alpha/shape "
                    "differs from stored layer; applying "
                    "nothing")
        if summary["problems"]:
            return summary
        for name, filled_path, layer_path, entry in plan:
            shutil.copyfile(filled_path, layer_path)
            summary["filled_sections"][name] = \
                entry["repainted_px"]
            summary["repainted_px"] += entry["repainted_px"]
        summary["applied"] = True
        for name, w in sorted(summary["withheld"].items()):
            summary["defects"].append(
                f"{name}: {w['px']}px withheld "
                f"({', '.join(w['reasons'])}) -- stored "
                "colours kept, not flat-filled")
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write(report, out_dir):
    with open(os.path.join(out_dir, "palettefill.json"),
              "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"palette-band flat fill: {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    for view, v in sorted(report["views"].items()):
        lines.append(f"{view}:")
        for name, s in sorted(v["sections"].items()):
            detail = ""
            filled = [r for r in s["regions"]
                      if r.get("fill") == "filled"]
            if filled:
                detail = " " + "; ".join(
                    f"{r['px']}px bands{len(r['bands'])} "
                    f"uniq{r['unique_before']}->"
                    f"{r['unique_after']} "
                    f"shift{r['mean_shift']}"
                    for r in filled[:4])
            lines.append(
                f"  {name}: {s['fill']} "
                f"repainted {s['repainted_px']}px "
                f"withheld {s['withheld_px']}px"
                f"{detail}")
    return "\n".join(lines)
