"""Head/face crop pass planner (research queue item 3, step 1).

Two-pass decomposition (research-refresh-2026-12-19 queue item 3,
after Qwen-Image-Layered's recursive split and the commercial
splitters' body-pass-then-face-pass workflow): the body pass runs
at full canvas, where a brow is a 2px stroke and the iris scan's
absolute pixel thresholds silently skip small faces (facecascade
audit: eye zone under 200px skipped, brow fallback exits silent).
The second pass must therefore re-judge eyes/brows/lashes/
glasses/mouth inside a head crop, upscaled, with thresholds
relative to the crop.

This module is that pass's framing step, judged on stored layers
(result folder never modified, NOT wired into split yet):

- Per view, the head crop is the square box around the union of
  the face layer and the feature stack (iris/eyewhite/eyelash/
  eyebrow/nose/mouth/blush/glasses), enlarged 1.25x -- the
  framing convention of the MIT anime-face HRNet landmark model
  (square crop of the face box enlarged 1.25x, 256px input;
  research scan 2026-12-20) -- clamped to the canvas, with the
  upscale factor that takes it to a 256px working crop.  Hair
  layers never set the box: stored back/front hair carries
  leg-territory giants, and a box set by them is the full canvas
  again, which is the defect this pass exists to fix.
- Feature zones in crop coordinates: each present feature's
  bbox, plus the brow zone per side (above the eyelash/iris
  bbox, the band a brow stroke must sit in) whether or not a
  brow layer exists, so a missing brow (full-body: none at all;
  schoolgirl: eyebrow-r missing, covered by bangs) is a named
  zone with an owner census, not a silent absence.  The census
  counts which layers claim the brow zone's pixels -- a brow
  fused into front hair or baked into the face plate shows up
  as that layer owning the zone.
- Refusals, never a guessed crop: no face layer in the view
  (sheet front), a face with no iris/eyewhite/eyelash in its
  stack (sheet side: pink hair mass named face), a back view
  (no features expected; any present are phantoms, named), and
  unknown/joined layers (not their own section, pixels
  unaccounted).  A crop smaller than 24px is refused as
  too-small: upscaling it invents strokes.

Outputs under ``out_dir``: ``report.json`` and per-view crop
composites (face grey, features coloured, brow zones outlined)
scaled up nearest-neighbour for per-crop inspection.
"""

import json
import os

from .taxonomy import parse_layer_name

HEADCROP_VERSION = 1
PAD_FACTOR = 1.25
WORKING_PX = 256
MIN_CROP_PX = 24
FEATURE_BASES = ("iris", "eyewhite", "eyelash", "eyebrow",
                 "nose", "mouth", "blush", "glasses")
EYE_BASES = ("iris", "eyewhite", "eyelash")
DISCLAIMER = ("head crop plan from stored footprints; zones are "
              "framing for the crop pass, NOT recovered art")


def _joined(layer):
    constituents = layer.get("combined_from")
    return (isinstance(constituents, list)
            and len({repr(c) for c in constituents}) > 1) \
        or (layer.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))


def _bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


def _square_crop(box, width, height, pad=PAD_FACTOR):
    """Square box around `box` enlarged `pad`x, clamped to canvas.

    Clamping shifts the box back inside where possible so the
    face stays framed; the returned box may be non-square only
    when the canvas itself is smaller than the padded square.
    """
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * pad
    side = min(side, float(max(width, height)))
    nx0 = min(max(cx - side / 2.0, 0.0), max(width - side, 0.0))
    ny0 = min(max(cy - side / 2.0, 0.0), max(height - side, 0.0))
    return [int(round(nx0)), int(round(ny0)),
            int(round(min(nx0 + side, width))),
            int(round(min(ny0 + side, height)))]


def _brow_zone(eye_box, crop):
    """Band around the iris top where the brow stroke must sit:
    iris width widened 35% each side, from one iris-height above
    the iris top to 0.2 iris-heights below it, clamped to the
    crop.  Cycle 5311 crop inspection of the source images
    showed the 5310 band (ending above the eyelash top) sat
    above the actual strokes: full-body brows sit 0.3-0.5
    iris-heights above the iris top, schoolgirl brow-l at the
    iris top itself, and stored eyebrow-l's bbox is a bangs
    mass above the visible stroke."""
    x0, y0, x1, y1 = eye_box
    ew, eh = x1 - x0, max(y1 - y0, 1)
    zone = [int(round(x0 - 0.35 * ew)),
            int(round(y0 - 1.0 * eh)),
            int(round(x1 + 0.35 * ew)),
            int(round(y0 + 0.2 * eh))]
    zone[0] = max(zone[0], crop[0])
    zone[1] = max(zone[1], crop[1])
    zone[2] = min(zone[2], crop[2])
    zone[3] = min(zone[3], crop[3])
    if zone[2] <= zone[0] or zone[3] <= zone[1]:
        return None
    return zone


def plan_head_crop(result_dir, out_dir):
    """Judge stored layers, write the head-crop plan + composites.

    Returns the report dict.  The result folder is only read.
    """
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": HEADCROP_VERSION, "result_dir": result_dir,
              "disclaimer": DISCLAIMER, "problems": [], "views": {}}
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except (OSError, ValueError, TypeError) as e:
        report["problems"].append(f"manifest.json unreadable: {e}")
        _write(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers:
        report["problems"].append("manifest has no layers list")
        _write(report, out_dir)
        return report

    entries = []  # (name, parsed, mask, rgba)
    shape = None
    for layer in layers:
        name = layer.get("name") if isinstance(layer, dict) else None
        if not isinstance(name, str) or not layer.get("file"):
            report["problems"].append(
                f"unusable layer record: {layer!r}")
            continue
        try:
            parsed = parse_layer_name(name)
        except ValueError:
            parsed = {"view": None, "base": None, "side": None,
                      "piece": None, "inpainted": False}
        if parsed["base"] is None:
            report["problems"].append(
                f"{name}: unknown taxonomy class -- not its own "
                "section, pixels unaccounted in this plan")
            continue
        if _joined(layer):
            report["problems"].append(
                f"{name}: combined layer -- a joined piece, not "
                "its own section, pixels unaccounted in this plan")
            continue
        try:
            rgba = np.array(Image.open(
                os.path.join(result_dir, layer["file"])
            ).convert("RGBA"))
        except Exception as e:  # unreadable plate: name, never judge
            report["problems"].append(f"{name}: unreadable: {e}")
            continue
        if shape is None:
            shape = rgba.shape[:2]
        elif rgba.shape[:2] != shape:
            report["problems"].append(
                f"{name}: canvas {rgba.shape[:2]} != {shape}")
            continue
        entries.append((name, parsed, rgba[:, :, 3] > 10, rgba))
    if shape is None:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report
    height, width = shape

    views = {}
    for entry in entries:
        views.setdefault(entry[1]["view"] or "single", []).append(entry)

    for view, ventries in sorted(views.items()):
        vrow = {"verdict": None, "crop": None, "upscale": None,
                "features": {}, "brow_zones": {}, "defects": []}
        report["views"][view] = vrow
        by_base = {}
        for name, parsed, mask, _rgba in ventries:
            by_base.setdefault(
                (parsed["base"], parsed["side"]), []).append(
                (name, parsed, mask))
        features = [(n, p, m) for n, p, m, _ in ventries
                    if p["base"] in FEATURE_BASES and m.any()]
        if view == "back":
            vrow["verdict"] = "refused-back-view"
            for name, _p, _m in features:
                vrow["defects"].append(
                    f"{name}: feature in back view -- phantom, "
                    "no head crop planned")
            continue
        faces = by_base.get(("face", None), [])
        if not faces:
            vrow["verdict"] = "refused-no-face"
            vrow["defects"].append(
                "no face layer in view -- head crop cannot be "
                "framed from features alone")
            continue
        eye_stack = [e for e in features if e[1]["base"] in EYE_BASES]
        if not eye_stack:
            vrow["verdict"] = "refused-no-eye-stack"
            vrow["defects"].append(
                "face with no iris/eyewhite/eyelash in its stack "
                "-- a hair/body mass named face, not a head")
            continue
        union = faces[0][2].copy()
        for _n, _p, mask in features:
            union |= mask
        box = _bbox(union)
        crop = _square_crop(box, width, height)
        if min(crop[2] - crop[0], crop[3] - crop[1]) < MIN_CROP_PX:
            vrow["verdict"] = "refused-too-small"
            vrow["defects"].append(
                f"head crop {crop} under {MIN_CROP_PX}px -- "
                "upscaling it would invent strokes")
            continue
        vrow["verdict"] = "planned"
        vrow["crop"] = crop
        vrow["upscale"] = round(
            WORKING_PX / max(crop[2] - crop[0], crop[3] - crop[1]), 3)
        for name, parsed, mask in features:
            vrow["features"][name] = {
                "px": int(mask.sum()), "bbox": _bbox(mask),
                "in_crop_px": int(mask[crop[1]:crop[3],
                                       crop[0]:crop[2]].sum())}
        for side in ("l", "r"):
            brow = by_base.get(("eyebrow", side), [])
            eye = None
            boxes = {}
            for base in ("eyelash", "iris", "eyewhite"):
                cand = [e for e in by_base.get((base, side), [])
                        if e[2].any()]
                if cand:
                    boxes[base] = _bbox(cand[0][2])
            if boxes:
                # anchor on the iris box itself: stored eyelash
                # bboxes run tall (lashes fused with pocket
                # scraps) and their top sits above the brow
                # stroke on the stored outputs (cycle 5311)
                eye = boxes.get("iris") or boxes.get("eyelash") \
                    or boxes["eyewhite"]
            if eye is None:
                vrow["defects"].append(
                    f"eye-{side}: no eyelash/iris/eyewhite -- "
                    "brow zone cannot be anchored")
                continue
            zone = _brow_zone(eye, crop)
            if zone is None:
                vrow["defects"].append(
                    f"brow-{side}: zone falls outside the crop")
                continue
            owners = {}
            for name, _p, mask, _r in ventries:
                px = int(mask[zone[1]:zone[3], zone[0]:zone[2]].sum())
                if px:
                    owners[name] = px
            vrow["brow_zones"][side] = {
                "zone": zone,
                "brow_present": bool(brow and brow[0][2].any()),
                "owners": dict(sorted(
                    owners.items(), key=lambda kv: -kv[1]))}
            if not vrow["brow_zones"][side]["brow_present"]:
                top = max(owners, key=owners.get) if owners else None
                vrow["defects"].append(
                    f"eyebrow-{side} missing -- brow zone owned "
                    f"mostly by {top!r}; crop pass must recover "
                    "the stroke or name it covered")
        _composite(view, ventries, crop, vrow, out_dir)
    _write(report, out_dir)
    return report


_COLOURS = {"face": (160, 160, 160), "iris": (220, 40, 40),
            "eyewhite": (60, 90, 230), "eyelash": (240, 200, 40),
            "eyebrow": (40, 200, 80), "nose": (240, 130, 40),
            "mouth": (230, 60, 180), "blush": (250, 160, 170),
            "glasses": (200, 40, 220)}


def _composite(view, ventries, crop, vrow, out_dir):
    import numpy as np
    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = crop
    img = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    img[:] = (30, 30, 30)
    for name, parsed, mask, _r in ventries:
        colour = _COLOURS.get(parsed["base"])
        if colour is None:
            continue
        sub = mask[y0:y1, x0:x1]
        img[sub] = colour
    scale = max(1, 512 // max(x1 - x0, y1 - y0))
    out = Image.fromarray(img).resize(
        ((x1 - x0) * scale, (y1 - y0) * scale), Image.NEAREST)
    draw = ImageDraw.Draw(out)
    for side, zone_row in vrow["brow_zones"].items():
        zx0, zy0, zx1, zy1 = zone_row["zone"]
        draw.rectangle([(zx0 - x0) * scale, (zy0 - y0) * scale,
                        (zx1 - x0) * scale - 1,
                        (zy1 - y0) * scale - 1],
                       outline=(40, 255, 120), width=max(1, scale // 2))
    path = os.path.join(out_dir, f"headcrop_{view}.png")
    out.save(path)
    vrow["composite"] = path


def _write(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"head crop plan: {report['result_dir']}",
             report["disclaimer"]]
    for problem in report["problems"]:
        lines.append(f"  problem: {problem}")
    for view, vrow in sorted(report["views"].items()):
        lines.append(f"  {view}: {vrow['verdict']} "
                     f"crop={vrow['crop']} upscale={vrow['upscale']}")
        for side, zone in sorted(vrow["brow_zones"].items()):
            lines.append(
                f"    brow-{side}: present={zone['brow_present']} "
                f"zone={zone['zone']} owners={zone['owners']}")
        for defect in vrow["defects"]:
            lines.append(f"    defect: {defect}")
    return "\n".join(lines)
