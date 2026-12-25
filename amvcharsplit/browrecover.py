"""Brow-stroke recovery judge (research queue item 3, step 2).

Inside the head crop planned by headcrop.plan_head_crop, judge
each brow zone against the SOURCE image: the stored face plate
is blank (cycle 5311 probe: uniform skin median, zero dark px
in either stored brow zone), so a missing brow's stroke can
only be recovered from source pixels, never from stored layers.

A candidate stroke is a dark horizontal run in the zone --
source luminance at least 70 below the face plate's median
luminance, not claimed by any non-face layer (hair, glasses,
eyelash, an existing brow) -- extracted by horizontal opening
so vertical hair strands fused to the stroke do not swallow
it, then judged by shape: width at least 8px, height at most
max(4, 0.3 zone height), aspect at least 2.  Verdicts, never
a guessed brow:

- present: a brow layer exists and no candidate sits mostly
  outside it.
- stored-brow-suspect: a brow layer exists but a candidate
  stroke sits mostly outside it (schoolgirl eyebrow-l is a
  bangs mass above the visible stroke, cycle 5311 zoom).
- recoverable / recoverable-partial: exactly one candidate
  for a missing brow; partial when its width is under 0.6
  iris widths (the rest is under hair).
- ambiguous: more than one candidate (hair-strand tip rows
  read as strokes); all named, none chosen.
- covered-by-hair: no candidate and hair layers claim at
  least 40% of the zone -- name it covered, do not invent.
- no-stroke-found: no candidate and the zone is not
  hair-covered.

``apply_brow_recovery`` (queue item 3 step 3, cycle 5312)
creates the missing eyebrow layer from a recoverable /
recoverable-partial candidate -- source colours at the
candidate mask, its own section, parent face, canonical
eyebrow z -- and withholds every other verdict counted:
present / stored-brow-suspect (a stored brow is never
replaced or duplicated), ambiguous, covered-by-hair and
no-stroke-found create nothing.  The candidate is the
opened stroke core the judge measured, not a redrawn full
brow: a partial verdict ships a partial piece, named as
such, never completed by guesswork.  Wired into split
behind --clean-brows (default off).
"""

import json
import os

from .headcrop import plan_head_crop
from .taxonomy import parse_layer_name

BROWRECOVER_VERSION = 1
DARK_DROP = 70
COVERED_HAIR_FRAC = 0.4
DISCLAIMER = ("brow candidates from source pixels in the planned "
              "brow zone; proposals for inspection, NOT "
              "recovered layers")


def _candidates(dark, zone):
    """Horizontal-stroke components of a dark mask in zone
    coordinates, returned as dicts in canvas coordinates."""
    import numpy as np
    from scipy import ndimage

    zw = zone[2] - zone[0]
    zh = zone[3] - zone[1]
    kw = max(5, min(9, round(zw * 0.12)))
    opened = ndimage.binary_opening(dark, np.ones((1, kw), bool))
    labels, n = ndimage.label(opened, np.ones((3, 3), int))
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labels == i)
        w = int(xs.max() - xs.min() + 1)
        h = int(ys.max() - ys.min() + 1)
        if len(xs) < 8 or w < 8:
            continue
        if h > max(4, 0.3 * zh) or w / h < 2:
            continue
        out.append({
            "px": int(len(xs)),
            "bbox": [int(xs.min() + zone[0]),
                     int(ys.min() + zone[1]),
                     int(xs.max() + 1 + zone[0]),
                     int(ys.max() + 1 + zone[1])],
            "_mask": labels == i,
        })
    return sorted(out, key=lambda c: -c["px"])


def judge_brow_recovery(result_dir, source_path, out_dir):
    """Judge brow zones of a stored result against its source.

    Returns the report dict; the result folder is only read.
    """
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    try:
        source = np.array(Image.open(source_path).convert("RGB"))
    except Exception as e:
        report = {"version": BROWRECOVER_VERSION,
                  "result_dir": result_dir, "source": source_path,
                  "disclaimer": DISCLAIMER,
                  "problems": [f"source unreadable: {e}"],
                  "views": {}}
        _write(report, out_dir)
        return report
    report, candidates = _judge(
        result_dir, source, os.path.join(out_dir, "plan"))
    report["source"] = source_path
    for (view, side), mask in sorted(candidates.items()):
        path = os.path.join(
            out_dir, f"brow_{view}_{side}_candidate.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(path)
        report["views"][view]["brows"][side]["candidate_mask"] = path
    _write(report, out_dir)
    return report


def _judge(result_dir, source, plan_dir):
    """Judge against source RGB array; return (report,
    {(view, side): candidate mask}) for recoverable verdicts."""
    import numpy as np
    from PIL import Image

    plan = plan_head_crop(result_dir, plan_dir)
    report = {"version": BROWRECOVER_VERSION,
              "result_dir": result_dir, "source": None,
              "disclaimer": DISCLAIMER,
              "problems": list(plan["problems"]), "views": {}}
    candidates = {}
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        return report, candidates
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) or not layer.get("file"):
            continue
        try:
            layers[layer["name"]] = np.array(Image.open(
                os.path.join(result_dir, layer["file"])
            ).convert("RGBA"))
        except Exception as e:
            report["problems"].append(
                f"{layer.get('name')}: unreadable: {e}")
    if not layers:
        report["problems"].append("no readable layers")
        return report, candidates
    shape = next(iter(layers.values())).shape[:2]
    if source.shape[:2] != shape:
        report["problems"].append(
            f"source {source.shape[:2]} != canvas {shape} -- "
            "zones do not map to source pixels")
        return report, candidates

    for view, vrow in sorted(plan["views"].items()):
        out_view = {"plan_verdict": vrow["verdict"], "brows": {}}
        report["views"][view] = out_view
        if vrow["verdict"] != "planned":
            continue
        # face plate median luminance is the skin ruler; the
        # view's face layer name carries the view prefix
        face_name = next(
            (n for n in layers
             if _parse(n)["base"] == "face"
             and (_parse(n)["view"] or "single") == view), None)
        if face_name is None:
            report["problems"].append(f"{view}: no face layer")
            continue
        face = layers[face_name]
        fm = face[:, :, 3] > 10
        face_lum = float(np.median(
            face[:, :, :3][fm].astype(float).mean(axis=1)))
        iris_w = {}
        for name, frow in vrow["features"].items():
            parsed = _parse(name)
            if parsed["base"] == "iris" and frow["bbox"]:
                iris_w[parsed["side"]] = \
                    frow["bbox"][2] - frow["bbox"][0]
        for side, zrow in sorted(vrow["brow_zones"].items()):
            zone = zrow["zone"]
            sub = source[zone[1]:zone[3], zone[0]:zone[2]]
            lum = sub.astype(float).mean(axis=2)
            claimed = np.zeros(lum.shape, bool)
            hair_mask = np.zeros(lum.shape, bool)
            brow_mask = np.zeros(lum.shape, bool)
            for name, rgba in layers.items():
                parsed = _parse(name)
                if (parsed["view"] or "single") != view:
                    continue
                m = rgba[zone[1]:zone[3], zone[0]:zone[2], 3] > 10
                if parsed["base"] == "face":
                    continue
                claimed |= m
                if parsed["base"] and "hair" in parsed["base"]:
                    hair_mask |= m
                if parsed["base"] == "eyebrow" \
                        and parsed["side"] == side:
                    brow_mask |= m
            dark = (lum <= face_lum - DARK_DROP) & ~claimed
            cands = _candidates(dark, zone)
            zone_area = (zone[2] - zone[0]) * (zone[3] - zone[1])
            hair_frac = int(hair_mask.sum()) / max(zone_area, 1)
            brow = {"zone": zone,
                    "brow_present": zrow["brow_present"],
                    "hair_frac": round(hair_frac, 3),
                    "candidates": [
                        {k: c[k] for k in ("px", "bbox")}
                        for c in cands]}
            out_view["brows"][side] = brow
            if zrow["brow_present"]:
                suspect = [c for c in cands
                           if int((c["_mask"] & brow_mask).sum())
                           < 0.5 * c["px"]]
                brow["verdict"] = "stored-brow-suspect" if suspect \
                    else "present"
            elif len(cands) == 1:
                width = cands[0]["bbox"][2] - cands[0]["bbox"][0]
                brow["verdict"] = "recoverable-partial" \
                    if width < 0.6 * iris_w.get(side, width) \
                    else "recoverable"
                mask = np.zeros(shape, bool)
                mask[zone[1]:zone[3], zone[0]:zone[2]] = \
                    cands[0]["_mask"]
                candidates[(view, side)] = mask
            elif len(cands) > 1:
                brow["verdict"] = "ambiguous"
            elif hair_frac >= COVERED_HAIR_FRAC:
                brow["verdict"] = "covered-by-hair"
            else:
                brow["verdict"] = "no-stroke-found"
    return report, candidates


def apply_brow_recovery(result_dir, source):
    """Create missing eyebrow layers judged recoverable.

    ``source`` is a path or an RGB array matching the canvas
    (split passes its in-memory, possibly upscaled, source).
    Only recoverable / recoverable-partial verdicts create a
    layer -- source colours at the candidate mask, its own
    section, parent the view's face, z at the canonical
    eyebrow tier above that face.  Every other verdict is
    withheld and counted; a judge problem (unknown/joined
    layers, source/canvas mismatch, no face) applies
    nothing.  Returns a summary dict; ``applied`` False
    means no file was modified.  The manifest on disk is
    updated (layer record + z-sorted composite_order); the
    created records ride in the summary for callers holding
    their own in-memory manifest.
    """
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "created": [],
               "created_px": 0, "withheld_px": 0,
               "withheld": {}, "verdicts": {},
               "defects": [], "problems": [],
               "disclaimer": DISCLAIMER}
    if isinstance(source, (str, os.PathLike)):
        try:
            source_rgb = np.array(
                Image.open(source).convert("RGB"))
        except Exception as e:
            summary["problems"].append(f"source unreadable: {e}")
            return summary
    else:
        source_rgb = np.asarray(source)[:, :, :3]
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_brow_")
    try:
        report, candidates = _judge(result_dir, source_rgb, plan_dir)
    finally:
        shutil.rmtree(plan_dir, ignore_errors=True)
    if report["problems"]:
        summary["problems"] = list(report["problems"])
        return summary
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        summary["problems"].append(f"manifest unreadable: {e}")
        return summary
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        summary["problems"].append(
            "manifest has no layers list; brows not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    # Resolve every creation before writing anything: a
    # duplicate name or a missing face refuses the whole
    # apply, never a half-created pair.
    planned = []
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no brow judged or created")
            continue
        face_name = next(
            (n for n in by_name
             if _parse(n)["base"] == "face"
             and (_parse(n)["view"] or "single") == view), None)
        for side, brow in sorted(vrow["brows"].items()):
            name = (f"eyebrow-{side}" if view == "single"
                    else f"{view} eyebrow-{side}")
            summary["verdicts"][name] = brow["verdict"]
            if brow["verdict"] not in ("recoverable",
                                       "recoverable-partial"):
                px = sum(c["px"] for c in brow["candidates"])
                summary["withheld"][name] = {
                    "px": px, "reasons": [brow["verdict"]]}
                summary["withheld_px"] += px
                continue
            if name in by_name:
                summary["problems"].append(
                    f"{name}: layer already exists -- "
                    "refusing to duplicate a brow section")
                return summary
            if face_name is None or len(by_name[face_name]) != 1:
                summary["problems"].append(
                    f"{name}: no single face layer in view "
                    f"{view} to parent the brow")
                return summary
            mask = candidates.get((view, side))
            if mask is None or not mask.any():
                summary["problems"].append(
                    f"{name}: recoverable verdict without a "
                    "candidate mask")
                return summary
            planned.append((name, side, face_name, mask,
                            brow["verdict"]))

    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    created = []
    for name, side, face_name, mask, verdict in planned:
        ys, xs = np.nonzero(mask)
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[mask, :3] = source_rgb[mask]
        rgba[mask, 3] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(
            layer_id, name.replace(" ", "_"))
        os.makedirs(os.path.join(result_dir, "layers"),
                    exist_ok=True)
        Image.fromarray(rgba).save(os.path.join(result_dir, fname))
        face_z = by_name[face_name][0].get("z")
        if not isinstance(face_z, (int, float)):
            face_z = 130
        record = {
            "id": layer_id, "name": name, "file": fname,
            "kind": "cutout",
            "z": face_z + (140 if side == "l" else 150),
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": face_name,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "eyebrow", "family": "feature",
                         "kind": "feature", "status": "emitted",
                         "known": True},
            "recovered": verdict,
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
    order = manifest.get("composite_order")
    if isinstance(order, list):
        for record in created:
            zmap = {n: (recs[0].get("z") if len(recs) == 1
                        else None)
                    for n, recs in by_name.items()}
            pos = len(order)
            for i, other in enumerate(order):
                oz = zmap.get(other)
                if isinstance(oz, (int, float)) \
                        and oz > record["z"]:
                    pos = i
                    break
            order.insert(pos, record["name"])
    with open(os.path.join(result_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    summary["created"] = created
    summary["created_px"] = sum(r["pixels"] for r in created)
    return summary


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def _write(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"brow recovery: {report['result_dir']}",
             report["disclaimer"]]
    for problem in report["problems"]:
        lines.append(f"  problem: {problem}")
    for view, vrow in sorted(report["views"].items()):
        lines.append(f"  {view}: plan={vrow['plan_verdict']}")
        for side, brow in sorted(vrow["brows"].items()):
            lines.append(
                f"    brow-{side}: {brow['verdict']} "
                f"zone={brow['zone']} "
                f"hair_frac={brow['hair_frac']} "
                f"candidates={brow['candidates']}")
    return "\n".join(lines)
