"""Ear recovery judge/apply (research queue item 3).

Live2D part division lists ears as their own sections
beside the face contour, but stored splits ship them
missing or misnamed: on John's 2026-12-20 schoolgirl the
right ear is visible source skin (a 26px core at
[112,72,117,81]) whose pixels the hair base / hair
strand sections claim and palette-fill repainted gold /
green, so the ear exists nowhere as a section and
``ears-r`` reads missing, while the stored ``ears-l``
sits medial, under the left iris on the cheek -- a
blush/cheek mass wearing the ear name.  The schoolgirl
baseline's only lateral skin component is a cheek edge
medial to the iris outer edge, and the full-body ears
are hair-covered: no candidate there is the honest
verdict, never a mirrored or invented ear.

Zone per side anchors on that side's iris box: from
0.15 iris widths medial of the iris outer edge to 1.3
widths lateral of it, iris top - 0.2 heights to iris
bottom + 0.9 heights.  A candidate component is warm
skin source px (RGB distance <= 90 to the face plate
median, R >= G, R-B >= 25, G-B >= 15 -- blush is
pink, G-B near or below zero, and white collar has no
warm cast) not claimed by face / feature / existing
ear sections, at least 10px, at most 0.9 iris widths
wide, 0.3-2.2 iris heights tall, with its centroid
lateral of the iris outer edge and its bbox reaching
past it -- a cheek edge medial to the eye is face, not
ear.  Claimant census names whose px the candidate
would move (hair sections repainting the ear).

Verdicts per side, never a guessed ear:

- present: a stored ear whose centroid is lateral of
  the iris outer edge.
- present-suspect-medial: a stored ear whose centroid
  sits medial of it (John's ears-l on the cheek) --
  named, never moved or duplicated by this stage.
- recoverable / recoverable-partial: no stored ear and
  a candidate component (partial under max(8px, 1.5%
  of iris-box area)).
- ambiguous: a rival component at least half the
  candidate's px; all named, none chosen.
- no-ear-found: no candidate (hair-covered ear).

Apply behind ``--clean-ear-recover`` (default off):
recoverable verdicts create ``ears-<side>`` as its own
section in source colours, parent face, z below the
face plate (the stored ears-l z convention), and
candidate px claimed by hair sections are cleared from
those claimants -- their repainted fill would otherwise
cover the recovered ear in composite; a claimant
emptied by the move is removed whole and named
missing.  The created ear is the judged source skin
core, not a redrawn ear: its dark outline stays with
its claimants and is named as a defect.  Present /
suspect / ambiguous / no-ear-found withhold counted; a
judge problem applies nothing.
"""

import json
import os

from .headcrop import plan_head_crop
from .taxonomy import parse_layer_name

EARRECOVER_VERSION = 1
SKIN_DIST_MAX = 90
DISCLAIMER = ("ear skin candidates from source pixels in "
              "the iris-anchored lateral ear zones; "
              "proposals for inspection, NOT recovered "
              "layers")
_EXCLUDE_BASES = ("face", "iris", "eyewhite", "eyelash",
                  "eyebrow", "mouth", "nose", "glasses",
                  "blush", "ear")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def _bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


def judge_ear_recovery(result_dir, source_path, out_dir):
    """Judge ear zones of a stored result against its
    source.  Returns the report dict; the result folder
    is only read."""
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    try:
        source = np.array(Image.open(source_path).convert("RGB"))
    except Exception as e:
        report = {"version": EARRECOVER_VERSION,
                  "result_dir": result_dir, "source": source_path,
                  "disclaimer": DISCLAIMER,
                  "problems": [f"source unreadable: {e}"],
                  "views": {}}
        _write(report, out_dir)
        return report
    report, candidates = _judge(
        result_dir, source, os.path.join(out_dir, "plan"))
    report["source"] = source_path
    for key, mask in sorted(candidates.items()):
        view, side = key
        path = os.path.join(
            out_dir, f"ear_{view}_{side}_candidate.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(path)
        report["views"][view]["ears"][side][
            "candidate_mask"] = path
    _write(report, out_dir)
    return report


def _judge(result_dir, source, plan_dir):
    """Judge against source RGB array; return (report,
    {(view, side): candidate mask})."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    plan = plan_head_crop(result_dir, plan_dir)
    report = {"version": EARRECOVER_VERSION,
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
    src = source.astype(float)

    for view, vrow in sorted(plan["views"].items()):
        out_view = {"plan_verdict": vrow["verdict"], "ears": {}}
        report["views"][view] = out_view
        if vrow["verdict"] != "planned":
            continue

        def get(base, side=None):
            for name, rgba in layers.items():
                p = _parse(name)
                if p["base"] == base and p["side"] == side \
                        and not p["inpainted"] \
                        and (p["view"] or "single") == view:
                    return name, rgba[:, :, 3] > 10, rgba
            return None, None, None

        face_name, face_mask, face_rgba = get("face")
        if face_name is None or not face_mask.any():
            report["problems"].append(f"{view}: no face layer")
            continue
        face_med = np.median(
            face_rgba[:, :, :3][face_mask].astype(float), axis=0)
        iris = {}
        for side in ("l", "r"):
            _n, mask, _r = get("iris", side)
            if mask is not None and mask.any():
                iris[side] = _bbox(mask)
        if len(iris) != 2:
            report["problems"].append(
                f"{view}: iris pair incomplete "
                f"({sorted(iris)}) -- zones cannot anchor")
            continue
        iw = sum(b[2] - b[0] for b in iris.values()) / 2
        ih = sum(b[3] - b[1] for b in iris.values()) / 2
        dist = np.sqrt(((src - face_med) ** 2).sum(axis=2))
        skin = (dist <= SKIN_DIST_MAX) \
            & (src[:, :, 0] >= src[:, :, 1]) \
            & (src[:, :, 0] - src[:, :, 2] >= 25) \
            & (src[:, :, 1] - src[:, :, 2] >= 15)
        excluded = np.zeros(shape, bool)
        for name, rgba in layers.items():
            p = _parse(name)
            if (p["view"] or "single") != view:
                continue
            if p["base"] in _EXCLUDE_BASES:
                excluded |= rgba[:, :, 3] > 10
        cand_all = skin & ~excluded

        for side in ("l", "r"):
            box = iris[side]
            outer = box[0] if side == "l" else box[2]
            if side == "l":
                zone = [int(outer - 1.3 * iw),
                        int(box[1] - 0.2 * ih),
                        int(outer + 0.15 * iw),
                        int(box[3] + 0.9 * ih)]
            else:
                zone = [int(outer - 0.15 * iw),
                        int(box[1] - 0.2 * ih),
                        int(outer + 1.3 * iw),
                        int(box[3] + 0.9 * ih)]
            zone = [max(zone[0], 0), max(zone[1], 0),
                    min(zone[2], shape[1]),
                    min(zone[3], shape[0])]
            sub = (slice(zone[1], zone[3]),
                   slice(zone[0], zone[2]))
            labels, n = ndimage.label(
                cand_all[sub], np.ones((3, 3), int))
            comps = []
            for i in range(1, n + 1):
                ys, xs = np.nonzero(labels == i)
                w = int(xs.max() - xs.min() + 1)
                h = int(ys.max() - ys.min() + 1)
                cx = float(xs.mean() + zone[0])
                bbox = [int(xs.min() + zone[0]),
                        int(ys.min() + zone[1]),
                        int(xs.max()) + 1 + zone[0],
                        int(ys.max()) + 1 + zone[1]]
                lateral = cx < outer and bbox[0] < outer - 0.15 * iw \
                    if side == "l" else \
                    cx > outer and bbox[2] > outer + 0.15 * iw
                if len(xs) < 10 or w > 0.9 * iw \
                        or h < 0.3 * ih or h > 2.2 * ih \
                        or not lateral:
                    continue
                comps.append({"px": int(len(xs)), "bbox": bbox,
                              "cx": round(cx, 1),
                              "_mask": labels == i})
            comps.sort(key=lambda c: -c["px"])

            ear_name, ear_mask, _er = get("ear", side)
            ear_present = bool(
                ear_mask is not None and ear_mask.any())
            row = {"name": ear_name, "zone": zone,
                   "ear_present": ear_present,
                   "stored_bbox": _bbox(ear_mask)
                   if ear_present else None,
                   "components": [{k: c[k] for k in
                                   ("px", "bbox", "cx")}
                                  for c in comps]}
            out_view["ears"][side] = row
            cand_mask = None
            if comps:
                best = comps[0]
                row["candidate_px"] = best["px"]
                row["candidate_bbox"] = best["bbox"]
                row["rival_px"] = int(comps[1]["px"]) \
                    if len(comps) > 1 else 0
                claimed_by = {}
                full = np.zeros(shape, bool)
                full[sub] = best["_mask"]
                for name, rgba in layers.items():
                    p = _parse(name)
                    if (p["view"] or "single") != view \
                            or p["base"] in _EXCLUDE_BASES:
                        continue
                    k = int((full & (rgba[:, :, 3] > 10)).sum())
                    if k:
                        claimed_by[name] = k
                row["claimed_by"] = claimed_by
                cand_mask = full

            if ear_present:
                ys, xs = np.nonzero(ear_mask)
                cx = float(xs.mean())
                row["stored_centroid"] = [
                    round(cx, 1), round(float(ys.mean()), 1)]
                lateral = cx < outer if side == "l" \
                    else cx > outer
                row["verdict"] = "present" if lateral \
                    else "present-suspect-medial"
            elif not comps:
                row["verdict"] = "no-ear-found"
            elif row["rival_px"] >= 0.5 * row["candidate_px"]:
                row["verdict"] = "ambiguous"
            else:
                row["verdict"] = "recoverable-partial" \
                    if row["candidate_px"] < max(
                        8, 0.015 * iw * ih) else "recoverable"
            if cand_mask is not None \
                    and row["verdict"] in (
                        "recoverable", "recoverable-partial"):
                candidates[(view, side)] = cand_mask
    return report, candidates


def _write(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"ear recovery: {report['result_dir']}",
             report["disclaimer"]]
    for problem in report["problems"]:
        lines.append(f"  problem: {problem}")
    for view, vrow in sorted(report["views"].items()):
        lines.append(f"  {view}: plan={vrow['plan_verdict']}")
        for side, m in sorted((vrow.get("ears") or {}).items()):
            lines.append(
                f"    ears-{side}: {m['verdict']} "
                f"zone={m['zone']} stored={m['stored_bbox']} "
                f"candidate={m.get('candidate_bbox')} "
                f"claimed_by={m.get('claimed_by')}")
    return "\n".join(lines)


def apply_ear_recovery(result_dir, source):
    """Create ear sections judged recoverable.

    ``source`` is a path or an RGB array matching the
    canvas (split passes its in-memory source).
    Recoverable verdicts create ``ears-<side>`` in source
    colours, parent face, z below the face plate;
    candidate px claimed by hair sections clear from
    those claimants (an emptied claimant is removed
    whole and named missing).  Present /
    present-suspect-medial / ambiguous / no-ear-found
    withhold counted and invent nothing; a judge problem
    applies nothing.  Returns a summary dict; ``applied``
    False means no file was modified.
    """
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "created": [],
               "created_px": 0, "moved_px": 0,
               "withheld_px": 0, "withheld": {},
               "verdicts": {}, "removed_sections": [],
               "records": {}, "defects": [], "problems": [],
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
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_ear_")
    try:
        report, candidates = _judge(
            result_dir, source_rgb, plan_dir)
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
            "manifest has no layers list; ear recovery "
            "not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _plate(name):
        return np.array(Image.open(os.path.join(
            result_dir, by_name[name][0]["file"])
        ).convert("RGBA"))

    planned = []  # (view, side, name, face, mask, verdict,
    #                claimed_by)
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no ear judged or created")
            continue
        for side in ("l", "r"):
            erow = (vrow["ears"] or {}).get(side) or {}
            name = (f"ears-{side}" if view == "single"
                    else f"{view} ears-{side}")
            verdict = erow.get("verdict")
            summary["verdicts"][name] = verdict
            cand_px = erow.get("candidate_px") or 0
            if verdict not in ("recoverable",
                               "recoverable-partial"):
                if verdict == "present-suspect-medial":
                    summary["defects"].append(
                        f"{view}: stored {erow.get('name')} "
                        "centroid sits medial of the iris "
                        "outer edge (cheek/blush territory, "
                        "not a lateral ear) -- named "
                        "suspect, left in place, never "
                        "duplicated")
                px = cand_px if verdict == "ambiguous" else 0
                if px:
                    summary["withheld"][name] = {
                        "px": int(px), "reasons": [verdict]}
                    summary["withheld_px"] += int(px)
                continue
            if name in by_name:
                summary["problems"].append(
                    f"{name}: layer already exists -- "
                    "refusing to duplicate an ear section")
                return summary
            face_name = next(
                (n for n in by_name
                 if _parse(n)["base"] == "face"
                 and (_parse(n)["view"] or "single") == view),
                None)
            if face_name is None or len(by_name[face_name]) != 1:
                summary["problems"].append(
                    f"{name}: no single face layer in view "
                    f"{view} to parent the ear")
                return summary
            mask = candidates.get((view, side))
            if mask is None or not mask.any():
                summary["problems"].append(
                    f"{name}: actionable verdict without a "
                    "candidate mask")
                return summary
            claimed_by = dict(erow.get("claimed_by") or {})
            for cname in claimed_by:
                if len(by_name.get(cname, [])) != 1:
                    summary["problems"].append(
                        f"{name}: claimant {cname} without "
                        "exactly one manifest record; "
                        "recovery not applied")
                    return summary
            planned.append((view, side, name, face_name, mask,
                            verdict, claimed_by))

    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    created = []
    for view, side, name, face_name, mask, verdict, \
            claimed_by in planned:
        for cname in sorted(claimed_by):
            crec = by_name[cname][0]
            cplate = _plate(cname)
            clear = mask & (cplate[:, :, 3] > 10)
            summary["moved_px"] += int(clear.sum())
            if not clear.any():
                continue
            cplate[clear] = 0
            cmask = cplate[:, :, 3] > 10
            if not cmask.any():
                layers.remove(crec)
                order = manifest.get("composite_order")
                if isinstance(order, list) and cname in order:
                    order.remove(cname)
                try:
                    os.remove(os.path.join(
                        result_dir, crec["file"]))
                except OSError:
                    pass
                del by_name[cname]
                summary["removed_sections"].append(cname)
                base = _parse(cname)["base"] or cname
                summary["defects"].append(
                    f"{view}: {cname} emptied by the ear "
                    f"move and removed whole; view is "
                    f"{base}-missing, not silently absorbed")
                continue
            Image.fromarray(cplate).save(
                os.path.join(result_dir, crec["file"]))
            crec["pixels"] = int(cmask.sum())
            crec["bbox"] = _bbox(cmask)
            summary["records"][cname] = {
                "pixels": crec["pixels"],
                "bbox": crec["bbox"]}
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
            "kind": "cutout", "z": face_z - 20,
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": face_name,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "ear", "family": "skin",
                         "kind": "skin", "status": "emitted",
                         "known": True},
            "recovered": verdict,
            "claimed_by": dict(claimed_by),
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
        summary["defects"].append(
            f"{view}: created {name} is the judged source "
            "skin core, not a redrawn ear; its dark "
            "outline stays with its claimants")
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
