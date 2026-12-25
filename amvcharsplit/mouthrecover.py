"""Mouth-stroke recovery judge (research queue item 3, step 8).

Cycle 5319 removed the full-body foreign-mass mouth section
(a jaw/neck shadow scrap) and left the view honestly
mouth-missing; crop inspection this cycle shows the real
mouth is three faint strokes on the face plate -- left
[274,184,282,186], right [296,183,304,186], lower
[285,190,293,192] -- and the stored ``nose`` section is
actually the right+lower mouth strokes misnamed (the real
nose stroke sits unclaimed above), while front hair claims
scattered px of the left stroke.  Excluding claimed px
fragments the left stroke below recognition, so candidates
are judged on source pixels inside the face regardless of
claimant, with the claimant census named per group.

Zone anchors on the iris boxes like featurejudge, widened:
centre between iris centres, +-1.6 iris widths
(the full-body left mouth stroke starts 1.46 widths left
of the skewed anchor; +-1.4 cut it at the zone edge), from iris
bottom to iris bottom + 3 iris heights (capped at the face
bbox bottom -- the stored face rectangle runs into neck
and choker, and the jaw shadow mass at its edge must not
read as a mouth).  A stroke is a dark-or-saturated
horizontal run (luminance >=40 below the face-plate median
or saturation >=60) extracted by horizontal opening,
width 5..1.2 iris widths, height at most max(4, 0.35 iris
heights), not touching the zone side edges (jaw shadow
rides the edge).  Verdicts, never a guessed mouth:

- present: a mouth layer exists; recovery is not needed
  (a foreign-mass mouth is apply_mouth_foreign_removal's
  verdict, not this judge's).
- recoverable / recoverable-partial: the strokes group --
  combined width <=2.4 iris widths, height <=1.0 iris
  heights, centroid within 0.9 iris widths of the
  inter-iris centre (the full-body iris-l box is a 14px
  fragment, so the anchor itself is skewed ~0.6 widths
  from the mouth centre; a tighter gate would refuse the
  real mouth).  Partial when the group is under 1.2 iris
  widths wide.  The candidate is the opened stroke core,
  not a redrawn mouth.
- ambiguous: strokes exist but do not group (shadow rows,
  hair tips); all named, none chosen.
- no-stroke-found: no stroke in the zone.

Step 9 (cycle 5321) wires the apply behind
--clean-mouth-recover (default off): a recoverable /
recoverable-partial verdict creates the mouth as its own
section (source colours at the judged stroke core, parent
face, canonical mouth z), and the claimant census px are
moved honestly -- cleared from the claimant layers
(nose / front hair) so no piece double-covers the mouth;
a claimant emptied by the move is removed whole and
named missing (e.g. nose-missing), never silently
absorbed.  Present / ambiguous / no-stroke-found verdicts
withhold counted; no mouth is invented.
"""

import json
import os

from .headcrop import plan_head_crop
from .taxonomy import parse_layer_name

MOUTHRECOVER_VERSION = 1
DARK_DROP = 40
SAT_MIN = 60
DISCLAIMER = ("mouth stroke candidates from source pixels in "
              "the iris-anchored mouth zone; proposals for "
              "inspection, NOT recovered layers")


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


def _strokes(cand, zone, iw, ih):
    """Horizontal-stroke components of a candidate mask in
    zone coordinates, returned in canvas coordinates."""
    import numpy as np
    from scipy import ndimage

    kw = max(3, min(7, round(iw * 0.2)))
    opened = ndimage.binary_opening(cand, np.ones((1, kw), bool))
    labels, n = ndimage.label(opened, np.ones((3, 3), int))
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labels == i)
        w = int(xs.max() - xs.min() + 1)
        h = int(ys.max() - ys.min() + 1)
        if len(xs) < 4 or w < 5 or w > 1.2 * iw:
            continue
        if h > max(4, 0.35 * ih):
            continue
        # jaw/neck shadow rides the zone side edges and the
        # eyelash bottom row rides its top edge (full-body
        # 37px row at iris bottom); a mouth stroke is
        # interior, below the nose
        if xs.min() <= 0 or xs.max() >= cand.shape[1] - 1:
            continue
        if ys.min() <= 0:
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


def judge_mouth_recovery(result_dir, source_path, out_dir):
    """Judge mouth zones of a stored result against its
    source.  Returns the report dict; the result folder is
    only read."""
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    try:
        source = np.array(Image.open(source_path).convert("RGB"))
    except Exception as e:
        report = {"version": MOUTHRECOVER_VERSION,
                  "result_dir": result_dir, "source": source_path,
                  "disclaimer": DISCLAIMER,
                  "problems": [f"source unreadable: {e}"],
                  "views": {}}
        _write(report, out_dir)
        return report
    report, candidates = _judge(
        result_dir, source, os.path.join(out_dir, "plan"))
    report["source"] = source_path
    for view, mask in sorted(candidates.items()):
        path = os.path.join(out_dir, f"mouth_{view}_candidate.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(path)
        report["views"][view]["mouth"]["candidate_mask"] = path
    _write(report, out_dir)
    return report


def _judge(result_dir, source, plan_dir):
    """Judge against source RGB array; return (report,
    {view: candidate mask}) for recoverable verdicts."""
    import numpy as np
    from PIL import Image

    plan = plan_head_crop(result_dir, plan_dir)
    report = {"version": MOUTHRECOVER_VERSION,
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
    lum = source.astype(float).mean(axis=2)
    sat = source.astype(float).max(axis=2) \
        - source.astype(float).min(axis=2)

    for view, vrow in sorted(plan["views"].items()):
        out_view = {"plan_verdict": vrow["verdict"], "mouth": None}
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
        face_box = _bbox(face_mask)
        face_lum = float(np.median(
            face_rgba[:, :, :3][face_mask].astype(float)
            .mean(axis=1)))
        iris = {}
        for side in ("l", "r"):
            _n, mask, _r = get("iris", side)
            if mask is not None and mask.any():
                iris[side] = _bbox(mask)
        if len(iris) != 2:
            report["problems"].append(
                f"{view}: iris pair incomplete "
                f"({sorted(iris)}) -- zone cannot anchor")
            continue
        iw = sum(b[2] - b[0] for b in iris.values()) / 2
        ih = sum(b[3] - b[1] for b in iris.values()) / 2
        iris_bottom = max(b[3] for b in iris.values())
        cx = sum((b[0] + b[2]) / 2 for b in iris.values()) / 2
        zone = [max(int(cx - 1.6 * iw), 0), int(iris_bottom),
                min(int(cx + 1.6 * iw), shape[1]),
                min(face_box[3], int(iris_bottom + 3 * ih),
                    shape[0])]
        sub = (slice(zone[1], zone[3]), slice(zone[0], zone[2]))
        # face dilated 1px: the plate has holes exactly
        # where front hair claimed left-stroke px, and the
        # undilated mask fragments that stroke away
        from scipy import ndimage
        face_dil = ndimage.binary_dilation(
            face_mask, np.ones((3, 3), bool))
        cand = ((lum[sub] <= face_lum - DARK_DROP)
                | (sat[sub] >= SAT_MIN)) & face_dil[sub]
        mname, mmask, _r = get("mouth")
        if mmask is not None and mmask.any():
            cand &= ~mmask[sub]
        strokes = _strokes(cand, zone, iw, ih)
        row = {"name": mname, "zone": zone,
               "mouth_present": bool(
                   mmask is not None and mmask.any()),
               "strokes": [{k: s[k] for k in ("px", "bbox")}
                           for s in strokes]}
        out_view["mouth"] = row
        if row["mouth_present"]:
            row["verdict"] = "present"
            continue
        if not strokes:
            row["verdict"] = "no-stroke-found"
            continue
        group = np.zeros(cand.shape, bool)
        for s in strokes:
            group |= s["_mask"]
        ys, xs = np.nonzero(group)
        gw = int(xs.max() - xs.min() + 1)
        gh = int(ys.max() - ys.min() + 1)
        dx = float((xs.mean() + zone[0] - cx) / iw)
        row.update({
            "group_px": int(group.sum()),
            "group_bbox": [int(xs.min() + zone[0]),
                           int(ys.min() + zone[1]),
                           int(xs.max() + 1 + zone[0]),
                           int(ys.max() + 1 + zone[1])],
            "group_width_iris_widths": round(gw / iw, 3),
            "group_height_iris_heights": round(gh / ih, 3),
            "dx_iris_widths": round(dx, 3),
        })
        if gw > 2.4 * iw or gh > 1.0 * ih or abs(dx) > 0.9:
            row["verdict"] = "ambiguous"
            continue
        # claimant census: whose px the group would move
        claimed_by = {}
        for name, rgba in layers.items():
            p = _parse(name)
            if (p["view"] or "single") != view \
                    or p["base"] in ("face", "mouth"):
                continue
            n = int((group & (rgba[sub][:, :, 3] > 10)).sum())
            if n:
                claimed_by[name] = n
        row["claimed_by"] = claimed_by
        row["verdict"] = "recoverable-partial" \
            if gw < 1.2 * iw else "recoverable"
        mask = np.zeros(shape, bool)
        mask[sub] = group
        candidates[view] = mask
    return report, candidates


def apply_mouth_recovery(result_dir, source):
    """Create a missing mouth layer judged recoverable.

    ``source`` is a path or an RGB array matching the
    canvas (split passes its in-memory, possibly upscaled,
    source).  Only recoverable / recoverable-partial
    verdicts create a layer -- source colours at the
    judged stroke core, its own section, parent the
    view's face, z at the canonical mouth tier above that
    face.  Candidate px another section claims (the
    claimant census: misnamed nose, front hair) are
    cleared from that claimant so the mouth is not
    double-covered; a claimant emptied by the move is
    removed whole (record, composite order, file) and
    named missing in ``defects``.  Present / ambiguous /
    no-stroke-found verdicts withhold counted; a judge
    problem applies nothing.  Returns a summary dict;
    ``applied`` False means no file was modified.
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
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_mouth_")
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
            "manifest has no layers list; mouth recovery "
            "not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    # Resolve every creation before writing anything: a
    # duplicate name, a missing face or an ambiguous
    # claimant refuses the whole apply.
    planned = []  # (view, name, face_name, mask, verdict,
    #               claimed_by)
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no mouth judged or created")
            continue
        mrow = vrow["mouth"] or {}
        name = ("mouth" if view == "single"
                else f"{view} mouth")
        summary["verdicts"][name] = mrow.get("verdict")
        if mrow.get("verdict") not in ("recoverable",
                                       "recoverable-partial"):
            px = mrow.get("group_px") or 0
            if px:
                summary["withheld"][name] = {
                    "px": px, "reasons": [mrow["verdict"]]}
                summary["withheld_px"] += px
            continue
        if name in by_name:
            summary["problems"].append(
                f"{name}: layer already exists -- refusing "
                "to duplicate a mouth section")
            return summary
        face_name = next(
            (n for n in by_name
             if _parse(n)["base"] == "face"
             and (_parse(n)["view"] or "single") == view), None)
        if face_name is None or len(by_name[face_name]) != 1:
            summary["problems"].append(
                f"{name}: no single face layer in view "
                f"{view} to parent the mouth")
            return summary
        mask = candidates.get(view)
        if mask is None or not mask.any():
            summary["problems"].append(
                f"{name}: recoverable verdict without a "
                "candidate mask")
            return summary
        claimed_by = mrow.get("claimed_by") or {}
        for cname in claimed_by:
            if len(by_name.get(cname, [])) != 1:
                summary["problems"].append(
                    f"{name}: claimant {cname} without "
                    "exactly one manifest record; recovery "
                    "not applied")
                return summary
        planned.append((view, name, face_name, mask,
                        mrow["verdict"], claimed_by))

    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    created = []
    for view, name, face_name, mask, verdict, claimed_by \
            in planned:
        # move claimed px honestly: clear them from the
        # claimant so no section double-covers the mouth
        for cname in sorted(claimed_by):
            crec = by_name[cname][0]
            cplate = np.array(Image.open(os.path.join(
                result_dir, crec["file"])).convert("RGBA"))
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
                    f"{view}: {cname} emptied by the mouth "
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
            "kind": "cutout", "z": face_z + 170,
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": face_name,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "mouth", "family": "feature",
                         "kind": "feature", "status": "emitted",
                         "known": True},
            "recovered": verdict,
            "claimed_by": dict(claimed_by),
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


def _write(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"mouth recovery: {report['result_dir']}",
             report["disclaimer"]]
    for problem in report["problems"]:
        lines.append(f"  problem: {problem}")
    for view, vrow in sorted(report["views"].items()):
        lines.append(f"  {view}: plan={vrow['plan_verdict']}")
        m = vrow.get("mouth")
        if m:
            lines.append(
                f"    mouth: {m['verdict']} zone={m['zone']} "
                f"strokes={m['strokes']} "
                f"claimed_by={m.get('claimed_by')}")
    return "\n".join(lines)
