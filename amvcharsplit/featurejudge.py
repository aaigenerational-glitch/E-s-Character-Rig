"""Eyelash/glasses/mouth zone judge (queue item 3, step 4).

Inside the head crop planned by headcrop.plan_head_crop, judge
the remaining feature sections against the SOURCE image and
their iris-anchored zones.  Cycle 5313 crop inspection of the
stored outputs showed why this step exists: the schoolgirl
eyelash layers are the glasses rings fused around each iris
(top/mid/bottom band shares 0.39/0.33/0.28, 55-74% of their
pixels overlapping the iris disc) while the glasses layer is
hair scraps (a 466px component centroid below the iris
bottom, 400px of bangs mass above the iris top); the
full-body eyelash-l is a solid diamond blob above the eye
(bbox fill 0.49, centroid above the iris top) and eyelash-r
is five fragments including lower-lash and stray masses.
None of that is visible from layer counts or recomposition.

Zones anchor on the iris boxes (the only feature geometry
the stored outputs state reliably): the lash band is the
top of the iris box, the glasses zone is both eye boxes
widened, the mouth zone is centred between the iris centres
below the iris bottoms.  Each feature gets named flags,
never a guessed repair:

- eyelash: missing / ring-or-lower-mass (mass spread through
  the mid+bottom bands instead of the top lash band) /
  solid-blob (bbox fill of a mass, not a stroke) /
  fragmented (4+ components) / iris-overlap (most pixels
  double-covering the iris disc) / top-band (plausible).
- glasses: absent (frame-in-eyelash only when BOTH eyelash
  layers read ring-or-lower-mass / iris-overlap -- a lone
  dark count in the eyelashes is just lash art, as the
  glasses-free full-body shows) / foreign-mass
  (components whose centroid sits above the iris top or
  below the iris bottom -- bangs/cheek hair, not a frame) /
  plausible.
- mouth: missing / offset (centroid more than 0.35 iris
  widths from the inter-iris centre) / outside-zone /
  edge-touching (px adjacent to outside-face) /
  foreign-mass (offset AND edge-touching -- a jaw/neck
  shadow scrap, not a mouth) / plausible; dark-or-
  saturated source pixels in the mouth
  zone not claimed by the mouth layer are counted either
  way as an upper bound only -- hair and shadow fall in
  the zone too (schoolgirl 1,224 unclaimed, mostly hair),
  so the count never drives a verdict by itself.

``apply_glasses_carve`` (queue item 3 step 5, cycle 5314)
is the one repair the crops support: a glasses component
judged foreign-mass (centroid above the iris top or below
the iris bottom) is a bangs/side-lock hair scrap riding
the glasses section -- cycle 5314 crop inspection showed
the schoolgirl glasses layer is exactly the bangs bottom
edge and left side lock front hair is missing, while the
real frame rings sit fused in the eyelash layers.  Foreign
components move to the view's front hair, original
colours, only where front hair does not already claim,
and only when the component median colour is within 60
of the front-hair median (a foreign-coloured mass is
withheld, not dumped into hair).  In-band components stay
in glasses -- not proven foreign, not moved on suspicion;
eyelash ring/blob and mouth offset verdicts have no
crop-supported repair yet and stay judge-only.  If the
carve empties the glasses section it is removed whole
(record, composite order, file) and named, never left as
an empty plate.  Wired into split behind --clean-glasses
(default off).

``apply_lash_ring_separation`` (queue item 3 step 6,
cycle 5315) is the ring repair the 5313/5314 crops
support: when BOTH eyelash layers read ring-or-lower-mass
/ iris-overlap AND the glasses verdict is foreign-mass or
absent-frame-in-eyelash (a frame exists, but its rings
sit fused in the eyelash sections -- the schoolgirl
eyelash layers are two complete frame rings, flat frame
colour in every band), the mid+bottom-band eyelash
pixels (below the top lash band, y >= iris top + 0.25
iris heights) move to the glasses section, created as
its own section when absent.  The top band stays in
eyelash: the top frame bar and the lash stroke are fused
there and neither band nor colour separates them, so
this is a partial separation, named as such.  One-sided
ring evidence (the glasses-free full-body: blob one side,
fragments the other) withholds whole -- lower-lash mass
is not a frame on suspicion.  Wired into split behind
--clean-lash-ring (default off).

``apply_mouth_foreign_removal`` (queue item 3 step 7,
cycle 5319) is the mouth repair the crops support: the
full-body mouth section is not a mouth at all but a
jaw/neck shadow mass at the face silhouette edge, offset
0.42 iris widths from the inter-iris centre, while the
real mouth stroke sits unclaimed on the face plate; the
schoolgirl mouth is an interior open mouth, centred.
A mouth judged BOTH offset and edge-touching (mouth px
adjacent to outside-face, >=5px and >=2% of the section)
is foreign-mass: the section is removed whole and named,
its px the face does not already claim move to the face
plate in original colours so no hole opens, and the view
is left honestly mouth-missing rather than shipping a
shadow scrap as a mouth.  Offset-but-interior (a 3/4-view
mouth can sit off-centre) and centred-but-edge-touching
(an open mouth can reach the chin) withhold whole and
counted.  Wired into split behind --clean-mouth
(default off).
"""

import json
import os

from .headcrop import plan_head_crop
from .taxonomy import parse_layer_name

FEATUREJUDGE_VERSION = 1
DARK_DROP = 70
DISCLAIMER = ("feature flags from stored footprints vs source "
              "pixels in iris-anchored zones; proposals for "
              "inspection, NOT repaired layers")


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


def judge_features(result_dir, source_path, out_dir):
    """Judge eyelash/glasses/mouth of a stored result.

    Returns the report dict; the result folder is only read.
    """
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    try:
        source = np.array(Image.open(source_path).convert("RGB"))
    except Exception as e:
        report = {"version": FEATUREJUDGE_VERSION,
                  "result_dir": result_dir, "source": source_path,
                  "disclaimer": DISCLAIMER,
                  "problems": [f"source unreadable: {e}"],
                  "views": {}}
        _write(report, out_dir)
        return report
    report, _extras = _judge(result_dir, source,
                             os.path.join(out_dir, "plan"))
    report["source"] = source_path
    _write(report, out_dir)
    return report


def _judge(result_dir, source, plan_dir):
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    plan = plan_head_crop(result_dir, plan_dir)
    report = {"version": FEATUREJUDGE_VERSION,
              "result_dir": result_dir, "source": None,
              "disclaimer": DISCLAIMER,
              "problems": list(plan["problems"]), "views": {}}
    extras = {}
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        return report, extras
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
        return report, extras
    shape = next(iter(layers.values())).shape[:2]
    if source.shape[:2] != shape:
        report["problems"].append(
            f"source {source.shape[:2]} != canvas {shape} -- "
            "zones do not map to source pixels")
        return report, extras
    lum = source.astype(float).mean(axis=2)
    sat = source.astype(float).max(axis=2) \
        - source.astype(float).min(axis=2)

    for view, vrow in sorted(plan["views"].items()):
        out_view = {"plan_verdict": vrow["verdict"],
                    "eyelash": {}, "glasses": None, "mouth": None}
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
                iris[side] = (mask, _bbox(mask))
        if len(iris) != 2:
            report["problems"].append(
                f"{view}: iris pair incomplete "
                f"({sorted(iris)}) -- zones cannot anchor")
            continue
        iw = sum(b[2] - b[0] for _m, b in iris.values()) / 2
        ih = sum(b[3] - b[1] for _m, b in iris.values()) / 2
        iris_top = min(b[1] for _m, b in iris.values())
        iris_bottom = max(b[3] for _m, b in iris.values())
        extras[view] = {"glasses_name": None,
                        "foreign_masks": [],
                        "eyelash_names": {},
                        "ring_masks": {},
                        "face_name": face_name,
                        "mouth_name": None}

        for side in ("l", "r"):
            imask, (x0, y0, x1, y1) = iris[side]
            name, mask, _r = get("eyelash", side)
            if mask is None or not mask.any():
                out_view["eyelash"][side] = {
                    "name": name, "flags": ["missing"]}
                continue
            ys, xs = np.nonzero(mask)
            box = _bbox(mask)
            labels, ncomp = ndimage.label(
                mask, np.ones((3, 3), int))
            row = {
                "name": name, "px": int(mask.sum()),
                "bbox": box, "components": int(ncomp),
                "top_frac": round(float(
                    (ys < y0 + 0.25 * ih).mean()), 3),
                "mid_frac": round(float(
                    ((ys >= y0 + 0.25 * ih)
                     & (ys < y0 + 0.75 * ih)).mean()), 3),
                "bottom_frac": round(float(
                    (ys >= y0 + 0.75 * ih).mean()), 3),
                "bbox_fill": round(float(mask.sum()) / max(
                    (box[2] - box[0]) * (box[3] - box[1]), 1), 3),
                "iris_overlap_frac": round(float(
                    (mask & imask).sum() / mask.sum()), 3),
                "flags": [],
            }
            if row["mid_frac"] + row["bottom_frac"] >= 0.5 \
                    and row["bottom_frac"] >= 0.08:
                row["flags"].append("ring-or-lower-mass")
            # a thin lash bar also fills its bbox; a blob is
            # solid AND tall (full-body eyelash-l: fill 0.49,
            # height 1.07 iris heights)
            if row["bbox_fill"] >= 0.45 \
                    and box[3] - box[1] >= 0.5 * ih:
                row["flags"].append("solid-blob")
            if ncomp >= 4:
                row["flags"].append("fragmented")
            if row["iris_overlap_frac"] >= 0.5:
                row["flags"].append("iris-overlap")
            if not row["flags"]:
                row["flags"].append(
                    "top-band" if row["top_frac"] >= 0.6
                    else "unclassified")
            out_view["eyelash"][side] = row
            ring = mask.copy()
            ring[:int(np.ceil(y0 + 0.25 * ih)), :] = False
            extras[view]["eyelash_names"][side] = name
            extras[view]["ring_masks"][side] = ring

        zone = [int(min(b[0] for _m, b in iris.values())
                    - 0.8 * iw),
                int(iris_top - 0.6 * ih),
                int(max(b[2] for _m, b in iris.values())
                    + 0.8 * iw),
                int(iris_bottom + 0.5 * ih)]
        zone[0] = max(zone[0], 0)
        zone[1] = max(zone[1], 0)
        zone[2] = min(zone[2], shape[1])
        zone[3] = min(zone[3], shape[0])
        sub = (slice(zone[1], zone[3]), slice(zone[0], zone[2]))
        dark = lum[sub] <= face_lum - DARK_DROP
        lash_claim = np.zeros(dark.shape, bool)
        for side in ("l", "r"):
            _n, mask, _r = get("eyelash", side)
            if mask is not None:
                lash_claim |= mask[sub]
        gname, gmask, _r = get("glasses")
        extras[view]["glasses_name"] = gname
        grow = {"name": gname, "zone": zone,
                "dark_px": int(dark.sum()),
                "dark_in_eyelash_px": int(
                    (dark & lash_claim).sum()),
                "flags": []}
        if gmask is None or not gmask.any():
            ring_both = all(
                {"ring-or-lower-mass", "iris-overlap"}
                & set(out_view["eyelash"][s]["flags"])
                for s in ("l", "r"))
            grow["flags"].append(
                "absent-frame-in-eyelash" if ring_both
                else "absent-no-frame-evidence")
        else:
            labels, ncomp = ndimage.label(
                gmask, np.ones((3, 3), int))
            foreign = 0
            foreign_masks = []
            comps = []
            for i in range(1, ncomp + 1):
                ys, xs = np.nonzero(labels == i)
                if len(xs) < 5:
                    continue
                cy = float(ys.mean())
                comps.append({"px": int(len(xs)),
                              "bbox": [int(xs.min()),
                                       int(ys.min()),
                                       int(xs.max()) + 1,
                                       int(ys.max()) + 1],
                              "centroid_y": round(cy, 1)})
                if cy < iris_top or cy > iris_bottom:
                    foreign += len(xs)
                    foreign_masks.append(labels == i)
            grow.update({"px": int(gmask.sum()),
                         "bbox": _bbox(gmask),
                         "components": comps,
                         "foreign_px": int(foreign),
                         "foreign_frac": round(
                             foreign / max(int(gmask.sum()), 1),
                             3)})
            if grow["foreign_frac"] >= 0.25:
                grow["flags"].append("foreign-mass")
            if not grow["flags"]:
                grow["flags"].append("plausible")
            extras[view]["glasses_name"] = gname
            extras[view]["foreign_masks"] = foreign_masks
        out_view["glasses"] = grow

        cx = sum((b[0] + b[2]) / 2
                 for _m, b in iris.values()) / 2
        mzone = [int(cx - 0.9 * iw), int(iris_bottom),
                 int(cx + 0.9 * iw), int(face_box[3])]
        mzone[0] = max(mzone[0], 0)
        mzone[2] = min(mzone[2], shape[1])
        mzone[3] = min(mzone[3], shape[0])
        msub = (slice(mzone[1], mzone[3]),
                slice(mzone[0], mzone[2]))
        cand = (lum[msub] <= face_lum - 50) | (sat[msub] >= 60)
        mname, mmask, _r = get("mouth")
        mrow = {"name": mname, "zone": mzone,
                "candidate_px": int(cand.sum()),
                "flags": []}
        if mmask is None or not mmask.any():
            mrow["flags"].append("missing")
            mrow["unclaimed_candidate_px"] = int(cand.sum())
        else:
            ys, xs = np.nonzero(mmask)
            # mouth px touching the face silhouette edge:
            # a jaw/neck shadow scrap rides the edge, an
            # interior mouth does not (cycle 5319 crops:
            # full-body 11px adjacent outside-face, the
            # schoolgirl open mouth 0)
            edge_px = int((ndimage.binary_dilation(
                ~face_mask, np.ones((3, 3), int))
                & mmask).sum())
            mrow.update({
                "px": int(mmask.sum()), "bbox": _bbox(mmask),
                "centroid": [round(float(xs.mean()), 1),
                             round(float(ys.mean()), 1)],
                "dx_iris_widths": round(
                    float((xs.mean() - cx) / iw), 3),
                "outside_x_frac": round(float(
                    ((xs < mzone[0]) | (xs >= mzone[2]))
                    .mean()), 3),
                "edge_adjacent_px": edge_px,
                "edge_frac": round(
                    edge_px / max(int(mmask.sum()), 1), 3),
                "unclaimed_candidate_px": int(
                    (cand & ~mmask[msub]).sum()),
            })
            if abs(mrow["dx_iris_widths"]) >= 0.35:
                mrow["flags"].append("offset")
            if mrow["outside_x_frac"] >= 0.25:
                mrow["flags"].append("outside-zone")
            if edge_px >= 5 and mrow["edge_frac"] >= 0.02:
                mrow["flags"].append("edge-touching")
            if "offset" in mrow["flags"] \
                    and "edge-touching" in mrow["flags"]:
                mrow["flags"].append("foreign-mass")
            if not mrow["flags"]:
                mrow["flags"].append("plausible")
            extras[view]["mouth_name"] = mname
        out_view["mouth"] = mrow
    return report, extras


def _write(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


COLOUR_MATCH_MAX = 60


def apply_glasses_carve(result_dir, source):
    """Move foreign-mass glasses components to front hair.

    ``source`` is a path or an RGB array matching the canvas
    (split passes its in-memory source).  Only a glasses
    layer judged foreign-mass is touched, and only its
    foreign components (centroid above the iris top or
    below the iris bottom): each moves to the view's front
    hair, original colours, where front hair does not
    already claim (alpha > 12); px front hair already
    claims are counted overlap-skipped and still leave the
    glasses section.  Withheld whole and counted, staying
    visible in glasses: no single front-hair receiver in
    the view, or a component whose median colour sits
    more than 60 from the front-hair median.  In-band
    components and specks stay.  A glasses section emptied
    by the carve is removed (record, composite order,
    file) and named in ``removed_sections``; changed
    records' pixels/bbox ride in ``records`` for callers
    holding their own in-memory manifest.  A judge problem
    applies nothing.  Returns a summary dict; ``applied``
    False means no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "moved_px": 0,
               "overlap_skipped_px": 0, "withheld_px": 0,
               "withheld": {}, "kept_px": 0, "flags": {},
               "removed_sections": [], "records": {},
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
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_feat_")
    try:
        report, extras = _judge(result_dir, source_rgb,
                                plan_dir)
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
            "manifest has no layers list; glasses carve "
            "not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _withhold(name, px, reason):
        summary["withheld_px"] += px
        agg = summary["withheld"].setdefault(
            name, {"px": 0, "reasons": {}})
        agg["px"] += px
        agg["reasons"][reason] = \
            agg["reasons"].get(reason, 0) + px

    # Resolve every move before writing anything.
    planned = []  # (glasses name, receiver name, [masks])
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no glasses judged or carved")
            continue
        grow = vrow["glasses"] or {}
        summary["flags"][view] = grow.get("flags") or []
        if "foreign-mass" not in summary["flags"][view]:
            summary["kept_px"] += grow.get("px") or 0
            continue
        gname = extras.get(view, {}).get("glasses_name")
        masks = extras.get(view, {}).get("foreign_masks") or []
        foreign_px = sum(int(m.sum()) for m in masks)
        summary["kept_px"] += (grow.get("px") or 0) - foreign_px
        if gname is None or len(by_name.get(gname, [])) != 1:
            summary["problems"].append(
                f"{view}: glasses layer without exactly one "
                "manifest record; carve not applied")
            return summary
        receiver = next(
            (n for n in by_name
             if _parse(n)["base"] == "front hair"
             and not _parse(n)["inpainted"]
             and (_parse(n)["view"] or "single") == view), None)
        if receiver is None or len(by_name[receiver]) != 1:
            _withhold(gname, foreign_px,
                      "no-front-hair-receiver")
            continue
        planned.append((gname, receiver, masks))

    plates = {}

    def _plate(name):
        if name not in plates:
            plates[name] = np.array(Image.open(os.path.join(
                result_dir,
                by_name[name][0]["file"])).convert("RGBA"))
        return plates[name]

    changed = set()
    for gname, receiver, masks in planned:
        gplate = _plate(gname)
        rplate = _plate(receiver)
        rmask = rplate[:, :, 3] > 12
        rmed = np.median(
            rplate[:, :, :3][rmask].astype(float), axis=0) \
            if rmask.any() else None
        for mask in masks:
            px = int(mask.sum())
            med = np.median(
                gplate[:, :, :3][mask].astype(float), axis=0)
            if rmed is None or float(np.linalg.norm(
                    med - rmed)) > COLOUR_MATCH_MAX:
                _withhold(gname, px,
                          "receiver-colour-mismatch")
                summary["kept_px"] += px
                continue
            gain = mask & ~rmask
            summary["moved_px"] += int(gain.sum())
            summary["overlap_skipped_px"] += \
                px - int(gain.sum())
            rplate[gain] = gplate[gain]
            rmask |= mask
            gplate[mask] = 0
            changed.update((gname, receiver))

    for name in sorted(changed):
        plate = plates[name]
        record = by_name[name][0]
        mask = plate[:, :, 3] > 10
        if name in {g for g, _r, _m in planned} \
                and not mask.any():
            layers.remove(record)
            order = manifest.get("composite_order")
            if isinstance(order, list) and name in order:
                order.remove(name)
            try:
                os.remove(os.path.join(result_dir,
                                       record["file"]))
            except OSError:
                pass
            summary["removed_sections"].append(name)
            continue
        Image.fromarray(plate).save(
            os.path.join(result_dir, record["file"]))
        record["pixels"] = int(mask.sum())
        record["bbox"] = _bbox(mask)
        summary["records"][name] = {
            "pixels": record["pixels"],
            "bbox": record["bbox"]}
    with open(os.path.join(result_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    return summary


def apply_lash_ring_separation(result_dir, source):
    """Move frame-ring pixels out of the eyelash sections.

    ``source`` is a path or an RGB array matching the
    canvas.  A view is touched only when BOTH eyelash
    layers judge ring-or-lower-mass / iris-overlap AND
    glasses judge foreign-mass, absent-frame-in-eyelash,
    or plausible-but-smaller-than-the-ring-mass (a temple
    scrap; a frame exists and its rings are fused in the
    lashes).
    The mid+bottom-band eyelash pixels move to glasses,
    original colours, where glasses does not already
    claim (alpha > 12); claimed px are counted
    overlap-skipped and still leave the eyelash section.
    The top band stays -- top frame bar and lash stroke
    are fused there, a partial separation.  Glasses is
    created as its own section (parent face, canonical
    glasses z) when absent; an existing glasses section
    whose median colour sits more than 60 from a side's
    ring median withholds that side whole.  One-sided or
    absent frame evidence withholds every ring px counted
    (lower-lash mass is not a frame on suspicion).  An
    eyelash section emptied by the move is removed whole
    and named.  A judge problem applies nothing.  Returns
    a summary dict; ``applied`` False means no file was
    modified.
    """
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "moved_px": 0,
               "overlap_skipped_px": 0, "withheld_px": 0,
               "withheld": {}, "kept_px": 0, "flags": {},
               "created": [], "removed_sections": [],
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
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_feat_")
    try:
        report, extras = _judge(result_dir, source_rgb,
                                plan_dir)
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
            "manifest has no layers list; lash-ring "
            "separation not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _withhold(name, px, reason):
        if not px:
            return
        summary["withheld_px"] += px
        agg = summary["withheld"].setdefault(
            name, {"px": 0, "reasons": {}})
        agg["px"] += px
        agg["reasons"][reason] = \
            agg["reasons"].get(reason, 0) + px

    # Resolve every move before writing anything.
    planned = []  # (view, glasses name or None, [(lash, mask)])
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no lash ring judged or separated")
            continue
        ex = extras.get(view, {})
        ring_masks = ex.get("ring_masks") or {}
        lash_names = ex.get("eyelash_names") or {}
        grow = vrow["glasses"] or {}
        gflags = grow.get("flags") or []
        summary["flags"][view] = {
            "eyelash": {s: (vrow["eyelash"].get(s) or {})
                        .get("flags") or []
                        for s in ("l", "r")},
            "glasses": gflags}
        ring_px = {s: int(m.sum())
                   for s, m in ring_masks.items()}
        for s, row in vrow["eyelash"].items():
            summary["kept_px"] += (row.get("px") or 0) \
                - ring_px.get(s, 0)
        ring_both = all(
            {"ring-or-lower-mass", "iris-overlap"}
            & set(summary["flags"][view]["eyelash"][s])
            for s in ("l", "r"))
        # a plausible glasses section smaller than the
        # ring mass is a temple scrap, not the frame: the
        # frame is still mostly in the lashes (the
        # carve-first stack, cycle 5315 combined
        # measurement -- ring-first merged hair scraps
        # into ring components and the carve then moved
        # only 368 of 826px)
        frame_evidence = bool(
            {"foreign-mass", "absent-frame-in-eyelash"}
            & set(gflags)) or (
            "plausible" in gflags
            and (grow.get("px") or 0)
            < sum(ring_px.values()))
        if not (ring_both and frame_evidence):
            reason = ("frame-evidence-incomplete"
                      if ring_both or frame_evidence
                      or any(ring_px.values())
                      else "no-frame-evidence")
            for s, px in ring_px.items():
                _withhold(lash_names.get(s) or f"eyelash-{s}",
                          px, reason)
                summary["kept_px"] += px
            continue
        gname = ex.get("glasses_name")
        if gname is not None and len(by_name.get(gname, [])) != 1:
            summary["problems"].append(
                f"{view}: glasses layer without exactly one "
                "manifest record; separation not applied")
            return summary
        sides = []
        for s in ("l", "r"):
            name = lash_names.get(s)
            if name is None or len(by_name.get(name, [])) != 1:
                summary["problems"].append(
                    f"{view}: eyelash-{s} without exactly one "
                    "manifest record; separation not applied")
                return summary
            sides.append((name, ring_masks[s]))
        if gname is None:
            face_name = next(
                (n for n in by_name
                 if _parse(n)["base"] == "face"
                 and not _parse(n)["inpainted"]
                 and (_parse(n)["view"] or "single") == view),
                None)
            if face_name is None \
                    or len(by_name[face_name]) != 1:
                summary["problems"].append(
                    f"{view}: no single face layer to parent "
                    "a created glasses section; separation "
                    "not applied")
                return summary
            gname = ("glasses" if view == "single"
                     else f"{view} glasses")
            if gname in by_name:
                summary["problems"].append(
                    f"{gname}: layer already exists -- "
                    "refusing to duplicate a glasses section")
                return summary
            planned.append((view, None, sides, face_name))
        else:
            planned.append((view, gname, sides, None))

    plates = {}

    def _plate(name):
        if name not in plates:
            plates[name] = np.array(Image.open(os.path.join(
                result_dir,
                by_name[name][0]["file"])).convert("RGBA"))
        return plates[name]

    changed = set()
    created_names = set()
    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    for view, gname, sides, face_name in planned:
        if gname is None:
            gname = ("glasses" if view == "single"
                     else f"{view} glasses")
            shape = sides[0][1].shape
            plates[gname] = np.zeros((*shape, 4), np.uint8)
            created_names.add(gname)
        gplate = _plate(gname) if gname not in created_names \
            else plates[gname]
        gmask = gplate[:, :, 3] > 12
        gmed = np.median(
            gplate[:, :, :3][gmask].astype(float), axis=0) \
            if gmask.any() else None
        for lash_name, mask in sides:
            px = int(mask.sum())
            if not px:
                continue
            lplate = _plate(lash_name)
            med = np.median(
                lplate[:, :, :3][mask].astype(float), axis=0)
            if gmed is not None and float(np.linalg.norm(
                    med - gmed)) > COLOUR_MATCH_MAX:
                _withhold(lash_name, px,
                          "receiver-colour-mismatch")
                summary["kept_px"] += px
                continue
            gain = mask & ~gmask
            summary["moved_px"] += int(gain.sum())
            summary["overlap_skipped_px"] += \
                px - int(gain.sum())
            gplate[gain] = lplate[gain]
            gmask |= mask
            lplate[mask] = 0
            changed.update((lash_name, gname))
        if gname in created_names and not gmask.any():
            # every side withheld: create nothing
            created_names.discard(gname)
            plates.pop(gname, None)
            changed.discard(gname)
        elif gname in created_names:
            ys, xs = np.nonzero(gmask)
            layer_id = f"L{next_id:03d}"
            next_id += 1
            fname = "layers/{}_{}.png".format(
                layer_id, gname.replace(" ", "_"))
            os.makedirs(os.path.join(result_dir, "layers"),
                        exist_ok=True)
            Image.fromarray(gplate).save(
                os.path.join(result_dir, fname))
            face_z = by_name[face_name][0].get("z")
            if not isinstance(face_z, (int, float)):
                face_z = 130
            record = {
                "id": layer_id, "name": gname, "file": fname,
                "kind": "cutout", "z": face_z + 195,
                "pivot": [float(xs.mean()),
                          float(ys.mean())],
                "parent": face_name,
                "bbox": _bbox(gmask),
                "pixels": int(gmask.sum()),
                "in_composite": True,
                "taxonomy": {"class": "glasses",
                             "family": "accessory",
                             "kind": "accessory",
                             "status": "emitted",
                             "known": True},
                "recovered": "frame-in-eyelash",
            }
            layers.append(record)
            by_name[gname] = [record]
            summary["created"].append(record)
            order = manifest.get("composite_order")
            if isinstance(order, list):
                zmap = {n: (recs[0].get("z")
                            if len(recs) == 1 else None)
                        for n, recs in by_name.items()}
                pos = len(order)
                for i, other in enumerate(order):
                    oz = zmap.get(other)
                    if isinstance(oz, (int, float)) \
                            and oz > record["z"]:
                        pos = i
                        break
                order.insert(pos, gname)
            changed.discard(gname)

    for name in sorted(changed):
        plate = plates[name]
        record = by_name[name][0]
        mask = plate[:, :, 3] > 10
        if _parse(name)["base"] == "eyelash" \
                and not mask.any():
            layers.remove(record)
            order = manifest.get("composite_order")
            if isinstance(order, list) and name in order:
                order.remove(name)
            try:
                os.remove(os.path.join(result_dir,
                                       record["file"]))
            except OSError:
                pass
            summary["removed_sections"].append(name)
            continue
        Image.fromarray(plate).save(
            os.path.join(result_dir, record["file"]))
        record["pixels"] = int(mask.sum())
        record["bbox"] = _bbox(mask)
        summary["records"][name] = {
            "pixels": record["pixels"],
            "bbox": record["bbox"]}
    with open(os.path.join(result_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    return summary


def apply_mouth_foreign_removal(result_dir, source):
    """Remove a mouth section judged foreign-mass.

    ``source`` is a path or an RGB array matching the
    canvas.  Only a mouth judged BOTH offset and
    edge-touching is touched: the section (record,
    composite order, file) is removed whole and named in
    ``removed_sections``, its px the face plate does not
    already claim (alpha > 12) move to the face in
    original colours so no hole opens, and claimed px are
    counted overlap-skipped.  The view is left
    mouth-missing, named in ``defects`` -- a shadow scrap
    is not shipped as a mouth, and no mouth is invented.
    Offset-but-interior, centred-but-edge-touching and
    plausible mouths withhold whole and counted.  A judge
    problem applies nothing.  Returns a summary dict;
    ``applied`` False means no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "moved_px": 0,
               "overlap_skipped_px": 0, "withheld_px": 0,
               "withheld": {}, "kept_px": 0, "flags": {},
               "removed_sections": [], "records": {},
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
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_feat_")
    try:
        report, extras = _judge(result_dir, source_rgb,
                                plan_dir)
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
            "manifest has no layers list; mouth foreign "
            "removal not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _withhold(name, px, reason):
        if not px:
            return
        summary["withheld_px"] += px
        agg = summary["withheld"].setdefault(
            name, {"px": 0, "reasons": {}})
        agg["px"] += px
        agg["reasons"][reason] = \
            agg["reasons"].get(reason, 0) + px

    # Resolve every removal before writing anything.
    planned = []  # (view, mouth name, face name)
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no mouth judged or removed")
            continue
        mrow = vrow["mouth"] or {}
        mflags = mrow.get("flags") or []
        summary["flags"][view] = mflags
        mpx = mrow.get("px") or 0
        ex = extras.get(view, {})
        mname = ex.get("mouth_name")
        if "foreign-mass" not in mflags:
            if mpx:
                reason = ("offset-interior"
                          if "offset" in mflags else
                          "edge-touching-centred"
                          if "edge-touching" in mflags else
                          "plausible")
                _withhold(mname or "mouth", mpx, reason)
                summary["kept_px"] += mpx
            continue
        face_name = ex.get("face_name")
        if mname is None or len(by_name.get(mname, [])) != 1 \
                or face_name is None \
                or len(by_name.get(face_name, [])) != 1:
            summary["problems"].append(
                f"{view}: mouth/face without exactly one "
                "manifest record; removal not applied")
            return summary
        planned.append((view, mname, face_name))

    for view, mname, face_name in planned:
        mrec = by_name[mname][0]
        frec = by_name[face_name][0]
        mplate = np.array(Image.open(os.path.join(
            result_dir, mrec["file"])).convert("RGBA"))
        fplate = np.array(Image.open(os.path.join(
            result_dir, frec["file"])).convert("RGBA"))
        mmask = mplate[:, :, 3] > 10
        fmask = fplate[:, :, 3] > 12
        gain = mmask & ~fmask
        summary["moved_px"] += int(gain.sum())
        summary["overlap_skipped_px"] += \
            int(mmask.sum()) - int(gain.sum())
        if gain.any():
            fplate[gain] = mplate[gain]
            Image.fromarray(fplate).save(
                os.path.join(result_dir, frec["file"]))
            new_mask = fplate[:, :, 3] > 10
            frec["pixels"] = int(new_mask.sum())
            frec["bbox"] = _bbox(new_mask)
            summary["records"][face_name] = {
                "pixels": frec["pixels"],
                "bbox": frec["bbox"]}
        layers.remove(mrec)
        order = manifest.get("composite_order")
        if isinstance(order, list) and mname in order:
            order.remove(mname)
        try:
            os.remove(os.path.join(result_dir, mrec["file"]))
        except OSError:
            pass
        summary["removed_sections"].append(mname)
        summary["defects"].append(
            f"{view}: mouth section removed as foreign-mass "
            "(offset + edge-touching jaw/neck scrap); view "
            "is mouth-missing, no mouth invented")
    with open(os.path.join(result_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    return summary


def format_report(report):
    lines = [f"feature judge: {report['result_dir']}",
             report["disclaimer"]]
    for problem in report["problems"]:
        lines.append(f"  problem: {problem}")
    for view, vrow in sorted(report["views"].items()):
        lines.append(f"  {view}: plan={vrow['plan_verdict']}")
        for side, row in sorted(vrow["eyelash"].items()):
            lines.append(f"    eyelash-{side}: {row['flags']}")
        if vrow["glasses"]:
            lines.append(
                f"    glasses: {vrow['glasses']['flags']} "
                f"dark_in_eyelash="
                f"{vrow['glasses']['dark_in_eyelash_px']}")
        if vrow["mouth"]:
            lines.append(
                f"    mouth: {vrow['mouth']['flags']} "
                f"unclaimed="
                f"{vrow['mouth'].get('unclaimed_candidate_px')}")
    return "\n".join(lines)
