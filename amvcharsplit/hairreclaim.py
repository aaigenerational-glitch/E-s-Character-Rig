"""Hair-ownership reclaim from the hair_seg prior
(queue item 1 adoption + item 3, cycle 5356).

Research source: Motion Comic Lite ``hair_seg.onnx``
(Sad-Salad/motioncomic-lite-onnx, Apache-2.0, distilled
from See-through hair layers), benchmarked cycle 5298:
adopt as the hair-ownership prior for single images with
arm/body carve arbitration, never raw.  Weights are not
vendored; the caller passes a local model path or a
probability mask.  Nothing is uploaded.

Crop-level defect this changes (cycle 5352 fresh split of
John's 160x501 schoolgirl, crops inspected): the visible
green side hair is not a hair section at all -- the left
lock is the whole ``topwear`` layer (1,176px, median
source RGB 60,161,38, x7-56 y81-185, a green hair lock
labelled garment), the right lock rides ``hair base``,
and 706px of candidate hair sits inside the fused
``neck`` jacket mass; ``front hair`` is only the mustard
crown.  Colour arbitration cannot fix this: the donor's
own dominant colour IS the hair (foreign-carve's
prototype inverts), and the hair is a mustard-to-green
gradient, so no single hair median matches both ends.
The hair_seg letterbox candidate (prob > 0.5) covers
1,042/1,176 topwear px and 706 neck px on that output
while touching 0 leg/footwear px; squash framing misses
the strands on this tall canvas, so letterbox is the
reclaim framing (the 5298 squash verdict was precision
on near-square baselines, not tall single figures).

Arbitration, so the prior is never adopted raw:
- candidate px need prob >= 0.7, must sit inside the
  stored silhouette, outside every visible-hair section
  (front/back/strand cutouts) and outside feature
  territory (iris/eyewhite/lash/brow/nose/mouth/blush/
  glasses/ear -- the candidate covers the brows under
  the fringe, and brows stay brows);
- the px's SOURCE colour must sit within 60 of a major
  palette band (>= 4% share) of the source colours under
  the stored hair claim (visible + base), so a candidate
  error over skin/jacket is withheld, while both ends
  of a two-tone gradient pass on their own bands;
- each surviving component >= 50px becomes its OWN
  ``front hair piece NN`` section in source colours,
  never merged into front hair or another piece;
  smaller components are withheld and counted;
- donor disposition per px: cutout donors lose the px
  (visible ownership transfers); completed plates whose
  stored colour is far from the source colour are
  redrawn underlay and stay underneath -- that overdraw
  is the standard; a completed plate whose stored colour
  matches the source (<= 30) is misnamed visible mass,
  not underlay, and loses the px like a cutout -- except
  face and hair base, which are underlay by design (the
  blank plate and the hair underlay must stay whole
  under the reclaimed piece; on stored full-body this
  keeps 613 baked-hair px in the face plate instead of
  holing it).  A donor that would empty keeps its px
  and is named, never shipped as a 0px section.

Donor-leftover completion (cycle 5358): reclaim runs
after the debris stage, so the cut itself fragments
donors -- on John's stored output the misnamed
``topwear`` was left as 379px in 17 components, green
strand debris earning QA's detached-debris flag, most
of it candidate px withheld only because the
prob>=0.7/palette components fragmented under 50px.
A remaining donor component (>= 3px, donor actually
lost px, never face/hair base) whose px are majority
prob >= 0.5, whose median source colour sits within
60 of a hair band, with no feature-territory overlap,
and which touches exactly ONE reclaimed piece joins
that piece in source colours -- completing the same
lock (debris.py's merge-parent precedent), never
merging two named sections.  Components touching
zero or several reclaimed pieces, off-band, or
low-probability stay in the donor, counted by reason;
a donor the joins would empty keeps them, named.
"""

import json
import os
import re

from .celcomplete import MINOR_BAND_SHARE, _palette
from .taxonomy import parse_layer_name

HAIRRECLAIM_VERSION = 1
CLAIM_ALPHA = 12
PROB_MIN = 0.7
COMPONENT_MIN_PX = 50
LEFTOVER_MIN_PX = 3
LEFTOVER_PROB_MIN = 0.5
BAND_DIST_MAX = 60.0
UNDERLAY_DIST = 30.0
VISIBLE_HAIR_BASES = ("front hair", "back hair", "hair strand")
HAIR_BASES = VISIBLE_HAIR_BASES + ("hair base",)
FEATURE_BASES = ("iris", "eyewhite", "eyelash", "eyebrow",
                 "nose", "mouth", "blush", "glasses", "ear")
DISCLAIMER = ("hair reclaim proposals from the Apache-2.0 "
              "hair_seg prior with colour/feature "
              "arbitration; a named piece is a proposal "
              "to crop-inspect, not recovered art")


def _parse(name):
    try:
        return parse_layer_name(name)
    except (ValueError, TypeError):
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def hair_prob_from_model(model_path, rgb, framing="letterbox"):
    """hair_seg probability mask at source resolution.

    Local inference only; weights are the caller's file
    (Apache-2.0, not vendored)."""
    import onnxruntime as ort

    from .backends import frugal_session_options
    from .maskbench import _run_session
    session = ort.InferenceSession(
        model_path, sess_options=frugal_session_options(ort),
        providers=["CPUExecutionProvider"])
    return _run_session(session, rgb, framing)


def _load(result_dir):
    """(manifest, source_rgb, layers, problems).

    layers: name -> {record, rgba, mask, base, view, kind}.
    Unusable plates are named problems; the caller applies
    nothing when problems exist."""
    import numpy as np
    from PIL import Image

    problems = []
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        return None, None, {}, [f"manifest unreadable: {e}"]
    if not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        return None, None, {}, ["manifest is not a usable "
                                "layer manifest"]
    try:
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
    except Exception as e:
        return manifest, None, {}, [f"source unreadable: {e}"]
    layers = {}
    for layer in manifest["layers"]:
        if not isinstance(layer, dict) \
                or not isinstance(layer.get("name"), str) \
                or not isinstance(layer.get("file"), str):
            problems.append("layer record without name/file")
            continue
        name = layer["name"]
        if name in layers:
            problems.append(f"{name}: duplicate layer name")
            continue
        parsed = _parse(name)
        if parsed["base"] is None:
            problems.append(f"{name}: unknown layer, not judged")
            continue
        try:
            rgba = np.array(Image.open(os.path.join(
                result_dir, layer["file"])).convert("RGBA"))
        except Exception as e:
            problems.append(f"{name}: unreadable: {e}")
            continue
        if rgba.shape[:2] != source.shape[:2]:
            problems.append(
                f"{name}: canvas {rgba.shape[:2]} != "
                f"source {source.shape[:2]}")
            continue
        if not (rgba[:, :, 3] < 250).any():
            problems.append(f"{name}: no alpha (flattened plate)")
            continue
        layers[name] = {
            "record": layer, "rgba": rgba,
            "mask": rgba[:, :, 3] > CLAIM_ALPHA,
            "base": parsed["base"], "view": parsed["view"],
            "kind": layer.get("kind")}
    if not layers:
        problems.append("no readable layers")
    return manifest, source, layers, problems


def reclaim_plan(result_dir, prob, prob_min=PROB_MIN):
    """Judge candidate hair px against stored ownership.

    Returns a plan dict (components with masks, donor
    removals, withheld counts, problems); reads only."""
    import cv2
    import numpy as np

    manifest, source, layers, problems = _load(result_dir)
    plan = {"version": HAIRRECLAIM_VERSION,
            "disclaimer": DISCLAIMER, "problems": problems,
            "components": [], "withheld": {},
            "candidate_px": 0, "bands": [],
            "leftover": [], "leftover_withheld": {}}
    if problems:
        return plan
    prob = np.asarray(prob, dtype=np.float64)
    if prob.shape != source.shape[:2]:
        plan["problems"].append(
            f"prob mask {prob.shape} != source "
            f"{source.shape[:2]}")
        return plan

    def union(bases, kinds=None):
        out = np.zeros(source.shape[:2], bool)
        for info in layers.values():
            if info["base"] in bases and (
                    kinds is None or info["kind"] in kinds):
                out |= info["mask"]
        return out

    silhouette = union(tuple({i["base"]
                              for i in layers.values()}))
    visible_hair = union(VISIBLE_HAIR_BASES)
    hair_claim = union(HAIR_BASES)
    feature = union(FEATURE_BASES)
    if not hair_claim.any():
        plan["problems"].append(
            "no stored hair claim to take palette bands from")
        return plan
    bands = [b for b in _palette(source[hair_claim])
             if b[1] >= MINOR_BAND_SHARE]
    if not bands:
        plan["problems"].append("no major hair palette band")
        return plan
    plan["bands"] = [{"rgb": list(c), "share": s}
                     for c, s in bands]
    centres = np.array([b[0] for b in bands], dtype=np.float64)
    src = source.astype(np.float64)
    band_dist = np.sqrt(
        ((src[:, :, None, :] - centres[None, None]) ** 2)
        .sum(axis=3)).min(axis=2)

    candidate = prob >= prob_min
    plan["candidate_px"] = int(candidate.sum())
    withheld = plan["withheld"]

    def count(reason, mask):
        n = int(mask.sum())
        if n:
            withheld[reason] = withheld.get(reason, 0) + n

    count("outside-silhouette", candidate & ~silhouette)
    count("already-visible-hair", candidate & visible_hair)
    rest = candidate & silhouette & ~visible_hair
    count("feature-territory", rest & feature)
    rest &= ~feature
    count("off-hair-palette", rest & (band_dist > BAND_DIST_MAX))
    rest &= band_dist <= BAND_DIST_MAX

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        rest.astype(np.uint8), connectivity=8)
    for label in range(1, n):
        size = int(stats[label, cv2.CC_STAT_AREA])
        comp = labels == label
        if size < COMPONENT_MIN_PX:
            count("small-component", comp)
            continue
        donors = {}
        removals = {}
        kept_underlay = {}
        views = {}
        for name, info in layers.items():
            claim = comp & info["mask"]
            px = int(claim.sum())
            if not px or info["base"] in HAIR_BASES:
                continue
            donors[name] = px
            if info["view"]:
                views[info["view"]] = \
                    views.get(info["view"], 0) + px
            if info["base"] in ("face", "hair base"):
                kept_underlay[name] = px
            elif info["kind"] == "completed":
                dist = np.sqrt(
                    ((info["rgba"][:, :, :3].astype(np.float64)
                      - src) ** 2).sum(axis=2))
                visible_mass = claim & (dist <= UNDERLAY_DIST)
                underlay = claim & ~visible_mass
                if underlay.any():
                    kept_underlay[name] = int(underlay.sum())
                if visible_mass.any():
                    removals[name] = visible_mass
            else:
                removals[name] = claim
        ys, xs = np.nonzero(comp)
        plan["components"].append({
            "px": size, "mask": comp,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "view": (max(views, key=views.get)
                     if views else None),
            "donors": donors, "removals": removals,
            "kept_underlay": kept_underlay})
    plan["components"].sort(key=lambda c: -c["px"])

    # Donor-leftover completion (cycle 5358, see module
    # docstring): judge what the cut leaves fragmented
    # in each donor that actually loses px.
    removal_union = {}
    for comp in plan["components"]:
        for name, mask in comp["removals"].items():
            if name in removal_union:
                removal_union[name] |= mask
            else:
                removal_union[name] = mask.copy()
    lw = plan["leftover_withheld"]

    def lcount(reason, px):
        if px:
            lw[reason] = lw.get(reason, 0) + px

    kernel = np.ones((3, 3), np.uint8)
    for name, removed in sorted(removal_union.items()):
        info = layers[name]
        if info["base"] in ("face", "hair base"):
            continue
        remaining = info["mask"] & ~removed
        if not remaining.any():
            continue
        n, labels, stats, _ = \
            cv2.connectedComponentsWithStats(
                remaining.astype(np.uint8), connectivity=8)
        for label in range(1, n):
            size = int(stats[label, cv2.CC_STAT_AREA])
            if size < LEFTOVER_MIN_PX:
                lcount("leftover-speck", size)
                continue
            comp = labels == label
            if (comp & feature).any():
                lcount("leftover-feature-territory", size)
                continue
            if float((prob[comp] >= LEFTOVER_PROB_MIN)
                     .mean()) < 0.5:
                lcount("leftover-low-probability", size)
                continue
            median = np.median(src[comp], axis=0)
            if float(np.sqrt(((centres - median) ** 2)
                             .sum(axis=1)).min()) \
                    > BAND_DIST_MAX:
                lcount("leftover-off-hair-palette", size)
                continue
            dilated = cv2.dilate(
                comp.astype(np.uint8), kernel).astype(bool)
            touching = [i for i, c in
                        enumerate(plan["components"])
                        if (dilated & c["mask"]).any()]
            if not touching:
                lcount("leftover-touches-no-piece", size)
                continue
            if len(touching) > 1:
                lcount("leftover-ambiguous-piece", size)
                continue
            plan["leftover"].append({
                "donor": name, "component": touching[0],
                "px": size, "mask": comp})
    return plan


def apply_hair_reclaim(result_dir, prob, prob_min=PROB_MIN):
    """Create reclaimed hair pieces in place.

    Every plate is computed in memory before the first
    write; a judge problem applies nothing.  Returns a
    summary dict; ``applied`` False means no file was
    modified (including the no-component case)."""
    import numpy as np
    from PIL import Image

    summary = {"applied": False, "created": [],
               "reclaimed_px": 0, "removed_px": {},
               "kept_underlay_px": {}, "withheld": {},
               "candidate_px": 0, "defects": [],
               "problems": [], "records": {},
               "version": HAIRRECLAIM_VERSION,
               "bands_rgb": [],
               "leftover_joined_px": {},
               "leftover_withheld": {}}
    plan = reclaim_plan(result_dir, prob, prob_min)
    summary["withheld"] = plan["withheld"]
    summary["leftover_withheld"] = plan["leftover_withheld"]
    summary["candidate_px"] = plan["candidate_px"]
    if plan["problems"]:
        summary["problems"] = list(plan["problems"])
        return summary
    if not plan["components"]:
        summary["defects"].append(
            "no reclaimable hair component >= "
            f"{COMPONENT_MIN_PX}px; nothing applied")
        return summary
    manifest, source, layers, problems = _load(result_dir)
    if problems:  # pragma: no cover - plan already judged
        summary["problems"] = problems
        return summary

    # Donor-empty guard across all components first.
    removal_total = {}
    for comp in plan["components"]:
        for name, mask in comp["removals"].items():
            removal_total[name] = removal_total.get(name, 0) \
                + int(mask.sum())
    emptying = {name for name, px in removal_total.items()
                if px >= int(layers[name]["mask"].sum())}

    plates = {name: info["rgba"].copy()
              for name, info in layers.items()}
    changed = set()
    for comp in plan["components"]:
        for name, mask in comp["removals"].items():
            if name in emptying:
                summary["defects"].append(
                    f"{name}: reclaim would empty the donor; "
                    "its px stay and duplicate the new hair "
                    "piece -- named, not shipped empty")
                continue
            plates[name][mask] = 0
            changed.add(name)
            summary["removed_px"][name] = \
                summary["removed_px"].get(name, 0) \
                + int(mask.sum())
        for name, px in comp["kept_underlay"].items():
            summary["kept_underlay_px"][name] = \
                summary["kept_underlay_px"].get(name, 0) + px

    # Donor-leftover completion (cycle 5358): accepted
    # leftover components join the one reclaimed piece
    # they touch; the donor-empty guard covers the joins
    # too, so a donor is never shipped empty.
    leftover_by_donor = {}
    for item in plan["leftover"]:
        leftover_by_donor.setdefault(
            item["donor"], []).append(item)
    for name, items in sorted(leftover_by_donor.items()):
        join_px = sum(i["px"] for i in items)
        if name in emptying or removal_total.get(name, 0) \
                + join_px >= int(layers[name]["mask"].sum()):
            summary["defects"].append(
                f"{name}: {join_px}px hair leftover withheld "
                "-- joining it would empty the donor; "
                "named, not shipped empty")
            summary["leftover_withheld"][
                "leftover-would-empty-donor"] = \
                summary["leftover_withheld"].get(
                    "leftover-would-empty-donor", 0) + join_px
            continue
        for item in items:
            comp = plan["components"][item["component"]]
            # union count, not a sum: leftover px can
            # already sit inside the piece where the
            # donor plate was kept as underlay (5358
            # measurement: 122 of 259px overlapped)
            comp["mask"] = comp["mask"] | item["mask"]
            comp["px"] = int(comp["mask"].sum())
            ys, xs = np.nonzero(comp["mask"])
            comp["bbox"] = [int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1,
                            int(ys.max()) + 1]
            plates[name][item["mask"]] = 0
            changed.add(name)
            summary["removed_px"][name] = \
                summary["removed_px"].get(name, 0) \
                + item["px"]
            summary["leftover_joined_px"][name] = \
                summary["leftover_joined_px"].get(name, 0) \
                + item["px"]
        summary["defects"].append(
            f"{name}: {join_px}px fragmented hair leftover "
            f"in {len(items)} component(s) joined the "
            "reclaimed piece each touches (majority "
            "prob>=0.5, hair-band median, no feature "
            "overlap) -- completing the lock, not merging "
            "sections")

    used_names = set(layers)
    next_id = 1
    for layer in manifest["layers"]:
        m = re.match(r"L(\d+)$", str(layer.get("id", ""))) \
            if isinstance(layer, dict) else None
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    new_records = []
    for comp in plan["components"]:
        view = comp["view"]
        prefix = f"{view} " if view else ""
        nums = [_parse(n)["piece"] for n in used_names
                if _parse(n)["base"] == "front hair"
                and _parse(n)["view"] == view
                and _parse(n)["piece"]]
        piece_no = (max(nums) + 1) if nums else 1
        new_name = f"{prefix}front hair piece {piece_no:02d}"
        if new_name in used_names:
            summary["problems"].append(
                f"{new_name}: reclaim name already exists; "
                "nothing applied")
            return summary
        used_names.add(new_name)
        rgba = np.zeros(source.shape[:2] + (4,), np.uint8)
        rgba[:, :, :3][comp["mask"]] = source[comp["mask"]]
        rgba[:, :, 3][comp["mask"]] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(
            layer_id, new_name.replace(" ", "_"))
        parent = f"{prefix}front hair"
        if parent not in layers:
            parent = None
        pz = layers[parent]["record"].get("z") \
            if parent else None
        if not isinstance(pz, (int, float)) \
                or isinstance(pz, bool):
            pz = 150
        ys, xs = np.nonzero(comp["mask"])
        record = {
            "id": layer_id, "name": new_name, "file": fname,
            "kind": "cutout", "z": pz + 1,
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": parent, "bbox": comp["bbox"],
            "pixels": comp["px"], "in_composite": True,
            "taxonomy": {"class": "front hair",
                         "family": "hair", "kind": "hair",
                         "status": "emitted", "known": True},
            "hair_role": "front",
            "hair_reclaim": (
                "visible hair reclaimed from "
                + ", ".join(sorted(comp["donors"]))
                + " by the hair_seg prior (Apache-2.0) "
                "with palette/feature arbitration "
                "(cycle 5356); own piece, never merged"),
            # Structured donor provenance (cycle 5359):
            # downstream stages judge border contact
            # against what this territory WAS before the
            # reclaim -- neck-clean's torso-garment
            # evidence bordered the misnamed topwear lock
            # and vanished once it became hair.
            "hair_reclaim_donors": {
                k: int(v) for k, v in
                sorted(comp["donors"].items())},
        }
        new_records.append((record, rgba))
        summary["created"].append(record)
        summary["reclaimed_px"] += comp["px"]
        summary["defects"].append(
            f"{new_name}: {comp['px']}px visible hair "
            "reclaimed from "
            + ", ".join(f"{k} {v}px" for k, v in
                        sorted(comp["donors"].items()))
            + "; own section in source colours")

    # QA palette arbitration (cycle 5357): record the
    # major source-colour bands of the RECLAIMED px, so
    # qa.py can append them as hair prototypes -- without
    # them the purity classifier learns the reclaimed
    # colour (5356: green) as the donor family's colour
    # from the misnamed layer's leftovers and flags the
    # real locks as topwear-coloured.  Bands come from
    # reclaimed px only, never the whole hair claim.
    _union = np.zeros(source.shape[:2], bool)
    for comp in plan["components"]:
        _union |= comp["mask"]
    summary["bands_rgb"] = [
        [int(v) for v in centre]
        for centre, share in _palette(source[_union])
        if share >= MINOR_BAND_SHARE]

    # All computed; now write donors, pieces, manifest.
    os.makedirs(os.path.join(result_dir, "layers"),
                exist_ok=True)
    for name in sorted(changed):
        Image.fromarray(plates[name]).save(os.path.join(
            result_dir, layers[name]["record"]["file"]))
        record = layers[name]["record"]
        claimed = plates[name][:, :, 3] > CLAIM_ALPHA
        ys, xs = np.nonzero(claimed)
        record["pixels"] = int(claimed.sum())
        record["bbox"] = (
            [int(xs.min()), int(ys.min()),
             int(xs.max()) + 1, int(ys.max()) + 1]
            if len(xs) else None)
        pivot = record.get("pivot")
        if len(xs) and not (
                isinstance(pivot, (list, tuple))
                and len(pivot) == 2
                and record["bbox"][0] <= pivot[0]
                < record["bbox"][2]
                and record["bbox"][1] <= pivot[1]
                < record["bbox"][3]):
            record["pivot"] = [float(xs.mean()),
                               float(ys.mean())]
        summary["records"][name] = {
            "pixels": record["pixels"],
            "bbox": record["bbox"],
            "pivot": record.get("pivot")}
    for record, rgba in new_records:
        Image.fromarray(rgba).save(os.path.join(
            result_dir, record["file"]))
        manifest["layers"].append(record)
    order = manifest.get("composite_order")
    if isinstance(order, list):
        records = {l["name"]: l for l in manifest["layers"]
                   if isinstance(l, dict)}
        for record, _rgba in new_records:
            pos = len(order)
            for i, other in enumerate(order):
                oz = (records.get(other) or {}).get("z")
                if isinstance(oz, (int, float)) \
                        and oz > record["z"]:
                    pos = i
                    break
            order.insert(pos, record["name"])
    summary["applied"] = True
    manifest["hair_reclaim"] = summary
    with open(os.path.join(result_dir, "manifest.json"),
              "w") as f:
        json.dump(manifest, f, indent=2)
    return summary


def format_summary(summary):
    lines = [f"hair reclaim: {DISCLAIMER}"]
    for problem in summary["problems"]:
        lines.append(f"problem: {problem}")
    lines.append(
        f"candidate {summary['candidate_px']}px, "
        f"reclaimed {summary['reclaimed_px']}px into "
        f"{len(summary['created'])} piece(s), withheld "
        + (", ".join(f"{k} {v}px" for k, v in
                     sorted(summary["withheld"].items()))
           or "none"))
    lines.extend(summary["defects"])
    return "\n".join(lines)
