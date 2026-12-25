"""Blink / eye-motion QA (audit D2).

B9 (eyestack) judges whether the eye parts EXIST and are clean.
Nothing judged whether they can MOVE, which is the point of
splitting them:

- Blink: there is no eyelid layer in the taxonomy, so a blink
  must be faked by sweeping a skin cover down over the eye
  footprint (eyewhite + iris + eyelash, hole-filled).  That
  needs (a) face skin in the travel path directly above the
  footprint to borrow / match, and (b) a lid shape at least
  the footprint.  Schoolgirl has no eyewhites and glasses
  spanning the whole eye band, so its blink cover would have
  to cross the frames; sheet front has 3/8px speck irises and
  no face at all -- no blink is possible and nothing said so.
- Iris travel: an iris that fills its pocket edge-to-edge
  cannot look left/right/up/down; sliding it exposes the
  pocket rim / face behind.  Clearance is measured per
  direction from the iris bbox to the pocket bbox, and iris
  pixels overlapping eyewhite pixels (double cover) are
  named -- moving that iris uncovers a second copy edge.
- Brow travel: brows raise into the fringe.  Clearance from
  brow top to the lowest front-hair / strand / hair-base
  pixel in the brow's columns, and brow pixels already under
  hair (overlap), decide how far a brow can travel before it
  disappears under / collides with the hair mass.
- Glasses: must sit ABOVE iris/eyewhite/eyelash/brow in z
  (frames in front of the features they cross) and be
  parented to an emitted layer; glasses pixels over the iris
  itself are named (a blink lid sweeping under the frames
  vs over them is a different rig).

This is a judge on a COPY of stored layers (result folder
never modified, NOT wired into split).  Where a face median
exists it also writes a redrawn closed-lid proposal per eye
(footprint shape in the face median, marked redrawn, never
recovered art) so the blink cover can be crop-judged.

``python -m amvcharsplit eye-motion <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_eye_motion/`` beside
the result folder).

Unusable inputs are named problems, never judged (loop cycle
5208, mirroring piece-count 5207; D2 was the last unmirrored
prototype judge): a list manifest, string layers/layer and an
int layer name crashed the judge with AttributeError, a
nameless layer was silently carried, an int file crashed
os.path.join, an alpha-less flattened face/iris converted to
a full-canvas opaque slab (footprint the whole canvas, face
median poisoned), a thumbnail face/iris crashed the mask
arithmetic on a broadcast error, the recorded canvas was
ignored, two layers named "iris-l (full circle)" kept the
larger duplicate so the original iris was lost (a duplicate
hair layer likewise fused into the hair union), a string
glasses z crashed the z comparison while a NaN z and an int
parent passed unnamed, and an unreadable manifest wrote no
report.json.  Plates must be regular files, decodable,
canvas-sized (or the view's modal plate size when the canvas
record is unusable, itself a named problem) and carrying
alpha; excluded plates are neither eye parts, face, hair nor
glasses, duplicate names keep the first usable plate (flat
first + healthy duplicate judges the duplicate), a second
alias layer for one eye part is named and never replaces the
first, piece-numbered eye parts union into their part, the
healthy eyes still judge, and report.json is written even
when nothing judges.

Unknown combined layers are named, never silently absorbed
(loop cycle 5275, mirror of the 5264-5274 unknown-drop
series): a usable unknown ("front hair combined", bare
"hair") was already named, but an unknown ``_inpainted``
twin was counted as a routine excluded twin, glasses
parented to the combined layer (or to a scene plate) passed
as following the head, and a manifest with no judgeable eye
parts read as an empty report with no omission named.  An
unknown twin is now a named problem and not counted as a
routine exclusion, a glasses parent must resolve to a known
non-scene emitted section, and the no-eye-parts-judged
omission is named whenever nothing judges.

A join recorded under a known name (``iris-l`` combined_from
iris-l+iris-r, or kind ``combined``, loop cycle 5290, mirror
of strict QA gate 10 / debris + edge-clean 5289) is named too
and excluded from every role -- eye part, face skin, hair
union, brow, glasses and glasses parent alike; it judged as
the clean iris/face/hair with problems [], and a joined
``_inpainted`` twin was counted as a routine exclusion.  A
single-constituent combine is a rename and stays clean; a
joined-only layer names the omission beside it.
"""
import json
import os
import re

from .neckclean import _canvas_size
from .taxonomy import CLASSES, parse_layer_name, resolve_reference

# Scene plates (taxonomy kind "scene") cannot carry the
# glasses: frames parented to background/prop do not follow
# the head (cycle 5275).
SCENE_BASES = tuple(sorted(
    b for b, (_fam, kind, _status) in CLASSES.items()
    if kind == "scene"))

CLAIM_ALPHA = 12
EYE_BASES = ("eyewhite", "iris", "eyelash")
HAIR_BASES = ("front hair", "hair base", "hair strand",
              "back hair")
# A blink lid needs skin evidence in at least this share of
# the travel rectangle above the footprint; below it the lid
# colour/shape is mostly invented.
LID_SKIN_MIN = 0.35
# Iris clearance below this share of iris width/height means
# the iris is effectively pinned in that direction.
TRAVEL_MIN_FRAC = 0.08
DISCLAIMER = ("closed-lid proposals are redrawn from the eye "
              "footprint in the stored face median -- not "
              "recovered art; motion verdicts judge stored "
              "layers only")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5290): a recorded combine
    of several distinct constituents, or kind "combined"
    without a single constituent, is a joined piece even
    under a known name; a single-constituent combine is a
    rename and stays clean."""
    constituents = layer.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (layer.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    if not joined:
        return None
    src = (f" of {constituents}"
           if isinstance(constituents, list) and constituents
           else "")
    return (f"{name}: combined layer{src} -- a joined "
            "piece, not its own section; not judged as an "
            "eye part, face, hair, brow or glasses, never a "
            "glasses parent, and its pixels are "
            "unaccounted in this report")


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


def judge_eye_motion(result_dir, out_dir):
    """Run the D2 judge; write lid proposals + report.json
    under ``out_dir``, return the report."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    os.makedirs(out_dir, exist_ok=True)
    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "views": [], "disclaimer": DISCLAIMER,
              "excluded": {"inpainted": 0}}
    problems = report["problems"]

    def finish():
        with open(os.path.join(out_dir, "report.json"),
                  "w") as f:
            json.dump(report, f, indent=2, default=str)
        return report

    manifest, problem = _load_manifest(result_dir)
    if problem:
        problems.append(problem)
        return finish()
    if not isinstance(manifest, dict):
        problems.append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing judged -- "
            "re-split, or restore the original manifest")
        return finish()
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        problems.append(
            "manifest.json layers is not a list of layer "
            "objects; nothing judged -- re-split, or restore "
            "the original manifest")
        return finish()
    canvas = _canvas_size(manifest)
    if canvas is None and layers:
        problems.append(
            "manifest.json canvas is missing or unusable; "
            "plate size is judged against each view's most "
            "common plate size instead of the recorded canvas")

    # Shape-validate and inspect plates before judging any of
    # them (cycle 5208, mirror of piece-count 5207): a list
    # manifest, string layers/layer and an int layer name
    # crashed judge_eye_motion with AttributeError, a
    # nameless layer was silently carried, an int file
    # crashed os.path.join, an alpha-less flattened
    # face/iris converted to a full-canvas opaque slab, a
    # thumbnail crashed the mask arithmetic, the recorded
    # canvas was ignored, duplicate names kept the larger
    # plate so the original was lost, a string glasses z
    # crashed the z comparison while a NaN z and an int
    # parent passed unnamed, and an unreadable manifest
    # wrote no report.json.  Excluded plates are neither
    # eye parts, face, hair nor glasses; healthy eyes
    # still judge.
    candidates = []       # name-usable layers, plate unchecked
    names = set()         # known non-scene names (glasses parent)
    joined_names = set()  # known-name joins (never a parent)
    seen_unknown_twins = set()
    for layer in layers:
        if not isinstance(layer, dict):
            problems.append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not judged")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append(
                f"layer with unusable name {name!r} skipped, "
                "not judged")
            continue
        parsed = parse_layer_name(name)
        if parsed["inpainted"]:
            if parsed["base"] is None:
                # Twin of a joined/lookalike layer: its pixels
                # belong to no known section, so it is named,
                # not counted as a routine completion twin
                # (cycle 5275).  Duplicate named once.
                if name not in seen_unknown_twins:
                    seen_unknown_twins.add(name)
                    problems.append(
                        f"{name}: unknown base, not judged "
                        f"(combined/lookalike _inpainted twin, "
                        f"pixels unaccounted)")
                continue
            if not _joined_problem(name, layer):
                report["excluded"]["inpainted"] += 1
                continue
            # A joined twin is named below on its usable
            # plate (cycle 5290), not counted as a routine
            # completion; it falls through to plate checks
            # and is excluded from every role there.
        if parsed["base"] is not None and \
                parsed["base"] not in SCENE_BASES \
                and not parsed["inpainted"]:
            if _joined_problem(name, layer):
                joined_names.add(name)
            else:
                names.add(name)
        parent = layer.get("parent")
        if parent is not None and not isinstance(parent, str):
            problems.append(
                f"{name}: unusable parent {parent!r}; parent "
                "ignored, not a head to follow")
            parent = None
        z = layer.get("z")
        if z is not None and (isinstance(z, bool)
                              or not isinstance(z, (int, float))
                              or z != z
                              or abs(z) == float("inf")):
            problems.append(
                f"{name}: unusable z {z!r}; z ignored, not "
                "a stacking order")
            z = None
        cand = {"name": name, "parent": parent, "z": z,
                "file": layer.get("file"), "rgba": None,
                "size": None, "parsed": parsed, "layer": layer}
        candidates.append(cand)
        fname = cand["file"]
        if not isinstance(fname, str) or not fname.strip():
            problems.append(
                f"{name}: unusable file {fname!r}; plate "
                "excluded, not judged")
            continue
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            problems.append(
                f"{name}: file {fname!r} is missing or not a "
                "regular file; plate excluded, not judged")
            continue
        try:
            with Image.open(path) as img:
                has_alpha = img.mode in ("RGBA", "LA", "PA") or \
                    "transparency" in img.info
                mode, size = img.mode, img.size
                img.load()   # header alone passes a truncated PNG
                rgba = np.array(img.convert("RGBA"))
        except Exception as e:                     # noqa: BLE001
            problems.append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            problems.append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an "
                "opaque slab, not a cut-out section -- plate "
                "excluded, not an eye part, face, hair or "
                "glasses")
            continue
        cand["rgba"], cand["size"] = rgba, size

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones judged against it (cycle 5208).
    expected_by_view = {}
    for cand in candidates:
        if cand["rgba"] is None:
            continue
        view = cand["parsed"]["view"] or "single"
        if view in expected_by_view:
            continue
        if canvas is not None:
            expected_by_view[view] = canvas
        else:
            counts = {}
            for other in candidates:
                if other["rgba"] is not None and \
                        (other["parsed"]["view"] or "single") \
                        == view:
                    counts[other["size"]] = \
                        counts.get(other["size"], 0) + 1
            expected_by_view[view] = max(
                counts, key=lambda s: (counts[s], s[0] * s[1]))
    for cand in candidates:
        if cand["rgba"] is None:
            continue
        view = cand["parsed"]["view"] or "single"
        expected = expected_by_view[view]
        if cand["size"] != expected:
            problems.append(
                f"{cand['name']}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'view plate size'}; "
                "layers are full-canvas plates -- plate "
                "excluded, not judged in thumbnail coordinates")
            cand["rgba"] = None

    # Duplicate names keep the first usable plate: two
    # "iris-l (full circle)" layers kept the larger duplicate
    # and the original iris was lost (cycle 5208).
    usable, seen_usable = [], set()
    for cand in candidates:
        if cand["rgba"] is None:
            continue
        if cand["name"] in seen_usable:
            problems.append(
                f"{cand['name']}: duplicate layer name; "
                "keeping the first usable plate, this one "
                "skipped so it cannot replace the original "
                "layer")
            continue
        seen_usable.add(cand["name"])
        usable.append(cand)

    # Load claimed masks once, grouped view -> base/side.
    # Piece-numbered eye parts are sections of one part, so
    # their masks union; a second alias (non-piece) layer
    # for one part is named and never replaces the first.
    entries = {}   # (view, base, side) -> entry
    hair = {}      # view -> union mask
    relevant = EYE_BASES + ("eyebrow", "face", "glasses")
    for cand in usable:
        parsed = cand["parsed"]
        view = parsed["view"] or "single"
        base, side = parsed["base"], parsed["side"]
        # A join under a known name is named beside the
        # unknown test (cycle 5290): "iris-l" combined_from
        # iris-l+iris-r judged as the left iris, a
        # kind-combined face supplied the skin median/path
        # and joined front hair formed the brow-collision
        # union, all problems [].  Keyed to the usable plate
        # (usable keeps the first of a duplicate name), so
        # an unusable joined plate is named only for its
        # plate and a skipped duplicate join only as a
        # duplicate; an unknown join carries both reasons.
        joined = _joined_problem(cand["name"], cand["layer"])
        if base is None:
            problems.append(
                f"{cand['name']}: unknown base, not judged")
        if joined:
            problems.append(joined)
        if base is None or joined:
            continue
        claimed = cand["rgba"][:, :, 3] > CLAIM_ALPHA
        if base in HAIR_BASES:
            hair[view] = (claimed if view not in hair
                          else hair[view] | claimed)
        if base not in relevant:
            continue
        key = (view, base, side)
        prev = entries.get(key)
        if prev is None:
            entries[key] = {
                "name": cand["name"], "z": cand["z"],
                "parent": cand["parent"],
                "piece": parsed["piece"],
                "px": int(claimed.sum()), "mask": claimed,
                "rgba": cand["rgba"]}
        elif prev["piece"] is not None and \
                parsed["piece"] is not None:
            rgba = prev["rgba"].copy()
            rgba[claimed] = cand["rgba"][claimed]
            mask = prev["mask"] | claimed
            zs = [v for v in (prev["z"], cand["z"])
                  if v is not None]
            prev.update({
                # Glasses pieces: the lowest frame decides
                # behind-ness; eye parts: glasses must clear
                # the highest piece.
                "z": (min(zs) if base == "glasses" else max(zs))
                     if zs else None,
                "px": int(mask.sum()), "mask": mask,
                "rgba": rgba})
        else:
            problems.append(
                f"{cand['name']}: second {base}"
                f"{'-' + side if side else ''} layer for "
                f"{view} (keeping {prev['name']!r}); not "
                "judged, so it cannot replace the original "
                "part")

    views = sorted({k[0] for k in entries} | set(hair))
    for view in views:
        vrow = {"view": view, "eyes": {}, "defects": []}
        face = entries.get((view, "face", None))
        face_med = None
        if face is not None and face["px"]:
            face_med = [int(v) for v in np.median(
                face["rgba"][face["mask"]][:, :3], axis=0)]
        for side in ("l", "r"):
            parts = {b: entries.get((view, b, side))
                     for b in EYE_BASES}
            if not any(parts.values()):
                continue
            eye = _judge_eye(view, side, parts, face, face_med,
                             hair.get(view), ndimage, np)
            vrow["eyes"][side] = eye
            vrow["defects"].extend(eye.pop("defects"))
            lid = eye.pop("_lid_mask", None)
            if lid is not None and face_med is not None:
                img = np.zeros(lid.shape + (4,), dtype=np.uint8)
                img[lid] = face_med + [255]
                fname = _safe(f"{view} eyelid-{side}") + ".png"
                Image.fromarray(img).save(
                    os.path.join(out_dir, fname))
                eye["lid_proposal"] = fname
            brow = entries.get((view, "eyebrow", side))
            if brow is not None:
                brow_row, brow_defects = _judge_brow(
                    view, side, brow, hair.get(view), np)
                eye["brow_travel"] = brow_row
                vrow["defects"].extend(brow_defects)
        _judge_glasses(view, entries, names, joined_names,
                       vrow, np)
        _judge_pair(view, vrow)
        if vrow["eyes"] or vrow["defects"]:
            report["views"].append(vrow)
    if not report["views"]:
        # Nothing judged must not read as a clean eye-motion
        # report (cycle 5275): combined-only, back-only and
        # all-unusable manifests name the omission beside
        # whatever else was named.
        problems.append(
            "no eye parts judged -- blink and iris/brow "
            "travel are unjudged, not clean")
    return finish()

def _judge_eye(view, side, parts, face, face_med, hair_mask,
               ndimage, np):
    defects = []
    tag = f"{view} eye-{side}"
    present = {b: p for b, p in parts.items()
               if p is not None and p["px"]}
    for base in EYE_BASES:
        if base not in present:
            defects.append(f"{tag}: no {base} layer -- motion "
                           f"judged on the remaining parts")
    footprint = None
    for p in present.values():
        footprint = (p["mask"] if footprint is None
                     else footprint | p["mask"])
    eye = {"parts": {b: p["px"] for b, p in present.items()},
           "defects": defects}
    if footprint is None or not footprint.any():
        defects.append(f"{tag}: eye footprint empty -- no "
                       f"blink or travel possible")
        eye["blink"] = {"verdict": "impossible-empty"}
        eye["iris_travel"] = {"verdict": "impossible-empty"}
        return eye
    pocket = ndimage.binary_fill_holes(footprint)
    fp_box = _bbox(pocket)
    eye["footprint_px"] = int(pocket.sum())
    eye["footprint_bbox"] = fp_box

    # --- blink: skin evidence in the travel path above ---
    x0, y0, x1, y1 = fp_box
    height = y1 - y0
    path = np.zeros_like(pocket)
    path[max(0, y0 - height):y0, x0:x1] = True
    path_px = int(path.sum())
    skin_px = (int((path & face["mask"]).sum())
               if face is not None else 0)
    skin_frac = skin_px / path_px if path_px else 0.0
    if face is None or not face["px"]:
        verdict = "impossible-no-face"
        defects.append(f"{tag}: no face layer -- blink lid "
                       f"has no skin to match or borrow")
    elif y0 == 0:
        verdict = "impossible-no-travel-path"
        defects.append(f"{tag}: eye footprint touches the "
                       f"canvas top -- no room above for a "
                       f"lid to sweep from")
    elif skin_frac < LID_SKIN_MIN:
        verdict = "lid-mostly-invented"
        defects.append(
            f"{tag}: only {skin_frac:.0%} of the blink travel "
            f"path above the eye is face skin -- a closed lid "
            f"would be mostly invented colour/shape")
    else:
        verdict = "lid-derivable"
    eye["blink"] = {"verdict": verdict,
                    "travel_path_px": path_px,
                    "face_skin_in_path_px": skin_px,
                    "face_skin_frac": round(skin_frac, 3),
                    "lid_px": int(pocket.sum())}
    eye["_lid_mask"] = pocket

    # --- iris travel inside the pocket ---
    iris = present.get("iris")
    white = present.get("eyewhite")
    if iris is None:
        eye["iris_travel"] = {"verdict": "no-iris"}
        return eye
    iris_box = _bbox(iris["mask"])
    iw, ih = iris_box[2] - iris_box[0], iris_box[3] - iris_box[1]
    clearance = {"left": iris_box[0] - fp_box[0],
                 "right": fp_box[2] - iris_box[2],
                 "up": iris_box[1] - fp_box[1],
                 "down": fp_box[3] - iris_box[3]}
    pinned = [d for d, c in clearance.items()
              if c < TRAVEL_MIN_FRAC * (iw if d in
                                        ("left", "right")
                                        else ih)]
    overlap = (int((iris["mask"] & white["mask"]).sum())
               if white is not None else 0)
    if white is None:
        tverdict = "unjudgeable-no-eyewhite"
        defects.append(
            f"{tag}: iris has no eyewhite pocket -- sliding "
            f"it would expose face/void, travel unjudgeable")
    elif pinned:
        tverdict = "pinned-" + "-".join(pinned)
        defects.append(
            f"{tag}: iris pinned {', '.join(pinned)} "
            f"(clearance {clearance} in a {iw}x{ih} iris) -- "
            f"it cannot look that way without exposing the "
            f"pocket rim")
    else:
        tverdict = "travel-ok"
    if overlap:
        defects.append(
            f"{tag}: iris overlaps eyewhite by {overlap}px "
            f"(double cover) -- moving the iris uncovers a "
            f"second edge")
    eye["iris_travel"] = {"verdict": tverdict,
                          "clearance_px": clearance,
                          "iris_bbox": iris_box,
                          "iris_eyewhite_overlap_px": overlap}
    return eye


def _judge_brow(view, side, brow, hair_mask, np):
    tag = f"{view} eyebrow-{side}"
    defects = []
    box = _bbox(brow["mask"])
    if box is None:
        return {"verdict": "empty"}, [f"{tag}: brow layer "
                                      f"empty -- no travel"]
    if hair_mask is None or not hair_mask.any():
        return {"verdict": "no-hair-to-collide",
                "bbox": box}, defects
    x0, y0, x1, y1 = box
    overlap = int((brow["mask"] & hair_mask).sum())
    # Lowest hair pixel at/above the brow top, per brow column.
    above = hair_mask[:y0, x0:x1]
    cols = above.any(axis=0)
    if cols.any():
        lowest = np.where(above, np.arange(y0)[:, None], -1)
        clearance = int(y0 - 1 - lowest.max(axis=0)[cols].min())
    else:
        clearance = y0  # clear to the canvas top
    if overlap:
        verdict = "already-under-hair"
        defects.append(
            f"{tag}: {overlap}px of brow already under hair "
            f"-- raising it buries more of the brow")
    elif clearance <= 0:
        verdict = "hair-touching"
        defects.append(f"{tag}: hair touches the brow top -- "
                       f"no upward travel")
    else:
        verdict = "travel-ok"
    return {"verdict": verdict, "bbox": box,
            "clearance_up_px": clearance,
            "under_hair_px": overlap}, defects


def _judge_glasses(view, entries, names, joined_names, vrow, np):
    glasses = entries.get((view, "glasses", None))
    if glasses is None or not glasses["px"]:
        return
    tag = f"{view} glasses"
    row = {"px": glasses["px"], "z": glasses["z"],
           "parent": glasses["parent"]}
    # Parent references resolve through the taxonomy
    # (cycle 5254): "Face" recorded for the emitted "face"
    # is that parent, not a head the frames cannot follow.
    if glasses["parent"] is not None and \
            resolve_reference(
                glasses["parent"],
                {n: n for n in names})[0] is None:
        parent_base = parse_layer_name(
            glasses["parent"])["base"]
        if resolve_reference(
                glasses["parent"],
                {n: n for n in joined_names})[0] is not None:
            # Parenting to a known-name join is not following
            # a section either (cycle 5290): the joined
            # layer is named in problems, and frames parented
            # to it follow no single part.
            vrow["defects"].append(
                f"{tag}: parent {glasses['parent']!r} is a "
                f"combined layer, not a known emitted "
                f"section -- frames would not follow the head")
        elif parent_base is None or parent_base in SCENE_BASES:
            # Parenting to a joined/lookalike or scene layer
            # is not following the head (cycle 5275): the
            # combined layer is not a section, and the scene
            # does not move with the character.
            vrow["defects"].append(
                f"{tag}: parent {glasses['parent']!r} is an "
                f"unknown/scene layer, not a known emitted "
                f"section -- frames would not follow the head")
        else:
            vrow["defects"].append(
                f"{tag}: parent {glasses['parent']!r} is not "
                f"an emitted layer -- frames would not follow "
                f"the head")
    for base in EYE_BASES + ("eyebrow",):
        for side in ("l", "r"):
            part = entries.get((view, base, side))
            if part is None or not part["px"]:
                continue
            if glasses["z"] is not None and \
                    part["z"] is not None and \
                    glasses["z"] <= part["z"]:
                vrow["defects"].append(
                    f"{tag}: z {glasses['z']} is not above "
                    f"{base}-{side} z {part['z']} -- frames "
                    f"would render behind the feature")
            if base == "iris":
                over = int((glasses["mask"] &
                            part["mask"]).sum())
                row[f"over_iris_{side}_px"] = over
                if over:
                    vrow["defects"].append(
                        f"{tag}: {over}px of frames over "
                        f"iris-{side} -- blink lid must sweep "
                        f"under the frames, not over them")
    vrow["glasses"] = row


def _judge_pair(view, vrow):
    eyes = vrow["eyes"]
    if set(eyes) != {"l", "r"}:
        return
    lv = eyes["l"].get("blink", {}).get("verdict")
    rv = eyes["r"].get("blink", {}).get("verdict")
    if lv != rv:
        vrow["defects"].append(
            f"{view}: blink verdicts differ per eye "
            f"(l={lv}, r={rv}) -- a synced blink would "
            f"cover one eye differently from the other")
    lt = eyes["l"].get("iris_travel", {}).get("clearance_px")
    rt = eyes["r"].get("iris_travel", {}).get("clearance_px")
    if lt and rt:
        for d in lt:
            if abs(lt[d] - rt[d]) > max(lt[d], rt[d], 1):
                vrow["defects"].append(
                    f"{view}: iris {d} clearance l={lt[d]}px "
                    f"vs r={rt[d]}px -- gaze travel is "
                    f"asymmetric")
                break


def format_report(report):
    lines = [f"eye-motion judge: {report['dir']}"]
    for p in report["problems"]:
        lines.append(f"  problem: {p}")
    for v in report["views"]:
        lines.append(f"  view {v['view']}:")
        for side, eye in sorted(v["eyes"].items()):
            blink = eye.get("blink", {})
            travel = eye.get("iris_travel", {})
            lines.append(
                f"    eye-{side}: blink={blink.get('verdict')} "
                f"(skin in path "
                f"{blink.get('face_skin_frac', 0):.0%}), "
                f"iris travel={travel.get('verdict')} "
                f"clearance={travel.get('clearance_px')}")
            if "brow_travel" in eye:
                lines.append(
                    f"      brow: "
                    f"{eye['brow_travel'].get('verdict')} "
                    f"clearance_up="
                    f"{eye['brow_travel'].get('clearance_up_px')}")
            if eye.get("lid_proposal"):
                lines.append(f"      lid proposal: "
                             f"{eye['lid_proposal']}")
        for d in v["defects"]:
            lines.append(f"    defect: {d}")
    lines.append(f"  {DISCLAIMER}")
    return "\n".join(lines)
