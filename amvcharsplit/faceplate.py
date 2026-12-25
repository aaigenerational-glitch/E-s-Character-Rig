"""Blank face-plate prototype (audit B3).

John's clean/redraw standard: the face exists twice -- a blank
cleaned plate (complete skin shape, no baked features) plus the
features as a separate stack.  Stored faces fail this: feature
pixels are baked into the face layer underneath the feature
layers, and foreign masses (hair, topwear) ride the face section.

This prototype works on a COPY of a stored result's layers (the
result folder is never modified) and partitions every claimed
face pixel (alpha > 12, QA's line) into exactly one disposition:

- ``kept-skin``: skin-like (RGB distance to the face median
  <= 60, the neck-clean line) and not under any feature layer;
- ``baked-feature``: under a same-view feature layer's claimed
  footprint (iris/eyewhite/eyebrow/eyelash/nose/mouth/blush/
  glasses) -- removed from the plate, owned by the feature
  stack, which is listed with pixel counts;
- ``foreign-rehome``: not skin-like and not under a feature --
  receiver proposed from border adjacency (completed underlays
  listed but never proposed, as in neck-clean).

The blank plate is the kept skin with interior holes redrawn:
holes enclosed by kept skin (where baked features / interior
foreign strands sat) are filled with the nearest kept skin
pixel's colour, so existing shading bands continue across the
hole instead of one flat colour.  Redrawn pixels are counted
separately; foreign mass at the silhouette edge is carved, not
redrawn over, so the plate never grows into hair.  Line-stub
continuation is NOT done -- removed feature pixels are counted
so the gap is visible, not hidden.

Missing feature-stack parts are named (front/unprefixed faces
expect iris/eyewhite/eyebrow/eyelash per side plus nose and
mouth; glasses/blush are optional), a view with features but no
face layer is a named problem (sheet front needs face recovery
first), a back-view face is a phantom problem, and a face whose
median is not skin-dominant is refused rather than guessed at.

Judged on stored layers and crops.  Since loop cycle 5306
(research queue item 2, fifth Batch B wiring step, after
debris, foreign-carve, geometric hair purity and neck-clean)
the split applies it behind ``--clean-face`` (default off):
``apply_face_plate`` replaces the face layer with the blank
plate (baked features removed to their stack, interior holes
redrawn nearest-band, foreign masses moved to their named
receiver, <=5px foreign specks dropped).  Two whole-face
withholds came from the stored-crop measurement: a face whose
baked footprint channels to the silhouette edge (schoolgirl:
2,357px of holes left in a 5,372px face -- applying would
shrink the plate to 3,026px and destroy the completion
block) and a face with no iris/eyewhite in its feature stack
(sheet side view: a pink hair mass named face, no eye stack
to prove it is a face) are withheld whole and counted, never
plated.  A plate with redrawn holes is still judged by
crops, not polished art.

``python -m amvcharsplit face-plate <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_face_plate/`` beside the
result folder).

Unusable inputs are named problems, never judged (loop cycle
5198, mirroring neck-clean 5197 / debris 5196): a list
manifest, string layers/layer and an int layer name crashed
the prototype with AttributeError, an alpha-less flattened
face converted to a full-canvas opaque slab and was plated
whole (an alpha-less feature layer's footprint covered the
whole canvas, so every face pixel read baked), a wrong-size
thumbnail face was judged in thumbnail coordinates while a
thumbnail feature was silently dropped from the stack, and
two layers named "face" silently overwrote each other's
plate PNGs.  Plates must be regular files, decodable,
canvas-sized (or the modal plate size when the canvas record
is unusable, itself a named problem) and carrying alpha;
excluded plates are neither judged, nor feature footprint,
nor adjacency receivers, duplicate names keep the first
usable plate, and the healthy face still plates.
report.json is written even when nothing plates.

Scene plates are not adjacency receivers either (loop cycle
5245, with neck-clean): the full-canvas background plate
borders every foreign face mass and won its receiver
proposal over the real hair neighbour.  ``_inpainted`` twins
resolve through the taxonomy, not a case-sensitive suffix.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never silently
dropped or proposed as a receiver (loop cycle 5266,
mirroring hair-base 5265 / hair-purity + strand-sep 5264):
it sat in the neighbour set unnamed, so on fixture it won a
foreign face mass's rehome proposal over the real front
hair (484px ring vs 200) with problems [], the stored sheet
proofs plated their side face while the front view's only
front hair was the combined layer, vanished unnamed, and a
combined-only "face combined" read as a plain no-face
omission.  An unusable unknown plate is named only for its
plate, a duplicate keeps its duplicate naming.

A join recorded under a known name (``face`` combined_from
face+neck, or kind ``combined``, loop cycle 5286, mirror of
strict QA gate 10 / hair-purity + strand-sep 5285) is named
too and excluded from every role -- plated face, feature
footprint/stack and rehome receiver alike; it judged clean
in all three roles with problems [].  A single-constituent
combine is a rename and stays clean; a joined-only face
names the omission beside it and does not count as the
view's face for the features-without-face check.
"""
import json
import os

from .neckclean import (_UNDERLAYS, CLAIM_ALPHA, SKIN_DIST_MAX,
                        _adjacency, _base_name, _canvas_size,
                        _components, _is_scene_or_twin,
                        _layer_rgba, _load_manifest)
from .taxonomy import parse_layer_name

_FEATURE_BASES = ("iris", "eyewhite", "eyebrow", "eyelash", "nose",
                  "mouth", "blush", "glasses")
_EXPECTED_FRONT = ("iris-l", "iris-r", "eyewhite-l", "eyewhite-r",
                   "eyebrow-l", "eyebrow-r", "eyelash-l",
                   "eyelash-r", "nose", "mouth")


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not a face, feature or "
            "rehome receiver, and its pixels are unaccounted "
            "in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5286): a recorded combine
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
            "piece, not its own section; not a face, feature "
            "or rehome receiver, and its pixels are "
            "unaccounted in this report")


def _view_of(name):
    """Sheet view of a layer name via the taxonomy: ``back
    hair`` is a base, not view ``back`` (the hand strip here
    invented a back view for it, loop cycle 5231)."""
    if not isinstance(name, str):
        return None
    return parse_layer_name(name)["view"]


def _feature_key(name):
    """'front iris-l (full circle)' -> ('front', 'iris-l', 'iris');
    None when the layer is not a face feature.  _inpainted twins
    are completions, not the feature stack, and return None."""
    if not isinstance(name, str) \
            or parse_layer_name(name)["inpainted"]:
        return None
    view = _view_of(name)
    base = _base_name(name)
    stem = base[:-2] if base.endswith(("-l", "-r")) else base
    if stem not in _FEATURE_BASES:
        return None
    return view, base, stem


def _fill_holes_nearest(kept, rgba):
    """Redraw interior holes of ``kept`` with nearest kept colour.

    Returns (redrawn_mask, filled_rgba).  Only holes enclosed by
    kept skin are redrawn; the silhouette never grows."""
    import numpy as np
    from scipy import ndimage
    filled = ndimage.binary_fill_holes(kept)
    redrawn = filled & ~kept
    out = np.zeros_like(rgba)
    out[kept] = rgba[kept]
    if redrawn.any() and kept.any():
        _dist, idx = ndimage.distance_transform_edt(
            ~kept, return_indices=True)
        nearest = rgba[idx[0], idx[1]]
        out[redrawn] = nearest[redrawn]
        out[redrawn, 3] = 255
    return redrawn, out


def clean_face_plate(result_dir, out_dir):
    """Run the B3 prototype; write plate/disposition PNGs +
    report.json under ``out_dir`` and return the report dict."""
    import numpy as np
    from PIL import Image

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "faces": []}
    os.makedirs(out_dir, exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing plated -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing plated -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report

    # Shape-validate entries first (cycle 5198, mirror of
    # neck-clean 5197): a string layer or an int name crashed
    # on .get()/endswith, and a nameless layer was judged as
    # "?".  Unusable entries are named and skipped; the
    # healthy face still plates.
    entries = []
    for layer in layers:
        if not isinstance(layer, dict):
            report["problems"].append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not judged")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            report["problems"].append(
                f"layer with unusable name {name!r} skipped, "
                "not judged")
            continue
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not judged")
            continue
        entries.append({"name": name, "file": fname,
                        "layer": layer})
    face_entries = [e for e in entries
                    if _base_name(e["name"]) == "face"]

    # Inspect plates before judging any of them (cycle 5198):
    # regular file, decodable, carrying alpha, then
    # canvas-sized -- or the modal plate size when the canvas
    # record is unusable, itself named.  An alpha-less face
    # converted to a full-canvas opaque slab and was plated
    # whole, an alpha-less feature's footprint covered the
    # whole canvas, and a thumbnail face was judged in
    # thumbnail coordinates; excluded plates are neither
    # judged, nor feature footprint, nor adjacency receivers.
    canvas = _canvas_size(manifest)
    if canvas is None and entries:
        report["problems"].append(
            "manifest.json canvas is missing or unusable; "
            "plate size is judged against the most common "
            "plate size instead of the recorded canvas")
    candidates = []
    for entry in entries:
        name, fname = entry["name"], entry["file"]
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            report["problems"].append(
                f"{name}: file {fname!r} is missing or not a "
                "regular file; skipped, not judged")
            continue
        try:
            with Image.open(path) as img:
                has_alpha = img.mode in ("RGBA", "LA", "PA") or \
                    "transparency" in img.info
                mode, size = img.mode, img.size
                img.load()   # header alone passes a truncated PNG
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            report["problems"].append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- skipped, not "
                "judged, not footprint and not a receiver")
            continue
        candidates.append({**entry, "size": size})
    if canvas is not None:
        expected = canvas
    elif candidates:
        counts = {}
        for cand in candidates:
            counts[cand["size"]] = counts.get(cand["size"], 0) + 1
        expected = max(counts,
                       key=lambda s: (counts[s], s[0] * s[1]))
    else:
        expected = None

    # Claimed masks from usable plates only.  A duplicate
    # name keeps the first usable plate: two "face" layers
    # silently overwrote each other's plate PNGs (cycle
    # 5198), and a duplicate feature overwrote the mask the
    # footprint was built from.
    masks, face_rgba = {}, {}
    joined_names = set()
    for cand in candidates:
        name = cand["name"]
        if cand["size"] != expected:
            report["problems"].append(
                f"{name}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "judged in thumbnail coordinates, not footprint "
                "and not a receiver")
            continue
        if name in masks:
            report["problems"].append(
                f"{name}: duplicate layer name; keeping the "
                "first usable plate, this one skipped so its "
                "plate PNGs cannot overwrite the first")
            continue
        try:
            rgba = _layer_rgba(result_dir, cand["layer"])
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        masks[name] = rgba[..., 3] > CLAIM_ALPHA
        # An unknown layer is named, never silently dropped
        # (cycle 5266, mirroring hair-base 5265): checked on
        # the usable plate only, so an unusable unknown plate
        # is named for its plate above and not twice, and a
        # duplicate reaches the duplicate naming above instead
        # of a second unknown line.  Its mask stays in
        # ``masks`` for that duplicate check; the neighbour
        # set below excludes it, so a joined piece is never
        # proposed as a foreign mass's rehome receiver.
        if parse_layer_name(name)["base"] is None:
            report["problems"].append(_unknown_problem(name))
        # A join under a known name is named beside the
        # unknown test (cycle 5286): "face" combined_from
        # face+neck plated as the clean blank plate, a
        # joined iris-l baked its footprint into the stack
        # and a kind-combined front hair won the foreign
        # mass's rehome proposal, all with problems [].  The
        # record that supplied the usable plate decides, so
        # an unusable joined plate is named only for its
        # plate and a skipped duplicate join only as a
        # duplicate.
        joined = _joined_problem(name, cand["layer"])
        if joined:
            joined_names.add(name)
            report["problems"].append(joined)
        if _base_name(name) == "face" \
                and name not in joined_names:
            face_rgba[name] = rgba

    features = {}          # view -> [(name, key)]
    for name in masks:
        if name in joined_names:
            continue
        key = _feature_key(name)
        if key:
            features.setdefault(key[0], []).append((name, key))
    # A joined face does not count as the view's face
    # (cycle 5286): features beside only a joined face
    # still need face recovery.
    face_views = {_view_of(e["name"]) for e in face_entries
                  if e["name"] not in joined_names}
    for view, feats in sorted(features.items(),
                              key=lambda kv: str(kv[0])):
        if view not in face_views and view != "back":
            report["problems"].append(
                f"{view or 'unprefixed'} view has "
                f"{len(feats)} feature layer(s) but no face layer "
                "-- face recovery needed before a blank plate "
                "can be built (absence is the finding)")
    if not face_entries:
        report["problems"].append(
            "no face layer in manifest -- nothing to clean, and "
            "the absence itself is the finding (omission gate)")
        _write_report(report, out_dir)
        return report
    if not face_rgba and any(
            e["name"] in joined_names
            and _view_of(e["name"]) != "back"
            for e in face_entries):
        report["problems"].append(
            "no usable clean face layer -- the face section "
            "present is a joined piece, not plated as the "
            "blank plate (omission, not a clean pass)")

    judged = set()
    for face_entry in face_entries:
        name = face_entry["name"]
        view = _view_of(name)
        if view == "back":
            report["problems"].append(
                f"{name}: back-view face is a phantom feature -- "
                "no blank plate built for it")
            continue
        if name in judged or name not in face_rgba:
            # Duplicate (named above) or unusable plate
            # (named above); never plated twice.
            continue
        judged.add(name)
        rgba = face_rgba[name]
        claimed = rgba[..., 3] > CLAIM_ALPHA
        if not claimed.any():
            report["problems"].append(
                f"{name}: face layer claims 0px -- empty section, "
                "no plate to build")
            continue

        stack = [(n, k) for n, k in features.get(view, [])
                 if masks[n].shape == claimed.shape]
        footprint = np.zeros_like(claimed)
        for n, _k in stack:
            footprint |= masks[n]

        # Skin prototype from face pixels no feature covers; a
        # face that is not skin-dominant there is refused.
        uncovered = claimed & ~footprint
        if not uncovered.any():
            report["problems"].append(
                f"{name}: every claimed face pixel sits under a "
                "feature layer -- no skin prototype, refusing "
                "to guess")
            continue
        proto = np.median(
            rgba[uncovered][:, :3].astype(float), axis=0)
        dist = np.linalg.norm(
            rgba[..., :3].astype(float) - proto, axis=2)
        skin_like = claimed & (dist <= SKIN_DIST_MAX)
        skin_share = float((skin_like & uncovered).sum()) \
            / float(uncovered.sum())
        if skin_share < 0.5:
            report["problems"].append(
                f"{name}: only {skin_share:.0%} of uncovered face "
                "pixels are skin-like around the median -- face "
                "is foreign-dominant, refusing to guess a plate")
            continue

        baked = claimed & footprint
        kept = claimed & ~footprint & skin_like
        foreign = claimed & ~footprint & ~skin_like
        # Enclosed holes only: a gap the face never claimed but
        # kept skin encloses (feature over a face gap) is redrawn
        # and counted; open gaps between fragments are not
        # enclosed and are never invented skin.
        redrawn, plate = _fill_holes_nearest(kept, rgba)
        plate_mask = kept | redrawn
        plate[~plate_mask] = 0

        others = {n: m for n, m in masks.items()
                  if n != name and n not in joined_names
                  and not _is_scene_or_twin(n)
                  and parse_layer_name(n)["base"] is not None
                  and m.shape == claimed.shape}
        foreign_rows = []
        for comp in _components(foreign):
            adjacent = _adjacency(comp["mask"], others)
            receivers = [a for a in adjacent
                         if _base_name(a[0]) not in _UNDERLAYS
                         and not _is_scene_or_twin(a[0])]
            foreign_rows.append({
                "px": comp["px"], "bbox": comp["bbox"],
                "centroid": comp["centroid"],
                "adjacent": adjacent,
                "rehome_candidate": receivers[0][0]
                if receivers else None,
                "redrawn_over_px": int(
                    (comp["mask"] & redrawn).sum()),
            })

        present = {k[1] for _n, k in stack}
        if view == "side":
            missing = [] if any(k[2] == "iris" for _n, k in stack) \
                else ["iris (either side)"]
        else:
            missing = [p for p in _EXPECTED_FRONT
                       if p not in present]

        prefix = name.replace(" ", "_")
        files = {}
        Image.fromarray(plate).save(
            os.path.join(out_dir, f"{prefix}_blank_plate.png"))
        files["blank-plate"] = f"{prefix}_blank_plate.png"
        for disp, mask in (("baked-features-removed", baked),
                           ("foreign-rehome", foreign)):
            if mask.any():
                img = np.zeros_like(rgba)
                img[mask] = rgba[mask]
                fname = f"{prefix}_{disp}.png"
                Image.fromarray(img).save(
                    os.path.join(out_dir, fname))
                files[disp] = fname

        # Plate-shape honesty: stored faces are often rectangular
        # completion blocks, and baked holes whose footprint
        # channels to the silhouette edge stay unfilled.  Both
        # must be visible in the report, not hidden by px counts.
        plate_comps = _components(plate_mask)
        ys, xs = np.nonzero(plate_mask)
        plate_bbox = [int(xs.min()), int(ys.min()),
                      int(xs.max()) + 1, int(ys.max()) + 1] \
            if plate_mask.any() else None
        fill_ratio = float(plate_mask.sum()) / float(
            (plate_bbox[2] - plate_bbox[0])
            * (plate_bbox[3] - plate_bbox[1])) if plate_bbox else 0.0
        accounted = int(kept.sum() + baked.sum() + foreign.sum())
        report["faces"].append({
            "name": name,
            "view": view,
            "claimed_px": int(claimed.sum()),
            "skin_prototype_rgb": [round(float(v), 1) for v in proto],
            "skin_share_uncovered": round(skin_share, 3),
            "disposition_px": {
                "kept-skin": int(kept.sum()),
                "baked-feature": int(baked.sum()),
                "foreign-rehome": int(foreign.sum()),
            },
            "accounted_px": accounted,
            "accounting_ok": accounted == int(claimed.sum()),
            "plate_px": int(plate_mask.sum()),
            "plate_components": len(plate_comps),
            "plate_bbox": plate_bbox,
            "plate_fill_ratio": round(fill_ratio, 3),
            "baked_left_as_hole_px": int((baked & ~plate_mask).sum()),
            "redrawn_px": int(redrawn.sum()),
            "redrawn_fill_colours": int(len(np.unique(
                plate[redrawn][:, :3].reshape(-1, 3), axis=0)))
            if redrawn.any() else 0,
            "feature_footprint_px": int(footprint.sum()),
            "feature_px_off_plate": int(
                (footprint & ~plate_mask).sum()),
            "feature_stack": [
                {"name": n, "part": k[1],
                 "px": int(masks[n].sum())} for n, k in stack],
            "missing_stack_parts": missing,
            "foreign_components": foreign_rows,
            "files": files,
        })
    _write_report(report, out_dir)
    return report


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"face-plate prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    for face in report["faces"]:
        disp = face["disposition_px"]
        lines.append(
            f"  {face['name']}: {face['claimed_px']}px claimed -> "
            f"kept-skin {disp['kept-skin']}px, baked-feature "
            f"{disp['baked-feature']}px removed, foreign-rehome "
            f"{disp['foreign-rehome']}px; blank plate "
            f"{face['plate_px']}px (+{face['redrawn_px']}px redrawn "
            f"in {face['redrawn_fill_colours']} fill colours); "
            f"accounting "
            f"{'OK' if face['accounting_ok'] else 'MISMATCH'} "
            f"({face['accounted_px']}/{face['claimed_px']})")
        if face["plate_fill_ratio"] > 0.85:
            lines.append(
                f"    plate shape: fill ratio "
                f"{face['plate_fill_ratio']} of bbox "
                f"{face['plate_bbox']} in "
                f"{face['plate_components']} component(s) -- "
                "inherits the stored face silhouette (rectangular "
                "completion block), not a face-shaped plate")
        if face["baked_left_as_hole_px"]:
            lines.append(
                f"    {face['baked_left_as_hole_px']}px of baked "
                "feature area left as plate holes (footprint "
                "channels to the silhouette edge; not enclosed, "
                "not redrawn)")
        lines.append(
            "    feature stack: "
            + (", ".join(f"{s['name']} {s['px']}px"
                         for s in face["feature_stack"]) or "none")
            + (f"; MISSING {', '.join(face['missing_stack_parts'])}"
               if face["missing_stack_parts"] else ""))
        for row in face["foreign_components"]:
            extra = f" -> {row['rehome_candidate']}" \
                if row["rehome_candidate"] else " -> receiver unproven"
            lines.append(
                f"    foreign-rehome{extra}: {row['px']}px bbox "
                f"{row['bbox']} ({row['redrawn_over_px']}px "
                "redrawn over as plate interior)")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; split applies the "
                 "blank plate only behind --clean-face, "
                 "hole-channelled / eye-stack-less faces "
                 "withheld; line stubs not continued)")
    return "\n".join(lines)


def apply_face_plate(result_dir, evidence_dir=None):
    """Replace the written face layer(s) with the blank plate.

    Loop cycle 5306 (research queue item 2, fifth Batch B
    wiring step, after debris, foreign-carve, geometric hair
    purity and neck-clean): judge the written layers of
    ``result_dir`` and, only when the judge names no problems,
    apply per face -- the face file becomes the judge's blank
    plate (kept skin + nearest-band redrawn interior holes;
    baked-feature px removed, owned by the feature stack that
    already claims them), each foreign component over the
    speck line moves to its named receiver section, original
    colours, only where the receiver does not already claim
    (alpha > 12), and foreign specks (<= 5px) drop counted
    rather than seeding speck components in a receiver.
    Withheld, pixels staying visible in the face layer: a
    whole face whose baked footprint channels to the
    silhouette edge (``baked_left_as_hole_px`` > 0 -- the
    plate would be an incomplete shape with holes the
    feature stack only covers until it moves), a whole face
    with no iris/eyewhite in its feature stack (nothing
    proves the section is a face; the stored sheet side
    "face" is a pink hair mass), and a foreign component
    with no named receiver or a ``hands`` receiver (John's
    B2 verdict pending), whose original px are restored
    into the applied plate.  Duplicate judged face names
    refuse the whole apply.  Returns a summary dict;
    ``applied`` False means no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    from .neckclean import SPECK_MAX_PX

    summary = {"applied": False, "changed": [], "receivers": {},
               "moved_px": 0, "added_px": 0,
               "overlap_skipped_px": 0, "dropped_speck_px": 0,
               "baked_removed_px": 0, "redrawn_px": 0,
               "withheld_px": 0, "withheld": {}, "kept_px": {},
               "faces_applied": [], "faces_withheld": [],
               "problems": []}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; face plate not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_faceplate_")
    try:
        report = clean_face_plate(result_dir, judge_dir)
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary
        judged_names = [face["name"] for face in report["faces"]]
        dupes = sorted({n for n in judged_names
                        if judged_names.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged face name(s) "
                + ", ".join(dupes)
                + "; face plate not applied (a name-only "
                "mapping could plate the wrong layer)")
            return summary

        def _withhold(face_name, px, reason):
            summary["withheld_px"] += px
            agg = summary["withheld"].setdefault(
                face_name, {"px": 0, "reasons": {}})
            agg["px"] += px
            agg["reasons"][reason] = \
                agg["reasons"].get(reason, 0) + px

        # Decide per face first; nothing is written until
        # every needed record is proven exactly-one.
        plans = []          # (face row, [(comp row, mask)])
        for face in report["faces"]:
            name = face["name"]
            eye_stack = [s for s in face["feature_stack"]
                         if s["part"].rsplit("-", 1)[0]
                         in ("iris", "eyewhite")]
            if face["baked_left_as_hole_px"] > 0:
                _withhold(name, face["claimed_px"],
                          "baked-holes-channel-to-edge")
                summary["faces_withheld"].append(name)
                continue
            if not eye_stack:
                _withhold(name, face["claimed_px"],
                          "no-iris-eyewhite-stack")
                summary["faces_withheld"].append(name)
                continue
            summary["faces_applied"].append(name)
            summary["kept_px"]["kept-skin"] = \
                summary["kept_px"].get("kept-skin", 0) \
                + face["disposition_px"]["kept-skin"]
            summary["baked_removed_px"] += \
                face["disposition_px"]["baked-feature"]
            summary["redrawn_px"] += face["redrawn_px"]
            # Foreign component masks from the judge's
            # aggregate PNG, matched to rows by px+bbox.
            comps = []
            foreign_file = face["files"].get("foreign-rehome")
            if foreign_file:
                foreign = np.array(Image.open(os.path.join(
                    judge_dir, foreign_file)).convert("RGBA"))
                by_key = {}
                for comp in _components(
                        foreign[..., 3] > CLAIM_ALPHA):
                    by_key.setdefault(
                        (comp["px"], tuple(comp["bbox"])),
                        []).append(comp["mask"])
                for row in face["foreign_components"]:
                    masks = by_key.get(
                        (row["px"], tuple(row["bbox"])))
                    if not masks:
                        summary["problems"].append(
                            f"{name}: foreign component "
                            f"{row['px']}px bbox {row['bbox']} "
                            "not found in the judge output; "
                            "face plate not applied")
                        return summary
                    comps.append((row, masks.pop(0), foreign))
            plans.append((face, comps))
        needed = sorted(
            {face["name"] for face, _c in plans}
            | {row["rehome_candidate"]
               for _f, comps in plans for row, _m, _fr in comps
               if row["px"] > SPECK_MAX_PX
               and row.get("rehome_candidate")
               and parse_layer_name(
                   row["rehome_candidate"])["base"] != "hands"})
        missing = [n for n in needed
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "face/receiver layer(s) without exactly one "
                "manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; face plate not applied")
            return summary

        plates = {}

        def _plate(name):
            if name not in plates:
                plates[name] = np.array(Image.open(os.path.join(
                    result_dir,
                    records[name][0]["file"])).convert("RGBA"))
            return plates[name]

        for face, comps in plans:
            name = face["name"]
            original = _plate(name).copy()
            plate = np.array(Image.open(os.path.join(
                judge_dir,
                face["files"]["blank-plate"])).convert("RGBA"))
            for row, mask, foreign in comps:
                if row["px"] <= SPECK_MAX_PX:
                    summary["dropped_speck_px"] += row["px"]
                    continue
                receiver_name = row.get("rehome_candidate")
                if not receiver_name:
                    _withhold(name, row["px"], "no-receiver")
                    plate[mask] = original[mask]
                    continue
                if parse_layer_name(receiver_name)["base"] \
                        == "hands":
                    _withhold(name, row["px"],
                              "hands-receiver-pending-b2")
                    plate[mask] = original[mask]
                    continue
                receiver = _plate(receiver_name)
                add = mask & ~(receiver[..., 3] > CLAIM_ALPHA)
                receiver[add] = foreign[add]
                summary["moved_px"] += int(mask.sum())
                summary["added_px"] += int(add.sum())
                summary["overlap_skipped_px"] += int(
                    (mask & ~add).sum())
                agg = summary["receivers"].setdefault(
                    receiver_name,
                    {"px": 0, "donors": {}, "added_px": 0})
                agg["px"] += int(mask.sum())
                agg["added_px"] += int(add.sum())
                agg["donors"][name] = \
                    agg["donors"].get(name, 0) + int(mask.sum())
                if receiver_name not in summary["changed"]:
                    summary["changed"].append(receiver_name)
            if not np.array_equal(plate, original):
                plates[name] = plate
                if name not in summary["changed"]:
                    summary["changed"].append(name)
        summary["changed"].sort()
        summary["emptied"] = sorted(
            name for name in summary["changed"]
            if not (plates[name][..., 3] > CLAIM_ALPHA).any())
        for name in summary["changed"]:
            Image.fromarray(plates[name]).save(os.path.join(
                result_dir, records[name][0]["file"]))
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301 / neck-clean 5305).
        summary["records"] = {}
        for name in summary["changed"]:
            record = records[name][0]
            claimed = plates[name][..., 3] > CLAIM_ALPHA
            ys, xs = np.nonzero(claimed)
            record["pixels"] = int(claimed.sum())
            record["bbox"] = (
                [int(xs.min()), int(ys.min()),
                 int(xs.max()) + 1, int(ys.max()) + 1]
                if len(xs) else None)
            summary["records"][name] = {
                "pixels": record["pixels"],
                "bbox": record["bbox"]}
        with open(os.path.join(result_dir, "manifest.json"),
                  "w") as f:
            json.dump(manifest, f, indent=2)
        summary["applied"] = True
        return summary
    finally:
        if own_tmp:
            shutil.rmtree(judge_dir, ignore_errors=True)
