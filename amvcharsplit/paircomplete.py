"""Missing-pair completion by mirror prototype (audit B8).

Stored outputs repeatedly ship one side of a pair and not the
other: schoolgirl has eyebrow-l and arm-l but no eyebrow-r or
arm-r; the sheet front has footwear-l / arm-l / sleeve-r only,
its back leg-l / footwear-r only.  For animation completeness
the missing side can be PROPOSED by mirroring the survivor
about the figure's symmetry axis -- but a mirrored piece is
invented art, never recovered original art, and mirroring is
wrong exactly when the pose is asymmetric, the survivor itself
spans the axis (the sheet front leg-r claims both legs), or
the view is one-sided.  This prototype runs on a COPY of
stored layers (result folder never modified, NOT wired into
split) and is mostly a set of refusals:

- Paired bases: eyebrow / ear / eyewhite / iris / eyelash /
  blush (features) and arm / sleeve / leg / footwear / hands
  (body).  A side is missing when absent, empty/tiny (<= 2px),
  or < 5% of its survivor (>= 20px).
- Side views refuse everything: one-sided anatomy is correct
  there, a mirrored arm/footwear would invent a second figure
  half.  Back views refuse feature pairs (a back eyebrow is a
  phantom, cf. the stored back nose/mouth/blush) but allow
  body pairs.
- Symmetry axis = median of independent anchors, each named,
  estimated PER CATEGORY because the anchors disagree by
  anatomy: the feature axis uses face bbox centre, nose/mouth
  centroid and complete feature-pair midpoints; the body axis
  uses complete body-pair midpoints, falling back to (weak)
  topwear/skirt/hair-base centroids.  One shared axis put the
  schoolgirl eyebrow 6px off (footwear pair midpoint 90.6 vs
  iris pair 67.9 -- one boot forward) and judged the sheet
  back body pairs by its phantom nose/mouth/blush.  Anchor
  spread is reported; a wide spread means a turned/asymmetric
  pose and completions from that axis are flagged
  axis-uncertain.  No anchor = refusal, nothing mirrored.
- Survivor guards: too small (< 5px) to mirror honestly;
  centroid on the wrong side of the axis for its name
  (crossed pose -- clasped/crossed limbs must not mirror);
  too much of the survivor across the axis (survivor spans
  the axis, e.g. one layer claiming both legs -- mirroring it
  duplicates the defect): > 35% for features, whose inner
  ends meet at the centre (stored eyebrow-l: 30%), > 25% for
  body layers (sheet front leg-r: 36%).
- The mirror keeps y (no pose adjustment is invented; dy is
  unknown and stated).  Mirrored px landing off-canvas are
  counted, > 10% refuses.  Overlap with other claimed layers
  (underlays face/neck/hair excluded) is measured per layer:
  a completion mostly already claimed is occluded-suspect --
  written, but verdicted as such, never as clean.
- Both sides missing is named no-source (eyebrow/ear/eyewhite
  on schoolgirl/full-body; iris/eyelash likewise -- loop cycle
  5235, they were silently absent from the report while the
  warn-only ear pair was named): mirror completion cannot
  invent a pair from nothing.

Outputs under ``out_dir``: ``completed/`` mirrored PNGs named
``<layer>_completed_mirror.png`` in the survivor's colours,
per-view composite (survivor grey, completed red, refused
survivor yellow), and ``report.json`` carrying per-piece
provenance {completed: true, method: "mirror", source, axis,
axis_anchors} plus the standing disclaimer.  Nothing here is
recovered original art.

``python -m amvcharsplit pair-complete <result_dir>
[--out DIR] [--json]`` (default out:
``<result_dir>_pair_complete/`` beside the result folder).

Unusable inputs are named problems, never mirrored (loop
cycle 5203, mirroring debris 5196 / neck-clean 5197 /
face-plate 5198 / hair-base 5199 / hair-purity 5200 /
strand-sep 5201 / foreign-carve 5202): a list manifest,
string layers/layer and an int layer name crashed the
completion with AttributeError, a nameless layer was
silently carried as "?" and counted as an occluder, an
alpha-less flattened face converted to a full-canvas opaque
slab and anchored the axis unnamed while an alpha-less
survivor slab was judged as a 10000px spans-axis piece, a
thumbnail survivor listed first set the view shape so the
healthy layers were judged against a 10x10 composite (and a
thumbnail face anchored the axis in thumbnail coordinates),
the recorded canvas was ignored, two layers named
"eyebrow-l" kept the LARGER duplicate so the original
survivor was lost unnamed, and an unreadable manifest wrote
no report.json.  Plates must be regular files, decodable,
canvas-sized (or the view's modal plate size when the
canvas record is unusable, itself a named problem) and
carrying alpha; excluded plates are neither survivors, nor
axis anchors, nor occluders, duplicate names keep the first
usable plate, completed copies are disambiguated, and the
healthy survivor still mirrors.  report.json is written
even when nothing mirrors.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never silently
dropped or judged as a view of its own (loop cycle 5270,
mirroring foreign-carve 5269 / eye-stack 5268): it parses
with no view, so it invented a single view beside the
sheet's real views carrying seven false no-source rows
while the layer itself went unnamed -- both stored sheet
combine proofs carry exactly that view with problems [] --
in a single view it counted as an occluder, an unknown
``_inpainted`` twin was silently counted as a routine
excluded twin, and a combined-only manifest read problems
[] beside the invented view, a clean pass for a joined
piece.  An unusable unknown plate is named only for its
plate, a duplicate keeps its duplicate naming; with no
judgeable view left the omission is named beside the
unknown.

A join recorded under a known name (``eyebrow-l``
combined_from eyebrow-l+eyebrow-r, or kind ``combined``,
loop cycle 5288, mirror of strict QA gate 10 / neck-clean
+ eye-stack 5287) is named too and excluded from every
role -- pair member/survivor, axis anchor, occluder and
view formation alike; it mirrored and anchored clean with
problems [].  A single-constituent combine is a rename
and stays clean; a joined-only pair names the omission
beside it.
"""
import json
import os
import re

from .neckclean import _canvas_size
from .taxonomy import parse_layer_name

CLAIM_ALPHA = 12
FEATURE_BASES = ("eyebrow", "ear", "eyewhite", "iris",
                 "eyelash", "blush")
BODY_BASES = ("arm", "sleeve", "leg", "footwear", "hands")
PAIRED_BASES = FEATURE_BASES + BODY_BASES
SCENE_BASES = ("background", "prop")
UNDERLAY_BASES = ("face", "neck", "hair base", "back hair",
                  "front hair", "hair strand")
TINY_PX = 2
TINY_FRAC = 0.05
MIN_SURVIVOR_PX = 5
# Feature inner ends meet at the centre (stored schoolgirl
# eyebrow-l is 30% across the axis and still a brow); a body
# layer that far across is claiming both sides (sheet front
# leg-r, 36% across, claims both legs).
MAX_CROSS_FRAC = {"feature": 0.35, "body": 0.25}
MAX_CLIP_FRAC = 0.10
OCCLUDED_FRAC = 0.60
AXIS_SPREAD_WARN = 8.0
# Both-missing is only named where a pair is genuinely
# expected: blush/hands/sleeve/arm absence can be correct
# (no blush drawn, hands ride arm, sleeveless, arms hidden).
# Iris/eyelash belong here with eyebrow/eyewhite (loop cycle
# 5235): QA gate 8 FAILs a front face missing any of the eye
# stack, yet pair-complete named a both-missing ear (warn-only
# in QA) and said nothing about a face with no iris or eyelash
# at all -- the two pairs whose absence is hardest.
EXPECTED_BOTH = ("eyebrow", "ear", "eyewhite", "iris",
                 "eyelash", "leg", "footwear")
DISCLAIMER = ("completed by mirror from the surviving side; "
              "invented for animation completeness, NOT "
              "recovered original art")


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not a survivor, axis "
            "anchor or occluder, and its pixels are "
            "unaccounted in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5288): a recorded combine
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
            "piece, not its own section; not a survivor, "
            "axis anchor or occluder, and its pixels are "
            "unaccounted in this report")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _stats(mask):
    import numpy as np
    px = int(mask.sum())
    if not px:
        return {"px": 0, "bbox": None, "cx": None, "cy": None}
    ys, xs = np.nonzero(mask)
    return {"px": px,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "cx": float(xs.mean()), "cy": float(ys.mean())}


def _axis(ventries, pairs, category):
    """(axis_x, anchors, spread) for "feature" or "body"."""
    import numpy as np
    anchors = []
    if category == "feature":
        for e in ventries:
            base = e["parsed"]["base"]
            if e["stats"]["px"] == 0:
                continue
            if base == "face":
                bb = e["stats"]["bbox"]
                anchors.append((f"{e['name']} bbox centre",
                                (bb[0] + bb[2] - 1) / 2.0))
            elif base in ("nose", "mouth"):
                anchors.append((f"{e['name']} centroid",
                                e["stats"]["cx"]))
        bases = FEATURE_BASES
    else:
        bases = BODY_BASES
    for base in bases:
        sides = pairs.get(base, {})
        l, r = sides.get("l"), sides.get("r")
        # >= 20px both sides: a speck's centroid is noise, and
        # a both-legs giant + speck pair must not anchor an
        # axis (sheet front leg-l is 7px).
        if l and r and l["stats"]["px"] >= 20 \
                and r["stats"]["px"] >= 20 \
                and l["stats"]["cx"] < r["stats"]["cx"]:
            anchors.append((f"{base} pair midpoint",
                            (l["stats"]["cx"]
                             + r["stats"]["cx"]) / 2.0))
    if not anchors and category == "body":
        # Weak fallback: torso masses are roughly centred.
        # (Back-view body pairs land here -- their only other
        # anchors would be phantom face features.)
        for e in ventries:
            if e["parsed"]["base"] in ("topwear", "bottomwear",
                                       "hair base") \
                    and e["parsed"]["piece"] is None \
                    and e["stats"]["px"] > TINY_PX:
                anchors.append((f"{e['name']} centroid (weak)",
                                e["stats"]["cx"]))
    if not anchors:
        return None, [], None
    xs = [x for _n, x in anchors]
    return float(np.median(xs)), anchors, float(max(xs) - min(xs))


def complete_pairs(result_dir, out_dir):
    """Run the B8 prototype; write completed/ PNGs, composites
    and report.json under ``out_dir``, return the report."""
    import numpy as np
    from PIL import Image

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "views": [], "disclaimer": DISCLAIMER,
              "excluded": {"inpainted": 0, "scene": 0}}
    os.makedirs(os.path.join(out_dir, "completed"),
                exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing mirrored -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing mirrored -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report
    canvas = _canvas_size(manifest)
    if canvas is None and layers:
        report["problems"].append(
            "manifest.json canvas is missing or unusable; plate "
            "size is judged against each view's most common "
            "plate size instead of the recorded canvas")

    # Shape-validate and inspect plates before mirroring any
    # of them (cycle 5203, mirror of foreign-carve 5202): a
    # string layer or an int name crashed on .get()/strip, a
    # nameless layer was carried as "?" and occluded the
    # completion, an alpha-less face/survivor converted to a
    # full-canvas opaque slab, and a thumbnail listed first
    # set the view shape so the healthy layers were judged
    # against it.  Unusable plates are named and are neither
    # survivors, nor axis anchors, nor occluders; the healthy
    # survivor still mirrors.
    candidates = []       # usable plates, before the size check
    for layer in layers:
        if not isinstance(layer, dict):
            report["problems"].append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not mirrored")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            report["problems"].append(
                f"layer with unusable name {name!r} skipped, "
                "not mirrored")
            continue
        parsed = parse_layer_name(name)
        # Only a known base's twin is a routine excluded
        # completion (cycle 5270): an unknown _inpainted twin
        # is a combined/lookalike layer and is named below on
        # its usable plate, not silently counted away here.
        # A joined twin is named below too (cycle 5288), not
        # counted as a routine completion.
        if parsed["inpainted"] and parsed["base"] is not None \
                and not _joined_problem(name, layer):
            report["excluded"]["inpainted"] += 1
            continue
        if parsed["base"] in SCENE_BASES:
            report["excluded"]["scene"] += 1
            continue
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not mirrored")
            continue
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            report["problems"].append(
                f"{name}: file {fname!r} is missing or not a "
                "regular file; skipped, not mirrored")
            continue
        try:
            with Image.open(path) as img:
                has_alpha = img.mode in ("RGBA", "LA", "PA") or \
                    "transparency" in img.info
                mode, size = img.mode, img.size
                img.load()   # header alone passes a truncated PNG
                rgba = np.array(img.convert("RGBA"))
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            report["problems"].append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- skipped, not a "
                "survivor, not an axis anchor, not an occluder")
            continue
        candidates.append({
            "name": name, "parsed": parsed, "layer": layer,
            "file": fname, "rgba": rgba, "size": size,
        })

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones judged against it (cycle 5203).
    # A duplicate name keeps the first usable plate: two
    # "eyebrow-l" layers kept the larger duplicate and lost
    # the original survivor (cycle 5203).
    expected_by_view = {}
    for cand in candidates:
        view = cand["parsed"]["view"]
        if view in expected_by_view:
            continue
        if canvas is not None:
            expected_by_view[view] = canvas
        else:
            counts = {}
            for other in candidates:
                if other["parsed"]["view"] == view:
                    counts[other["size"]] = \
                        counts.get(other["size"], 0) + 1
            expected_by_view[view] = max(
                counts, key=lambda s: (counts[s], s[0] * s[1]))
    entries = []
    seen_names = set()
    for cand in candidates:
        expected = expected_by_view[cand["parsed"]["view"]]
        if cand["size"] != expected:
            report["problems"].append(
                f"{cand['name']}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'view plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "mirrored in thumbnail coordinates, not a "
                "survivor, not an axis anchor, not an occluder")
            continue
        if cand["name"] in seen_names:
            report["problems"].append(
                f"{cand['name']}: duplicate layer name; keeping "
                "the first usable plate, this one skipped so it "
                "cannot replace the survivor or double-count "
                "as an occluder")
            continue
        seen_names.add(cand["name"])
        # An unknown layer is named, never silently dropped
        # (cycle 5270, mirroring foreign-carve 5269): checked
        # on the usable plate only, so an unusable unknown
        # plate is named for its plate above and not twice,
        # and a duplicate reaches the duplicate naming above
        # instead of a second unknown line.  It joins no
        # view: it parses viewless, so as an entry it
        # invented a single view beside the sheet's real
        # views, and it is never a survivor, axis anchor or
        # occluder.
        if cand["parsed"]["base"] is None:
            report["problems"].append(
                _unknown_problem(cand["name"]))
        # A join under a known name is named beside the
        # unknown test (cycle 5288): "eyebrow-l"
        # combined_from eyebrow-l+eyebrow-r mirrored as the
        # clean survivor and a kind-combined face anchored
        # the feature axis, all with problems [].  The
        # record that supplied the usable plate decides, so
        # an unusable joined plate is named only for its
        # plate and a skipped duplicate join only as a
        # duplicate.  A joined layer joins no view and is
        # never a pair member, axis anchor or occluder.
        joined = _joined_problem(cand["name"], cand["layer"])
        if joined:
            report["problems"].append(joined)
        if cand["parsed"]["base"] is None or joined:
            continue
        rgba = cand["rgba"]
        claimed = rgba[..., 3] > CLAIM_ALPHA
        entries.append({**cand, "claimed": claimed,
                        "stats": _stats(claimed)})
    completed_used = set()
    views = {}
    for e in entries:
        views.setdefault(e["parsed"]["view"], []).append(e)

    for view, ventries in views.items():
        shape = ventries[0]["rgba"].shape[:2]
        composite = np.zeros(shape + (4,), np.uint8)
        composite[..., :3] = 24
        composite[..., 3] = 255
        pairs = {}
        for e in ventries:
            p = e["parsed"]
            if p["base"] in PAIRED_BASES and p["side"] \
                    and p["piece"] is None:
                # Full-circle iris is the pair member; a plain
                # duplicate side keeps the larger layer.
                cur = pairs.setdefault(p["base"], {}).get(p["side"])
                if cur is None or e["stats"]["px"] \
                        > cur["stats"]["px"]:
                    pairs[p["base"]][p["side"]] = e
        axes = {cat: _axis(ventries, pairs, cat)
                for cat in ("feature", "body")}
        rows = []
        for base in PAIRED_BASES:
            sides = pairs.get(base, {})
            l, r = sides.get("l"), sides.get("r")
            l_px = l["stats"]["px"] if l else 0
            r_px = r["stats"]["px"] if r else 0

            def missing(px, other_px):
                return px <= TINY_PX or (
                    other_px >= 20 and px < TINY_FRAC * other_px)

            if not missing(l_px, r_px) and not missing(r_px, l_px):
                continue
            if missing(l_px, r_px) and missing(r_px, l_px):
                # Only name both-missing where a pair is
                # expected: front/single views for features,
                # any non-side view for body pairs that the
                # view otherwise carries.
                if view == "side" or base not in EXPECTED_BOTH:
                    continue
                if base in FEATURE_BASES and view == "back":
                    continue
                rows.append({
                    "base": base, "verdict": "no-source-both-missing",
                    "left_px": l_px, "right_px": r_px,
                    "completed": False})
                continue
            survivor, missing_side = (r, "l") if missing(l_px, r_px) \
                else (l, "r")
            emitted = survivor["parsed"]["emitted_base"]
            if emitted.endswith(("-l", "-r")):
                emitted = emitted[:-2]
            target = (f"{view} " if view else "") + \
                f"{emitted}-{missing_side}"
            row = {"base": base, "target": target,
                   "source": survivor["name"],
                   "source_px": survivor["stats"]["px"],
                   "existing_px": l_px if missing_side == "l"
                   else r_px,
                   "completed": False}
            rows.append(row)
            category = "feature" if base in FEATURE_BASES \
                else "body"
            axis, _anchors, spread = axes[category]
            row["axis_category"] = category
            row["axis_x"] = round(axis, 2) \
                if axis is not None else None
            row["axis_uncertain"] = bool(
                spread is not None and spread > AXIS_SPREAD_WARN)
            if view == "side":
                row["verdict"] = "refused-side-view"
            elif view == "back" and base in FEATURE_BASES:
                row["verdict"] = "refused-back-feature"
            elif axis is None:
                row["verdict"] = "refused-no-axis-anchor"
            elif survivor["stats"]["px"] < MIN_SURVIVOR_PX:
                row["verdict"] = "refused-survivor-too-small"
            else:
                cx = survivor["stats"]["cx"]
                want_left = survivor["parsed"]["side"] == "l"
                ys, xs = np.nonzero(survivor["claimed"])
                across = float((xs > axis).mean()) if want_left \
                    else float((xs < axis).mean())
                row["source_cx"] = round(cx, 1)
                row["cross_axis_frac"] = round(across, 3)
                if across > MAX_CROSS_FRAC[category]:
                    row["verdict"] = "refused-survivor-spans-axis"
                elif (want_left and cx >= axis) or \
                        (not want_left and cx <= axis):
                    row["verdict"] = "refused-survivor-crossed"
                else:
                    _mirror(survivor, target, axis, ventries,
                            shape, out_dir, row, completed_used)
            # Composite: survivor grey if completed, yellow if
            # refused -- the refusal must be visible, not absent.
            if survivor["rgba"].shape[:2] == shape:
                colour = (120, 120, 120, 255) if row["completed"] \
                    else (240, 210, 0, 255)
                composite[survivor["claimed"]] = colour
                if row["completed"]:
                    with Image.open(os.path.join(
                            out_dir, "completed",
                            row["file"])) as img:
                        done = np.array(img.convert("RGBA"))
                    composite[done[..., 3] > CLAIM_ALPHA] = \
                        (235, 50, 40, 255)
        comp_name = f"{view or 'single'}_pair_complete_composite.png"
        Image.fromarray(composite).save(
            os.path.join(out_dir, comp_name))
        report["views"].append({
            "view": view,
            "axes": {cat: {
                "axis_x": round(ax, 2) if ax is not None else None,
                "anchors": [[n, round(x, 2)] for n, x in anch],
                "spread_px": round(spr, 2)
                if spr is not None else None,
                "uncertain": bool(spr is not None
                                  and spr > AXIS_SPREAD_WARN)}
                for cat, (ax, anch, spr) in axes.items()},
            "pairs": rows,
            "files": {"composite": comp_name},
        })

    if not report["views"]:
        # Named even beside other problems (cycle 5270): a
        # combined-only manifest names its unknown layer AND
        # the omission, so neither reads as the whole story.
        report["problems"].append(
            "no judgeable layers in manifest -- nothing to "
            "complete (omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def _mirror(survivor, target, axis, ventries, shape, out_dir, row,
            completed_used):
    import numpy as np
    from PIL import Image

    ys, xs = np.nonzero(survivor["claimed"])
    mx = np.rint(2.0 * axis - xs).astype(int)
    inside = (mx >= 0) & (mx < shape[1])
    row["clipped_px"] = int((~inside).sum())
    if len(xs) and row["clipped_px"] > MAX_CLIP_FRAC * len(xs):
        row["verdict"] = "refused-mirror-off-canvas"
        return
    done = np.zeros(shape + (4,), np.uint8)
    done[ys[inside], mx[inside]] = \
        survivor["rgba"][ys[inside], xs[inside]]
    done_mask = done[..., 3] > CLAIM_ALPHA
    # Occlusion: mirrored px already claimed by a non-underlay
    # layer would be hidden / double-claimed.
    overlaps = {}
    for o in ventries:
        if o is survivor or o["rgba"].shape[:2] != shape \
                or o["parsed"]["base"] in UNDERLAY_BASES:
            continue
        n = int((done_mask & o["claimed"]).sum())
        if n:
            overlaps[o["name"]] = n
    done_px = int(done_mask.sum())
    union = np.zeros(shape, bool)
    for o in ventries:
        if o is survivor or o["rgba"].shape[:2] != shape \
                or o["parsed"]["base"] in UNDERLAY_BASES:
            continue
        union |= o["claimed"]
    overlap_px = int((done_mask & union).sum())
    # Two completions landing on one filename must not
    # silently overwrite each other (cycle 5203, mirror of
    # foreign-carve 5202).
    fname = _safe(target) + "_completed_mirror.png"
    if fname in completed_used:
        stem, ext = os.path.splitext(fname)
        n = 2
        while f"{stem}_{n}{ext}" in completed_used:
            n += 1
        fname = f"{stem}_{n}{ext}"
    completed_used.add(fname)
    Image.fromarray(done).save(
        os.path.join(out_dir, "completed", fname))
    row.update(
        completed=True, method="mirror", file=fname,
        completed_px=done_px,
        bbox=_stats(done_mask)["bbox"],
        overlap_px=overlap_px,
        overlap_frac=round(overlap_px / done_px, 3)
        if done_px else None,
        overlap_by_layer=dict(sorted(
            overlaps.items(), key=lambda kv: -kv[1])[:5]),
        provenance={"completed": True, "method": "mirror",
                    "source": survivor["name"],
                    "axis_x": round(axis, 2),
                    "disclaimer": DISCLAIMER},
        verdict="completed-occluded-suspect"
        if done_px and overlap_px > OCCLUDED_FRAC * done_px
        else "completed-mirror")


def format_report(report):
    lines = [f"pair-complete prototype: {report['dir']}",
             f"  {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    ex = report["excluded"]
    if ex["inpainted"] or ex["scene"]:
        lines.append(f"  excluded: {ex['inpainted']} _inpainted, "
                     f"{ex['scene']} scene layer(s)")
    for view in report["views"]:
        for cat, ax in view["axes"].items():
            lines.append(
                f"  view {view['view'] or 'single'} {cat} axis "
                f"{ax['axis_x']} spread {ax['spread_px']}px"
                + (" AXIS-UNCERTAIN" if ax["uncertain"] else "")
                + f" anchors {ax['anchors']}")
        for row in view["pairs"]:
            if row["verdict"] == "no-source-both-missing":
                lines.append(
                    f"    {row['base']}: no-source-both-missing "
                    f"(l {row['left_px']}px, r {row['right_px']}px)")
                continue
            line = (f"    {row['target']}: {row['verdict']} "
                    f"from {row['source']} "
                    f"({row['source_px']}px, existing "
                    f"{row['existing_px']}px)")
            if row["completed"]:
                line += (f" -> {row['completed_px']}px bbox "
                         f"{row['bbox']}, overlap "
                         f"{row['overlap_frac']} "
                         f"{row['overlap_by_layer']}, clipped "
                         f"{row['clipped_px']}px")
            elif "cross_axis_frac" in row:
                line += (f" (cx {row['source_cx']}, cross-axis "
                         f"frac {row['cross_axis_frac']})")
            lines.append(line)
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; not wired into split)")
    return "\n".join(lines)
