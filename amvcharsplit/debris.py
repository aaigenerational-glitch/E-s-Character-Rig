"""Debris disposition prototype (audit B1).

Stored splits ship layers full of detached components -- the
schoolgirl hair base alone has 248 components and 185 specks,
full-body back/front hair 278/283 -- and strict QA gate 9
fails the debris without saying where any of it belongs.
This prototype decides, for every detached component of every
layer on a COPY of a stored result (the result folder is
never modified), one disposition, and records where every
pixel went.  Nothing is simply deleted:

- ``keep-main``: the layer's largest component.
- ``keep-secondary``: a legitimate second mass -- a stroke
  part (glasses/lash/brow/blush) fragment in the layer's own
  colour, or a large (>=20% of the layer) own-colour mass
  (bilateral anatomy riding one section).
- ``merge-parent``: own-colour fragment within a line-art gap
  of the main mass, or touching the manifest parent / the
  same-base layer (piece fragment against its base) in that
  layer's colour -- it belongs to that section,
  bridging/redraw is the pipeline's job.  Same-FAMILY is not
  enough: neck/hands/arm/face are all skin but separate
  sections (the schoolgirl neck hands-candidate touches
  arm-l; merging it there would bury the hands), and the
  hair base is never a merge target either.
- ``rehome``: foreign-colour mass whose strongest neighbour
  is a different-family layer and whose colour matches that
  receiver's median far better than its donor's -- the
  receiver is named, the pixels are written to a per-receiver
  additions PNG, never dropped.
- ``drop-debris``: specks (<=5px, QA's line) only.  Recorded
  in the ledger and the debris PNG, recoverable.
- ``unresolved``: detached, colour/geometry ambiguous -- kept
  visible, counted, not condemned and not hidden.

Colour is median-RGB distance (a blunt instrument: grey
shading, pink hair and pale highlights can sit near several
medians, which is why rehome needs a margin over the donor
and unresolved exists).  The donor median comes from the main
component, so a layer whose main mass is itself foreign
(schoolgirl neck: main is the hair-coloured 487px mass, the
hands read 271 from "donor") inverts the distances -- those
components land unresolved, not rehomed, which is the safe
failure.  Background/prop (scene) and
``_inpainted`` twins are excluded and counted; scene layers
are never proposed as receivers, and neither is the hair
base (B4's underlay -- completed underlays must not absorb
debris).  Every claimed px (alpha > 12, QA's line) lands in
exactly one disposition; accounting is asserted per layer.

Outputs under ``out_dir``: per-view disposition PNGs in
original colours, a tinted composite (keep grey, merge cyan,
rehome red, drop magenta, unresolved yellow), ``cleaned/``
copies of judged layers with only rehome+drop removed
(unresolved stays -- a proposal, not a verdict), ``rehomed/``
additions per receiver, and ``report.json`` with the
component ledger (>=20px, non-main).

Wired into split behind ``--clean-debris`` (loop cycle
5301, research queue item 2 first wiring step, Batch B
dependency order): ``apply_debris_clean`` runs the judge on
the written layers and applies only the two dispositions
that move pixels -- ``rehome`` (donor loses the foreign
mass, the named receiver gains it where it does not
already claim) and ``drop-debris`` (<=5px specks).
``merge-parent`` / ``keep-secondary`` / ``unresolved``
pixels stay exactly where they are: unresolved is kept
visible, never silently deleted or forced into a section.
Default off; the stored baselines are unchanged until a
heavy re-split opts in.  Stored-output measurement first
(cycle 5301, applied to copies, strict QA on the copies):
schoolgirl rehome 0px + drop 622px specks, unresolved
4,052px stays, QA 9 -> 7; full-body rehome 689px (back
hair 682, front hair 7) + drop 1,250px, unresolved
36,789px stays, QA 7 -> 6; sheet rehome 18px + drop
281px, unresolved 733px stays, QA 37 -> 36.  The speck
drop duplicates the written-speck sweep a fresh split
already runs, so a fresh --clean-debris split should
expect mainly the rehome part; the own-colour rehome
guard below came from this measurement (the first apply
rehomed schoolgirl front-hair fragments into glasses/
neck and polluted both crops).
The judge refusing (unknown/joined/unusable layers) means
nothing is applied -- a partial clean over an unaccounted
joined piece would hide exactly what gate 10 names.

``python -m amvcharsplit debris <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_debris/`` beside the
result folder).

Unusable inputs are named problems, never judged (loop cycle
5196, mirroring ae-check 5184 / strict QA 5188 / crop-sheet
5189): a wrong-shape manifest/layers/layer crashed the judge
with AttributeError, a nameless layer was judged clean as
"?", an alpha-less flattened plate converted to a full-canvas
opaque slab and read as one clean keep-main mass (and could
receive rehomes), and a wrong-size thumbnail listed first set
the view shape so the healthy canvas-sized layers were the
ones skipped.  Plates must be regular files, decodable,
canvas-sized (or the view's modal plate size when the canvas
record is unusable, itself a named problem) and carrying
alpha; excluded plates are neither judged nor receivers, and
the healthy layers still are.  Cleaned copies never silently
overwrite each other on a shared basename.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never judged
as a section of its own (loop cycle 5271, mirroring
pair-complete 5270 / foreign-carve 5269): it parses with no
view and no family, so it invented a single view beside the
sheet's real views and was judged there with problems []
-- both stored sheet combine proofs carry exactly that
view, its detached fragment merge-parented into itself --
two unknown layers merge-parented into each other (both
bases None read as same-base), a foreign mass inside an
unknown layer rehomed out of a joined piece, an unknown
``_inpainted`` twin was silently counted as a routine
excluded twin, and a combined-only manifest read problems
[] beside the invented view, a clean pass for a joined
piece.  An unusable unknown plate is named only for its
plate, a duplicate unknown is named once; with no judgeable
view left the omission is named beside the unknown.

A join recorded under a known name (``front hair``
combined_from front+back hair, or kind ``combined``, loop
cycle 5289, mirror of strict QA gate 10 / foreign-carve +
pair-complete 5288) is named too and excluded from every
role -- judged layer, neighbour, rehome receiver, merge
target and view formation alike; it judged, received a
400px rehome and merge-parented a strand fragment clean
with problems [], and a joined ``_inpainted`` twin was
counted as a routine excluded completion.  A
single-constituent combine is a rename and stays clean; a
joined-only layer names the omission beside it.
"""
import json
import os
import re

from .taxonomy import CLASSES, parse_layer_name, resolve_reference

CLAIM_ALPHA = 12
SPECK_MAX_PX = 5
LEDGER_MIN_PX = 20
STROKE_BASES = ("glasses", "eyelash", "eyebrow", "blush")
SCENE_BASES = ("background", "prop")
DISPOSITIONS = ("keep-main", "keep-secondary", "merge-parent",
                "rehome", "drop-debris", "unresolved")
_TINTS = {"keep-main": (120, 120, 120), "keep-secondary": (190, 190, 190),
          "merge-parent": (0, 200, 220), "rehome": (235, 50, 40),
          "drop-debris": (235, 0, 200), "unresolved": (240, 210, 0)}


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError) as e:
        return None, f"manifest.json unreadable: {e}"


def _family(base):
    return CLASSES[base][0] if base in CLASSES else None


def _median_colour(rgba, mask):
    import numpy as np
    if not mask.any():
        return None
    return np.median(rgba[..., :3][mask].astype(np.float32), axis=0)


def _dist(a, b):
    import numpy as np
    if a is None or b is None:
        return None
    return float(np.sqrt(((a - b) ** 2).sum()))


def _components(claimed):
    """[(px, bbox, cropped_mask)] largest first; cropped masks
    keep memory bounded on debris-heavy layers."""
    import numpy as np
    from scipy import ndimage
    lab, _n = ndimage.label(claimed, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        crop = lab[sl] == i
        out.append({"px": int(crop.sum()),
                    "bbox": [int(sl[1].start), int(sl[0].start),
                             int(sl[1].stop), int(sl[0].stop)],
                    "crop": crop, "sl": sl})
    return sorted(out, key=lambda c: -c["px"])


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not judged, is never a "
            "neighbour, rehome receiver or merge target, and "
            "its pixels are unaccounted in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5289): a recorded combine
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
            "piece, not its own section; not judged, never "
            "a neighbour, rehome receiver or merge target, "
            "and its pixels are unaccounted in this report")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _canvas_size(manifest):
    """(width, height) from a usable canvas record, else None.
    Bools and fractional sizes are not a canvas (cycle 5182)."""
    canvas = manifest.get("canvas")
    if not isinstance(canvas, dict):
        return None
    size = []
    for key in ("width", "height"):
        value = canvas.get(key)
        if isinstance(value, bool) \
                or not isinstance(value, (int, float)) \
                or value != value or value in (float("inf"),) \
                or not float(value).is_integer() or value <= 0:
            return None
        size.append(int(value))
    return tuple(size)


def judge_debris(result_dir, out_dir):
    """Run the B1 prototype; write disposition/cleaned/rehomed
    PNGs + report.json under ``out_dir``, return the report."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "views": [], "excluded": {"inpainted": 0, "scene": 0}}
    os.makedirs(os.path.join(out_dir, "cleaned"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "rehomed"), exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing judged -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing judged -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report
    canvas = _canvas_size(manifest)
    if canvas is None and layers:
        report["problems"].append(
            "manifest.json canvas is missing or unusable; plate "
            "size is judged against each view's most common "
            "plate size instead of the recorded canvas")

    candidates = []       # usable plates, before the size check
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
        parsed = parse_layer_name(name)
        # Only a known base's twin is a routine excluded
        # completion (cycle 5271): an unknown _inpainted twin
        # is a combined/lookalike layer and is named below on
        # its usable plate, not silently counted away here.
        # A joined twin is named below too (cycle 5289), not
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
                "not judged")
            continue
        parent = layer.get("parent")
        if parent is not None and not (
                isinstance(parent, str) and parent.strip()):
            report["problems"].append(
                f"{name}: unusable parent {parent!r}; parent "
                "merge ignored for this layer")
            parent = None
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
                rgba = np.array(img.convert("RGBA"))
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            report["problems"].append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- skipped, not "
                "judged and not a receiver")
            continue
        candidates.append({
            "name": name, "parsed": parsed, "layer": layer,
            "parent": parent, "file": fname, "rgba": rgba,
            "size": size,
        })

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones that get skipped (cycle 5196).
    by_view = {}
    for cand in candidates:
        by_view.setdefault(cand["parsed"]["view"], []).append(cand)
    entries = []          # judged + receiver-candidate layers
    seen_unknown = set()
    seen_joined = set()
    for view, vcands in by_view.items():
        if canvas is not None:
            expected = canvas
        else:
            counts = {}
            for cand in vcands:
                counts[cand["size"]] = counts.get(cand["size"], 0) + 1
            expected = max(
                counts, key=lambda s: (counts[s], s[0] * s[1]))
        for cand in vcands:
            if cand["size"] != expected:
                report["problems"].append(
                    f"{cand['name']}: file {cand['file']!r} is "
                    f"{cand['size'][0]}x{cand['size'][1]}, not "
                    f"the {expected[0]}x{expected[1]} "
                    f"{'canvas' if canvas is not None else 'view plate size'}; "
                    "layers are full-canvas plates -- skipped, "
                    "not judged in thumbnail coordinates and "
                    "not a receiver")
                continue
            # An unknown layer is named, never judged (cycle
            # 5271, mirroring pair-complete 5270): checked on
            # the usable plate only, so an unusable unknown
            # plate is named for its plate above and not
            # twice, and a duplicate unknown is named once.
            # It joins no view: it parses viewless, so as an
            # entry it invented a single view beside the
            # sheet's real views, and it is never judged, a
            # neighbour, a rehome receiver or a merge target
            # (two unknown bases, both None, read as
            # same-base and merge-parented into each other).
            if cand["parsed"]["base"] is None \
                    and cand["name"] not in seen_unknown:
                seen_unknown.add(cand["name"])
                report["problems"].append(
                    _unknown_problem(cand["name"]))
            # A join under a known name is named beside the
            # unknown test (cycle 5289): "front hair"
            # combined_from front+back hair judged clean, a
            # kind-combined "leg-l" received a 400px rehome
            # and a joined parent merge-parented a strand
            # fragment, all with problems [].  Checked on
            # the usable plate only, so an unusable joined
            # plate is named only for its plate above; a
            # duplicate join is named once, like a duplicate
            # unknown (debris has no duplicate naming for
            # known layers), while a clean layer sharing the
            # name still judges.  A joined layer joins no
            # view and is never judged, a neighbour, a
            # rehome receiver or a merge target.
            joined = _joined_problem(cand["name"], cand["layer"])
            if joined and cand["name"] not in seen_joined:
                seen_joined.add(cand["name"])
                report["problems"].append(joined)
            if cand["parsed"]["base"] is None or joined:
                continue
            rgba = cand["rgba"]
            claimed = rgba[..., 3] > CLAIM_ALPHA
            comps = _components(claimed) if claimed.any() else []
            main = comps[0] if comps else None
            main_mask = np.zeros(claimed.shape, bool)
            if main:
                main_mask[main["sl"]] = main["crop"]
            ys, xs = np.nonzero(claimed)
            entries.append({
                **cand, "claimed": claimed, "comps": comps,
                "main_mask": main_mask,
                "median": _median_colour(rgba, main_mask),
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1, int(ys.max()) + 1]
                if len(xs) else None,
                "family": _family(cand["parsed"]["base"]),
            })

    views = {}
    for e in entries:
        views.setdefault(e["parsed"]["view"], []).append(e)
    cleaned_used = set()

    for view, ventries in views.items():
        shape = ventries[0]["rgba"].shape[:2]
        merge_gap = max(3, int(round(0.003 * max(shape))))
        disp_imgs = {d: np.zeros(shape + (4,), np.uint8)
                     for d in DISPOSITIONS}
        composite = np.zeros(shape + (4,), np.uint8)
        composite[..., :3] = 24
        composite[..., 3] = 255
        layer_rows, ledger, receivers = [], [], {}
        rehome_imgs = {}

        for e in ventries:
            # Every entry passed the canvas/modal size check
            # above, so all plates in the view share `shape`.
            claimed_px = int(e["claimed"].sum())
            row = {"name": e["name"], "claimed_px": claimed_px,
                   "components": len(e["comps"]),
                   "disposition_px": {d: 0 for d in DISPOSITIONS},
                   "disposition_components":
                       {d: 0 for d in DISPOSITIONS}}
            if not e["comps"]:
                row["empty"] = True
            # Distance to main mass, capped: only the merge gap
            # matters, so EDT runs on the layer bbox + pad.
            dist_to_main = None
            if e["bbox"] and len(e["comps"]) > 1:
                pad = merge_gap + 8
                x0 = max(0, e["bbox"][0] - pad)
                y0 = max(0, e["bbox"][1] - pad)
                x1 = min(shape[1], e["bbox"][2] + pad)
                y1 = min(shape[0], e["bbox"][3] + pad)
                dist_to_main = (ndimage.distance_transform_edt(
                    ~e["main_mask"][y0:y1, x0:x1]).astype(np.float32),
                    y0, x0)
            cleaned = e["rgba"].copy()
            parent_name = e["parent"]
            # The parent reference resolves through the
            # taxonomy (cycle 5254, mirror of aeplan 5250):
            # "Front Hair" recorded for the emitted
            # "front hair" is that parent, not a layer that
            # was never emitted -- exact matching left the
            # fragment touching it unresolved.  An ambiguous
            # reference (both spellings shipped) resolves to
            # nothing and is never guessed.
            resolved_parent = resolve_reference(
                parent_name,
                {o["name"]: o["name"] for o in ventries})[0] \
                if parent_name else None

            for ci, comp in enumerate(e["comps"]):
                bbox, sl = comp["bbox"], comp["sl"]
                comp_rgba = e["rgba"][sl]
                colour = _median_colour(comp_rgba, comp["crop"])
                own_dist = _dist(colour, e["median"])
                receiver, target, reason = None, None, ""
                if ci == 0:
                    disp, reason = "keep-main", "largest component"
                elif comp["px"] <= SPECK_MAX_PX:
                    disp = "drop-debris"
                    reason = f"speck <= {SPECK_MAX_PX}px"
                else:
                    # Neighbour adjacency on the 2px ring, built
                    # inside a padded window (dilating the bare
                    # bbox crop would clip the ring at its edges).
                    wy0, wx0 = max(0, bbox[1] - 2), max(0, bbox[0] - 2)
                    wy1 = min(shape[0], bbox[3] + 2)
                    wx1 = min(shape[1], bbox[2] + 2)
                    win = np.zeros((wy1 - wy0, wx1 - wx0), bool)
                    ry, rx = bbox[1] - wy0, bbox[0] - wx0
                    win[ry:ry + comp["crop"].shape[0],
                        rx:rx + comp["crop"].shape[1]] = comp["crop"]
                    ring_full = ndimage.binary_dilation(
                        win, iterations=2) & ~win
                    neighbours = []
                    for o in ventries:
                        if o is e or o["bbox"] is None \
                                or o["rgba"].shape[:2] != shape:
                            continue
                        ob = o["bbox"]
                        if ob[2] <= wx0 or ob[0] >= wx1 \
                                or ob[3] <= wy0 or ob[1] >= wy1:
                            continue
                        hits = int((ring_full & o["claimed"]
                                    [wy0:wy1, wx0:wx1]).sum())
                        if hits:
                            neighbours.append((hits, o))
                    neighbours.sort(key=lambda t: -t[0])

                    # Rehome: foreign colour, different-family
                    # neighbour matches far better than donor.
                    for hits, o in neighbours:
                        if o["family"] is None \
                                or o["family"] == e["family"] \
                                or o["parsed"]["base"] == "hair base":
                            continue
                        recv_dist = _dist(colour, o["median"])
                        # A receiver smaller than the component is
                        # a colour coincidence (61px of back hair
                        # "matching" a 20px blush median), not a
                        # home.
                        # Own-colour guard (cycle 5301 stored
                        # measurement): a component already
                        # within own-colour distance of its
                        # donor (<=60, the keep-secondary
                        # line) is a detached piece of its own
                        # section, not foreign debris -- the
                        # schoolgirl front-hair fragments
                        # (own dist 42/52) rehomed into
                        # glasses/neck on a closer dark/skin
                        # median and polluted both crops,
                        # while the one true foreign mass
                        # (full-body topwear -> back hair,
                        # own dist 218) passes easily.  Such
                        # fragments fall through to
                        # merge/keep/unresolved, kept visible
                        # in their own section.
                        if hits >= 4 and int(o["claimed"].sum()) \
                                >= comp["px"] \
                                and recv_dist is not None \
                                and recv_dist <= 60 \
                                and own_dist is not None \
                                and own_dist > 60 \
                                and recv_dist + 20 < own_dist:
                            disp, receiver = "rehome", o["name"]
                            reason = (
                                f"colour dist {recv_dist:.0f} to "
                                f"{o['name']} vs {own_dist:.0f} to "
                                f"donor, {hits}px border")
                            break
                    else:
                        # Merge: near own main in own colour, or
                        # touching parent / same-family layer in
                        # that layer's colour.
                        gap = None
                        if dist_to_main is not None:
                            dmap, dy0, dx0 = dist_to_main
                            sub = dmap[bbox[1] - dy0:bbox[3] - dy0,
                                       bbox[0] - dx0:bbox[2] - dx0]
                            if sub.shape == comp["crop"].shape:
                                gap = float(sub[comp["crop"]].min())
                        if gap is not None and gap <= merge_gap \
                                and own_dist is not None \
                                and own_dist <= 80:
                            disp = "merge-parent"
                            target = e["name"]
                            reason = (f"{gap:.0f}px from main mass "
                                      f"(gap <= {merge_gap}), "
                                      f"colour dist {own_dist:.0f}")
                        else:
                            for hits, o in neighbours:
                                if o["parsed"]["base"] == "hair base":
                                    continue
                                # Parent merge only within the
                                # family (skirt's parent topwear is
                                # a different section); same-base
                                # merge only same side (leg-l is
                                # not leg-r's section).
                                is_parent = o["name"] == resolved_parent \
                                    and o["family"] == e["family"]
                                is_same_base = \
                                    o["parsed"]["base"] == \
                                    e["parsed"]["base"] and \
                                    o["parsed"]["side"] == \
                                    e["parsed"]["side"]
                                if not (is_parent or is_same_base):
                                    continue
                                od = _dist(colour, o["median"])
                                if od is not None and od <= 60:
                                    disp = "merge-parent"
                                    target = o["name"]
                                    reason = (
                                        f"touching "
                                        f"{'parent ' if is_parent else 'same-base '}"
                                        f"{o['name']} ({hits}px "
                                        f"border), colour dist "
                                        f"{od:.0f}")
                                    break
                            else:
                                if own_dist is not None \
                                        and own_dist <= 60 and (
                                        e["parsed"]["base"]
                                        in STROKE_BASES
                                        or comp["px"] >= 0.2
                                        * claimed_px):
                                    disp = "keep-secondary"
                                    reason = (
                                        "stroke-part fragment, "
                                        "own colour"
                                        if e["parsed"]["base"]
                                        in STROKE_BASES else
                                        f"large second mass "
                                        f"({comp['px'] / claimed_px:.0%} "
                                        "of layer), own colour")
                                else:
                                    disp = "unresolved"
                                    reason = (
                                        "detached; colour dist "
                                        f"{own_dist:.0f} to donor"
                                        if own_dist is not None else
                                        "detached; no donor colour")
                                    if neighbours:
                                        reason += (
                                            f", strongest neighbour "
                                            f"{neighbours[0][1]['name']} "
                                            f"({neighbours[0][0]}px "
                                            "border) not a colour match")
                row["disposition_px"][disp] += comp["px"]
                row["disposition_components"][disp] += 1
                mask_full = np.zeros(shape, bool)
                mask_full[sl] = comp["crop"]
                disp_imgs[disp][mask_full] = e["rgba"][mask_full]
                composite[mask_full] = _TINTS[disp] + (255,)
                if disp in ("rehome", "drop-debris"):
                    cleaned[mask_full] = 0
                if disp == "rehome":
                    img = rehome_imgs.setdefault(
                        receiver, np.zeros(shape + (4,), np.uint8))
                    img[mask_full] = e["rgba"][mask_full]
                    rec = receivers.setdefault(receiver, {
                        "receiver": receiver, "px": 0, "donors": {}})
                    rec["px"] += comp["px"]
                    rec["donors"][e["name"]] = \
                        rec["donors"].get(e["name"], 0) + comp["px"]
                if comp["px"] >= LEDGER_MIN_PX and disp != "keep-main":
                    ledger.append({
                        "layer": e["name"], "px": comp["px"],
                        "bbox": bbox, "disposition": disp,
                        "receiver": receiver, "merge_target": target,
                        "reason": reason})
            row["accounted_px"] = sum(row["disposition_px"].values())
            row["accounting_ok"] = row["accounted_px"] == claimed_px
            row["cleaned_px"] = int(
                (cleaned[..., 3] > CLAIM_ALPHA).sum())
            # Two layers sharing a basename (layers/a/x.png,
            # layers/b/x.png) must not silently overwrite each
            # other's cleaned copy (cycle 5196).
            fname = _safe(os.path.basename(e["file"]))
            if fname in cleaned_used:
                stem, ext = os.path.splitext(fname)
                n = 2
                while f"{stem}_{n}{ext}" in cleaned_used:
                    n += 1
                fname = f"{stem}_{n}{ext}"
            cleaned_used.add(fname)
            row["cleaned_file"] = fname
            layer_rows.append(row)
            Image.fromarray(cleaned).save(
                os.path.join(out_dir, "cleaned", fname))

        prefix = (view or "single") + "_debris"
        files = {}
        for disp, img in disp_imgs.items():
            if (img[..., 3] > CLAIM_ALPHA).any():
                fname = f"{prefix}_{disp}.png"
                Image.fromarray(img).save(os.path.join(out_dir, fname))
                files[disp] = fname
        comp_name = f"{prefix}_composite.png"
        Image.fromarray(composite).save(os.path.join(out_dir, comp_name))
        files["composite"] = comp_name
        for receiver, img in rehome_imgs.items():
            Image.fromarray(img).save(os.path.join(
                out_dir, "rehomed",
                _safe(receiver) + "_additions.png"))
        report["views"].append({
            "view": view, "merge_gap_px": merge_gap,
            "layers": sorted(layer_rows,
                             key=lambda r: -r["claimed_px"]),
            "ledger": sorted(ledger, key=lambda r: -r["px"]),
            "receivers": sorted(receivers.values(),
                                key=lambda r: -r["px"]),
            "files": files,
        })

    if not report["views"]:
        # Named even beside other problems (cycle 5271): a
        # combined-only manifest names its unknown layer AND
        # the omission, so neither reads as the whole story.
        report["problems"].append(
            "no judgeable layers in manifest -- nothing to decide "
            "(omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"debris prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    ex = report["excluded"]
    if ex["inpainted"] or ex["scene"]:
        lines.append(f"  excluded: {ex['inpainted']} _inpainted, "
                     f"{ex['scene']} scene layer(s)")
    for view in report["views"]:
        lines.append(f"  view {view['view'] or 'single'} "
                     f"(merge gap <= {view['merge_gap_px']}px):")
        for row in view["layers"]:
            disp = row["disposition_px"]
            detached = row["claimed_px"] - disp["keep-main"]
            if not detached and not row.get("empty"):
                continue
            lines.append(
                f"    {row['name']}: {row['claimed_px']}px in "
                f"{row['components']} components -> "
                + (", ".join(
                    f"{d} {disp[d]}px/"
                    f"{row['disposition_components'][d]}c"
                    for d in DISPOSITIONS if disp[d])
                   or "empty")
                + f"; cleaned {row['cleaned_px']}px; accounting "
                  f"{'OK' if row['accounting_ok'] else 'MISMATCH'}")
        for rec in view["receivers"]:
            donors = ", ".join(f"{d} {px}px"
                               for d, px in rec["donors"].items())
            lines.append(f"    rehome -> {rec['receiver']}: "
                         f"{rec['px']}px from {donors}")
        for item in view["ledger"][:12]:
            lines.append(
                f"      {item['disposition']}: {item['layer']} "
                f"{item['px']}px bbox {item['bbox']} -- "
                f"{item['reason']}")
        if len(view["ledger"]) > 12:
            lines.append(f"      ... {len(view['ledger']) - 12} more "
                         "ledger entries in report.json")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; split applies this "
                 "judge only behind --clean-debris)")
    return "\n".join(lines)


def apply_debris_clean(result_dir, evidence_dir=None):
    """Apply the judge's pixel-moving dispositions in place.

    Loop cycle 5301 (research queue item 2, first Batch B
    wiring step): judge the written layers of ``result_dir``
    and, only when the judge names no problems, replace each
    donor layer file with its cleaned copy (rehome +
    drop-debris removed, unresolved kept) and merge each
    receiver's rehomed additions into the receiver file
    where the receiver does not already claim (alpha > 12);
    overlap px are counted, not overwritten, so a completed
    receiver's own redraw is never painted over by donor
    pixels.  Duplicate judged layer names refuse the whole
    apply: rows are sorted by size, so a name-only mapping
    could clean the wrong plate.  Returns a summary dict;
    ``applied`` False means no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "changed": [], "receivers": {},
               "rehomed_px": 0, "added_px": 0,
               "overlap_skipped_px": 0, "dropped_px": 0,
               "unresolved_px": 0, "merge_parent_px": 0,
               "problems": []}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; debris clean not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_debris_")
    try:
        report = judge_debris(result_dir, judge_dir)
        summary["excluded"] = report["excluded"]
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary
        rows = [row for view in report["views"]
                for row in view["layers"]]
        names = [row["name"] for row in rows]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged layer name(s) "
                + ", ".join(dupes)
                + "; debris clean not applied (a name-only "
                "mapping could clean the wrong plate)")
            return summary
        missing = [n for n in names if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "judged layer(s) without exactly one manifest "
                "record: " + ", ".join(sorted(missing))
                + "; debris clean not applied")
            return summary
        for row in rows:
            disp = row["disposition_px"]
            summary["rehomed_px"] += disp["rehome"]
            summary["dropped_px"] += disp["drop-debris"]
            summary["unresolved_px"] += disp["unresolved"]
            summary["merge_parent_px"] += disp["merge-parent"]
            if disp["rehome"] or disp["drop-debris"]:
                shutil.copyfile(
                    os.path.join(judge_dir, "cleaned",
                                 row["cleaned_file"]),
                    os.path.join(result_dir,
                                 records[row["name"]][0]["file"]))
                summary["changed"].append(row["name"])
        for view in report["views"]:
            for rec in view["receivers"]:
                receiver = rec["receiver"]
                additions = np.array(Image.open(os.path.join(
                    judge_dir, "rehomed",
                    _safe(receiver) + "_additions.png")
                ).convert("RGBA"))
                path = os.path.join(
                    result_dir, records[receiver][0]["file"])
                plate = np.array(
                    Image.open(path).convert("RGBA"))
                claim = additions[..., 3] > CLAIM_ALPHA
                add = claim & ~(plate[..., 3] > CLAIM_ALPHA)
                plate[add] = additions[add]
                Image.fromarray(plate).save(path)
                summary["added_px"] += int(add.sum())
                summary["overlap_skipped_px"] += int(
                    (claim & ~add).sum())
                summary["receivers"][receiver] = {
                    "px": rec["px"], "donors": rec["donors"],
                    "added_px": int(add.sum())}
                if receiver not in summary["changed"]:
                    summary["changed"].append(receiver)
        summary["changed"].sort()
        # The shipped manifest must describe the shipped
        # files (cycle 5301 measurement: applying without
        # this refresh earned every baseline a fresh
        # "manifest disagrees with written PNGs" QA flag):
        # recompute pixels/bbox for every changed layer,
        # write manifest.json back, and return the refreshed
        # records so split can sync its in-memory manifest
        # instead of overwriting this write with stale counts.
        summary["records"] = {}
        for name in summary["changed"]:
            record = records[name][0]
            plate = np.array(Image.open(os.path.join(
                result_dir, record["file"])).convert("RGBA"))
            claimed = plate[..., 3] > CLAIM_ALPHA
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
