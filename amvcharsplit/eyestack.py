"""Eye-stack repair prototype (audit B9).

The stored outputs fail the eye stack as one connected system,
never one part at a time:

- schoolgirl: NO eyewhite layers at all, so both full-circle
  irises (922/914px) parent to layers that do not exist;
  eyebrow-r missing; glasses 966px in 11 components spanning
  y35-115 -- far below the eye band (iris y60-94), in the
  same median colour as iris/lash, i.e. glasses/eye-pocket
  confusion.
- full-body: eyewhites are skin-coloured (median within a
  few units of the face median -- a "white" indistinguishable
  from skin), eyewhite-r is 74px while iris-r is 355px (the
  iris is bigger than its pocket), iris-l/iris-r are 148 vs
  355px, no eyebrows at all, eyelash-r is 7 components
  spanning y119-159.
- sheet front: iris-l/r are 3/8px specks, eyelash-l 4px,
  glasses 36px over the right eye only, no face/eyewhite/
  brow; the back view carries phantom nose/mouth.

This prototype judges the whole stack per view on a COPY of
stored layers (result folder never modified, NOT wired into
split) and proposes rebuilds where stored evidence supports
one:

- Inventory per view: front/single expect eyewhite / iris /
  eyelash / eyebrow per side; side expects ONE eye (either
  side label); back expects NO features -- any eye/nose/
  mouth/blush there is a named phantom.  Missing and tiny
  (<= 2px) parts are named, never silently absent.  Dangling
  parents (iris -> missing eyewhite) are named with the
  proposed reparent (the rebuilt pocket, else face).
- Eyewhite colour: median vs the same-view face median.
  Within 25 units = skin-coloured (non-white); luminance
  < 140 = dark; else white-plausible/tinted.  Iris px >
  eyewhite px = iris-exceeds-pocket.
- Iris shape: bbox aspect + fill ratio (a disc fills ~0.785
  of its bbox) checked against the "(full circle)" name;
  pair asymmetry by px ratio.  A speck iris (< 20px) has no
  circle evidence and its disc rebuild is refused.
- Glasses: components, px inside each eye's iris bbox and
  inside the iris masks themselves (pocket confusion), which
  eyes it covers (one-eye-only named), vertical span vs the
  eye band, median colour vs iris median.
- Rebuild proposals, marked redrawn, never recovered art:
  eyewhite pocket = hole-filled (iris + eyelash + eyewhite)
  footprint minus iris minus eyelash, painted in the stored
  eyewhite median when one exists and is not skin-coloured/
  dark, otherwise an ASSUMED light neutral named as assumed
  (no stored evidence); iris disc = circle through the iris
  centroid with r = sqrt(px/pi) in the iris median, with
  stored-outside-disc and disc-outside-stored fractions so a
  bad fit is visible.  Missing brow is B8's mirror job and
  is cross-referenced, not duplicated here.

Outputs under ``out_dir``: ``rebuilt/`` pocket/disc PNGs,
per-view eye-band composite (face grey, eyewhite blue, iris
red, eyelash yellow, eyebrow green, glasses magenta; crop
scaled up nearest-neighbour), and ``report.json``.

Since loop cycle 5307 (research queue item 2, sixth Batch B
wiring step, after debris, foreign-carve, geometric hair
purity, neck-clean and face-plate) the split applies the
rebuilds behind ``--clean-eyes`` (default off):
``apply_eye_stack`` unions the rebuilt pocket into the
existing eyewhite layer (never shrinks it; added px painted
the pocket colour, and a skin-coloured/dark eyewhite -- the
full-body defect -- is repainted whole in the assumed light
neutral, counted, because keeping its px keeps a "white"
indistinguishable from skin) and unions the rebuilt disc
into the existing iris only when the stored iris is not
already disc-shaped (every stored iris is, fill 0.76-0.81;
a flat median disc over it would erase iris art for no
shape gain) and the disc fit is close.  Withheld, counted,
never invented: a missing/tiny eyewhite (no layer record is
created -- id/z/pivot/composite invention is queue item
3/5 work), an empty pocket (schoolgirl/sheet front: iris
fills the eye, no white evidence), a speck/missing iris,
and back-view phantoms.  Glasses/brow defects are named in
the summary, not repaired here.

``python -m amvcharsplit eye-stack <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_eye_stack/`` beside
the result folder).

Unusable inputs are named problems, never judged (loop
cycle 5204, mirroring debris 5196 / neck-clean 5197 /
face-plate 5198 / hair-base 5199 / hair-purity 5200 /
strand-sep 5201 / foreign-carve 5202 / pair-complete
5203): a list manifest, string layers/layer and an int
layer name crashed the repair with AttributeError, a
nameless layer was silently carried as "?", an alpha-less
flattened face/iris converted to a full-canvas opaque slab
(the iris judged a 10000px pocket-buster, the face median
poisoned), a thumbnail iris was judged in thumbnail
coordinates while a thumbnail face crashed the composite
on an empty crop, the recorded canvas was ignored, two
layers named "iris-l" kept the LARGER duplicate so the
original iris was lost unnamed, an int parent read as a
dangling parent, and an unreadable manifest wrote no
report.json.  Plates must be regular files, decodable,
canvas-sized (or the view's modal plate size when the
canvas record is unusable, itself a named problem) and
carrying alpha; excluded plates are neither eye parts, nor
the face median, nor glasses, nor back-view phantoms,
duplicate names keep the first usable plate, and the
healthy stack still judges.  report.json is written even
when nothing judges.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never silently
dropped or judged as a view of its own (loop cycle 5268,
mirroring neck-clean 5267 / face-plate 5266 / hair-base
5265): it parses with no view, so it invented a single view
beside the sheet's real views and drew nine false defects
(no face, every eye part missing) while the layer itself
went unnamed -- both stored sheet combine proofs carry
exactly that spurious view -- an unknown ``_inpainted`` twin
was silently counted as a routine excluded twin, and a
combined-only "eyes combined" reported problems [] beside
the same nine misattributed defects.  An unusable unknown
plate is named only for its plate, a duplicate keeps its
duplicate naming; with no judgeable view left the omission
is named beside the unknown.

A join recorded under a known name (``iris-l``
combined_from iris-l+iris-r, or kind ``combined``, loop
cycle 5287, mirror of strict QA gate 10 / hair-base +
face-plate 5286) is named too and excluded from every role
-- eye part, face median, glasses, back-view phantom and
view formation alike; it judged clean in all of them with
problems [].  A single-constituent combine is a rename and
stays clean; a joined _inpainted twin is named, not counted
as a routine excluded completion; a joined-only stack
names the omission beside it.
"""
import json
import os
import re

from .neckclean import _canvas_size
from .taxonomy import parse_layer_name, resolve_reference

CLAIM_ALPHA = 12
EYE_BASES = ("eyewhite", "iris", "eyelash", "eyebrow")
PHANTOM_BASES = EYE_BASES + ("nose", "mouth", "blush", "glasses")
TINY_PX = 2
MIN_IRIS_DISC_PX = 20
SKIN_DIST = 25.0
DARK_LUM = 140.0
ASYM_RATIO = 1.8
DISCLAIMER = ("rebuilt eye parts are redrawn proposals from "
              "stored footprints, NOT recovered original art")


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
            "or lookalike layer is not an eye part, face, "
            "glasses or phantom, and its pixels are "
            "unaccounted in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5287): a recorded combine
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
            "piece, not its own section; not an eye part, "
            "face, glasses or phantom, and its pixels are "
            "unaccounted in this report")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _stats(rgba, claimed):
    import numpy as np
    from scipy import ndimage
    px = int(claimed.sum())
    if not px:
        return {"px": 0, "bbox": None, "cx": None, "cy": None,
                "components": 0, "median_rgb": None}
    ys, xs = np.nonzero(claimed)
    return {"px": px,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "cx": float(xs.mean()), "cy": float(ys.mean()),
            "components": int(ndimage.label(claimed)[1]),
            "median_rgb": [int(v) for v in
                           np.median(rgba[claimed][:, :3], axis=0)]}


def _dist(a, b):
    return float(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5)


def repair_eye_stack(result_dir, out_dir):
    """Run the B9 prototype; write rebuilt/ PNGs, composites
    and report.json under ``out_dir``, return the report."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "views": [], "disclaimer": DISCLAIMER,
              "excluded": {"inpainted": 0}}
    os.makedirs(os.path.join(out_dir, "rebuilt"), exist_ok=True)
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

    # Shape-validate and inspect plates before judging any of
    # them (cycle 5204, mirror of pair-complete 5203): a
    # string layer or an int name crashed on .get()/strip, a
    # nameless layer was carried as "?", an alpha-less
    # face/iris converted to a full-canvas opaque slab, and
    # a thumbnail face crashed the composite.  Unusable
    # plates are named and are neither eye parts, nor the
    # face median, nor glasses, nor phantoms; the healthy
    # stack still judges.
    names = {layer.get("name") for layer in layers
             if isinstance(layer, dict)
             and isinstance(layer.get("name"), str)}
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
        # completion (cycle 5268): an unknown _inpainted twin
        # is a combined/lookalike layer and is named below on
        # its usable plate, not silently counted away here.
        # A joined twin is named below too (cycle 5287), not
        # counted as a routine completion.
        if parsed["inpainted"] and parsed["base"] is not None \
                and not _joined_problem(name, layer):
            report["excluded"]["inpainted"] += 1
            continue
        parent = layer.get("parent")
        if parent is not None and not isinstance(parent, str):
            report["problems"].append(
                f"{name}: unusable parent {parent!r}; treated "
                "as no parent, not a dangling parent")
            layer = {**layer, "parent": None}
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not judged")
            continue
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
                "slab, not a cut-out section -- skipped, not an "
                "eye part, not the face median, not glasses, "
                "not a phantom")
            continue
        candidates.append({
            "name": name, "parsed": parsed, "layer": layer,
            "file": fname, "rgba": rgba, "size": size,
        })

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones judged against it (cycle 5204).
    # A duplicate name keeps the first usable plate: two
    # "iris-l" layers kept the larger duplicate and lost the
    # original iris (cycle 5204).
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
                "judged in thumbnail coordinates, not an eye "
                "part, not the face median, not glasses, not "
                "a phantom")
            continue
        if cand["name"] in seen_names:
            report["problems"].append(
                f"{cand['name']}: duplicate layer name; keeping "
                "the first usable plate, this one skipped so it "
                "cannot replace the original eye part")
            continue
        seen_names.add(cand["name"])
        # An unknown layer is named, never silently dropped
        # (cycle 5268, mirroring neck-clean 5267): checked on
        # the usable plate only, so an unusable unknown plate
        # is named for its plate above and not twice, and a
        # duplicate reaches the duplicate naming above instead
        # of a second unknown line.  It joins no view: it
        # parses viewless, so as an entry it invented a
        # single view drawing nine false missing-eye defects
        # beside the sheet's real views, and it is never an
        # eye part, the face median, glasses or a phantom.
        if cand["parsed"]["base"] is None:
            report["problems"].append(
                _unknown_problem(cand["name"]))
        # A join under a known name is named beside the
        # unknown test (cycle 5287): "iris-l" combined_from
        # iris-l+iris-r judged as the left iris, a
        # kind-combined face supplied the face median, a
        # joined glasses layer judged as glasses and a
        # joined "back nose" as a phantom, all with
        # problems [].  The record that supplied the usable
        # plate decides, so an unusable joined plate is
        # named only for its plate and a skipped duplicate
        # join only as a duplicate.  A joined layer joins
        # no view and is never an eye part, the face median,
        # glasses or a phantom.
        joined = _joined_problem(cand["name"], cand["layer"])
        if joined:
            report["problems"].append(joined)
        if cand["parsed"]["base"] is None or joined:
            continue
        rgba = cand["rgba"]
        claimed = rgba[..., 3] > CLAIM_ALPHA
        entries.append({**cand, "claimed": claimed,
                        "stats": _stats(rgba, claimed)})

    views = {}
    for e in entries:
        views.setdefault(e["parsed"]["view"], []).append(e)

    for view, ventries in views.items():
        shape = ventries[0]["rgba"].shape[:2]
        by_key = {}
        for e in ventries:
            p = e["parsed"]
            if p["base"] in EYE_BASES + ("glasses", "face") \
                    and p["piece"] is None:
                key = (p["base"], p["side"])
                cur = by_key.get(key)
                if cur is None or e["stats"]["px"] > cur["stats"]["px"]:
                    by_key[key] = e
        face = by_key.get(("face", None))
        face_med = face["stats"]["median_rgb"] if face else None
        vrow = {"view": view, "defects": [], "eyes": {},
                "phantoms": [], "glasses": None, "files": {}}
        defects = vrow["defects"]

        if view == "back":
            for e in ventries:
                if e["parsed"]["base"] in PHANTOM_BASES \
                        and e["stats"]["px"] > 0:
                    vrow["phantoms"].append(
                        {"name": e["name"], "px": e["stats"]["px"]})
                    defects.append(
                        f"phantom {e['name']} ({e['stats']['px']}px) "
                        "on back view")
            report["views"].append(vrow)
            continue

        # Which sides should carry an eye: both for front/
        # single; for side, whichever side label exists (one
        # eye is correct there), both missing = named.
        if view == "side":
            present = [s for s in ("l", "r")
                       if any((b, s) in by_key for b in EYE_BASES)]
            sides = present or ["l"]
            if not present:
                defects.append("side view has no eye stack at all")
        else:
            sides = ["l", "r"]
        if face is None:
            defects.append(
                "no face layer in view -- eye stack floats "
                "(face recovery needed before wiring)")

        iris_px = {}
        for side in sides:
            eye = {"side": side, "parts": {}}
            vrow["eyes"][side] = eye
            for base in EYE_BASES:
                e = by_key.get((base, side))
                if e is None:
                    eye["parts"][base] = {"verdict": "missing"}
                    defects.append(f"{base}-{side} missing")
                    continue
                st = e["stats"]
                part = {"name": e["name"], "px": st["px"],
                        "bbox": st["bbox"],
                        "components": st["components"],
                        "median_rgb": st["median_rgb"],
                        "parent": e["layer"].get("parent"),
                        "verdict": "present"}
                eye["parts"][base] = part
                if st["px"] <= TINY_PX:
                    part["verdict"] = "tiny"
                    defects.append(
                        f"{e['name']} tiny ({st['px']}px)")
                parent = e["layer"].get("parent")
                # Parent references resolve through the
                # taxonomy (cycle 5254): "Face" recorded for
                # the emitted "face" is that parent, not a
                # dangling one proposing a rebuilt pocket.
                if parent and resolve_reference(
                        parent, {n: n for n in names})[0] is None:
                    part["dangling_parent"] = parent
                    part["proposed_parent"] = (
                        f"{view + ' ' if view else ''}eyewhite-{side} "
                        "(rebuilt pocket)" if base == "iris"
                        else f"{view + ' ' if view else ''}face")
                    defects.append(
                        f"{e['name']} parent {parent!r} not in "
                        f"manifest (dangling); propose "
                        f"{part['proposed_parent']}")
            _judge_eye(eye, side, by_key, face_med, defects)
            iris = by_key.get(("iris", side))
            iris_px[side] = iris["stats"]["px"] if iris else 0
            _rebuild_eye(eye, side, view, by_key, shape,
                         out_dir, defects)
        if len(sides) == 2 and all(iris_px[s] >= MIN_IRIS_DISC_PX
                                   for s in sides):
            ratio = max(iris_px.values()) / min(iris_px.values())
            if ratio > ASYM_RATIO:
                defects.append(
                    f"iris pair asymmetry {iris_px['l']} vs "
                    f"{iris_px['r']}px (ratio {ratio:.2f})")
                vrow["iris_asymmetry_ratio"] = round(ratio, 2)

        _judge_glasses(vrow, by_key, sides, shape, defects)
        _composite(vrow, view, ventries, by_key, out_dir)
        report["views"].append(vrow)

    if not report["views"]:
        # Named even beside other problems (cycle 5268): a
        # combined-only manifest names its unknown layer AND
        # the omission, so neither reads as the whole story.
        report["problems"].append(
            "no judgeable layers in manifest -- nothing to "
            "repair (omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def _judge_eye(eye, side, by_key, face_med, defects):
    white = by_key.get(("eyewhite", side))
    iris = by_key.get(("iris", side))
    lash = by_key.get(("eyelash", side))
    if white and white["stats"]["px"] > TINY_PX:
        med = white["stats"]["median_rgb"]
        part = eye["parts"]["eyewhite"]
        lum = 0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2]
        part["luminance"] = round(lum, 1)
        if face_med and _dist(med, face_med) <= SKIN_DIST:
            part["colour_verdict"] = "skin-coloured-non-white"
            part["dist_to_face_median"] = round(
                _dist(med, face_med), 1)
            defects.append(
                f"{white['name']} is skin-coloured "
                f"(median {med}, {part['dist_to_face_median']} "
                "from face median) -- non-white eyewhite")
        elif lum < DARK_LUM:
            part["colour_verdict"] = "dark-non-white"
            defects.append(
                f"{white['name']} dark (luminance {lum:.0f}) "
                "-- non-white eyewhite")
        else:
            part["colour_verdict"] = "white-plausible"
        if iris and iris["stats"]["px"] > white["stats"]["px"]:
            eye["iris_exceeds_pocket"] = True
            defects.append(
                f"{iris['name']} ({iris['stats']['px']}px) bigger "
                f"than {white['name']} ({white['stats']['px']}px)"
                " -- iris exceeds its pocket")
    if iris and iris["stats"]["px"] > TINY_PX:
        st = iris["stats"]
        bb = st["bbox"]
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        part = eye["parts"]["iris"]
        part["fill_ratio"] = round(st["px"] / (w * h), 3)
        part["aspect"] = round(w / h, 2) if h else None
        part["full_circle_named"] = bool(
            iris["parsed"]["full_circle"])
        if part["full_circle_named"] and (
                part["fill_ratio"] < 0.55 or part["fill_ratio"] > 0.92
                or not (0.7 <= part["aspect"] <= 1.43)):
            defects.append(
                f"{iris['name']} named full circle but fill "
                f"{part['fill_ratio']} aspect {part['aspect']} "
                "-- not disc-shaped")
        if st["px"] < MIN_IRIS_DISC_PX:
            part["verdict"] = "speck"
            defects.append(
                f"{iris['name']} speck ({st['px']}px) -- no "
                "circle evidence, disc rebuild refused")
    if lash and iris and lash["stats"]["px"] > TINY_PX \
            and iris["stats"]["px"] > TINY_PX:
        lb, ib = lash["stats"]["bbox"], iris["stats"]["bbox"]
        if lb[3] - lb[1] > 1.6 * (ib[3] - ib[1]):
            defects.append(
                f"{lash['name']} bbox height {lb[3] - lb[1]}px vs "
                f"iris {ib[3] - ib[1]}px -- lash spans far past "
                "the eye (suspect foreign mass)")
        if lash["stats"]["components"] > 3:
            defects.append(
                f"{lash['name']} {lash['stats']['components']} "
                "components -- fragmented lash")


def _rebuild_eye(eye, side, view, by_key, shape, out_dir, defects):
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    white = by_key.get(("eyewhite", side))
    iris = by_key.get(("iris", side))
    lash = by_key.get(("eyelash", side))
    prefix = f"{view} " if view else ""
    rebuild = {}
    eye["rebuild"] = rebuild

    footprint = np.zeros(shape, bool)
    for e in (white, iris, lash):
        if e is not None and e["rgba"].shape[:2] == shape:
            footprint |= e["claimed"]
    if footprint.sum() <= TINY_PX:
        rebuild["pocket"] = {"verdict": "refused-no-footprint"}
        return
    filled = ndimage.binary_fill_holes(footprint)
    pocket = filled.copy()
    for e in (iris, lash):
        if e is not None and e["rgba"].shape[:2] == shape:
            pocket &= ~e["claimed"]
    # Colour: stored white median only when it is evidence of
    # a white; skin-coloured/dark/missing means the colour is
    # assumed and must say so.
    colour, source = (245, 245, 248), "assumed-light-neutral"
    if white and white["stats"]["px"] > TINY_PX:
        verdict = eye["parts"]["eyewhite"].get("colour_verdict")
        if verdict == "white-plausible":
            colour = tuple(white["stats"]["median_rgb"])
            source = f"stored {white['name']} median"
    if int(pocket.sum()) == 0:
        # Iris+lash fill the whole footprint: there is no
        # white to rebuild from stored evidence (schoolgirl
        # both eyes, sheet front) -- name it, don't write an
        # empty "rebuilt" layer.
        rebuild["pocket"] = {
            "verdict": "pocket-empty-iris-fills-eye", "px": 0,
            "footprint_px": int(filled.sum()),
            "stored_white_px": white["stats"]["px"] if white else 0}
        defects.append(
            f"eye-{side} pocket empty: iris+lash fill the whole "
            f"{int(filled.sum())}px eye footprint, no eyewhite "
            "evidence to rebuild from")
    else:
        img = np.zeros(shape + (4,), np.uint8)
        img[pocket] = colour + (255,)
        fname = _safe(f"{prefix}eyewhite-{side}") \
            + "_rebuilt_pocket.png"
        Image.fromarray(img).save(
            os.path.join(out_dir, "rebuilt", fname))
        rebuild["pocket"] = {
            "verdict": "rebuilt-pocket", "file": fname,
            "px": int(pocket.sum()),
            "footprint_px": int(filled.sum()),
            "stored_white_px": white["stats"]["px"] if white else 0,
            "colour_rgb": list(colour), "colour_source": source,
            "provenance": {"redrawn": True,
                           "disclaimer": DISCLAIMER}}

    if iris is None or iris["stats"]["px"] < MIN_IRIS_DISC_PX:
        rebuild["iris_disc"] = {"verdict": "refused-speck-or-missing"}
        return
    st = iris["stats"]
    r = float(np.sqrt(st["px"] / np.pi))
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    disc = (xx - st["cx"]) ** 2 + (yy - st["cy"]) ** 2 <= r * r
    img = np.zeros(shape + (4,), np.uint8)
    img[disc] = tuple(st["median_rgb"]) + (255,)
    fname = _safe(f"{prefix}iris-{side}") + "_rebuilt_disc.png"
    Image.fromarray(img).save(os.path.join(out_dir, "rebuilt", fname))
    rebuild["iris_disc"] = {
        "verdict": "rebuilt-disc", "file": fname,
        "px": int(disc.sum()), "radius_px": round(r, 1),
        "stored_outside_disc_frac": round(
            float((iris["claimed"] & ~disc).sum()) / st["px"], 3),
        "disc_outside_stored_frac": round(
            float((disc & ~iris["claimed"]).sum())
            / max(int(disc.sum()), 1), 3),
        "provenance": {"redrawn": True, "disclaimer": DISCLAIMER}}


def _judge_glasses(vrow, by_key, sides, shape, defects):
    glasses = by_key.get(("glasses", None))
    if glasses is None or glasses["stats"]["px"] == 0:
        vrow["glasses"] = {"verdict": "absent"}
        return
    st = glasses["stats"]
    row = {"verdict": "present", "name": glasses["name"],
           "px": st["px"],
           "bbox": st["bbox"], "components": st["components"],
           "median_rgb": st["median_rgb"], "eyes_covered": []}
    vrow["glasses"] = row
    eye_bands = []
    for side in sides:
        iris = by_key.get(("iris", side))
        if iris is None or iris["stats"]["px"] == 0:
            continue
        bb = iris["stats"]["bbox"]
        # A speck iris gives no eye band to judge glasses
        # against (sheet front iris are 3/8px), but glasses
        # claiming most of a speck is still confusion.
        speck = iris["stats"]["px"] < MIN_IRIS_DISC_PX
        if not speck:
            eye_bands.append((bb[1], bb[3]))
        inside_bbox = int(glasses["claimed"][bb[1]:bb[3],
                                             bb[0]:bb[2]].sum())
        inside_iris = int((glasses["claimed"]
                           & iris["claimed"]).sum()) \
            if glasses["rgba"].shape[:2] == shape else 0
        row[f"px_in_iris_{side}_bbox"] = inside_bbox
        row[f"px_on_iris_{side}"] = inside_iris
        if inside_bbox > 0 and not speck:
            row["eyes_covered"].append(side)
        if inside_iris > 0.25 * iris["stats"]["px"]:
            defects.append(
                f"{glasses['name']} claims {inside_iris}px of "
                f"{iris['name']} ({iris['stats']['px']}px) -- "
                "glasses/eye-pocket confusion")
        if st["median_rgb"] and iris["stats"]["median_rgb"] \
                and _dist(st["median_rgb"],
                          iris["stats"]["median_rgb"]) <= 20:
            row["colour_matches_iris"] = side
    if len(sides) == 2 and len(row["eyes_covered"]) == 1:
        defects.append(
            f"{glasses['name']} covers only the "
            f"{row['eyes_covered'][0]} eye -- one-eye glasses")
    elif len(sides) == 2 and not eye_bands:
        # Speck irises: judge one-eye by glasses bbox vs the
        # iris-pair midpoint (sheet front glasses sit wholly
        # right of it).
        cents = [by_key[("iris", s)]["stats"]["cx"] for s in sides
                 if by_key.get(("iris", s))
                 and by_key[("iris", s)]["stats"]["px"] > 0]
        if len(cents) == 2:
            mid = sum(cents) / 2.0
            if st["bbox"][0] > mid or st["bbox"][2] < mid:
                side = "r" if st["bbox"][0] > mid else "l"
                row["eyes_covered"] = [side]
                defects.append(
                    f"{glasses['name']} lies wholly on the {side} "
                    "side of the iris-pair midpoint -- one-eye "
                    "glasses")
    if eye_bands:
        band_top = min(b[0] for b in eye_bands)
        band_bot = max(b[1] for b in eye_bands)
        row["eye_band_y"] = [band_top, band_bot]
        # Frames may sit above the eye; mass ending more than
        # half an eye-band below it is not frames (schoolgirl
        # glasses end 21px below a 35px band).
        if st["bbox"][3] > band_bot + 0.5 * (band_bot - band_top):
            defects.append(
                f"{glasses['name']} spans y{st['bbox'][1]}-"
                f"{st['bbox'][3]} vs eye band y{band_top}-"
                f"{band_bot} -- glasses mass far below the eyes")
        # Bridge/temples legitimately leave the iris bboxes;
        # >70% of the mass outside both is not glasses
        # (schoolgirl: 914 of 966px outside).
        inside = sum(row.get(f"px_in_iris_{s}_bbox", 0)
                     for s in sides)
        row["frac_outside_iris_bboxes"] = round(
            1.0 - inside / max(st["px"], 1), 3)
        if row["frac_outside_iris_bboxes"] > 0.7:
            defects.append(
                f"{glasses['name']} {st['px'] - inside} of "
                f"{st['px']}px outside both iris bboxes -- "
                "most of the layer is not over the eyes")
    if st["components"] > 4:
        defects.append(
            f"{glasses['name']} {st['components']} components "
            "-- fragmented glasses")


def _composite(vrow, view, ventries, by_key, out_dir):
    import numpy as np
    from PIL import Image

    shape = ventries[0]["rgba"].shape[:2]
    boxes = [e["stats"]["bbox"] for e in ventries
             if e["parsed"]["base"] in EYE_BASES + ("glasses",)
             and e["stats"]["bbox"]]
    if not boxes:
        return
    x0 = max(0, min(b[0] for b in boxes) - 6)
    y0 = max(0, min(b[1] for b in boxes) - 6)
    x1 = min(shape[1], max(b[2] for b in boxes) + 6)
    y1 = min(shape[0], max(b[3] for b in boxes) + 6)
    canvas = np.zeros(shape + (4,), np.uint8)
    canvas[..., :3] = 24
    canvas[..., 3] = 255
    face = by_key.get(("face", None))
    if face is not None and face["rgba"].shape[:2] == shape:
        canvas[face["claimed"]] = (110, 110, 110, 255)
    tints = {"eyewhite": (80, 160, 255, 255),
             "iris": (235, 50, 40, 255),
             "eyelash": (240, 210, 0, 255),
             "eyebrow": (60, 200, 90, 255),
             "glasses": (230, 60, 220, 255)}
    for base in ("eyewhite", "iris", "eyelash", "eyebrow",
                 "glasses"):
        for e in ventries:
            if e["parsed"]["base"] == base \
                    and e["rgba"].shape[:2] == shape:
                canvas[e["claimed"]] = tints[base]
    crop = canvas[y0:y1, x0:x1]
    scale = max(1, 480 // max(crop.shape[1], 1))
    img = Image.fromarray(crop).resize(
        (crop.shape[1] * scale, crop.shape[0] * scale),
        Image.NEAREST)
    fname = f"{view or 'single'}_eye_stack_composite.png"
    img.save(os.path.join(out_dir, fname))
    vrow["files"]["composite"] = fname
    vrow["composite_crop"] = [x0, y0, x1, y1]
    vrow["composite_scale"] = scale


def format_report(report):
    lines = [f"eye-stack prototype: {report['dir']}",
             f"  {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    if report["excluded"]["inpainted"]:
        lines.append(f"  excluded: {report['excluded']['inpainted']} "
                     "_inpainted layer(s)")
    for vrow in report["views"]:
        lines.append(f"  view {vrow['view'] or 'single'}: "
                     f"{len(vrow['defects'])} defect(s)")
        for d in vrow["defects"]:
            lines.append(f"    DEFECT: {d}")
        for side, eye in vrow["eyes"].items():
            rb = eye.get("rebuild", {})
            for kind in ("pocket", "iris_disc"):
                r = rb.get(kind)
                if r:
                    lines.append(
                        f"    eye-{side} {kind}: {r['verdict']}"
                        + (f" {r['px']}px colour {r['colour_source']}"
                           if kind == "pocket"
                           and r["verdict"] == "rebuilt-pocket"
                           else "")
                        + (f" r={r['radius_px']} stored-outside "
                           f"{r['stored_outside_disc_frac']} "
                           f"disc-outside "
                           f"{r['disc_outside_stored_frac']}"
                           if kind == "iris_disc"
                           and r["verdict"] == "rebuilt-disc"
                           else ""))
        g = vrow.get("glasses")
        if g and g["verdict"] != "absent":
            lines.append(
                f"    glasses: {g['px']}px {g['components']} comps "
                f"bbox {g['bbox']} eyes covered "
                f"{g['eyes_covered']}")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; split applies "
                 "pocket/disc rebuilds only behind "
                 "--clean-eyes, missing/tiny eyewhite and "
                 "already-disc irises withheld)")
    return "\n".join(lines)


# Disc-apply fit lines (cycle 5307): a crescent iris missing
# a bite has stored-outside ~0 and disc-outside = bite share;
# beyond these the disc is invention, not completion.
DISC_MAX_STORED_OUTSIDE = 0.35
DISC_MAX_DISC_OUTSIDE = 0.5


def apply_eye_stack(result_dir, evidence_dir=None):
    """Apply the eye-stack rebuilds to the written layers.

    Loop cycle 5307 (research queue item 2, sixth Batch B
    wiring step): judge the written layers of ``result_dir``
    and, only when the judge names no problems, per eye --
    union the rebuilt eyewhite pocket into the existing
    eyewhite layer (added px in the pocket colour; a
    skin-coloured/dark eyewhite repainted whole in that
    colour, counted, since its stored px are the defect),
    and union the rebuilt iris disc into the existing iris
    (added px in the iris median, stored art kept) only
    when the stored iris is not already disc-shaped by the
    judge's own fill/aspect band and the disc fit is close.
    Withheld and counted: missing/tiny eyewhite (no layer
    record created), empty/refused pocket, speck/missing
    iris, already-disc iris, poor disc fit, back-view
    phantoms.  Duplicate judged target names or a target
    without exactly one manifest record refuse the whole
    apply.  Returns a summary dict; ``applied`` False means
    no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "changed": [],
               "pockets_applied": [], "discs_applied": [],
               "added_px": 0, "pocket_added_px": 0,
               "disc_added_px": 0, "repainted_px": 0,
               "withheld_px": 0, "withheld": {},
               "defects": [], "problems": [],
               "disclaimer": DISCLAIMER}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; eye stack not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_eyestack_")
    try:
        report = repair_eye_stack(result_dir, judge_dir)
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary
        for vrow in report["views"]:
            summary["defects"].extend(
                f"{vrow['view'] or 'single'}: {d}"
                for d in vrow["defects"])

        def _withhold(name, px, reason):
            summary["withheld_px"] += px
            agg = summary["withheld"].setdefault(
                name, {"px": 0, "reasons": {}})
            agg["px"] += px
            agg["reasons"][reason] = \
                agg["reasons"].get(reason, 0) + px

        # Decide every eye first; nothing is written until
        # every target record is proven exactly-one.
        plans = []   # (target name, judge file, repaint?)
        for vrow in report["views"]:
            view = vrow["view"]
            prefix = f"{view} " if view else ""
            if view == "back":
                for phantom in vrow["phantoms"]:
                    _withhold(phantom["name"], phantom["px"],
                              "back-view-phantom-not-rebuilt")
                continue
            for side, eye in vrow["eyes"].items():
                rebuild = eye.get("rebuild", {})
                white = eye["parts"].get("eyewhite", {})
                pocket = rebuild.get("pocket", {})
                white_name = white.get(
                    "name", f"{prefix}eyewhite-{side}")
                if pocket.get("verdict") == "rebuilt-pocket":
                    if white.get("verdict") == "missing":
                        _withhold(
                            white_name, pocket["px"],
                            "eyewhite-missing-not-created")
                    elif white.get("px", 0) <= TINY_PX:
                        _withhold(
                            white_name, pocket["px"],
                            "eyewhite-tiny-not-rebuilt")
                    else:
                        repaint = white.get(
                            "colour_verdict") in (
                            "skin-coloured-non-white",
                            "dark-non-white")
                        plans.append((white_name,
                                      pocket["file"], repaint,
                                      "pocket"))
                elif pocket.get("verdict") == \
                        "pocket-empty-iris-fills-eye":
                    _withhold(white_name,
                              pocket.get("footprint_px", 0),
                              "pocket-empty-iris-fills-eye")
                else:
                    _withhold(white_name, 0,
                              "pocket-refused-no-footprint")
                iris = eye["parts"].get("iris", {})
                disc = rebuild.get("iris_disc", {})
                iris_name = iris.get(
                    "name", f"{prefix}iris-{side}")
                if disc.get("verdict") == "rebuilt-disc":
                    fill = iris.get("fill_ratio")
                    aspect = iris.get("aspect")
                    disc_shaped = fill is not None \
                        and 0.55 <= fill <= 0.92 \
                        and aspect is not None \
                        and 0.7 <= aspect <= 1.43
                    if disc_shaped:
                        _withhold(iris_name, iris.get("px", 0),
                                  "iris-already-disc-shaped")
                    elif disc["stored_outside_disc_frac"] \
                            > DISC_MAX_STORED_OUTSIDE \
                            or disc["disc_outside_stored_frac"] \
                            > DISC_MAX_DISC_OUTSIDE:
                        _withhold(iris_name, iris.get("px", 0),
                                  "disc-fit-poor")
                    else:
                        plans.append((iris_name, disc["file"],
                                      False, "disc"))
                else:
                    _withhold(iris_name, iris.get("px", 0) or 0,
                              "iris-speck-or-missing")
        targets = [name for name, _f, _r, _k in plans]
        dupes = sorted({n for n in targets
                        if targets.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged eye target name(s) "
                + ", ".join(dupes)
                + "; eye stack not applied (a name-only "
                "mapping could rebuild the wrong layer)")
            return summary
        missing = [n for n in targets
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "eye target layer(s) without exactly one "
                "manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; eye stack not applied")
            return summary

        plates = {}
        for name, fname, repaint, kind in plans:
            if name not in plates:
                plates[name] = np.array(Image.open(os.path.join(
                    result_dir,
                    records[name][0]["file"])).convert("RGBA"))
            plate = plates[name]
            rebuilt = np.array(Image.open(os.path.join(
                judge_dir, "rebuilt", fname)).convert("RGBA"))
            if rebuilt.shape != plate.shape:
                summary["problems"].append(
                    f"{name}: rebuilt {fname} shape "
                    f"{rebuilt.shape} != layer shape "
                    f"{plate.shape}; eye stack not applied")
                return summary
            claimed = plate[..., 3] > CLAIM_ALPHA
            rebuilt_claimed = rebuilt[..., 3] > CLAIM_ALPHA
            added = rebuilt_claimed & ~claimed
            if repaint:
                summary["repainted_px"] += int(claimed.sum())
                # Repaint stored px in the pocket colour
                # (the rebuilt file's colour), alpha kept
                # solid: the stored colour is the defect.
                colour = rebuilt[rebuilt_claimed][0]
                plate[claimed] = colour
            plate[added] = rebuilt[added]
            summary["added_px"] += int(added.sum())
            if kind == "pocket":
                summary["pocket_added_px"] += int(added.sum())
                summary["pockets_applied"].append(name)
            else:
                summary["disc_added_px"] += int(added.sum())
                summary["discs_applied"].append(name)
            if (added.any() or repaint) \
                    and name not in summary["changed"]:
                summary["changed"].append(name)
        summary["changed"].sort()
        summary["pockets_applied"].sort()
        summary["discs_applied"].sort()
        summary["emptied"] = sorted(
            name for name in summary["changed"]
            if not (plates[name][..., 3] > CLAIM_ALPHA).any())
        for name in summary["changed"]:
            Image.fromarray(plates[name]).save(os.path.join(
                result_dir, records[name][0]["file"]))
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301 / face-plate 5306).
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
