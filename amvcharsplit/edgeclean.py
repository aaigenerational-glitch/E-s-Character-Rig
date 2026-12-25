"""Edge cleanup prototype (audit B11).

Stored cutout layers carry the usual matting defects: white /
background fringe on semi-transparent edge px, RGB garbage under
transparent px (shows up the moment anything premultiplies or
resamples), single-px staircase protrusions and notches, and
pinholes inside a piece.  The trap is the opposite defect:
intentional gaps between strands and limbs look exactly like
holes to a naive fill, and line art at the silhouette looks
exactly like fringe to a naive decontaminator.  Erasing either
destroys the piece while "cleaning" it.

This prototype judges and proposes cleanup on a COPY of stored
layers (result folder never modified by the judge; split
applies cleaned-proposal layers behind --clean-edge, cycle
5309, with an added-px overlap guard):

- Per layer: claimed px (alpha > 12, the QA line),
  transparent-RGB contamination (alpha <= 12 with nonzero RGB),
  semi-transparent share (12 < alpha < 200), fringe-suspect
  edge px (claimed px touching unclaimed territory, colour far
  from the layer's interior median and not line-dark -- line
  art at the silhouette is legitimate and never counted or
  recoloured), fringe closer to white than to the interior
  (background-bleed evidence, named as a white-background
  assumption), isolated protrusions (claimed px with <= 1
  claimed 4-neighbour, line-dark exempt), single-px notches
  (unclaimed px with >= 3 claimed 4-neighbours), and enclosed
  holes (unclaimed components not reaching the canvas border).
- Holes are classified, never blanket-filled: a hole occupied
  by another layer's claimed px, elongated (bbox aspect >= 4
  and long side >= 20px -- the strand/limb gap shape), or
  large (> 0.5% of claimed) is an intentional-gap suspect and
  is kept; only small, compact, empty holes are fill
  candidates.  Every hole is listed with its verdict reason.
- Cleanup proposal per layer, marked redrawn where it invents
  colour: transparent RGB cleared to zero; semi-transparent
  edge px and white-closer fringe recoloured to the nearest
  interior (non-edge claimed) colour, alpha kept (matting,
  not silhouette change).  Opaque fringe that is NOT closer
  to white is reported suspect-unproven and never recoloured:
  on a multi-colour giant (stored back hair holding dress)
  the interior median condemns legitimate colours, and
  recolouring them would erase real art.  Isolated non-line
  protrusions removed; single-px notches and fill-candidate
  holes filled with the nearest claimed colour.  Honesty
  gate: removing > 2% of claimed px as protrusions means a
  fragmented/thin piece (lash, glasses), not an edge problem
  -- protrusion removal is then refused and named, while the
  safe matting (transparent-RGB, recolour) still proposes.
  Accounting is
  asserted: claimed = kept + removed, added = notch + hole
  fills, and interior px are byte-identical.
- A layer with no defects is verdict clean and gets no
  cleaned PNG; the judge must not be always-fail.

Outputs under ``out_dir``: ``cleaned/`` proposal PNGs,
per-layer stored|cleaned bbox crops composited on a
checkerboard (fringe and alpha defects are invisible on
white), and ``report.json``.

``python -m amvcharsplit edge-clean <result_dir>
[--out DIR] [--json]`` (default out:
``<result_dir>_edge_clean/`` beside the result folder).

Unusable inputs are named problems, never judged (loop cycle
5206, mirroring cel-complete 5205): a list manifest, string
layers/layer and an int layer name crashed the prototype
with AttributeError, a nameless layer crashed on its name,
an alpha-less flattened face converted to a full-canvas
opaque slab and read clean (and as a hole occupant kept a
pinhole as an intentional gap), a thumbnail was judged
clean in its own coordinates, the recorded canvas was
ignored, two layers named "face" overwrote each other so
the duplicate was judged twice and the original lost, two
cleaned copies sharing a basename overwrote each other,
and an unreadable manifest wrote no report.json.  Plates
must be regular files, decodable, canvas-sized (or the
view's modal plate size when the canvas record is
unusable, itself a named problem) and carrying alpha;
excluded plates are neither judged nor hole occupants,
duplicate names keep the first usable plate, cleaned PNGs
are disambiguated, the healthy layers still judge, and
report.json is written even when nothing judges.

Scene plates resolve through the taxonomy (loop cycle
5243): ``background``/``prop`` in any emitted spelling
(view-prefixed, piece, capitalised) are skipped-scene and
never hole occupants -- the full-canvas background plate
otherwise occupies every hole and no pinhole on a scene
output is ever a fill candidate, and ``prop`` was judged
as a character piece.  Lookalike names merely containing
"background"/"scene" are unknown layers (below).

An unknown layer (a user-combined "front hair combined",
a bare "hair", a lookalike) is a named problem, never
judged as a section of its own (loop cycle 5272,
mirroring debris 5271 / pair-complete 5270): both stored
sheet combine proofs judged their combined layer a
cleaned proposal with problems [], its claimed px kept
enclosed holes in real layers as intentional gaps, an
unknown ``_inpainted`` twin judged beside a bare "hair"
as two clean sections, and a combined-only manifest read
clean -- a clean pass for a joined piece.  An unusable
unknown plate is named only for its plate, a duplicate
unknown is named once; with no judgeable layer left the
omission is named beside the unknown.

A join recorded under a known name (``face`` combined_from
face+neck, or kind ``combined``, loop cycle 5289, mirror of
strict QA gate 10 / foreign-carve + pair-complete 5288) is
named too and excluded from every role -- judged layer and
hole occupant alike; it proposed a cleaned copy and kept a
hair pinhole as an intentional gap with problems [].  A
single-constituent combine is a rename and stays clean; a
joined-only layer names the omission beside it.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .neckclean import _canvas_size
from .taxonomy import parse_layer_name

CLAIM_ALPHA = 12
SEMI_ALPHA = 200
FRINGE_DIST = 70.0
LINE_LUM = 60.0
MAX_REMOVE_SHARE = 0.02
HOLE_LARGE_SHARE = 0.005
HOLE_ELONG_ASPECT = 4.0
HOLE_ELONG_LEN = 20
# Scene plates (taxonomy kind "scene") are neither judged as
# character pieces nor hole occupants (loop cycle 5243): the
# old substring skip ("scene", "background") never matched
# "prop" -- stored out_scene's 41,848px prop was judged and
# proposed a cleaned copy -- while a lookalike name containing
# "background"/"scene" was skipped unjudged; and scene claimed
# px still counted as hole occupants, so the full-canvas
# background plate (199,875px on out_scene_nm) made every
# enclosed hole "occupied by other layer" and no pinhole on
# any scene output could ever be a fill candidate.
SCENE_BASES = ("background", "prop")


def _is_scene(name):
    return parse_layer_name(name)["base"] in SCENE_BASES


def _is_unknown(name):
    return parse_layer_name(name)["base"] is None


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not judged, is never a "
            "hole occupant, and its pixels are unaccounted "
            "in this report")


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
            "a hole occupant, and its pixels are "
            "unaccounted in this report")


def _lum(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])


def _neighbours4(mask):
    m = mask.astype(np.int32)
    n = np.zeros_like(m)
    n[1:, :] += m[:-1, :]
    n[:-1, :] += m[1:, :]
    n[:, 1:] += m[:, :-1]
    n[:, :-1] += m[:, 1:]
    return n


def _nearest_colour(rgb, source_mask, target_mask):
    """Colour of nearest source px for each target px."""
    _, idx = ndimage.distance_transform_edt(
        ~source_mask, return_indices=True)
    ys, xs = np.nonzero(target_mask)
    return rgb[idx[0][ys, xs], idx[1][ys, xs]]


def judge_layer(name, arr, other_claimed):
    """Judge one RGBA layer; return (report, cleaned|None)."""
    rgb = arr[:, :, :3].astype(np.float64)
    alpha = arr[:, :, 3]
    claimed = alpha > CLAIM_ALPHA
    n_claimed = int(claimed.sum())
    rep = {"name": name, "claimed_px": n_claimed, "defects": [],
           "holes": []}
    if n_claimed == 0:
        rep["verdict"] = "empty"
        rep["defects"].append("empty layer (0 claimed px)")
        return rep, None

    transparent_rgb = (~claimed) & (arr[:, :, :3].max(axis=2) > 0)
    rep["transparent_rgb_px"] = int(transparent_rgb.sum())
    semi = claimed & (alpha < SEMI_ALPHA)
    rep["semi_transparent_px"] = int(semi.sum())
    rep["semi_transparent_share"] = round(
        float(semi.sum()) / n_claimed, 4)

    neigh = _neighbours4(claimed)
    edge = claimed & (neigh < 4)
    interior = claimed & (neigh == 4)
    rep["edge_px"] = int(edge.sum())
    line_dark = _lum(rgb) <= LINE_LUM
    fringe = np.zeros_like(claimed)
    fringe_white = np.zeros_like(claimed)
    rep["interior_median"] = None
    if interior.any():
        median = np.median(rgb[interior], axis=0)
        rep["interior_median"] = [round(float(v), 1) for v in median]
        dist_interior = np.sqrt(((rgb - median) ** 2).sum(axis=2))
        dist_white = np.sqrt(((rgb - 255.0) ** 2).sum(axis=2))
        fringe = edge & ~line_dark & (dist_interior > FRINGE_DIST)
        fringe_white = fringe & (dist_white < dist_interior)
        rep["fringe_white_closer_px"] = int(fringe_white.sum())
    rep["fringe_suspect_px"] = int(fringe.sum())

    protrusions = claimed & (neigh <= 1) & ~line_dark
    rep["protrusion_px"] = int(protrusions.sum())
    rep["line_protrusion_kept_px"] = int(
        (claimed & (neigh <= 1) & line_dark).sum())
    notches = (~claimed) & (neigh >= 3)
    rep["notch_px"] = int(notches.sum())

    # Enclosed holes: unclaimed components off the canvas border.
    lab, n_lab = ndimage.label(~claimed)
    border = set(np.unique(np.concatenate(
        [lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
    fill_holes = np.zeros_like(claimed)
    for i in range(1, n_lab + 1):
        if i in border:
            continue
        hole = lab == i
        size = int(hole.sum())
        ys, xs = np.nonzero(hole)
        h = int(ys.max() - ys.min() + 1)
        w = int(xs.max() - xs.min() + 1)
        occupied = int((hole & other_claimed).sum())
        aspect = max(h, w) / max(1, min(h, w))
        if occupied > 0:
            verdict = "intentional-gap-occupied-by-other-layer"
        elif aspect >= HOLE_ELONG_ASPECT and max(h, w) >= HOLE_ELONG_LEN:
            verdict = "intentional-gap-elongated"
        elif size > HOLE_LARGE_SHARE * n_claimed:
            verdict = "intentional-gap-large"
        else:
            verdict = "fill-candidate"
            fill_holes |= hole
        rep["holes"].append({
            "px": size, "bbox": [int(xs.min()), int(ys.min()),
                                 int(xs.max()) + 1, int(ys.max()) + 1],
            "occupied_by_other_px": occupied, "verdict": verdict})
    rep["holes"].sort(key=lambda d: -d["px"])
    rep["fill_hole_px"] = int(fill_holes.sum())
    rep["intentional_gap_px"] = int(sum(
        d["px"] for d in rep["holes"]
        if d["verdict"] != "fill-candidate"))

    if rep["transparent_rgb_px"]:
        rep["defects"].append(
            f"transparent-RGB contamination "
            f"{rep['transparent_rgb_px']}px")
    if rep["fringe_suspect_px"]:
        rep["defects"].append(
            f"fringe-suspect edge {rep['fringe_suspect_px']}px "
            f"({rep.get('fringe_white_closer_px', 0)} closer to "
            f"white than interior)")
    if rep["semi_transparent_share"] > 0.05:
        rep["defects"].append(
            f"semi-transparent {rep['semi_transparent_share']:.1%} "
            f"of claimed")
    if rep["protrusion_px"] or rep["notch_px"]:
        rep["defects"].append(
            f"jagged edge: {rep['protrusion_px']} protrusions, "
            f"{rep['notch_px']} notches")
    if rep["fill_hole_px"]:
        rep["defects"].append(
            f"fillable pinholes {rep['fill_hole_px']}px")

    if not rep["defects"]:
        rep["verdict"] = "clean"
        return rep, None
    remove_protrusions = protrusions
    if rep["protrusion_px"] > MAX_REMOVE_SHARE * n_claimed:
        remove_protrusions = np.zeros_like(claimed)
        rep["defects"].append(
            f"protrusion removal refused: {rep['protrusion_px']}px "
            f"(> {MAX_REMOVE_SHARE:.0%} of claimed) is a "
            f"fragmented/thin piece, not an edge problem; "
            f"safe matting still proposed")

    cleaned = arr.copy()
    # Transparent RGB cleared.
    cleaned[~claimed] = 0
    # Fringe / semi-transparent edge recoloured from interior.
    recolour = (fringe_white | (semi & edge)) & ~line_dark
    source = interior if interior.any() else claimed & ~recolour
    n_recoloured = 0
    if recolour.any() and source.any():
        cols = _nearest_colour(rgb, source, recolour)
        ys, xs = np.nonzero(recolour)
        cleaned[ys, xs, :3] = np.clip(np.round(cols), 0, 255)
        n_recoloured = int(recolour.sum())
    # Protrusions removed; notches + pinholes filled.
    cleaned[remove_protrusions] = 0
    added = notches | fill_holes
    if added.any():
        cols = _nearest_colour(rgb, claimed, added)
        ys, xs = np.nonzero(added)
        cleaned[ys, xs, :3] = np.clip(np.round(cols), 0, 255)
        cleaned[ys, xs, 3] = 255
    kept = claimed & ~remove_protrusions
    assert int(kept.sum()) + int(remove_protrusions.sum()) == n_claimed
    assert (cleaned[interior & ~recolour]
            == arr[interior & ~recolour]).all()
    rep["proposal"] = {
        "recoloured_px": n_recoloured,
        "removed_protrusion_px": int(remove_protrusions.sum()),
        "added_notch_px": int(notches.sum()),
        "added_hole_px": int(fill_holes.sum()),
        "transparent_rgb_cleared_px": rep["transparent_rgb_px"],
        "note": "redrawn proposal: fringe colour is nearest "
                "interior colour, not recovered art; line-dark "
                "edge px and intentional gaps untouched"}
    rep["verdict"] = "cleaned-proposal"
    return rep, cleaned


def _checker(w, h, cell=8):
    yy, xx = np.mgrid[0:h, 0:w]
    board = ((xx // cell + yy // cell) % 2).astype(np.uint8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[board == 0] = (200, 200, 200)
    img[board == 1] = (120, 120, 120)
    return img


def _composite(arr):
    rgb = arr[:, :, :3].astype(np.float64)
    a = arr[:, :, 3:4].astype(np.float64) / 255.0
    board = _checker(arr.shape[1], arr.shape[0]).astype(np.float64)
    return np.clip(rgb * a + board * (1 - a), 0, 255).astype(np.uint8)


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _report(result_dir, problems, reports):
    return {
        "result_dir": os.path.abspath(result_dir),
        "prototype": "B11 edge cleanup; judge input untouched "
                     "(split applies proposals behind "
                     "--clean-edge); cleaned PNGs are "
                     "redrawn proposals, not recovered art",
        "problems": problems,
        "layers": reports,
        "summary": {
            "layers_judged": len(reports),
            "clean": sum(1 for r in reports
                         if r["verdict"] == "clean"),
            "cleaned_proposals": sum(
                1 for r in reports
                if r["verdict"] == "cleaned-proposal"),
            "protrusion_removal_refused": sum(
                1 for r in reports
                if any("protrusion removal refused" in d
                       for d in r["defects"])),
            "transparent_rgb_px": sum(
                r.get("transparent_rgb_px", 0) for r in reports),
            "fringe_suspect_px": sum(
                r.get("fringe_suspect_px", 0) for r in reports),
            "intentional_gap_px_kept": sum(
                r.get("intentional_gap_px", 0) for r in reports),
            "fill_hole_px": sum(
                r.get("fill_hole_px", 0) for r in reports),
        },
    }


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)


def clean_edges(result_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "cleaned"), exist_ok=True)
    problems = []
    manifest, problem = _load_manifest(result_dir)
    if problem:
        problems.append(problem)
        report = _report(result_dir, problems, [])
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        problems.append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing judged -- "
            "re-split, or restore the original manifest")
        report = _report(result_dir, problems, [])
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        problems.append(
            "manifest.json layers is not a list of layer objects; "
            "nothing judged -- re-split, or restore the "
            "original manifest")
        report = _report(result_dir, problems, [])
        _write_report(report, out_dir)
        return report
    canvas = _canvas_size(manifest)
    if canvas is None and layers:
        problems.append(
            "manifest.json canvas is missing or unusable; plate "
            "size is judged against each view's most common "
            "plate size instead of the recorded canvas")

    # Shape-validate and inspect plates before judging any of
    # them (cycle 5206, mirror of cel-complete 5205): a list
    # manifest, string layers/layer and an int layer name
    # crashed clean_edges with AttributeError, a nameless
    # layer crashed on layer["name"], an alpha-less flattened
    # face converted to a full-canvas opaque slab and read
    # clean (and as another layer's hole occupant it kept a
    # pinhole as an intentional gap), a thumbnail was judged
    # clean in its own coordinates, the recorded canvas was
    # ignored, two layers named "face" overwrote each other
    # so the duplicate was judged twice and the original
    # lost, two cleaned copies sharing a basename overwrote
    # each other, and an unreadable manifest wrote no
    # report.json.  Unusable plates are named and are
    # neither judged nor hole occupants; healthy layers
    # still judge.
    candidates = []       # usable plates, before the size check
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
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            problems.append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not judged")
            continue
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            problems.append(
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
            problems.append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            problems.append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- skipped, not "
                "judged, not a hole occupant")
            continue
        candidates.append({
            "name": name, "layer": layer, "file": fname,
            "rgba": rgba, "size": size,
            "view": parse_layer_name(name)["view"]})

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones judged against it (cycle 5206).
    # A duplicate name keeps the first usable plate: two
    # "face" layers judged the duplicate twice and lost the
    # original (cycle 5206).
    expected_by_view = {}
    for cand in candidates:
        view = cand["view"]
        if view in expected_by_view:
            continue
        if canvas is not None:
            expected_by_view[view] = canvas
        else:
            counts = {}
            for other in candidates:
                if other["view"] == view:
                    counts[other["size"]] = \
                        counts.get(other["size"], 0) + 1
            expected_by_view[view] = max(
                counts, key=lambda s: (counts[s], s[0] * s[1]))
    entries = {}
    for cand in candidates:
        expected = expected_by_view[cand["view"]]
        if cand["size"] != expected:
            problems.append(
                f"{cand['name']}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'view plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "judged in thumbnail coordinates, not a hole "
                "occupant")
            continue
        if cand["name"] in entries:
            problems.append(
                f"{cand['name']}: duplicate layer name; keeping "
                "the first usable plate, this one skipped so it "
                "cannot replace the original layer")
            continue
        entries[cand["name"]] = cand
    arrays = {n: c["rgba"] for n, c in entries.items()}
    claimed_by = {n: a[:, :, 3] > CLAIM_ALPHA
                  for n, a in arrays.items()}

    # Cleaned PNGs are disambiguated: two donors sharing a
    # basename (layers/a/x.png, layers/b/x.png) silently
    # overwrote each other's cleaned copy (cycle 5206).
    used_cleaned = set()

    def _cleaned_name(fname):
        base = os.path.basename(fname) or "layer.png"
        stem, ext = os.path.splitext(base)
        candidate, n = base, 2
        while candidate in used_cleaned:
            candidate = f"{stem}_{n}{ext}"
            n += 1
        used_cleaned.add(candidate)
        return candidate

    # A join under a known name is named beside the unknown
    # test (cycle 5289): "face" combined_from face+neck
    # proposed a cleaned copy and occupied the hair pinhole
    # as an intentional gap, and a kind-combined "topwear"
    # judged clean, all with problems [].  Keyed to the
    # record that supplied the usable plate (entries keep
    # the first of a duplicate name), so an unusable joined
    # plate is named only for its plate above and a skipped
    # duplicate join only as a duplicate.  A joined layer
    # is never judged and never a hole occupant below.
    joined_by_name = {n: _joined_problem(n, c["layer"])
                      for n, c in entries.items()}
    reports, crops = [], []
    for name, cand in entries.items():
        if _is_scene(name):
            reports.append({"name": name, "verdict": "skipped-scene",
                            "defects": []})
            continue
        # An unknown layer is named, never judged (cycle
        # 5272, mirroring debris 5271): entries hold only
        # usable plates and keep the first of a duplicate
        # name, so an unusable unknown plate is named for
        # its plate above and not twice, and a duplicate
        # unknown is named once.  It is also never a hole
        # occupant below: a joined piece's claimed px kept
        # enclosed holes in real layers as intentional
        # gaps, so no pinhole it covered was ever a fill
        # candidate.
        if _is_unknown(name):
            problems.append(_unknown_problem(name))
        if joined_by_name[name]:
            problems.append(joined_by_name[name])
        if _is_unknown(name) or joined_by_name[name]:
            continue
        other = np.zeros_like(claimed_by[name])
        for n, m in claimed_by.items():
            if n != name and not _is_scene(n) \
                    and not _is_unknown(n) \
                    and not joined_by_name[n] \
                    and m.shape == other.shape:
                other |= m
        rep, cleaned = judge_layer(name, arrays[name], other)
        reports.append(rep)
        if cleaned is not None:
            fname = _cleaned_name(cand["file"])
            Image.fromarray(cleaned).save(
                os.path.join(out_dir, "cleaned", fname))
            rep["cleaned_file"] = f"cleaned/{fname}"
            claimed = claimed_by[name] | (cleaned[:, :, 3]
                                           > CLAIM_ALPHA)
            ys, xs = np.nonzero(claimed)
            if len(ys):
                y0, y1 = max(0, ys.min() - 4), ys.max() + 5
                x0, x1 = max(0, xs.min() - 4), xs.max() + 5
                crops.append((name, _composite(
                    arrays[name][y0:y1, x0:x1]),
                    _composite(cleaned[y0:y1, x0:x1])))

    if crops:
        cell_w = max(max(a.shape[1], b.shape[1]) for _, a, b in crops)
        cell_w = min(cell_w, 320)
        rows = []
        for name, before, after in crops:
            pair = []
            for img in (before, after):
                im = Image.fromarray(img)
                if im.width > cell_w:
                    im = im.resize(
                        (cell_w, max(1, im.height * cell_w
                                     // im.width)),
                        Image.NEAREST)
                pair.append(im)
            h = max(p.height for p in pair) + 16
            row = Image.new("RGB", (cell_w * 2 + 8, h), (30, 30, 30))
            row.paste(pair[0], (0, 16))
            row.paste(pair[1], (cell_w + 8, 16))
            ImageDraw.Draw(row).text(
                (2, 2), f"{name} stored | cleaned (checkerboard)",
                fill=(255, 255, 0))
            rows.append(row)
        sheet = Image.new(
            "RGB", (rows[0].width, sum(r.height for r in rows)),
            (30, 30, 30))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height
        sheet.save(os.path.join(out_dir, "edge_crops.png"))

    if not any(r["verdict"] != "skipped-scene" for r in reports):
        # Named even beside other problems (cycle 5272): a
        # combined-only manifest names its unknown layer AND
        # the omission, so neither reads as the whole story
        # and an empty/scene-only manifest is no clean pass.
        problems.append(
            "no judgeable layers in manifest -- nothing "
            "edge-judged (omission, not a clean pass)")
    report = _report(result_dir, problems, reports)
    _write_report(report, out_dir)
    return report


def format_report(report):
    lines = [f"B11 edge cleanup: {report['result_dir']}",
             report["prototype"]]
    for p in report["problems"]:
        lines.append(f"PROBLEM {p}")
    for r in report["layers"]:
        if r["verdict"] in ("clean", "skipped-scene"):
            lines.append(f"{r['name']}: {r['verdict']}")
            continue
        lines.append(f"{r['name']}: {r['verdict']} "
                     f"claimed={r.get('claimed_px', 0)}")
        for d in r["defects"]:
            lines.append(f"  - {d}")
        for hole in r.get("holes", [])[:5]:
            lines.append(f"  hole {hole['px']}px "
                         f"{hole['verdict']}")
        if "proposal" in r:
            p = r["proposal"]
            lines.append(
                f"  proposal: recoloured {p['recoloured_px']}, "
                f"removed {p['removed_protrusion_px']}, "
                f"added notch {p['added_notch_px']} + hole "
                f"{p['added_hole_px']}, transparent-RGB cleared "
                f"{p['transparent_rgb_cleared_px']}")
    s = report["summary"]
    lines.append(
        f"summary: {s['layers_judged']} judged, {s['clean']} "
        f"clean, {s['cleaned_proposals']} cleaned proposals, "
        f"{s['protrusion_removal_refused']} protrusion-"
        f"removal refused, "
        f"transparent-RGB {s['transparent_rgb_px']}px, fringe "
        f"{s['fringe_suspect_px']}px, intentional gaps kept "
        f"{s['intentional_gap_px_kept']}px, pinhole fill "
        f"{s['fill_hole_px']}px")
    return "\n".join(lines)


def _fringe_white_mask(arr):
    """Fringe px with background-bleed evidence, exactly as
    judge_layer defines them: claimed edge px, not line-dark,
    far from the interior median and closer to white than
    to the interior."""
    rgb = arr[:, :, :3].astype(np.float64)
    claimed = arr[:, :, 3] > CLAIM_ALPHA
    neigh = _neighbours4(claimed)
    edge = claimed & (neigh < 4)
    interior = claimed & (neigh == 4)
    if not interior.any():
        return np.zeros_like(claimed)
    median = np.median(rgb[interior], axis=0)
    dist_interior = np.sqrt(((rgb - median) ** 2).sum(axis=2))
    dist_white = np.sqrt(((rgb - 255.0) ** 2).sum(axis=2))
    return edge & (_lum(rgb) > LINE_LUM) \
        & (dist_interior > FRINGE_DIST) \
        & (dist_white < dist_interior)


def _fragments_piece(before, after):
    """True when ``after`` is more fragmented than ``before``
    (8-connected, strict QA gate 4's connectivity): more
    components, or a largest-component share drop over half
    a point."""
    structure = np.ones((3, 3), dtype=int)

    def _stats(mask):
        lab, n = ndimage.label(mask, structure=structure)
        if n == 0:
            return 0, 0.0
        sizes = np.bincount(lab.ravel())[1:]
        return n, float(sizes.max()) / float(mask.sum())

    n_before, share_before = _stats(before)
    n_after, share_after = _stats(after)
    return n_after > n_before \
        or share_after < share_before - 0.005


def apply_edge_clean(result_dir, evidence_dir=None):
    """Apply edge-cleanup proposals to the written layers.

    Loop cycle 5309 (research queue item 2, eighth and final
    Batch B wiring step): judge the written layers of
    ``result_dir`` and, only when the judge names no
    problems, replace each ``cleaned-proposal`` layer with
    its cleaned PNG -- transparent RGB cleared, white-closer
    fringe and semi-transparent edge px recoloured to the
    nearest interior colour (alpha kept), isolated non-line
    protrusions removed (refused whole by the judge on a
    fragmented/thin piece), single-px notches and fillable
    pinholes filled.  Line-dark silhouette px and intentional
    gaps are untouched by the judge.

    Guards earned by the stored-copy measurement (cycle
    5309; unguarded apply worsened strict QA on all three
    stored outputs, schoolgirl 9->12, full-body 7->10,
    sheet 35->36, and ablation isolated each cause):

    - Added notch/hole px almost all land on territory
      another section already claims (schoolgirl 1,488 of
      1,501 added px, full-body 2,435 of 2,458) -- concave
      corners under an occluder, not empty canvas.  Filling
      them alpha-255 double-covers that section, so added
      px already claimed by another (non-scene) layer are
      withheld and counted; only added px in genuinely
      empty territory apply.
    - Recolouring every semi-transparent edge px spreads
      interior colours over edge territory strict QA then
      classifies foreign (schoolgirl hair base non-hair
      11%->25%, front hair gained a purity flag).  Only
      fringe px with background-bleed evidence (far from
      the interior median, closer to white than to the
      interior, not line-dark) are recoloured; the rest of
      the judge's semi-edge recolour is withheld counted.
    - Added notch/hole px take the nearest claimed colour,
      which on the sheet is a foreign cluster riding the
      layer (front back hair gained 17 added px, 6 of them
      >60 from its interior median -- the foreign-carve
      receiver line -- and a new 7% non-hair purity flag,
      sheet QA 35->36).  Added px farther than 60 from the
      layer's interior median are withheld counted; the
      schoolgirl/full-body added px all sit within the line.
    - Protrusion removal fragments thin pieces: removing
      <=1-neighbour px severed 1px bridges (schoolgirl
      hair strand 01, full-body footwear-l and leg-l each
      gained a separate-components flag).  A layer whose
      removal would increase its 8-connected component
      count or drop its largest-component share is
      withheld whole for removal, counted; its other
      cleanup still applies.

    Clean / empty / skipped-scene layers are left
    byte-identical.  Duplicate judged names or a target
    without exactly one manifest record refuse the whole
    apply.  Returns a summary dict; ``applied`` False
    means no file was modified.
    """
    import shutil
    import tempfile

    summary = {"applied": False, "changed": [],
               "cleaned_applied": [], "recoloured_px": 0,
               "removed_protrusion_px": 0, "added_px": 0,
               "transparent_rgb_cleared_px": 0,
               "withheld_px": 0, "withheld": {},
               "defects": [], "problems": [],
               "disclaimer": "edge cleanup is a redrawn "
                             "proposal: fringe colour is "
                             "nearest interior colour, not "
                             "recovered art"}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; edge clean not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_edgeclean_")
    try:
        report = clean_edges(result_dir, judge_dir)
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary

        def _withhold(name, px, reason):
            summary["withheld_px"] += px
            agg = summary["withheld"].setdefault(
                name, {"px": 0, "reasons": {}})
            agg["px"] += px
            agg["reasons"][reason] = \
                agg["reasons"].get(reason, 0) + px

        # Decide every layer first; nothing is written until
        # every target record is proven exactly-one.
        plans = []   # (target name, cleaned file, report row)
        for row in report["layers"]:
            summary["defects"].extend(
                f"{row['name']}: {d}" for d in row["defects"])
            if row.get("verdict") == "cleaned-proposal" \
                    and row.get("cleaned_file"):
                plans.append((row["name"], row["cleaned_file"],
                              row))
        targets = [name for name, _f, _r in plans]
        dupes = sorted({n for n in targets
                        if targets.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged edge-clean target name(s) "
                + ", ".join(dupes)
                + "; edge clean not applied (a name-only "
                "mapping could clean the wrong layer)")
            return summary
        missing = [n for n in targets
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "edge-clean target layer(s) without exactly "
                "one manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; edge clean not applied")
            return summary

        # Stored claimed territory per layer, for the
        # added-px overlap guard.  Scene plates are not
        # occupants (mirror of the judge): the full-canvas
        # background would withhold every added px.
        stored = {}
        for name, recs in records.items():
            if len(recs) != 1:
                continue
            try:
                with Image.open(os.path.join(
                        result_dir, recs[0]["file"])) as img:
                    stored[name] = np.array(
                        img.convert("RGBA"))
            except Exception:                  # noqa: BLE001
                continue
        claimed_by = {n: a[:, :, 3] > CLAIM_ALPHA
                      for n, a in stored.items()
                      if not _is_scene(n)}

        plates = {}
        for name, cleaned_file, row in plans:
            plate = stored.get(name)
            if plate is None:
                summary["problems"].append(
                    f"{name}: stored plate unreadable; edge "
                    "clean not applied")
                return summary
            cleaned = np.array(Image.open(os.path.join(
                judge_dir, cleaned_file)).convert("RGBA"))
            if cleaned.shape != plate.shape:
                summary["problems"].append(
                    f"{name}: cleaned {cleaned_file} shape "
                    f"{cleaned.shape} != layer shape "
                    f"{plate.shape}; edge clean not applied")
                return summary
            cleaned = cleaned.copy()
            # Added-px overlap guard (see docstring): an
            # added px another section already claims stays
            # transparent here, withheld and counted.
            added = (cleaned[:, :, 3] > CLAIM_ALPHA) \
                & ~(plate[:, :, 3] > CLAIM_ALPHA)
            other = np.zeros_like(added)
            for n, m in claimed_by.items():
                if n != name and m.shape == added.shape:
                    other |= m
            overlap = added & other
            if overlap.any():
                cleaned[overlap] = 0
                _withhold(name, int(overlap.sum()),
                          "added-px-claimed-by-other-layer")
            # Added-px colour guard (see docstring): fill
            # colour copied from a foreign cluster is not
            # this piece's colour.
            colour_far = np.zeros_like(added)
            claimed = plate[:, :, 3] > CLAIM_ALPHA
            if added.any() and claimed.any():
                interior = claimed & (_neighbours4(claimed) == 4)
                source = interior if interior.any() else claimed
                median = np.median(
                    plate[:, :, :3].astype(np.float64)[source],
                    axis=0)
                dist = np.sqrt(
                    ((cleaned[:, :, :3].astype(np.float64)
                      - median) ** 2).sum(axis=2))
                colour_far = added & ~overlap & (dist > 60.0)
                if colour_far.any():
                    cleaned[colour_far] = 0
                    _withhold(name, int(colour_far.sum()),
                              "added-px-colour-unproven")
            # Semi-edge recolour guard (see docstring): only
            # fringe px with background-bleed evidence keep
            # the judge's recolour; other recoloured px
            # revert to the stored colour, withheld counted.
            recoloured = (cleaned[:, :, :3]
                          != plate[:, :, :3]).any(axis=2) \
                & (plate[:, :, 3] > CLAIM_ALPHA) \
                & (cleaned[:, :, 3] > CLAIM_ALPHA)
            fringe_white = _fringe_white_mask(plate)
            unproven = recoloured & ~fringe_white
            if unproven.any():
                cleaned[unproven] = plate[unproven]
                _withhold(name, int(unproven.sum()),
                          "semi-edge-recolour-unproven")
            summary["recoloured_px"] += int(
                (recoloured & fringe_white).sum())
            # Protrusion-removal fragmentation guard (see
            # docstring): removal that splits the piece or
            # shrinks its largest component's share is
            # withheld whole for this layer, counted.
            removed = (plate[:, :, 3] > CLAIM_ALPHA) \
                & ~(cleaned[:, :, 3] > CLAIM_ALPHA)
            if removed.any() and _fragments_piece(
                    plate[:, :, 3] > CLAIM_ALPHA,
                    cleaned[:, :, 3] > CLAIM_ALPHA):
                cleaned[removed] = plate[removed]
                _withhold(name, int(removed.sum()),
                          "protrusion-removal-fragments-piece")
                removed = np.zeros_like(removed)
            summary["removed_protrusion_px"] += int(
                removed.sum())
            proposal = row.get("proposal") or {}
            summary["added_px"] += int(
                (added & ~overlap & ~colour_far).sum())
            summary["transparent_rgb_cleared_px"] += int(
                proposal.get("transparent_rgb_cleared_px", 0))
            plates[name] = cleaned
            summary["cleaned_applied"].append(name)
            if not np.array_equal(cleaned, plate):
                summary["changed"].append(name)
        summary["changed"].sort()
        summary["cleaned_applied"].sort()
        summary["emptied"] = sorted(
            name for name in summary["changed"]
            if not (plates[name][:, :, 3] > CLAIM_ALPHA).any())
        for name in summary["changed"]:
            Image.fromarray(plates[name]).save(os.path.join(
                result_dir, records[name][0]["file"]))
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301 / flat-cel 5308):
        # protrusion removal and added px move pixels/bbox.
        summary["records"] = {}
        for name in summary["changed"]:
            record = records[name][0]
            claimed = plates[name][:, :, 3] > CLAIM_ALPHA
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
