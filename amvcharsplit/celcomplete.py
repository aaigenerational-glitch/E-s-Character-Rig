"""Flat-cel completion quality prototype (audit B10).

Completed layers are where the pipeline redraws what an
occluder hides (face under hair/features, hair base under
strands, ``_inpainted`` twins under their base).  The stored
fill comes from Telea inpainting biased to one median colour
(``split.inpaint_hole`` / ``extend_part``), which smears a
gradient through what should be flat cel shade bands, breaks
line art at the occluder boundary, and grows a fixed few-px
ring regardless of how far the part will move.

This prototype judges and rebuilds that hidden territory on a
COPY of stored layers (result folder never modified;
split applies rebuilt-proposal layers behind --clean-cel,
cycle 5308, with a face-no-eye-stack withhold):

- Hidden px of a completed layer = claimed px (alpha > 12)
  covered by a later same-view layer in composite order.
  Occluders of the SAME base (back-hair pieces carved out
  of back hair, topwear pieces out of topwear) are a
  partition of one section, not a redraw: reported
  separately, never judged as completion.  Same-family
  occluders of a different base (strands over hair base,
  eyelash over iris) ARE redraw territory.  Only
  foreign-occluded px are judged.  For an
  ``_inpainted`` twin the redraw territory is twin-minus-base
  and the visible evidence is twin-and-base.  A completed
  layer with no foreign-hidden px is named unverifiable
  from stored layers, not passed.
- Palette shade bands are measured from the VISIBLE px only
  (deterministic k-means, <= 5 bands, near-duplicate bands
  merged).  Minor bands under 4% of visible px are excluded
  from scoring/snapping and reported: on stored faces that
  band is line art / baked-feature contamination (2.4%),
  and snapping to it painted the whole hidden face dark on
  first replay.  A genuine shade band that small is the
  named trade-off.  Stored hidden px are scored against that
  palette: off-palette share (nearest band > 35 away),
  unique-colour count (a cel fill uses a handful; a Telea
  smear uses hundreds), seam jump (mean colour step across
  the hidden/visible boundary), and hidden alpha (a
  semi-transparent completion shows through when the
  occluder moves; the rebuild sets hidden alpha to the
  visible median).
- Rebuild proposal, marked redrawn: harmonic (Laplace)
  diffusion of visible colours into the hidden region,
  snapped to the nearest palette band so shade bands follow
  the gradient instead of one flat colour; the 2px rim
  keeps the diffused colour when it is already near a band
  (Poisson-style seam continuity), so interior unique-
  colour counts are reported separately from the rim.
  Two honesty gates: a stored fill already on-palette with
  cel colour counts is verdict stored-already-cel and is
  NOT rebuilt (first replay made a clean eyewhite twin
  worse); a rebuild measurably worse than stored
  (off-palette +5pts or seam +10) is verdict
  rebuilt-rejected-worse and no rebuilt PNG is written. line stubs (dark
  visible components touching the hidden boundary, only
  when line px are a minority of visible px) are paired
  across a hidden component when the connecting segment
  stays inside hidden/line territory, and the line is
  continued in the stub colour.  Unpaired stubs are named,
  never invented across.
- Motion margin: recommended completion depth by part class
  (hair strands swing furthest, face/features barely move)
  scaled by sqrt(claimed px), compared with the measured
  max depth (EDT) of the foreign-hidden region.  Depth is
  occlusion depth, a proxy for how much redraw exists to
  reveal when the occluder moves -- named as a proxy.

Outputs under ``out_dir``: ``rebuilt/`` layer PNGs (visible
px byte-identical, only foreign-hidden px repainted),
per-layer stored|rebuilt bbox crops with the hidden
boundary outlined, and ``report.json``.

``python -m amvcharsplit cel-complete <result_dir>
[--out DIR] [--json]`` (default out:
``<result_dir>_cel_complete/`` beside the result folder).

Unusable inputs are named problems, never judged (loop cycle
5205, mirroring eye-stack 5204 / pair-complete 5203): a list
manifest, string layers/layer and an int layer name crashed
the prototype with AttributeError, a nameless layer was
judged as "?", an alpha-less flattened face converted to a
full-canvas opaque slab and was rebuilt whole (and a
flattened occluder hid the whole face), a thumbnail face or
occluder crashed on a broadcast error, the recorded canvas
was ignored, two layers named "face" overwrote each other so
the duplicate plate was judged and the original lost, a
string/duplicate/unhashable composite_order silently changed
who occludes whom (or crashed), and a layer absent from
composite_order was assumed to be a later occluder, and an unreadable manifest
wrote no report.json.  Plates must be regular files,
decodable, canvas-sized (or the view's modal plate size
when the canvas record is unusable, itself a named problem)
and carrying alpha; excluded plates are neither judged, nor
occluders, nor twin bases, duplicate names keep the first
usable plate, rebuilt/crop PNGs are disambiguated, the
healthy completed layers still judge, and report.json is
written even when nothing judges.

Scene plates are excluded and counted, never judged as
character cel parts (loop cycle 5251, mirroring
debris/foreign/pair-complete/edgeclean): ``background`` and
``prop`` ship with kind ``completed``, so the kind check
alone judged them -- the stored out_scene background
(199,875px claimed, ~96k hidden under the character) and
prop (41,848px) were scored against cel shade bands with
the default motion factor (neither base is in
MOTION_FACTOR) and sent through harmonic rebuild, while a
flat scene plate read verdict stored-already-cel.  Scene
identity resolves through the taxonomy, so view-prefixed,
piece and capitalised spellings exclude too and lookalikes
(``backgroundXYZ``) still judge.  A scene plate stays an
occluder: composite order is geometric truth, and a prop
placed in front of a completed leg really does hide that
territory.

Composite-order entries and twin bases resolve through the
taxonomy (loop cycle 5255, mirroring aeplan 5250): an entry
written in another emitted spelling of the same section
(``Face`` / ``Front Hair`` / ``skirt`` for face / front hair /
bottomwear) names that section, so a healthy completed face
no longer reads as absent from composite order with its
hidden territory unverifiable, a variant-spelled second
listing no longer silently moves the layer later, and a
``Face_inpainted`` twin finds its ``face`` base instead of
reporting redraw territory undefined.  Exact spelling wins;
an ambiguous entry (both spellings shipped, a third spelling
listed) and a lookalike (``faceplate``) resolve to nothing
and are named, never guessed.

An unknown layer (a user-combined ``front hair combined``,
bare ``hair``, a lookalike) is a named problem, never judged
and never an occluder (loop cycle 5273, mirroring edgeclean
5272 / debris 5271): shipped kind ``combined`` it was
silently counted as a cutout exclusion (both stored sheet
combine proofs read problems []), shipped ``completed`` it
was judged as a cel part at the default motion factor, an
unknown ``_inpainted`` twin judged against its unknown base,
and placed later in composite order it occluded real layers,
inventing redraw territory under a joined piece.  It is
named on the usable plate only, so an unusable unknown plate
is named only for its plate and a duplicate unknown is named
once; with no completed layer judged the omission is named
beside the unknown.

A join recorded under a known name (``face`` combined_from
face+neck, or kind ``combined``, loop cycle 5290, mirror of
strict QA gate 10 / debris + edge-clean 5289) is named too
and excluded from every role -- judged completed layer,
occluder and twin base alike; it was rebuilt as the blank
face, occluded real territory and supplied a twin's redraw
territory with problems [].  A single-constituent combine is
a rename and stays clean; a joined-only layer names the
omission beside it.
"""
import json
import os
import re

from .neckclean import _canvas_size
from .taxonomy import CLASSES, parse_layer_name, resolve_reference

CLAIM_ALPHA = 12
MAX_BANDS = 5
OFF_PALETTE_DIST = 35.0
BAND_MERGE_DIST = 18.0
MIN_VISIBLE_PX = 50
MIN_HIDDEN_PX = 20
SEAM_JUMP_DEFECT = 25.0
OFF_PALETTE_DEFECT = 0.25
MINOR_BAND_SHARE = 0.04
# Scene plates (taxonomy kind "scene") are excluded from
# judging and counted (cycle 5251): they ship kind
# "completed", so the kind check alone scored the stored
# full-canvas background/prop against cel shade bands.
SCENE_BASES = tuple(sorted(
    b for b, (_fam, kind, _status) in CLASSES.items()
    if kind == "scene"))

# Expected motion as a fraction of sqrt(claimed px): how far
# the part plausibly travels relative to its occluder in
# animation, hence how deep completion must reach.  Proposal
# constants, not measured rig data.  Every emitted character
# base is listed; scene bases are deliberately absent (they
# are excluded above, never judged at the default factor).
MOTION_FACTOR = {
    "hair strand": 0.15, "back hair": 0.10, "front hair": 0.10,
    "hair base": 0.04, "face": 0.03, "neck": 0.04, "ear": 0.03,
    "iris": 0.02, "eyewhite": 0.02, "eyelash": 0.02,
    "eyebrow": 0.03, "nose": 0.02, "mouth": 0.02, "blush": 0.02,
    "glasses": 0.03, "arm": 0.08, "hands": 0.08, "leg": 0.08,
    "sleeve": 0.06, "topwear": 0.06, "collar": 0.05,
    "bodice": 0.06, "bottomwear": 0.07, "belt": 0.05,
    "footwear": 0.05, "headwear": 0.05, "hosiery": 0.06,
}
DISCLAIMER = ("rebuilt completions are redrawn proposals from "
              "visible palette bands, NOT recovered original art")


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not judged, is never an "
            "occluder, and its pixels are unaccounted "
            "in this report")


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
            "piece, not its own section; not judged, never "
            "an occluder or twin base, and its pixels are "
            "unaccounted in this report")


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _palette(rgb_px, max_bands=MAX_BANDS):
    """Deterministic k-means shade bands from visible px.

    Centres initialise at luminance quantiles so reruns are
    byte-identical; bands closer than BAND_MERGE_DIST merge.
    Returns [(centre_rgb, share), ...] largest first.  The
    judge keeps the MAX_BANDS cap (a stricter palette makes
    off-palette scoring honest); the default completion
    finish passes a higher cap (cycle 5414) because a
    multi-colour part (uniform lit/shadow + red tie + blue
    trim + gold buttons + white collar = 6 real bands) had
    its white collar merged into the lit band at k=5, so
    both filled the completion hole the same cream.
    """
    import numpy as np
    px = rgb_px.astype(np.float64)
    if len(px) > 20000:
        px = px[:: int(np.ceil(len(px) / 20000))]
    lum = px @ np.array([0.299, 0.587, 0.114])
    order = np.argsort(lum)
    k = min(max_bands, len(np.unique(px, axis=0)))
    if k <= 1:
        return [(tuple(int(v) for v in np.median(px, axis=0)), 1.0)]
    # Luminance-quantile seeds duplicate when one band
    # dominates: an 8% red trim stripe on a lit garment put
    # both seeds (k=2) on the lit colour, every px tied to
    # seed 0, and the palette collapsed to one band -- the
    # stripe then vanished from palette-lock/flat completion
    # holes (cycle 5411).  A seed landing within merge
    # distance of an earlier seed is reseeded at the px
    # farthest from the seeds kept so far (deterministic
    # farthest-point), so a real minority band gets a seed;
    # distinct quantile seeds are untouched.
    seeds = []
    for i in range(k):
        seed = px[order[int((i + 0.5) * len(px) / k)]]
        if seeds and min(np.linalg.norm(seed - s)
                         for s in seeds) < BAND_MERGE_DIST:
            d = np.min(((px[:, None, :]
                         - np.array(seeds)[None]) ** 2)
                       .sum(axis=2), axis=1)
            far = px[int(d.argmax())]
            if min(np.linalg.norm(far - s)
                   for s in seeds) < BAND_MERGE_DIST:
                continue
            seed = far
        seeds.append(seed)
    centres = np.array(seeds)
    k = len(centres)
    labels = np.full(len(px), -1, dtype=int)
    for _ in range(30):
        d = ((px[:, None, :] - centres[None]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if (new == labels).all():
            break
        labels = new
        for i in range(k):
            if (labels == i).any():
                centres[i] = px[labels == i].mean(axis=0)
    bands = []
    for i in range(k):
        share = float((labels == i).mean())
        if share > 0:
            bands.append([centres[i], share])
    merged = True
    while merged and len(bands) > 1:
        merged = False
        for i in range(len(bands)):
            for j in range(i + 1, len(bands)):
                if np.linalg.norm(bands[i][0] - bands[j][0]) \
                        < BAND_MERGE_DIST:
                    tot = bands[i][1] + bands[j][1]
                    bands[i][0] = (bands[i][0] * bands[i][1]
                                   + bands[j][0] * bands[j][1]) / tot
                    bands[i][1] = tot
                    del bands[j]
                    merged = True
                    break
            if merged:
                break
    bands.sort(key=lambda b: -b[1])
    return [(tuple(int(round(v)) for v in c), round(s, 4))
            for c, s in bands]


def b_is_minor(colour, share, kept):
    return share < MINOR_BAND_SHARE and \
        all(tuple(colour) != tuple(c) for c, _ in kept)


def _nearest_band_dist(rgb_px, bands):
    import numpy as np
    centres = np.array([b[0] for b in bands], dtype=np.float64)
    d = np.sqrt(((rgb_px[:, None, :].astype(np.float64)
                  - centres[None]) ** 2).sum(axis=2))
    return d.min(axis=1), d.argmin(axis=1)


def _seam_jump(rgb, hidden, visible):
    """Mean colour step across hidden/visible boundary pairs.

    Pairs whose visible px is line-dark (minority of visible)
    are excluded: skin correctly steps hard against line art,
    and counting it punished correct fills on stored faces.
    """
    import numpy as np
    lum = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    thresh = min(70.0, float(np.median(lum[visible])) - 60.0) \
        if visible.any() else 0.0
    line = visible & (lum <= thresh)
    if line.sum() > 0.25 * max(1, visible.sum()):
        line = np.zeros_like(visible)
    visible = visible & ~line
    steps = []
    for dy, dx in ((0, 1), (1, 0)):
        a_h = np.zeros_like(hidden)
        a_v = np.zeros_like(visible)
        if dy:
            a_h[:-1] = hidden[:-1] & visible[1:]
            a_v[:-1] = visible[:-1] & hidden[1:]
            pairs = [(rgb[:-1][a_h[:-1]], rgb[1:][a_h[:-1]]),
                     (rgb[:-1][a_v[:-1]], rgb[1:][a_v[:-1]])]
        else:
            a_h[:, :-1] = hidden[:, :-1] & visible[:, 1:]
            a_v[:, :-1] = visible[:, :-1] & hidden[:, 1:]
            pairs = [(rgb[:, :-1][a_h[:, :-1]],
                      rgb[:, 1:][a_h[:, :-1]]),
                     (rgb[:, :-1][a_v[:, :-1]],
                      rgb[:, 1:][a_v[:, :-1]])]
        for left, right in pairs:
            if len(left):
                steps.append(np.sqrt(
                    ((left.astype(np.float64)
                      - right.astype(np.float64)) ** 2).sum(axis=1)))
    if not steps:
        return None, 0
    all_steps = np.concatenate(steps)
    return round(float(all_steps.mean()), 2), int(len(all_steps))


def _harmonic(rgb, hidden, visible):
    """Laplace diffusion of visible colours into hidden px.

    Jacobi iteration on the hidden bbox crop; boundary is the
    visible px inside the crop.  Returns float RGB array for
    the full canvas (only hidden px meaningful).
    """
    import numpy as np
    ys, xs = np.nonzero(hidden)
    y0, y1 = max(0, ys.min() - 2), min(hidden.shape[0], ys.max() + 3)
    x0, x1 = max(0, xs.min() - 2), min(hidden.shape[1], xs.max() + 3)
    crop_h = hidden[y0:y1, x0:x1]
    crop_v = visible[y0:y1, x0:x1]
    field = np.zeros(crop_h.shape + (3,), dtype=np.float64)
    field[crop_v] = rgb[y0:y1, x0:x1][crop_v]
    if crop_v.any():
        field[crop_h] = np.median(rgb[y0:y1, x0:x1][crop_v], axis=0)
    fixed = crop_v
    for _ in range(400):
        acc = np.zeros_like(field)
        cnt = np.zeros(crop_h.shape)
        acc[1:] += field[:-1]
        cnt[1:] += 1
        acc[:-1] += field[1:]
        cnt[:-1] += 1
        acc[:, 1:] += field[:, :-1]
        cnt[:, 1:] += 1
        acc[:, :-1] += field[:, 1:]
        cnt[:, :-1] += 1
        new = field.copy()
        upd = crop_h & ~fixed
        new[upd] = acc[upd] / cnt[upd][:, None]
        delta = np.abs(new - field)[upd].max() if upd.any() else 0
        field = new
        if delta < 0.05:
            break
    out = np.zeros(rgb.shape, dtype=np.float64)
    out[y0:y1, x0:x1] = field
    return out


def _line_stubs(rgb, hidden, visible):
    """Dark visible components touching the hidden boundary.

    Returns (stubs, note): each stub is {px, centroid, colour};
    note explains a refusal (line px not a minority, etc.).
    """
    import numpy as np
    from scipy import ndimage
    lum = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    vis_lum = lum[visible]
    thresh = min(70.0, float(np.median(vis_lum)) - 60.0)
    line = visible & (lum <= thresh)
    if line.sum() < 3:
        return [], "no line-dark visible px"
    if line.sum() > 0.25 * visible.sum():
        return [], (f"line-dark px are {line.sum()}/"
                    f"{int(visible.sum())} of visible -- line art "
                    "indistinguishable from fill, stubs not judged")
    touching = line & ndimage.binary_dilation(hidden)
    labels, n = ndimage.label(line)
    stubs = []
    for i in range(1, n + 1):
        comp = labels == i
        if comp.sum() < 3 or not (comp & touching).any():
            continue
        ys, xs = np.nonzero(comp & touching)
        stubs.append({
            "px": int(comp.sum()),
            "touch_px": int((comp & touching).sum()),
            "centroid": [float(xs.mean()), float(ys.mean())],
            "colour": [int(v) for v in
                       np.median(rgb[comp], axis=0)],
            "mask": comp,
        })
    return stubs, None


def _continue_lines(rgb_out, hidden, stubs):
    """Pair stubs across hidden territory and draw the line.

    A pair is accepted only when the straight segment between
    stub touch-centroids stays >= 80% inside hidden-or-stub
    territory.  Greedy nearest-first, each stub used once.
    Returns (drawn_mask, paired, unpaired).
    """
    import numpy as np
    drawn_mask = np.zeros_like(hidden)
    if len(stubs) < 2:
        return drawn_mask, 0, len(stubs)
    territory = hidden.copy()
    for s in stubs:
        territory |= s["mask"]
    candidates = []
    for i in range(len(stubs)):
        for j in range(i + 1, len(stubs)):
            (x0, y0), (x1, y1) = (stubs[i]["centroid"],
                                  stubs[j]["centroid"])
            dist = float(np.hypot(x1 - x0, y1 - y0))
            steps = max(2, int(dist * 2))
            xs = np.linspace(x0, x1, steps).round().astype(int)
            ys = np.linspace(y0, y1, steps).round().astype(int)
            inside = territory[ys, xs].mean()
            if inside >= 0.8:
                candidates.append((dist, i, j))
    candidates.sort()
    used, paired = set(), 0
    for dist, i, j in candidates:
        if i in used or j in used:
            continue
        used.update((i, j))
        paired += 1
        (x0, y0), (x1, y1) = (stubs[i]["centroid"],
                              stubs[j]["centroid"])
        colour = [(a + b) // 2 for a, b in
                  zip(stubs[i]["colour"], stubs[j]["colour"])]
        thick = max(1, round((stubs[i]["touch_px"]
                              + stubs[j]["touch_px"]) / 4))
        steps = max(2, int(dist * 2))
        for t in np.linspace(0, 1, steps):
            cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for dy in range(-thick, thick + 1):
                for dx in range(-thick, thick + 1):
                    y, x = int(round(cy + dy)), int(round(cx + dx))
                    if 0 <= y < hidden.shape[0] \
                            and 0 <= x < hidden.shape[1] \
                            and hidden[y, x]:
                        drawn_mask[y, x] = True
                        rgb_out[y, x] = colour
    return drawn_mask, paired, len(stubs) - 2 * paired


def judge_cel_completion(result_dir, out_dir):
    """Run the B10 prototype; write rebuilt/ PNGs, crops and
    report.json under ``out_dir``, return the report."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "layers": [], "disclaimer": DISCLAIMER,
              "excluded": {"cutout": 0, "scene": 0}}
    os.makedirs(os.path.join(out_dir, "rebuilt"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "crops"), exist_ok=True)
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

    # Composite order decides who occludes whom, so its shape
    # is validated too (cycle 5205): a string order iterated
    # character by character and read every completed layer
    # as unoccluded, a duplicate name silently moved the
    # layer later, and an unhashable entry crashed.  The
    # first occurrence wins; unusable entries are named.
    # Entries are collected here and resolved to shipped
    # layers once the usable plates are known (cycle 5255):
    # a composite entry is a reference, and a reference in
    # another emitted spelling of the same section (Face,
    # skirt) names that section -- exact-spelling matching
    # read a healthy face as absent from composite order.
    order_entries = []
    raw_order = manifest.get("composite_order")
    order_is_list = isinstance(raw_order, list)
    if raw_order is None:
        report["problems"].append(
            "manifest.json composite_order is missing; "
            "occlusion is unverifiable for non-twin layers, "
            "not clean")
    if raw_order is not None and not isinstance(raw_order, list):
        report["problems"].append(
            f"manifest.json composite_order is not a list "
            f"(got {type(raw_order).__name__}); occlusion is "
            "unverifiable for non-twin layers, not clean")
        raw_order = []
    for entry_name in raw_order or []:
        if not isinstance(entry_name, str) \
                or not entry_name.strip():
            report["problems"].append(
                f"composite_order entry {entry_name!r} is not "
                "a layer name; skipped")
            continue
        if entry_name in order_entries:
            report["problems"].append(
                f"composite_order lists {entry_name!r} twice; "
                "keeping the first position so occlusion does "
                "not silently flip")
            continue
        order_entries.append(entry_name)

    # Shape-validate and inspect plates before judging any of
    # them (cycle 5205, mirror of eye-stack 5204): a string
    # layer or an int name crashed on .get()/strip, a nameless
    # layer was judged as "?", an alpha-less face/occluder
    # converted to a full-canvas opaque slab, and a thumbnail
    # plate crashed the occlusion arithmetic.  Unusable
    # plates are named and are neither judged, nor occluders,
    # nor twin bases; healthy layers still judge.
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
        if not isinstance(layer.get("kind"), str):
            report["problems"].append(
                f"{name}: unusable kind {layer.get('kind')!r}; "
                "not judged as a completed layer (an "
                "_inpainted twin is still judged by name)")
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
                "slab, not a cut-out section -- skipped, not "
                "judged, not an occluder, not a twin base")
            continue
        candidates.append({
            "name": name, "layer": layer, "file": fname,
            "rgba": rgba, "size": size,
            "parsed": parse_layer_name(name)})

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones judged against it (cycle 5205).
    # A duplicate name keeps the first usable plate: two
    # "face" layers judged the duplicate and lost the
    # original (cycle 5205).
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
    entries = {}
    for cand in candidates:
        expected = expected_by_view[cand["parsed"]["view"]]
        if cand["size"] != expected:
            report["problems"].append(
                f"{cand['name']}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'view plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "judged in thumbnail coordinates, not an "
                "occluder, not a twin base")
            continue
        if cand["name"] in entries:
            report["problems"].append(
                f"{cand['name']}: duplicate layer name; keeping "
                "the first usable plate, this one skipped so it "
                "cannot replace the original layer")
            continue
        rgba = cand["rgba"]
        entries[cand["name"]] = {
            "layer": cand["layer"], "rgba": rgba,
            "claimed": rgba[:, :, 3] > CLAIM_ALPHA,
            "parsed": cand["parsed"]}

    # Resolve composite entries to usable layers through the
    # taxonomy (cycle 5255): exact spelling wins, a unique
    # identity match (Face -> face, skirt -> bottomwear,
    # ears-l -> ear-l, bare iris-l -> iris-l (full circle))
    # takes that layer's position, and a second listing of
    # the same section under another spelling is the duplicate
    # cycle 5205 named, not a silent move later.  An entry
    # matching several shipped spellings, or no layer at all
    # (lookalike faceplate, a part never emitted), is named
    # and takes no position -- never guessed.  An entry naming
    # a shipped but unusable plate takes no position either;
    # that plate is already named above, so it is not named
    # twice.
    order = {}
    usable_by_name = {name: name for name in entries}
    shipped_by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and layer["name"].strip():
            shipped_by_name.setdefault(layer["name"],
                                       layer["name"])
    for entry_name in order_entries:
        target, ambiguous = resolve_reference(entry_name,
                                              usable_by_name)
        if target is not None:
            if target in order:
                report["problems"].append(
                    f"composite_order lists {entry_name!r} "
                    f"twice (the {target!r} section is already "
                    "listed); keeping the first position so "
                    "occlusion does not silently flip")
                continue
            order[target] = len(order)
        elif ambiguous:
            report["problems"].append(
                f"composite_order entry {entry_name!r} matches "
                "several shipped spellings of the same section; "
                "its occlusion position is ambiguous and is "
                "not guessed")
        else:
            shipped, shipped_ambiguous = resolve_reference(
                entry_name, shipped_by_name)
            if shipped is None and not shipped_ambiguous:
                report["problems"].append(
                    f"composite_order entry {entry_name!r} "
                    "names no shipped layer; skipped")

    # A usable non-twin layer absent from composite_order has
    # no known position: named, and never assumed to occlude
    # (or be occluded) -- an unlisted duplicate plate counted
    # as a later occluder and hid the whole face (cycle 5205).
    if order_is_list:
        for layer_name, entry in entries.items():
            if not entry["parsed"]["inpainted"] \
                    and layer_name not in order:
                report["problems"].append(
                    f"{layer_name}: not in composite_order; "
                    "its occlusion position is unknown, so it "
                    "neither occludes nor is judged occluded")

    # Rebuilt/crop PNG stems are disambiguated: distinct names
    # that sanitise alike ("face!" / "face?") silently
    # overwrote each other's rebuilt plate (cycle 5205).
    used_stems = {}

    def _stem(layer_name):
        if layer_name not in used_stems:
            base = _safe(layer_name) or "layer"
            stem, n = base, 2
            while stem in used_stems.values():
                stem = f"{base}_{n}"
                n += 1
            used_stems[layer_name] = stem
        return used_stems[layer_name]

    # A join under a known name is named beside the unknown
    # test (cycle 5290): "face" combined_from face+neck was
    # judged/rebuilt as the blank face, a kind-combined
    # "front hair" occluded real territory and a joined base
    # supplied a twin's redraw territory, all problems [].
    # Keyed to the record that supplied the usable plate
    # (entries keep the first of a duplicate name), so an
    # unusable joined plate is named only for its plate and
    # a skipped duplicate join only as a duplicate.
    joined_by_name = {n: _joined_problem(n, e["layer"])
                      for n, e in entries.items()}

    for name, entry in entries.items():
        layer, parsed = entry["layer"], entry["parsed"]
        # Cycle 5251: scene plates ship kind "completed" and
        # were judged/rebuilt as character cel parts (stored
        # background ~96k hidden px through harmonic rebuild,
        # flat scene reading stored-already-cel).  Excluded
        # and counted by taxonomy base, in any spelling; the
        # entry stays in ``entries`` so a scene plate placed
        # in front still occludes character territory.
        # Cycle 5273: unknown layers are named, never judged
        # (entries hold first usable plates only, so an
        # unusable unknown plate was named for its plate and
        # a duplicate unknown keeps its duplicate naming).
        # Not counted as cutout/scene exclusions either.
        # Cycle 5290: a known-name join is named beside it
        # (an unknown join carries both reasons) and likewise
        # never judged or counted as a cutout exclusion.
        if parsed["base"] in SCENE_BASES:
            report["excluded"]["scene"] += 1
            continue
        if parsed["base"] is None:
            report["problems"].append(_unknown_problem(name))
        if joined_by_name[name]:
            report["problems"].append(joined_by_name[name])
        if parsed["base"] is None or joined_by_name[name]:
            continue
        is_twin = parsed["inpainted"]
        if layer.get("kind") != "completed" and not is_twin:
            if isinstance(layer.get("kind"), str):
                report["excluded"]["cutout"] += 1
            continue
        claimed, rgba = entry["claimed"], entry["rgba"]
        rgb = rgba[:, :, :3]
        row = {"name": name, "kind": layer.get("kind"),
               "claimed_px": int(claimed.sum()), "defects": []}
        report["layers"].append(row)
        if not claimed.any():
            row["defects"].append("completed layer claims 0px -- "
                                  "nothing to judge")
            continue
        # --- hidden territory -------------------------------------
        if is_twin:
            # The twin's base is a reference too (cycle 5255):
            # Face_inpainted / skirt_inpainted name the shipped
            # face / bottomwear section, not a missing 'Face' /
            # 'skirt' layer.  Exact spelling wins; ambiguous
            # and lookalike bases stay undefined, never guessed.
            base_ref = name[: -len("_inpainted")]
            base_name, base_ambiguous = resolve_reference(
                base_ref, usable_by_name)
            base = entries.get(base_name) if base_name else None
            if base is not None and joined_by_name[base_name]:
                # A joined base's territory is not redraw
                # evidence (cycle 5290); the join itself is
                # named in problems above.
                row["defects"].append(
                    f"_inpainted twin base {base_name!r} is a "
                    "combined layer -- redraw territory "
                    "undefined")
                continue
            if base is None:
                row["defects"].append(
                    f"_inpainted twin without base {base_ref!r} "
                    + ("(several shipped spellings match; not "
                       "guessed) " if base_ambiguous else "")
                    + "-- redraw territory undefined")
                continue
            hidden = claimed & ~base["claimed"]
            same_family = claimed & base["claimed"]
            occluders = [{"name": base_name,
                          "px": int(same_family.sum()),
                          "same_family": True}]
            visible = same_family.copy()
            same_family = np.zeros_like(claimed)
        else:
            hidden = np.zeros_like(claimed)
            same_family = np.zeros_like(claimed)
            occluders = []
            for other_name, other in entries.items():
                if other_name == name or other["parsed"]["inpainted"]:
                    continue
                if other["parsed"]["base"] is None \
                        or joined_by_name[other_name]:
                    # Unknown/combined layers never occlude
                    # (cycles 5273/5290): their pixels are
                    # unaccounted, so territory under a
                    # joined piece is not redraw evidence.
                    continue
                if other["parsed"]["view"] != parsed["view"]:
                    continue
                if name in order and other_name in order \
                        and order[other_name] <= order[name]:
                    continue
                if name not in order or other_name not in order:
                    continue
                inter = claimed & other["claimed"]
                if not inter.any():
                    continue
                same = other["parsed"]["base"] == parsed["base"] \
                    and parsed["base"] is not None
                occluders.append({"name": other_name,
                                  "px": int(inter.sum()),
                                  "same_family": bool(same)})
                if same:
                    same_family |= inter
                else:
                    hidden |= inter
            same_family &= ~hidden
            visible = claimed & ~hidden & ~same_family
        row["visible_px"] = int(visible.sum())
        row["hidden_foreign_px"] = int(hidden.sum())
        row["hidden_same_family_px"] = int(same_family.sum())
        row["occluders"] = sorted(occluders, key=lambda o: -o["px"])
        assert row["visible_px"] + row["hidden_foreign_px"] \
            + row["hidden_same_family_px"] == row["claimed_px"], name
        # --- motion margin ----------------------------------------
        factor = MOTION_FACTOR.get(parsed["base"], 0.05)
        row["margin_recommended_px"] = int(min(
            48, max(2, round(factor * claimed.sum() ** 0.5))))
        row["hidden_max_depth_px"] = round(float(
            ndimage.distance_transform_edt(hidden).max()), 1) \
            if hidden.any() else 0.0
        if not hidden.any():
            row["verdict"] = "unverifiable-no-hidden-px"
            row["defects"].append(
                "no foreign-hidden px in stored layers -- "
                "completion cannot be judged or rebuilt here")
            continue
        if hidden.sum() >= MIN_HIDDEN_PX \
                and row["hidden_max_depth_px"] \
                < row["margin_recommended_px"]:
            row["defects"].append(
                f"margin-short: hidden depth "
                f"{row['hidden_max_depth_px']}px < recommended "
                f"{row['margin_recommended_px']}px for "
                f"{parsed['base']} motion (occlusion-depth proxy)")
        if visible.sum() < MIN_VISIBLE_PX:
            row["verdict"] = "refused-visible-too-small"
            row["defects"].append(
                f"only {int(visible.sum())} visible px -- palette "
                "evidence too thin, rebuild refused")
            continue
        # --- palette + stored-fill scoring ------------------------
        all_bands = _palette(rgb[visible])
        bands = [b for b in all_bands if b[1] >= MINOR_BAND_SHARE] \
            or all_bands[:1]
        row["palette_bands"] = [{"rgb": list(c), "share": s}
                                for c, s in bands]
        row["minor_bands_excluded"] = [
            {"rgb": list(c), "share": s}
            for c, s in all_bands if b_is_minor(c, s, bands)]
        dist, _ = _nearest_band_dist(rgb[hidden], bands)
        row["stored_off_palette_share"] = round(
            float((dist > OFF_PALETTE_DIST).mean()), 4)
        row["stored_hidden_unique_colours"] = int(
            len(np.unique(rgb[hidden], axis=0)))
        interior = hidden & ~ndimage.binary_dilation(
            visible, iterations=2)
        row["hidden_interior_px"] = int(interior.sum())
        row["stored_interior_unique_colours"] = int(
            len(np.unique(rgb[interior], axis=0))) \
            if interior.any() else 0
        row["hidden_alpha_median"] = float(
            np.median(rgba[:, :, 3][hidden]))
        row["hidden_alpha_below_200_share"] = round(float(
            (rgba[:, :, 3][hidden] < 200).mean()), 4)
        if row["hidden_alpha_below_200_share"] > 0.10:
            row["defects"].append(
                f"semi-transparent completion: "
                f"{row['hidden_alpha_below_200_share']:.0%} of "
                "hidden px alpha < 200 -- shows through when "
                "the occluder moves")
        jump, pairs = _seam_jump(rgb, hidden, visible)
        row["stored_seam_jump"] = jump
        row["seam_pairs"] = pairs
        if row["stored_off_palette_share"] > OFF_PALETTE_DEFECT:
            row["defects"].append(
                f"off-palette fill: "
                f"{row['stored_off_palette_share']:.0%} of hidden "
                f"px > {OFF_PALETTE_DIST:.0f} from every visible "
                "shade band (smear/foreign, not cel bands)")
        if row["stored_hidden_unique_colours"] \
                > 4 * len(bands) + 20:
            row["defects"].append(
                f"gradient smear: {row['stored_hidden_unique_colours']}"
                f" unique colours in hidden px vs {len(bands)} "
                "visible shade band(s)")
        if jump is not None and jump > SEAM_JUMP_DEFECT \
                and pairs >= 10:
            row["defects"].append(
                f"seam jump {jump} across hidden/visible boundary "
                f"({pairs} pairs)")
        if hidden.sum() < MIN_HIDDEN_PX:
            row["verdict"] = "judged-too-small-to-rebuild"
            continue
        if row["stored_off_palette_share"] <= 0.02 \
                and row["stored_hidden_unique_colours"] \
                <= len(bands) + 4 \
                and (jump is None or jump <= 15.0):
            row["verdict"] = "stored-already-cel"
            continue
        # --- rebuild: harmonic -> snap to bands -> rim -> lines --
        field = _harmonic(rgb, hidden, visible)
        _, band_idx = _nearest_band_dist(
            np.clip(field[hidden], 0, 255), bands)
        centres = np.array([b[0] for b in bands], dtype=np.float64)
        rebuilt_rgb = rgb.copy()
        rebuilt_rgb[hidden] = centres[band_idx].astype(np.uint8)
        rim = hidden & ndimage.binary_dilation(visible, iterations=2)
        if rim.any():
            rim_field = np.clip(field[rim], 0, 255)
            rim_dist, _ = _nearest_band_dist(rim_field, bands)
            keep = rim_dist <= OFF_PALETTE_DIST
            rim_px = rebuilt_rgb[rim].astype(np.float64)
            rim_px[keep] = rim_field[keep]
            rebuilt_rgb[rim] = rim_px.round().astype(np.uint8)
        stubs, stub_note = _line_stubs(rgb, hidden, visible)
        drawn_mask, paired, unpaired = _continue_lines(
            rebuilt_rgb, hidden, stubs)
        drawn = int(drawn_mask.sum())
        row["line_stubs"] = len(stubs)
        row["line_stubs_paired"] = paired
        row["line_stubs_unpaired"] = unpaired
        row["line_px_drawn"] = drawn
        if stub_note:
            row["line_note"] = stub_note
        if unpaired:
            row["defects"].append(
                f"{unpaired} line stub(s) at the hidden boundary "
                "have no partner across -- line continuation "
                "refused for them, not invented")
        # Line-drawn px are off-palette by design (line art is
        # not a shade band); score the fill without them.
        fill = hidden & ~drawn_mask
        dist2, _ = _nearest_band_dist(rebuilt_rgb[fill], bands)
        row["rebuilt_off_palette_share"] = round(
            float((dist2 > OFF_PALETTE_DIST).mean()), 4)
        row["rebuilt_hidden_unique_colours"] = int(
            len(np.unique(rebuilt_rgb[hidden], axis=0)))
        row["rebuilt_interior_unique_colours"] = int(
            len(np.unique(rebuilt_rgb[interior], axis=0))) \
            if interior.any() else 0
        jump2, _ = _seam_jump(rebuilt_rgb, hidden, visible)
        row["rebuilt_seam_jump"] = jump2
        assert (rebuilt_rgb[visible] == rgb[visible]).all(), name
        worse = row["rebuilt_off_palette_share"] \
            > row["stored_off_palette_share"] + 0.05 or (
                jump is not None and jump2 is not None
                and jump2 > jump + 10.0)
        if worse:
            row["verdict"] = "rebuilt-rejected-worse"
            row["defects"].append(
                "rebuild rejected: measurably worse than stored "
                f"(off-palette {row['stored_off_palette_share']}"
                f"->{row['rebuilt_off_palette_share']}, seam "
                f"{jump}->{jump2}); no rebuilt PNG written")
            _write_crop(out_dir, _stem(name), rgba,
                        _with_rgb(rgba, rebuilt_rgb), claimed, hidden)
            continue
        row["verdict"] = "rebuilt-proposal"
        out_rgba = rgba.copy()
        out_rgba[:, :, :3] = rebuilt_rgb
        out_rgba[:, :, 3][hidden] = int(
            np.median(rgba[:, :, 3][visible]))
        fname = _stem(name) + ".png"
        Image.fromarray(out_rgba).save(
            os.path.join(out_dir, "rebuilt", fname))
        row["rebuilt_file"] = f"rebuilt/{fname}"
        _write_crop(out_dir, _stem(name), rgba, out_rgba,
                    claimed, hidden)
    if not report["layers"]:
        report["problems"].append(
            "no completed layers judged -- nothing to rebuild "
            "(omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def _with_rgb(rgba, rgb):
    out = rgba.copy()
    out[:, :, :3] = rgb
    return out


def _write_crop(out_dir, stem, stored, rebuilt, claimed, hidden):
    """Stored|rebuilt bbox crop, hidden boundary outlined red,
    on mid-grey; small crops scaled up nearest-neighbour."""
    import numpy as np
    from PIL import Image
    ys, xs = np.nonzero(claimed)
    y0, y1 = max(0, ys.min() - 4), min(claimed.shape[0], ys.max() + 5)
    x0, x1 = max(0, xs.min() - 4), min(claimed.shape[1], xs.max() + 5)
    from scipy import ndimage
    edge = hidden & ~ndimage.binary_erosion(hidden)
    panels = []
    for rgba in (stored, rebuilt):
        crop = np.full((y1 - y0, x1 - x0, 3), 128, dtype=np.uint8)
        sub = rgba[y0:y1, x0:x1]
        alpha = (sub[:, :, 3:4].astype(np.float64) / 255.0)
        crop = (sub[:, :, :3] * alpha
                + crop * (1 - alpha)).astype(np.uint8)
        crop[edge[y0:y1, x0:x1]] = (255, 0, 0)
        panels.append(crop)
    both = np.concatenate(
        [panels[0],
         np.full((y1 - y0, 6, 3), 255, dtype=np.uint8),
         panels[1]], axis=1)
    scale = max(1, min(8, 480 // max(1, both.shape[1])))
    img = Image.fromarray(both)
    if scale > 1:
        img = img.resize((both.shape[1] * scale,
                          both.shape[0] * scale), Image.NEAREST)
    img.save(os.path.join(out_dir, "crops", stem + ".png"))


def format_report(report):
    lines = [f"cel-complete prototype: {report['dir']}",
             f"  {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    lines.append(f"  excluded: {report['excluded']['cutout']} "
                 "cutout layer(s) (not completed), "
                 f"{report['excluded'].get('scene', 0)} scene "
                 "layer(s) (not character cel parts)")
    for row in report["layers"]:
        lines.append(
            f"  {row['name']}: {row.get('verdict', '?')} "
            f"claimed={row['claimed_px']} "
            f"visible={row.get('visible_px')} "
            f"hidden-foreign={row.get('hidden_foreign_px')} "
            f"hidden-same-family="
            f"{row.get('hidden_same_family_px')}")
        if "palette_bands" in row:
            lines.append(
                f"    bands={len(row['palette_bands'])} "
                f"off-palette stored="
                f"{row['stored_off_palette_share']} rebuilt="
                f"{row.get('rebuilt_off_palette_share')} "
                f"unique-colours stored="
                f"{row['stored_hidden_unique_colours']} rebuilt="
                f"{row.get('rebuilt_hidden_unique_colours')} "
                f"seam stored={row['stored_seam_jump']} rebuilt="
                f"{row.get('rebuilt_seam_jump')} "
                f"stubs={row.get('line_stubs')} paired="
                f"{row.get('line_stubs_paired')} "
                f"line-px={row.get('line_px_drawn')}")
        for defect in row["defects"]:
            lines.append(f"    DEFECT: {defect}")
    return "\n".join(lines)


def apply_flat_cel(result_dir, evidence_dir=None):
    """Apply flat-cel rebuilds to the written layers.

    Loop cycle 5308 (research queue item 2, seventh Batch B
    wiring step): judge the written layers of ``result_dir``
    and, only when the judge names no problems, replace each
    completed layer whose verdict is ``rebuilt-proposal``
    with its rebuilt PNG -- visible px byte-identical (the
    judge asserts it), only foreign-hidden px repainted to
    palette shade bands with line-stub continuation, hidden
    alpha set to the visible median.  The judge's own honesty
    gates carry over: ``stored-already-cel`` and
    ``rebuilt-rejected-worse`` layers are withheld whole and
    counted, as are unverifiable / too-small / refused
    layers.  Duplicate judged names or a target without
    exactly one manifest record refuse the whole apply.
    Returns a summary dict; ``applied`` False means no file
    was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "changed": [],
               "rebuilt_applied": [], "repainted_px": 0,
               "withheld_px": 0, "withheld": {},
               "defects": [], "problems": [],
               "disclaimer": DISCLAIMER}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; flat cel not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_celcomplete_")
    try:
        report = judge_cel_completion(result_dir, judge_dir)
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
        # A "face" with no iris/eyewhite in its view's stack
        # is not a face plate (mirror of face-plate 5306:
        # sheet side view's 10,992px pink hair mass named
        # face, whose hidden fill this stage repainted
        # 21,744px across face/hair-base/topwear before the
        # guard): repainting its hidden territory cements
        # the wrong section, so it is withheld whole.
        eye_views = set()
        for layer in manifest["layers"]:
            if isinstance(layer, dict) \
                    and isinstance(layer.get("name"), str):
                parsed = parse_layer_name(layer["name"])
                if parsed["base"] in ("iris", "eyewhite") \
                        and not parsed["inpainted"]:
                    eye_views.add(parsed["view"])
        plans = []   # (target name, rebuilt file, hidden px)
        for row in report["layers"]:
            summary["defects"].extend(
                f"{row['name']}: {d}" for d in row["defects"])
            hidden = row.get("hidden_foreign_px") or 0
            parsed = parse_layer_name(row["name"])
            if row.get("verdict") == "rebuilt-proposal" \
                    and parsed["base"] == "face" \
                    and parsed["view"] not in eye_views:
                _withhold(row["name"], hidden,
                          "face-no-eye-stack")
            elif row.get("verdict") == "rebuilt-proposal" \
                    and (row.get("hidden_max_depth_px") or 0) > 12:
                # Hidden territory deeper than a cel margin
                # is a whole occluded section, not a fill to
                # snap: sheet side topwear (depth 24, the
                # whole-figure layer) repainted 13,007px into
                # a dark slab and side hair base (depth 14.9)
                # 3,324px, while legitimate face/iris fills
                # measure depth <= 8.9.  Withheld whole for
                # decomposition/redraw (queue items 3/5).
                _withhold(row["name"], hidden,
                          "hidden-too-deep")
            elif row.get("verdict") == "rebuilt-proposal" \
                    and row.get("rebuilt_file"):
                plans.append((row["name"], row["rebuilt_file"],
                              hidden))
            else:
                _withhold(row["name"], hidden,
                          row.get("verdict") or "unjudged")
        targets = [name for name, _f, _h in plans]
        dupes = sorted({n for n in targets
                        if targets.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged flat-cel target name(s) "
                + ", ".join(dupes)
                + "; flat cel not applied (a name-only "
                "mapping could rebuild the wrong layer)")
            return summary
        missing = [n for n in targets
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "flat-cel target layer(s) without exactly one "
                "manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; flat cel not applied")
            return summary

        plates = {}
        for name, rebuilt_file, hidden in plans:
            plate = np.array(Image.open(os.path.join(
                result_dir,
                records[name][0]["file"])).convert("RGBA"))
            rebuilt = np.array(Image.open(os.path.join(
                judge_dir, rebuilt_file)).convert("RGBA"))
            if rebuilt.shape != plate.shape:
                summary["problems"].append(
                    f"{name}: rebuilt {rebuilt_file} shape "
                    f"{rebuilt.shape} != layer shape "
                    f"{plate.shape}; flat cel not applied")
                return summary
            # The rebuilt plate may repaint only px the layer
            # already claims (foreign-hidden territory);
            # a claim change would invent or erase territory.
            if not np.array_equal(
                    rebuilt[..., 3] > CLAIM_ALPHA,
                    plate[..., 3] > CLAIM_ALPHA):
                summary["problems"].append(
                    f"{name}: rebuilt {rebuilt_file} changes "
                    "the claimed territory; flat cel not "
                    "applied")
                return summary
            plates[name] = rebuilt
            summary["repainted_px"] += hidden
            summary["rebuilt_applied"].append(name)
            if not np.array_equal(rebuilt, plate):
                summary["changed"].append(name)
        summary["changed"].sort()
        summary["rebuilt_applied"].sort()
        summary["emptied"] = sorted(
            name for name in summary["changed"]
            if not (plates[name][..., 3] > CLAIM_ALPHA).any())
        for name in summary["changed"]:
            Image.fromarray(plates[name]).save(os.path.join(
                result_dir, records[name][0]["file"]))
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301 / eye-stack 5307);
        # repainting hidden px cannot move pixels/bbox, but
        # refresh from the written plate so it is proven.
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
