"""Explicit overdraw-template judge (queue item 5,
step 1).

Live2D / Clip Studio part-division guidance (research
refresh 2026-12-19, artist-workflow section): hidden
parts must be drawn in when dividing, or pieces
disconnect when moved -- blank face plate painted to
the hairline, complete eyewhites (iris movement
reveals hidden white), neck drawn longer under the
chin and behind the collar, hair base under the front
hair, topwear under arms/hair, legs under skirt/socks.
John's 2026-11-25 standard says the same: occluded /
empty parts REDRAWN as complete shapes, not cut out.

This step judges, per template, how much of the
occluder region the occluded plate already covers
(overlap share).  It draws nothing: a later apply step
must synthesise each missing template from the part's
own palette/line (queue item 4) behind a flag, and
only where this judge names the gap.

Crop-level defect found this cycle (stored probe,
cycle 5333): the stored plates are disjoint cutouts --
overlap is 0.000 for hair-base-under-front-hair,
topwear-under-arms, topwear-under-hair,
legs-under-skirt, legs-under-footwear and
neck-behind-collar on BOTH schoolgirl and full-body.
The only real overdraw present is full-body eyewhites
(654px vs 503px iris, ratio 1.30) and a partial
full-body face plate under the bangs (0.386 of front
hair above the iris top; schoolgirl 0.003, eyewhites
missing entirely).  Moving any stored piece today
opens a hole exactly where the occluder was.  Zero
coverage is named ``absent``, never rounded up to
partial; a missing section is ``missing-section`` and
a missing anchor (no iris to place the bangs zone,
no face to place the chin) is ``unanchored`` -- the
judge does not guess geometry it cannot see.

Step 2 (cycle 5334) applies the first template,
hair-base-under-front-hair, behind
``--clean-overdraw-hairbase`` (default off):
``apply_hair_base_overdraw`` extends the hair base
(or back hair, when no base section exists) plate
under the front hair, filling each new px with the
nearest existing plate px's colour -- the part's own
palette propagated, flat, no strand line redrawn.
Probe on stored copies: front-hair px sit at most
33px (schoolgirl) / 61px (full-body) from the plate,
but sheet-side front hair is a far-flung mass up to
510px away, so px farther than 7% of canvas height
from the plate withhold counted
(``too-far-from-base``) rather than painting hair
colour across the torso.  A covered verdict draws
nothing; missing-section/unanchored withhold counted.

Step 3 (cycle 5335) applies the face-plate-to-
hairline template behind ``--clean-overdraw-face``
(default off): ``apply_face_hairline_overdraw``
extends the face plate under the bangs zone (front
hair above the iris top) in nearest own-plate
colours.  Probe on stored copies: schoolgirl gap
2,375 of 2,382 bangs px, max 24px from the plate,
but 180px sit outside the face's column span (side
lock beside the cheek -- painting skin there leaves
a blob when the hair moves, withheld
``outside-face-span``); the face plate is mostly one
flat skin colour (schoolgirl dominant colour 3,631
of 5,373px) yet full-body's nearest plate colour
for 14 gap px is a dark feature/line colour >60
from the plate median (withheld ``colour-outlier``
rather than painting line colour on the forehead).
The 7%-of-height distance cap mirrors step 2.

Step 4 (cycle 5336) applies the longer-neck
template behind ``--clean-overdraw-neck`` (default
off): ``apply_neck_overdraw`` extends the neck
column below the chin, behind the collar, to 25%
of face height.  Probe on stored copies: the
full-body neck is one clean 107px stub (rows
224-235 below a chin at 223, face height 179,
length ratio 0.067) whose column span x279-300
sits over topwear for 802 of the 885 gap px in
the extension zone (83px are claimed by front
hair, not behind the collar -- withheld
``not-behind-collar``); the schoolgirl neck is a
32-component debris field whose largest component
(487px, 40%, median colour a dark hair brown) is
not a neck column at all, so a fragmented neck
(largest component under half, the judge's own
guard) withholds the whole extension counted
(``fragmented-neck``) rather than growing debris
into a fake neck.  Nearest-colour outliers >60
from the largest component's median withhold as
in step 3.  Only topwear-covered px are drawn:
where no collar covers the zone the neck would be
visible art, and inventing visible skin over
whatever claims those px is a different repair.

Step 5 (cycle 5337) applies the legs templates
behind ``--clean-overdraw-legs`` (default off):
``apply_legs_overdraw`` extends each leg plate
under the skirt (upward, in the column profile of
the largest component's top band) and under its
own footwear (downward, bottom-band profile).
Probe on stored copies: judge-span gaps are only
the strip inside the leg bbox (schoolgirl skirt
117/79px), but the hidden thigh above the leg top
inside the top-band columns is 2,120/1,715px
(schoolgirl) and 28,902/21,438px (full-body long
skirt) -- the 7%-of-height distance cap draws
only the near part and withholds the rest counted
(``too-far-from-leg``), a partial hidden plate
named as such.  Sheet-front leg-l's footwear gap
(4,679px in-cap) dwarfs its 980px receiver -- a
fused footwear mass, not a shoe -- so a draw
larger than the receiver withholds whole
(``gap-dwarfs-receiver``, mirroring the neck-clean
dwarf guard); fragmented legs (largest component
under half), px claimed by the other leg, and
colour outliers >60 from the largest component's
median withhold counted as in earlier steps.

Step 6 (cycle 5338) applies the topwear-under-arms
template behind ``--clean-overdraw-topwear``
(default off): ``apply_topwear_arms_overdraw``
extends the ``topwear`` base plate under arm px
that lie in the row interior of its largest
component (topwear px on both sides in the row --
a hand/arm crossed over the chest has torso behind
it) on torso rows (largest-component row width at
least 30% of its widest row).  Probe on stored
copies: the naive judge-span gap is the whole arm
silhouette (full-body 30,464px in the topwear bbox,
mostly forearms beside the torso with no garment
behind them -- painting topwear there invents a
torso wider than the body), while the torso-row
interior gap is 259px schoolgirl (clasped hands
over the chest), 123px full-body, 2,808px
sheet-front.  Arm px outside the row interior
withhold ``outside-torso-span`` and interior px on
sliver rows (hem/debris tails) withhold
``outside-torso-rows``; fragmented topwear
(largest component under half), too-far,
colour-outlier and disconnected px withhold as in
earlier steps.  Topwear-under-hair is a separate
judge template and a later step: its stored gap
includes hair over the face/dress where the fused
topwear plate over-claims, so it needs its own
restriction design, not this one.

Step 7 (cycle 5339) applies topwear-under-hair
behind ``--clean-overdraw-topwear-hair`` (default
off) with that restriction: only front hair
occludes the chest (back hair sits behind the
topwear -- sheet-front's torso-interior hair gap
is 16,367px of mostly back hair, withheld counted
``back-hair-behind-topwear``), only in the torso
row interior on torso rows, and only below the
chin (front hair above it has face behind it; no
face anchor withholds unanchored).  Probe: full-
body front-hair torso gap 136px below the chin,
schoolgirl 0, sheet-side topwear fragmented
(largest 35%).

Step 8 (cycle 5340) creates the missing full
eyewhites behind ``--clean-overdraw-eyewhite``
(default off), the last judge template without an
apply: ``apply_eyewhite_overdraw`` creates an
``eyewhite-{side}`` section where the judge names
missing-section.  Probe on stored copies: the
schoolgirl iris masks are whole-eye footprints
(922/914px discs; 44-48% of the source px inside
them are bright low-saturation white, the plate
art painted over it), iris+lash fill the whole
eye footprint so the eyestack pocket rebuild
refuses (pocket 0px), and no eyewhite section
exists for the iris to parent to.  The template
is an ellipse on the iris centroid, wider than
the iris (rx x1.25, ry x1.05 -- an eye pocket is
wider than tall), clipped to face/iris/lash
territory so no white blob paints over hair or
skin the face plate does not claim (sheet-front
has no face plate, so its template clips to
iris/lash/glasses and the ring withholds
counted).  Colour is the assumed light neutral
(245,245,248) named as assumed, eyestack
precedent: bright source px in the iris bbox
prove a white exists, but their median is
shading-tinted skin-white, not a plate colour.
Guards: a speck iris (<20px) has no circle
evidence, no bright px in the iris bbox means
no white evidence, a template clipped under
80% of the iris px would still judge partial,
and an existing eyewhite (covered/partial/
trace) is the eyestack stage's pocket, never
duplicated here.
"""

import json
import os

OVERDRAW_VERSION = 1
COVERED_MIN = 0.50
PARTIAL_MIN = 0.10
EYEWHITE_PRESENT_MIN = 0.80
EYEWHITE_PARTIAL_MIN = 0.30
NECK_LONG_MIN = 0.15  # below-chin height / face height
DISCLAIMER = ("overdraw coverage judged from stored "
              "plate overlap only; coverage says a "
              "hidden plate exists under the occluder, "
              "not that its art is clean or correct")


def _union(layers, pred):
    import numpy as np
    masks = [m for name, m in layers.items() if pred(name)]
    if not masks:
        return None
    return np.logical_or.reduce(masks)


def _coverage(plate, occluder):
    """Share of occluder px the plate also claims."""
    if plate is None or occluder is None \
            or not occluder.any():
        return None
    return round(float((plate & occluder).sum()
                       / occluder.sum()), 3)


def _verdict(coverage):
    if coverage is None:
        return "unanchored"
    if coverage >= COVERED_MIN:
        return "covered"
    if coverage >= PARTIAL_MIN:
        return "partial"
    if coverage > 0:
        return "trace"
    return "absent"


def _row(template, verdict, coverage, plate_px,
         occluder_px, defect, **extra):
    row = {"template": template, "verdict": verdict,
           "coverage": coverage, "plate_px": plate_px,
           "occluder_px": occluder_px, "defect": defect}
    row.update(extra)
    return row


def _px(mask):
    return None if mask is None else int(mask.sum())


def judge_overdraw(result_dir, out_dir):
    """Judge overdraw templates of a stored result.
    Writes overdraw.json and an overlay (occluder px
    with no plate under them, per template colour)
    under ``out_dir``; returns the report dict.  The
    result folder is only read."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": OVERDRAW_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "problems": [], "templates": []}
    try:
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        _write(report, out_dir)
        return report
    source_path = manifest.get("source")
    if not source_path or not os.path.exists(source_path):
        report["problems"].append(
            f"source image missing: {source_path!r}; "
            "overdraw not judged")
        _write(report, out_dir)
        return report
    source = np.array(Image.open(source_path).convert("RGB"))
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) \
                or not layer.get("file"):
            continue
        name = layer.get("name")
        if name in layers:
            report["problems"].append(
                f"{name}: duplicate layer name; keeping "
                "the first plate")
            continue
        try:
            mask = np.array(Image.open(os.path.join(
                result_dir, layer["file"])).convert("RGBA")
            )[:, :, 3] > 10
        except Exception as e:
            report["problems"].append(
                f"{name}: unreadable: {e}")
            continue
        if mask.shape != source.shape[:2]:
            report["problems"].append(
                f"{name}: canvas {mask.shape} != "
                f"source {source.shape[:2]}")
            continue
        layers[name] = mask
    if not layers:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report

    face = layers.get("face")
    front_hair = layers.get("front hair")
    hair_base = _union(
        layers, lambda n: n in ("hair base", "back hair"))
    # Occluder hair excludes the hair base itself: the
    # base is the behind plate, not what covers topwear.
    hair_all = _union(
        layers, lambda n: "hair" in n
        and n != "hair base")
    iris = _union(layers, lambda n: n.startswith("iris"))
    neck = layers.get("neck")
    topwear = _union(
        layers, lambda n: n.startswith("topwear"))
    arm = _union(layers, lambda n: n.startswith("arm"))
    skirt = _union(
        layers, lambda n: "skirt" in n
        or "bottomwear" in n)
    leg = _union(layers, lambda n: n.startswith("leg"))
    footwear = _union(
        layers, lambda n: n.startswith("footwear"))

    gaps = []  # (mask, colour) occluder px with no plate

    def span_restricted(plate, occluder):
        """Occluder px inside the plate's bbox: a leg
        plate need not cover the whole skirt, only the
        skirt strip above its own columns; likewise
        topwear under arms/hair.  Without this the
        denominator punishes correct anatomy."""
        if plate is None or occluder is None \
                or not plate.any():
            return occluder
        rows = np.nonzero(plate.any(axis=1))[0]
        cols = np.nonzero(plate.any(axis=0))[0]
        restricted = np.zeros_like(occluder)
        restricted[rows.min():rows.max() + 1,
                   cols.min():cols.max() + 1] = True
        return occluder & restricted

    def overlap_row(template, plate, occluder, colour,
                    missing_plate, missing_occluder,
                    span=False):
        if plate is None:
            return _row(template, "missing-section", None,
                        None, _px(occluder), missing_plate)
        if occluder is None or not occluder.any():
            return _row(template, "unanchored", None,
                        _px(plate), _px(occluder),
                        missing_occluder)
        if span:
            restricted = span_restricted(plate, occluder)
            if not restricted.any():
                return _row(
                    template, "absent", 0.0, _px(plate),
                    _px(occluder),
                    "plate does not reach under the "
                    "occluder at all; a cutout, moving "
                    "the occluder opens a hole")
            occluder = restricted
        cov = _coverage(plate, occluder)
        gaps.append((occluder & ~plate, colour))
        verdict = _verdict(cov)
        defect = {
            "covered": "hidden plate covers the occluder",
            "partial": "hidden plate covers only part of "
                       "the occluder; moving the occluder "
                       "opens a hole",
            "trace": "only a trace of hidden plate under "
                     "the occluder; effectively a cutout",
            "absent": "no hidden plate under the "
                      "occluder; a cutout, moving the "
                      "occluder opens a hole",
        }[verdict]
        return _row(template, verdict, cov, _px(plate),
                    _px(occluder), defect)

    # 1. Blank face plate to the hairline: face coverage
    # of the bangs zone (front hair above the iris top).
    if front_hair is not None and iris is not None \
            and iris.any():
        iris_top = int(np.nonzero(iris.any(axis=1))[0].min())
        bangs = front_hair.copy()
        bangs[iris_top:, :] = False
    else:
        bangs = None
    report["templates"].append(overlap_row(
        "face-plate-to-hairline", face, bangs,
        (255, 0, 255),
        "no face section; no plate to extend to the "
        "hairline",
        "no iris/front-hair anchor; bangs zone not "
        "placed, coverage not guessed"))

    # 2. Full eyewhites, per side: eyewhite (incl.
    # inpainted) px against the full-circle iris px.
    for side in ("l", "r"):
        ew = _union(layers, lambda n, s=side:
                    n.startswith(f"eyewhite-{s}"))
        ir = _union(layers, lambda n, s=side:
                    n.startswith(f"iris-{s}"))
        if ir is None or not ir.any():
            report["templates"].append(_row(
                f"full-eyewhite-{side}", "unanchored",
                None, _px(ew), _px(ir),
                "no iris section; eyewhite completeness "
                "not judged"))
            continue
        if ew is None or not ew.any():
            report["templates"].append(_row(
                f"full-eyewhite-{side}", "missing-section",
                0.0, 0, _px(ir),
                "no eyewhite section; iris movement "
                "reveals a hole"))
            continue
        ratio = round(float(ew.sum() / ir.sum()), 3)
        verdict = ("covered"
                   if ratio >= EYEWHITE_PRESENT_MIN
                   else "partial"
                   if ratio >= EYEWHITE_PARTIAL_MIN
                   else "trace")
        report["templates"].append(_row(
            f"full-eyewhite-{side}", verdict, ratio,
            _px(ew), _px(ir),
            "eyewhite/iris px ratio; a complete white "
            "surrounds the full-circle iris"
            if verdict == "covered" else
            "eyewhite smaller than the iris it must "
            "surround; iris movement reveals a hole"))

    # 3. Longer neck under the chin, behind the collar.
    if neck is None or not neck.any():
        report["templates"].append(_row(
            "longer-neck", "missing-section", None, 0,
            _px(face), "no neck section; head movement "
            "disconnects at the chin"))
    elif face is None or not face.any():
        report["templates"].append(_row(
            "longer-neck", "unanchored", None, _px(neck),
            None, "no face section; chin line not placed, "
            "neck length not guessed"))
    else:
        face_rows = np.nonzero(face.any(axis=1))[0]
        chin = int(face_rows.max())
        face_h = int(chin - face_rows.min() + 1)
        below = neck.copy()
        below[:chin + 1, :] = False
        below_rows = np.nonzero(below.any(axis=1))[0]
        below_h = int(below_rows.max()
                       - below_rows.min() + 1) \
            if len(below_rows) else 0
        labels, n = ndimage.label(neck, np.ones((3, 3), int))
        largest = int(np.bincount(labels.ravel())[1:].max()) \
            if n else 0
        collar_cov = _coverage(topwear, neck) \
            if topwear is not None else None
        length_ratio = round(below_h / face_h, 3) \
            if face_h else None
        if largest / neck.sum() < 0.5:
            # Stored schoolgirl neck: 32 components,
            # largest 40% -- debris below the chin
            # flatters the length ratio (0.361), so the
            # length is named untrusted, not partial
            # credit for a drawn neck.
            verdict, defect = (
                "partial",
                "neck section is a fragmented debris "
                "field (largest component under half); "
                "below-chin length is debris, not a "
                "drawn longer neck")
        elif below_h == 0:
            verdict, defect = (
                "absent",
                "neck ends at or above the chin; no "
                "hidden length under the jaw")
        elif length_ratio < NECK_LONG_MIN:
            verdict, defect = (
                "partial",
                "neck stub below the chin is short "
                "against face height; head movement "
                "opens a seam")
        elif not collar_cov:
            verdict, defect = (
                "partial",
                "neck extends below the chin but no "
                "topwear covers it; not drawn behind "
                "the collar")
        else:
            verdict, defect = (
                "covered",
                "neck extends below the chin and behind "
                "the collar")
        report["templates"].append(_row(
            "longer-neck", verdict, length_ratio,
            _px(neck), face_h, defect,
            below_chin_px=int(below.sum()),
            below_chin_height=below_h,
            collar_coverage=collar_cov,
            components=int(n),
            largest_component_share=round(
                largest / neck.sum(), 3)))

    # 4-6. Overlap templates.
    report["templates"].append(overlap_row(
        "hair-base-under-front-hair", hair_base, front_hair,
        (0, 255, 255),
        "no hair base/back hair section under the "
        "front hair",
        "no front hair section; nothing occludes the "
        "hair base"))
    report["templates"].append(overlap_row(
        "topwear-under-arms", topwear, arm, (255, 165, 0),
        "no topwear section under the arms",
        "no arm section; nothing occludes the topwear",
        span=True))
    report["templates"].append(overlap_row(
        "topwear-under-hair", topwear, hair_all,
        (255, 255, 0),
        "no topwear section under the hair",
        "no hair section; nothing occludes the topwear",
        span=True))
    report["templates"].append(overlap_row(
        "legs-under-skirt", leg, skirt, (0, 255, 0),
        "no leg section under the skirt",
        "no skirt/bottomwear section; nothing occludes "
        "the legs", span=True))
    report["templates"].append(overlap_row(
        "legs-under-footwear", leg, footwear, (0, 128, 255),
        "no leg section under the footwear",
        "no footwear section; nothing occludes the legs",
        span=True))

    counts = {}
    for row in report["templates"]:
        counts[row["verdict"]] = counts.get(
            row["verdict"], 0) + 1
    report["verdict_counts"] = dict(sorted(counts.items()))

    overlay = (source.astype(np.float64) * 0.45).astype(
        np.uint8)
    for mask, colour in gaps:
        overlay[mask] = colour
    Image.fromarray(overlay).save(
        os.path.join(out_dir, "overdraw_overlay.png"))
    _write(report, out_dir)
    return report


def apply_hair_base_overdraw(result_dir):
    """Draw the hair base under the front hair.

    Behind ``--clean-overdraw-hairbase`` (default off,
    cycle 5334 wiring of the 5333 judge, queue item 5
    step 2).  The judge runs into a temp dir first; a
    judge problem, a receiver/front-hair plate canvas
    mismatch, or a missing plate file applies NOTHING
    (everything validated before the plate is written).
    New px are front-hair px the receiver (``hair
    base``, else ``back hair``) does not claim and
    that sit within 7% of canvas height of it, filled
    with the nearest existing receiver px's colour at
    full alpha -- own-palette propagation, flat, no
    strand line redrawn, a redrawn proposal not
    recovered art.  Farther px withhold counted
    (``too-far-from-base``); covered / missing-section
    / unanchored verdicts draw nothing, counted.
    Returns a summary dict; ``applied`` False means no
    file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    summary = {"applied": False,
               "template": "hair-base-under-front-hair",
               "verdict_before": None,
               "coverage_before": None,
               "coverage_after": None,
               "receiver": None, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "problems": [], "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        row = next((r for r in report["templates"]
                    if r["template"]
                    == "hair-base-under-front-hair"), None)
        if row is None:
            summary["problems"].append(
                "judge returned no hair-base template; "
                "applying nothing")
            return summary
        summary["verdict_before"] = row["verdict"]
        summary["coverage_before"] = row["coverage"]
        summary["coverage_after"] = row["coverage"]
        if row["verdict"] in ("covered", "missing-section",
                              "unanchored"):
            n = row["occluder_px"] or 0
            if row["verdict"] != "covered" and n:
                summary["withheld_px"] = n
                summary["withheld"][row["verdict"]] = n
                summary["defects"].append(
                    f"{n} front-hair px withheld "
                    f"({row['verdict']}) -- no hair base "
                    "drawn, hole kept and named")
            summary["applied"] = True
            return summary
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        receiver = ("hair base" if "hair base" in files
                    else "back hair" if "back hair" in files
                    else None)
        if receiver is None or "front hair" not in files:
            summary["problems"].append(
                "receiver/front-hair layer missing from "
                "manifest despite judged gap; applying "
                "nothing")
            return summary
        summary["receiver"] = receiver
        plate = np.array(Image.open(os.path.join(
            result_dir, files[receiver])).convert("RGBA"))
        front = np.array(Image.open(os.path.join(
            result_dir, files["front hair"])).convert("RGBA"))
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        if plate.shape[:2] != source.shape[:2] \
                or front.shape[:2] != source.shape[:2]:
            summary["problems"].append(
                f"plate canvas {plate.shape[:2]}/"
                f"{front.shape[:2]} != source "
                f"{source.shape[:2]}; applying nothing")
            return summary
        have = plate[:, :, 3] > 10
        gap = (front[:, :, 3] > 10) & ~have
        cap = max(16.0, 0.07 * source.shape[0])
        dist, inds = ndimage.distance_transform_edt(
            ~have, return_indices=True)
        draw = gap & (dist <= cap)
        far = gap & ~draw
        if far.any():
            n = int(far.sum())
            summary["withheld_px"] += n
            summary["withheld"]["too-far-from-base"] = n
            summary["defects"].append(
                f"{n} front-hair px withheld "
                f"(too-far-from-base, >{cap:.0f}px) -- "
                "far-flung front-hair mass not painted "
                "over, hole kept and named; cap is "
                "measured from the plate as found, so "
                "repeated applies would creep -- split "
                "applies once")
        if draw.any():
            ys, xs = np.nonzero(draw)
            plate[ys, xs, :3] = plate[inds[0][ys, xs],
                                       inds[1][ys, xs], :3]
            plate[ys, xs, 3] = 255
            Image.fromarray(plate).save(os.path.join(
                result_dir, files[receiver]))
            summary["drawn_px"] = int(draw.sum())
            # Refresh the receiver's manifest record so
            # QA's structural gate does not flag the
            # intentional growth as manifest/PNG drift.
            for layer in manifest.get("layers") or []:
                if isinstance(layer, dict) \
                        and layer.get("name") == receiver:
                    ys, xs = np.nonzero(plate[:, :, 3] > 10)
                    if "pixels" in layer:
                        layer["pixels"] = int(len(xs))
                    if "bbox" in layer and len(xs):
                        layer["bbox"] = [int(xs.min()),
                                         int(ys.min()),
                                         int(xs.max()) + 1,
                                         int(ys.max()) + 1]
            with open(os.path.join(result_dir,
                                   "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            summary["defects"].append(
                "drawn plate is flat nearest-colour "
                "propagation of the part's own palette; "
                "no strand line redrawn, not polished")
        front_px = int((front[:, :, 3] > 10).sum())
        if front_px:
            # Judge coverage is over hair base + back
            # hair union; mirror it after the draw.
            union = plate[:, :, 3] > 10
            other = ("back hair" if receiver == "hair base"
                     else None)
            if other and other in files:
                union = union | (np.array(Image.open(
                    os.path.join(result_dir, files[other])
                ).convert("RGBA"))[:, :, 3] > 10)
            summary["coverage_after"] = round(
                float((union
                       & (front[:, :, 3] > 10)).sum()
                      / front_px), 3)
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def head_plate_silhouette(face, hair):
    """Head-shaped blank-plate silhouette from the character.

    John 2026-12-24: "with clean face plate, it should
    resemble the head and size of the head of the
    character" -- never a fixed generic oval.  Crown and
    temple width derive from the hair mass, chin/jaw from
    the face section: per row the half-width is the wider
    of the face's own half-width and 92% of the hair's
    half-width (plate sits just inside the hair), tapering
    to the face's chin row; rows above the face top round
    over the crown inside the hair bounds.  ``face`` and
    ``hair`` are boolean masks, same shape.  Returns a
    boolean mask, or None when either anchor is empty.
    """
    import numpy as np

    face = np.asarray(face, dtype=bool)
    hair = np.asarray(hair, dtype=bool)
    if face.shape != hair.shape or not face.any() \
            or not hair.any():
        return None
    fy, fx = np.nonzero(face)
    hy, hx = np.nonzero(hair)
    chin, face_top = int(fy.max()), int(fy.min())
    crown = int(hy.min()) + max(
        1, round(0.04 * (chin - int(hy.min()))))
    if crown >= chin:
        return None
    cx = (fx.min() + fx.max()) / 2.0
    out = np.zeros_like(face)
    for y in range(crown, chin + 1):
        fcols = np.nonzero(face[y])[0]
        hcols = np.nonzero(hair[y])[0]
        f_hw = (max(abs(fcols.min() - cx),
                    abs(fcols.max() - cx))
                if len(fcols) else 0.0)
        h_hw = (0.92 * max(abs(hcols.min() - cx),
                           abs(hcols.max() - cx))
                if len(hcols) else 0.0)
        hw = max(f_hw, h_hw)
        if y < face_top:
            # Crown round-over inside the hair bounds.
            t = (y - crown) / max(face_top - crown, 1)
            hw *= (0.55 + 0.45 * t)
        if y > chin - 0.18 * (chin - crown):
            # Jaw taper to the character's own chin.
            t = (chin - y) / max(
                0.18 * (chin - crown), 1)
            hw *= (0.35 + 0.65 * t)
        if hw < 1:
            continue
        x0 = max(0, int(round(cx - hw)))
        x1 = min(face.shape[1] - 1, int(round(cx + hw)))
        out[y, x0:x1 + 1] = True
    return out if out.any() else None



def apply_face_hairline_overdraw(result_dir):
    """Draw the blank face plate up to the hairline.

    Behind ``--clean-overdraw-face`` (default off,
    cycle 5335 wiring of the 5333 judge, queue item 5
    step 3).  The judge runs into a temp dir first; a
    judge problem or a plate canvas mismatch applies
    NOTHING.  New px are bangs-zone px (front hair
    above the iris top) the face plate does not claim,
    filled with the nearest existing face px's colour
    at full alpha -- own-palette propagation, flat, no
    hairline line redrawn.  Withholds counted, one
    reason per px in priority order:
    ``outside-face-span`` (side-lock px beside the
    cheek, outside the face's column span),
    ``too-far-from-face`` (>7% of canvas height from
    the plate, mirroring step 2), ``colour-outlier``
    (nearest plate colour >60 from the plate median
    -- a baked feature/line colour, not skin).
    Covered / missing-section / unanchored verdicts
    draw nothing, counted.  Returns a summary dict;
    ``applied`` False means no file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    summary = {"applied": False,
               "template": "face-plate-to-hairline",
               "verdict_before": None,
               "coverage_before": None,
               "coverage_after": None,
               "receiver": None, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "problems": [], "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        row = next((r for r in report["templates"]
                    if r["template"]
                    == "face-plate-to-hairline"), None)
        if row is None:
            summary["problems"].append(
                "judge returned no face-plate template; "
                "applying nothing")
            return summary
        summary["verdict_before"] = row["verdict"]
        summary["coverage_before"] = row["coverage"]
        summary["coverage_after"] = row["coverage"]
        if row["verdict"] in ("covered", "missing-section",
                              "unanchored"):
            n = row["occluder_px"] or 0
            if row["verdict"] != "covered" and n:
                summary["withheld_px"] = n
                summary["withheld"][row["verdict"]] = n
                summary["defects"].append(
                    f"{n} bangs px withheld "
                    f"({row['verdict']}) -- no face plate "
                    "drawn to the hairline, hole kept "
                    "and named")
            summary["applied"] = True
            return summary
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        iris_files = [fn for name, fn in files.items()
                      if name and name.startswith("iris")]
        if "face" not in files \
                or "front hair" not in files \
                or not iris_files:
            summary["problems"].append(
                "face/front-hair/iris layer missing from "
                "manifest despite judged gap; applying "
                "nothing")
            return summary
        summary["receiver"] = "face"
        plate = np.array(Image.open(os.path.join(
            result_dir, files["face"])).convert("RGBA"))
        front = np.array(Image.open(os.path.join(
            result_dir, files["front hair"])).convert("RGBA"))
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        iris = np.zeros(source.shape[:2], dtype=bool)
        for fn in iris_files:
            im = np.array(Image.open(os.path.join(
                result_dir, fn)).convert("RGBA"))
            if im.shape[:2] != source.shape[:2]:
                summary["problems"].append(
                    f"iris canvas {im.shape[:2]} != source "
                    f"{source.shape[:2]}; applying nothing")
                return summary
            iris |= im[:, :, 3] > 10
        if plate.shape[:2] != source.shape[:2] \
                or front.shape[:2] != source.shape[:2] \
                or not iris.any():
            summary["problems"].append(
                f"plate canvas {plate.shape[:2]}/"
                f"{front.shape[:2]} != source "
                f"{source.shape[:2]} or empty iris; "
                "applying nothing")
            return summary
        have = plate[:, :, 3] > 10
        iris_top = int(np.nonzero(iris.any(axis=1))[0].min())
        bangs = front[:, :, 3] > 10
        bangs[iris_top:, :] = False
        gap = bangs & ~have
        face_cols = np.nonzero(have.any(axis=0))[0]
        in_span = np.zeros_like(gap)
        in_span[:, face_cols.min():face_cols.max() + 1] = True
        # Plate must resemble this head: constrain the
        # draw to the head silhouette derived from the
        # face + hair bounds, not the face column span
        # alone (John 2026-12-24).
        silhouette = head_plate_silhouette(
            have, front[:, :, 3] > 10)
        if silhouette is not None:
            in_span &= silhouette
        cap = max(16.0, 0.07 * source.shape[0])
        dist, inds = ndimage.distance_transform_edt(
            ~have, return_indices=True)
        median = np.median(
            plate[have][:, :3].astype(np.float64), axis=0)
        ys, xs = np.nonzero(gap)
        nearest = plate[inds[0][ys, xs],
                        inds[1][ys, xs], :3].astype(np.float64)
        colour_dist = np.sqrt(
            ((nearest - median) ** 2).sum(axis=1))
        outlier = np.zeros_like(gap)
        outlier[ys[colour_dist > 60], xs[colour_dist > 60]] \
            = True
        reasons = [
            ("outside-face-span", gap & ~in_span,
             "side-lock px beside the cheek not painted "
             "skin"),
            ("too-far-from-face",
             gap & in_span & (dist > cap),
             f"far-flung bangs px >{cap:.0f}px from the "
             "plate not painted over; cap is measured "
             "from the plate as found, so repeated "
             "applies would creep -- split applies once"),
            ("colour-outlier",
             gap & in_span & (dist <= cap) & outlier,
             "nearest plate colour is a baked feature/"
             "line colour, not skin; not painted on "
             "the forehead"),
        ]
        withheld_mask = np.zeros_like(gap)
        for reason, mask, note in reasons:
            if mask.any():
                n = int(mask.sum())
                withheld_mask |= mask
                summary["withheld_px"] += n
                summary["withheld"][reason] = n
                summary["defects"].append(
                    f"{n} bangs px withheld ({reason}) -- "
                    f"{note}, hole kept and named")
        draw = gap & ~withheld_mask
        if draw.any():
            ys, xs = np.nonzero(draw)
            plate[ys, xs, :3] = plate[inds[0][ys, xs],
                                       inds[1][ys, xs], :3]
            plate[ys, xs, 3] = 255
            Image.fromarray(plate).save(os.path.join(
                result_dir, files["face"]))
            summary["drawn_px"] = int(draw.sum())
            for layer in manifest.get("layers") or []:
                if isinstance(layer, dict) \
                        and layer.get("name") == "face":
                    ys, xs = np.nonzero(plate[:, :, 3] > 10)
                    if "pixels" in layer:
                        layer["pixels"] = int(len(xs))
                    if "bbox" in layer and len(xs):
                        layer["bbox"] = [int(xs.min()),
                                         int(ys.min()),
                                         int(xs.max()) + 1,
                                         int(ys.max()) + 1]
            with open(os.path.join(result_dir,
                                   "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            summary["defects"].append(
                "drawn forehead is flat nearest-colour "
                "propagation of the plate's own palette; "
                "no hairline line redrawn, not polished")
        bangs_px = int(bangs.sum())
        if bangs_px:
            summary["coverage_after"] = round(
                float(((plate[:, :, 3] > 10) & bangs).sum()
                      / bangs_px), 3)
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


NECK_TARGET_RATIO = 0.25  # below-chin height / face height


def apply_neck_overdraw(result_dir):
    """Draw the neck longer under the chin, behind
    the collar.

    Behind ``--clean-overdraw-neck`` (default off,
    cycle 5336 wiring of the 5333 judge, queue item
    5 step 4).  The judge runs into a temp dir
    first; a judge problem or a plate canvas
    mismatch applies NOTHING.  The extension zone
    is the rows below the chin down to
    ``NECK_TARGET_RATIO`` of face height, in the
    columns the neck's largest component occupies
    (the column profile as found -- the neck is
    lengthened, never widened).  New px are zone
    px the neck does not claim, filled with the
    nearest existing neck px's colour at full
    alpha -- own-palette propagation, flat, no
    jaw/collar line redrawn.  Withholds counted,
    one reason per px in priority order:
    ``fragmented-neck`` (largest component under
    half the section -- debris, not a column; the
    whole extension withholds, mirroring the
    judge's length guard), ``not-behind-collar``
    (no topwear covers the px, so the neck there
    would be visible art, not a hidden plate),
    ``colour-outlier`` (nearest neck colour >60
    from the largest component's median -- a baked
    foreign colour, not skin).  Covered /
    missing-section / unanchored verdicts draw
    nothing; for those the withheld count is 0
    because the judge's occluder figure for this
    template is a face height, not a px count, and
    inventing a px figure would be accounting, not
    measurement.  ``coverage_before/after`` are the
    judge's below-chin length ratios.  Returns a
    summary dict; ``applied`` False means no file
    was modified."""
    import math
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    summary = {"applied": False,
               "template": "longer-neck",
               "verdict_before": None,
               "coverage_before": None,
               "coverage_after": None,
               "receiver": None, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "problems": [], "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        row = next((r for r in report["templates"]
                    if r["template"] == "longer-neck"),
                   None)
        if row is None:
            summary["problems"].append(
                "judge returned no longer-neck template; "
                "applying nothing")
            return summary
        summary["verdict_before"] = row["verdict"]
        summary["coverage_before"] = row["coverage"]
        summary["coverage_after"] = row["coverage"]
        if row["verdict"] in ("covered", "missing-section",
                              "unanchored"):
            if row["verdict"] != "covered":
                summary["defects"].append(
                    f"neck extension withheld "
                    f"({row['verdict']}) -- no longer neck "
                    "drawn, hole kept and named")
            summary["applied"] = True
            return summary
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        if "neck" not in files or "face" not in files:
            summary["problems"].append(
                "neck/face layer missing from manifest "
                "despite judged gap; applying nothing")
            return summary
        summary["receiver"] = "neck"
        plate = np.array(Image.open(os.path.join(
            result_dir, files["neck"])).convert("RGBA"))
        face_im = np.array(Image.open(os.path.join(
            result_dir, files["face"])).convert("RGBA"))
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        topwear = np.zeros(source.shape[:2], dtype=bool)
        for name, fn in files.items():
            if not (name and name.startswith("topwear")):
                continue
            im = np.array(Image.open(os.path.join(
                result_dir, fn)).convert("RGBA"))
            if im.shape[:2] != source.shape[:2]:
                summary["problems"].append(
                    f"topwear canvas {im.shape[:2]} != "
                    f"source {source.shape[:2]}; applying "
                    "nothing")
                return summary
            topwear |= im[:, :, 3] > 10
        have = plate[:, :, 3] > 10
        face = face_im[:, :, 3] > 10
        if plate.shape[:2] != source.shape[:2] \
                or face_im.shape[:2] != source.shape[:2] \
                or not have.any() or not face.any():
            summary["problems"].append(
                f"plate canvas {plate.shape[:2]}/"
                f"{face_im.shape[:2]} != source "
                f"{source.shape[:2]} or empty neck/face; "
                "applying nothing")
            return summary
        face_rows = np.nonzero(face.any(axis=1))[0]
        chin = int(face_rows.max())
        face_h = int(chin - face_rows.min() + 1)
        target_bottom = chin + int(math.ceil(
            NECK_TARGET_RATIO * face_h))
        labels, n = ndimage.label(have, np.ones((3, 3), int))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = labels == int(sizes.argmax())
        largest_share = float(sizes.max() / have.sum())
        cols = np.nonzero(largest.any(axis=0))[0]
        zone = np.zeros_like(have)
        zone[chin + 1:target_bottom + 1, :] = True
        col_mask = np.zeros_like(have)
        col_mask[:, cols] = True
        zone &= col_mask
        gap = zone & ~have
        dist, inds = ndimage.distance_transform_edt(
            ~have, return_indices=True)
        median = np.median(
            plate[largest][:, :3].astype(np.float64), axis=0)
        ys, xs = np.nonzero(gap)
        nearest = plate[inds[0][ys, xs],
                        inds[1][ys, xs], :3].astype(np.float64)
        colour_dist = np.sqrt(
            ((nearest - median) ** 2).sum(axis=1))
        outlier = np.zeros_like(gap)
        outlier[ys[colour_dist > 60],
                xs[colour_dist > 60]] = True
        if largest_share < 0.5:
            reasons = [
                ("fragmented-neck", gap,
                 f"largest neck component is "
                 f"{largest_share:.0%} of the section "
                 f"({n} components) -- debris, not a "
                 "neck column; growing it would fake a "
                 "neck")]
        else:
            reasons = [
                ("not-behind-collar", gap & ~topwear,
                 "no topwear covers the px; the neck "
                 "there would be visible art, not a "
                 "hidden plate"),
                ("colour-outlier",
                 gap & topwear & outlier,
                 "nearest neck colour is a baked "
                 "foreign colour, not skin; not painted "
                 "behind the collar"),
            ]
        withheld_mask = np.zeros_like(gap)
        for reason, mask, note in reasons:
            if mask.any():
                cnt = int(mask.sum())
                withheld_mask |= mask
                summary["withheld_px"] += cnt
                summary["withheld"][reason] = cnt
                summary["defects"].append(
                    f"{cnt} neck-extension px withheld "
                    f"({reason}) -- {note}, hole kept "
                    "and named")
        draw = gap & ~withheld_mask
        if draw.any():
            ys, xs = np.nonzero(draw)
            plate[ys, xs, :3] = plate[inds[0][ys, xs],
                                       inds[1][ys, xs], :3]
            plate[ys, xs, 3] = 255
            Image.fromarray(plate).save(os.path.join(
                result_dir, files["neck"]))
            summary["drawn_px"] = int(draw.sum())
            for layer in manifest.get("layers") or []:
                if isinstance(layer, dict) \
                        and layer.get("name") == "neck":
                    ys, xs = np.nonzero(plate[:, :, 3] > 10)
                    if "pixels" in layer:
                        layer["pixels"] = int(len(xs))
                    if "bbox" in layer and len(xs):
                        layer["bbox"] = [int(xs.min()),
                                         int(ys.min()),
                                         int(xs.max()) + 1,
                                         int(ys.max()) + 1]
            with open(os.path.join(result_dir,
                                   "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            summary["defects"].append(
                "drawn neck extension is flat "
                "nearest-colour propagation of the "
                "plate's own palette in the column "
                "profile as found; no jaw/collar line "
                "redrawn, not polished")
        below = plate[:, :, 3] > 10
        below[:chin + 1, :] = False
        below_rows = np.nonzero(below.any(axis=1))[0]
        below_h = int(below_rows.max()
                      - below_rows.min() + 1) \
            if len(below_rows) else 0
        summary["coverage_after"] = round(
            below_h / face_h, 3) if face_h else None
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def apply_legs_overdraw(result_dir):
    """Draw each leg under the skirt and its footwear.

    Behind ``--clean-overdraw-legs`` (default off,
    cycle 5337 wiring of the 5333 judge, queue item
    5 step 5).  The judge runs into a temp dir
    first; a judge problem or a plate canvas
    mismatch applies NOTHING (every plate validated
    and every draw computed before any file is
    written).  Per side, the receiver is ``leg-l`` /
    ``leg-r``; skirt px inside the column profile of
    the largest component's top band (the thigh
    column as found -- lengthened, never widened)
    and own-footwear px inside the bottom-band
    profile are drawn in nearest own-plate colours.
    Withholds counted, one reason per px in priority
    order: ``fragmented-leg`` (largest component
    under half -- debris/fused mass, whole gap
    withheld), ``claimed-by-other-leg`` (the other
    leg already owns the px; drawing it here would
    double-cover), ``too-far-from-leg`` (>7% of
    canvas height, mirroring steps 2/3 -- the far
    thigh under a long skirt stays a named hole),
    ``colour-outlier`` (nearest leg colour >60 from
    the largest component's median),
    ``disconnected-from-leg`` (drawn islands cut off
    from the plate by withheld px), and
    ``gap-dwarfs-receiver`` (the remaining draw is
    larger than the receiver plate itself -- a
    fused occluder mass, not a shoe/skirt strip;
    withheld whole).  A missing leg side or missing
    occluder draws nothing, named.  Coverage
    before/after mirror the judge's span-restricted
    denominator as found, so extension above the
    original leg bbox does not inflate it; drawn_px
    is the measure.  Returns a summary dict;
    ``applied`` False means no file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    summary = {"applied": False,
               "template": "legs-under-skirt+footwear",
               "verdict_before": {},
               "coverage_before": {},
               "coverage_after": {},
               "receiver": None, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "per_side": {}, "problems": [],
               "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        rows = {r["template"]: r
                for r in report["templates"]}
        for template in ("legs-under-skirt",
                         "legs-under-footwear"):
            row = rows.get(template)
            if row is None:
                summary["problems"].append(
                    f"judge returned no {template} "
                    "template; applying nothing")
                return summary
            summary["verdict_before"][template] = \
                row["verdict"]
            summary["coverage_before"][template] = \
                row["coverage"]
            summary["coverage_after"][template] = \
                row["coverage"]
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        shape = source.shape[:2]

        def load(name):
            im = np.array(Image.open(os.path.join(
                result_dir, files[name])).convert("RGBA"))
            if im.shape[:2] != shape:
                summary["problems"].append(
                    f"{name} canvas {im.shape[:2]} != "
                    f"source {shape}; applying nothing")
                return None
            return im

        def union(pred):
            mask = np.zeros(shape, dtype=bool)
            for name in files:
                if not (name and pred(name)):
                    continue
                im = load(name)
                if im is None:
                    return None
                mask |= im[:, :, 3] > 10
            return mask

        skirt = union(lambda n: "skirt" in n
                      or "bottomwear" in n)
        if skirt is None:
            return summary
        plates, leg_masks = {}, {}
        for side in ("l", "r"):
            name = f"leg-{side}"
            if name in files:
                plates[name] = load(name)
                if plates[name] is None:
                    return summary
                leg_masks[side] = plates[name][:, :, 3] > 10
        if not plates:
            summary["defects"].append(
                "no leg-l/leg-r section; no leg drawn "
                "under skirt/footwear, hole kept and "
                "named")
            summary["applied"] = True
            return summary
        summary["receiver"] = "+".join(sorted(plates))
        cap = max(16.0, 0.07 * shape[0])
        # Judge span-restricted denominators as found,
        # for honest coverage_after.
        leg_union = np.logical_or.reduce(
            list(leg_masks.values()))
        restricted = {}
        if leg_union.any():
            rows_i = np.nonzero(leg_union.any(axis=1))[0]
            cols_i = np.nonzero(leg_union.any(axis=0))[0]
            bbox = np.zeros(shape, dtype=bool)
            bbox[rows_i.min():rows_i.max() + 1,
                 cols_i.min():cols_i.max() + 1] = True
            fw_union = union(
                lambda n: n.startswith("footwear"))
            if fw_union is None:
                return summary
            restricted = {
                "legs-under-skirt": skirt & bbox,
                "legs-under-footwear": fw_union & bbox}
        draws = {}  # receiver name -> (draw mask, inds)
        for side in ("l", "r"):
            name = f"leg-{side}"
            if name not in plates:
                summary["defects"].append(
                    f"{name} missing; that side's leg "
                    "not drawn under skirt/footwear, "
                    "hole kept and named")
                continue
            plate = plates[name]
            have = leg_masks[side]
            other = leg_masks.get(
                "r" if side == "l" else "l",
                np.zeros(shape, dtype=bool))
            side_rec = {"drawn_px": 0, "withheld": {}}
            summary["per_side"][name] = side_rec
            if not have.any():
                summary["defects"].append(
                    f"{name} plate is empty; nothing "
                    "drawn, hole kept and named")
                continue
            labels, ncomp = ndimage.label(
                have, np.ones((3, 3), int))
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            largest = labels == int(sizes.argmax())
            largest_share = float(sizes.max() / have.sum())
            ys, _xs = np.nonzero(largest)
            band = max(4, int(0.1 * (ys.max() - ys.min()
                                     + 1)))
            top_cols = np.nonzero(
                largest[ys.min():ys.min() + band]
                .any(axis=0))[0]
            bot_cols = np.nonzero(
                largest[ys.max() - band + 1:ys.max() + 1]
                .any(axis=0))[0]
            footwear = union(
                lambda n, s=side:
                n.startswith(f"footwear-{s}"))
            if footwear is None:
                return summary
            dist, inds = ndimage.distance_transform_edt(
                ~have, return_indices=True)
            median = np.median(
                plate[largest][:, :3].astype(np.float64),
                axis=0)
            draw_all = np.zeros(shape, dtype=bool)
            for occ_name, occ, cols in (
                    ("skirt", skirt, top_cols),
                    ("footwear", footwear, bot_cols)):
                if not occ.any():
                    summary["defects"].append(
                        f"{name}: no {occ_name} section; "
                        f"leg not drawn under it, hole "
                        "kept and named")
                    continue
                col_mask = np.zeros(shape, dtype=bool)
                col_mask[:, cols] = True
                gap = occ & col_mask & ~have & ~draw_all
                if not gap.any():
                    continue
                gy, gx = np.nonzero(gap)
                nearest = plate[inds[0][gy, gx],
                                inds[1][gy, gx], :3] \
                    .astype(np.float64)
                colour_dist = np.sqrt(
                    ((nearest - median) ** 2).sum(axis=1))
                outlier = np.zeros(shape, dtype=bool)
                outlier[gy[colour_dist > 60],
                        gx[colour_dist > 60]] = True
                if largest_share < 0.5:
                    reasons = [(
                        "fragmented-leg", gap,
                        f"largest leg component is "
                        f"{largest_share:.0%} of the "
                        f"section ({ncomp} components) "
                        "-- debris/fused mass, not a "
                        "leg column")]
                else:
                    reasons = [
                        ("claimed-by-other-leg",
                         gap & other,
                         "the other leg already owns "
                         "the px; drawing it here "
                         "would double-cover"),
                        ("too-far-from-leg",
                         gap & ~other & (dist > cap),
                         f"occluder px >{cap:.0f}px "
                         "from the leg plate not "
                         "painted over; cap is "
                         "measured from the plate as "
                         "found, so repeated applies "
                         "would creep -- split applies "
                         "once"),
                        ("colour-outlier",
                         gap & ~other & (dist <= cap)
                         & outlier,
                         "nearest leg colour is a "
                         "baked foreign colour, not "
                         "leg; not painted under the "
                         f"{occ_name}"),
                    ]
                withheld_mask = np.zeros(shape, dtype=bool)
                for reason, mask, note in reasons:
                    if mask.any():
                        cnt = int(mask.sum())
                        withheld_mask |= mask
                        summary["withheld_px"] += cnt
                        summary["withheld"][reason] = \
                            summary["withheld"].get(
                                reason, 0) + cnt
                        side_rec["withheld"][reason] = \
                            side_rec["withheld"].get(
                                reason, 0) + cnt
                        summary["defects"].append(
                            f"{name} under {occ_name}: "
                            f"{cnt}px withheld "
                            f"({reason}) -- {note}, hole "
                            "kept and named")
                draw = gap & ~withheld_mask
                if draw.any():
                    # Only px connected to the leg plate
                    # (through other drawn px) are a
                    # lengthened leg; islands separated
                    # by withheld/outlier px would float
                    # when the occluder moves (full-body
                    # stored measurement: drawn islands
                    # took leg-l to 21 components, QA
                    # 7->8).
                    dlab, _dn = ndimage.label(
                        draw, np.ones((3, 3), int))
                    # Adjacent to the LARGEST component,
                    # not any plate px: full-body drawn
                    # thigh touched only a 37px scrap
                    # above the leg top and still shipped
                    # as a separate component.
                    near = ndimage.binary_dilation(
                        largest, np.ones((3, 3), bool))
                    keep_ids = set(np.unique(
                        dlab[near & draw]).tolist()) - {0}
                    connected = np.isin(
                        dlab, list(keep_ids)) if keep_ids \
                        else np.zeros(shape, dtype=bool)
                    islands = draw & ~connected
                    if islands.any():
                        cnt = int(islands.sum())
                        summary["withheld_px"] += cnt
                        summary["withheld"][
                            "disconnected-from-leg"] = \
                            summary["withheld"].get(
                                "disconnected-from-leg",
                                0) + cnt
                        side_rec["withheld"][
                            "disconnected-from-leg"] = \
                            side_rec["withheld"].get(
                                "disconnected-from-leg",
                                0) + cnt
                        summary["defects"].append(
                            f"{name} under {occ_name}: "
                            f"{cnt}px withheld "
                            "(disconnected-from-leg) -- "
                            "drawn islands separated from "
                            "the leg plate by withheld px "
                            "would float when the "
                            f"{occ_name} moves, hole kept "
                            "and named")
                    draw = connected
                if draw.any() and int(draw.sum()) \
                        > int(have.sum()):
                    cnt = int(draw.sum())
                    summary["withheld_px"] += cnt
                    summary["withheld"][
                        "gap-dwarfs-receiver"] = \
                        summary["withheld"].get(
                            "gap-dwarfs-receiver", 0) + cnt
                    side_rec["withheld"][
                        "gap-dwarfs-receiver"] = \
                        side_rec["withheld"].get(
                            "gap-dwarfs-receiver", 0) + cnt
                    summary["defects"].append(
                        f"{name} under {occ_name}: "
                        f"{cnt}px withheld "
                        "(gap-dwarfs-receiver) -- draw "
                        f"larger than the {int(have.sum())}"
                        "px receiver; fused occluder "
                        "mass, not a hidden leg strip, "
                        "hole kept and named")
                    draw = np.zeros(shape, dtype=bool)
                draw_all |= draw
            if draw_all.any():
                draws[name] = (draw_all, inds)
                side_rec["drawn_px"] = int(draw_all.sum())
                summary["drawn_px"] += int(draw_all.sum())
        # All validation/computation done; now write.
        for name, (draw, inds) in draws.items():
            plate = plates[name]
            ys, xs = np.nonzero(draw)
            plate[ys, xs, :3] = plate[inds[0][ys, xs],
                                      inds[1][ys, xs], :3]
            plate[ys, xs, 3] = 255
            Image.fromarray(plate).save(os.path.join(
                result_dir, files[name]))
            for layer in manifest.get("layers") or []:
                if isinstance(layer, dict) \
                        and layer.get("name") == name:
                    ys, xs = np.nonzero(plate[:, :, 3] > 10)
                    if "pixels" in layer:
                        layer["pixels"] = int(len(xs))
                    if "bbox" in layer and len(xs):
                        layer["bbox"] = [int(xs.min()),
                                         int(ys.min()),
                                         int(xs.max()) + 1,
                                         int(ys.max()) + 1]
        if draws:
            with open(os.path.join(result_dir,
                                   "manifest.json"),
                      "w") as f:
                json.dump(manifest, f, indent=2)
            summary["defects"].append(
                "drawn leg extensions are flat "
                "nearest-colour propagation of each "
                "plate's own palette in its column "
                "profile as found; no thigh/shin line "
                "redrawn, far thigh under a long "
                "skirt remains withheld, not polished")
        updated = leg_union.copy()
        for plate in plates.values():
            updated |= plate[:, :, 3] > 10
        for template, occ in restricted.items():
            if occ.any():
                summary["coverage_after"][template] = \
                    round(float((updated & occ).sum()
                                / occ.sum()), 3)
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TORSO_ROW_MIN = 0.30  # row width / widest row width


def apply_topwear_arms_overdraw(result_dir):
    """Draw the topwear plate under arms over the torso.

    Behind ``--clean-overdraw-topwear`` (default off,
    cycle 5338 wiring of the 5333 judge, queue item
    5 step 6).  The judge runs into a temp dir
    first; a judge problem or a plate canvas
    mismatch applies NOTHING (every plate validated
    and the draw computed before any file is
    written).  The receiver is the ``topwear`` base
    plate; new px are arm px no topwear section
    claims that lie in the row interior of the
    receiver's largest component (receiver px on
    both sides in the row) on torso rows (row width
    at least ``TORSO_ROW_MIN`` of the widest row),
    filled with the nearest existing receiver px's
    colour at full alpha -- own-palette propagation,
    flat, no garment line redrawn.  Withholds
    counted, one reason per px in priority order:
    ``fragmented-topwear`` (largest component under
    half -- debris/fused mass, whole gap withheld),
    ``outside-torso-span`` (arm px with no receiver
    px on both sides in the row -- a forearm beside
    the torso has no garment behind it),
    ``outside-torso-rows`` (interior px on sliver
    rows where the receiver is a hem/debris tail,
    not torso), ``too-far-from-topwear`` (>7% of
    canvas height, mirroring steps 2/3/5),
    ``colour-outlier`` (nearest receiver colour
    >60 from the largest component's median), and
    ``disconnected-from-topwear`` (drawn islands
    cut off from the largest component by withheld
    px).  A missing topwear base or missing arm
    section draws nothing, named.  Coverage
    before/after mirror the judge's span-restricted
    denominator as found; drawn_px is the measure.
    Returns a summary dict; ``applied`` False means
    no file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    summary = {"applied": False,
               "template": "topwear-under-arms",
               "verdict_before": None,
               "coverage_before": None,
               "coverage_after": None,
               "receiver": None, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "problems": [], "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        row = next((r for r in report["templates"]
                    if r["template"]
                    == "topwear-under-arms"), None)
        if row is None:
            summary["problems"].append(
                "judge returned no topwear-under-arms "
                "template; applying nothing")
            return summary
        summary["verdict_before"] = row["verdict"]
        summary["coverage_before"] = row["coverage"]
        summary["coverage_after"] = row["coverage"]
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        shape = source.shape[:2]

        def load(name):
            im = np.array(Image.open(os.path.join(
                result_dir, files[name])).convert("RGBA"))
            if im.shape[:2] != shape:
                summary["problems"].append(
                    f"{name} canvas {im.shape[:2]} != "
                    f"source {shape}; applying nothing")
                return None
            return im

        def union(pred):
            mask = np.zeros(shape, dtype=bool)
            for name in files:
                if not (name and pred(name)):
                    continue
                im = load(name)
                if im is None:
                    return None
                mask |= im[:, :, 3] > 10
            return mask

        topwear_union = union(
            lambda n: n.startswith("topwear"))
        if topwear_union is None:
            return summary
        arm = union(lambda n: n.startswith("arm"))
        if arm is None:
            return summary
        if "topwear" not in files:
            summary["defects"].append(
                "no topwear base section; topwear not "
                "drawn under the arms, hole kept and "
                "named")
            summary["applied"] = True
            return summary
        if not arm.any():
            summary["defects"].append(
                "no arm section; nothing occludes the "
                "topwear, hole kept and named")
            summary["applied"] = True
            return summary
        plate = load("topwear")
        if plate is None:
            return summary
        summary["receiver"] = "topwear"
        have = plate[:, :, 3] > 10
        if not have.any():
            summary["defects"].append(
                "topwear plate is empty; nothing drawn, "
                "hole kept and named")
            summary["applied"] = True
            return summary
        # Judge span-restricted denominator as found,
        # for honest coverage_after.
        restricted = np.zeros(shape, dtype=bool)
        if topwear_union.any():
            rows_i = np.nonzero(
                topwear_union.any(axis=1))[0]
            cols_i = np.nonzero(
                topwear_union.any(axis=0))[0]
            bbox = np.zeros(shape, dtype=bool)
            bbox[rows_i.min():rows_i.max() + 1,
                 cols_i.min():cols_i.max() + 1] = True
            restricted = arm & bbox
        labels, ncomp = ndimage.label(
            have, np.ones((3, 3), int))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = labels == int(sizes.argmax())
        largest_share = float(sizes.max() / have.sum())
        # Torso geometry from the largest component:
        # row interior (px on both sides in the row)
        # restricted to torso rows.
        widths = largest.sum(axis=1)
        torso_rows = widths >= TORSO_ROW_MIN * widths.max()
        interior = np.zeros(shape, dtype=bool)
        for y in np.nonzero(widths >= 2)[0]:
            cols = np.nonzero(largest[y])[0]
            interior[y, cols.min():cols.max() + 1] = True
        torso = interior.copy()
        torso[~torso_rows] = False
        gap = arm & ~topwear_union
        cap = max(16.0, 0.07 * shape[0])
        dist, inds = ndimage.distance_transform_edt(
            ~have, return_indices=True)
        median = np.median(
            plate[largest][:, :3].astype(np.float64),
            axis=0)
        gy, gx = np.nonzero(gap)
        nearest = plate[inds[0][gy, gx],
                        inds[1][gy, gx], :3] \
            .astype(np.float64)
        colour_dist = np.sqrt(
            ((nearest - median) ** 2).sum(axis=1))
        outlier = np.zeros(shape, dtype=bool)
        outlier[gy[colour_dist > 60],
                gx[colour_dist > 60]] = True
        if largest_share < 0.5:
            reasons = [(
                "fragmented-topwear", gap,
                f"largest topwear component is "
                f"{largest_share:.0%} of the section "
                f"({ncomp} components) -- debris/fused "
                "mass, not a torso plate")]
        else:
            reasons = [
                ("outside-torso-span", gap & ~interior,
                 "no topwear px on both sides in the "
                 "row; a forearm beside the torso has "
                 "no garment behind it"),
                ("outside-torso-rows",
                 gap & interior & ~torso,
                 "row is a sliver of the topwear plate "
                 "(hem/debris tail), not torso"),
                ("too-far-from-topwear",
                 gap & torso & (dist > cap),
                 f"arm px >{cap:.0f}px from the "
                 "topwear plate not painted over; cap "
                 "is measured from the plate as found, "
                 "so repeated applies would creep -- "
                 "split applies once"),
                ("colour-outlier",
                 gap & torso & (dist <= cap) & outlier,
                 "nearest topwear colour is a baked "
                 "foreign colour, not garment; not "
                 "painted under the arm"),
            ]
        withheld_mask = np.zeros(shape, dtype=bool)
        for reason, mask, note in reasons:
            if mask.any():
                cnt = int(mask.sum())
                withheld_mask |= mask
                summary["withheld_px"] += cnt
                summary["withheld"][reason] = cnt
                summary["defects"].append(
                    f"topwear under arms: {cnt}px "
                    f"withheld ({reason}) -- {note}, "
                    "hole kept and named")
        draw = gap & ~withheld_mask
        if draw.any():
            # Only px connected to the largest
            # component (through other drawn px) are
            # a hidden torso plate; islands separated
            # by withheld px would float when the
            # arm moves (mirrors cycle 5337).
            dlab, _dn = ndimage.label(
                draw, np.ones((3, 3), int))
            near = ndimage.binary_dilation(
                largest, np.ones((3, 3), bool))
            keep_ids = set(np.unique(
                dlab[near & draw]).tolist()) - {0}
            connected = np.isin(
                dlab, list(keep_ids)) if keep_ids \
                else np.zeros(shape, dtype=bool)
            islands = draw & ~connected
            if islands.any():
                cnt = int(islands.sum())
                summary["withheld_px"] += cnt
                summary["withheld"][
                    "disconnected-from-topwear"] = cnt
                summary["defects"].append(
                    f"topwear under arms: {cnt}px "
                    "withheld "
                    "(disconnected-from-topwear) -- "
                    "drawn islands separated from the "
                    "topwear plate by withheld px would "
                    "float when the arm moves, hole "
                    "kept and named")
            draw = connected
        if draw.any():
            ys, xs = np.nonzero(draw)
            plate[ys, xs, :3] = plate[inds[0][ys, xs],
                                      inds[1][ys, xs], :3]
            plate[ys, xs, 3] = 255
            Image.fromarray(plate).save(os.path.join(
                result_dir, files["topwear"]))
            summary["drawn_px"] = int(draw.sum())
            for layer in manifest.get("layers") or []:
                if isinstance(layer, dict) \
                        and layer.get("name") == "topwear":
                    ys, xs = np.nonzero(plate[:, :, 3] > 10)
                    if "pixels" in layer:
                        layer["pixels"] = int(len(xs))
                    if "bbox" in layer and len(xs):
                        layer["bbox"] = [int(xs.min()),
                                         int(ys.min()),
                                         int(xs.max()) + 1,
                                         int(ys.max()) + 1]
            with open(os.path.join(result_dir,
                                   "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            summary["defects"].append(
                "drawn topwear extension is flat "
                "nearest-colour propagation of the "
                "plate's own palette in the torso row "
                "interior as found; no garment line "
                "redrawn, forearm beside the torso "
                "remains withheld, not polished")
        if restricted.any():
            updated = topwear_union | (plate[:, :, 3] > 10)
            summary["coverage_after"] = round(
                float((updated & restricted).sum()
                      / restricted.sum()), 3)
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def apply_topwear_hair_overdraw(result_dir):
    """Draw the topwear plate under front hair over
    the torso.

    Behind ``--clean-overdraw-topwear-hair`` (default
    off, cycle 5339 wiring of the 5333 judge, queue
    item 5 step 7).  Restriction design earned by
    probe on stored copies: the judge's hair occluder
    is every hair section, but back hair sits BEHIND
    the topwear -- painting garment under it invents
    nothing useful and sheet-front's torso-interior
    hair gap is 16,367px of mostly back hair.  Only
    front hair occludes the chest, so only front-hair
    px draw, and only in the torso row interior of
    the topwear largest component (receiver px on
    both sides in the row) on torso rows, below the
    chin (front hair above the chin has face behind
    it, not garment; no face anchor withholds the
    whole step unanchored rather than guessing).
    Back/strand hair px in the torso interior withhold
    counted (``back-hair-behind-topwear``).  Other
    withholds mirror step 6: ``fragmented-topwear``,
    ``above-chin``, ``outside-torso-span``,
    ``outside-torso-rows``, ``too-far-from-topwear``,
    ``colour-outlier``, ``disconnected-from-topwear``.
    Judge-first: every plate validated and the draw
    computed before any file is written; a judge
    problem applies NOTHING.  Coverage before/after
    mirror the judge's span-restricted denominator
    (all hair) as found; drawn_px is the measure.
    Returns a summary dict; ``applied`` False means
    no file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    summary = {"applied": False,
               "template": "topwear-under-hair",
               "verdict_before": None,
               "coverage_before": None,
               "coverage_after": None,
               "receiver": None, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "problems": [], "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        row = next((r for r in report["templates"]
                    if r["template"]
                    == "topwear-under-hair"), None)
        if row is None:
            summary["problems"].append(
                "judge returned no topwear-under-hair "
                "template; applying nothing")
            return summary
        summary["verdict_before"] = row["verdict"]
        summary["coverage_before"] = row["coverage"]
        summary["coverage_after"] = row["coverage"]
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        shape = source.shape[:2]

        def load(name):
            im = np.array(Image.open(os.path.join(
                result_dir, files[name])).convert("RGBA"))
            if im.shape[:2] != shape:
                summary["problems"].append(
                    f"{name} canvas {im.shape[:2]} != "
                    f"source {shape}; applying nothing")
                return None
            return im

        def union(pred):
            mask = np.zeros(shape, dtype=bool)
            for name in files:
                if not (name and pred(name)):
                    continue
                im = load(name)
                if im is None:
                    return None
                mask |= im[:, :, 3] > 10
            return mask

        topwear_union = union(
            lambda n: n.startswith("topwear"))
        if topwear_union is None:
            return summary
        front_hair = union(
            lambda n: n == "front hair"
            or n.startswith("front hair piece"))
        if front_hair is None:
            return summary
        other_hair = union(
            lambda n: "hair" in n
            and n != "hair base"
            and n != "front hair"
            and not n.startswith("front hair piece"))
        if other_hair is None:
            return summary
        face = union(lambda n: n == "face")
        if face is None:
            return summary
        if "topwear" not in files:
            summary["defects"].append(
                "no topwear base section; topwear not "
                "drawn under the front hair, hole kept "
                "and named")
            summary["applied"] = True
            return summary
        if not front_hair.any():
            summary["defects"].append(
                "no front hair section; back hair sits "
                "behind the topwear and occludes no "
                "garment, hole kept and named")
            summary["applied"] = True
            return summary
        if not face.any():
            summary["defects"].append(
                "no face section; chin line unanchored, "
                "front hair over the face cannot be "
                "told from front hair over the chest, "
                "nothing drawn and named")
            summary["applied"] = True
            return summary
        plate = load("topwear")
        if plate is None:
            return summary
        summary["receiver"] = "topwear"
        have = plate[:, :, 3] > 10
        if not have.any():
            summary["defects"].append(
                "topwear plate is empty; nothing drawn, "
                "hole kept and named")
            summary["applied"] = True
            return summary
        chin = int(np.nonzero(face.any(axis=1))[0].max())
        hair_all = front_hair | other_hair
        restricted = np.zeros(shape, dtype=bool)
        if topwear_union.any():
            rows_i = np.nonzero(
                topwear_union.any(axis=1))[0]
            cols_i = np.nonzero(
                topwear_union.any(axis=0))[0]
            bbox = np.zeros(shape, dtype=bool)
            bbox[rows_i.min():rows_i.max() + 1,
                 cols_i.min():cols_i.max() + 1] = True
            restricted = hair_all & bbox
        labels, ncomp = ndimage.label(
            have, np.ones((3, 3), int))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = labels == int(sizes.argmax())
        largest_share = float(sizes.max() / have.sum())
        widths = largest.sum(axis=1)
        torso_rows = widths >= TORSO_ROW_MIN * widths.max()
        interior = np.zeros(shape, dtype=bool)
        for y in np.nonzero(widths >= 2)[0]:
            cols = np.nonzero(largest[y])[0]
            interior[y, cols.min():cols.max() + 1] = True
        torso = interior.copy()
        torso[~torso_rows] = False
        below_chin = np.zeros(shape, dtype=bool)
        below_chin[chin + 1:, :] = True
        gap = front_hair & ~topwear_union
        cap = max(16.0, 0.07 * shape[0])
        dist, inds = ndimage.distance_transform_edt(
            ~have, return_indices=True)
        median = np.median(
            plate[largest][:, :3].astype(np.float64),
            axis=0)
        gy, gx = np.nonzero(gap)
        nearest = plate[inds[0][gy, gx],
                        inds[1][gy, gx], :3] \
            .astype(np.float64)
        colour_dist = np.sqrt(
            ((nearest - median) ** 2).sum(axis=1))
        outlier = np.zeros(shape, dtype=bool)
        outlier[gy[colour_dist > 60],
                gx[colour_dist > 60]] = True
        behind = other_hair & torso & ~topwear_union
        if largest_share < 0.5:
            reasons = [(
                "fragmented-topwear", gap,
                f"largest topwear component is "
                f"{largest_share:.0%} of the section "
                f"({ncomp} components) -- debris/fused "
                "mass, not a torso plate")]
        else:
            reasons = [
                ("above-chin", gap & ~below_chin,
                 "front hair at or above the chin has "
                 "face behind it, not garment"),
                ("outside-torso-span",
                 gap & below_chin & ~interior,
                 "no topwear px on both sides in the "
                 "row; hair beside the torso has no "
                 "garment behind it"),
                ("outside-torso-rows",
                 gap & below_chin & interior & ~torso,
                 "row is a sliver of the topwear plate "
                 "(hem/debris tail), not torso"),
                ("too-far-from-topwear",
                 gap & below_chin & torso & (dist > cap),
                 f"front-hair px >{cap:.0f}px from the "
                 "topwear plate not painted over; cap "
                 "is measured from the plate as found, "
                 "so repeated applies would creep -- "
                 "split applies once"),
                ("colour-outlier",
                 gap & below_chin & torso
                 & (dist <= cap) & outlier,
                 "nearest topwear colour is a baked "
                 "foreign colour, not garment; not "
                 "painted under the front hair"),
            ]
        reasons.append((
            "back-hair-behind-topwear", behind,
            "back/strand hair in the torso interior "
            "sits behind the topwear, not over it; "
            "no garment drawn under it"))
        withheld_mask = np.zeros(shape, dtype=bool)
        for reason, mask, note in reasons:
            if mask.any():
                cnt = int(mask.sum())
                if reason != "back-hair-behind-topwear":
                    withheld_mask |= mask
                summary["withheld_px"] += cnt
                summary["withheld"][reason] = cnt
                summary["defects"].append(
                    f"topwear under front hair: {cnt}px "
                    f"withheld ({reason}) -- {note}, "
                    "hole kept and named")
        draw = gap & ~withheld_mask
        if draw.any():
            dlab, _dn = ndimage.label(
                draw, np.ones((3, 3), int))
            near = ndimage.binary_dilation(
                largest, np.ones((3, 3), bool))
            keep_ids = set(np.unique(
                dlab[near & draw]).tolist()) - {0}
            connected = np.isin(
                dlab, list(keep_ids)) if keep_ids \
                else np.zeros(shape, dtype=bool)
            islands = draw & ~connected
            if islands.any():
                cnt = int(islands.sum())
                summary["withheld_px"] += cnt
                summary["withheld"][
                    "disconnected-from-topwear"] = cnt
                summary["defects"].append(
                    f"topwear under front hair: {cnt}px "
                    "withheld "
                    "(disconnected-from-topwear) -- "
                    "drawn islands separated from the "
                    "topwear plate by withheld px would "
                    "float when the hair moves, hole "
                    "kept and named")
            draw = connected
        if draw.any():
            ys, xs = np.nonzero(draw)
            plate[ys, xs, :3] = plate[inds[0][ys, xs],
                                      inds[1][ys, xs], :3]
            plate[ys, xs, 3] = 255
            Image.fromarray(plate).save(os.path.join(
                result_dir, files["topwear"]))
            summary["drawn_px"] = int(draw.sum())
            for layer in manifest.get("layers") or []:
                if isinstance(layer, dict) \
                        and layer.get("name") == "topwear":
                    ys, xs = np.nonzero(plate[:, :, 3] > 10)
                    if "pixels" in layer:
                        layer["pixels"] = int(len(xs))
                    if "bbox" in layer and len(xs):
                        layer["bbox"] = [int(xs.min()),
                                         int(ys.min()),
                                         int(xs.max()) + 1,
                                         int(ys.max()) + 1]
            with open(os.path.join(result_dir,
                                   "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            summary["defects"].append(
                "drawn topwear extension is flat "
                "nearest-colour propagation of the "
                "plate's own palette in the torso row "
                "interior below the chin as found; no "
                "garment line redrawn, back hair "
                "behind the topwear remains withheld, "
                "not polished")
        if restricted.any():
            updated = topwear_union | (plate[:, :, 3] > 10)
            summary["coverage_after"] = round(
                float((updated & restricted).sum()
                      / restricted.sum()), 3)
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def apply_eyewhite_overdraw(result_dir):
    """Create missing full-eyewhite sections.

    Behind ``--clean-overdraw-eyewhite`` (default
    off, cycle 5340 wiring of the 5333 judge, queue
    item 5 step 8).  Only a missing-section verdict
    creates: an ellipse pocket on the iris centroid
    (rx x1.25, ry x1.05 of the iris bbox radii),
    clipped to face/iris/eyelash territory (no face
    plate: iris/eyelash/glasses), painted the
    assumed light neutral (245,245,248) named as
    assumed -- flat, no eye shading redrawn.  The
    iris is reparented to the created eyewhite when
    it parented to the face or nothing.  Withholds
    counted one reason per side: ``speck-iris``
    (<20px, no circle evidence),
    ``no-white-evidence`` (no bright low-saturation
    source px in the iris bbox),
    ``template-clipped`` (territory clip leaves
    under 80% of the iris px, still partial), and
    the clipped ring px themselves
    (``outside-eye-territory``).  An existing
    eyewhite verdict (covered/partial/trace) draws
    nothing -- pocket extension is the eyestack
    stage, never a duplicate section here.
    Judge-first: every plate validated and every
    creation computed before any file is written; a
    judge problem applies NOTHING.  Returns a
    summary dict; ``applied`` False means no file
    was modified."""
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False,
               "template": "full-eyewhite",
               "verdict_before": {},
               "coverage_before": {},
               "coverage_after": {},
               "created": [], "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "problems": [], "defects": []}
    tmp = tempfile.mkdtemp(prefix="overdraw_")
    try:
        report = judge_overdraw(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        rows = {r["template"]: r
                for r in report["templates"]}
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        layers = manifest.get("layers")
        if not isinstance(layers, list):
            summary["problems"].append(
                "manifest has no layers list; eyewhite "
                "overdraw not applied")
            return summary
        by_name = {}
        for layer in layers:
            if isinstance(layer, dict) \
                    and isinstance(layer.get("name"), str) \
                    and isinstance(layer.get("file"), str):
                by_name.setdefault(
                    layer["name"], []).append(layer)
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        shape = source.shape[:2]

        def load_mask(name):
            im = np.array(Image.open(os.path.join(
                result_dir, by_name[name][0]["file"])
            ).convert("RGBA"))
            if im.shape[:2] != shape:
                summary["problems"].append(
                    f"{name} canvas {im.shape[:2]} != "
                    f"source {shape}; applying nothing")
                return None
            return im[:, :, 3] > 10

        def union(pred):
            mask = np.zeros(shape, dtype=bool)
            for name in by_name:
                if not pred(name):
                    continue
                m = load_mask(name)
                if m is None:
                    return None
                mask |= m
            return mask

        face = union(lambda n: n == "face")
        if face is None:
            return summary
        glasses = union(lambda n: n == "glasses")
        if glasses is None:
            return summary
        src = source.astype(int)
        bright = (src.max(axis=2) > 200) \
            & ((src.max(axis=2) - src.min(axis=2)) < 70)
        planned = []  # (side, name, mask, iris_name)
        for side in ("l", "r"):
            row = rows.get(f"full-eyewhite-{side}")
            if row is None:
                summary["problems"].append(
                    f"judge returned no full-eyewhite-"
                    f"{side} template; applying nothing")
                return summary
            summary["verdict_before"][side] = row["verdict"]
            summary["coverage_before"][side] = \
                row["coverage"]
            summary["coverage_after"][side] = \
                row["coverage"]
            if row["verdict"] != "missing-section":
                summary["defects"].append(
                    f"eyewhite-{side}: judge verdict "
                    f"{row['verdict']}; no section "
                    "created (existing pocket is the "
                    "eyestack stage's, unanchored is "
                    "not guessed)")
                continue
            name = f"eyewhite-{side}"
            if name in by_name:
                summary["defects"].append(
                    f"{name}: empty section record "
                    "already exists; refusing to "
                    "duplicate it, hole kept and named")
                continue
            iris_name = next(
                (n for n in by_name
                 if n.startswith(f"iris-{side}")
                 and not n.endswith("_inpainted")), None)
            iris = union(
                lambda n, s=side:
                n.startswith(f"iris-{s}")
                and not n.endswith("_inpainted"))
            lash = union(
                lambda n, s=side:
                n.startswith(f"eyelash-{s}")
                and not n.endswith("_inpainted"))
            if iris is None or lash is None:
                return summary
            iris_px = int(iris.sum())
            if iris_px < 20:
                summary["withheld_px"] += iris_px
                summary["withheld"]["speck-iris"] = \
                    summary["withheld"].get(
                        "speck-iris", 0) + iris_px
                summary["defects"].append(
                    f"{name}: {iris_px}px withheld "
                    "(speck-iris) -- iris under 20px "
                    "has no circle evidence, hole "
                    "kept and named")
                continue
            ys, xs = np.nonzero(iris)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            pad_y = max(2, (y1 - y0) // 4)
            pad_x = max(2, (x1 - x0) // 4)
            evidence = int(bright[
                max(0, y0 - pad_y):y1 + pad_y,
                max(0, x0 - pad_x):x1 + pad_x].sum())
            cy, cx = float(ys.mean()), float(xs.mean())
            ry = (y1 - y0) / 2.0 * 1.05
            rx = (x1 - x0) / 2.0 * 1.25
            yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
            ellipse = ((yy - cy) / ry) ** 2 \
                + ((xx - cx) / rx) ** 2 <= 1.0
            if evidence < max(10, 0.02 * iris_px):
                cnt = int(ellipse.sum())
                summary["withheld_px"] += cnt
                summary["withheld"]["no-white-evidence"] = \
                    summary["withheld"].get(
                        "no-white-evidence", 0) + cnt
                summary["defects"].append(
                    f"{name}: {cnt}px withheld "
                    "(no-white-evidence) -- only "
                    f"{evidence} bright source px in "
                    "the iris bbox, no white to "
                    "redraw, hole kept and named")
                continue
            territory = iris | lash
            territory |= face if face.any() else glasses
            mask = ellipse & territory
            clipped = int((ellipse & ~territory).sum())
            if mask.sum() < 0.8 * iris_px:
                cnt = int(ellipse.sum())
                summary["withheld_px"] += cnt
                summary["withheld"]["template-clipped"] = \
                    summary["withheld"].get(
                        "template-clipped", 0) + cnt
                summary["defects"].append(
                    f"{name}: {cnt}px withheld "
                    "(template-clipped) -- territory "
                    f"clip leaves {int(mask.sum())}px "
                    f"against {iris_px}px iris, still "
                    "partial, hole kept and named")
                continue
            if clipped:
                summary["withheld_px"] += clipped
                summary["withheld"][
                    "outside-eye-territory"] = \
                    summary["withheld"].get(
                        "outside-eye-territory", 0) \
                    + clipped
                summary["defects"].append(
                    f"{name}: {clipped}px withheld "
                    "(outside-eye-territory) -- "
                    "ellipse px no face/iris/lash "
                    "plate claims would paint white "
                    "over hair/skin, hole kept and "
                    "named")
            planned.append((side, name, mask, iris_name,
                            iris_px, evidence))
        next_id = 1
        for layer in layers:
            m = re.match(r"L(\d+)$",
                         str(layer.get("id", ""))) \
                if isinstance(layer, dict) else None
            if m:
                next_id = max(next_id,
                              int(m.group(1)) + 1)
        created = []
        for side, name, mask, iris_name, iris_px, \
                evidence in planned:
            ys, xs = np.nonzero(mask)
            rgba = np.zeros((*shape, 4), dtype=np.uint8)
            rgba[mask, :3] = (245, 245, 248)
            rgba[mask, 3] = 255
            layer_id = f"L{next_id:03d}"
            next_id += 1
            fname = f"layers/{layer_id}_{name}.png"
            os.makedirs(os.path.join(result_dir, "layers"),
                        exist_ok=True)
            Image.fromarray(rgba).save(
                os.path.join(result_dir, fname))
            iris_rec = by_name[iris_name][0] \
                if iris_name in by_name else {}
            iris_z = iris_rec.get("z")
            z = iris_z - 20 \
                if isinstance(iris_z, (int, float)) \
                else (190 if side == "l" else 200)
            record = {
                "id": layer_id, "name": name,
                "file": fname, "kind": "completed",
                "z": z,
                "pivot": [float(xs.mean()),
                          float(ys.mean())],
                "parent": "face" if "face" in by_name
                else iris_rec.get("parent"),
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1,
                         int(ys.max()) + 1],
                "pixels": int(mask.sum()),
                "in_composite": True,
                "taxonomy": {"class": "eyewhite",
                             "family": "feature",
                             "kind": "feature",
                             "status": "emitted",
                             "known": True},
                "overdraw": "full-eyewhite template "
                            "(queue item 5 step 8); "
                            "assumed-light-neutral, "
                            "redrawn not recovered",
            }
            layers.append(record)
            by_name[name] = [record]
            created.append(record)
            summary["drawn_px"] += int(mask.sum())
            summary["coverage_after"][side] = round(
                float(mask.sum() / iris_px), 3)
            if iris_rec.get("parent") in (None, "face"):
                iris_rec["parent"] = name
            summary["defects"].append(
                f"{name}: created {int(mask.sum())}px "
                "ellipse pocket under the iris in "
                "assumed light neutral (bright source "
                f"evidence {evidence}px in the iris "
                "bbox); flat redraw, no eye shading, "
                "iris plate art itself unchanged, "
                "not polished")
        order = manifest.get("composite_order")
        if isinstance(order, list):
            for record in created:
                pos = len(order)
                for i, other in enumerate(order):
                    recs = by_name.get(other) or []
                    oz = recs[0].get("z") \
                        if len(recs) == 1 else None
                    if isinstance(oz, (int, float)) \
                            and oz > record["z"]:
                        pos = i
                        break
                order.insert(pos, record["name"])
        if created:
            with open(os.path.join(result_dir,
                                   "manifest.json"),
                      "w") as f:
                json.dump(manifest, f, indent=2)
        summary["created"] = created
        summary["applied"] = True
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write(report, out_dir):
    with open(os.path.join(out_dir, "overdraw.json"),
              "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"overdraw template judge: "
             f"{report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    for row in report["templates"]:
        lines.append(
            f"  {row['template']}: {row['verdict']} "
            f"coverage {row['coverage']} "
            f"(plate {row['plate_px']}px, occluder "
            f"{row['occluder_px']}px) -- {row['defect']}")
    if "verdict_counts" in report:
        lines.append(f"verdicts {report['verdict_counts']}")
    return "\n".join(lines)
