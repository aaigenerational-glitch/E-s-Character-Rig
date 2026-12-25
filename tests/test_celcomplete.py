"""Audit B10: flat-cel completion quality prototype.

Fixture replicates the stored pattern: a completed face whose
hidden territory (under front hair) is a Telea-style gradient
smear far off the visible skin shade bands, with a dark line
stub broken at the occluder boundary; a completed topwear
with no occluder (unverifiable, not passed); back-hair pieces
partitioning back hair (same family, never judged as redraw).
A clean cel fill already on-palette must produce no fill
defects -- the judge must not be always-fail.  Rebuilds are
redrawn proposals, never recovered art.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from amvcharsplit.celcomplete import (MOTION_FACTOR, SCENE_BASES,
                                     format_report,
                                     judge_cel_completion)

W, H = 200, 160
SKIN_LIGHT = (245, 220, 200, 255)
SKIN_SHADE = (225, 185, 160, 255)
LINE = (40, 30, 30, 255)
HAIR = (90, 60, 120, 255)
CLOTH = (60, 120, 180, 255)


def _result(root, specs, order):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, kind, painter) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        painter(np.asarray(img).copy(), img)
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname, "kind": kind,
                       "parent": None})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"layers": layers, "composite_order": order,
                   "canvas": {"width": W, "height": H}}, f)
    return d


def _rect(img, x0, y0, x1, y1, rgba):
    arr = np.asarray(img).copy()
    arr[y0:y1, x0:x1] = rgba
    img.paste(Image.fromarray(arr), (0, 0))


def test_smear_judged_and_rebuilt_to_bands(tmp_path):
    def face(_arr, img):
        # Visible skin: two flat shade bands + a line stub that
        # runs into the hair-occluded strip x=90..110.
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)
        _rect(img, 40, 58, 90, 61, LINE)
        _rect(img, 110, 58, 160, 61, LINE)
        # Hidden strip: gradient smear, hundreds of colours,
        # far off both skin bands (Telea/median fill pattern).
        arr = np.asarray(img).copy()
        for x in range(90, 110):
            for y in range(20, 120):
                t = (x - 90) / 19.0
                s = (y - 20) / 99.0
                arr[y, x] = (int(120 + 100 * t), int(60 + 60 * s),
                             int(160 - 80 * t), 255)
        img.paste(Image.fromarray(arr), (0, 0))

    def hair(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    def topwear(_arr, img):
        _rect(img, 40, 130, 160, 155, CLOTH)

    def back_hair(_arr, img):
        _rect(img, 10, 10, 35, 150, HAIR)

    def piece(_arr, img):
        _rect(img, 15, 40, 30, 100, HAIR)

    specs = [("back hair", "completed", back_hair),
             ("back hair piece 01", "cutout", piece),
             ("topwear", "completed", topwear),
             ("face", "completed", face),
             ("front hair", "cutout", hair)]
    order = [s[0] for s in specs]
    d = _result(str(tmp_path), specs, order)
    out = os.path.join(str(tmp_path), "proto")
    report = judge_cel_completion(d, out)
    assert not report["problems"]
    rows = {r["name"]: r for r in report["layers"]}
    face_row = rows["face"]
    assert face_row["hidden_foreign_px"] == 20 * 100
    assert face_row["visible_px"] + face_row["hidden_foreign_px"] \
        + face_row["hidden_same_family_px"] \
        == face_row["claimed_px"]
    text = "\n".join(face_row["defects"])
    assert "off-palette" in text
    assert "gradient smear" in text
    assert face_row["stored_off_palette_share"] > 0.9
    assert face_row["verdict"] == "rebuilt-proposal"
    # Rebuild lands on the visible bands and continues the line.
    assert face_row["rebuilt_off_palette_share"] < 0.05
    assert face_row["rebuilt_interior_unique_colours"] \
        < face_row["stored_interior_unique_colours"] // 4
    assert face_row["line_stubs_paired"] >= 1
    assert face_row["line_px_drawn"] > 0
    rebuilt = np.asarray(Image.open(
        os.path.join(out, face_row["rebuilt_file"])))
    # Visible px byte-identical; line continued across the strip.
    assert tuple(rebuilt[59, 100, :3]) == LINE[:3]
    assert tuple(rebuilt[30, 50, :3]) == SKIN_LIGHT[:3]
    # No occluder -> unverifiable, never passed.
    assert rows["topwear"]["verdict"] == "unverifiable-no-hidden-px"
    # Same-family partition is reported, not judged as redraw.
    bh = rows["back hair"]
    assert bh["hidden_same_family_px"] == 15 * 60
    assert bh["hidden_foreign_px"] == 0
    assert "off-palette" not in "\n".join(bh["defects"])
    assert "redrawn proposals" in format_report(report)


def test_clean_cel_fill_not_flagged(tmp_path):
    def face(_arr, img):
        # Hidden strip already filled with the same flat bands
        # as the visible skin: a correct cel completion.
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)

    def hair(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    specs = [("face", "completed", face),
             ("front hair", "cutout", hair)]
    d = _result(str(tmp_path), specs, [s[0] for s in specs])
    out = os.path.join(str(tmp_path), "proto")
    report = judge_cel_completion(d, out)
    row = report["layers"][0]
    assert row["stored_off_palette_share"] == 0.0
    text = "\n".join(row["defects"])
    assert "off-palette" not in text
    assert "gradient smear" not in text
    assert "seam jump" not in text


def test_unusable_plates_and_shapes_named_not_judged(tmp_path):
    """Cycle 5205 (mirror of eye-stack 5204): wrong shapes
    crashed, a nameless layer judged as "?", alpha-less
    face/occluder slabs judged whole, thumbnails crashed the
    occlusion arithmetic, duplicate names overwrote the
    original, a string/duplicate composite_order silently
    flipped occlusion, and an unreadable manifest wrote no
    report.json.  All named; the healthy face still judges."""
    root = str(tmp_path)
    counter = [0]

    def face_paint(_arr, img):
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)

    def hair_paint(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    def case(mutate=None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        specs = [("face", "completed", face_paint),
                 ("front hair", "cutout", hair_paint)]
        d = _result(sub, specs, [s[0] for s in specs])
        if mutate:
            with open(os.path.join(d, "manifest.json")) as f:
                man = json.load(f)
            mutate(d, man)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump(man, f)
        out = os.path.join(sub, "proto")
        return d, out, judge_cel_completion(d, out)

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    def face_row(report):
        return next(r for r in report["layers"]
                    if r["name"] == "face")

    # Wrong shapes beside a healthy stack: named, face judges.
    def wrong_shapes(d, man):
        man["layers"] += ["face", {"name": 7, "file": "x.png",
                                   "kind": "completed"},
                          {"file": "x.png", "kind": "completed"},
                          {"name": "neck", "file": 7,
                           "kind": "completed"},
                          {"name": "ear-l", "file": "layers/L000.png",
                           "kind": 7}]
    _d, _o, report = case(wrong_shapes)
    text = "\n".join(report["problems"])
    for needle in ("not an object", "unusable name 7",
                   "unusable name None", "unusable file 7",
                   "unusable kind 7"):
        assert needle in text, needle
    assert face_row(report)["hidden_foreign_px"] == 20 * 100

    # List manifest / string layers / missing manifest:
    # named problems and report.json always written.
    for i, payload in enumerate(([1, 2], {"layers": "face"})):
        sub = os.path.join(root, f"shape{i}")
        os.makedirs(sub)
        with open(os.path.join(sub, "manifest.json"), "w") as f:
            json.dump(payload, f)
        out = os.path.join(sub, "proto")
        report = judge_cel_completion(sub, out)
        assert report["problems"] and not report["layers"]
        assert os.path.isfile(os.path.join(out, "report.json"))
    out = os.path.join(root, "missing_proto")
    report = judge_cel_completion(os.path.join(root, "nope"), out)
    assert report["problems"]
    assert os.path.isfile(os.path.join(out, "report.json"))

    # Composite order shapes: string / duplicate / unhashable
    # entry named; duplicate keeps the first position, so
    # the hair still occludes the face.
    _d, _o, report = case(
        lambda d, m: m.update(composite_order="facefront"))
    assert any("composite_order is not a list" in p
               for p in report["problems"])
    assert face_row(report)["verdict"] == \
        "unverifiable-no-hidden-px"
    _d, _o, report = case(lambda d, m: m.update(
        composite_order=["face", "front hair", "face"]))
    assert any("twice" in p for p in report["problems"])
    assert face_row(report)["hidden_foreign_px"] == 20 * 100
    _d, _o, report = case(lambda d, m: m.update(
        composite_order=[["face"], "front hair"]))
    assert any("not a layer name" in p
               for p in report["problems"])

    # Alpha-less face / occluder: named slabs, never judged
    # whole and never hiding the whole face.
    def flat_face(d, man):
        Image.new("RGB", (W, H), SKIN_LIGHT[:3]).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(flat_face)
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert not report["layers"]

    def flat_hair(d, man):
        Image.new("RGB", (W, H), HAIR[:3]).save(
            layer_file(d, man, "front hair"))
    _d, _o, report = case(flat_hair)
    assert any("front hair:" in p and "no alpha" in p
               for p in report["problems"])
    assert face_row(report)["hidden_foreign_px"] == 0

    # Thumbnail face / occluder listed first: named, no
    # broadcast crash, healthy layer judged on the canvas.
    def thumb_face(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(thumb_face)
    assert any("face:" in p and "10x10" in p
               for p in report["problems"])
    assert not report["layers"]

    def thumb_hair_first(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "front hair"))
        man["layers"].reverse()
    _d, _o, report = case(thumb_hair_first)
    assert any("front hair:" in p and "10x10" in p
               for p in report["problems"])
    assert face_row(report)["claimed_px"] == 120 * 100

    # No canvas record: named, modal plate size judges.
    _d, _o, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing" in p
               for p in report["problems"])
    assert face_row(report)["hidden_foreign_px"] == 20 * 100

    # Duplicate name both orders: first usable plate kept;
    # flat first + healthy duplicate judges the duplicate.
    def dup_face(d, man):
        man["layers"].append(
            {"name": "face", "file": "layers/L001.png",
             "kind": "completed"})
    _d, _o, report = case(dup_face)
    assert any("duplicate" in p for p in report["problems"])
    assert face_row(report)["claimed_px"] == 120 * 100

    def dup_flat_first(d, man):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        face_paint(None, img)
        img.save(os.path.join(d, "layers", "face2.png"))
        Image.new("RGB", (W, H), SKIN_LIGHT[:3]).save(
            layer_file(d, man, "face"))
        man["layers"].append(
            {"name": "face", "file": "layers/face2.png",
             "kind": "completed"})
    _d, _o, report = case(dup_flat_first)
    assert face_row(report)["hidden_foreign_px"] == 20 * 100

    # Directory where the plate should be: named once.
    def dir_face(d, man):
        path = layer_file(d, man, "face")
        os.remove(path)
        os.makedirs(path)
    _d, _o, report = case(dir_face)
    named = [p for p in report["problems"]
             if p.startswith("face:")]
    assert len(named) == 1 and "not a" in named[0]

    # Sanitised-stem collision: rebuilt PNGs disambiguated.
    # (Whitespace variants of a known section; the old
    # "face!"/"face?" lookalikes are unknown layers now,
    # named not judged -- cycle 5273.)
    def smear_at(y0):
        def paint(_arr, img):
            _rect(img, 40, y0, 160, y0 + 50, SKIN_LIGHT)
            arr = np.asarray(img).copy()
            for x in range(90, 110):
                for y in range(y0, y0 + 50):
                    t = (x - 90) / 19.0
                    arr[y, x] = (int(120 + 100 * t), 60,
                                 int(160 - 80 * t), 255)
            img.paste(Image.fromarray(arr), (0, 0))
        return paint

    def hair_at(y0):
        def paint(_arr, img):
            _rect(img, 90, y0, 110, y0 + 50, HAIR)
        return paint
    sub = os.path.join(root, "stems")
    os.makedirs(sub)
    specs = [("face ", "completed", smear_at(10)),
             ("front hair", "cutout", hair_at(10)),
             ("face\t", "completed", smear_at(90)),
             ("back hair", "cutout", hair_at(90))]
    d = _result(sub, specs, [s[0] for s in specs])
    out = os.path.join(sub, "proto")
    report = judge_cel_completion(d, out)
    files = [r["rebuilt_file"] for r in report["layers"]]
    assert len(set(files)) == 2
    assert all(os.path.isfile(os.path.join(out, f))
               for f in files)

    # CLI: problems rc 1 even when layers judged, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb_face)
    assert partsplit.main(["cel-complete", bad, "--out",
                           os.path.join(root, "cli_bad")]) == 1
    good, _o, _r = case()
    assert partsplit.main(["cel-complete", good, "--out",
                           os.path.join(root, "cli_good")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["cel-complete", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_scene_plates_excluded_not_judged_as_cel(tmp_path):
    """Cycle 5251: background/prop ship kind "completed", so
    the kind check alone judged them as character cel parts
    -- stored out_scene's 199,875px background (~96k hidden
    under the character) and 41,848px prop scored against
    cel shade bands at the default motion factor and sent
    through harmonic rebuild, a flat scene plate reading
    stored-already-cel.  Scene bases (any spelling) are
    excluded and counted, lookalikes are named unknown
    (cycle 5273), and a
    scene plate in front still occludes character territory."""
    from amvcharsplit.taxonomy import CLASSES

    # Registry pins: scene set is exactly the taxonomy scene
    # kind, and every emitted character base has a motion
    # factor (scene/gap bases deliberately absent).
    assert set(SCENE_BASES) == {
        b for b, (_f, kind, _s) in CLASSES.items()
        if kind == "scene"}
    assert set(MOTION_FACTOR) == {
        b for b, (_f, kind, status) in CLASSES.items()
        if status == "emitted" and kind != "scene"}

    def full(_arr, img):
        _rect(img, 0, 0, W, H, (200, 210, 220, 255))

    def prop_paint(_arr, img):
        _rect(img, 20, 130, 180, 155, (120, 80, 40, 255))

    def scene_piece(_arr, img):
        _rect(img, 0, 0, 30, 30, (200, 210, 220, 255))

    def face_paint(_arr, img):
        _rect(img, 40, 20, 160, 120, SKIN_LIGHT)

    def hair_paint(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    def leg_paint(_arr, img):
        _rect(img, 60, 125, 80, 155, SKIN_LIGHT)

    def prop_front(_arr, img):
        # In front of the leg in composite order: the leg's
        # overlap is real hidden territory.
        _rect(img, 70, 125, 100, 155, (120, 80, 40, 255))

    def lookalike(_arr, img):
        _rect(img, 170, 10, 190, 30, CLOTH)

    specs = [("background", "completed", full),
             ("Prop", "completed", prop_paint),
             ("front background piece 01", "completed",
              scene_piece),
             ("face", "completed", face_paint),
             ("front hair", "cutout", hair_paint),
             ("leg-l", "completed", leg_paint),
             ("prop piece 01", "completed", prop_front),
             ("backgroundXYZ", "completed", lookalike)]
    d = _result(str(tmp_path), specs, [s[0] for s in specs])
    out = os.path.join(str(tmp_path), "proto")
    report = judge_cel_completion(d, out)
    # Lookalike is an unknown layer: named, not judged
    # (cycle 5273; it judged as a cel part before).
    assert [p for p in report["problems"]
            if p.startswith("backgroundXYZ: unknown")]
    assert len(report["problems"]) == 1
    assert report["excluded"] == {"cutout": 1, "scene": 4}
    rows = {r["name"]: r for r in report["layers"]}
    assert set(rows) == {"face", "leg-l"}
    # Character judging unchanged; scene occluder counts.
    assert rows["face"]["hidden_foreign_px"] == 20 * 100
    assert rows["leg-l"]["hidden_foreign_px"] == 10 * 30
    assert {o["name"] for o in rows["leg-l"]["occluders"]} \
        == {"prop piece 01"}
    assert "4 scene" in format_report(report)


def test_composite_and_twin_references_resolve_through_taxonomy(
        tmp_path):
    """Cycle 5255 (mirror of aeplan 5250): composite_order
    entries and twin bases matched exact spelling only, so
    "Face"/"Front Hair"/"skirt" entries read a healthy
    completed layer as absent from composite order (hidden
    territory unverifiable, 0px), a variant-spelled second
    listing silently moved the layer after its occluder, and
    a Face_inpainted twin reported its base missing.  Stored
    probe: 0 variant-resolvable among 9,266 composite entries
    / 231 twins across 488 scratch manifests, so stored
    behaviour is unchanged -- the first variant-spelled
    reference would have hit all three."""
    root = str(tmp_path)
    counter = [0]

    def paint(rect, rgba):
        def _paint(_arr, img):
            _rect(img, *rect, rgba)
        return _paint

    face = paint((40, 20, 160, 120), SKIN_LIGHT)
    hair = paint((90, 20, 110, 120), HAIR)
    cloth = paint((40, 20, 160, 120), CLOTH)

    def run(specs, order):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        d = _result(sub, specs, order)
        return judge_cel_completion(
            d, os.path.join(sub, "proto"))

    def row(report, name):
        return next(r for r in report["layers"]
                    if r["name"] == name)

    # Variant and alias composite entries name their section:
    # no false absent-from-order problem, hidden px judged.
    report = run([("face", "completed", face),
                  ("front hair", "cutout", hair)],
                 ["Face", "Front Hair"])
    assert not report["problems"]
    assert row(report, "face")["hidden_foreign_px"] == 20 * 100
    report = run([("bottomwear", "completed", cloth),
                  ("topwear", "cutout", hair)],
                 ["skirt", "Topwear"])
    assert not report["problems"]
    assert row(report, "bottomwear")["hidden_foreign_px"] \
        == 20 * 100

    # A variant-spelled second listing is the duplicate, not
    # a silent move after the occluder (first position wins).
    report = run([("face", "completed", face),
                  ("front hair", "cutout", hair)],
                 ["Face", "front hair", "face"])
    assert any("twice" in p for p in report["problems"])
    assert row(report, "face")["hidden_foreign_px"] == 20 * 100

    # Lookalike / never-emitted / view-mismatched entries
    # resolve to nothing and are named, never guessed.
    for entry in ("faceplate", "footwear-l", "front face"):
        report = run([("face", "completed", face),
                      ("front hair", "cutout", hair)],
                     [entry, "front hair"])
        assert any("names no shipped layer" in p
                   for p in report["problems"]), entry
        assert row(report, "face")["hidden_foreign_px"] == 0

    # Both spellings shipped: a third spelling is ambiguous
    # and takes no position; exact spellings still win.
    both = [("face", "completed", face),
            ("Face", "cutout",
             paint((40, 20, 60, 120), SKIN_LIGHT)),
            ("front hair", "cutout", hair)]
    report = run(both, ["FACE", "front hair"])
    assert any("ambiguous" in p for p in report["problems"])
    assert row(report, "face")["hidden_foreign_px"] == 0
    report = run(both, ["face", "Face", "front hair"])
    assert not report["problems"]
    assert row(report, "face")["hidden_foreign_px"] == 20 * 100

    # Twin bases resolve the same way: capitalised and alias
    # twins find their shipped base section.
    report = run([("face", "cutout",
                   paint((40, 20, 90, 120), SKIN_LIGHT)),
                  ("Face_inpainted", "completed", face)],
                 ["face"])
    assert not report["problems"]
    twin = row(report, "Face_inpainted")
    assert twin["hidden_foreign_px"] == 70 * 100
    assert not twin["defects"]
    report = run([("bottomwear", "cutout",
                   paint((40, 20, 90, 120), CLOTH)),
                  ("skirt_inpainted", "completed", cloth)],
                 ["bottomwear"])
    assert not report["problems"]
    assert row(report, "skirt_inpainted")[
        "hidden_foreign_px"] == 70 * 100


def test_unknown_combined_layers_named_never_judged_or_occluders(
        tmp_path):
    """Cycle 5273 (mirror of edgeclean 5272 / debris 5271):
    unknown layers (user-combined "front hair combined", bare
    "hair", lookalikes) were never named -- a combined layer
    shipped kind "combined" was silently counted as a cutout
    exclusion (both stored sheet combine proofs, problems []),
    a completed unknown was judged as a cel part at the
    default motion factor, an unknown _inpainted twin judged
    against its unknown base, and a combined layer later in
    composite order occluded real layers, inventing redraw
    territory under a joined piece.  Unknowns are now named
    problems (pixels unaccounted) on the usable plate only,
    never judged and never occluders; a combined-only
    manifest names the unknown beside the omission."""
    root = str(tmp_path)

    def paint(rect, rgba):
        def _paint(_arr, img):
            _rect(img, *rect, rgba)
        return _paint

    face = paint((40, 20, 160, 120), SKIN_LIGHT)
    hair = paint((90, 20, 110, 120), HAIR)
    combined = paint((120, 20, 140, 120), HAIR)
    bare = paint((170, 20, 190, 60), HAIR)
    bare_twin = paint((165, 15, 195, 65), HAIR)
    specs = [("face", "completed", face),
             ("front hair", "cutout", hair),
             ("front hair combined", "completed", combined),
             ("front hair combined", "completed", combined),
             ("hair", "completed", bare),
             ("hair_inpainted", "completed", bare_twin)]
    d = _result(root, specs,
                ["face", "front hair", "front hair combined",
                 "hair"])
    report = judge_cel_completion(
        d, os.path.join(root, "proto"))
    problems = report["problems"]
    # Each unknown named once (duplicate keeps duplicate
    # naming), including the unknown twin.
    for name in ("front hair combined", "hair",
                 "hair_inpainted"):
        named = [p for p in problems
                 if p.startswith(f"{name}: unknown taxonomy")]
        assert len(named) == 1, (name, problems)
        assert "unaccounted" in named[0]
    assert any("duplicate layer name" in p for p in problems)
    # Only the real completed layer judges; the combined
    # strip is not an occluder, so hidden territory is the
    # front-hair strip alone.
    rows = {r["name"]: r for r in report["layers"]}
    assert set(rows) == {"face"}
    assert rows["face"]["hidden_foreign_px"] == 20 * 100
    assert {o["name"] for o in rows["face"]["occluders"]} \
        == {"front hair"}
    # Unknowns are not silently counted as cutout/scene.
    assert report["excluded"] == {"cutout": 1, "scene": 0}

    # Combined-only: unknown named beside the omission,
    # never a clean empty report.
    d2 = _result(os.path.join(root, "only"),
                 [("topwear combined", "completed",
                   paint((40, 20, 160, 120), CLOTH))],
                 ["topwear combined"])
    report = judge_cel_completion(
        d2, os.path.join(root, "proto2"))
    assert report["layers"] == []
    assert any(p.startswith("topwear combined: unknown")
               for p in report["problems"])
    assert any("no completed layers judged" in p
               for p in report["problems"])

    # An unusable (alpha-less) unknown plate is named only
    # for its plate, not also as unknown.
    d3 = os.path.join(root, "flat", "result")
    os.makedirs(os.path.join(d3, "layers"))
    Image.new("RGB", (W, H), (90, 60, 120)).save(
        os.path.join(d3, "layers", "L000.png"))
    with open(os.path.join(d3, "manifest.json"), "w") as f:
        json.dump({"layers": [{"name": "hair combined",
                               "file": "layers/L000.png",
                               "kind": "completed",
                               "parent": None}],
                   "composite_order": ["hair combined"],
                   "canvas": {"width": W, "height": H}}, f)
    report = judge_cel_completion(
        d3, os.path.join(root, "proto3"))
    assert any("no alpha channel" in p
               for p in report["problems"])
    assert not any("unknown taxonomy" in p
                   for p in report["problems"])


def test_known_name_joined_layers_named_never_judged_or_occluders(
        tmp_path):
    """Cycle 5290 (mirror of gate 10 / debris+edgeclean 5289):
    a join under a known name judged clean in every role --
    "face" combined_from face+neck rebuilt as the blank face,
    a kind-combined "front hair" occluded topwear, and the
    joined face supplied its twin's redraw territory, all
    problems [].  Joins are now named on the usable plate,
    never judged/occluder/twin base; single-constituent,
    duplicate-constituent and non-list spellings stay clean,
    an unknown join carries both reasons, and a joined-only
    manifest names the omission beside it."""
    root = str(tmp_path)

    def paint(rect, rgba):
        def _paint(_arr, img):
            _rect(img, *rect, rgba)
        return _paint

    def mutate(d, edits):
        path = os.path.join(d, "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        for idx, fields in edits.items():
            manifest["layers"][idx].update(fields)
        with open(path, "w") as f:
            json.dump(manifest, f)

    specs = [("face", "completed",
              paint((40, 20, 160, 120), SKIN_LIGHT)),
             ("face_inpainted", "completed",
              paint((35, 15, 165, 125), SKIN_LIGHT)),
             ("topwear", "completed",
              paint((40, 130, 160, 155), CLOTH)),
             ("front hair", "cutout",
              paint((90, 130, 110, 155), HAIR)),
             ("front hair combined", "completed",
              paint((120, 20, 140, 120), HAIR)),
             ("neck", "completed",
              paint((170, 20, 190, 60), SKIN_LIGHT)),
             ("ear-l", "completed",
              paint((170, 70, 190, 100), SKIN_LIGHT)),
             ("mouth", "completed",
              paint((170, 110, 190, 130), SKIN_SHADE))]
    d = _result(root, specs,
                ["face", "topwear", "front hair",
                 "front hair combined", "neck", "ear-l",
                 "mouth"])
    mutate(d, {0: {"combined_from": ["face", "neck"]},
               3: {"kind": "combined"},
               4: {"combined_from": ["front hair",
                                     "back hair"]},
               5: {"combined_from": ["neck"]},
               6: {"combined_from": ["ear-l", "ear-l"]},
               7: {"combined_from": "mouth+neck"}})
    report = judge_cel_completion(
        d, os.path.join(root, "proto"))
    problems = report["problems"]
    for name in ("face", "front hair",
                 "front hair combined"):
        named = [p for p in problems
                 if p.startswith(f"{name}: combined layer")]
        assert len(named) == 1, (name, problems)
        assert "unaccounted" in named[0]
    assert any(p.startswith("front hair combined: unknown")
               for p in problems)
    for name in ("neck", "ear-l", "mouth"):
        assert not any(p.startswith(f"{name}: combined")
                       for p in problems)
    rows = {r["name"]: r for r in report["layers"]}
    assert set(rows) == {"face_inpainted", "topwear", "neck",
                         "ear-l", "mouth"}
    # Joined base supplies no redraw territory; joined
    # occluder invents none.
    assert any("combined layer" in x
               for x in rows["face_inpainted"]["defects"])
    assert rows["topwear"]["occluders"] == []
    assert rows["topwear"]["hidden_foreign_px"] == 0
    assert report["excluded"] == {"cutout": 0, "scene": 0}

    # Joined-only: join named beside the omission.
    d2 = _result(os.path.join(root, "only"),
                 [("topwear", "completed",
                   paint((40, 20, 160, 120), CLOTH))],
                 ["topwear"])
    mutate(d2, {0: {"combined_from": ["topwear",
                                      "bottomwear"]}})
    report = judge_cel_completion(
        d2, os.path.join(root, "proto2"))
    assert report["layers"] == []
    assert any(p.startswith("topwear: combined layer")
               for p in report["problems"])
    assert any("no completed layers judged" in p
               for p in report["problems"])

    # Kind-combined single constituent is a rename: not
    # named joined (still a cutout exclusion by kind).
    d3 = _result(os.path.join(root, "rename"),
                 [("face", "combined",
                   paint((40, 20, 160, 120), SKIN_LIGHT))],
                 ["face"])
    mutate(d3, {0: {"combined_from": ["face"]}})
    report = judge_cel_completion(
        d3, os.path.join(root, "proto3"))
    assert not any("combined layer" in p
                   for p in report["problems"])
    assert report["excluded"] == {"cutout": 1, "scene": 0}

    # Duplicate join skipped as a duplicate only; the clean
    # first plate still judges.
    face = paint((40, 20, 160, 120), SKIN_LIGHT)
    d4 = _result(os.path.join(root, "dup"),
                 [("face", "completed", face),
                  ("face", "completed", face)], ["face"])
    mutate(d4, {1: {"combined_from": ["face", "neck"]}})
    report = judge_cel_completion(
        d4, os.path.join(root, "proto4"))
    assert any("duplicate layer name" in p
               for p in report["problems"])
    assert not any("combined layer" in p
                   for p in report["problems"])
    assert [r["name"] for r in report["layers"]] == ["face"]

    # Unusable joined plate named only for its plate.
    d5 = os.path.join(root, "flat", "result")
    os.makedirs(os.path.join(d5, "layers"))
    Image.new("RGB", (W, H), (245, 220, 200)).save(
        os.path.join(d5, "layers", "L000.png"))
    with open(os.path.join(d5, "manifest.json"), "w") as f:
        json.dump({"layers": [{"name": "face",
                               "file": "layers/L000.png",
                               "kind": "completed",
                               "parent": None,
                               "combined_from":
                                   ["face", "neck"]}],
                   "composite_order": ["face"],
                   "canvas": {"width": W, "height": H}}, f)
    report = judge_cel_completion(
        d5, os.path.join(root, "proto5"))
    assert any("no alpha channel" in p
               for p in report["problems"])
    assert not any("combined layer" in p
                   for p in report["problems"])


def test_apply_flat_cel_rebuilds_smear_only(tmp_path):
    """Queue item 2 seventh wiring step (cycle 5308): applying
    the judge replaces a completed layer whose hidden fill
    smears off its visible bands with the band-snapped
    rebuild (visible px byte-identical, claimed territory
    unchanged, manifest pixels/bbox refreshed), while an
    unverifiable layer is withheld counted.  A judge refusal
    (unknown joined layer) applies nothing.  Behind a flag,
    default off; sheet splits accept and aggregate it."""
    import inspect

    from amvcharsplit.celcomplete import apply_flat_cel
    from amvcharsplit.split import split_image, split_sheet

    def face(_arr, img):
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)
        arr = np.asarray(img).copy()
        for x in range(90, 110):
            for y in range(20, 120):
                t = (x - 90) / 19.0
                arr[y, x] = (int(120 + 100 * t), 60,
                             int(160 - 80 * t), 255)
        img.paste(Image.fromarray(arr), (0, 0))

    def hair(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    def topwear(_arr, img):
        _rect(img, 40, 130, 160, 155, CLOTH)

    def eyewhite(_arr, img):
        _rect(img, 10, 10, 14, 14, SKIN_LIGHT)

    specs = [("topwear", "completed", topwear),
             ("face", "completed", face),
             ("eyewhite-l", "cutout", eyewhite),
             ("front hair", "cutout", hair)]
    d = _result(str(tmp_path), specs, [s[0] for s in specs])
    man = json.load(open(os.path.join(d, "manifest.json")))
    face_rec = next(r for r in man["layers"]
                    if r["name"] == "face")
    before = np.asarray(Image.open(
        os.path.join(d, face_rec["file"])).convert("RGBA"))
    summary = apply_flat_cel(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["rebuilt_applied"] == ["face"]
    assert summary["changed"] == ["face"]
    assert summary["repainted_px"] == 20 * 100
    assert summary["withheld"] == {
        "topwear": {"px": 0, "reasons": {
            "unverifiable-no-hidden-px": 0}}}
    after = np.asarray(Image.open(
        os.path.join(d, face_rec["file"])).convert("RGBA"))
    # Visible px untouched; claim unchanged; hidden strip now
    # on the visible skin bands, not the smear.
    visible = np.ones((H, W), bool)
    visible[20:120, 90:110] = False
    assert np.array_equal(after[visible], before[visible])
    assert np.array_equal(after[..., 3] > 12,
                          before[..., 3] > 12)
    assert tuple(after[30, 100, :3]) in (
        SKIN_LIGHT[:3], SKIN_SHADE[:3])
    man = json.load(open(os.path.join(d, "manifest.json")))
    face_rec = next(r for r in man["layers"]
                    if r["name"] == "face")
    assert face_rec["pixels"] == int((after[..., 3] > 12).sum())
    assert face_rec["bbox"] == [40, 20, 160, 120]

    # Judge refusal applies nothing.
    root2 = os.path.join(str(tmp_path), "refuse")
    os.makedirs(root2)
    d2 = _result(root2, specs, [s[0] for s in specs])
    man_path = os.path.join(d2, "manifest.json")
    man = json.load(open(man_path))
    Image.new("RGBA", (W, H), (0, 0, 0, 0)).save(
        os.path.join(d2, "layers", "joined.png"))
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    face_rec = next(r for r in man["layers"]
                    if r["name"] == "face")
    before = np.asarray(Image.open(
        os.path.join(d2, face_rec["file"])).convert("RGBA"))
    summary = apply_flat_cel(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    after = np.asarray(Image.open(
        os.path.join(d2, face_rec["file"])).convert("RGBA"))
    assert np.array_equal(after, before)

    assert inspect.signature(
        split_image).parameters["clean_cel"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_cel=True)
    except ValueError as e:
        raise AssertionError(f"clean_cel refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_cel"' in src
    assert 'manifest["flat_cel"]' in src


def test_apply_flat_cel_withholds_already_cel(tmp_path):
    """Cycle 5308 guard: a stored fill already on-palette is
    withheld whole (the judge's stored-already-cel honesty
    gate), nothing changed -- repainting a correct cel fill
    would only risk the art."""
    from amvcharsplit.celcomplete import apply_flat_cel

    def face(_arr, img):
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)

    def hair(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    specs = [("face", "completed", face),
             ("front hair", "cutout", hair)]
    d = _result(str(tmp_path), specs, [s[0] for s in specs])
    summary = apply_flat_cel(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["changed"] == []
    assert summary["rebuilt_applied"] == []
    assert summary["withheld"] == {
        "face": {"px": 20 * 100, "reasons": {
            "stored-already-cel": 20 * 100}}}


def test_apply_flat_cel_withholds_face_without_eye_stack(tmp_path):
    """Cycle 5308 guard from the stored crops: the sheet side
    view's pink hair mass named "face" has no iris/eyewhite
    stack; repainting its hidden fill would cement the wrong
    section (mirror of face-plate 5306), so it is withheld
    whole and counted."""
    from amvcharsplit.celcomplete import apply_flat_cel

    def face(_arr, img):
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)
        arr = np.asarray(img).copy()
        arr[20:120, 90:110] = (120, 60, 160, 255)
        img.paste(Image.fromarray(arr), (0, 0))

    def hair(_arr, img):
        _rect(img, 90, 20, 110, 120, HAIR)

    specs = [("face", "completed", face),
             ("front hair", "cutout", hair)]
    d = _result(str(tmp_path), specs, [s[0] for s in specs])
    summary = apply_flat_cel(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["changed"] == []
    assert summary["withheld"] == {
        "face": {"px": 20 * 100, "reasons": {
            "face-no-eye-stack": 20 * 100}}}


def test_apply_flat_cel_withholds_deep_hidden_territory(tmp_path):
    """Cycle 5308 guard from the stored crops: hidden territory
    deeper than a cel margin (sheet side topwear depth 24
    repainted into a dark slab, side hair base 14.9; legitimate
    face/iris fills <= 8.9) is a whole occluded section, withheld
    whole for decomposition, not band-snapped."""
    from amvcharsplit.celcomplete import apply_flat_cel

    def face(_arr, img):
        _rect(img, 40, 20, 160, 80, SKIN_LIGHT)
        _rect(img, 40, 80, 160, 120, SKIN_SHADE)
        arr = np.asarray(img).copy()
        arr[20:120, 70:130] = (120, 60, 160, 255)
        img.paste(Image.fromarray(arr), (0, 0))

    def hair(_arr, img):
        _rect(img, 70, 20, 130, 120, HAIR)

    def eyewhite(_arr, img):
        _rect(img, 10, 10, 14, 14, SKIN_LIGHT)

    specs = [("face", "completed", face),
             ("eyewhite-l", "cutout", eyewhite),
             ("front hair", "cutout", hair)]
    d = _result(str(tmp_path), specs, [s[0] for s in specs])
    summary = apply_flat_cel(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["changed"] == []
    assert summary["withheld"] == {
        "face": {"px": 60 * 100, "reasons": {
            "hidden-too-deep": 60 * 100}}}
