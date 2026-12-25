"""Audit D2: blink / eye-motion QA.

Fixtures replicate the stored patterns: schoolgirl (no
eyewhites, glasses mass over the eyes), sheet front (speck
irises, no face -- blink impossible), iris pinned in its
pocket, brow already under the fringe, glasses behind the
iris in z with a dangling parent.  A clean stack must produce
zero defects -- the judge must not be always-fail.  Lid
proposals are redrawn, never recovered art.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.eyemotion import format_report, judge_eye_motion

W, H = 200, 160
SKIN = (240, 211, 195, 255)
IRIS = (110, 70, 62, 255)
WHITE = (250, 250, 252, 255)
HAIR = (60, 50, 90, 255)
DARK = (30, 25, 25, 255)


def _result(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, blobs, parent, z) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = img.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname,
                       "parent": parent, "z": z})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def _clean_eye(cx, side):
    # Eyewhite pocket 40x24, iris 16x16 centred with travel
    # room every way, lash strip on top, brow above, hair
    # clear above the brow.
    return [
        (f"eyewhite-{side}",
         [(cx - 20, 60, cx - 8, 84, WHITE),
          (cx + 8, 60, cx + 20, 84, WHITE),
          (cx - 8, 60, cx + 8, 64, WHITE),
          (cx - 8, 80, cx + 8, 84, WHITE)], "face", 200),
        (f"iris-{side} (full circle)",
         [(cx - 8, 64, cx + 8, 80, IRIS)], f"eyewhite-{side}",
         210),
        (f"eyelash-{side}", [(cx - 20, 57, cx + 20, 60, DARK)],
         "face", 230),
        (f"eyebrow-{side}", [(cx - 16, 44, cx + 16, 48, DARK)],
         "face", 270),
    ]


def test_clean_stack_moves_and_blinks(tmp_path):
    specs = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
             ("front hair", [(20, 10, 180, 34, HAIR)],
              "face", 150)]
    specs += _clean_eye(60, "l") + _clean_eye(140, "r")
    specs.append(("glasses",
                  [(36, 56, 84, 58, DARK), (116, 56, 164, 58,
                                            DARK),
                   (84, 56, 116, 58, DARK)], "face", 325))
    d = _result(str(tmp_path), specs)
    out = os.path.join(str(tmp_path), "proto")
    report = judge_eye_motion(d, out)
    view = report["views"][0]
    assert view["defects"] == [], view["defects"]
    for side in ("l", "r"):
        eye = view["eyes"][side]
        assert eye["blink"]["verdict"] == "lid-derivable"
        assert eye["iris_travel"]["verdict"] == "travel-ok"
        assert eye["brow_travel"]["verdict"] == "travel-ok"
        assert os.path.exists(os.path.join(
            out, eye["lid_proposal"]))
    assert "redrawn" in format_report(report)


def test_no_face_no_eyewhite_blink_impossible(tmp_path):
    # Sheet-front pattern: speck irises, no face/eyewhite.
    specs = [("front iris-l (full circle)",
              [(60, 50, 62, 52, IRIS)], "front eyewhite-l", 210),
             ("front iris-r (full circle)",
              [(138, 50, 141, 53, IRIS)], "front eyewhite-r",
              220)]
    d = _result(str(tmp_path), specs)
    report = judge_eye_motion(d, os.path.join(str(tmp_path),
                                              "proto"))
    view = report["views"][0]
    text = "\n".join(view["defects"])
    assert "no face layer" in text
    assert "no eyewhite pocket" in text
    assert view["eyes"]["l"]["blink"]["verdict"] == \
        "impossible-no-face"
    assert "lid_proposal" not in view["eyes"]["l"]


def test_pinned_iris_and_double_cover_named(tmp_path):
    # Iris fills the pocket left/right and overlaps eyewhite.
    specs = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
             ("eyewhite-l", [(40, 60, 80, 84, WHITE)],
              "face", 200),
             ("iris-l (full circle)",
              [(40, 62, 80, 82, IRIS)], "eyewhite-l", 210),
             ("eyelash-l", [(40, 57, 80, 60, DARK)],
              "face", 230)]
    d = _result(str(tmp_path), specs)
    report = judge_eye_motion(d, os.path.join(str(tmp_path),
                                              "proto"))
    view = report["views"][0]
    text = "\n".join(view["defects"])
    assert "pinned left, right" in text
    assert "double cover" in text
    travel = view["eyes"]["l"]["iris_travel"]
    assert travel["clearance_px"]["left"] == 0
    assert travel["iris_eyewhite_overlap_px"] == 40 * 20


def test_brow_under_hair_and_glasses_faults(tmp_path):
    specs = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
             ("front hair", [(20, 10, 180, 50, HAIR)],
              "face", 150)]
    specs += _clean_eye(60, "l")
    # Glasses below iris in z, dangling parent, over the iris.
    specs.append(("glasses", [(52, 68, 68, 72, DARK)],
                  "missing-head", 205))
    d = _result(str(tmp_path), specs)
    report = judge_eye_motion(d, os.path.join(str(tmp_path),
                                              "proto"))
    view = report["views"][0]
    text = "\n".join(view["defects"])
    assert "already under hair" in text
    assert "not above iris-l" in text
    # "missing-head" is an unknown base, so cycle 5275 names
    # it unknown/scene, not merely absent.
    assert "unknown/scene layer" in text
    assert "blink lid must sweep under the frames" in text
    assert view["eyes"]["l"]["brow_travel"]["verdict"] == \
        "already-under-hair"


def test_lid_mostly_invented_when_path_is_hair(tmp_path):
    # Face exists but the travel path above the eye is hair,
    # not skin: the lid colour would be invented.
    specs = [("face", [(20, 90, 180, 140, SKIN)], None, 130),
             ("front hair", [(20, 10, 180, 57, HAIR)],
              "face", 150)]
    specs += _clean_eye(60, "l")
    d = _result(str(tmp_path), specs)
    report = judge_eye_motion(d, os.path.join(str(tmp_path),
                                              "proto"))
    eye = report["views"][0]["eyes"]["l"]
    assert eye["blink"]["verdict"] == "lid-mostly-invented"
    assert eye["blink"]["face_skin_frac"] < 0.35


def test_missing_manifest_is_a_problem_not_a_crash(tmp_path):
    report = judge_eye_motion(str(tmp_path),
                              os.path.join(str(tmp_path), "o"))
    assert report["problems"]
    assert report["views"] == []


def test_unusable_plates_and_shapes_named(tmp_path):
    # Cycle 5208, mirror of piece-count 5207: wrong shapes
    # crashed judge_eye_motion, an alpha-less face/iris
    # converted to a full-canvas slab, a thumbnail crashed
    # the mask arithmetic, duplicate names kept the larger
    # plate, a string glasses z crashed while a NaN z and an
    # int parent passed unnamed, and an unreadable manifest
    # wrote no report.json.
    root = str(tmp_path)

    def specs():
        out = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
               ("front hair", [(20, 10, 180, 34, HAIR)],
                "face", 150)]
        out += _clean_eye(60, "l")
        out.append(("glasses", [(36, 56, 84, 58, DARK)],
                    "face", 325))
        return out

    counter = [0]

    def case(mutate=None, spec_list=None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        d = _result(sub, spec_list or specs())
        if mutate:
            with open(os.path.join(d, "manifest.json")) as f:
                man = json.load(f)
            mutate(d, man)
            with open(os.path.join(d, "manifest.json"),
                      "w") as f:
                json.dump(man, f)
        out = os.path.join(sub, "proto")
        return d, out, judge_eye_motion(d, out)

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    def eye(report):
        return report["views"][0]["eyes"]["l"]

    def problems(report, needle):
        return [p for p in report["problems"] if needle in p]

    # Wrong shapes named; the healthy eye still judges.
    def wrong_shapes(d, man):
        man["layers"] += ["face", {"name": 3},
                          {"file": "layers/L000.png"},
                          {"name": "neck", "file": 3}]
        glasses = next(l for l in man["layers"]
                       if l["name"] == "glasses")
        glasses["parent"] = 3
        glasses["z"] = "high"
    _d, _o, report = case(wrong_shapes)
    text = "\n".join(report["problems"])
    for needle in ("is not an object", "unusable name 3",
                   "unusable name None", "unusable file 3",
                   "unusable parent 3", "unusable z 'high'"):
        assert needle in text, needle
    assert eye(report)["blink"]["verdict"] == "lid-derivable"

    # List / string / missing manifest: named, report.json.
    for payload in ([], {"layers": "face"}, None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        if payload is not None:
            with open(os.path.join(sub, "manifest.json"),
                      "w") as f:
                json.dump(payload, f)
        out = os.path.join(sub, "proto")
        report = judge_eye_motion(sub, out)
        assert report["problems"] and report["views"] == []
        assert os.path.isfile(os.path.join(out, "report.json"))

    # Alpha-less face/iris excluded, never a slab.
    def flat(name):
        def mutate(d, man):
            Image.new("RGB", (W, H), SKIN[:3]).save(
                layer_file(d, man, name))
        return mutate
    _d, _o, report = case(flat("face"))
    assert problems(report, "no alpha channel")
    assert eye(report)["blink"]["verdict"] == \
        "impossible-no-face"
    assert "lid_proposal" not in eye(report)
    _d, _o, report = case(flat("iris-l (full circle)"))
    assert problems(report, "no alpha channel")
    assert "iris" not in eye(report)["parts"]

    # Thumbnail iris listed first / thumbnail face: excluded
    # against the canvas, healthy parts still judge.
    def thumb(name, first=False):
        def mutate(d, man):
            Image.new("RGBA", (10, 10), IRIS).save(
                layer_file(d, man, name))
            if first:
                man["layers"].sort(
                    key=lambda l: l["name"] != name)
        return mutate
    _d, _o, report = case(thumb("iris-l (full circle)", True))
    assert problems(report, "not the 200x160 canvas")
    assert "iris" not in eye(report)["parts"]
    assert eye(report)["parts"]["eyewhite"] > 0
    _d, _o, report = case(thumb("face"))
    assert problems(report, "not the 200x160 canvas")
    assert eye(report)["blink"]["verdict"] == \
        "impossible-no-face"

    # No canvas record: named, modal plate size judges.
    def no_canvas(d, man):
        man.pop("canvas")
        Image.new("RGBA", (10, 10), IRIS).save(
            layer_file(d, man, "iris-l (full circle)"))
    _d, _o, report = case(no_canvas)
    assert problems(report, "canvas is missing")
    assert problems(report, "view plate size")
    assert "iris" not in eye(report)["parts"]

    # Duplicate iris keeps the first usable plate, both
    # orders; an alias second layer never replaces it.
    def dup_iris(d, man):
        fname = "layers/dup.png"
        img = Image.new("RGBA", (W, H), IRIS)
        img.save(os.path.join(d, fname))
        man["layers"].append(
            {"name": "iris-l (full circle)", "file": fname,
             "parent": "eyewhite-l", "z": 210})
    _d, _o, report = case(dup_iris)
    assert problems(report, "duplicate layer name")
    assert eye(report)["parts"]["iris"] == 16 * 16

    def flat_first_dup(d, man):
        flat("iris-l (full circle)")(d, man)
        dup_iris(d, man)
        # Healthy duplicate carries the clean iris, not a slab.
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = img.load()
        for y in range(64, 80):
            for x in range(52, 68):
                px[x, y] = IRIS
        img.save(os.path.join(d, "layers/dup.png"))
    _d, _o, report = case(flat_first_dup)
    assert problems(report, "no alpha channel")
    assert not problems(report, "duplicate layer name")
    assert eye(report)["parts"]["iris"] == 16 * 16

    def alias_iris(d, man):
        fname = "layers/alias.png"
        Image.new("RGBA", (W, H), IRIS).save(
            os.path.join(d, fname))
        man["layers"].append(
            {"name": "iris-l", "file": fname,
             "parent": "eyewhite-l", "z": 210})
    _d, _o, report = case(alias_iris)
    assert problems(report, "second iris-l layer")
    assert eye(report)["parts"]["iris"] == 16 * 16

    # Piece-numbered iris sections union into one part.
    piece_specs = [s for s in specs()
                   if not s[0].startswith("iris")]
    piece_specs += [
        ("iris-l piece 01", [(52, 64, 60, 80, IRIS)],
         "eyewhite-l", 210),
        ("iris-l piece 02", [(60, 64, 68, 80, IRIS)],
         "eyewhite-l", 210)]
    _d, _o, report = case(spec_list=piece_specs)
    assert report["problems"] == [], report["problems"]
    assert eye(report)["parts"]["iris"] == 16 * 16
    assert eye(report)["iris_travel"]["verdict"] == "travel-ok"

    # Directory file named once; NaN glasses z named.
    def dir_face(d, man):
        os.makedirs(os.path.join(d, "layers", "dir"))
        next(l for l in man["layers"]
             if l["name"] == "face")["file"] = "layers/dir"
        next(l for l in man["layers"]
             if l["name"] == "glasses")["z"] = float("nan")
    _d, _o, report = case(dir_face)
    assert len(problems(report, "face: file")) == 1
    assert problems(report, "unusable z nan")
    assert eye(report)["blink"]["verdict"] == \
        "impossible-no-face"

    # CLI: problems rc 1 even when eyes judged, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb("iris-l (full circle)", True))
    assert partsplit.main(["eye-motion", bad, "--out",
                           os.path.join(root, "cli_bad")]) == 1
    good, _o, _r = case()
    assert partsplit.main(["eye-motion", good, "--out",
                           os.path.join(root, "cli_good")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["eye-motion", good, "--out",
                           os.path.join(blocker, "out")]) == 2


if __name__ == "__main__":
    import tempfile
    for fn in (test_clean_stack_moves_and_blinks,
               test_no_face_no_eyewhite_blink_impossible,
               test_pinned_iris_and_double_cover_named,
               test_brow_under_hair_and_glasses_faults,
               test_lid_mostly_invented_when_path_is_hair,
               test_missing_manifest_is_a_problem_not_a_crash,
               test_unusable_plates_and_shapes_named):
        with tempfile.TemporaryDirectory() as td:
            class _P(str):
                pass
            fn(_P(td))
        print(f"ok {fn.__name__}")


def test_glasses_parent_resolves_through_taxonomy(tmp_path):
    """Loop cycle 5254 (mirror of aeplan 5250): glasses
    parented to "Face" for the emitted "face" read as frames
    that would not follow the head.  Lookalike and ambiguous
    parents still defect."""
    def parent_defects(root, specs):
        d = _result(root, specs)
        report = judge_eye_motion(
            d, os.path.join(root, "proto"))
        return [x for v in report["views"]
                for x in v["defects"] if "parent" in x]

    face = ("face", [(20, 10, 180, 140, SKIN)], None, 130)
    glasses = ("glasses", [(36, 56, 164, 58, DARK)],
               "Face", 325)
    assert parent_defects(
        os.path.join(str(tmp_path), "variant"),
        [face, glasses]) == []
    lookalike = ("glasses", glasses[1], "faceplate", 325)
    defects = parent_defects(
        os.path.join(str(tmp_path), "lookalike"),
        [face, lookalike])
    assert len(defects) == 1 and "faceplate" in defects[0]
    ambiguous = ("glasses", glasses[1], "FACE", 325)
    defects = parent_defects(
        os.path.join(str(tmp_path), "ambiguous"),
        [face,
         ("Face", [(20, 145, 180, 155, SKIN)], None, 131),
         ambiguous])
    assert len(defects) == 1 and "'FACE'" in defects[0]


def test_unknown_combined_twin_parent_and_omission_named(tmp_path):
    # Cycle 5275: unknown _inpainted twin counted as a routine
    # exclusion, glasses parented to the combined layer passed
    # as following the head, combined-only read empty-clean.
    from amvcharsplit.eyemotion import SCENE_BASES
    from amvcharsplit.taxonomy import CLASSES
    assert set(SCENE_BASES) == {
        b for b, (_f, kind, _s) in CLASSES.items()
        if kind == "scene"}
    specs = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
             ("front hair combined", [(20, 10, 180, 34, HAIR)],
              "face", 150),
             ("background", [(0, 0, W, H, DARK)], None, 1),
             ("eyes combined_inpainted", [(36, 56, 84, 84, DARK)],
              None, 0),
             ("eyes combined_inpainted", [(36, 56, 84, 84, DARK)],
              None, 0),
             ("eyewhite-l_inpainted", [(40, 60, 80, 84, WHITE)],
              None, 0)]
    specs += _clean_eye(60, "l")
    specs.append(("glasses", [(36, 56, 84, 58, DARK)],
                  "front hair combined", 325))
    d = _result(str(tmp_path), specs)
    report = judge_eye_motion(d, os.path.join(str(tmp_path), "o"))
    text = "\n".join(report["problems"])
    assert "front hair combined: unknown base" in text
    # Unknown twin named once, not a routine exclusion; the
    # known eyewhite twin still counts as excluded.
    assert text.count("eyes combined_inpainted") == 1
    assert report["excluded"] == {"inpainted": 1}
    defects = "\n".join(report["views"][0]["defects"])
    assert "unknown/scene layer" in defects
    assert "front hair combined" in defects
    # Healthy eye still judged; no omission beside a real view.
    assert report["views"][0]["eyes"]["l"]["blink"]["verdict"] == \
        "lid-derivable"
    assert "no eye parts judged" not in text
    # Scene parent likewise; absent known parent keeps wording.
    for parent, needle in (("background", "unknown/scene layer"),
                           ("neck", "is not an emitted layer")):
        sub = os.path.join(str(tmp_path), parent)
        os.makedirs(sub)
        specs2 = [s if s[0] != "glasses" else
                  ("glasses", s[1], parent, s[3]) for s in specs]
        d2 = _result(sub, specs2)
        r2 = judge_eye_motion(d2, os.path.join(sub, "o"))
        assert needle in "\n".join(r2["views"][0]["defects"])
    # Combined-only: unknown + omission, no invented view.
    sub = os.path.join(str(tmp_path), "only")
    os.makedirs(sub)
    d3 = _result(sub, [("eyes combined",
                        [(36, 56, 84, 84, DARK)], None, 1)])
    r3 = judge_eye_motion(d3, os.path.join(sub, "o"))
    assert r3["views"] == []
    text3 = "\n".join(r3["problems"])
    assert "eyes combined: unknown base" in text3
    assert "no eye parts judged" in text3


def test_known_name_joined_layers_named_never_judged(tmp_path):
    """Cycle 5290 (mirror of gate 10 / debris+edgeclean 5289):
    a join under a known name judged clean in every role --
    joined face/front hair supplied skin and the brow union,
    glasses parented to the joined face passed, a joined
    twin counted as a routine exclusion, joined iris/brow/
    glasses judged as the clean parts, all problems [].
    Joins are now named on the usable plate and excluded
    from every role; clean spellings stay clean, an unknown
    join carries both reasons, joined-only names the
    omission."""
    root = str(tmp_path)

    def mutate(d, edits):
        path = os.path.join(d, "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        for idx, fields in edits.items():
            manifest["layers"][idx].update(fields)
        with open(path, "w") as f:
            json.dump(manifest, f)

    specs = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
             ("front hair", [(20, 10, 180, 34, HAIR)],
              "face", 150),
             ("front hair combined", [(20, 10, 180, 34, HAIR)],
              "face", 151),
             ("eyewhite-l_inpainted",
              [(40, 60, 80, 84, WHITE)], None, 0)]
    specs += _clean_eye(60, "l")
    specs.append(("glasses", [(36, 56, 84, 58, DARK)],
                  "face", 325))
    d = _result(root, specs)
    mutate(d, {0: {"combined_from": ["face", "neck"]},
               1: {"kind": "combined"},
               2: {"combined_from": ["front hair",
                                     "back hair"]},
               3: {"combined_from": ["eyewhite-l",
                                     "eyewhite-r"]}})
    report = judge_eye_motion(d, os.path.join(root, "o"))
    text = "\n".join(report["problems"])
    for name in ("face", "front hair",
                 "front hair combined",
                 "eyewhite-l_inpainted"):
        assert f"{name}: combined layer" in text, name
    assert "front hair combined: unknown base" in text
    assert report["excluded"] == {"inpainted": 0}
    view = report["views"][0]
    eye = view["eyes"]["l"]
    assert eye["blink"]["verdict"] == "impossible-no-face"
    assert eye["brow_travel"]["verdict"] == \
        "no-hair-to-collide"
    defects = "\n".join(view["defects"])
    assert "parent 'face' is a combined layer" in defects

    # Joined iris/brow/glasses are not the clean parts.
    sub = os.path.join(root, "parts")
    os.makedirs(sub)
    specs2 = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
              ("front hair", [(20, 10, 180, 34, HAIR)],
               "face", 150)]
    specs2 += _clean_eye(60, "l")
    specs2.append(("glasses", [(36, 56, 84, 58, DARK)],
                   "face", 325))
    d2 = _result(sub, specs2)
    # iris is index 3, eyebrow 5, glasses 6 in specs2.
    mutate(d2, {3: {"combined_from": ["iris-l", "iris-r"]},
                5: {"kind": "combined"},
                6: {"combined_from": ["glasses", "face"]}})
    r2 = judge_eye_motion(d2, os.path.join(sub, "o"))
    text2 = "\n".join(r2["problems"])
    for name in ("iris-l (full circle)", "eyebrow-l",
                 "glasses"):
        assert f"{name}: combined layer" in text2, name
    eye2 = r2["views"][0]["eyes"]["l"]
    assert "iris" not in eye2["parts"]
    assert "brow_travel" not in eye2
    assert "glasses" not in r2["views"][0]

    # Clean spellings: single constituent, duplicate
    # constituents, non-list combined_from judge normally.
    sub3 = os.path.join(root, "clean")
    os.makedirs(sub3)
    d3 = _result(sub3, specs2)
    mutate(d3, {0: {"combined_from": ["face", "face"]},
                1: {"combined_from": "front hair+back hair"},
                3: {"combined_from": ["iris-l"]}})
    r3 = judge_eye_motion(d3, os.path.join(sub3, "o"))
    assert r3["problems"] == []
    assert r3["views"][0]["eyes"]["l"]["blink"]["verdict"] \
        == "lid-derivable"

    # Joined-only: join beside the omission, no view.
    sub4 = os.path.join(root, "only")
    os.makedirs(sub4)
    d4 = _result(sub4, [("face", [(20, 10, 180, 140, SKIN)],
                         None, 130)])
    mutate(d4, {0: {"combined_from": ["face", "neck"]}})
    r4 = judge_eye_motion(d4, os.path.join(sub4, "o"))
    assert r4["views"] == []
    text4 = "\n".join(r4["problems"])
    assert "face: combined layer" in text4
    assert "no eye parts judged" in text4

    # Duplicate join skipped as a duplicate only.
    sub5 = os.path.join(root, "dup")
    os.makedirs(sub5)
    specs5 = [("face", [(20, 10, 180, 140, SKIN)], None, 130),
              ("face", [(20, 10, 180, 140, SKIN)], None, 131),
              ("front hair", [(20, 10, 180, 34, HAIR)],
               "face", 150)]
    specs5 += _clean_eye(60, "l")
    d5 = _result(sub5, specs5)
    mutate(d5, {1: {"combined_from": ["face", "neck"]}})
    r5 = judge_eye_motion(d5, os.path.join(sub5, "o"))
    text5 = "\n".join(r5["problems"])
    assert "duplicate layer name" in text5
    assert "combined layer" not in text5
    assert r5["views"][0]["eyes"]["l"]["blink"]["verdict"] \
        == "lid-derivable"

    # Unusable joined plate named only for its plate.
    sub6 = os.path.join(root, "flat")
    os.makedirs(sub6)
    specs6 = [("face", [(20, 10, 180, 140, SKIN)], None, 130)]
    specs6 += _clean_eye(60, "l")
    d6 = _result(sub6, specs6)
    Image.new("RGB", (W, H), SKIN[:3]).save(
        os.path.join(d6, "layers", "L000.png"))
    mutate(d6, {0: {"combined_from": ["face", "neck"]}})
    r6 = judge_eye_motion(d6, os.path.join(sub6, "o"))
    text6 = "\n".join(r6["problems"])
    assert "no alpha channel" in text6
    assert "combined layer" not in text6
