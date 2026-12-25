"""Audit B9: eye-stack repair prototype.

Fixture replicates the stored patterns: no eyewhites with
iris parents dangling to them and glasses mass mostly
outside the eyes (schoolgirl), skin-coloured eyewhite with
iris bigger than its pocket (full-body), speck iris +
one-eye glasses (sheet front), back-view phantoms.  A clean
stack must produce zero defects -- the judge must not be
always-fail.  Rebuilt parts are redrawn proposals, never
recovered art.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.eyestack import format_report, repair_eye_stack

W, H = 200, 160
SKIN = (240, 211, 195, 255)
IRIS = (110, 70, 62, 255)
WHITE = (250, 250, 252, 255)


def _png(path, blobs):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1, rgba in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = rgba
    img.save(path)


def _disc(cx, cy, r, rgba):
    return [(x, y, x + 1, y + 1, rgba)
            for y in range(cy - r, cy + r + 1)
            for x in range(cx - r, cx + r + 1)
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r]


def _result(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, blobs, parent) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "parent": parent})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def test_defects_named_and_rebuilds_refused(tmp_path):
    specs = [
        ("face", [(40, 10, 160, 110, SKIN)], None),
        # Left eye: skin-coloured white smaller than its iris.
        ("eyewhite-l", [(58, 48, 66, 56, SKIN)], "face"),
        ("iris-l (full circle)", _disc(70, 52, 9, IRIS),
         "eyewhite-l"),
        ("eyelash-l", [(58, 40, 82, 44, IRIS)], "face"),
        # Right eye: no eyewhite, iris parent dangles, no brow.
        ("iris-r (full circle)", _disc(130, 52, 9, IRIS),
         "eyewhite-r"),
        ("eyelash-r", [(118, 40, 142, 44, IRIS)], "face"),
        ("eyebrow-l", [(58, 30, 82, 34, IRIS)], "face"),
        # Glasses: mass mostly below/outside the eyes.
        ("glasses", [(50, 90, 150, 105, IRIS),
                     (60, 44, 64, 48, IRIS)], "face"),
        ("back nose", [(90, 50, 92, 52, SKIN)], "back face"),
    ]
    d = _result(str(tmp_path), specs)
    out = os.path.join(str(tmp_path), "proto")
    report = repair_eye_stack(d, out)
    assert not report["problems"]
    single = [v for v in report["views"] if v["view"] is None][0]
    text = "\n".join(single["defects"])
    assert "eyewhite-r missing" in text
    assert "dangling" in text
    assert "skin-coloured" in text
    assert "bigger than" in text          # iris exceeds pocket
    assert "eyebrow-r missing" in text
    assert "outside both iris bboxes" in text
    assert "far below the eyes" in text
    # Right pocket: iris+lash fill the footprint, no white
    # evidence -- named empty, no empty rebuilt file written.
    pocket_r = single["eyes"]["r"]["rebuild"]["pocket"]
    assert pocket_r["verdict"] == "pocket-empty-iris-fills-eye"
    assert not os.path.exists(os.path.join(
        out, "rebuilt", "eyewhite-r_rebuilt_pocket.png"))
    # Left pocket rebuilt but colour assumed (stored white is
    # skin, not evidence of a white).
    pocket_l = single["eyes"]["l"]["rebuild"]["pocket"]
    assert pocket_l["verdict"] == "rebuilt-pocket"
    assert pocket_l["colour_source"] == "assumed-light-neutral"
    assert pocket_l["provenance"]["redrawn"] is True
    disc_l = single["eyes"]["l"]["rebuild"]["iris_disc"]
    assert disc_l["verdict"] == "rebuilt-disc"
    assert disc_l["stored_outside_disc_frac"] < 0.05
    back = [v for v in report["views"] if v["view"] == "back"][0]
    assert any("phantom back nose" in x for x in back["defects"])
    assert "eye-stack prototype" in format_report(report)


def test_clean_stack_and_speck_refusal(tmp_path):
    specs = [("face", [(40, 10, 160, 110, SKIN)], None)]
    for side, cx in (("l", 70), ("r", 130)):
        specs += [
            (f"eyewhite-{side}",
             [(cx - 14, 42, cx + 14, 62, WHITE)], "face"),
            (f"iris-{side} (full circle)",
             _disc(cx, 52, 8, IRIS), f"eyewhite-{side}"),
            (f"eyelash-{side}",
             [(cx - 12, 40, cx + 12, 43, IRIS)], "face"),
            (f"eyebrow-{side}",
             [(cx - 12, 30, cx + 12, 34, IRIS)], "face"),
        ]
    d = _result(str(tmp_path), specs)
    report = repair_eye_stack(d, os.path.join(str(tmp_path), "p"))
    single = report["views"][0]
    assert single["defects"] == [], single["defects"]
    for side in ("l", "r"):
        pocket = single["eyes"][side]["rebuild"]["pocket"]
        assert pocket["verdict"] == "rebuilt-pocket"
        assert pocket["colour_source"].startswith("stored")

    # Speck irises (sheet front): disc refused, one-eye
    # glasses still named by midpoint.
    specs2 = [
        ("front iris-l (full circle)",
         [(60, 50, 62, 52, IRIS)], "front eyewhite-l"),
        ("front iris-r (full circle)",
         [(138, 50, 141, 53, IRIS)], "front eyewhite-r"),
        ("front glasses", [(132, 44, 146, 58, IRIS)],
         "front face"),
    ]
    d2 = _result(os.path.join(str(tmp_path), "b"), specs2)
    report2 = repair_eye_stack(
        d2, os.path.join(str(tmp_path), "p2"))
    front = report2["views"][0]
    text = "\n".join(front["defects"])
    assert "speck" in text
    assert "one-eye" in text
    assert front["eyes"]["l"]["rebuild"]["iris_disc"][
        "verdict"] == "refused-speck-or-missing"


def test_unusable_plates_and_shapes_named(tmp_path):
    # Cycle 5204, mirror of pair-complete 5203: wrong shapes
    # crashed repair_eye_stack, alpha-less/thumbnail plates
    # were judged as slabs / in thumbnail coordinates (a
    # thumbnail face crashed the composite), a larger
    # duplicate replaced the original iris, an int parent
    # read as dangling, and an unreadable manifest wrote no
    # report.json.  Unusable plates are named problems and
    # excluded; the healthy stack still judges.
    root = str(tmp_path)
    specs = [("face", [(40, 10, 160, 110, SKIN)], None)]
    for side, cx in (("l", 70), ("r", 130)):
        specs += [
            (f"eyewhite-{side}",
             [(cx - 14, 42, cx + 14, 62, WHITE)], "face"),
            (f"iris-{side} (full circle)",
             _disc(cx, 52, 8, IRIS), f"eyewhite-{side}"),
            (f"eyelash-{side}",
             [(cx - 12, 40, cx + 12, 43, IRIS)], "face"),
            (f"eyebrow-{side}",
             [(cx - 12, 30, cx + 12, 34, IRIS)], "face"),
        ]
    n = [0]

    def case(mutate):
        n[0] += 1
        d = _result(os.path.join(root, f"c{n[0]}"), specs)
        with open(os.path.join(d, "manifest.json")) as f:
            man = json.load(f)
        mutate(d, man)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(man, f)
        out = os.path.join(root, f"c{n[0]}_out")
        return d, out, repair_eye_stack(d, out)

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    def iris_px(report, side="l"):
        return report["views"][0]["eyes"][side]["parts"][
            "iris"]["px"]

    # Wrong shapes + int parent named, healthy stack judges
    # with zero defects (int parent is not dangling).
    def wrong_shapes(d, man):
        man["layers"] = ["face", {"name": 7,
                                  "file": "layers/L000.png"},
                         {"file": "layers/L000.png"},
                         {"name": "neck", "file": 7}] \
            + man["layers"]
        for l in man["layers"]:
            if isinstance(l, dict) and \
                    isinstance(l.get("name"), str) and \
                    l["name"].startswith("iris-l"):
                l["parent"] = 7
    _d, _o, report = case(wrong_shapes)
    assert len(report["problems"]) == 5, format_report(report)
    assert report["views"][0]["defects"] == []

    # List manifest / string layers / missing manifest:
    # named, report.json written even when nothing judges.
    for bad in ([1, 2], {"layers": "face"}):
        n[0] += 1
        d = os.path.join(root, f"c{n[0]}")
        os.makedirs(d)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(bad, f)
        out = os.path.join(root, f"c{n[0]}_out")
        report = repair_eye_stack(d, out)
        assert report["problems"] and not report["views"]
        assert os.path.exists(os.path.join(out, "report.json"))
    report = repair_eye_stack(root, os.path.join(root, "none_out"))
    assert report["problems"]
    assert os.path.exists(os.path.join(root, "none_out",
                                       "report.json"))

    # Alpha-less face/iris: named, neither the face median
    # nor an eye part judged as a slab.
    def flat_face(d, man):
        Image.new("RGB", (W, H), (240, 211, 195)).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(flat_face)
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert any("no face layer" in x
               for x in report["views"][0]["defects"])

    def flat_iris(d, man):
        Image.new("RGB", (W, H), (110, 70, 62)).save(
            layer_file(d, man, "iris-l (full circle)"))
    _d, _o, report = case(flat_iris)
    assert any("iris-l" in p and "no alpha" in p
               for p in report["problems"])
    assert report["views"][0]["eyes"]["l"]["parts"][
        "iris"] == {"verdict": "missing"}

    # Thumbnail iris listed first / thumbnail face: named,
    # healthy parts judged on the canvas, no composite crash.
    def thumb_iris_first(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "iris-l (full circle)"))
        man["layers"].sort(
            key=lambda l: not l["name"].startswith("iris-l"))
    _d, _o, report = case(thumb_iris_first)
    assert any("iris-l" in p and "10x10" in p
               for p in report["problems"])
    assert report["views"][0]["eyes"]["r"]["parts"][
        "iris"]["px"] > 100

    def thumb_face(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(thumb_face)
    assert any("face:" in p and "10x10" in p
               for p in report["problems"])
    assert iris_px(report) > 100

    # No canvas record: named, modal plate size judges.
    _d, _o, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing" in p
               for p in report["problems"])
    assert report["views"][0]["defects"] == []

    # Duplicate name both orders: first usable plate kept --
    # a larger duplicate must not replace the iris, and a
    # flat first + healthy duplicate judges the duplicate.
    def dup_bigger(d, man):
        _png(os.path.join(d, "layers", "iris-l2.png"),
             [(50, 30, 110, 90, IRIS)])
        man["layers"].append(
            {"name": "iris-l (full circle)",
             "file": "layers/iris-l2.png", "parent": "face"})
    _d, _o, report = case(dup_bigger)
    assert any("duplicate" in p for p in report["problems"])
    assert iris_px(report) < 300

    def dup_flat_first(d, man):
        _png(os.path.join(d, "layers", "iris-l2.png"),
             _disc(70, 52, 8, IRIS))
        Image.new("RGB", (W, H), (110, 70, 62)).save(
            layer_file(d, man, "iris-l (full circle)"))
        man["layers"].append(
            {"name": "iris-l (full circle)",
             "file": "layers/iris-l2.png", "parent": "face"})
    _d, _o, report = case(dup_flat_first)
    assert iris_px(report) > 100

    # Directory where the plate should be: named once.
    def dir_face(d, man):
        path = layer_file(d, man, "face")
        os.remove(path)
        os.makedirs(path)
    _d, _o, report = case(dir_face)
    named = [p for p in report["problems"]
             if p.startswith("face:")]
    assert len(named) == 1 and "not a" in named[0]

    # CLI: problems rc 1 even when parts judged, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb_face)
    assert partsplit.main(["eye-stack", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    good, _o, _r = case(lambda d, m: None)
    assert partsplit.main(["eye-stack", good, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["eye-stack", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_parent_reference_resolves_through_taxonomy(tmp_path):
    """Loop cycle 5254 (mirror of aeplan 5250): a parent
    recorded in another emitted spelling ("Face" for face)
    read as dangling and proposed a rebuilt pocket for a
    healthy stack.  Lookalike and ambiguous parents still
    dangle."""
    specs = [
        ("face", [(40, 10, 160, 110, SKIN)], None),
        ("eyewhite-l", [(58, 42, 82, 62, WHITE)], "Face"),
        ("iris-l (full circle)", _disc(70, 52, 6, IRIS),
         "eyewhite-l (full circle)"),
        ("eyelash-l", [(58, 40, 82, 44, IRIS)], "faceplate"),
    ]
    d = _result(os.path.join(str(tmp_path), "variant"), specs)
    report = repair_eye_stack(
        d, os.path.join(str(tmp_path), "variant_out"))
    defects = [x for v in report["views"] for x in v["defects"]
               if "dangling" in x]
    assert len(defects) == 1 and "eyelash-l" in defects[0], \
        defects
    # Both spellings shipped, parent in a third: ambiguous,
    # still named dangling rather than guessed.
    specs = [
        ("face", [(40, 10, 160, 110, SKIN)], None),
        ("Face", [(40, 120, 160, 150, SKIN)], None),
        ("eyewhite-l", [(58, 42, 82, 62, WHITE)], "FACE"),
    ]
    d = _result(os.path.join(str(tmp_path), "ambiguous"),
                specs)
    report = repair_eye_stack(
        d, os.path.join(str(tmp_path), "ambiguous_out"))
    defects = [x for v in report["views"] for x in v["defects"]
               if "dangling" in x]
    assert len(defects) == 1 and "eyewhite-l" in defects[0], \
        defects


def test_unknown_combined_layers_are_named_no_invented_view(tmp_path):
    """Cycle 5268 (mirror of neck-clean 5267): an unknown
    layer (user-combined "front hair combined", bare "hair",
    an unknown _inpainted twin) went unnamed and, parsing
    viewless, invented a single view beside the sheet's real
    views drawing nine false defects (no face, every eye
    part missing) -- both stored sheet combine proofs carry
    that spurious view; the unknown twin was silently
    counted as a routine excluded twin, and a combined-only
    "eyes combined" reported problems [] beside the same
    nine misattributed defects.  Unknowns are now named
    problems and join no view; an unusable unknown plate is
    named only for its plate and a duplicate keeps its
    duplicate naming."""
    root = str(tmp_path)
    specs = [("front face", [(40, 10, 160, 110, SKIN)], None)]
    for side, cx in (("l", 70), ("r", 130)):
        specs += [
            (f"front eyewhite-{side}",
             [(cx - 14, 42, cx + 14, 62, WHITE)], "front face"),
            (f"front iris-{side} (full circle)",
             _disc(cx, 52, 8, IRIS), f"front eyewhite-{side}"),
            (f"front eyelash-{side}",
             [(cx - 12, 40, cx + 12, 43, IRIS)], "front face"),
            (f"front eyebrow-{side}",
             [(cx - 12, 30, cx + 12, 34, IRIS)], "front face"),
        ]
    specs += [
        ("front hair combined", [(30, 0, 170, 40, IRIS)], None),
        ("hair", [(0, 140, 200, 160, IRIS)], None),
        ("eyes combined_inpainted",
         [(50, 40, 150, 65, WHITE)], None),
        ("hair", [(0, 130, 200, 140, IRIS)], None),  # duplicate
    ]
    d = _result(root, specs)
    report = repair_eye_stack(d, os.path.join(root, "proto"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "eyes combined_inpainted", "front hair combined",
        "hair"]
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    # The unknown twin is named, not counted as a routine
    # excluded completion; the clean front stack judges with
    # no invented single view beside it.
    assert report["excluded"]["inpainted"] == 0
    assert [(v["view"], v["defects"])
            for v in report["views"]] == [("front", [])]

    # Combined-only eyes: omission named beside the unknown,
    # no view judged as if the combined layer were a stack.
    only = os.path.join(root, "only")
    d = _result(only, [("eyes combined",
                        [(50, 40, 150, 65, WHITE)], None)])
    report = repair_eye_stack(d, os.path.join(only, "proto"))
    assert report["views"] == []
    assert any(p.startswith("eyes combined: unknown")
               for p in report["problems"])
    assert any("no judgeable layers" in p
               for p in report["problems"])

    # Flat (alpha-less) unknown plate: named for its plate
    # only, not twice; healthy stack still judges clean.
    flat = os.path.join(root, "flat")
    d = _result(flat, specs[:9] + [
        ("front hair combined", [(30, 0, 170, 40, IRIS)], None)])
    with open(os.path.join(d, "manifest.json")) as f:
        combined_file = json.load(f)["layers"][-1]["file"]
    Image.new("RGB", (W, H), IRIS[:3]).save(
        os.path.join(d, combined_file))
    report = repair_eye_stack(d, os.path.join(flat, "proto"))
    named = [p for p in report["problems"]
             if p.startswith("front hair combined")]
    assert len(named) == 1 and "no alpha channel" in named[0]
    assert [(v["view"], v["defects"])
            for v in report["views"]] == [("front", [])]


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5287 (mirror of gate 10 / hair-base 5286): a join
    under a known name judged clean in every role --
    "iris-l" combined_from iris-l+iris-r judged as the left
    iris, a kind-combined face supplied the face median, a
    joined glasses layer judged as glasses and a joined
    "back nose" as a back-view phantom, all problems [].
    Joined layers are now named and excluded from every
    role (eye part, face, glasses, phantom, view); a
    single-constituent rename, duplicate constituents and a
    non-list combined_from stay clean; an unknown joined
    layer carries both reasons and a joined _inpainted twin
    is named, not counted as a routine exclusion; a
    joined-only stack names the omission; an unusable
    joined plate is named only for its plate and a skipped
    duplicate join only as a duplicate."""
    root = str(tmp_path)
    specs = [("front face", [(40, 10, 160, 110, SKIN)], None)]
    for side, cx in (("l", 70), ("r", 130)):
        specs += [
            (f"front eyewhite-{side}",
             [(cx - 14, 42, cx + 14, 62, WHITE)], "front face"),
            (f"front iris-{side} (full circle)",
             _disc(cx, 52, 8, IRIS), f"front eyewhite-{side}"),
            (f"front eyelash-{side}",
             [(cx - 12, 40, cx + 12, 43, IRIS)], "front face"),
            (f"front eyebrow-{side}",
             [(cx - 12, 30, cx + 12, 34, IRIS)], "front face"),
        ]

    def build(tag, changes=None, appends=(), base_specs=None):
        d = _result(os.path.join(root, tag),
                    specs if base_specs is None else base_specs)
        man_path = os.path.join(d, "manifest.json")
        with open(man_path) as f:
            man = json.load(f)
        for layer in man["layers"]:
            if layer["name"] in (changes or {}):
                layer.update(changes[layer["name"]])
        for name, blobs, extra in appends:
            fname = f"layers/{name}.png"
            _png(os.path.join(d, fname), blobs)
            man["layers"].append({"name": name, "file": fname,
                                  "parent": None, **extra})
        with open(man_path, "w") as f:
            json.dump(man, f)
        return d

    def combined(report):
        return [p for p in report["problems"]
                if ": combined layer" in p]

    healthy = repair_eye_stack(build("healthy"),
                               os.path.join(root, "h"))
    assert healthy["problems"] == []
    assert [(v["view"], v["defects"])
            for v in healthy["views"]] == [("front", [])]

    # Joined iris-l: not an eye part, missing named instead.
    report = repair_eye_stack(
        build("iris", {"front iris-l (full circle)": {
            "combined_from": ["iris-l", "iris-r"]}}),
        os.path.join(root, "p1"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "front iris-l (full circle)"]
    front = report["views"][0]
    assert front["eyes"]["l"]["parts"]["iris"] == {
        "verdict": "missing"}
    assert any("iris-l missing" in x for x in front["defects"])

    # Kind-combined face: not the face median / face layer.
    report = repair_eye_stack(
        build("face", {"front face": {"kind": "combined"}}),
        os.path.join(root, "p2"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "front face"]
    assert any("no face layer" in x
               for x in report["views"][0]["defects"])

    # Joined glasses + joined back nose: neither judged as
    # glasses nor as a phantom, and no back view invented.
    report = repair_eye_stack(
        build("glasses", appends=[
            ("front glasses", [(50, 90, 150, 105, IRIS)],
             {"combined_from": ["glasses", "iris-l"]}),
            ("back nose", [(90, 50, 92, 52, SKIN)],
             {"combined_from": ["nose", "mouth"]}),
        ]),
        os.path.join(root, "p3"))
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "back nose", "front glasses"]
    assert [(v["view"], v["defects"])
            for v in report["views"]] == [("front", [])]
    assert report["views"][0]["glasses"] == {"verdict": "absent"}

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named, not a routine exclusion.
    report = repair_eye_stack(
        build("unk", appends=[
            ("front hair combined", [(30, 0, 170, 40, IRIS)],
             {"combined_from": ["front hair", "back hair"]}),
            ("front iris-l_inpainted", [(60, 44, 80, 60, IRIS)],
             {"combined_from": ["iris-l", "iris-r"]}),
        ]),
        os.path.join(root, "p4"))
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "front hair combined", "front iris-l_inpainted"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert report["excluded"]["inpainted"] == 0
    assert [(v["view"], v["defects"])
            for v in report["views"]] == [("front", [])]

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, stack still clean.
    report = repair_eye_stack(
        build("clean", {
            "front iris-l (full circle)": {
                "combined_from": ["iris-l"]},
            "front face": {"combined_from": ["face", "face"]},
            "front eyewhite-l": {"kind": "combined",
                                 "combined_from": ["eyewhite-l"]},
            "front eyebrow-l": {
                "combined_from": "eyebrow-l+eyebrow-r"}}),
        os.path.join(root, "p5"))
    assert report["problems"] == []
    assert [(v["view"], v["defects"])
            for v in report["views"]] == [("front", [])]

    # Joined-only stack: omission named beside the join, no
    # view judged as if the joined iris were a stack.
    report = repair_eye_stack(
        build("only", {"front iris-l (full circle)": {
            "combined_from": ["iris-l", "iris-r"]}},
            base_specs=[specs[2]]),
        os.path.join(root, "p6"))
    assert report["views"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "front iris-l (full circle)"]
    assert any("no judgeable layers" in p
               for p in report["problems"])
    assert "combined layer" in format_report(report)

    # Skipped duplicate join: duplicate naming only.
    d = build("dup")
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    dup = dict(man["layers"][2])
    dup["combined_from"] = ["iris-l", "iris-r"]
    man["layers"].append(dup)
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = repair_eye_stack(d, os.path.join(root, "p7"))
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert [(v["view"], v["defects"])
            for v in report["views"]] == [("front", [])]

    # Unusable (alpha-less) joined plate: plate problem only.
    d = build("flat", {"front iris-l (full circle)": {
        "combined_from": ["iris-l", "iris-r"]}})
    with open(os.path.join(d, "manifest.json")) as f:
        iris_file = [layer["file"] for layer in
                     json.load(f)["layers"]
                     if layer["name"].startswith("front iris-l")][0]
    Image.new("RGB", (W, H), IRIS[:3]).save(
        os.path.join(d, iris_file))
    report = repair_eye_stack(d, os.path.join(root, "p8"))
    assert combined(report) == []
    assert any(p.startswith("front iris-l") and "no alpha" in p
               for p in report["problems"])
    assert report["views"][0]["eyes"]["l"]["parts"][
        "iris"] == {"verdict": "missing"}


def test_apply_eye_stack_pockets_and_disc_only(tmp_path):
    """Queue item 2 sixth wiring step (cycle 5307): applying
    the judge unions the rebuilt pocket into each existing
    eyewhite (skin-coloured left repainted whole in the
    assumed neutral, counted; white-plausible right keeps
    its colour) and unions the rebuilt disc into the
    half-disc left iris, while the already-disc right iris
    is withheld -- a flat median disc would erase its art.
    A judge refusal (unknown joined layer) applies nothing."""
    import inspect

    from amvcharsplit.eyestack import apply_eye_stack
    from amvcharsplit.split import split_image, split_sheet

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    half = [b for b in _disc(70, 52, 9, IRIS) if b[0] < 70]
    d = _result(str(tmp_path), [
        ("face", [(40, 10, 160, 110, SKIN)], None),
        ("eyewhite-l", [(56, 40, 84, 44, SKIN),
                        (56, 60, 84, 64, SKIN),
                        (56, 44, 60, 60, SKIN),
                        (80, 44, 84, 60, SKIN)], "face"),
        ("iris-l (full circle)", half, "eyewhite-l"),
        ("eyelash-l", [(56, 38, 84, 40, IRIS)], "face"),
        ("eyebrow-l", [(56, 30, 84, 34, IRIS)], "face"),
        ("eyewhite-r", [(116, 40, 144, 44, WHITE),
                        (116, 60, 144, 64, WHITE),
                        (116, 44, 120, 60, WHITE),
                        (140, 44, 144, 60, WHITE)], "face"),
        ("iris-r (full circle)", _disc(130, 52, 8, IRIS),
         "eyewhite-r"),
        ("eyelash-r", [(116, 38, 144, 40, IRIS)], "face"),
        ("eyebrow-r", [(116, 30, 144, 34, IRIS)], "face"),
    ])
    iris_r_before = claimed(d, "iris-r (full circle)")[0]
    summary = apply_eye_stack(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["pockets_applied"] == ["eyewhite-l",
                                          "eyewhite-r"]
    assert summary["discs_applied"] == ["iris-l (full circle)"]
    assert summary["pocket_added_px"] == 331
    assert summary["disc_added_px"] == 25
    assert summary["repainted_px"] == 352
    assert summary["withheld"] == {"iris-r (full circle)": {
        "px": 197, "reasons": {"iris-already-disc-shaped": 197}}}
    # Skin-coloured white repainted assumed neutral; the
    # white-plausible right white keeps its stored colour.
    _px, img = claimed(d, "eyewhite-l")
    assert img.load()[58, 42] == (245, 245, 248, 255)
    _px, img = claimed(d, "eyewhite-r")
    assert img.load()[118, 42] == WHITE
    # Half-disc iris completed, stored px kept; right iris
    # untouched.
    assert claimed(d, "iris-l (full circle)")[0] == 117 + 25
    assert claimed(d, "iris-r (full circle)")[0] == iris_r_before
    man = json.load(open(os.path.join(d, "manifest.json")))
    for rec in man["layers"]:
        if rec["name"] in summary["records"]:
            assert rec["pixels"] == claimed(d, rec["name"])[0]

    # Refusal: an unknown joined layer beside the fixture
    # means no file is modified.
    d2 = _result(os.path.join(str(tmp_path), "refuse"), [
        ("face", [(40, 10, 160, 110, SKIN)], None),
        ("eyewhite-l", [(56, 40, 84, 64, SKIN)], "face"),
        ("iris-l (full circle)", _disc(70, 52, 8, IRIS),
         "eyewhite-l"),
    ])
    man_path = os.path.join(d2, "manifest.json")
    man = json.load(open(man_path))
    _png(os.path.join(d2, "layers", "joined.png"),
         [(0, 140, 20, 155, IRIS)])
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    before = claimed(d2, "eyewhite-l")[0]
    summary = apply_eye_stack(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    assert claimed(d2, "eyewhite-l")[0] == before

    # Behind a flag, default off; sheet splits accept it
    # (preflight passes, missing input is then the error)
    # and aggregate the per-view record.
    assert inspect.signature(
        split_image).parameters["clean_eyes"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_eyes=True)
    except ValueError as e:
        raise AssertionError(f"clean_eyes refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_eyes"' in src
    assert 'manifest["eye_stack"]' in src


def test_apply_eye_stack_withholds_unproven_rebuilds(tmp_path):
    """Cycle 5307 guards from the stored crops: a missing
    eyewhite is not created, a tiny eyewhite is not rebuilt
    over, a speck iris gets no disc, an already-disc iris
    keeps its art, and a back-view phantom is never
    rebuilt -- all withheld and counted, nothing changed."""
    from amvcharsplit.eyestack import apply_eye_stack

    d = _result(str(tmp_path), [
        ("face", [(40, 10, 160, 110, SKIN)], None),
        # Left: no eyewhite; lash ring gives a pocket
        # footprint, but no layer record is invented.
        ("iris-l (full circle)", _disc(70, 52, 6, IRIS), "face"),
        ("eyelash-l", [(56, 40, 84, 44, IRIS),
                       (56, 60, 84, 64, IRIS),
                       (56, 44, 60, 60, IRIS),
                       (80, 44, 84, 60, IRIS)], "face"),
        # Right: tiny eyewhite + speck iris.
        ("eyewhite-r", [(120, 50, 122, 51, WHITE)], "face"),
        ("iris-r (full circle)", [(130, 52, 133, 53, IRIS)],
         "eyewhite-r"),
        ("eyelash-r", [(116, 40, 144, 44, IRIS),
                       (116, 60, 144, 64, IRIS),
                       (116, 44, 120, 60, IRIS),
                       (140, 44, 144, 60, IRIS)], "face"),
        ("back iris-l", _disc(70, 52, 6, IRIS), None),
    ])
    summary = apply_eye_stack(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["changed"] == []
    assert summary["pockets_applied"] == []
    assert summary["discs_applied"] == []
    assert summary["withheld"] == {
        "eyewhite-l": {"px": 207, "reasons": {
            "eyewhite-missing-not-created": 207}},
        "iris-l (full circle)": {"px": 113, "reasons": {
            "iris-already-disc-shaped": 113}},
        "eyewhite-r": {"px": 317, "reasons": {
            "eyewhite-tiny-not-rebuilt": 317}},
        "iris-r (full circle)": {"px": 3, "reasons": {
            "iris-speck-or-missing": 3}},
        "back iris-l": {"px": 113, "reasons": {
            "back-view-phantom-not-rebuilt": 113}},
    }
