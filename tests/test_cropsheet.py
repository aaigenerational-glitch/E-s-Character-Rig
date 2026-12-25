"""Audit A15: per-layer crop QA sheet v2."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.cropsheet import (_layer_flags, _missing_parts,
                                    build_crop_report, format_report,
                                    write_crop_qa_sheet)

W = H = 120


def _png(path, blobs):
    """blobs: [(x0, y0, x1, y1)] opaque rectangles on transparency."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1 in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = (200, 160, 120, 255)
    img.save(path)


def _result(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    # face: one clean mass.  front hair: main mass + a detached
    # 10x10 fragment far away + a 2px speck.  nose: 1px tiny.
    # blush: empty.  iris-l: parent eyewhite-l never emitted.
    # ghost: file never written.  neck twice: duplicate name.
    specs = [
        ("face", [(40, 20, 80, 60)], None),
        ("front hair", [(30, 5, 90, 25), (100, 100, 110, 110),
                        (5, 110, 7, 111)], None),
        ("nose", [(58, 40, 59, 41)], "face"),
        ("blush-l", [], "face"),
        ("iris-l", [(48, 32, 56, 40)], "eyewhite-l"),
        ("ghost", None, None),
        ("neck", [(52, 60, 68, 80)], None),
        ("neck", [(52, 60, 68, 80)], None),
    ]
    layers = []
    for i, (name, blobs, parent) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        if blobs is not None:
            _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": parent,
                       "pivot": [60.0, 60.0], "z": 10,
                       "kind": "cutout", "in_composite": True})
    fail = ["front hair: 48% non-hair pixels (skin 42%) -- fails "
            "hair purity",
            "front: eyewhite-l missing or empty: the eye stack is "
            "incomplete and no recorded absence -- omission gate",
            "arm-r missing: no arm or sleeve layer -- omission gate"]
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers, "warnings": []}, f)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "fail", "fail_flags": fail,
                   "flags": fail, "layers": {}}, f)
    return d


def test_crop_report_badges_and_missing(tmp_path):
    report, _renders = build_crop_report(_result(str(tmp_path)))
    by_name = {}
    for layer in report["layers"]:
        by_name.setdefault(layer["name"], []).append(layer)
    assert report["verdict"] == "fail"
    assert report["missing_parts"] == ["front eyewhite-l", "arm-r"]
    assert by_name["face"][0]["badges"] == []
    assert by_name["face"][0]["pixels"] == 40 * 40
    hair = by_name["front hair"][0]
    assert hair["components"] == 3
    assert hair["detached_components"] == 2
    assert hair["detached_px"] == 102
    assert hair["specks"] == 1
    assert any(b.startswith("DETACHED") for b in hair["badges"])
    assert any(b.startswith("FOREIGN") for b in hair["badges"])
    assert by_name["nose"][0]["badges"] == ["TINY (1px)"]
    assert "EMPTY" in by_name["blush-l"][0]["badges"]
    assert any(b.startswith("DANGLING PARENT (eyewhite-l)")
               for b in by_name["iris-l"][0]["badges"])
    ghost = by_name["ghost"][0]
    assert "MISSING FILE" in ghost["badges"]
    assert ghost["pixels"] is None
    assert all("DUPLICATE NAME" in n["badges"]
               for n in by_name["neck"])
    text = format_report(report)
    assert "MISSING PARTS: front eyewhite-l, arm-r" in text


def test_crop_sheet_png_written_with_all_layers(tmp_path):
    d = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "sheet.png")
    report = write_crop_qa_sheet(d, out, cols=4, thumb=100)
    assert len(report["layers"]) == 8
    with Image.open(out) as img:
        # 4 cols, 2 rows, header above; every layer gets a cell,
        # including the empty and missing-file ones.
        assert img.width == 4 * 106 + 6
        assert img.height > 2 * (100 + 42)
    # The result folder itself is untouched.
    assert not os.path.exists(os.path.join(d, "sheet.png"))


def test_crop_sheet_badges_unusable_plates_and_wrong_shapes(tmp_path):
    # Loop cycle 5189: the crop sheet is the per-layer inspection
    # tool, but a bare convert("RGBA") judged an alpha-less
    # flattened export as a clean full-canvas piece (14400px,
    # "clean") and a wrong-size thumbnail in its own coordinates
    # against the canvas bbox; a directory read as merely missing.
    # Wrong-shape manifest/qa/canvas/fail_flags crashed it or
    # iterated a string flag character by character, and
    # --cols 0 divided by zero.
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    Image.new("RGB", (W, H), (200, 160, 120)).save(
        os.path.join(d, "layers", "face.png"))          # no alpha
    thumb = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    for y in range(2, 8):
        for x in range(2, 8):
            thumb.putpixel((x, y), (80, 50, 30, 255))
    thumb.save(os.path.join(d, "layers", "hair.png"))   # wrong size
    os.makedirs(os.path.join(d, "layers", "neck.png"))  # directory
    _png(os.path.join(d, "layers", "arm-l.png"),
         [(10, 10, 30, 60)])                           # healthy
    layers = [
        {"name": n, "file": f"layers/{n}.png",
         "bbox": [0, 0, W, H], "parent": None}
        for n in ("face", "hair", "neck")]
    # Healthy plate, unusable bbox shape: render falls back to
    # the whole canvas instead of crashing on int("a").
    layers.append({"name": "arm-l", "file": "layers/arm-l.png",
                   "bbox": ["a", 0, W, H], "parent": ["x"]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "pass", "fail_flags": []}, f)
    report, renders = build_crop_report(d)
    by_name = {l["name"]: l for l in report["layers"]}
    assert by_name["face"]["badges"] == ["NO ALPHA (mode RGB)"]
    assert by_name["face"]["pixels"] is None
    assert by_name["hair"]["badges"] == [
        f"WRONG SIZE (10x10, canvas {W}x{H})"]
    assert by_name["hair"]["pixels"] is None
    assert by_name["neck"]["badges"] == ["NOT A FILE"]
    assert by_name["arm-l"]["pixels"] == 20 * 50
    assert any(b.startswith("DANGLING PARENT")
               for b in by_name["arm-l"]["badges"])
    assert renders[0] is None and renders[3] is not None
    out = os.path.join(str(tmp_path), "sheet.png")
    write_crop_qa_sheet(d, out, cols=2, thumb=100)
    assert os.path.isfile(out)

    # Wrong shapes are named problems, not crashes or clean reads.
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump([1], f)
    report, _ = build_crop_report(d)
    assert report["layers"] == []
    assert any("manifest.json is not a JSON object" in p
               for p in report["problems"])
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": str(W), "height": H},
                   "layers": layers}, f)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "fail",
                   "fail_flags": "face missing: x"}, f)
    report, _ = build_crop_report(d)
    assert report["fail_flags"] == 0
    assert report["missing_parts"] == []
    assert any("canvas" in p for p in report["problems"])
    assert any("fail_flags is not a list" in p
               for p in report["problems"])

    # Bad geometry is a clean refusal, CLI included.
    try:
        write_crop_qa_sheet(d, out, cols=0)
    except ValueError as e:
        assert "cols" in str(e)
    else:
        raise AssertionError("cols=0 must refuse")
    from amvcharsplit.split import main
    assert main(["crop-sheet", d, "--cols", "0"]) == 2


def test_crop_sheet_flags_attach_through_taxonomy(tmp_path):
    # Loop cycle 5246: sheet QA names per-view hosts by base
    # name behind a "side: " prefix while the manifest layer is
    # "side back hair", so the stored sheet's crop sheet
    # attached 0 of 39 fail flags (26 sheet-like stored dirs:
    # 7 attachments for 1,204 flags) and no FOREIGN badge ever
    # showed on a sheet crop.  A piece flag also attached to
    # its base by literal prefix, and the second party of a
    # double-cover flag never attached at all.
    flags = [
        "side: back hair: 5% non-hair pixels -- fails hair purity",
        "side: back hair piece 04: 15% non-hair pixels -- fails "
        "hair purity",
        "front: back hair: 39% detached debris -- debris gate",
        "back: hair strand 05 and topwear double-cover 10% of "
        "hair strand 05 -- standalone overlap",
        "side: neck missing or empty: face and topwear present "
        "but nothing connects them -- omission gate",
        "hair base: 11% non-hair pixels (bottomwear/footwear/"
        "topwear 6%) -- fails hair purity",
        "asymmetry: iris-l 148px vs iris-r 355px (x2.4)",
        "ears-r missing or empty: one ear present -- omission "
        "gate",
        "leg-l/leg-r missing or empty: footwear layers exist "
        "-- omission gate",
        "view 1: arm-l: 10 separate components, not one piece",
    ]
    assert _layer_flags("side back hair", flags) == [flags[0]]
    assert _layer_flags("side back hair piece 04", flags) == \
        [flags[1]]
    assert _layer_flags("front back hair", flags) == [flags[2]]
    # Wrong view never attaches; the double-cover second party
    # and only it joins the first party.
    assert _layer_flags("back topwear", flags) == [flags[3]]
    assert _layer_flags("back hair strand 05", flags) == [flags[3]]
    assert _layer_flags("side topwear", flags) == []
    # Prose mentions are not hosts; a bare layer still answers
    # a prefixed flag naming it (per-view folder against the
    # sheet qa.json), so bare topwear takes the double-cover
    # flag but neither prose mention.
    assert _layer_flags("topwear", flags) == [flags[3]]
    assert _layer_flags("face", flags) == []
    # Canonical omission/pair hosts answer to emitted spellings.
    assert _layer_flags("iris-l (full circle)", flags) == [flags[6]]
    assert _layer_flags("iris-r (full circle)", flags) == [flags[6]]
    assert _layer_flags("ear-r", flags) == [flags[7]]
    assert _layer_flags("leg-l", flags) == [flags[8]]
    assert _layer_flags("leg-r", flags) == [flags[8]]
    assert _layer_flags("legs", flags) == []
    assert _layer_flags("view 1 arm-l", flags) == [flags[9]]
    assert _layer_flags("view 2 arm-l", flags) == []
    # Capitalised pre-A11 layer, piece/base and twin boundaries.
    assert _layer_flags(
        "Hair strand 01",
        ["hair strand 01: 18% non-hair pixels -- purity"]) != []
    assert _layer_flags(
        "back hair",
        ["back hair piece 04: 15% non-hair pixels"]) == []
    assert _layer_flags(
        "eyewhite-l_inpainted",
        ["eyewhite-l missing or empty: x"]) == []
    assert _layer_flags(
        "iris-l", ["iris-l (full circle): 3 components"]) == []
    assert _missing_parts(
        ["view 1: face missing or empty: x"]) == ["view 1 face"]

    # End to end: a sheet layer carries its FOREIGN badge.
    d = os.path.join(str(tmp_path), "sheet")
    os.makedirs(os.path.join(d, "layers"))
    _png(os.path.join(d, "layers", "side_back_hair.png"),
         [(10, 10, 60, 90)])
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H}, "layers": [
            {"name": "side back hair",
             "file": "layers/side_back_hair.png",
             "bbox": [0, 0, W, H], "parent": None}]}, f)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "fail", "fail_flags": [flags[0]]}, f)
    report, _ = build_crop_report(d)
    layer = report["layers"][0]
    assert layer["qa_fail_flags"] == [flags[0]]
    assert any(b.startswith("FOREIGN") for b in layer["badges"])


def test_dangling_parent_badge_resolves_through_taxonomy(
        tmp_path):
    """Loop cycle 5254 (mirror of aeplan 5250): a parent
    recorded as "Face" for the emitted "face" badged
    DANGLING PARENT on the crop sheet.  Lookalike and
    ambiguous parents still badge."""
    def badges(root, specs):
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
        report, _renders = build_crop_report(d)
        return {layer["name"]: layer["badges"]
                for layer in report["layers"]}

    face = ("face", [(40, 20, 80, 60)], None)
    nose = ("nose", [(58, 40, 62, 44)], "Face")
    assert badges(os.path.join(str(tmp_path), "variant"),
                  [face, nose])["nose"] == []
    lookalike = ("nose", nose[1], "faceplate")
    assert badges(os.path.join(str(tmp_path), "lookalike"),
                  [face, lookalike])["nose"] == [
        "DANGLING PARENT (faceplate)"]
    ambiguous = ("nose", nose[1], "FACE")
    rows = badges(os.path.join(str(tmp_path), "ambiguous"),
                  [face,
                   ("Face", [(40, 70, 80, 90)], None),
                   ambiguous])
    assert rows["nose"] == ["DANGLING PARENT (FACE)"]


def test_crop_sheet_badges_unknown_combined_layers(tmp_path):
    # Loop cycle 5274 (mirror of cel-complete 5273): a
    # user-combined / bare / lookalike layer carried no badge
    # of its own, so a single-mass combined layer read "clean"
    # on the per-layer sheet John inspects (both stored sheet
    # combine proofs badged only "2 COMPONENTS").
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    blob = [(10, 10, 50, 50)]
    specs = [
        ("front hair combined", blob),   # joined piece, 1 mass
        ("hair", blob),                  # bare unknown
        ("hair combined_inpainted", blob),  # unknown twin
        ("legs combined", blob),         # duplicate unknown...
        ("legs combined", blob),         # ...each cell badges
        ("", blob),                      # unnamed
        ("ghost combined", None),        # unusable: plate only
        ("face", blob),                  # healthy
        ("background", blob),            # scene, known
        ("eyewhite-l_inpainted", blob),  # known twin
        ("view 1 arm-l", blob),          # sheet label, known
        ("skirt", blob),                 # alias, known
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        if blobs is not None:
            _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "bbox": [0, 0, W, H], "parent": None})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "pass", "fail_flags": []}, f)
    report, _renders = build_crop_report(d)
    unknown = ("UNKNOWN SECTION (combined/lookalike, "
               "pixels unaccounted)")
    for layer in report["layers"][:3] + report["layers"][5:6]:
        assert layer["badges"] == [unknown], layer
        assert layer["pixels"] == 40 * 40
    for layer in report["layers"][3:5]:
        assert layer["badges"] == ["DUPLICATE NAME", unknown], \
            layer
    assert report["layers"][6]["badges"] == ["MISSING FILE"]
    for layer in report["layers"][7:]:
        assert layer["badges"] == [], layer
    assert unknown in format_report(report)
    # The combined cell gets the severe (red) border, not the
    # clean grey one: header is 2 lines, first cell at (6, 36).
    out = os.path.join(str(tmp_path), "sheet.png")
    write_crop_qa_sheet(d, out, cols=4, thumb=100)
    with Image.open(out) as img:
        assert img.convert("RGB").getpixel((6, 36)) == (220, 60, 60)


def test_quoted_unknown_combined_flags_attach_to_layer():
    # Loop cycle 5277: gate 10's unknown/combined flag (cycle
    # 5276) writes its host as a quoted repr, so the bare-
    # spelling host check never attached it -- the combined
    # cell badged UNKNOWN SECTION but carried no QA flag.
    both = ("'front hair combined': unknown section "
            "(combined/lookalike name, pixels unaccounted); "
            "combined layer of ['front back hair piece 01', "
            "'front back hair piece 02'] -- a joined piece, "
            "not its own section -- structural gate")
    assert _layer_flags("front hair combined", [both]) == [both]
    assert _layer_flags("front back hair piece 01",
                        [both]) == []
    unknown = ("'hair': unknown section (combined/lookalike "
               "name, pixels unaccounted) -- structural gate")
    assert _layer_flags("hair", [unknown]) == [unknown]
    assert _layer_flags("front hair", [unknown]) == []
    # A recorded combine under a known name attaches to that
    # layer only, never to a constituent piece.
    combined = ("'hair strand 01': combined layer of "
                "['hair strand 01', 'hair strand 02'] -- a "
                "joined piece, not its own section "
                "-- structural gate")
    assert _layer_flags("hair strand 01",
                        [combined]) == [combined]
    assert _layer_flags("hair strand 02", [combined]) == []
    assert _layer_flags("hair strand", [combined]) == []
    # Sheet view prefix, full quoted host behind it.
    sheet = ("side: 'side hair strand 01': combined layer "
             "of ['side hair strand 01', "
             "'side hair strand 02'] -- a joined piece, not "
             "its own section -- structural gate")
    assert _layer_flags("side hair strand 01",
                        [sheet]) == [sheet]
    assert _layer_flags("front hair strand 01",
                        [sheet]) == []


def test_crop_sheet_badges_known_name_joined_layers(tmp_path):
    # Loop cycle 5282 (mirror of gate 10, 5276 / aeplan 5281):
    # an unknown combined name badged UNKNOWN SECTION (5274),
    # but a join recorded under a KNOWN name read "clean" on
    # the sheet John inspects -- stored probe "face"
    # combined_from face+neck, badges [].
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    blob = [(10, 10, 50, 50)]
    specs = [
        # known-name join, one mass: badges with constituents
        ("front hair", blob,
         {"combined_from": ["front hair", "back hair"]}),
        # kind-only join, no constituents recorded
        ("face", blob, {"kind": "combined"}),
        # single-constituent combine is a rename: clean
        ("hair strand 01", blob,
         {"kind": "combined",
          "combined_from": ["hair strand 01"]}),
        ("neck", blob, {"combined_from": ["neck"]}),
        # duplicate constituents are one distinct piece: clean
        ("arm-l", blob, {"combined_from": ["arm-l", "arm-l"]}),
        # ...but kind combined without a single constituent
        # is a join even when the constituents repeat
        ("leg-l", blob,
         {"kind": "combined",
          "combined_from": ["leg-l", "leg-l"]}),
        # a non-list combined_from is not a recorded combine
        ("topwear", blob,
         {"combined_from": "topwear, bottomwear"}),
        # unknown joined layer carries both badges
        ("front hair combined", blob,
         {"kind": "combined",
          "combined_from": ["front hair piece 01",
                            "front hair piece 02"]}),
        # unusable joined plate: plate badge only
        ("skirt", None,
         {"combined_from": ["skirt", "leg-l"]}),
        # duplicate joined name: every cell badges
        ("back hair", blob,
         {"combined_from": ["back hair", "front hair"]}),
        ("back hair", blob,
         {"combined_from": ["back hair", "front hair"]}),
        ("bottomwear", blob, {}),        # healthy
    ]
    layers = []
    for i, (name, blobs, extra) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        if blobs is not None:
            _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "bbox": [0, 0, W, H], "parent": None,
                       **extra})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "pass", "fail_flags": []}, f)
    report, _renders = build_crop_report(d)
    rows = report["layers"]
    joined = ("COMBINED LAYER of ['front hair', 'back hair'] "
              "-- a joined piece, not its own section")
    assert rows[0]["badges"] == [joined], rows[0]
    assert rows[0]["pixels"] == 40 * 40
    assert rows[1]["badges"] == [
        "COMBINED LAYER -- a joined piece, "
        "not its own section"], rows[1]
    for layer in rows[2:5] + rows[6:7]:
        assert layer["badges"] == [], layer
    assert rows[5]["badges"] == [
        "COMBINED LAYER of ['leg-l', 'leg-l'] "
        "-- a joined piece, not its own section"], rows[5]
    assert rows[7]["badges"] == [
        "UNKNOWN SECTION (combined/lookalike, "
        "pixels unaccounted)",
        "COMBINED LAYER of ['front hair piece 01', "
        "'front hair piece 02'] -- a joined piece, "
        "not its own section"], rows[7]
    assert rows[8]["badges"] == ["MISSING FILE"], rows[8]
    for layer in rows[9:11]:
        assert layer["badges"] == [
            "DUPLICATE NAME",
            "COMBINED LAYER of ['back hair', 'front hair'] "
            "-- a joined piece, not its own section"], layer
    assert rows[11]["badges"] == [], rows[11]
    assert joined in format_report(report)
    # The known-name joined cell gets the severe (red)
    # border, not the clean grey one: header is 2 lines,
    # first cell at (6, 36).
    out = os.path.join(str(tmp_path), "sheet.png")
    write_crop_qa_sheet(d, out, cols=4, thumb=100)
    with Image.open(out) as img:
        assert img.convert("RGB").getpixel((6, 36)) == (220, 60, 60)
