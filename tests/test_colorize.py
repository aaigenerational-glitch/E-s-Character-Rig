"""Tests for the Tier 1 deterministic flat-cel colorize engine
(amvcharsplit/colorize.py, loop cycle 40, PLAN_v08 Step 1).

The engine multiplies each layer by its class palette colour over
the layer's own luminance: white paper -> flat colour, black ink
stays black, shading/screentone survive as darker shades. Pure
numpy, no model -- these tests run in milliseconds.
Run: python tests/test_colorize.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit import colorize as col  # noqa: E402


def _layer(pixels):
    """pixels: list of rows of (r, g, b, a) -> uint8 RGBA array."""
    return np.array(pixels, dtype=np.uint8)


def test_white_becomes_flat_colour_black_stays_black():
    # A 1x3 strip: white paper, mid grey shade, black ink line.
    rgba = _layer([[(255, 255, 255, 255), (128, 128, 128, 255),
                    (0, 0, 0, 255)]])
    out = col.colorize_layer(rgba, (150, 40, 50))
    assert tuple(out[0, 0, :3]) == (150, 40, 50), out[0, 0]
    # 128/255 * (150, 40, 50) = (75.3, 20.1, 25.1) -> (75, 20, 25)
    assert tuple(out[0, 1, :3]) == (75, 20, 25), out[0, 1]
    assert tuple(out[0, 2, :3]) == (0, 0, 0), out[0, 2]
    # Alpha untouched, including a semi-transparent pixel.
    rgba2 = _layer([[(255, 255, 255, 128)]])
    assert col.colorize_layer(rgba2, (150, 40, 50))[0, 0, 3] == 128


def test_luminance_ordering_preserved():
    # A grey ramp must stay a ramp after colouring: darker in ->
    # darker out (shading gradients survive as shades of the colour).
    greys = np.arange(0, 256, 16, dtype=np.uint8)
    rgba = np.zeros((1, len(greys), 4), dtype=np.uint8)
    rgba[0, :, 0] = greys
    rgba[0, :, 1] = greys
    rgba[0, :, 2] = greys
    rgba[0, :, 3] = 255
    out = col.colorize_layer(rgba, (90, 140, 200))
    lum = out[0, :, :3].astype(float).mean(axis=1)
    assert np.all(np.diff(lum) >= 0), lum
    assert lum[0] == 0 and lum[-1] > 0.9 * (90 + 140 + 200) / 3


def test_screentone_dots_keep_texture():
    # Halftone dots: dark ink dots on light base. After colouring the
    # dots must stay dark and the base flat -- the tone texture is
    # the shading, it must not wash out to one colour.
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, :3] = 235  # paper base
    rgba[:, :, 3] = 255
    rgba[::2, ::2, :3] = 45  # ink dots
    out = col.colorize_layer(rgba, (96, 64, 48))
    base = out[0, 1, :3].astype(int)
    dot = out[0, 0, :3].astype(int)
    # Base near the full hair colour, dots much darker, both brown.
    assert np.all(base > dot + 20), (base, dot)
    assert base[0] > base[2], (base, dot)  # brown, not grey


def test_class_id_for_layer():
    assert col.class_id_for_layer("back hair") == 1
    assert col.class_id_for_layer("topwear") == 3
    assert col.class_id_for_layer("Hair strand 02") == 8
    assert col.class_id_for_layer("front hair") == 7
    assert col.class_id_for_layer("iris-l (full circle)") == 10
    assert col.class_id_for_layer("eyewhite-l_inpainted") == 9
    assert col.class_id_for_layer("eyebrow-r_inpainted") == 12
    assert col.class_id_for_layer("leg-l") == 15
    assert col.class_id_for_layer("footwear-r") == 16
    # No palette: left exactly as split.
    assert col.class_id_for_layer("background") is None
    assert col.class_id_for_layer("prop") is None
    assert col.class_id_for_layer("something unknown") is None


def test_name_to_class_matches_synth_taxonomy():
    # The colour module's name->class table must agree with the
    # training taxonomy it mirrors (training/synth.py CLASS_OF) for
    # every name they share; a drift would colour the wrong part.
    from training import synth
    shared = set(col.NAME_TO_CLASS) & set(synth.CLASS_OF)
    assert shared, "no shared names -- the tables have drifted apart"
    for nm in sorted(shared):
        assert col.NAME_TO_CLASS[nm] == synth.CLASS_OF[nm], nm
    # And every palette class id is a real taxonomy class.
    for cid in col.DEFAULT_PALETTE:
        assert cid in col.CLASS_NAMES, cid


def test_apply_colorize_records_hex_and_skips_plate():
    rgba = _layer([[(255, 255, 255, 255)]])
    out, hexcol = col.apply_colorize(rgba, "topwear")
    assert hexcol == "#962832", hexcol
    assert tuple(out[0, 0, :3]) == (150, 40, 50)
    # Background plate and prop pass through untouched (same pixels).
    out_bg, hex_bg = col.apply_colorize(rgba, "background")
    assert hex_bg is None and np.array_equal(out_bg, rgba)
    out_prop, hex_prop = col.apply_colorize(rgba, "prop")
    assert hex_prop is None and np.array_equal(out_prop, rgba)
    # Input array is never mutated in place.
    assert tuple(rgba[0, 0, :3]) == (255, 255, 255)


def test_resolve_palette_override_by_name_and_id():
    pal = col.resolve_palette({"hair": "#604030", 3: (40, 65, 140)})
    assert pal[1] == (96, 64, 48), pal[1]  # "#604030" parses as hex
    assert pal[3] == (40, 65, 140)
    assert pal[6] == col.DEFAULT_PALETTE[6]  # untouched classes stay
    # Bad keys / values fail loudly, never silently mis-colour.
    for bad in ({"nope": "#ffffff"}, {0: "#ffffff"}, {1: "red"},
                {1: (300, 0, 0)}, {1: "#fff"}):
        try:
            col.resolve_palette(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"override {bad!r} should have raised")


def test_design_sheet():
    sheet = col.design_sheet()
    assert sheet["hair"] == "#604030", sheet["hair"]
    assert sheet["topwear"] == "#962832"
    assert sheet["face"] == col.hex_of(col.SKIN)
    assert sheet["iris"] == "#3c6ec8"
    # An override flows into the sheet (the user-editable table).
    sheet2 = col.design_sheet({"hair": (10, 20, 30)})
    assert sheet2["hair"] == "#0a141e"


def test_colorize_layer_rejects_bad_input():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    try:
        col.colorize_layer(rgb, (1, 2, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("RGB (no alpha) should have raised")
    f32 = np.zeros((2, 2, 4), dtype=np.float32)
    try:
        col.colorize_layer(f32, (1, 2, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("float32 should have raised")


def test_cli_rejects_bad_palette_json():
    # --palette is parsed before any split runs, so a bad JSON value
    # must fail fast with a usage error, never start a split.
    from amvcharsplit import split as partsplit
    try:
        partsplit.main(["split", "in.png", "-o", "out",
                        "--palette", "{bad json"])
    except SystemExit as e:
        assert e.code != 0, e.code
    else:
        raise AssertionError("bad --palette JSON should exit non-zero")


def test_split_options_validated_before_any_work():
    # Loop cycle 5173: split options were validated nowhere up
    # front -- a typo'd palette failed only at layer-write time
    # after the whole segmentation, a palette without colorize
    # and --scene with --sheet were silently dropped, a negative
    # underlap silently meant none, and line_sensitivity NaN
    # crashed after the matte.  Every refusal below must fire
    # before the (nonexistent) input is even opened, so the
    # error names the option, never the missing file.
    from amvcharsplit import split as partsplit
    cli_bad = [
        ["--colorize", "--palette", '{"haire": "#604030"}'],
        ["--palette", '{"hair": "#604030"}'],
        ["--colorize", "--palette", '["hair"]'],
        ["--colorize", "--palette",
         '{"hair": "#604030", "1": "#000000"}'],
        ["--underlap", "-5"],
        ["--underlap", "31"],
        ["--line-sensitivity", "nan"],
        ["--line-sensitivity", "0"],
        ["--line-sensitivity", "2.6"],
        ["--scene", "--sheet"],
    ]
    for extra in cli_bad:
        try:
            partsplit.main(["split", "/nonexistent.png",
                            "-o", "out"] + extra)
        except SystemExit as e:
            assert e.code != 0, (extra, e.code)
        else:
            raise AssertionError(
                f"{extra} should be refused up front")
    # API surface: same refusals as ValueError, plus the values
    # argparse choices cannot express.
    for kw in ({"upscale": 3}, {"upscale": True},
               {"underlap": 6.5}, {"underlap": True},
               {"line_sensitivity": float("inf")},
               {"palette": {"hair": "#604030"}},
               {"colorize": True, "palette": ["hair"]},
               {"colorize": True, "palette": {True: "#112233"}}):
        try:
            partsplit.split_image("/nonexistent.png", "out", **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kw} should have raised")
    for kw in ({"scene": True}, {"bogus_option": 1},
               {"underlap": -1}):
        try:
            partsplit.split_sheet("/nonexistent.png", "out", **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sheet {kw} should have raised")
    # Valid options pass preflight (the missing input is then
    # the error, proving validation did not refuse good input).
    partsplit._validate_split_options(
        upscale=2, underlap=0, line_sensitivity=0.4,
        colorize=True, palette={"hair": "#604030"})
    partsplit._validate_split_options(
        upscale=1, underlap=30, line_sensitivity=2.5)
    try:
        partsplit.split_image("/nonexistent.png", "out")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("valid options should reach the load")


def test_deterministic():
    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, size=(8, 8, 4), dtype=np.uint8)
    a = col.colorize_layer(rgba, (150, 40, 50))
    b = col.colorize_layer(rgba, (150, 40, 50))
    assert np.array_equal(a, b)


def test_every_emitted_taxonomy_base_has_a_palette():
    # Audit C7 (cycle 5141): 2,088/8,662 stored layers got no palette
    # (skirt/blush/sleeve/glasses/collar/headwear/bodice + all sheet
    # view-prefixed names). Every emitted base must resolve, in bare,
    # view-prefixed and sided spellings; scene stays uncoloured by
    # design and recorded gaps stay unmapped so a future carve
    # emitting them is visible, not silently skin-coloured.
    from amvcharsplit.taxonomy import CLASSES
    for base, (_fam, _kind, status) in CLASSES.items():
        for name in (base, f"front {base}", f"side {base}-l",
                     f"back {base} piece 01"):
            cid = col.class_id_for_layer(name)
            if status == "gap" or base in ("prop", "background"):
                assert cid is None, (name, cid)
            else:
                assert cid is not None and cid in col.DEFAULT_PALETTE, \
                    (name, cid)


def test_view_prefixed_and_alias_names_resolve():
    assert col.class_id_for_layer("front topwear") == 3
    assert col.class_id_for_layer("back back hair") == 1
    assert col.class_id_for_layer("side face") == 6
    assert col.class_id_for_layer("front iris-r (full circle)") == 10
    assert col.class_id_for_layer("skirt") == 18
    assert col.class_id_for_layer("front skirt") == 18
    assert col.class_id_for_layer("blush-l") == 17
    assert col.class_id_for_layer("sleeve-r") == 3
    assert col.class_id_for_layer("hands") == 4
    assert col.class_id_for_layer("glasses") == 19
    assert col.class_id_for_layer("headwear") == 19
    assert col.class_id_for_layer("tail-l") == 1  # legacy, no taxonomy base
    # The old prefix matcher resolved these to the WRONG class.
    assert col.class_id_for_layer("front hair strand 01") == 8
    assert col.class_id_for_layer("back hair strand 02") == 8
    assert col.class_id_for_layer("back hair base") == 7


def test_new_palette_classes_are_overridable():
    pal = col.resolve_palette({"bottomwear": "#202040",
                               "blush": (250, 180, 180),
                               "accessory": "#111111"})
    assert pal[18] == (32, 32, 64) and pal[17] == (250, 180, 180)
    sheet = col.design_sheet()
    assert sheet["bottomwear"] == col.hex_of(col.DEFAULT_PALETTE[18])
    rgba = _layer([[(255, 255, 255, 255)]])
    out, hexcol = col.apply_colorize(rgba, "front skirt")
    assert hexcol == sheet["bottomwear"]
    assert tuple(out[0, 0, :3]) == col.DEFAULT_PALETTE[18]


def test_palette_coverage_splits_scene_from_misses():
    report = col.palette_coverage(
        ["face", "front skirt", "background", "prop",
         "handwear", "mystery part"])
    assert report["total"] == 6 and report["mapped"] == 2
    assert report["scene_uncoloured"] == {"background": 1, "prop": 1}
    assert report["missed"] == {"handwear": 1, "mystery part": 1}
    assert report["missed_total"] == 2
    text = col.format_coverage(report)
    assert "MISSED 2" in text and "mystery part" in text


def test_coverage_for_path_reads_manifests(tmp_path=None):
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        sub = os.path.join(td, "out_a")
        os.makedirs(sub)
        with open(os.path.join(sub, "manifest.json"), "w") as fh:
            json.dump({"layers": [{"name": "face"},
                                  {"name": "back skirt"}]}, fh)
        report = col.coverage_for_path(td)
        assert report["manifests"] == 1
        assert report["mapped"] == 2 and report["missed_total"] == 0
        try:
            col.coverage_for_path(os.path.join(td, "nope"))
        except ValueError:
            pass
        else:
            raise AssertionError("missing manifest must raise, not zero")


def test_colorize_check_names_unusable_input_instead_of_crashing():
    # Loop cycle 5195: colorize-check is the audit run because a
    # stored result looks wrong, but wrong-shape manifests crashed
    # it with AttributeError (CLI catches only ValueError), an
    # empty/nameless manifest read as a clean 0/0, a bare string of
    # names iterated character by character, falsy non-object
    # palettes ([], "", 0) silently became the default, bad colour
    # values escaped the palette preflight as TypeError/
    # OverflowError (bool coloured as 1), and colorize_layer
    # clipped 999 to 255 / cast NaN to black.
    import json
    import tempfile
    from amvcharsplit import split as partsplit

    def raises_value_error(fn, label):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"{label} should raise ValueError")

    for bad_name in (5, None, ["face"]):
        raises_value_error(lambda n=bad_name: col.class_id_for_layer(n),
                           f"class_id {bad_name!r}")
    for bad_names in ("face", b"face", {"face": 1}, None, 5):
        raises_value_error(lambda n=bad_names: col.palette_coverage(n),
                           f"coverage {bad_names!r}")
    report = col.palette_coverage(["face", 5, None, "  ", ["x"]])
    assert report["total"] == 5 and report["mapped"] == 1, report
    assert report["missed_total"] == 4, report

    for bad_palette in ([], "", 0, False, ["hair"]):
        raises_value_error(lambda p=bad_palette: col.resolve_palette(p),
                           f"palette {bad_palette!r}")
    assert col.resolve_palette({}) == col.DEFAULT_PALETTE
    assert col.resolve_palette(None) == col.DEFAULT_PALETTE
    for bad_colour in (None, 5, (True, 0, 0), ("255", 0, 0),
                       {"r": 1, "g": 2, "b": 3},
                       (float("nan"), 0, 0), (float("inf"), 0, 0),
                       (255, 0), (999, -5, 0)):
        raises_value_error(
            lambda c=bad_colour: col.resolve_palette({"hair": c}),
            f"colour {bad_colour!r}")
        raises_value_error(lambda c=bad_colour: col.hex_of(c),
                           f"hex {bad_colour!r}")
    rgba = _layer([[(255, 255, 255, 255)]])
    for bad_colour in ((999, 0, 0), (float("nan"), 0, 0), (255, 0)):
        raises_value_error(
            lambda c=bad_colour: col.colorize_layer(rgba, c),
            f"colorize_layer {bad_colour!r}")
    assert tuple(col.colorize_layer(rgba, (150, 40, 50))[0, 0, :3]) \
        == (150, 40, 50)

    with tempfile.TemporaryDirectory() as td:
        def write(sub, content):
            path = os.path.join(td, sub)
            os.makedirs(path)
            with open(os.path.join(path, "manifest.json"), "w") as fh:
                fh.write(content if isinstance(content, str)
                         else json.dumps(content))
            return path

        bad_shapes = [
            write("list", [1, 2]),
            write("strlayers", {"layers": "face"}),
            write("strlayer", {"layers": ["face"]}),
            write("intname", {"layers": [{"name": 5}]}),
            write("nolayers", {"canvas": [10, 10]}),
            write("emptylayers", {"layers": []}),
            write("nameless", {"layers": [{"file": "x.png"}]}),
            write("corrupt", "{oops"),
        ]
        for path in bad_shapes:
            report = col.coverage_for_path(path)
            assert report["problems"], (path, report)
            assert report["mapped"] == 0, (path, report)
            assert "PROBLEMS" in col.format_coverage(report)
            assert partsplit.main(["colorize-check", path]) == 1, path
        # One bad manifest under a root does not sink the good one.
        root = os.path.join(td, "root")
        os.makedirs(os.path.join(root, "good"))
        os.makedirs(os.path.join(root, "bad"))
        with open(os.path.join(root, "good", "manifest.json"), "w") as fh:
            json.dump({"layers": [{"name": "face"},
                                  {"name": "front skirt"}]}, fh)
        with open(os.path.join(root, "bad", "manifest.json"), "w") as fh:
            json.dump({"layers": "face"}, fh)
        report = col.coverage_for_path(root)
        assert report["manifests"] == 2 and report["mapped"] == 2, report
        assert len(report["problems"]) == 1, report
        assert partsplit.main(["colorize-check", root]) == 1
        good = os.path.join(root, "good")
        report = col.coverage_for_path(good)
        assert report["problems"] == [] and report["mapped"] == 2, report
        assert partsplit.main(["colorize-check", good]) == 0
        assert partsplit.main(
            ["colorize-check", os.path.join(td, "nope")]) == 2


def test_combined_and_lookalike_names_miss_visibly():
    # Loop cycle 5253: the legacy fallback matched any name
    # STARTING with a known spelling, so a user-combined layer
    # ("front hair combined", stored) colourised as hair base
    # and palette_coverage counted it mapped, while its sibling
    # combined layers ("hair combined", "legs combined") missed
    # -- a joined piece silently coloured as one part.  Combined
    # and lookalike names are unknown, not the part they start
    # with; only genuine twin-tail legacy spellings resolve.
    for name in ("front hair combined", "back hair combined",
                 "hair base combined", "topwear combined",
                 "face combined", "arm-l combined",
                 "ears-l combined", "iris-l combined",
                 "hair combined", "legs combined",
                 "front back hair combined", "hair", "prop-x",
                 "hair strands", "hair strandXYZ", "faceplate",
                 "necklace", "tail", "tails-l", "tail-l combined",
                 "fall-rXYZ"):
        assert col.class_id_for_layer(name) is None, name
    report = col.palette_coverage(
        ["front hair combined", "face", "front tail-l"])
    assert report["mapped"] == 2, report
    assert report["missed"] == {"front hair combined": 1}, report
    # Twin-tail legacy spellings keep the hair palette in the
    # taxonomy grammar: view, side, piece, case, twin suffix.
    for name in ("tail-l", "tail-r", "fall-l", "fall-r",
                 "Tail-l", "TAIL-L", "front tail-l", "side fall-r",
                 "view 1 tail-l", "tail-l piece 01", "tail-l 01",
                 "tail-l_inpainted", "front fall-r piece 02"):
        assert col.class_id_for_layer(name) == 1, name
    # Every NAME_TO_CLASS spelling still resolves to its class:
    # through the taxonomy for registered bases, legacy grammar
    # for the twin-tails.
    for name, cid in col.NAME_TO_CLASS.items():
        assert col.class_id_for_layer(name) == cid, name
    # Registered spellings unchanged.
    assert col.class_id_for_layer("Hair strand 02") == 8
    assert col.class_id_for_layer("front hair strand 01") == 8
    assert col.class_id_for_layer("front skirt") == 18


def test_known_name_joined_pieces_named_not_mapped():
    # Loop cycle 5291: cycle 5253 made combined NAMES miss, but
    # coverage_for_path discarded combined_from/kind, so a join
    # under a known name ("face" of face+neck, kind-combined
    # front hair, joined background/twin) counted mapped to that
    # section's palette, missed none, problems [] -- colouring a
    # joined piece as one part. Gate 10's joined test (5276) now
    # names it in the audit; clean spellings stay mapped.
    import json
    import tempfile
    from amvcharsplit import split as partsplit

    with tempfile.TemporaryDirectory() as td:
        def write(sub, layers):
            path = os.path.join(td, sub)
            os.makedirs(path)
            with open(os.path.join(path, "manifest.json"), "w") as fh:
                json.dump({"layers": layers}, fh)
            return path

        joined_dir = write("joined", [
            {"name": "face", "combined_from": ["face", "neck"]},
            {"name": "front hair", "kind": "combined"},
            {"name": "background",
             "combined_from": ["background", "face"]},
            {"name": "face_inpainted",
             "combined_from": ["face", "neck"]},
            {"name": "front hair combined", "kind": "combined",
             "combined_from": ["front hair piece 01",
                               "front hair piece 02"]},
            {"name": "face", "combined_from": ["face", "neck"]},
            {"name": "neck"},  # clean layer sharing no join
        ])
        report = col.coverage_for_path(joined_dir)
        assert report["total"] == 7, report
        assert report["mapped"] == 1, report  # neck only
        assert report["by_class"] == {"neck": 1}, report
        assert report["scene_uncoloured"] == {}, report
        assert report["missed"] == {}, report
        assert report["joined_total"] == 6, report
        assert report["joined"]["face"] == 2, report
        # Duplicate joined face named once; unknown join both reasons.
        face_probs = [p for p in report["problems"]
                      if "'face':" in p]
        assert len(face_probs) == 1, report["problems"]
        assert "combined layer of ['face', 'neck']" in face_probs[0]
        unknown = [p for p in report["problems"]
                   if "front hair combined" in p]
        assert len(unknown) == 1 and "unknown section" in unknown[0] \
            and "combined layer" in unknown[0], report["problems"]
        text = col.format_coverage(report)
        assert "JOINED 6" in text and "PROBLEMS" in text, text
        assert partsplit.main(["colorize-check", joined_dir]) == 1

        clean_dir = write("clean", [
            {"name": "face", "combined_from": ["face"]},
            {"name": "topwear", "kind": "combined",
             "combined_from": ["topwear"]},
            {"name": "leg-l", "combined_from": ["leg-l", "leg-l"]},
            {"name": "arm-l", "combined_from": "arm-l+arm-r"},
            {"name": "background"},
            {"name": "tail-l", "combined_from": ["tail-l"]},
        ])
        report = col.coverage_for_path(clean_dir)
        assert report["mapped"] == 5, report
        assert report["joined"] == {} and report["joined_total"] == 0
        assert report["problems"] == [], report
        assert report["scene_uncoloured"] == {"background": 1}
        assert partsplit.main(["colorize-check", clean_dir]) == 0
    # Name-only coverage cannot judge joins and says so by shape.
    report = col.palette_coverage(["face"])
    assert report["joined"] == {} and report["joined_total"] == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
