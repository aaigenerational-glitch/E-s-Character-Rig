"""Audit A14: stored-output diff tool."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.diff import diff_outputs, format_diff, write_crop_sheet


def _layer(name, pixels=100, bbox=(0, 0, 10, 10), parent=None):
    return {"name": name, "file": f"layers/{name}.png", "pixels": pixels,
            "bbox": list(bbox), "parent": parent, "pivot": [5.0, 5.0],
            "z": 10, "kind": "cutout", "in_composite": True}


def _write(root, name, layers, fail=(), verdict="fail", head="abc1234",
           qa_layers=None, warnings=(), settings=None):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "layers"), exist_ok=True)
    manifest = {"source": "/elsewhere/schoolgirl.jpg",
                "canvas": [100, 100], "git": {"head": head},
                "settings": ({"sheet": False} if settings is None
                             else settings), "layers": layers,
                "warnings": list(warnings),
                "qa_verdict": verdict, "qa_fail_flags": list(fail)}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    qa = {"verdict": verdict, "fail_flags": list(fail),
          "flags": list(fail), "layers": qa_layers or {}}
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump(qa, f)
    return d


def test_diff_names_drops_adds_renames_and_omission(tmp_path):
    root = str(tmp_path)
    old = _write(root, "old",
                 [_layer("face"), _layer("eyebrow-r", 40, (20, 0, 30, 5)),
                  _layer("Hair strand 01", 500, (0, 0, 50, 50)),
                  _layer("neck", 200, (40, 40, 60, 80), parent="face")],
                 fail=["a", "b", "c"],
                 qa_layers={"neck": {"components": 32,
                                     "detached_fraction": 0.52}})
    new = _write(root, "new",
                 [_layer("face"), _layer("glasses", 90, (10, 10, 40, 20)),
                  _layer("hair strand 01", 500, (0, 0, 50, 50)),
                  _layer("neck", 260, (40, 40, 60, 84), parent=None)],
                 fail=["a"], head="def5678",
                 qa_layers={"neck": {"components": 3,
                                     "detached_fraction": 0.0}},
                 warnings=["new warning"])
    diff = diff_outputs(old, new)
    layers = diff["layers"]
    assert layers["dropped"] == ["eyebrow-r"]
    assert layers["added"] == ["glasses"]
    assert layers["renames"] == [{"from": "Hair strand 01",
                                   "to": "hair strand 01",
                                   "basis": "taxonomy",
                                   "pixels": 500}]
    assert layers["unchanged"] == ["face"]
    neck = layers["changed"]["neck"]
    assert neck["pixels"] == [200, 260]
    assert neck["parent"] == ["face", None]
    assert neck["components"] == [32, 3]
    assert diff["header_changes"]["git_head"] == ["abc1234", "def5678"]
    assert diff["qa"]["fail_flags"]["removed"] == ["b", "c"]
    assert diff["warnings"]["added"] == ["new warning"]
    # Score improved 3 -> 1 while eyebrow-r vanished: must be called out.
    assert diff["omission_warning"] is True
    report = format_diff(diff)
    assert "OMISSION WARNING" in report
    assert "DROPPED layer: eyebrow-r" in report
    assert "pixels 200 -> 260 (+60)" in report


def test_identical_outputs_and_missing_qa(tmp_path):
    root = str(tmp_path)
    old = _write(root, "old", [_layer("face")], fail=["a"])
    new = _write(root, "new", [_layer("face")], fail=["a"])
    os.remove(os.path.join(new, "qa.json"))
    diff = diff_outputs(old, new)
    assert diff["layers"]["changed"] == {}
    assert diff["omission_warning"] is False
    # qa.json missing falls back to manifest qa_fail_flags, and the
    # unreadable file is named rather than silently treated as clean.
    assert diff["qa"]["fail_flags"]["new"] == 1
    assert any("qa.json" in p for p in diff["problems"])
    assert "no layer or header differences" in format_diff(diff)


def test_crop_sheet_rows_for_changed_and_absent(tmp_path):
    from PIL import Image
    root = str(tmp_path)
    old = _write(root, "old", [_layer("face"), _layer("neck", 200)])
    new = _write(root, "new", [_layer("face", 150), _layer("glasses", 90)])
    for d, names in ((old, ["face", "neck"]), (new, ["face"])):
        for name in names:
            Image.new("RGBA", (100, 100), (200, 100, 100, 255)).save(
                os.path.join(d, "layers", f"{name}.png"))
    # new/glasses.png deliberately absent: labelled cell, not a skip.
    diff = diff_outputs(old, new)
    out = os.path.join(root, "crops.png")
    rows = write_crop_sheet(diff, out, thumb=40)
    assert rows == 3  # neck dropped, glasses added, face changed
    assert os.path.getsize(out) > 0


def test_format_diff_expands_settings_changes(tmp_path):
    # Regression (cycle 5133): header_changes["settings"] is a dict of
    # per-key [old, new], but format_diff unpacked every header value
    # as a pair -- crashing with >=3 changed settings ("too many
    # values to unpack", seen diffing real sheet outputs) and silently
    # mislabelling with exactly 2 (the two key names as old/new).
    root = str(tmp_path)
    for n, old_s, new_s in (
            (3, {"sheet": False, "colorize": False, "seed": 1},
             {"sheet": True, "colorize": True, "seed": 2}),
            (2, {"sheet": False, "seed": 1},
             {"sheet": True, "seed": 2}),
            (1, {"sheet": False}, {"sheet": True})):
        old = _write(root, f"old{n}", [_layer("face")], settings=old_s)
        new = _write(root, f"new{n}", [_layer("face")], settings=new_s)
        diff = diff_outputs(old, new)
        assert len(diff["header_changes"]["settings"]) == n
        report = format_diff(diff)
        for key in old_s:
            assert f"header settings.{key}: " \
                   f"{old_s[key]!r} -> {new_s[key]!r}" in report
        # The dict itself must never be rendered as an old->new pair.
        assert "header settings:" not in report


def test_diff_names_unusable_plates_and_wrong_shapes(tmp_path):
    # Regression (loop cycle 5190): diff judged a re-split from
    # manifests only -- an alpha-less plate and a wrong-size
    # thumbnail diffed with zero problems and rendered as normal
    # crops; a string layers/warnings/fail_flags silently read as
    # empty (warnings iterated into single characters), and a list
    # layer name / int source / string git/settings / unhashable
    # flag crashed.  Mirror of ae-check 5184 / QA 5188 /
    # crop-sheet 5189.
    from PIL import Image
    root = str(tmp_path)
    old = _write(root, "old", [_layer("face")])
    new = _write(root, "new", [_layer("face", 150)])
    Image.new("RGB", (100, 100), (255, 0, 0)).save(
        os.path.join(old, "layers", "face.png"))       # no alpha
    Image.new("RGBA", (10, 10), (0, 255, 0, 255)).save(
        os.path.join(new, "layers", "face.png"))       # thumbnail
    diff = diff_outputs(old, new)
    assert any(p.startswith("old:") and "no alpha" in p
               for p in diff["problems"])
    assert any(p.startswith("new:") and "10x10" in p
               for p in diff["problems"])
    report = format_diff(diff)
    assert "PROBLEM: old:" in report
    # Crop cells for unusable plates are labelled, not rendered:
    # the sheet still writes one row and neither cell is the
    # plate's solid colour.
    out = os.path.join(root, "crops.png")
    assert write_crop_sheet(diff, out, thumb=40) == 1
    sheet = Image.open(out).convert("RGB")
    assert sheet.getpixel((20, 36)) != (255, 0, 0)
    assert sheet.getpixel((68, 36)) != (0, 255, 0)

    # Wrong shapes: named problems, healthy side still compared.
    def manifest(**kw):
        m = {"source": "/x/a.jpg", "canvas": [100, 100],
             "git": {"head": "a"}, "settings": {},
             "layers": [_layer("face")], "warnings": []}
        m.update(kw)
        return m

    def qa(**kw):
        q = {"verdict": "fail", "fail_flags": [], "flags": [],
             "layers": {}}
        q.update(kw)
        return q

    cases = [
        ("list manifest", [], qa(), "not a JSON object"),
        ("list qa", manifest(), [1], "not a JSON object"),
        ("string layers", manifest(layers="face"), qa(),
         "layers is not a list"),
        ("list name", manifest(layers=[dict(_layer("face"),
                                           name=["face"])]), qa(),
         "no usable name"),
        ("int source", manifest(source=7), qa(),
         "source is not a string"),
        ("string git", manifest(git="abc"), qa(),
         "git is not an object"),
        ("string settings", manifest(settings="sheet"), qa(),
         "settings is not an object"),
        ("string warnings", manifest(warnings="oops"), qa(),
         "warnings is not a list"),
        ("unhashable flag", manifest(), qa(fail_flags=[["a"]]),
         "non-string"),
        ("string fail_flags", manifest(), qa(fail_flags="abc"),
         "fail_flags is not a list"),
        ("string qa layers", manifest(), qa(layers="face"),
         "qa.json layers is not an object"),
        ("string qa layer", manifest(),
         qa(layers={"face": "bad"}), "is not an object"),
    ]
    good = _write(root, "good", [_layer("face")])
    for label, man, q, needle in cases:
        d = os.path.join(root, "case")
        os.makedirs(os.path.join(d, "layers"), exist_ok=True)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(man, f)
        with open(os.path.join(d, "qa.json"), "w") as f:
            json.dump(q, f)
        diff = diff_outputs(d, good)
        assert any(needle in p for p in diff["problems"]), \
            (label, diff["problems"])
        format_diff(diff)  # must not crash
        # No character-iteration phantoms from string fields.
        assert diff["warnings"]["removed"] == [], label

    # Crop-sheet geometry / bbox / file shapes refuse or label,
    # never crash; CLI unwritable --crops is a clean rc 2.
    for thumb in (0, -5, True, "40"):
        try:
            write_crop_sheet(diff, out, thumb=thumb)
        except ValueError:
            pass
        else:
            raise AssertionError(f"thumb={thumb!r} accepted")
    for label, rec in (
            ("string bbox", dict(_layer("face", 150), bbox="abcd")),
            ("short bbox", dict(_layer("face", 150), bbox=[0, 0])),
            ("list file", dict(_layer("face", 150), file=["x"]))):
        bad = _write(root, "bad", [rec])
        Image.new("RGBA", (100, 100), (1, 2, 3, 255)).save(
            os.path.join(bad, "layers", "face.png"))
        d2 = diff_outputs(good, bad)
        assert write_crop_sheet(d2, out, thumb=40) == 1, label
    from amvcharsplit.split import main
    rc = main(["diff", good, good, "--crops",
               os.path.join(root, "nope", "crops.png")])
    assert rc == 2


def test_spelling_renames_pair_through_taxonomy(tmp_path):
    # Regression (loop cycle 5244): rename pairing required identical
    # pixels AND bbox, so a section that changed spelling and pixels
    # in one re-split -- pre-A11 "Hair strand 01" -> "hair strand
    # 01", "skirt" -> "bottomwear", "ears-l" -> "ear-l", bare
    # "iris-l" -> "iris-l (full circle)" -- read as dropped + added,
    # fired the omission warning on an improving score, and its
    # pixel movement was never compared.  Stored manifests carry
    # 1,110 capitalised layers under 11 two-spelling identities.
    root = str(tmp_path)
    old = _write(root, "old",
                 [_layer("Hair strand 01", 500, (0, 0, 50, 50)),
                  _layer("skirt", 300, (0, 50, 50, 90)),
                  _layer("ears-l", 40, (0, 0, 5, 5)),
                  _layer("iris-l", 30, (10, 10, 15, 15)),
                  _layer("face", 400, (20, 0, 60, 40)),
                  _layer("eyebrow-l", 20, (25, 5, 35, 8),
                         parent="Face")],
                 fail=["a", "b"],
                 qa_layers={"Hair strand 01": {"components": 9}})
    new = _write(root, "new",
                 [_layer("hair strand 01", 450, (0, 0, 48, 50)),
                  _layer("bottomwear", 320, (0, 50, 52, 90)),
                  _layer("ear-l", 42, (0, 0, 5, 6)),
                  _layer("iris-l (full circle)", 55, (10, 10, 16, 16)),
                  _layer("face", 400, (20, 0, 60, 40)),
                  _layer("eyebrow-l", 20, (25, 5, 35, 8),
                         parent="face")],
                 fail=["a"],
                 qa_layers={"hair strand 01": {"components": 3}})
    diff = diff_outputs(old, new)
    layers = diff["layers"]
    assert layers["dropped"] == [] and layers["added"] == []
    assert {(r["from"], r["to"], r["basis"]) for r in layers["renames"]} \
        == {("Hair strand 01", "hair strand 01", "taxonomy"),
            ("skirt", "bottomwear", "taxonomy"),
            ("ears-l", "ear-l", "taxonomy"),
            ("iris-l", "iris-l (full circle)", "taxonomy")}
    # Renamed sections are compared under the new name; the file
    # path tracking the rename is not a change, and a parent that
    # only changed spelling is not a reparenting.
    assert layers["changed"]["hair strand 01"]["pixels"] == [500, 450]
    assert layers["changed"]["hair strand 01"]["components"] == [9, 3]
    assert "file" not in layers["changed"]["hair strand 01"]
    assert layers["changed"]["bottomwear"]["pixels"] == [300, 320]
    assert "eyebrow-l" not in layers["changed"]
    assert layers["unchanged"] == ["eyebrow-l", "face"]
    # Nothing was dropped, so the better score is not omission.
    assert diff["omission_warning"] is False
    report = format_diff(diff)
    assert "RENAMED (same section, new spelling): skirt -> " \
        "bottomwear" in report
    assert "OMISSION WARNING" not in report

    # Unknown lookalikes never pair through the taxonomy, an
    # inpainted twin is not its cutout, and an ambiguous identity
    # (two dropped spellings, one added) stays unpaired.
    old2 = _write(root, "old2",
                  [_layer("faceplate", 100, (0, 0, 10, 10)),
                   _layer("face", 400, (20, 0, 60, 40)),
                   _layer("Hair strand 02", 200, (0, 0, 20, 20)),
                   _layer("hair strand 2", 90, (0, 0, 9, 10))],
                  fail=["a", "b"])
    new2 = _write(root, "new2",
                  [_layer("faceplate2", 80, (0, 0, 8, 10)),
                   _layer("face_inpainted", 420, (20, 0, 60, 42)),
                   _layer("HAIR STRAND 02", 180, (0, 0, 19, 20))],
                  fail=["a"])
    layers2 = diff_outputs(old2, new2)["layers"]
    assert layers2["renames"] == []
    assert "faceplate" in layers2["dropped"]
    assert "face" in layers2["dropped"]
    assert "face_inpainted" in layers2["added"]

    # A renamed-and-changed section gets one crop row, not two.
    from PIL import Image
    for d, names in ((old, ["Hair strand 01"]),
                     (new, ["hair strand 01"])):
        for name in names:
            Image.new("RGBA", (100, 100), (200, 100, 100, 255)).save(
                os.path.join(d, "layers", f"{name}.png"))
    rows = write_crop_sheet(diff, os.path.join(root, "crops.png"),
                            thumb=40)
    assert rows == 4  # the four renamed sections, once each


def test_diff_names_joined_sections_and_never_renames_them(tmp_path):
    # Cycle 5278: gate 10 fails unknown/combined sections, but the
    # diff never named one -- joining front+back hair into "front
    # hair combined" at back hair's pixel count/bbox paired as a
    # probable rename, a same-name layer gaining combined_from
    # read unchanged, and the falling flag count drew no omission
    # warning for the join.
    root = str(tmp_path)
    combined = _layer("front hair combined", 1000, (0, 0, 50, 50))
    combined["kind"] = "combined"
    combined["combined_from"] = ["front hair", "back hair"]
    joined_face = _layer("face", 500, (10, 10, 40, 40))
    joined_face["combined_from"] = ["face", "neck"]
    old = _write(root, "old",
                 [_layer("front hair", 900, (0, 0, 50, 40)),
                  _layer("back hair", 1000, (0, 0, 50, 50)),
                  _layer("face", 500, (10, 10, 40, 40))],
                 fail=["a", "b", "c"])
    new = _write(root, "new", [combined, joined_face], fail=["a"])
    diff = diff_outputs(old, new)
    layers = diff["layers"]
    assert layers["renames"] == []
    assert layers["dropped"] == ["back hair", "front hair"]
    assert layers["added"] == ["front hair combined"]
    assert layers["changed"]["face"]["combined_from"] == \
        [None, ["face", "neck"]]
    assert "face" not in layers["unchanged"]
    assert [g["name"] for g in diff["gained_section_problems"]] == \
        ["face", "front hair combined"]
    assert diff["omission_warning"] is True
    report = format_diff(diff)
    assert "new: 'front hair combined': unknown section" in report
    assert "combined layer of ['front hair', 'back hair']" in report
    assert "unknown/combined sections were gained" in report
    assert "RENAMED" not in report

    # A join under a known spelling does not pair through the
    # taxonomy rename either, and gained alone (nothing dropped)
    # still fires the guard when flags fall.
    strand = _layer("hair strand 01", 500, (0, 0, 50, 50))
    strand["kind"] = "combined"
    strand["combined_from"] = ["hair strand 01", "hair strand 02"]
    old2 = _write(root, "old2",
                  [_layer("Hair strand 01", 500, (0, 0, 50, 50))],
                  fail=["a", "b"])
    new2 = _write(root, "new2", [strand], fail=["a"])
    diff2 = diff_outputs(old2, new2)
    assert diff2["layers"]["renames"] == []
    assert diff2["omission_warning"] is True

    # Clean pins: a single-constituent combine is a rename, a
    # view-N sheet label and a recorded-gap base are known, and
    # an identical combined layer on both sides is named but
    # gained by neither, so no omission warning fires.
    single = _layer("front hair", 900, (0, 0, 50, 40))
    single["kind"] = "combined"
    single["combined_from"] = ["front hair"]
    clean = [single, _layer("view 2 front hair", 300, (0, 0, 30, 30)),
             _layer("handwear", 100, (0, 0, 10, 10))]
    old3 = _write(root, "old3", clean, fail=["a", "b"])
    new3 = _write(root, "new3", [dict(r) for r in clean], fail=["a"])
    diff3 = diff_outputs(old3, new3)
    assert diff3["problems"] == []
    assert diff3["gained_section_problems"] == []
    assert diff3["omission_warning"] is False

    old4 = _write(root, "old4", [combined], fail=["a"])
    new4 = _write(root, "new4", [dict(combined)], fail=["a"])
    diff4 = diff_outputs(old4, new4)
    assert any("unknown section" in p for p in diff4["problems"])
    assert diff4["gained_section_problems"] == []
    assert diff4["omission_warning"] is False
