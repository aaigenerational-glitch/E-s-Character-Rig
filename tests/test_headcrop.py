"""Queue item 3 step 1: head/face crop planner.

Fixture replicates the stored patterns: full-body brows missing
with the brow zone owned by the face plate/front hair,
schoolgirl eyebrow-r missing, sheet front no face, sheet side
hair mass named face, back-view phantom features.  A clean
stack must plan with zero defects -- the planner must not be
always-fail, and hair giants must never set the crop box.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.headcrop import format_report, plan_head_crop

W, H = 200, 300
SKIN = (240, 211, 195, 255)
DARK = (60, 40, 40, 255)
PINK = (240, 170, 200, 255)


def _result(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, spec in enumerate(specs):
        name, blobs = spec[0], spec[1]
        extra = spec[2] if len(spec) > 2 else {}
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = img.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname, **extra})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def _clean_specs(brows=True):
    specs = [
        ("face", [(60, 40, 140, 140, SKIN)]),
        # hair giant reaching the legs must not set the crop
        ("back hair", [(40, 20, 160, 290, PINK)]),
        ("iris-l (full circle)", [(75, 80, 90, 95, DARK)]),
        ("iris-r (full circle)", [(110, 80, 125, 95, DARK)]),
        ("eyelash-l", [(73, 76, 92, 82, DARK)]),
        ("eyelash-r", [(108, 76, 127, 82, DARK)]),
        ("mouth", [(92, 120, 108, 128, DARK)]),
    ]
    if brows:
        specs += [("eyebrow-l", [(72, 64, 94, 68, DARK)]),
                  ("eyebrow-r", [(106, 64, 128, 68, DARK)])]
    return specs


def test_clean_stack_plans_square_crop_without_hair_giant(tmp_path):
    d = _result(str(tmp_path), _clean_specs())
    report = plan_head_crop(d, str(tmp_path / "out"))
    view = report["views"]["single"]
    assert view["verdict"] == "planned"
    assert view["defects"] == []
    x0, y0, x1, y1 = view["crop"]
    assert x1 - x0 == y1 - y0  # square
    assert y1 < 200  # back-hair giant to y290 did not set the box
    assert view["upscale"] > 1
    assert view["brow_zones"]["l"]["brow_present"]
    assert os.path.exists(view["composite"])
    assert "planned" in format_report(report)


def test_missing_brows_named_with_zone_owners(tmp_path):
    specs = _clean_specs(brows=False)
    specs.append(("front hair", [(60, 40, 140, 72, PINK)]))
    d = _result(str(tmp_path), specs)
    report = plan_head_crop(d, str(tmp_path / "out"))
    view = report["views"]["single"]
    assert view["verdict"] == "planned"
    for side in "lr":
        zone = view["brow_zones"][side]
        assert not zone["brow_present"]
        assert zone["owners"]["front hair"] > 0
    assert any("eyebrow-l missing" in d for d in view["defects"])
    assert any("eyebrow-r missing" in d for d in view["defects"])


def test_refusals_no_face_hair_mass_back_phantom(tmp_path):
    specs = [
        ("front eyelash-l", [(73, 76, 92, 82, DARK)]),
        ("front mouth", [(92, 120, 108, 128, DARK)]),
        ("side face", [(60, 40, 140, 140, PINK)]),
        ("side mouth", [(92, 120, 108, 128, DARK)]),
        ("back nose", [(95, 100, 105, 110, DARK)]),
        ("back mouth", [(92, 120, 108, 128, DARK)]),
    ]
    d = _result(str(tmp_path), specs)
    report = plan_head_crop(d, str(tmp_path / "out"))
    assert report["views"]["front"]["verdict"] == "refused-no-face"
    assert report["views"]["side"]["verdict"] == \
        "refused-no-eye-stack"
    back = report["views"]["back"]
    assert back["verdict"] == "refused-back-view"
    assert any("phantom" in d for d in back["defects"])


def test_unknown_and_joined_named_not_judged(tmp_path):
    specs = _clean_specs() + [
        ("hair", [(0, 0, 10, 10, PINK)]),
        ("faceplate", [(0, 0, 10, 10, SKIN)],
         {"combined_from": ["face", "neck"]}),
    ]
    d = _result(str(tmp_path), specs)
    report = plan_head_crop(d, str(tmp_path / "out"))
    assert any("hair: unknown" in p for p in report["problems"])
    assert any("faceplate: unknown" in p
               for p in report["problems"])
    assert report["views"]["single"]["verdict"] == "planned"
