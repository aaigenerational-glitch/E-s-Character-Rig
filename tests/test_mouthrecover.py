"""Queue item 3 step 8: mouth-stroke recovery judge.

Fixtures replicate the stored pattern measured cycle 5320:
full-body mouth missing after foreign-mass removal, the
real mouth three faint strokes, right+lower claimed by a
misnamed nose section, left stroke px claimed by front
hair.  A present mouth must read present, strokes that do
not group must read ambiguous -- the judge must neither
always-refuse nor invent a mouth from shadow rows.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.mouthrecover import (format_report,
                                       judge_mouth_recovery)

W, H = 200, 300
SKIN = (240, 211, 195, 255)
DARK = (60, 40, 40, 255)
PINK = (240, 170, 200, 255)


def _fixture(root, specs, strokes):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, blobs) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = img.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    src = Image.new("RGB", (W, H), SKIN[:3])
    px = src.load()
    for x0, y0, x1, y1 in strokes:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = DARK[:3]
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    return d, src_path


def _specs(extra=()):
    # iris centres 82.5/117.5, iw=ih=15, iris bottom 95;
    # mouth zone x 76..124, y 95..140
    specs = [
        ("face", [(60, 40, 140, 170, SKIN)]),
        ("iris-l (full circle)", [(75, 80, 90, 95, DARK)]),
        ("iris-r (full circle)", [(110, 80, 125, 95, DARK)]),
        ("eyelash-l", [(73, 76, 92, 82, DARK)]),
        ("eyelash-r", [(108, 76, 127, 82, DARK)]),
    ]
    return specs + list(extra)


# three mouth strokes like the full-body pattern
STROKES = [(86, 118, 94, 120), (106, 118, 114, 120),
           (96, 124, 104, 126)]


def test_missing_mouth_three_strokes_recoverable(tmp_path):
    # nose section misnamed over right+lower strokes, front
    # hair claiming px of the left stroke
    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("nose", [(106, 118, 114, 120, DARK),
                  (96, 124, 104, 126, DARK)]),
        ("front hair", [(86, 118, 88, 120, PINK)]),
    ]), strokes=STROKES)
    report = judge_mouth_recovery(d, src, str(tmp_path / "out"))
    mouth = report["views"]["single"]["mouth"]
    assert mouth["verdict"] == "recoverable"
    assert len(mouth["strokes"]) == 3
    assert mouth["claimed_by"]["nose"] > 0
    assert mouth["claimed_by"]["front hair"] > 0
    assert os.path.exists(mouth["candidate_mask"])
    assert "recoverable" in format_report(report)


def test_present_mouth_and_no_stroke_named(tmp_path):
    d, src = _fixture(str(tmp_path / "a"), _specs(extra=[
        ("mouth", [(92, 118, 108, 126, DARK)]),
    ]), strokes=STROKES)
    report = judge_mouth_recovery(
        d, src, str(tmp_path / "a" / "out"))
    assert report["views"]["single"]["mouth"]["verdict"] \
        == "present"

    d, src = _fixture(str(tmp_path / "b"), _specs(), strokes=[])
    report = judge_mouth_recovery(
        d, src, str(tmp_path / "b" / "out"))
    mouth = report["views"]["single"]["mouth"]
    assert mouth["verdict"] == "no-stroke-found"
    assert "candidate_mask" not in mouth


def test_ungrouped_strokes_ambiguous_not_invented(tmp_path):
    # strokes spanning more than one iris height vertically
    # (shadow rows) must not group into a mouth
    d, src = _fixture(str(tmp_path), _specs(), strokes=[
        (86, 100, 94, 102), (106, 130, 114, 132)])
    report = judge_mouth_recovery(d, src, str(tmp_path / "out"))
    mouth = report["views"]["single"]["mouth"]
    assert mouth["verdict"] == "ambiguous"
    assert "candidate_mask" not in mouth


def test_source_size_mismatch_is_a_problem(tmp_path):
    d, src = _fixture(str(tmp_path), _specs(), strokes=STROKES)
    Image.new("RGB", (50, 50), SKIN[:3]).save(src)
    report = judge_mouth_recovery(d, src, str(tmp_path / "out"))
    assert report["problems"]
    assert report["views"] == {}


def _alpha(d, name):
    man = json.load(open(os.path.join(d, "manifest.json")))
    for layer in man["layers"]:
        if layer["name"] == name:
            img = Image.open(os.path.join(d, layer["file"]))
            return sum(1 for a in img.convert("RGBA")
                       .getchannel("A").getdata() if a > 10)
    return None


def test_apply_creates_mouth_and_moves_claimed_px(tmp_path):
    """Step 9: recoverable verdict creates the mouth as its
    own section; px claimed by the misnamed nose / front
    hair are cleared from them, and a claimant emptied by
    the move is removed whole and named missing."""
    import inspect

    from amvcharsplit.mouthrecover import apply_mouth_recovery
    from amvcharsplit.split import split_image, split_sheet

    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("nose", [(106, 118, 114, 120, DARK),
                  (96, 124, 104, 126, DARK)]),
        ("front hair", [(86, 118, 88, 120, PINK)]),
    ]), strokes=STROKES)
    man_path = os.path.join(d, "manifest.json")
    man = json.load(open(man_path))
    man["composite_order"] = [l["name"] for l in man["layers"]]
    for layer in man["layers"]:
        layer["z"] = {"face": 130, "nose": 290,
                      "front hair": 150}.get(layer["name"], 200)
    json.dump(man, open(man_path, "w"))

    summary = apply_mouth_recovery(d, src)
    assert summary["applied"] and not summary["problems"]
    assert [r["name"] for r in summary["created"]] == ["mouth"]
    assert summary["created"][0]["parent"] == "face"
    assert summary["created"][0]["z"] == 300
    assert summary["created_px"] == _alpha(d, "mouth") > 0
    # claimed px moved off both claimants, emptying them
    assert summary["moved_px"] > 0
    assert set(summary["removed_sections"]) == \
        {"nose", "front hair"}
    assert _alpha(d, "nose") is None
    assert any("nose-missing" in x for x in summary["defects"])
    man = json.load(open(man_path))
    assert [l["name"] for l in man["layers"]].count("mouth") == 1
    assert "mouth" in man["composite_order"]
    assert "nose" not in man["composite_order"]

    # re-apply: mouth present, never duplicated
    again = apply_mouth_recovery(d, src)
    assert again["applied"] and again["created"] == []
    assert again["verdicts"]["mouth"] == "present"

    # present + ambiguous create nothing, withheld counted
    d2, src2 = _fixture(str(tmp_path / "p"), _specs(extra=[
        ("mouth", [(92, 118, 108, 126, DARK)]),
    ]), strokes=STROKES)
    s2 = apply_mouth_recovery(d2, src2)
    assert s2["applied"] and s2["created"] == []
    assert s2["verdicts"]["mouth"] == "present"
    d3, src3 = _fixture(str(tmp_path / "a"), _specs(),
                        strokes=[(86, 100, 94, 102),
                                 (106, 130, 114, 132)])
    s3 = apply_mouth_recovery(d3, src3)
    assert s3["applied"] and s3["created"] == []
    assert s3["withheld"]["mouth"]["reasons"] == ["ambiguous"]
    assert s3["withheld_px"] > 0

    # behind a flag, default off; sheet splits accept it and
    # aggregate the per-view record
    assert inspect.signature(split_image).parameters[
        "clean_mouth_recover"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_mouth_recover=True)
    except ValueError as e:
        raise AssertionError(f"clean_mouth_recover refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_mouth_recover"' in src_text
    assert 'manifest["mouth_recovery"]' in src_text


def test_apply_refusal_creates_nothing(tmp_path):
    """A source that does not map to the canvas refuses the
    whole apply: no layer file, manifest untouched."""
    from amvcharsplit.mouthrecover import apply_mouth_recovery

    d, _src = _fixture(str(tmp_path), _specs(), strokes=STROKES)
    before = open(os.path.join(d, "manifest.json")).read()
    bad = os.path.join(str(tmp_path), "bad.png")
    Image.new("RGB", (50, 50), SKIN[:3]).save(bad)
    summary = apply_mouth_recovery(d, bad)
    assert not summary["applied"]
    assert summary["created"] == []
    assert _alpha(d, "mouth") is None
    assert open(os.path.join(d, "manifest.json")).read() == before
