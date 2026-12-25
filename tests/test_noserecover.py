"""Queue item 3 step 10: nose-stroke recovery judge.

Fixtures replicate the stored pattern measured cycle 5322:
full-body stored nose is mouth-stroke remnants below the
mouth top while the real nose is a thin vertical stroke
unclaimed on the face plate; schoolgirl has no nose
section, only a tiny tick.  A present nose must read
present, rival strokes ambiguous -- the judge must
neither always-refuse nor invent a nose from strays.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.noserecover import (format_report,
                                      judge_nose_recovery)

W, H = 200, 300
SKIN = (240, 211, 195, 255)
DARK = (60, 40, 40, 255)
PINK = (240, 170, 200, 255)


def _fixture(root, specs, strokes, size=(W, H)):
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
    src = Image.new("RGB", size, SKIN[:3])
    if size == (W, H):
        px = src.load()
        for x0, y0, x1, y1 in strokes:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = DARK[:3]
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    return d, src_path


def _specs(extra=()):
    # iris centres 82.5/117.5, iw=ih=15, iris top 80;
    # nose zone x 85..115, y 86..mouth top (118)
    specs = [
        ("face", [(60, 40, 140, 170, SKIN)]),
        ("iris-l (full circle)", [(75, 80, 90, 95, DARK)]),
        ("iris-r (full circle)", [(110, 80, 125, 95, DARK)]),
        ("eyelash-l", [(73, 76, 92, 82, DARK)]),
        ("eyelash-r", [(108, 76, 127, 82, DARK)]),
        ("mouth", [(90, 118, 110, 124, DARK)]),
    ]
    return specs + list(extra)


# thin vertical nose stroke, two halves like the full-body
STROKE = [(98, 98, 100, 108), (98, 110, 100, 116)]


def _nose(report):
    return report["views"]["single"]["nose"]


def test_suspect_stored_nose_real_stroke_found(tmp_path):
    # stored nose over the mouth row, real stroke unclaimed
    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("nose", [(104, 119, 112, 122, DARK)]),
        ("front hair", [(98, 98, 99, 108, PINK)]),
    ]), STROKE)
    report = judge_nose_recovery(
        d, src, str(tmp_path / "out"))
    nose = _nose(report)
    assert nose["verdict"] == "stored-nose-suspect"
    assert nose["candidate_bbox"] == [98, 98, 100, 116]
    assert nose["candidate_px"] == 32
    assert nose["claimed_by"] == {"front hair": 10}
    assert "stored-nose-suspect" in format_report(report)


def test_present_nose_reads_present(tmp_path):
    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("nose", [(98, 98, 100, 108, DARK),
                  (98, 110, 100, 116, DARK)]),
    ]), STROKE)
    nose = _nose(judge_nose_recovery(
        d, src, str(tmp_path / "out")))
    assert nose["verdict"] == "present"
    assert nose["candidate_overlap_stored_px"] == 32


def test_missing_nose_tiny_tick_partial(tmp_path):
    d, src = _fixture(str(tmp_path), _specs(),
                      [(99, 100, 100, 104)])
    nose = _nose(judge_nose_recovery(
        d, src, str(tmp_path / "out")))
    assert nose["verdict"] == "recoverable-partial"
    assert nose["candidate_px"] == 4


def test_rival_strokes_ambiguous_and_no_stroke(tmp_path):
    d, src = _fixture(str(tmp_path / "a"), _specs(),
                      [(90, 98, 92, 112),
                       (108, 98, 110, 112)])
    nose = _nose(judge_nose_recovery(
        d, src, str(tmp_path / "outa")))
    assert nose["verdict"] == "ambiguous"
    d, src = _fixture(str(tmp_path / "b"), _specs(), [])
    nose = _nose(judge_nose_recovery(
        d, src, str(tmp_path / "outb")))
    assert nose["verdict"] == "no-stroke-found"


def test_source_size_mismatch_is_problem(tmp_path):
    d, src = _fixture(str(tmp_path), _specs(), STROKE,
                      size=(100, 100))
    report = judge_nose_recovery(
        d, src, str(tmp_path / "out"))
    assert any("zones do not map" in p
               for p in report["problems"])


def test_glasses_bridge_remnant_is_not_a_nose(tmp_path):
    # dark tick touching the eyelash/frame section: the
    # schoolgirl bridge remnant pattern, excluded named
    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("glasses", [(96, 92, 104, 100, DARK)]),
    ]), [(99, 100, 100, 104)])
    nose = _nose(judge_nose_recovery(
        d, src, str(tmp_path / "out")))
    assert nose["verdict"] == "no-stroke-found"
    assert nose["excluded_adjacent_feature"] == [
        {"px": 4, "bbox": [99, 100, 100, 104]}]


def _alpha(d, name):
    man = json.load(open(os.path.join(d, "manifest.json")))
    for layer in man["layers"]:
        if layer["name"] == name:
            img = Image.open(os.path.join(d, layer["file"]))
            return sum(1 for a in img.convert("RGBA")
                       .getchannel("A").getdata() if a > 10)
    return None


def test_apply_replaces_suspect_and_moves_claimed_px(tmp_path):
    """Step 11: suspect stored nose (mouth remnants) is
    replaced whole by the real stroke as its own section;
    remnants transfer to the mouth they meet, front-hair
    claimed px clear (emptying it, named missing), and a
    re-apply reads present, never duplicated."""
    import inspect

    from amvcharsplit.noserecover import apply_nose_recovery
    from amvcharsplit.split import split_image, split_sheet

    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("nose", [(104, 119, 112, 122, DARK)]),
        ("front hair", [(98, 98, 99, 108, PINK)]),
    ]), STROKE)
    man_path = os.path.join(d, "manifest.json")
    man = json.load(open(man_path))
    man["composite_order"] = [l["name"] for l in man["layers"]]
    for layer in man["layers"]:
        layer["z"] = {"face": 130, "nose": 290, "mouth": 300,
                      "front hair": 150}.get(layer["name"], 200)
    json.dump(man, open(man_path, "w"))
    mouth_before = _alpha(d, "mouth")

    summary = apply_nose_recovery(d, src)
    assert summary["applied"] and not summary["problems"]
    assert [r["name"] for r in summary["created"]] == ["nose"]
    assert summary["created"][0]["parent"] == "face"
    assert summary["created"][0]["z"] == 290
    assert summary["created"][0]["bbox"] == [98, 98, 100, 116]
    assert summary["created_px"] == _alpha(d, "nose") == 32
    assert summary["replaced_sections"] == ["nose"]
    # suspect remnants (8x3=24, mouth claims none of them:
    # mouth x90..110 y118..124 overlaps x104..110 y119..122
    # = 18px) transfer only the unclaimed remainder
    assert summary["transferred_px"] == 6
    assert summary["overlap_skipped_px"] == 18
    assert _alpha(d, "mouth") == mouth_before + 6
    assert summary["moved_px"] == 10
    assert summary["removed_sections"] == ["front hair"]
    assert _alpha(d, "front hair") is None
    assert any("front-hair-missing" in x or
               "front hair-missing" in x
               for x in summary["defects"])
    man = json.load(open(man_path))
    assert [l["name"] for l in man["layers"]].count("nose") == 1
    assert man["composite_order"].count("nose") == 1
    assert "front hair" not in man["composite_order"]

    again = apply_nose_recovery(d, src)
    assert again["applied"] and again["created"] == []
    assert again["verdicts"]["nose"] == "present"
    assert _alpha(d, "nose") == 32

    # behind a flag, default off; sheet splits accept it and
    # aggregate the per-view record
    assert inspect.signature(split_image).parameters[
        "clean_nose_recover"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_nose_recover=True)
    except ValueError as e:
        raise AssertionError(f"clean_nose_recover refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_nose_recover"' in src_text
    assert 'manifest["nose_recovery"]' in src_text


def test_apply_creates_missing_and_withholds(tmp_path):
    """Missing nose with a stroke is created; ambiguous
    rivals and no-stroke withhold counted, invent nothing;
    a source that does not map refuses the whole apply."""
    from amvcharsplit.noserecover import apply_nose_recovery

    d, src = _fixture(str(tmp_path / "m"), _specs(), STROKE)
    s = apply_nose_recovery(d, src)
    assert s["applied"] and s["created_px"] == 32
    assert s["replaced_sections"] == []
    assert _alpha(d, "nose") == 32

    d2, src2 = _fixture(str(tmp_path / "a"), _specs(),
                        [(90, 98, 92, 112),
                         (108, 98, 110, 112)])
    s2 = apply_nose_recovery(d2, src2)
    assert s2["applied"] and s2["created"] == []
    assert s2["withheld"]["nose"]["reasons"] == ["ambiguous"]
    assert _alpha(d2, "nose") is None

    d3, src3 = _fixture(str(tmp_path / "n"), _specs(), [])
    s3 = apply_nose_recovery(d3, src3)
    assert s3["applied"] and s3["created"] == []
    assert s3["verdicts"]["nose"] == "no-stroke-found"

    before = open(os.path.join(d3, "manifest.json")).read()
    bad = os.path.join(str(tmp_path), "bad.png")
    Image.new("RGB", (50, 50), SKIN[:3]).save(bad)
    s4 = apply_nose_recovery(d3, bad)
    assert not s4["applied"] and s4["created"] == []
    assert open(os.path.join(d3, "manifest.json")).read() == before
