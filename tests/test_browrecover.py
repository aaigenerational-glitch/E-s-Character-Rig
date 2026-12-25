"""Queue item 3 step 2: brow-stroke recovery judge.

Fixtures replicate the stored patterns measured cycle 5311:
full-body brow-r a partial stroke segment beside hair, brow-l
ambiguous strand-tip rows, schoolgirl eyebrow-r covered by
bangs, stored eyebrow-l a bangs mass above the visible stroke.
A clean missing brow with one stroke must read recoverable --
the judge must not be always-refuse.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.browrecover import format_report, judge_brow_recovery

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


def _specs(brows=(), hair=()):
    specs = [
        ("face", [(60, 40, 140, 140, SKIN)]),
        ("iris-l (full circle)", [(75, 80, 90, 95, DARK)]),
        ("iris-r (full circle)", [(110, 80, 125, 95, DARK)]),
        ("eyelash-l", [(73, 76, 92, 82, DARK)]),
        ("eyelash-r", [(108, 76, 127, 82, DARK)]),
        ("mouth", [(92, 120, 108, 128, DARK)]),
    ]
    specs += list(brows) + list(hair)
    return specs


def test_missing_brow_single_stroke_recoverable(tmp_path):
    # brow zones: iris top 80, height 15 -> y 65..83
    d, src = _fixture(str(tmp_path), _specs(),
                      strokes=[(72, 68, 94, 71),
                                (106, 68, 128, 71)])
    report = judge_brow_recovery(d, src, str(tmp_path / "out"))
    brows = report["views"]["single"]["brows"]
    for side in "lr":
        assert brows[side]["verdict"] == "recoverable"
        assert os.path.exists(brows[side]["candidate_mask"])
    assert "recoverable" in format_report(report)


def test_covered_and_ambiguous_named_not_invented(tmp_path):
    hair = [("front hair", [(100, 40, 140, 83, PINK)])]
    d, src = _fixture(
        str(tmp_path), _specs(hair=hair),
        # left: two strand-tip rows; right: stroke under hair
        strokes=[(72, 66, 90, 68), (72, 72, 90, 74),
                 (106, 68, 128, 71)])
    report = judge_brow_recovery(d, src, str(tmp_path / "out"))
    brows = report["views"]["single"]["brows"]
    assert brows["l"]["verdict"] == "ambiguous"
    assert len(brows["l"]["candidates"]) == 2
    assert brows["r"]["verdict"] == "covered-by-hair"
    assert brows["r"]["hair_frac"] >= 0.4


def test_stored_brow_suspect_and_present(tmp_path):
    brows = [("eyebrow-l", [(72, 52, 94, 58, DARK)]),   # bangs mass
             ("eyebrow-r", [(106, 68, 128, 71, DARK)])]  # on stroke
    d, src = _fixture(str(tmp_path), _specs(brows=brows),
                      strokes=[(72, 68, 94, 71),
                                (106, 68, 128, 71)])
    report = judge_brow_recovery(d, src, str(tmp_path / "out"))
    got = report["views"]["single"]["brows"]
    assert got["l"]["verdict"] == "stored-brow-suspect"
    assert got["r"]["verdict"] == "present"


def test_source_size_mismatch_named(tmp_path):
    d, _src = _fixture(str(tmp_path), _specs(), strokes=[])
    bad = os.path.join(str(tmp_path), "bad.png")
    Image.new("RGB", (50, 50), SKIN[:3]).save(bad)
    report = judge_brow_recovery(d, bad, str(tmp_path / "out"))
    assert any("do not map" in p for p in report["problems"])
    assert report["views"] == {}


def test_apply_creates_recoverable_and_withholds_rest(tmp_path):
    """Queue item 3 step 3 (cycle 5312): a recoverable brow
    becomes its own eyebrow layer (source colours, parent
    face, canonical z, z-sorted composite order), while
    ambiguous / covered verdicts create nothing."""
    import inspect

    import numpy as np

    from amvcharsplit.browrecover import apply_brow_recovery
    from amvcharsplit.split import split_image, split_sheet

    # both brows recoverable
    d, src = _fixture(str(tmp_path / "a"), _specs(),
                      strokes=[(72, 68, 94, 71),
                                (106, 68, 128, 71)])
    man = json.load(open(os.path.join(d, "manifest.json")))
    for layer in man["layers"]:
        layer.setdefault("z", 130 if layer["name"] == "face"
                         else 200)
    man["composite_order"] = [l["name"] for l in man["layers"]]
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"))
    summary = apply_brow_recovery(d, src)
    assert summary["applied"] and not summary["problems"]
    created = {r["name"]: r for r in summary["created"]}
    assert set(created) == {"eyebrow-l", "eyebrow-r"}
    assert created["eyebrow-l"]["z"] == 270
    assert created["eyebrow-r"]["z"] == 280
    assert created["eyebrow-r"]["parent"] == "face"
    assert created["eyebrow-r"]["recovered"] == "recoverable"
    rgba = np.array(Image.open(
        os.path.join(d, created["eyebrow-r"]["file"])))
    claimed = rgba[:, :, 3] > 10
    assert int(claimed.sum()) == created["eyebrow-r"]["pixels"]
    assert tuple(rgba[claimed][0][:3]) == DARK[:3]
    man = json.load(open(os.path.join(d, "manifest.json")))
    names = [l["name"] for l in man["layers"]]
    assert names.count("eyebrow-r") == 1
    order = man["composite_order"]
    assert order.index("eyebrow-l") < order.index("eyebrow-r")
    # re-apply: stored brows are present/suspect, never
    # duplicated
    again = apply_brow_recovery(d, src)
    assert again["applied"] and again["created"] == []
    assert set(again["withheld"]) == {"eyebrow-l", "eyebrow-r"}

    # ambiguous + covered create nothing
    hair = [("front hair", [(100, 40, 140, 83, PINK)])]
    d2, src2 = _fixture(
        str(tmp_path / "b"), _specs(hair=hair),
        strokes=[(72, 66, 90, 68), (72, 72, 90, 74),
                 (106, 68, 128, 71)])
    summary = apply_brow_recovery(d2, src2)
    assert summary["applied"] and summary["created"] == []
    assert summary["withheld"]["eyebrow-l"]["reasons"] == \
        ["ambiguous"]
    assert summary["withheld"]["eyebrow-r"]["reasons"] == \
        ["covered-by-hair"]

    # behind a flag, default off; sheet splits accept it and
    # aggregate the per-view record
    assert inspect.signature(
        split_image).parameters["clean_brows"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_brows=True)
    except ValueError as e:
        raise AssertionError(f"clean_brows refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_brows"' in src_text
    assert 'manifest["brow_recovery"]' in src_text


def test_apply_refusal_creates_nothing(tmp_path):
    """A source that does not map to the canvas refuses the
    whole apply: no layer file, manifest untouched."""
    from amvcharsplit.browrecover import apply_brow_recovery

    d, _src = _fixture(str(tmp_path), _specs(),
                       strokes=[(72, 68, 94, 71)])
    before = open(os.path.join(d, "manifest.json")).read()
    bad = os.path.join(str(tmp_path), "bad.png")
    Image.new("RGB", (50, 50), SKIN[:3]).save(bad)
    summary = apply_brow_recovery(d, bad)
    assert not summary["applied"]
    assert summary["created"] == []
    assert any("do not map" in p for p in summary["problems"])
    assert open(os.path.join(d, "manifest.json")).read() == before
