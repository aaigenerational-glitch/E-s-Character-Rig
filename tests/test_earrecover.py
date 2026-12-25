"""Queue item 3: ear recovery judge/apply.

Fixtures replicate the stored pattern measured cycle
5379: John's right ear is visible warm skin lateral of
the iris, claimed and repainted by hair sections, while
the stored ears-l sits medial on the cheek; the
schoolgirl baseline's only lateral skin is a cheek edge
medial to the iris outer edge and the full-body ears
are hair-covered -- neither may invent an ear.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.earrecover import (format_report,
                                     judge_ear_recovery)

W, H = 200, 300
SKIN = (240, 211, 195, 255)
DARK = (60, 40, 40, 255)
GREEN = (60, 160, 60, 255)
GOLD = (190, 160, 40, 255)
BLUSH = (245, 150, 170, 255)


def _fixture(root, specs, paint, size=(W, H)):
    """paint: source blobs (x0,y0,x1,y1,rgb) over a green
    hair-coloured source; face area painted skin."""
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
    src = Image.new("RGB", size, GREEN[:3])
    if size == (W, H):
        px = src.load()
        for x0, y0, x1, y1, rgba in [(60, 40, 126, 170, SKIN)] \
                + list(paint):
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba[:3]
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    return d, src_path


def _specs(extra=()):
    # iris boxes 75..90 / 110..125 x 80..95 (iw=ih=15);
    # ear zones x 55..77 (l) and 122..144 (r), y 77..108
    specs = [
        ("face", [(60, 40, 126, 170, SKIN)]),
        ("iris-l (full circle)", [(75, 80, 90, 95, DARK)]),
        ("iris-r (full circle)", [(110, 80, 125, 95, DARK)]),
        ("eyelash-l", [(73, 76, 92, 82, DARK)]),
        ("eyelash-r", [(108, 76, 127, 82, DARK)]),
        ("mouth", [(90, 118, 110, 124, DARK)]),
    ]
    return specs + list(extra)


# visible right ear: warm skin x128..134 y84..96,
# partly claimed/repainted by hair base x128..131
EAR_R = [(128, 84, 134, 96, SKIN)]


def _ears(report):
    return report["views"]["single"]["ears"]


def test_recoverable_ear_and_suspect_medial_stored(tmp_path):
    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("ears-l", [(80, 100, 88, 110, SKIN)]),
        ("hair base", [(128, 84, 131, 96, GOLD)]),
    ]), EAR_R)
    report = judge_ear_recovery(d, src, str(tmp_path / "out"))
    ears = _ears(report)
    assert ears["r"]["verdict"] == "recoverable"
    assert ears["r"]["candidate_bbox"] == [128, 84, 134, 96]
    assert ears["r"]["candidate_px"] == 72
    assert ears["r"]["claimed_by"] == {"hair base": 36}
    assert ears["l"]["verdict"] == "present-suspect-medial"
    assert "present-suspect-medial" in format_report(report)


def test_present_lateral_and_cheek_edge_not_ear(tmp_path):
    # stored ears-r lateral reads present; the left
    # skin blob is face-claimed cheek, not an ear
    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("ears-r", [(128, 84, 134, 96, SKIN)]),
    ]), EAR_R + [(72, 84, 78, 96, SKIN)])
    ears = _ears(judge_ear_recovery(
        d, src, str(tmp_path / "out")))
    assert ears["r"]["verdict"] == "present"
    # cheek component x72..78: face claims x>=60 all of
    # it, so nothing lateral survives on the left
    assert ears["l"]["verdict"] == "no-ear-found"


def test_blush_and_rival_and_no_ear(tmp_path):
    # blush-pink lateral blob is not warm skin
    d, src = _fixture(str(tmp_path / "b"), _specs(),
                      [(128, 84, 134, 96, BLUSH)])
    ears = _ears(judge_ear_recovery(
        d, src, str(tmp_path / "outb")))
    assert ears["r"]["verdict"] == "no-ear-found"
    # two rival skin blobs lateral: ambiguous, none chosen
    d, src = _fixture(str(tmp_path / "a"), _specs(),
                      [(128, 80, 133, 90, SKIN),
                       (136, 92, 141, 102, SKIN)])
    ears = _ears(judge_ear_recovery(
        d, src, str(tmp_path / "outa")))
    assert ears["r"]["verdict"] == "ambiguous"
    # hair-covered: no skin lateral at all
    d, src = _fixture(str(tmp_path / "n"), _specs(), [])
    ears = _ears(judge_ear_recovery(
        d, src, str(tmp_path / "outn")))
    assert ears["l"]["verdict"] == "no-ear-found"
    assert ears["r"]["verdict"] == "no-ear-found"


def _alpha(d, name):
    man = json.load(open(os.path.join(d, "manifest.json")))
    for layer in man["layers"]:
        if layer["name"] == name:
            img = Image.open(os.path.join(d, layer["file"]))
            return sum(1 for a in img.convert("RGBA")
                       .getchannel("A").getdata() if a > 10)
    return None


def test_apply_creates_ear_clears_hair_claimant(tmp_path):
    import inspect

    from amvcharsplit.earrecover import apply_ear_recovery
    from amvcharsplit.split import split_image, split_sheet

    d, src = _fixture(str(tmp_path), _specs(extra=[
        ("ears-l", [(80, 100, 88, 110, SKIN)]),
        ("hair base", [(128, 84, 131, 96, GOLD),
                       (140, 40, 160, 120, GOLD)]),
    ]), EAR_R)
    man_path = os.path.join(d, "manifest.json")
    man = json.load(open(man_path))
    man["composite_order"] = [l["name"] for l in man["layers"]]
    for layer in man["layers"]:
        layer["z"] = {"face": 130, "ears-l": 110,
                      "hair base": 140}.get(layer["name"], 200)
    json.dump(man, open(man_path, "w"))
    hair_before = _alpha(d, "hair base")

    summary = apply_ear_recovery(d, src)
    assert summary["applied"] and not summary["problems"]
    assert [r["name"] for r in summary["created"]] == ["ears-r"]
    assert summary["created"][0]["parent"] == "face"
    assert summary["created"][0]["z"] == 110
    assert summary["created"][0]["bbox"] == [128, 84, 134, 96]
    assert summary["created_px"] == _alpha(d, "ears-r") == 72
    assert summary["moved_px"] == 36
    assert _alpha(d, "hair base") == hair_before - 36
    assert summary["verdicts"]["ears-l"] == \
        "present-suspect-medial"
    assert any("suspect" in x for x in summary["defects"])
    man = json.load(open(man_path))
    assert [l["name"] for l in man["layers"]].count("ears-r") == 1
    assert man["composite_order"].count("ears-r") == 1
    assert man["composite_order"].index("ears-r") < \
        man["composite_order"].index("face")

    again = apply_ear_recovery(d, src)
    assert again["applied"] and again["created"] == []
    assert again["verdicts"]["ears-r"] == "present"
    assert _alpha(d, "ears-r") == 72

    assert inspect.signature(split_image).parameters[
        "clean_ear_recover"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_ear_recover=True)
    except ValueError as e:
        raise AssertionError(f"clean_ear_recover refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_ear_recover"' in src_text
    assert 'manifest["ear_recovery"]' in src_text


def test_apply_withholds_and_refuses_bad_source(tmp_path):
    from amvcharsplit.earrecover import apply_ear_recovery

    d, src = _fixture(str(tmp_path / "a"), _specs(),
                      [(128, 80, 133, 90, SKIN),
                       (136, 92, 141, 102, SKIN)])
    s = apply_ear_recovery(d, src)
    assert s["applied"] and s["created"] == []
    assert s["withheld"]["ears-r"]["reasons"] == ["ambiguous"]
    assert _alpha(d, "ears-r") is None

    before = open(os.path.join(d, "manifest.json")).read()
    bad = os.path.join(str(tmp_path), "bad.png")
    Image.new("RGB", (50, 50), SKIN[:3]).save(bad)
    s2 = apply_ear_recovery(d, bad)
    assert not s2["applied"] and s2["created"] == []
    assert open(os.path.join(d, "manifest.json")).read() == before
