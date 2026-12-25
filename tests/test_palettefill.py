"""Queue item 4 step 3: palette-band flat fill.

Fixtures replicate the stored patterns probed cycle
5328: skirt pleat chambers carrying hundreds of
unique colours of gradient noise through one shade
band (schoolgirl skirt 359-485 unique/chamber -- fill
must flatten to the band, line px untouched); a face
region spanning two palette bands with no line
(schoolgirl face colour-leak-suspect -- withheld
whole); an iris gradient (detail-bearing feature
section -- withheld, eye gradient not flattened).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.palettefill import (format_report,
                                      judge_palette_fill)

W, H = 200, 500
LINE = (20, 15, 15)


def _fixture(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src = Image.new("RGB", (W, H), (255, 255, 255))
    px = src.load()
    # skirt: pink chamber with gradient noise, blue
    # chamber, dark dividing line with a 1px break
    for y in range(300, 480):
        for x in range(40, 100):
            px[x, y] = (215 + (x * 7 + y) % 25,
                        120 + (x + y * 3) % 18, 140)
        for x in range(100, 160):
            px[x, y] = (120, 150 + (x * 5 + y) % 20,
                        215 + (x + y) % 22)
    for y in range(300, 480):
        if y == 390:
            continue
        for x in (99, 100):
            px[x, y] = LINE
    # face: pale top, saturated bottom, no line
    for y in range(0, 100):
        for x in range(40, 160):
            px[x, y] = (240, 205, 205)
    for y in range(100, 200):
        for x in range(40, 160):
            px[x, y] = (215, 40, 40)
    # iris: saturated gradient block
    for y in range(210, 250):
        for x in range(40, 80):
            px[x, y] = (60 + (x - 40) * 4, 80, 200)
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    specs = [("skirt", (40, 300, 160, 480)),
             ("face", (40, 0, 160, 200)),
             ("iris-l (full circle)", (40, 210, 80, 250))]
    layers = []
    for i, (name, (x0, y0, x1, y1)) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ipx = img.load()
        for y in range(y0, y1):
            for x in range(x0, x1):
                ipx[x, y] = px[x, y] + (255,)
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": src_path,
                   "canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def test_fill_flattens_chambers_and_withholds(tmp_path):
    import numpy as np
    d = _fixture(str(tmp_path))
    out_dir = str(tmp_path / "out")
    report = judge_palette_fill(d, out_dir)
    assert report["problems"] == []
    sections = report["views"]["single"]["sections"]
    skirt = sections["skirt"]
    assert skirt["fill"] == "filled"
    assert skirt["repainted_px"] > 10000
    for region in skirt["regions"]:
        assert region["fill"] == "filled"
        assert region["unique_before"] > 50
        assert region["unique_after"] <= len(region["bands"])
    face = sections["face"]
    assert face["fill"] == "withheld-colour-leak-suspect"
    assert face["repainted_px"] == 0
    iris = sections["iris-l (full circle)"]
    assert iris["fill"] == "withheld-feature-section"
    # filled plate: alpha identical, line px identical,
    # chamber interior flattened
    stored = np.array(Image.open(os.path.join(
        d, "layers/L000.png")).convert("RGBA"))
    filled = np.array(Image.open(os.path.join(
        out_dir, skirt["filled_file"])).convert("RGBA"))
    assert (filled[:, :, 3] == stored[:, :, 3]).all()
    assert (filled[320, 99] == stored[320, 99]).all()
    chamber = filled[310:470, 45:95, :3].reshape(-1, 3)
    assert len(np.unique(chamber, axis=0)) <= 5
    assert "palette-band flat fill" in format_report(report)


def test_missing_source(tmp_path):
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_palette_fill(d, str(tmp_path / "out"))
    assert report["problems"]
    assert "source image missing" in report["problems"][0]
    assert report["views"] == {}


def test_apply_flattens_in_place_and_withholds(tmp_path):
    """Cycle 5329 wiring: apply copies filled plates
    over the written layers; withheld face/iris plates
    stay byte-identical, alpha never changes, and the
    flag is default-off + sheet-accepted."""
    import hashlib
    import inspect

    import numpy as np

    from amvcharsplit.palettefill import apply_palette_fill
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path))

    def digest(fname):
        with open(os.path.join(d, fname), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    before = {f: digest(f) for f in
              ("layers/L000.png", "layers/L001.png",
               "layers/L002.png")}
    alpha_before = np.array(Image.open(os.path.join(
        d, "layers/L000.png")).convert("RGBA"))[:, :, 3]
    summary = apply_palette_fill(d)
    assert summary["applied"] and not summary["problems"]
    assert summary["filled_sections"]["skirt"] > 10000
    assert summary["repainted_px"] == \
        summary["filled_sections"]["skirt"]
    assert summary["withheld"]["face"]["reasons"] == \
        ["withheld-colour-leak-suspect"]
    assert summary["withheld"][
        "iris-l (full circle)"]["reasons"] == \
        ["withheld-feature-section"]
    assert digest("layers/L000.png") != before["layers/L000.png"]
    assert digest("layers/L001.png") == before["layers/L001.png"]
    assert digest("layers/L002.png") == before["layers/L002.png"]
    after = np.array(Image.open(os.path.join(
        d, "layers/L000.png")).convert("RGBA"))
    assert (after[:, :, 3] == alpha_before).all()
    chamber = after[310:470, 45:95, :3].reshape(-1, 3)
    assert len(np.unique(chamber, axis=0)) <= 5
    # re-apply is stable: already-flat regions repaint
    # to the same bands, withheld stay withheld
    again = apply_palette_fill(d)
    assert again["applied"]
    assert digest("layers/L001.png") == before["layers/L001.png"]

    assert inspect.signature(split_image).parameters[
        "clean_palette_fill"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_palette_fill=True)
    except ValueError as e:
        raise AssertionError(f"clean_palette_fill refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_palette_fill"' in src_text
    assert 'manifest["palette_fill"]' in src_text


def test_apply_judge_problem_applies_nothing(tmp_path):
    from amvcharsplit.palettefill import apply_palette_fill

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_palette_fill(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["repainted_px"] == 0
