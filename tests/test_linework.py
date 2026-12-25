"""Queue item 4 step 1: clean/redraw line-extraction judge.

Fixtures replicate the stored pattern measured cycle
5326: a dark-fill section (schoolgirl skirt, 77% lum<=70
but 1.9% blackhat line) must read dark-fill-not-line,
not line; a thin dark stroke on pale fill must read
line-present; a stroke crossing two sections is a
shared-boundary component; a blank section is
line-absent.  The judge must neither call dark fill
line art nor miss real strokes.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.linework import (format_report,
                                   judge_linework,
                                   kernel_for_height)

W, H = 200, 500
PALE = (240, 220, 205)
DARK_FILL = (35, 35, 55)
LINE = (20, 15, 15)


def _fixture(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    # source: pale face top, dark skirt bottom, thin
    # vertical stroke crossing face into front hair band,
    # thin horizontal stroke on the dark skirt
    src = Image.new("RGB", (W, H), (255, 255, 255))
    px = src.load()
    for y in range(0, 200):
        for x in range(40, 160):
            px[x, y] = PALE
    for y in range(300, 480):
        for x in range(40, 160):
            px[x, y] = DARK_FILL
    for y in range(20, 180):
        for x in (99, 100):
            px[x, y] = LINE
    for x in range(50, 150):
        for y in (389, 390):
            px[x, y] = (5, 5, 10)
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    specs = [
        # face claims left of the stroke, front hair the
        # band right of it: stroke px split across both
        ("face", (40, 0, 100, 200)),
        ("front hair", (100, 0, 160, 200)),
        ("skirt", (40, 300, 160, 480)),
        ("neck", (80, 210, 120, 250)),
    ]
    layers = []
    for i, (name, (x0, y0, x1, y1)) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ipx = img.load()
        for y in range(y0, y1):
            for x in range(x0, x1):
                ipx[x, y] = PALE + (255,)
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": src_path,
                   "canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def test_dark_fill_is_not_line_and_stroke_is(tmp_path):
    d = _fixture(str(tmp_path))
    report = judge_linework(d, str(tmp_path / "out"))
    assert report["problems"] == []
    assert report["kernel"] == 5
    sections = report["views"]["single"]["sections"]
    skirt = sections["skirt"]
    assert "dark-fill-not-line" in skirt["verdicts"]
    assert skirt["dark_share"] > 0.9
    assert skirt["line_share"] < 0.05
    face = sections["face"]
    assert "line-present" in face["verdicts"]
    assert face["line_px"] > 100
    assert sections["neck"]["verdicts"] == ["line-absent"]
    # the vertical stroke is claimed by face + front hair
    assert report["shared_boundary_count"] >= 1
    owners = report["shared_boundary_components"][0]["owners"]
    assert "face" in owners and "front hair" in owners
    assert os.path.exists(
        os.path.join(str(tmp_path / "out"), "line_mask.png"))
    assert "linework judge" in format_report(report)


def test_kernel_scale_and_missing_source(tmp_path):
    assert kernel_for_height(188) == 3
    assert kernel_for_height(501) == 5
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_linework(d, str(tmp_path / "out"))
    assert report["problems"]
    assert "source image missing" in report["problems"][0]
    assert report["views"] == {}
