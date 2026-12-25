"""Queue item 4 step 2: trapped-ball cel-region judge.

Fixtures replicate the stored patterns measured cycle
5327: two cel chambers joined by a 1px break in the
line (schoolgirl skirt pleats -- naive components leak
and merge, the trapped ball must keep them apart); a
region spanning two palette bands with no line between
(schoolgirl face, colour spread 48% -- colour-leak-
suspect); a feather strip thinner than the ball
(full-body front hair, 68% unseeded); a plain plate
with no line (back hair pieces 03-06 -- single-cel
plus undivided-plate, not enclosed cel).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.trappedball import (format_report,
                                      judge_trappedball,
                                      trapped_regions)

W, H = 200, 500
PINK = (240, 205, 205)
BLUE = (195, 215, 240)
RED = (215, 40, 40)
LINE = (20, 15, 15)


def _fixture(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src = Image.new("RGB", (W, H), (255, 255, 255))
    px = src.load()
    # skirt: pink left chamber, blue right chamber,
    # dark dividing line with a 1px break at y=390
    for y in range(300, 480):
        for x in range(40, 100):
            px[x, y] = PINK
        for x in range(100, 160):
            px[x, y] = BLUE
    for y in range(300, 480):
        if y == 390:
            continue
        for x in (99, 100):
            px[x, y] = LINE
    # face: pale top half, saturated bottom half, no line
    for y in range(0, 100):
        for x in range(40, 160):
            px[x, y] = PINK
    for y in range(100, 200):
        for x in range(40, 160):
            px[x, y] = RED
    # leg: plain pale plate, no line at all
    for y in range(210, 290):
        for x in range(40, 100):
            px[x, y] = PINK
    # front hair: 2px feather strip
    for y in range(210, 290):
        for x in (140, 141):
            px[x, y] = BLUE
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    specs = [("skirt", (40, 300, 160, 480)),
             ("face", (40, 0, 160, 200)),
             ("leg-l", (40, 210, 100, 290)),
             ("front hair", (140, 210, 142, 290))]
    layers = []
    for i, (name, (x0, y0, x1, y1)) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ipx = img.load()
        for y in range(y0, y1):
            for x in range(x0, x1):
                ipx[x, y] = PINK + (255,)
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": src_path,
                   "canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def test_ball_keeps_leaking_chambers_apart(tmp_path):
    import numpy as np
    from scipy import ndimage
    # unit shape: two chambers, 1px gap in the wall --
    # naive components merge, trapped ball separates
    free = np.ones((60, 120), bool)
    free[:, 59:61] = False
    free[30, 59:61] = True
    _, naive = ndimage.label(free, np.ones((3, 3), int))
    assert naive == 1
    labels, _ = trapped_regions(free)
    assert labels[30, 10] != labels[30, 110]
    assert labels[30, 10] > 0 and labels[30, 110] > 0


def test_judge_verdicts(tmp_path):
    d = _fixture(str(tmp_path))
    report = judge_trappedball(d, str(tmp_path / "out"))
    assert report["problems"] == []
    sections = report["views"]["single"]["sections"]
    skirt = sections["skirt"]
    assert "multi-cel" in skirt["verdicts"]
    assert skirt["major_regions"] == 2
    assert skirt["regions"][0]["colour_spread"] < 0.05
    face = sections["face"]
    assert "colour-leak-suspect" in face["verdicts"]
    assert face["regions"][0]["colour_spread"] > 0.25
    leg = sections["leg-l"]
    assert "single-cel" in leg["verdicts"]
    assert "undivided-plate" in leg["verdicts"]
    hair = sections["front hair"]
    assert "unseeded-heavy" in hair["verdicts"]
    assert hair["unseeded_px"] == hair["interior_px"]
    assert os.path.exists(os.path.join(
        str(tmp_path / "out"), "region_overlay.png"))
    assert "trapped-ball judge" in format_report(report)


def test_missing_source(tmp_path):
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_trappedball(d, str(tmp_path / "out"))
    assert report["problems"]
    assert "source image missing" in report["problems"][0]
    assert report["views"] == {}
