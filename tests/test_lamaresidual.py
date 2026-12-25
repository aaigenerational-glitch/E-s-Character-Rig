"""Queue item 4 step 5: AnimeLaMa ROI residual judge.

Fixtures replicate the stored patterns probed cycle
5341: a topwear region whose shine stripe sits far
from every palette band (full-body topwear far_share
8.9%, 108px -- flat fill erases the shine, ROI
candidate); a skirt chamber with only gradient noise
(schoolgirl max far_share 1.9% -- flat-cel
sufficient, no ROI); a face spanning two bands with
no line (colour-leak -- withheld whole, an inpainter
must not paint over foreign art).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.lamaresidual import (classify_region,
                                       format_report,
                                       judge_lama_residual,
                                       roi_for_bbox)

W, H = 200, 500


def _fixture(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src = Image.new("RGB", (W, H), (255, 255, 255))
    px = src.load()
    # topwear: flat pink + white shine stripe ~3% of px
    # (minor band excluded from palette, far from bands)
    for y in range(0, 180):
        for x in range(40, 160):
            px[x, y] = (215 + (x * 7 + y) % 9,
                        120 + (x + y) % 7, 140)
    for y in range(0, 180):
        for x in range(90, 92):
            px[x, y] = (252, 252, 250)
    for y in range(0, 180):  # seam line: two chambers
        for x in (100, 101):
            px[x, y] = (20, 15, 15)
    # skirt: gradient noise through one band only
    for y in range(300, 480):
        for x in range(40, 160):
            px[x, y] = (120 + (x * 5 + y) % 20,
                        150 + (x + y * 3) % 18,
                        215 + (x + y) % 22)
    for y in range(300, 480):
        for x in (100, 101):
            px[x, y] = (20, 15, 15)
    # face: pale top, saturated bottom, no line
    for y in range(190, 240):
        for x in range(40, 160):
            px[x, y] = (240, 205, 205)
    for y in range(240, 290):
        for x in range(40, 160):
            px[x, y] = (215, 40, 40)
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    specs = [("topwear", (40, 0, 160, 180)),
             ("skirt", (40, 300, 160, 480)),
             ("face", (40, 190, 160, 290))]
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


def test_shine_residual_candidate_and_withholds(tmp_path):
    d = _fixture(str(tmp_path))
    out_dir = str(tmp_path / "out")
    report = judge_lama_residual(d, out_dir)
    assert report["problems"] == []
    assert report["licence"]["vendored"] is False
    sections = report["views"]["single"]["sections"]
    topwear = sections["topwear"]
    assert topwear["verdict"] == "lama-roi-candidate"
    cand = [r for r in topwear["regions"]
            if r["verdict"] == "lama-roi-candidate"]
    assert cand and cand[0]["far_px"] >= 20
    roi = cand[0]["roi"]
    assert roi[0] % 8 == 0 and roi[1] % 8 == 0
    assert roi[0] <= 90 and roi[2] >= 92
    assert sections["skirt"]["verdict"] == \
        "flat-cel-sufficient"
    assert sections["face"]["verdict"] == \
        "withheld-colour-leak-suspect"
    assert report["candidate_rois"] == len(cand)
    assert os.path.exists(os.path.join(out_dir,
                                       "overlay.png"))
    assert "AnimeLaMa ROI residual" in format_report(report)


def test_classify_region_branches():
    base = {"px": 1000, "fill": "filled",
            "far_bbox": [0, 0, 10, 10]}
    assert classify_region({**base, "far_share": 0.01,
                            "far_px": 10}) == \
        "flat-cel-sufficient"
    assert classify_region({**base, "far_share": 0.05,
                            "far_px": 50}) == \
        "lama-roi-candidate"
    assert classify_region({**base, "far_share": 0.05,
                            "far_px": 5}) == \
        "withheld-residual-too-small"
    assert classify_region({**base, "far_share": 0.20,
                            "far_px": 200}) == \
        "withheld-far-from-band"
    # diffuse shadow gradient: density under 10%
    assert classify_region(
        {**base, "far_share": 0.05, "far_px": 50,
         "far_bbox": [0, 0, 100, 100]}) == \
        "withheld-diffuse-residual"
    # smooth gradient withheld only for mean shift
    assert classify_region(
        {"px": 1000, "far_share": 0.05, "far_px": 50,
         "far_bbox": [0, 0, 10, 10],
         "fill": "withheld-gradient-or-foreign"}) == \
        "lama-roi-candidate"
    assert classify_region(
        {"px": 1000, "far_share": 0.30, "far_px": 300,
         "fill": "withheld-gradient-or-foreign"}) == \
        "withheld-far-from-band"


def test_roi_padding_and_clip():
    roi = roi_for_bbox([40, 40, 140, 240], 200, 500)
    assert roi[0] <= 40 - 16 and roi[2] >= 140 + 16
    assert (roi[2] - roi[0]) % 8 == 0 or roi[2] == 200
    edge = roi_for_bbox([0, 0, 200, 500], 200, 500)
    assert edge == [0, 0, 200, 500]


def test_missing_source(tmp_path):
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_lama_residual(d, str(tmp_path / "out"))
    assert report["problems"]
