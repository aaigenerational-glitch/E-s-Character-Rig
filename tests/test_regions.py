"""Tests for line-art closed-region extraction (amvcharsplit/regions.py).

The art is drawn with PIL: black outlines on white, fully
deterministic, no model needed. Run: python tests/test_regions.py
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit import regions  # noqa: E402

LINE = (0, 0, 0)
WHITE = (255, 255, 255)
PINK = (240, 150, 180)


def _gray_canvas(w, h):
    return Image.new("L", (w, h), 255)


def _line_from_draw(img):
    """Boolean line mask from a drawn L image (black == line)."""
    return np.asarray(img) < 128


def test_two_adjacent_rectangles_are_two_zones():
    img = _gray_canvas(100, 60)
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, 49, 49], outline=0, width=2)
    d.rectangle([50, 10, 89, 49], outline=0, width=2)
    labels, regs = regions.extract_regions(_line_from_draw(img))
    assert len(regs) == 2, regs
    # interiors are ~36x36 each; growth into the stroke adds the
    # inner half of the 2px wall, so each zone is well over 1296px
    # and well under the full 40x40 cell.
    for r in regs:
        assert 1200 < r["pixels"] < 1600, r


def test_gap_closes_only_within_max_gap():
    # Square outline with a 2px break in the top edge.
    def art():
        img = _gray_canvas(60, 60)
        d = ImageDraw.Draw(img)
        d.line([(10, 10), (28, 10)], fill=0, width=2)
        d.line([(31, 10), (49, 10)], fill=0, width=2)
        d.line([(10, 10), (10, 49)], fill=0, width=2)
        d.line([(49, 10), (49, 49)], fill=0, width=2)
        d.line([(10, 49), (49, 49)], fill=0, width=2)
        return img

    line = _line_from_draw(art())
    _, regs_closed = regions.extract_regions(line, max_gap=3)
    assert len(regs_closed) == 1, regs_closed
    _, regs_open = regions.extract_regions(line, max_gap=0)
    assert len(regs_open) == 0, regs_open


def test_nested_circles_are_two_zones():
    img = _gray_canvas(100, 100)
    d = ImageDraw.Draw(img)
    d.ellipse([20, 20, 79, 79], outline=0, width=2)
    d.ellipse([38, 38, 61, 61], outline=0, width=2)
    labels, regs = regions.extract_regions(_line_from_draw(img))
    assert len(regs) == 2, regs
    inner = min(regs, key=lambda r: r["pixels"])
    outer = max(regs, key=lambda r: r["pixels"])
    # inner disc ~pi*11^2, annulus ~pi*(29^2-13^2); order must hold
    assert inner["pixels"] < outer["pixels"], regs
    assert inner["bbox"][2] < 30 and inner["bbox"][3] < 30, inner


def test_thin_lock_two_tones_is_one_zone():
    # The motivating case (cycle 20): a thin diagonal lock whose
    # interior is half pink hair, half white highlight. Per-pixel
    # colour assignment splits it; line-art regions must not.
    img = Image.new("RGB", (120, 120), WHITE)
    d = ImageDraw.Draw(img)
    # rotated rectangle: long axis from (20,100) to (100,20)
    cx, cy = 60, 60
    ux, uy = 0.7071, -0.7071  # along the lock
    vx, vy = 0.7071, 0.7071   # across the lock (width 12)
    half_l, half_w = 45, 6

    def pt(a, b):
        return (cx + a * ux + b * vx, cy + a * uy + b * vy)

    corners = [pt(-half_l, -half_w), pt(half_l, -half_w),
               pt(half_l, half_w), pt(-half_l, half_w)]
    # Fill the lock with a SOFT pink -> white gradient across its
    # width (a highlight, as in real cel shading): hard two-tone
    # fills would put a high-contrast seam in the line mask and
    # split the zone, which is a property of the test art, not of
    # the extractor -- real highlights are gradients.
    steps = 24
    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        col = tuple(int(PINK[c] + (WHITE[c] - PINK[c]) * (t0 + t1) / 2)
                    for c in range(3))
        b0 = -half_w + 2 * half_w * t0
        b1 = -half_w + 2 * half_w * t1
        d.polygon([pt(-half_l, b0), pt(half_l, b0),
                   pt(half_l, b1), pt(-half_l, b1)], fill=col)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        d.line([a, b], fill=LINE, width=2)
    gray = np.asarray(img.convert("L"))
    line = regions.line_mask_from_gray(gray)
    labels, regs = regions.extract_regions(line)
    assert len(regs) == 1, regs
    zone = labels == regs[0]["id"]
    # both tones survive inside the single zone
    rgb = np.asarray(img)
    pinkish = zone & (rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 200)
    whitish = zone & (rgb[:, :, 0] > 240) & (rgb[:, :, 1] > 240)
    assert pinkish.sum() > 100, int(pinkish.sum())
    assert whitish.sum() > 50, int(whitish.sum())
    # the zone is the whole lock interior, not one tone's half
    assert regs[0]["pixels"] > 800, regs[0]


def test_tiny_region_dropped_below_min_px():
    img = _gray_canvas(40, 40)
    d = ImageDraw.Draw(img)
    d.rectangle([15, 15, 19, 19], outline=0, width=1)
    line = _line_from_draw(img)
    _, regs = regions.extract_regions(line, min_px=12)
    assert len(regs) == 0, regs
    _, regs_kept = regions.extract_regions(line, min_px=1)
    assert len(regs_kept) == 1, regs_kept


def test_open_u_shape_is_no_zone():
    img = _gray_canvas(60, 60)
    d = ImageDraw.Draw(img)
    d.line([(10, 10), (10, 49), (49, 49), (49, 10)], fill=0, width=2)
    _, regs = regions.extract_regions(_line_from_draw(img))
    assert len(regs) == 0, regs


def test_diagonal_line_seals():
    # A diagonal barrier must seal under the 4-connected flood /
    # 8-connected barrier pairing: the region below the diagonal is
    # one zone, the region above leaks to the border and is none.
    img = _gray_canvas(60, 60)
    d = ImageDraw.Draw(img)
    d.line([(0, 59), (59, 0)], fill=0, width=2)
    d.line([(0, 59), (59, 59), (59, 0)], fill=0, width=2)
    # the triangle (0,59)-(59,59)-(59,0) is enclosed by the diagonal
    # plus the right/bottom edges; the other triangle is open.
    _, regs = regions.extract_regions(_line_from_draw(img))
    assert len(regs) == 1, regs
    # triangle area ~59*59/2, minus the stroke
    assert 1200 < regs[0]["pixels"] < 1800, regs[0]


def test_growth_stays_inside_figure():
    img = _gray_canvas(80, 80)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 59, 59], outline=0, width=3)
    line = _line_from_draw(img)
    _, plain = regions.extract_regions(line, grow_into_stroke=False)
    _, grown = regions.extract_regions(line, grow_into_stroke=True)
    assert len(plain) == len(grown) == 1
    # growth adds the inner half of the stroke...
    assert grown[0]["pixels"] > plain[0]["pixels"], (plain, grown)
    # ...but never past the stroke's middle: the zone bbox stays
    # inside the outer edge of the 3px wall (x 20..59).
    x, y, w, h = grown[0]["bbox"]
    assert x >= 20 and y >= 20 and x + w - 1 <= 59 \
        and y + h - 1 <= 59, grown[0]


def test_line_mask_from_gray_finds_outline():
    img = _gray_canvas(50, 50)
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, 39, 39], outline=0, width=2)
    gray = np.asarray(img)
    line = regions.line_mask_from_gray(gray)
    assert line[10, 25] and line[39, 25]
    assert not line[25, 25]
    labels, regs = regions.extract_regions_from_gray(gray)
    assert len(regs) == 1, regs


def test_region_mean_colour():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[2:5, 2:5] = 1
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[2:5, 2:5] = (240, 150, 180)
    means = regions.region_mean_colour(labels, rgb)
    assert means[1] == (240.0, 150.0, 180.0), means


# --- zone labelling (cycle 22) ---------------------------------------
# Lab values are OpenCV Lab (L 0-255, a/b offset by 128), the space
# split._lab produces. Protos are kept > 42 apart so the nearest-
# family decision is unambiguous; the real sheet's ladder is
# tighter, which is exactly why zones are labelled once, not
# per-pixel.

_HAIR = np.array([200.0, 160.0, 140.0], dtype=np.float32)
_TOPWEAR = np.array([240.0, 128.0, 128.0], dtype=np.float32)
_SKIN = np.array([80.0, 150.0, 140.0], dtype=np.float32)
_GREEN = np.array([150.0, 60.0, 180.0], dtype=np.float32)


def _lab_groups():
    return [
        {"label": "hair", "proto": _HAIR, "members": frozenset({"hair"})},
        {"label": "topwear", "proto": _TOPWEAR,
         "members": frozenset({"topwear"})},
        {"label": "skin", "proto": _SKIN, "members": frozenset({"skin"})},
    ]


def _lab_canvas(zones):
    """zones: list of (mask, lab_colour) -> (labels, lab) arrays."""
    h = w = 40
    labels = np.zeros((h, w), dtype=np.int32)
    lab = np.zeros((h, w, 3), dtype=np.float32)
    for zid, (mask, colour) in enumerate(zones, start=1):
        labels[mask] = zid
        lab[mask] = colour
    return labels, lab


def test_label_regions_labels_clean_zones():
    m1 = np.zeros((40, 40), dtype=bool)
    m1[2:20, 2:20] = True
    m2 = np.zeros((40, 40), dtype=bool)
    m2[2:20, 22:38] = True
    labels, lab = _lab_canvas([(m1, _HAIR), (m2, _TOPWEAR)])
    out = regions.label_regions(labels, lab, _lab_groups())
    assert out[1]["family"] == "hair" and out[1]["share"] == 1.0, out[1]
    assert out[2]["family"] == "topwear" and out[2]["share"] == 1.0, out[2]
    assert out[1]["runner_up"] == ("skin", 0.0) or out[1]["runner_up"][1] == 0.0


def test_label_regions_thin_lock_with_highlight():
    # The Gate 1 thin-lock case: one closed zone, 70% pink hair +
    # 30% white highlight. Per-pixel assignment would call 30% of
    # it topwear; the zone is labelled ONCE, hair, by dominant share.
    m = np.zeros((40, 40), dtype=bool)
    m[2:32, 2:22] = True
    hi = np.zeros((40, 40), dtype=bool)
    hi[2:11, 2:22] = True  # 9/30 rows = 30% highlight
    labels = np.where(m, 1, 0).astype(np.int32)
    lab = np.zeros((40, 40, 3), dtype=np.float32)
    lab[m] = _HAIR
    lab[hi] = _TOPWEAR
    out = regions.label_regions(labels, lab, _lab_groups())
    assert out[1]["family"] == "hair", out[1]
    assert abs(out[1]["share"] - 0.70) < 0.01, out[1]
    assert out[1]["runner_up"] == ("topwear", 0.30), out[1]
    assert abs(out[1]["margin"] - 0.40) < 0.01, out[1]


def test_label_regions_leaves_ambiguous_zone_unlabelled():
    # 45% hair / 45% topwear / 10% unmatched: top share 0.45 is
    # below the 0.50 "not X at all" line, so the zone stays
    # unlabelled for a later model vote -- never forced.
    m = np.zeros((40, 40), dtype=bool)
    m[2:32, 2:22] = True
    lab = np.zeros((40, 40, 3), dtype=np.float32)
    lab[m] = _HAIR
    lab[2:16, 2:22] = _TOPWEAR          # ~46.7% topwear rows
    lab[29:32, 2:22] = _GREEN           # 10% unmatched
    labels = np.where(m, 1, 0).astype(np.int32)
    out = regions.label_regions(labels, lab, _lab_groups())
    assert out[1]["family"] is None, out[1]
    assert out[1]["share"] < 0.50, out[1]
    assert out[1]["runner_up"] is not None


def test_label_regions_unmatched_zone_unlabelled():
    m = np.zeros((40, 40), dtype=bool)
    m[2:20, 2:20] = True
    labels, lab = _lab_canvas([(m, _GREEN)])
    out = regions.label_regions(labels, lab, _lab_groups())
    assert out[1]["family"] is None and out[1]["share"] == 0.0, out[1]


def test_label_regions_empty_groups_unlabels_everything():
    m = np.zeros((40, 40), dtype=bool)
    m[2:20, 2:20] = True
    labels, lab = _lab_canvas([(m, _HAIR)])
    out = regions.label_regions(labels, lab, [])
    assert out[1]["family"] is None and out[1]["share"] == 0.0, out[1]


def test_region_modal_colour_is_dominant_cluster_not_mean():
    # 70% pink + 30% white: the mean sits between the families and
    # belongs to neither; the modal median is the pink base colour.
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[1:9, 1:9] = 1
    lab = np.zeros((10, 10, 3), dtype=np.float64)
    lab[1:9, 1:9] = _HAIR
    lab[1:4, 1:9] = _TOPWEAR  # 3/8 rows = 37.5% white
    mod = regions.region_modal_colour(labels, lab)
    assert abs(mod[1][0] - 200.0) < 5 and abs(mod[1][1] - 160.0) < 5, mod
    mean = lab[1:9, 1:9].mean(axis=(0, 1))
    assert abs(mean[0] - 200.0) > 10, mean  # the mean is NOT the colour


def test_label_regions_end_to_end_from_extract():
    # Drawn art: pink rect + white rect, black outlines. Extract
    # zones, convert the RGB canvas to Lab the way split._lab does,
    # label with protos taken from the same conversion -- the two
    # zones come back hair / topwear.
    import cv2
    img = Image.new("RGB", (100, 60), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, 44, 49], outline=(0, 0, 0), width=2,
                fill=(240, 150, 180))
    d.rectangle([55, 10, 89, 49], outline=(0, 0, 0), width=2,
                fill=(255, 255, 255))
    gray = np.asarray(img.convert("L"))
    line = regions.line_mask_from_gray(gray)
    labels, regs = regions.extract_regions(line)
    assert len(regs) == 2, regs
    lab = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2Lab).astype(np.float32)
    pink = cv2.cvtColor(np.array([[[240, 150, 180]]], dtype=np.uint8),
                        cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    white = cv2.cvtColor(np.array([[[255, 255, 255]]], dtype=np.uint8),
                         cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    groups = [
        {"label": "hair", "proto": pink, "members": frozenset({"hair"})},
        {"label": "topwear", "proto": white,
         "members": frozenset({"topwear"})},
    ]
    out = regions.label_regions(labels, lab, groups)
    fams = sorted(v["family"] for v in out.values())
    assert fams == ["hair", "topwear"], out
    # both zones are solid fills: the top share is high even though
    # growth into the stroke pulls in unmatched black line pixels.
    assert all(v["share"] >= 0.80 for v in out.values()), out


# --- gradient (Canny) line definition (cycle 23) ----------------------
# Measured on sheet3's real views: the dark definition finds ZERO
# zones >= 200px at any max_gap, because the part boundaries are
# soft shading ramps with no dark stroke (the arm edge: grey 242 ->
# 186 over ~20px, zero line pixels at y=450-650). The fixture below
# reproduces that failure mode with a blurred 1px outline: the soft
# band bottoms at grey ~215, so the dark test sees flat fill, while
# Canny fires on the gradient and the interior encloses.

def _soft_outline_rect(blur_radius=3):
    img = Image.new("L", (200, 140), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([60, 30, 140, 110], outline=0, width=1)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(blur_radius)))


def test_canny_finds_soft_outline_dark_method_misses():
    gray = _soft_outline_rect()
    assert int(gray.min()) > 105, int(gray.min())  # no dark stroke
    assert int(regions.line_mask_from_gray(gray).sum()) == 0
    _, regs_dark = regions.extract_regions_from_gray(gray)
    assert len(regs_dark) == 0, regs_dark
    assert int(regions.line_mask_canny(gray).sum()) > 100
    _, regs = regions.extract_regions_from_gray(
        gray, line_method="canny", max_gap=6)
    assert len(regs) == 1, regs
    # the zone is the rectangle interior, not one tone's half
    assert regs[0]["pixels"] > 4000, regs[0]
    x, y, w, h = regs[0]["bbox"]
    assert 60 <= x <= 66 and 30 <= y <= 36, regs[0]
    assert 70 <= w <= 76 and 70 <= h <= 76, regs[0]


def test_canny_thin_lock_gradient_is_one_zone():
    # Same art as test_thin_lock_two_tones_is_one_zone, through the
    # Canny path: the interior pink->white gradient must not split
    # the lock (its per-step slope is below the Canny thresholds
    # after the blur; only the hard outline fires).
    img = Image.new("RGB", (120, 120), WHITE)
    d = ImageDraw.Draw(img)
    cx, cy = 60, 60
    ux, uy = 0.7071, -0.7071
    vx, vy = 0.7071, 0.7071
    half_l, half_w = 45, 6

    def pt(a, b):
        return (cx + a * ux + b * vx, cy + a * uy + b * vy)

    corners = [pt(-half_l, -half_w), pt(half_l, -half_w),
               pt(half_l, half_w), pt(-half_l, half_w)]
    steps = 24
    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        col = tuple(int(PINK[c] + (WHITE[c] - PINK[c]) * (t0 + t1) / 2)
                    for c in range(3))
        b0 = -half_w + 2 * half_w * t0
        b1 = -half_w + 2 * half_w * t1
        d.polygon([pt(-half_l, b0), pt(half_l, b0),
                   pt(half_l, b1), pt(-half_l, b1)], fill=col)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        d.line([a, b], fill=LINE, width=2)
    gray = np.asarray(img.convert("L"))
    _, regs = regions.extract_regions_from_gray(
        gray, line_method="canny", max_gap=2)
    assert len(regs) == 1, regs
    assert regs[0]["pixels"] > 500, regs[0]


def test_canny_nested_circles_are_two_zones():
    img = _gray_canvas(100, 100)
    d = ImageDraw.Draw(img)
    d.ellipse([20, 20, 79, 79], outline=0, width=2)
    d.ellipse([38, 38, 61, 61], outline=0, width=2)
    gray = np.asarray(img)
    _, regs = regions.extract_regions_from_gray(
        gray, line_method="canny", max_gap=2)
    assert len(regs) == 2, regs
    inner = min(regs, key=lambda r: r["pixels"])
    outer = max(regs, key=lambda r: r["pixels"])
    assert inner["pixels"] < outer["pixels"], regs
    assert inner["bbox"][2] < 30 and inner["bbox"][3] < 30, inner


def test_from_gray_line_method_rejects_unknown():
    gray = np.asarray(_gray_canvas(20, 20))
    try:
        regions.extract_regions_from_gray(gray, line_method="sobel")
    except ValueError:
        return
    raise AssertionError("unknown line_method did not raise")


def test_from_gray_default_is_dark():
    # The default stays the splitter's dark definition: on the soft
    # fixture it finds nothing, exactly as line_mask_from_gray does.
    gray = _soft_outline_rect()
    _, regs = regions.extract_regions_from_gray(gray)
    assert len(regs) == 0, regs


def _arm_region(rid, x, y, w, h, pixels=1000):
    return {"id": rid, "pixels": pixels, "bbox": (x, y, w, h)}


def test_find_arm_zones_selects_tall_below_shoulder_strips():
    # Figure 200 wide x 400 tall, shoulder at y=110.
    regs = [
        _arm_region(1, 20, 120, 25, 180),   # left arm strip
        _arm_region(2, 155, 120, 25, 170),  # right arm strip
        _arm_region(3, 80, 30, 25, 70),     # hair lock, top above shoulder
        _arm_region(4, 60, 150, 80, 70),    # wide zone, aspect < 2.5
        _arm_region(5, 20, 300, 25, 25),    # short strip, height < 0.08*400
    ]
    got = regions.find_arm_zones(regs, (10, 10, 200, 400))
    assert [z["id"] for z in got] == [1, 2], got
    assert [z["side"] for z in got] == ["left", "right"], got
    assert all(z["aspect"] >= 2.5 for z in got)


def test_confirm_arm_zones_fallback_rejects_zones_starting_far_below_shoulder():
    # An arm attaches at the shoulder: on the GEOMETRY fallback a
    # tall zone whose top sits far below the shoulder line is a
    # dress pleat or a leg column, not an arm. Measured 2026-11-21
    # (loop cycle, defect (1)): on the schoolgirl the pleated
    # skirt throws four tall zones at +0.25/+0.26 of the figure
    # height and a leg column at +0.53, and on the full-body the
    # two leg columns start at +0.26/+0.27 -- the right one
    # confirmed as arm-r on the 11:50 re-split (defect 9, leg/arm
    # mislabelling). Real arms on sheet3's front view start at
    # +0.03..+0.13. The +0.20 band sits between them. A zone
    # starting exactly on the band edge is kept (strictly-greater).
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180),
                            2: (155, 210, 25, 170),
                            3: (60, 320, 25, 150),
                            4: (120, 190, 25, 180)}, shape)
    cands = [{**_arm_region(1, 20, 120, 25, 180), "side": "left"},
             {**_arm_region(2, 155, 210, 25, 170), "side": "right"},
             {**_arm_region(3, 60, 320, 25, 150), "side": "left"},
             {**_arm_region(4, 120, 190, 25, 180), "side": "right"}]
    # Total abstention: no model vote anywhere, geometry decides.
    vote = np.zeros(shape, dtype=bool)
    got = regions.confirm_arm_zones(cands, labels, vote,
                                    (10, 10, 200, 400))
    assert sorted(r["zone_ids"] for r in got) == [[1], [4]], got
    assert all(r["confirmed_by"] == "geometry" for r in got), got
    # The band binds ONLY the fallback: a zone the model itself
    # backs is an arm wherever it starts -- the synthetic
    # fixture's arms start at +0.42 fh (upper halves hidden
    # behind the hair/dress) and the model confirms them.
    vote_pleat = _paint_mask([(155, 210, 25, 170)], shape)
    got_model = regions.confirm_arm_zones(cands, labels, vote_pleat,
                                          (10, 10, 200, 400))
    assert [r["zone_ids"] for r in got_model] == [[2]], got_model
    assert got_model[0]["confirmed_by"] == "model", got_model


def test_find_arm_zones_hair_side_excludes_back_locks():
    # Profile view, hair hangs on the right: two tall strips in the
    # back 30% are locks, one tall strip on the facing side is the arm.
    regs = [
        _arm_region(1, 165, 130, 25, 150),  # back lock, centre 0.89
        _arm_region(2, 150, 130, 25, 150),  # back lock, centre 0.81
        _arm_region(3, 20, 130, 25, 150),   # facing-side arm
    ]
    got = regions.find_arm_zones(
        regs, (0, 10, 200, 400), hair_side="right")
    assert [z["id"] for z in got] == [3], got
    # Without the hair side the locks pass find_arm_zones: the
    # wiring instead relies on confirm_arm_zones' back-hair lock
    # guard (the splitter passes the back-hair part), so profile
    # views need no hair_side from the caller.
    got_no_side = regions.find_arm_zones(regs, (0, 10, 200, 400))
    assert [z["id"] for z in got_no_side] == [1, 2, 3], got_no_side


def test_side_profile_locks_refused_arm_forms_no_zone():
    # Measured on the 2026-11-25 sheet re-split, side view (loop
    # cycle 2026-11-25 (404)): 4 regions, 2 candidates, 0 confirmed.
    # Both candidates are the hanging back-hair locks (lock cover
    # 1.0, refused by the guard -- correctly: the visual read puts
    # both bboxes squarely on the long hair lock, and the written
    # back hair owns 76%/54% of their figure pixels). The real arm
    # -- a pale strip hanging in front of the white dress -- forms
    # NO closed Canny zone (pale-on-white, no closed loop), so the
    # rescue has nothing to confirm for it. This fixture reproduces
    # the pattern end to end: outlined locks on the hair side, a
    # pale arm strip merged into a same-grey torso block with no
    # outline of its own.
    img = _gray_canvas(200, 400)
    d = ImageDraw.Draw(img)
    d.rectangle([10, 120, 120, 390], fill=210)   # torso/dress block
    d.rectangle([20, 130, 45, 300], fill=210)    # arm strip, no outline
    d.rectangle([150, 130, 175, 280], outline=0, width=2)  # lock 1
    d.rectangle([165, 140, 190, 290], outline=0, width=2)  # lock 2
    gray = np.asarray(img)
    # The split caller's params: Canny(20, 60), max_gap 6, min_px 200.
    labels, regs = regions.extract_regions_from_gray(
        gray, max_gap=6, line_method="canny", min_px=200)
    assert len(regs) == 3, regs
    # The arm strip is inside the wide torso block, never its own
    # zone: the only tall regions are the two lock interiors.
    tall = [r for r in regs
            if r["bbox"][3] / max(r["bbox"][2], 1) >= 2.5]
    assert len(tall) == 2, regs
    assert all(r["bbox"][1] >= 110 for r in tall), tall
    block = [r for r in regs if r["bbox"] == (10, 120, 110, 270)]
    assert len(block) == 1, regs
    # The live caller passes hair_side=None; the locks pass the
    # geometry filter and the guard refuses them. Total abstention:
    # no model arm vote anywhere, so geometry would decide alone.
    cands = regions.find_arm_zones(regs, (0, 10, 200, 400),
                                   hair_side=None)
    assert len(cands) == 2, cands
    assert sorted(c["id"] for c in cands) == sorted(r["id"] for r in tall)
    guard = np.isin(labels, [r["id"] for r in tall])
    vote = np.zeros((400, 200), dtype=bool)
    got = regions.confirm_arm_zones(cands, labels, vote, (0, 10, 200, 400),
                                    back_hair_mask=guard)
    assert got == [], got
    # With the hair side the margin rule excludes the locks before
    # the guard ever sees them -- the old behaviour still holds;
    # the caller deliberately does not use it.
    assert regions.find_arm_zones(regs, (0, 10, 200, 400),
                                  hair_side="right") == []


def test_find_arm_zones_rejects_unknown_hair_side():
    try:
        regions.find_arm_zones([], (0, 0, 100, 100), hair_side="back")
    except ValueError:
        return
    raise AssertionError("unknown hair_side did not raise")


def test_find_arm_zones_end_to_end_front_fixture():
    # Drawn front-like figure: torso outline, two outlined arm
    # strips beside it below the shoulder, one lock outline above
    # the shoulder, one wide outline. The dark definition encloses
    # all four; the filter must keep only the two arm strips.
    img = _gray_canvas(200, 400)
    d = ImageDraw.Draw(img)
    d.rectangle([60, 10, 140, 390], outline=0, width=2)    # torso
    d.rectangle([20, 120, 45, 300], outline=0, width=2)    # left arm
    d.rectangle([155, 120, 180, 290], outline=0, width=2)  # right arm
    d.rectangle([80, 30, 105, 100], outline=0, width=2)    # lock
    d.rectangle([60, 150, 140, 220], outline=0, width=2)   # wide zone
    _, regs = regions.extract_regions(_line_from_draw(img))
    got = regions.find_arm_zones(regs, (20, 10, 160, 380))
    assert len(got) == 2, got
    assert sorted(z["side"] for z in got) == ["left", "right"], got


def _paint_labels(rects, shape):
    """Int32 label map from {zone_id: (x, y, w, h)} rects."""
    labels = np.zeros(shape, dtype=np.int32)
    for zid, (x, y, w, h) in rects.items():
        labels[y:y + h, x:x + w] = zid
    return labels


def _paint_mask(rects, shape):
    """Boolean mask covering the given (x, y, w, h) rects."""
    mask = np.zeros(shape, dtype=bool)
    for (x, y, w, h) in rects:
        mask[y:y + h, x:x + w] = True
    return mask


def test_confirm_arm_zones_accepts_model_backed_zone():
    # Two geometry candidates; the model vote backs only the first.
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180), 2: (155, 120, 25, 170)},
                           shape)
    # Zone 1 fully covered; zone 2 only its top 17 rows (425/4250px).
    mask = _paint_mask([(20, 120, 25, 180), (155, 120, 25, 17)], shape)
    cands = [{**_arm_region(1, 20, 120, 25, 180), "side": "left"},
             {**_arm_region(2, 155, 120, 25, 170), "side": "right"}]
    got = regions.confirm_arm_zones(cands, labels, mask, (0, 10, 200, 400))
    assert len(got) == 1, got
    assert got[0]["zone_ids"] == [1] and got[0]["side"] == "left", got
    assert got[0]["agreement"] == 1.0, got
    # Pixels are COUNTED from the label map (4500), not the
    # candidate dict's stored 1000.
    assert got[0]["pixels"] == 4500, got


def test_confirm_arm_zones_rejects_zone_absent_from_label_map():
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180)}, shape)
    mask = _paint_mask([(20, 120, 25, 180)], shape)
    cands = [{**_arm_region(1, 20, 120, 25, 180), "side": "left"},
             {**_arm_region(9, 155, 120, 25, 170), "side": "right"}]
    got = regions.confirm_arm_zones(cands, labels, mask, (0, 10, 200, 400))
    assert [r["zone_ids"] for r in got] == [[1]], got


def test_find_arm_columns_selects_pale_column_by_rescue_guards():
    # Fix loop 2026-11-26 (439): the defect pattern from the
    # stored cycle-403 sheet front view -- the pale skin column
    # S (992 px, Lab L>200 & R-B>12 inside arm-l) is not a Canny
    # region, votes topwear, and the (g) carve takes 950/992 of
    # it. The column exemption is a connected pale-warm column
    # inside the arm mask judged by the rescue's own guards
    # (tall, below the shoulder, starting near it, not
    # hair-covered), re-expressed on the component's bbox.
    # Figure 300 wide x 400 tall: shoulder y=110, band top
    # y=190, min height 32 px. Seven disjoint pale components
    # inside one arm mask; only the first passes all four guards.
    shape = (400, 400)
    arm = _paint_mask([
        (20, 110, 30, 227),    # A: passing column
        (70, 110, 30, 20),     # B: short strip (h 20 < 32)
        (120, 110, 80, 180),   # C: wide column (aspect 2.25)
        (220, 50, 30, 227),    # D: top above the shoulder
        (270, 200, 30, 191),   # E: top below the band
        (320, 110, 5, 36),     # F: passing shape, 180 px < min_px
        (340, 110, 30, 227),   # G: passing shape, hair-covered
    ], shape)
    guard = _paint_mask([(340, 110, 30, 141)], shape)  # 62% of G
    labels, got = regions.find_arm_columns(
        arm, arm, (10, 10, 300, 400), hair_guard=guard)
    assert len(got) == 1, got
    col = got[0]
    assert col["bbox"] == (20, 110, 30, 227), col
    assert col["pixels"] == 30 * 227, col
    assert col["aspect"] == 7.57, col
    assert col["side"] == "left", col
    assert col["lock_cover"] == 0.0, col
    # the exemption mask is exactly the passing column
    exempt = np.isin(labels, [c["id"] for c in got])
    assert int(exempt.sum()) == 30 * 227
    assert exempt[110:337, 20:50].all()
    assert not exempt[110:130, 70:100].any()
    # without a hair guard the lock guard cannot fire: G passes too
    _labels2, got2 = regions.find_arm_columns(
        arm, arm, (10, 10, 300, 400), hair_guard=None)
    assert sorted(c["bbox"] for c in got2) == [
        (20, 110, 30, 227), (340, 110, 30, 227)], got2
    # a component exactly on the shoulder line and the band edge
    # passes (both bounds inclusive, as in find_arm_zones); one
    # pixel below the band fails
    edge = _paint_mask([(20, 110, 30, 100)], shape)
    _, got_edge = regions.find_arm_columns(
        edge, edge, (10, 10, 300, 400), hair_guard=None)
    assert len(got_edge) == 1, got_edge
    low = _paint_mask([(20, 191, 30, 100)], shape)
    _, got_low = regions.find_arm_columns(
        low, low, (10, 10, 300, 400), hair_guard=None)
    assert got_low == [], got_low
    # shape mismatches fail loudly, never silently bless
    try:
        regions.find_arm_columns(
            np.zeros((10, 10), dtype=bool), arm,
            (10, 10, 300, 400))
    except ValueError:
        pass
    else:
        raise AssertionError("pale/arm shape mismatch did not raise")
    try:
        regions.find_arm_columns(
            arm, arm, (10, 10, 300, 400),
            hair_guard=np.zeros((10, 10), dtype=bool))
    except ValueError:
        pass
    else:
        raise AssertionError("hair-guard shape mismatch did not raise")


def test_confirm_arm_zones_merges_split_arm():
    # Mirrors cycle 24's measured front-right split on sheet3: the
    # right arm arrives as two zones (upper 42x144 + forearm
    # 42x113), same x column, split by a 4px shading line. They
    # must merge into ONE arm region; the agreement is the
    # pixel-weighted mean of the two zones.
    shape = (1300, 200)
    labels = _paint_labels({6: (130, 400, 42, 144),
                            9: (130, 548, 42, 113)}, shape)
    # Upper fully backed by the model vote; forearm only its top
    # 57 of 113 rows (the 113px height is odd, so "half" is 57px).
    mask = _paint_mask([(130, 400, 42, 144), (130, 548, 42, 57)], shape)
    cands = [{**_arm_region(6, 130, 400, 42, 144), "side": "right"},
             {**_arm_region(9, 130, 548, 42, 113), "side": "right"}]
    got = regions.confirm_arm_zones(cands, labels, mask, (0, 0, 200, 1300))
    assert len(got) == 1, got
    r = got[0]
    assert r["zone_ids"] == [6, 9], r
    assert r["side"] == "right", r
    assert r["bbox"] == (130, 400, 42, 144 + 4 + 113), r
    assert r["pixels"] == 42 * 144 + 42 * 113, r
    expect = (42 * 144 + 42 * 57) / (42 * 144 + 42 * 113)
    assert abs(r["agreement"] - expect) < 1e-9, r


def test_confirm_arm_zones_no_merge_across_sides_or_big_gap():
    shape = (700, 200)
    labels = _paint_labels({1: (20, 120, 25, 180),
                            2: (155, 120, 25, 180),
                            3: (20, 500, 25, 150)}, shape)
    mask = _paint_mask([(20, 120, 25, 180), (155, 120, 25, 180),
                        (20, 500, 25, 150)], shape)
    cands = [{**_arm_region(1, 20, 120, 25, 180), "side": "left"},
             {**_arm_region(2, 155, 120, 25, 180), "side": "right"},
             {**_arm_region(3, 20, 500, 25, 150), "side": "left"}]
    # Figure height 700 -> merge gap 35px; zones 1 and 3 are 200px
    # apart, so they stay separate; 1 and 2 are opposite sides.
    got = regions.confirm_arm_zones(cands, labels, mask, (0, 0, 200, 700))
    assert len(got) == 3, got
    assert sorted(r["zone_ids"] for r in got) == [[1], [2], [3]], got


def test_confirm_arm_zones_requires_model_mask():
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180)}, shape)
    cands = [{**_arm_region(1, 20, 120, 25, 180), "side": "left"}]
    for bad in (None, np.zeros((10, 10), dtype=bool)):
        try:
            regions.confirm_arm_zones(cands, labels, bad, (0, 10, 200, 400))
        except ValueError:
            continue
        raise AssertionError(f"bad mask did not raise: {bad is None}")


def test_confirm_arm_zones_end_to_end_front_fixture():
    # Full chain on the drawn front fixture: extract -> find ->
    # confirm. A model vote covering both arm strips confirms both;
    # a vote covering only the left strip confirms only it.
    img = _gray_canvas(200, 400)
    d = ImageDraw.Draw(img)
    d.rectangle([60, 10, 140, 390], outline=0, width=2)    # torso
    d.rectangle([20, 120, 45, 300], outline=0, width=2)    # left arm
    d.rectangle([155, 120, 180, 290], outline=0, width=2)  # right arm
    d.rectangle([80, 30, 105, 100], outline=0, width=2)    # lock
    d.rectangle([60, 150, 140, 220], outline=0, width=2)   # wide zone
    labels, regs = regions.extract_regions(_line_from_draw(img))
    cands = regions.find_arm_zones(regs, (20, 10, 160, 380))
    assert len(cands) == 2, cands
    arm_ids = {c["id"] for c in cands}
    vote_both = np.isin(labels, list(arm_ids))
    got = regions.confirm_arm_zones(cands, labels, vote_both,
                                    (20, 10, 160, 380))
    assert len(got) == 2, got
    assert sorted(r["side"] for r in got) == ["left", "right"], got
    left_id = next(c["id"] for c in cands if c["side"] == "left")
    vote_left = labels == left_id
    got_left = regions.confirm_arm_zones(cands, labels, vote_left,
                                         (20, 10, 160, 380))
    assert len(got_left) == 1 and got_left[0]["side"] == "left", got_left


def test_confirm_arm_zones_model_abstention_falls_back_to_geometry():
    # The measured sheet3-front defect (2026-11-19/20): the four
    # genuine arm zones (right 6+9 split by a shading line, left 7,
    # detached wrist 8) all measure 0.0-0.8% model agreement --
    # 98.8% of the model arm vote falls on zone label 0 -- so the
    # old strict rule confirmed NOTHING and the rescue fired 0
    # zones. When the model confirms no candidate it has abstained,
    # so geometry decides: all four confirm, tagged as such. The
    # wrist sliver's top sits at the measured +0.13 fh (y=494 on
    # this figure), inside the geometry fallback's shoulder band
    # (shoulder + 0.20 fh) -- a made-up deeper top would fail the
    # band, which is what the band is for (pleats/legs start at
    # +0.25 fh and below).
    shape = (1300, 320)
    labels = _paint_labels({6: (140, 400, 42, 144),
                            9: (140, 548, 42, 113),
                            7: (67, 406, 64, 243),
                            8: (20, 494, 34, 108)}, shape)
    # Model vote nowhere near any candidate: a 10x10 vote in a
    # corner, agreement 0.0 on all four zones.
    vote = _paint_mask([(0, 0, 10, 10)], shape)
    cands = [{**_arm_region(6, 140, 400, 42, 144), "side": "right"},
             {**_arm_region(9, 140, 548, 42, 113), "side": "right"},
             {**_arm_region(7, 67, 406, 64, 243), "side": "left"},
             {**_arm_region(8, 20, 494, 34, 108), "side": "left"}]
    got = regions.confirm_arm_zones(cands, labels, vote, (0, 0, 320, 1300))
    assert len(got) == 3, got  # right merged, left split (as before)
    assert sorted(r["zone_ids"] for r in got) == [[6, 9], [7], [8]], got
    assert all(r["confirmed_by"] == "geometry" for r in got), got
    assert all(r["agreement"] == 0.0 for r in got), got
    by_ids = {tuple(r["zone_ids"]): r for r in got}
    assert by_ids[(6, 9)]["pixels"] == 42 * 144 + 42 * 113, got
    assert by_ids[(7,)]["pixels"] == 64 * 243, got
    assert by_ids[(8,)]["pixels"] == 34 * 108, got


def test_confirm_arm_zones_all_false_vote_is_total_abstention():
    # The no-vote wiring (split.py, 2026-11-20): when the model
    # produces NO usable arm mask at all -- the side/back views
    # on the measured sheet -- the chain runs with an explicit
    # all-False vote instead of skipping. An empty vote is total
    # abstention: agreement 0.0 everywhere, so the geometry
    # fallback decides, and the lock guard still drops a
    # back-hair lock on that path.
    shape = (1300, 320)
    labels = _paint_labels({6: (140, 400, 42, 144),
                            9: (140, 548, 42, 113),
                            7: (67, 406, 64, 243),
                            2: (231, 376, 44, 171)}, shape)
    # The lock rect is back hair; nothing of the arms is.
    back_hair = _paint_mask([(231, 376, 44, 171)], shape)
    vote = np.zeros(shape, dtype=bool)
    cands = [{**_arm_region(6, 140, 400, 42, 144), "side": "right"},
             {**_arm_region(9, 140, 548, 42, 113), "side": "right"},
             {**_arm_region(7, 67, 406, 64, 243), "side": "left"},
             {**_arm_region(2, 231, 376, 44, 171), "side": "right"}]
    got = regions.confirm_arm_zones(cands, labels, vote, (0, 0, 320, 1300),
                                    back_hair_mask=back_hair)
    assert sorted(r["zone_ids"] for r in got) == [[6, 9], [7]], got
    assert all(r["confirmed_by"] == "geometry" for r in got), got
    assert all(r["agreement"] == 0.0 for r in got), got
    # Without the lock guard the same vote would bless the lock
    # as a right arm -- the guard is what makes the no-vote path
    # safe on profile views, so it must never be skippable there.
    got_unguarded = regions.confirm_arm_zones(
        cands, labels, vote, (0, 0, 320, 1300))
    assert sorted(r["zone_ids"] for r in got_unguarded) == \
        [[2], [6, 9], [7]], got_unguarded


def test_confirm_arm_zones_model_opinion_still_vetoes():
    # The fallback fires ONLY when the model confirms nothing: as
    # soon as one candidate reaches the 20% line, the strict
    # per-zone rule applies to all of them.
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180), 2: (155, 120, 25, 170)},
                           shape)
    # Zone 1 fully backed; zone 2 only its top 17 rows (10%).
    mask = _paint_mask([(20, 120, 25, 180), (155, 120, 25, 17)], shape)
    cands = [{**_arm_region(1, 20, 120, 25, 180), "side": "left"},
             {**_arm_region(2, 155, 120, 25, 170), "side": "right"}]
    got = regions.confirm_arm_zones(cands, labels, mask, (0, 10, 200, 400))
    assert len(got) == 1, got
    assert got[0]["zone_ids"] == [1], got
    assert got[0]["confirmed_by"] == "model", got


def test_confirm_arm_zones_back_hair_lock_rejected():
    # The measured sheet3 side view (2026-11-20): the two tall
    # candidates are back-hair locks, 100% / 96% back-hair covered
    # (93-100% against the main back-hair layer alone), while real
    # arms are 0-5% covered. A lock is dropped on EITHER path --
    # geometry fallback and model-backed alike -- so the fallback
    # cannot invent an arm from a hanging lock on a profile view.
    shape = (1300, 320)
    labels = _paint_labels({7: (67, 406, 64, 243),
                            2: (231, 376, 44, 171)}, shape)
    # Back-hair mask: the lock rect exactly, nothing of the arm.
    back_hair = _paint_mask([(231, 376, 44, 171)], shape)
    cands = [{**_arm_region(7, 67, 406, 64, 243), "side": "left"},
             {**_arm_region(2, 231, 376, 44, 171), "side": "right"}]
    # (a) Model abstains (vote elsewhere): fallback confirms the
    # arm only; the lock is dropped by the guard.
    vote_nowhere = _paint_mask([(0, 0, 10, 10)], shape)
    got = regions.confirm_arm_zones(cands, labels, vote_nowhere,
                                    (0, 0, 320, 1300),
                                    back_hair_mask=back_hair)
    assert [r["zone_ids"] for r in got] == [[7]], got
    assert got[0]["confirmed_by"] == "geometry", got
    # (b) Model backs BOTH zones: the lock is still dropped.
    vote_both = _paint_mask([(67, 406, 64, 243), (231, 376, 44, 171)],
                            shape)
    got = regions.confirm_arm_zones(cands, labels, vote_both,
                                    (0, 0, 320, 1300),
                                    back_hair_mask=back_hair)
    assert [r["zone_ids"] for r in got] == [[7]], got
    assert got[0]["confirmed_by"] == "model", got
    # (c) A back-hair mask with a shape mismatch is a wiring bug,
    # not a soft case -- same loud failure as a bad model mask.
    try:
        regions.confirm_arm_zones(cands, labels, vote_both,
                                  (0, 0, 320, 1300),
                                  back_hair_mask=np.zeros((10, 10),
                                                          dtype=bool))
    except ValueError:
        pass
    else:
        raise AssertionError("bad back_hair_mask did not raise")


def test_emit_arm_layers_merges_split_arm_and_detached_wrist():
    # Cycle 24/25 front geometry, end to end through confirm:
    # right arm = zones 6 (42x144) + 9 (42x113) split by a 4px
    # shading line; left arm = zone 7 (64x243, the real measured
    # x[67,127] y[406,617] zone from cycle 23) + a detached wrist
    # sliver zone 8 (34x108) that confirm keeps separate (no
    # horizontal overlap with the arm strip). Emit must still
    # produce ONE layer per side, with exact pixel counts.
    # NOTE: the right-arm zones sit at x=140, clear of the left
    # arm's x[67,131] -- real zones are disjoint by construction,
    # and _paint_labels overwrites on overlap, so the fixture
    # must not paint two zones over one column.
    shape = (1300, 200)
    labels = _paint_labels({6: (140, 400, 42, 144),
                            9: (140, 548, 42, 113),
                            7: (67, 406, 64, 243),
                            8: (20, 700, 34, 108)}, shape)
    vote = _paint_mask([(140, 400, 42, 144), (140, 548, 42, 113),
                        (67, 406, 64, 243), (20, 700, 34, 108)], shape)
    cands = [{**_arm_region(6, 140, 400, 42, 144), "side": "right"},
             {**_arm_region(9, 140, 548, 42, 113), "side": "right"},
             {**_arm_region(7, 67, 406, 64, 243), "side": "left"},
             {**_arm_region(8, 20, 700, 34, 108), "side": "left"}]
    confirmed = regions.confirm_arm_zones(
        cands, labels, vote, (0, 0, 200, 1300))
    assert len(confirmed) == 3, confirmed  # right merged, left split
    got = regions.emit_arm_layers(confirmed, labels)
    assert sorted(got) == ["arm-l", "arm-r"], got
    assert got["arm-r"].dtype == bool and got["arm-r"].shape == shape
    assert int(got["arm-r"].sum()) == 42 * 144 + 42 * 113, got
    assert int(got["arm-l"].sum()) == 64 * 243 + 34 * 108, got
    assert not (got["arm-l"] & got["arm-r"]).any()


def test_emit_arm_layers_empty_and_single_side():
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180)}, shape)
    assert regions.emit_arm_layers([], labels) == {}
    one = [{"side": "left", "zone_ids": [1], "bbox": (20, 120, 25, 180),
            "pixels": 4500, "agreement": 1.0, "zones": []}]
    got = regions.emit_arm_layers(one, labels)
    assert sorted(got) == ["arm-l"], got
    assert int(got["arm-l"].sum()) == 4500


def test_emit_arm_layers_rejects_empty_region_bad_side_and_overlap():
    shape = (400, 200)
    labels = _paint_labels({1: (20, 120, 25, 180)}, shape)
    base = {"side": "left", "zone_ids": [1], "bbox": (20, 120, 25, 180),
            "pixels": 4500, "agreement": 1.0, "zones": []}
    bad_cases = (
        # Zone id absent from the label map: no pixels to emit.
        [{**base, "zone_ids": [9], "pixels": 0}],
        # Unknown side.
        [{**base, "side": "middle"}],
        # Same zone claimed by both arms: the masks would overlap.
        [base, {**base, "side": "right"}],
    )
    for bad in bad_cases:
        try:
            regions.emit_arm_layers(bad, labels)
        except ValueError:
            continue
        raise AssertionError(f"bad regions did not raise: {bad}")


def test_emit_arm_layers_end_to_end_front_fixture():
    # The full rescue chain on the drawn front fixture:
    # extract -> find -> confirm -> emit. Both arms come out as
    # layers with exactly the confirmed zones' pixels, disjoint.
    img = _gray_canvas(200, 400)
    d = ImageDraw.Draw(img)
    d.rectangle([60, 10, 140, 390], outline=0, width=2)    # torso
    d.rectangle([20, 120, 45, 300], outline=0, width=2)    # left arm
    d.rectangle([155, 120, 180, 290], outline=0, width=2)  # right arm
    d.rectangle([80, 30, 105, 100], outline=0, width=2)    # lock
    d.rectangle([60, 150, 140, 220], outline=0, width=2)   # wide zone
    labels, regs = regions.extract_regions(_line_from_draw(img))
    cands = regions.find_arm_zones(regs, (20, 10, 160, 380))
    assert len(cands) == 2, cands
    vote = np.isin(labels, [c["id"] for c in cands])
    confirmed = regions.confirm_arm_zones(cands, labels, vote,
                                          (20, 10, 160, 380))
    assert len(confirmed) == 2, confirmed
    got = regions.emit_arm_layers(confirmed, labels)
    assert sorted(got) == ["arm-l", "arm-r"], got
    total = sum(r["pixels"] for r in confirmed)
    assert int(got["arm-l"].sum()) + int(got["arm-r"].sum()) == total, got
    assert not (got["arm-l"] & got["arm-r"]).any()


# --- giant-leftover routing (cycle 27) ------------------------------
# The cycle-12 defect in miniature: one leftover component holding
# two parts whose colours the per-pixel family split would
# fragment. The lock's bottom 27 rows are a pink -> white shading
# ramp (its whitest rows are topwear-coloured per-pixel): per-pixel
# assignment would call them topwear, but the lock is ONE closed
# zone and routes to hair together.

def _routing_figure():
    import cv2
    img = Image.new("RGB", (200, 140), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 79, 109], outline=LINE, width=2, fill=PINK)
    d.rectangle([120, 20, 179, 109], outline=LINE, width=2,
                fill=WHITE)
    arr = np.asarray(img).astype(np.float64)
    # shading ramp: the bottom 27 rows of the lock interior blend
    # pink -> white linearly (a ramp, so no line fires -- the dark
    # local-contrast test sees a smooth slope and Canny's NMS kills
    # the flat magnitude plateau, same as the cycle-21/23 thin-lock
    # fixtures). The ramp ENDS at the zone boundary (the outline),
    # so there is no return seam inside the zone: the first version
    # ramped pink -> white -> pink mid-zone and the white->pink seam
    # fired the dark local-contrast test and split the lock in two.
    for i in range(27):
        t = (i + 0.5) / 27
        col = tuple(PINK[c] + (WHITE[c] - PINK[c]) * t for c in range(3))
        arr[81 + i, 22:78] = col
    img = Image.fromarray(arr.astype(np.uint8))
    gray = np.asarray(img.convert("L"))
    lab = cv2.cvtColor(np.asarray(img),
                       cv2.COLOR_RGB2Lab).astype(np.float32)
    pink = cv2.cvtColor(np.array([[[240, 150, 180]]], dtype=np.uint8),
                        cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    white = cv2.cvtColor(np.array([[[255, 255, 255]]], dtype=np.uint8),
                         cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    groups = [
        {"label": "hair", "proto": pink, "members": frozenset({"hair"})},
        {"label": "topwear", "proto": white,
         "members": frozenset({"topwear"})},
    ]
    leftover = np.zeros((140, 200), dtype=bool)
    leftover[20:110, 20:80] = True
    leftover[20:110, 120:180] = True
    lock = np.zeros((140, 200), dtype=bool)
    lock[24:106, 24:76] = True       # lock interior, inside outline
    # (inset 1px: the zone growth is 4-connected, so with a 1-step
    # growth the four convex corner pixels of a zone stay line --
    # see extract_regions' docstring -- and are outline pixels,
    # not interior)
    dress = np.zeros((140, 200), dtype=bool)
    dress[24:106, 124:176] = True    # dress interior, inside outline
    hi = np.zeros((140, 200), dtype=bool)
    hi[98:107, 23:77] = True         # the ramp's whitest rows: per-pixel
    # topwear-coloured, but part of the hair zone (see the sliver test)
    return gray, lab, groups, leftover, lock, dress, hi


def test_routing_lock_keeps_its_highlight():
    gray, lab, groups, leftover, lock, dress, hi = _routing_figure()
    routed, unrouted = regions.route_leftover_through_zones(
        leftover, gray, lab, groups, line_method="dark", max_gap=2)
    assert sorted(routed) == ["hair", "topwear"], routed.keys()
    # the whole lock interior -- highlight rows included -- routes
    # to hair together; the per-pixel family split would have sent
    # the white highlight rows to topwear and fragmented the lock.
    assert (routed["hair"] & lock).sum() == lock.sum(), routed["hair"].sum()
    assert (routed["topwear"] & dress).sum() == dress.sum()
    assert (routed["hair"] & dress).sum() == 0
    assert (routed["topwear"] & lock).sum() == 0
    assert (hi & ~routed["hair"]).sum() == 0
    # only the outer half of the outlines stays unrouted (zones
    # never grow past the stroke into exterior-adjacent pixels);
    # no interior pixel is left for the fallback.
    assert (unrouted & (lock | dress)).sum() == 0


def test_routing_highlight_sliver_routes_by_zone_identity():
    # Only the whitest rows of the lock's shading ramp are leftover
    # -- the pink bulk was already claimed by another layer. The
    # zone still labels hair by its WHOLE content, so the sliver
    # routes to hair instead of to topwear by its own white colour.
    # This is the design decision the function exists for.
    gray, lab, groups, leftover, lock, dress, hi = _routing_figure()
    routed, unrouted = regions.route_leftover_through_zones(
        hi, gray, lab, groups, line_method="dark", max_gap=2)
    assert sorted(routed) == ["hair"], routed.keys()
    assert (routed["hair"] & hi).sum() == hi.sum()
    assert not unrouted.any()


def test_routing_leaves_unmatched_zone_unrouted():
    # A green zone matches no family: it stays unlabelled, so its
    # pixels stay in the unrouted remainder for the per-pixel
    # fallback -- never forced into a family it is not. The clean
    # pink lock still routes.
    import cv2
    img = Image.new("RGB", (200, 140), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 79, 109], outline=LINE, width=2, fill=PINK)
    d.rectangle([120, 20, 179, 109], outline=LINE, width=2,
                fill=(90, 200, 110))
    gray = np.asarray(img.convert("L"))
    lab = cv2.cvtColor(np.asarray(img),
                       cv2.COLOR_RGB2Lab).astype(np.float32)
    pink = cv2.cvtColor(np.array([[[240, 150, 180]]], dtype=np.uint8),
                        cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    white = cv2.cvtColor(np.array([[[255, 255, 255]]], dtype=np.uint8),
                         cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    groups = [
        {"label": "hair", "proto": pink, "members": frozenset({"hair"})},
        {"label": "topwear", "proto": white,
         "members": frozenset({"topwear"})},
    ]
    leftover = np.zeros((140, 200), dtype=bool)
    leftover[20:110, 20:80] = True
    leftover[20:110, 120:180] = True
    green = np.zeros((140, 200), dtype=bool)
    green[23:107, 123:177] = True
    routed, unrouted = regions.route_leftover_through_zones(
        leftover, gray, lab, groups, line_method="dark", max_gap=2)
    assert sorted(routed) == ["hair"], routed.keys()
    assert (unrouted & green).sum() == green.sum()
    assert (routed["hair"] & green).sum() == 0


def test_routing_skips_zone_under_min_px():
    # A 12x12 pink sliver labels hair but its leftover is ~100px,
    # below the 200px routing floor -- it stays unrouted for the
    # per-pixel fallback instead of routing on a handful of pixels.
    # The big lock still routes.
    import cv2
    img = Image.new("RGB", (200, 140), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 79, 109], outline=LINE, width=2, fill=PINK)
    d.rectangle([120, 20, 131, 31], outline=LINE, width=2, fill=PINK)
    gray = np.asarray(img.convert("L"))
    lab = cv2.cvtColor(np.asarray(img),
                       cv2.COLOR_RGB2Lab).astype(np.float32)
    pink = cv2.cvtColor(np.array([[[240, 150, 180]]], dtype=np.uint8),
                        cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
    groups = [{"label": "hair", "proto": pink,
               "members": frozenset({"hair"})}]
    leftover = np.zeros((140, 200), dtype=bool)
    leftover[20:110, 20:80] = True
    leftover[20:32, 120:132] = True
    sliver = np.zeros((140, 200), dtype=bool)
    sliver[23:29, 123:129] = True
    routed, unrouted = regions.route_leftover_through_zones(
        leftover, gray, lab, groups, line_method="dark", max_gap=2)
    assert sorted(routed) == ["hair"], routed.keys()
    assert (unrouted & sliver).sum() == sliver.sum()
    assert (routed["hair"] & sliver).sum() == 0
    big = np.zeros((140, 200), dtype=bool)
    big[23:107, 23:77] = True
    assert (routed["hair"] & big).sum() == big.sum()


def test_routing_with_canny_on_flat_zones():
    # Default path (Canny, max_gap 6 -- the measured sheet3
    # setting) on flat fills: both zones route to their families,
    # and the lock does not fragment -- the highlight rows stay out
    # of topwear even under the gradient line definition. Centre
    # blocks only: Canny's double flanks leave a thin ring zone
    # around each rect whose outline pixels stay unrouted, which
    # the real pipeline's line assignment owns.
    gray, lab, groups, leftover, lock, dress, hi = _routing_figure()
    routed, unrouted = regions.route_leftover_through_zones(
        leftover, gray, lab, groups)
    assert "hair" in routed and "topwear" in routed, routed.keys()
    lock_c = np.zeros((140, 200), dtype=bool)
    lock_c[50:70, 40:60] = True
    dress_c = np.zeros((140, 200), dtype=bool)
    dress_c[50:70, 140:160] = True
    assert (routed["hair"] & lock_c).sum() == lock_c.sum()
    assert (routed["topwear"] & dress_c).sum() == dress_c.sum()
    assert (routed["hair"] & dress_c).sum() == 0
    assert (routed["topwear"] & lock_c).sum() == 0
    assert (routed["topwear"] & hi).sum() == 0


def test_routing_empty_leftover_no_groups_and_bad_shape():
    gray, lab, groups, leftover, lock, dress, hi = _routing_figure()
    routed, unrouted = regions.route_leftover_through_zones(
        np.zeros_like(leftover), gray, lab, groups)
    assert routed == {} and not unrouted.any()
    routed, unrouted = regions.route_leftover_through_zones(
        leftover, gray, lab, [])
    assert routed == {} and (unrouted == leftover).all()
    try:
        regions.route_leftover_through_zones(
            leftover, gray[:10], lab, groups)
    except ValueError:
        return
    raise AssertionError("shape mismatch did not raise")


def _long_gap_square(gap=10):
    """Square outline with a ``gap``-px break in the top edge.

    Top edge runs (10,10)->(49,10) with the break centred at
    x=30: left stub ends at 30-gap//2, right stub starts at
    30+gap-gap//2. Endpoints face each other horizontally.
    """
    img = _gray_canvas(60, 60)
    d = ImageDraw.Draw(img)
    half = gap // 2
    d.line([(10, 10), (30 - half, 10)], fill=0, width=2)
    d.line([(30 + gap - half, 10), (49, 10)], fill=0, width=2)
    d.line([(10, 10), (10, 49)], fill=0, width=2)
    d.line([(49, 10), (49, 49)], fill=0, width=2)
    d.line([(10, 49), (49, 49)], fill=0, width=2)
    return img


def test_skeletonize_thins_wide_stroke_to_one_pixel():
    # A 3px-wide horizontal stroke: the skeleton is its centreline
    # (1px wide, same length) with exactly two endpoints. The
    # blunt caps have no 1-neighbour pixel in the raw mask, which
    # is why pairing works on the skeleton, not the mask.
    img = _gray_canvas(60, 20)
    d = ImageDraw.Draw(img)
    d.line([(10, 10), (49, 10)], fill=0, width=3)
    line = _line_from_draw(img)
    skel = regions._skeletonize(line)
    assert skel.sum() < line.sum(), (skel.sum(), line.sum())
    assert 35 < skel.sum() < 45, skel.sum()
    # centreline on row 10, ~1px inside each cap after thinning
    assert skel[10, 11:48].all() and skel[10].sum() == skel.sum()
    ends = regions._skeleton_endpoints(skel)
    assert len(ends) == 2, ends
    # a closed loop thins to a loop: no endpoints at all
    img2 = _gray_canvas(60, 60)
    d2 = ImageDraw.Draw(img2)
    d2.rectangle([10, 10, 49, 49], outline=0, width=2)
    skel2 = regions._skeletonize(_line_from_draw(img2))
    assert regions._skeleton_endpoints(skel2) == []


def test_endpoint_pairing_closes_gap_beyond_max_gap():
    # 10px break: the max_gap=3 dilation bridge cannot close it
    # (test_gap_closes_only_within_max_gap pins that behaviour),
    # but the two stubs face each other across the gap.
    line = _line_from_draw(_long_gap_square(gap=10))
    _, regs_open = regions.extract_regions(line, max_gap=3)
    assert len(regs_open) == 0, regs_open
    closed, pairs = regions.pair_line_endpoints(line, pair_radius=12)
    assert len(pairs) == 1, pairs
    # drawn break is 10px; the skeleton endpoints sit ~1px inside
    # each blunt cap, so the measured gap is ~12px
    assert 11 <= pairs[0]["gap"] <= 13, pairs[0]
    assert closed.sum() > line.sum()
    _, regs_closed = regions.extract_regions(
        line, max_gap=3, pair_radius=12)
    assert len(regs_closed) == 1, regs_closed
    # the zone is the whole square interior (~36x36 + stroke growth)
    assert 1200 < regs_closed[0]["pixels"] < 1600, regs_closed[0]


def test_endpoint_pairing_ignores_non_facing_endpoints():
    # Two horizontal segments 8px apart VERTICALLY: their ends are
    # within pair_radius but the gap direction is perpendicular to
    # both tangents, so no bridge is drawn. (This is the guard
    # against joining parallel strokes offset sideways.)
    img = _gray_canvas(60, 60)
    d = ImageDraw.Draw(img)
    d.line([(10, 20), (30, 20)], fill=0, width=2)
    d.line([(30, 28), (50, 28)], fill=0, width=2)
    line = _line_from_draw(img)
    closed, pairs = regions.pair_line_endpoints(line, pair_radius=12)
    assert pairs == [], pairs
    assert (closed == line).all()


def test_endpoint_pairing_respects_radius():
    # 20px break: inside a 24px radius it pairs, inside 12 it does
    # not -- the radius is a real limit, not a suggestion.
    line = _line_from_draw(_long_gap_square(gap=20))
    _, pairs_far = regions.pair_line_endpoints(line, pair_radius=24)
    assert len(pairs_far) == 1, pairs_far
    _, pairs_near = regions.pair_line_endpoints(line, pair_radius=12)
    assert pairs_near == [], pairs_near
    _, regs = regions.extract_regions(line, max_gap=3, pair_radius=24)
    assert len(regs) == 1, regs
    _, regs2 = regions.extract_regions(line, max_gap=3, pair_radius=12)
    assert len(regs2) == 0, regs2


def test_endpoint_pairing_diagonal_gap():
    # Two diagonal segments along y=x with a ~11px gap: the
    # tangents are diagonal too, so the facing test must pass
    # off-axis, not just on horizontal/vertical strokes.
    img = _gray_canvas(70, 70)
    d = ImageDraw.Draw(img)
    d.line([(10, 10), (30, 30)], fill=0, width=2)
    d.line([(38, 38), (58, 58)], fill=0, width=2)
    line = _line_from_draw(img)
    closed, pairs = regions.pair_line_endpoints(line, pair_radius=16)
    assert len(pairs) == 1, pairs
    # drawn break is ~11.3px on the diagonal; the skeleton
    # endpoints sit at/just past the caps, so the measured gap
    # is ~12.7px
    assert 12 <= pairs[0]["gap"] <= 14, pairs[0]
    assert closed.sum() > line.sum()


def test_extract_regions_pairing_default_off():
    # Guard: the default call must keep the old behaviour -- a
    # 10px gap stays open unless the caller opts into pairing,
    # so the 77-flag sheet baseline (scored under the default
    # command) is untouched by this change.
    line = _line_from_draw(_long_gap_square(gap=10))
    _, regs = regions.extract_regions(line, max_gap=3)
    assert len(regs) == 0, regs
    _, regs2 = regions.extract_regions_from_gray(
        np.asarray(_long_gap_square(gap=10)), max_gap=3)
    assert len(regs2) == 0, regs2


def test_line_region_entry_points_refuse_unusable_evidence():
    # Cycle 5216: NaN grey cast to a line pixel, a float 0-1
    # image read as all-line, list/3-channel/bool grey crashed
    # in cv2 unnamed, NaN dark_abs silently changed the mask,
    # even/zero Canny blur and low > high crashed or inverted
    # hysteresis, NaN pair_radius/min_cos silently paired
    # nothing, a 0/2 line mask was cast to bool, fractional
    # max_gap crashed in cv2's ksize parser, an empty line
    # crashed dilate, negative morphology radii were a silent
    # no-op.  All are named ValueErrors now; healthy uint8
    # grey / bool line behaviour is unchanged.
    gray = np.full((40, 40), 200, np.uint8)
    gray[10:30, 10:30] = 50
    line = np.zeros((40, 40), bool)
    line[5:35, 20] = True
    nan_gray = gray.astype(float)
    nan_gray[15, 15] = np.nan

    def refused(fn, needle):
        try:
            fn()
        except ValueError as e:
            assert needle in str(e), (needle, e)
        else:
            raise AssertionError(f"no ValueError naming {needle}")

    neg_gray = gray.astype(np.int16)
    neg_gray[0, 0] = -1
    for bad in (nan_gray, gray / 255.0, [[1, 2], [3, 4]],
                np.zeros((10, 10, 3), np.uint8),
                np.ones((10, 10), bool), np.zeros((0, 5), np.uint8),
                neg_gray):
        refused(lambda b=bad: regions.line_mask_from_gray(b), "gray")
        refused(lambda b=bad: regions.line_mask_canny(b), "gray")
    for kw, needle in [
            ({"dark_abs": float("nan")}, "dark_abs"),
            ({"dark_abs": "x"}, "dark_abs"),
            ({"dark_abs": 300}, "dark_abs"),
            ({"dark_abs": True}, "dark_abs"),
            ({"local_delta": -1}, "local_delta"),
            ({"sensitivity": 0}, "sensitivity"),
            ({"sensitivity": float("inf")}, "sensitivity"),
            ({"close_px": 1.5}, "close_px"),
            ({"close_px": -1}, "close_px"),
            ({"min_speck": -1}, "min_speck"),
            ({"min_speck": float("nan")}, "min_speck")]:
        refused(lambda kw=kw: regions.line_mask_from_gray(gray, **kw),
                needle)
    for kw, needle in [
            ({"blur_ksize": 4}, "blur_ksize"),
            ({"blur_ksize": 0}, "blur_ksize"),
            ({"blur_ksize": -3}, "blur_ksize"),
            ({"low": 100, "high": 20}, "low"),
            ({"low": -1}, "low"),
            ({"high": float("nan")}, "high")]:
        refused(lambda kw=kw: regions.line_mask_canny(gray, **kw),
                needle)
    for bad_line in ((line * 2).astype(int),
                     np.where(line, np.nan, 0.0),
                     np.zeros((0, 0), bool),
                     np.zeros((10, 10, 1), bool), "line"):
        refused(lambda b=bad_line: regions.pair_line_endpoints(b),
                "line")
        refused(lambda b=bad_line: regions.extract_regions(b), "line")
    for kw, needle in [
            ({"pair_radius": float("nan")}, "pair_radius"),
            ({"pair_radius": 0}, "pair_radius"),
            ({"pair_radius": -3}, "pair_radius"),
            ({"min_cos": 2.0}, "min_cos"),
            ({"min_cos": float("nan")}, "min_cos"),
            ({"min_cos": -0.5}, "min_cos"),
            ({"tangent_radius": 0}, "tangent_radius"),
            ({"cluster_px": -1}, "cluster_px")]:
        refused(lambda kw=kw: regions.pair_line_endpoints(line, **kw),
                needle)
    for kw, needle in [
            ({"max_gap": -1}, "max_gap"),
            ({"max_gap": 1.5}, "max_gap"),
            ({"min_px": 0}, "min_px"),
            ({"min_px": float("nan")}, "min_px"),
            ({"grow_into_stroke": "false"}, "grow_into_stroke"),
            ({"pair_radius": -1}, "pair_radius"),
            ({"pair_radius": float("nan")}, "pair_radius"),
            ({"pair_min_cos": 2.0}, "pair_min_cos")]:
        refused(lambda kw=kw: regions.extract_regions(line, **kw),
                needle)
    for px in (-1, 1.5, float("nan"), "2", True):
        refused(lambda px=px: regions._dilate_mask(line, px), "px")
        refused(lambda px=px: regions._erode_mask(line, px), "px")
    # Healthy evidence in equivalent spellings still works and
    # agrees with the canonical uint8/bool call.
    assert (regions.line_mask_from_gray(gray.astype(float))
            == regions.line_mask_from_gray(gray)).all()
    assert (regions.line_mask_canny(gray.astype(np.int32))
            == regions.line_mask_canny(gray)).all()
    labels_bool, regs_bool = regions.extract_regions(line, max_gap=3.0)
    labels_int, regs_int = regions.extract_regions(
        line.astype(np.uint8), max_gap=3)
    assert (labels_bool == labels_int).all() and regs_bool == regs_int
    closed, _pairs = regions.pair_line_endpoints(
        line.astype(np.uint8), pair_radius=12)
    assert closed.dtype == bool


def test_arm_label_route_entry_points_refuse_unusable_evidence():
    # Cycle 5217: NaN shoulder/figure certified every tall zone
    # as an arm candidate, NaN lock-cover let a 100%-hair lock
    # confirm as an arm, a 0/2 vote cast to bool, zone-0 /
    # duplicate / "middle"-side candidates confirmed or
    # vanished, NaN Lab/proto silently unlabelled every zone,
    # and string/missing-key records crashed unnamed.  All are
    # named ValueErrors now, before any early return; healthy
    # behaviour is unchanged.
    fig = (0, 0, 100, 400)
    reg = [{"id": 1, "bbox": (10, 120, 20, 100), "pixels": 2000}]
    cand = regions.find_arm_zones(reg, fig)
    labels = np.zeros((400, 100), np.int32)
    labels[120:220, 10:30] = 1
    vote = np.zeros((400, 100), bool)
    vote[120:220, 10:30] = True

    def refused(fn, needle):
        try:
            fn()
        except ValueError as e:
            assert needle in str(e), (needle, e)
        else:
            raise AssertionError(f"no ValueError naming {needle}")

    nan = float("nan")
    for fn, needle in [
            (lambda: regions.find_arm_zones(
                reg, fig, shoulder_frac=nan), "shoulder_frac"),
            (lambda: regions.find_arm_zones(
                reg, (0, 0, 100, nan)), "figure_bbox"),
            (lambda: regions.find_arm_zones(
                reg, (0, 0, -100, 400)), "figure_bbox"),
            (lambda: regions.find_arm_zones("x", fig), "regions"),
            (lambda: regions.find_arm_zones(
                [{"id": 1}], fig), "region"),
            (lambda: regions.find_arm_zones(
                [{**reg[0], "bbox": (10, nan, 20, 100)}], fig),
             "region bbox"),
            (lambda: regions.find_arm_zones(
                [{**reg[0], "bbox": (10, 120, -20, 100)}], fig),
             "region bbox"),
            (lambda: regions.find_arm_zones(
                reg, fig, min_aspect=nan), "min_aspect"),
            (lambda: regions.find_arm_zones(
                reg, fig, hair_side="left", hair_margin_frac=2),
             "hair_margin_frac"),
            (lambda: regions.find_arm_zones(
                [{**reg[0], "id": True}], fig), "region id"),
            (lambda: regions.find_arm_zones(
                [{**reg[0], "id": 0}], fig), "region id"),
            (lambda: regions.find_arm_zones(reg + reg, fig),
             "duplicate region id"),
            (lambda: regions.confirm_arm_zones(
                cand, labels, vote, fig, min_agreement=nan),
             "min_agreement"),
            (lambda: regions.confirm_arm_zones(
                cand, labels, vote, fig, min_agreement=2),
             "min_agreement"),
            (lambda: regions.confirm_arm_zones(
                cand, labels, np.full((400, 100), 2), fig),
             "model_arm_mask"),
            (lambda: regions.confirm_arm_zones(
                cand, labels, vote, fig, back_hair_mask=vote,
                lock_cover_frac=nan), "lock_cover_frac"),
            (lambda: regions.confirm_arm_zones(
                cand, labels, vote, fig, merge_gap_frac=nan),
             "merge_gap_frac"),
            (lambda: regions.confirm_arm_zones(
                [{**cand[0], "side": "middle"}], labels, vote,
                fig), "side"),
            (lambda: regions.confirm_arm_zones(
                [{**cand[0], "id": 0}], labels, vote, fig),
             "candidate id"),
            (lambda: regions.confirm_arm_zones(
                cand + cand, labels, vote, fig),
             "duplicate candidate id"),
            (lambda: regions.confirm_arm_zones(
                [{"id": 1, "bbox": (10, 120, 20, 100)}],
                labels, vote, fig), "candidate"),
            (lambda: regions.emit_arm_layers(
                [{"side": "left", "zone_ids": "1"}], labels),
             "zone_ids"),
            (lambda: regions.emit_arm_layers(
                [{"side": "left", "zone_ids": [True]}], labels),
             "zone id"),
            (lambda: regions.emit_arm_layers(
                [{"side": "left"}], labels), "confirmed region"),
            (lambda: regions.emit_arm_layers(
                [{"side": "left", "zone_ids": [1]},
                 {"side": "left", "zone_ids": [1]}], labels),
             "claimed"),
            (lambda: regions.emit_arm_layers(
                [], np.zeros((2, 2, 2), int)), "labels"),
            (lambda: regions.find_arm_columns(
                np.full((400, 100), 2), vote, fig), "pale_mask"),
            (lambda: regions.find_arm_columns(
                vote, vote, fig, min_aspect=nan), "min_aspect"),
            (lambda: regions.find_arm_columns(
                vote, vote, fig, min_px=nan), "min_px"),
            (lambda: regions.find_arm_columns(
                vote, vote, (0, 0, 0, 0)), "figure_bbox"),
            (lambda: regions.find_arm_columns(
                vote, vote, fig, hair_guard=vote,
                lock_cover_frac=nan), "lock_cover_frac"),
            (lambda: regions.find_arm_columns(
                np.zeros((400, 100), bool), vote, fig,
                hair_guard=np.zeros((10, 10), bool)),
             "hair_guard")]:
        refused(fn, needle)

    zl = np.zeros((10, 10), int)
    zl[2:8, 2:8] = 1
    lab = np.zeros((10, 10, 3), float)
    lab[:] = [100, 128, 128]
    groups = [{"label": "hair", "proto": (100, 128, 128),
               "members": frozenset({"hair"})}]
    for fn, needle in [
            (lambda: regions.region_mean_colour(
                zl, np.full((10, 10, 3), nan)), "rgb"),
            (lambda: regions.region_mean_colour(
                zl, np.ones((10, 10, 2))), "rgb"),
            (lambda: regions.region_mean_colour(
                np.zeros((0, 0), int), np.ones((0, 0, 3))),
             "labels"),
            (lambda: regions.region_modal_colour(
                zl, np.full((10, 10, 3), nan)), "lab"),
            (lambda: regions.region_modal_colour(
                zl, lab, binw=nan), "binw"),
            (lambda: regions.label_regions(
                zl, np.full((10, 10, 3), nan), groups), "lab"),
            (lambda: regions.label_regions(
                zl, lab, [{**groups[0],
                           "proto": (nan, 128, 128)}]),
             "group proto"),
            (lambda: regions.label_regions(
                zl, lab, groups, min_share=nan), "min_share"),
            (lambda: regions.label_regions(
                zl, lab, groups, match_dist=nan), "match_dist"),
            (lambda: regions.label_regions(zl, lab, "x"),
             "groups"),
            (lambda: regions.label_regions(
                zl, lab, [{"proto": (1, 2, 3)}]), "group"),
            (lambda: regions.label_regions(
                zl, lab, [{**groups[0], "members": frozenset()}]),
             "members"),
            (lambda: regions.label_regions(
                np.full((10, 10), -1), lab, groups), "labels")]:
        refused(fn, needle)

    gray = np.full((100, 100), 200, np.uint8)
    gray[20:80, 20] = gray[20:80, 80] = 0
    gray[20, 20:81] = gray[80, 20:81] = 0
    lab2 = np.zeros((100, 100, 3), float)
    lab2[:] = [100, 128, 128]
    left = np.zeros((100, 100), bool)
    left[30:70, 30:70] = True
    for fn, needle in [
            (lambda: regions.route_leftover_through_zones(
                np.full((100, 100), 2), gray, lab2, groups),
             "leftover"),
            (lambda: regions.route_leftover_through_zones(
                left, gray, lab2, groups, min_px=nan), "min_px"),
            (lambda: regions.route_leftover_through_zones(
                left, gray, lab2, groups, min_share=nan),
             "min_share"),
            (lambda: regions.route_leftover_through_zones(
                left, gray, np.full((100, 100, 3), nan), groups),
             "lab"),
            (lambda: regions.route_leftover_through_zones(
                np.zeros((100, 100), bool),
                np.full((100, 100), nan), lab2, groups), "gray"),
            (lambda: regions.route_leftover_through_zones(
                left, gray, lab2, groups, line_method="x"),
             "line_method"),
            (lambda: regions.route_leftover_through_zones(
                left, gray, lab2, groups, canny_low=90,
                canny_high=20), "canny_low")]:
        refused(fn, needle)

    # Healthy evidence in equivalent spellings still works.
    assert regions.find_arm_zones(
        [{**reg[0], "id": 1.0}], fig)[0]["side"] == "left"
    conf = regions.confirm_arm_zones(
        cand, labels.astype(float), vote.astype(np.uint8), fig)
    assert conf[0]["agreement"] == 1.0
    assert int(regions.emit_arm_layers(
        conf, labels)["arm-l"].sum()) == 2000
    assert regions.label_regions(zl, lab, groups)[1]["family"] \
        == "hair"
    assert regions.label_regions(zl, lab, [])[1]["family"] is None
    routed, _un = regions.route_leftover_through_zones(
        left, gray, lab2, groups)
    assert int(routed["hair"].sum()) == 1600
    routed, unrouted = regions.route_leftover_through_zones(
        np.zeros((100, 100), bool), gray, lab2, groups)
    assert routed == {} and not unrouted.any()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
