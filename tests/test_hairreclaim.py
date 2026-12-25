"""Queue item 1 adoption + item 3: hair-ownership reclaim.

Fixture replicates the cycle 5352 stored pattern: two-tone
mustard/green hair whose green side lock is the whole
``topwear`` layer (completed, stored colour = source), a
blank skin face plate under the other lock, a cutout neck
(jacket) with a green hair tip inside it, brows inside the
candidate, and a candidate error over a navy skirt.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from amvcharsplit.hairreclaim import (apply_hair_reclaim,
                                       format_summary,
                                       reclaim_plan)

W, H = 120, 160
MUSTARD = (198, 160, 36)
GREEN = (55, 150, 30)
SKIN = (245, 210, 190)
NAVY = (60, 65, 85)


def _fixture(root, leftover=False):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src = np.full((H, W, 3), 255, np.uint8)
    # crown (mustard) + side locks (green) in the source
    src[0:30, 30:90] = MUSTARD
    src[30:90, 10:30] = GREEN      # left lock
    src[30:90, 90:110] = GREEN     # right lock
    src[90:100, 10:30] = GREEN     # lock tip over jacket
    src[90:130, 30:90] = NAVY      # jacket/skirt
    if leftover:
        # cycle 5358 donor fragments beside the left lock:
        # green strand (prob 0.6, under the candidate
        # line), grey patch, low-prob green, brow patch
        src[30:40, 30:36] = GREEN
        src[50:60, 30:36] = (73, 72, 77)
        src[70:80, 30:36] = GREEN
        src[40:44, 40:50] = GREEN
    Image.fromarray(src).save(os.path.join(root, "src.png"))

    def plate(name, kind, z, boxes, colour=None):
        rgba = np.zeros((H, W, 4), np.uint8)
        for x0, y0, x1, y1 in boxes:
            rgba[y0:y1, x0:x1, :3] = \
                colour if colour else src[y0:y1, x0:x1]
            rgba[y0:y1, x0:x1, 3] = 255
        fname = f"layers/{name.replace(' ', '_')}.png"
        Image.fromarray(rgba).save(os.path.join(d, fname))
        ys, xs = np.nonzero(rgba[:, :, 3] > 12)
        return {"id": f"L{z:03d}", "name": name, "file": fname,
                "kind": kind, "z": z,
                "pivot": [float(xs.mean()), float(ys.mean())],
                "parent": None,
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1, int(ys.max()) + 1],
                "pixels": int(len(xs)), "in_composite": True}

    layers = [
        # visible hair is only the mustard crown; the hair
        # base underlay spans both locks (its source colours
        # carry both gradient bands)
        plate("front hair", "cutout", 150, [(30, 0, 90, 30)]),
        plate("hair base", "completed", 140,
              [(10, 30, 30, 90), (90, 30, 110, 90)],
              colour=MUSTARD),
        # left green lock misnamed topwear (completed, but
        # stored colour matches the source: visible mass),
        # plus a real navy garment patch below it
        plate("topwear", "completed", 80,
              [(10, 30, 30, 90), (30, 110, 90, 130)]
              + ([(30, 30, 36, 40), (30, 50, 36, 60),
                  (30, 70, 36, 80), (40, 40, 50, 44)]
                 if leftover else [])),
        # blank face plate under the right lock (skin)
        plate("face", "completed", 90, [(30, 30, 110, 90)],
              colour=SKIN),
        # cutout neck/jacket with the lock tip inside it
        plate("neck", "cutout", 70, [(10, 90, 50, 110)]),
        plate("eyebrow-l", "cutout", 170, [(35, 40, 55, 44)]),
        plate("leg-l", "cutout", 60, [(30, 130, 60, 155)]),
    ]
    # neck plate is navy except the green tip rows
    neck = np.array(Image.open(
        os.path.join(d, "layers/neck.png")).convert("RGBA"))
    neck[90:110, 10:50, :3] = NAVY
    neck[90:100, 10:30, :3] = GREEN
    Image.fromarray(neck).save(os.path.join(d, "layers/neck.png"))
    manifest = {"source": os.path.join(root, "src.png"),
                "canvas": {"width": W, "height": H},
                "layers": layers,
                "composite_order": [l["name"] for l in layers]}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    prob = np.zeros((H, W), np.float32)
    prob[0:30, 30:90] = 0.9        # crown: already hair
    prob[30:100, 10:30] = 0.9      # left lock + neck tip
    prob[30:90, 90:110] = 0.9      # right lock over face
    prob[40:44, 35:55] = 0.9       # brows: feature territory
    prob[110:130, 30:90] = 0.9     # candidate error over navy
    prob[140:144, 35:45] = 0.9     # small off-palette blob
    if leftover:
        prob[30:40, 30:36] = 0.6   # strand under 0.7 line
        prob[50:60, 30:36] = 0.9   # grey patch
        prob[70:80, 30:36] = 0.2   # low-prob green
        prob[40:44, 40:50] = 0.6   # brow territory
    return d, prob


def test_reclaim_plan_arbitration(tmp_path):
    d, prob = _fixture(str(tmp_path))
    plan = reclaim_plan(d, prob)
    assert plan["problems"] == []
    # both gradient ends are major bands
    rgbs = [tuple(b["rgb"]) for b in plan["bands"]]
    assert any(abs(c[0] - MUSTARD[0]) < 40 for c in rgbs)
    assert any(abs(c[1] - GREEN[1]) < 40 for c in rgbs)
    assert plan["withheld"]["already-visible-hair"] == 30 * 60
    assert plan["withheld"]["feature-territory"] == 4 * 20
    # navy candidate error + leg blob are off-palette
    assert plan["withheld"]["off-hair-palette"] >= 20 * 60
    assert len(plan["components"]) == 2
    left, right = plan["components"]
    assert left["px"] == 70 * 20
    assert left["donors"]["topwear"] == 60 * 20
    assert int(left["removals"]["topwear"].sum()) == 60 * 20
    assert int(left["removals"]["neck"].sum()) == 10 * 20
    assert right["px"] == 60 * 20
    # face plate is underlay by design: kept, never removed
    assert right["kept_underlay"]["face"] == 60 * 20
    assert "face" not in right["removals"]


def test_apply_creates_pieces_and_moves_ownership(tmp_path):
    d, prob = _fixture(str(tmp_path))
    summary = apply_hair_reclaim(d, prob)
    assert summary["applied"] and summary["problems"] == []
    names = [r["name"] for r in summary["created"]]
    assert names == ["front hair piece 01",
                     "front hair piece 02"]
    assert summary["removed_px"] == {"topwear": 1200,
                                     "neck": 200}
    assert summary["kept_underlay_px"]["face"] == 1200
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    by_name = {l["name"]: l for l in manifest["layers"]}
    # topwear keeps only its navy garment patch
    assert by_name["topwear"]["pixels"] == 20 * 60
    assert by_name["face"]["pixels"] == 60 * 80
    piece = by_name["front hair piece 01"]
    assert piece["pixels"] == 1400
    assert piece["parent"] == "front hair"
    # Structured donor provenance (cycle 5359): neck-clean
    # judges border contact against pre-reclaim territory.
    assert piece["hair_reclaim_donors"] == {
        "neck": 200, "topwear": 1200}
    assert "front hair piece 01" in manifest["composite_order"]
    rgba = np.array(Image.open(
        os.path.join(d, piece["file"])).convert("RGBA"))
    claimed = rgba[:, :, 3] > 12
    assert claimed.sum() == 1400
    # source colours, green lock
    assert tuple(np.median(rgba[:, :, :3][claimed],
                           axis=0).astype(int)) == GREEN
    assert "reclaimed" in format_summary(summary)


def test_shape_mismatch_applies_nothing(tmp_path):
    d, prob = _fixture(str(tmp_path))
    before = open(os.path.join(d, "manifest.json")).read()
    summary = apply_hair_reclaim(d, prob[:10, :10])
    assert not summary["applied"] and summary["problems"]
    assert open(os.path.join(d, "manifest.json")).read() == before


def test_no_candidate_applies_nothing(tmp_path):
    d, _prob = _fixture(str(tmp_path))
    summary = apply_hair_reclaim(
        d, np.zeros((H, W), np.float32))
    assert not summary["applied"] and summary["created"] == []


def test_bands_recorded_and_qa_arbitration(tmp_path):
    """Cycle 5357: the applied reclaim records the
    reclaimed-colour bands + donor record updates, and
    QA appends the bands as hair prototypes so the
    donor family's leftover-derived prototype cannot
    claim the reclaimed colour (5356: green learned as
    topwear, real locks flagged topwear-coloured)."""
    import inspect

    from amvcharsplit.qa import (_family_shares,
                                 _prototype_groups,
                                 _recorded_reclaim_bands)
    from amvcharsplit.split import split_image, split_sheet

    d, prob = _fixture(str(tmp_path))
    summary = apply_hair_reclaim(d, prob)
    assert summary["applied"]
    # bands are the reclaimed px colours (green locks)
    assert any(abs(b[1] - GREEN[1]) < 40
               for b in summary["bands_rgb"])
    # donor updates for the split pipeline sync
    assert summary["records"]["topwear"]["pixels"] == 20 * 60
    assert summary["records"]["neck"]["pixels"] == \
        20 * 40 - 200
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    assert manifest["hair_reclaim"]["applied"] is True
    bands = _recorded_reclaim_bands(manifest)
    assert bands
    # malformed / unapplied records fall back to None
    assert _recorded_reclaim_bands({}) is None
    assert _recorded_reclaim_bands(
        {"hair_reclaim": {"applied": False,
                          "version": 1,
                          "bands_rgb": [[55, 150, 30]]}}) is None
    assert _recorded_reclaim_bands(
        {"hair_reclaim": {"applied": True, "version": 99,
                          "bands_rgb": [[55, 150, 30]]}}) is None

    # View where the donor leftover is green debris: the
    # topwear prototype learns green, so without bands
    # the green lock reads topwear; with bands, hair.
    def solid(colour, box):
        alpha = np.zeros((H, W), bool)
        rgb = np.zeros((H, W, 3), np.uint8)
        x0, y0, x1, y1 = box
        alpha[y0:y1, x0:x1] = True
        rgb[y0:y1, x0:x1] = colour
        return alpha, rgb

    view = {
        "front hair": solid(MUSTARD, (30, 0, 90, 30)),
        "front hair piece 01": solid(GREEN, (10, 30, 30, 90)),
        "topwear": solid(GREEN, (30, 110, 50, 130)),
        "face": solid(SKIN, (40, 30, 80, 80)),
    }
    alpha, rgb = view["front hair piece 01"]

    def hair_share(groups):
        counts, _unmatched = _family_shares(alpha, rgb, groups)
        total = int(alpha.sum())
        return sum(c for (c, _s), g in zip(counts, groups)
                   if "hair" in g["members"]) / total

    assert hair_share(_prototype_groups(view)) < 0.5
    assert hair_share(_prototype_groups(
        view, recorded_reclaim_bands=bands)) > 0.9

    # behind a flag, default off; sheet splits accept it
    assert inspect.signature(split_image).parameters[
        "clean_hair_reclaim"].default is None
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_hair_reclaim="model.onnx")
    except ValueError as e:
        raise AssertionError(f"clean_hair_reclaim refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    assert '"clean_hair_reclaim"' in inspect.getsource(
        split_sheet)


def test_donor_leftover_joins_touched_piece(tmp_path):
    """Cycle 5358: reclaim runs after the debris stage,
    so the cut fragments donors -- John's topwear was
    left 379px of green strand debris (QA detached-
    debris flag), withheld only by candidate
    fragmentation.  A leftover component with hair
    evidence touching exactly one reclaimed piece joins
    it; grey/low-prob/feature/navy leftovers stay."""
    d, prob = _fixture(str(tmp_path), leftover=True)
    plan = reclaim_plan(d, prob)
    assert [(i["donor"], i["px"]) for i in plan["leftover"]] \
        == [("topwear", 60)]
    assert plan["leftover_withheld"][
        "leftover-off-hair-palette"] == 20 * 60 + 60
    assert plan["leftover_withheld"][
        "leftover-low-probability"] == 60 + 600
    assert plan["leftover_withheld"][
        "leftover-feature-territory"] == 40

    summary = apply_hair_reclaim(d, prob)
    assert summary["applied"] and summary["problems"] == []
    assert summary["leftover_joined_px"] == {"topwear": 60}
    assert summary["removed_px"]["topwear"] == 1200 + 60
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    by_name = {l["name"]: l for l in manifest["layers"]}
    # piece completed by the strand; donor keeps navy
    # garment + grey + low-prob + brow fragments
    assert by_name["front hair piece 01"]["pixels"] == 1460
    assert by_name["topwear"]["pixels"] == 1200 + 60 + 60 + 40
    rgba = np.array(Image.open(os.path.join(
        d, by_name["front hair piece 01"]["file"])
    ).convert("RGBA"))
    assert int((rgba[:, :, 3] > 12).sum()) == 1460
    assert tuple(rgba[35, 33, :3]) == GREEN
    assert manifest["hair_reclaim"][
        "leftover_joined_px"] == {"topwear": 60}


def test_leftover_overlap_counts_union_not_sum(tmp_path):
    """5358 measurement regression: leftover px already
    inside the piece (donor kept as underlay there)
    must not double-count -- manifest pixels equal the
    PNG recount."""
    d, prob = _fixture(str(tmp_path), leftover=True)
    # repaint a strip of the lock in the topwear plate
    # far from source: completed underlay, kept by the
    # reclaim, contiguous with the green strand fragment
    path = os.path.join(d, "layers/topwear.png")
    rgba = np.array(Image.open(path).convert("RGBA"))
    rgba[30:40, 28:30, :3] = NAVY
    Image.fromarray(rgba).save(path)
    summary = apply_hair_reclaim(d, prob)
    assert summary["applied"]
    assert summary["leftover_joined_px"] == {"topwear": 80}
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    by_name = {l["name"]: l for l in manifest["layers"]}
    piece = by_name["front hair piece 01"]
    png = np.array(Image.open(
        os.path.join(d, piece["file"])).convert("RGBA"))
    assert piece["pixels"] == int((png[:, :, 3] > 12).sum()) \
        == 1460
    assert by_name["topwear"]["pixels"] == 1360
