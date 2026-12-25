"""Research queue item 1: student hair-mask benchmark.

Fixture replicates the stored pattern that makes a naive union
comparison wrong: a completed hair base overdrawing the face
(deliberate occluded-hair completion) beside cutout front hair.
The candidate visible-hair mask must be judged against cutout
hair only, its face/neck overlap named, and joined/unknown
layers excluded as references.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.maskbench import compare_masks, stored_masks

W, H = 100, 120


def _png(path, blobs):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1 in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = (80, 50, 40, 255)
    img.save(path)


def _result(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", "completed", [(30, 20, 70, 60)], {}),
        ("neck", "cutout", [(42, 60, 58, 80)], {}),
        ("front hair", "cutout", [(25, 5, 75, 25)], {}),
        # Completed overdraw covering the whole face: must not
        # count as visible hair.
        ("hair base", "completed", [(25, 5, 75, 65)], {}),
        ("back hair", "completed", [(20, 5, 80, 90)], {}),
        ("side hair strand 01", "cutout", [(20, 25, 28, 70)], {}),
        # Joined + unknown references are excluded and named.
        ("hair strand 02", "cutout", [(0, 100, 100, 120)],
         {"combined_from": ["hair strand 02", "leg-l"]}),
        ("hair", "cutout", [(0, 90, 100, 100)], {}),
    ]
    layers = []
    for i, (name, kind, blobs, extra) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname, "kind": kind,
                       **extra})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "source": "src.jpg", "layers": layers}, f)
    return d


def test_visible_hair_excludes_completed_overdraw(tmp_path):
    visible, all_hair, ownership, completed, problems, _ = stored_masks(
        _result(str(tmp_path)))
    # front hair 50x20 + strand 8x45, overlap 8x0 (strand starts
    # at y=25, front ends y=25) = 1000 + 360.
    assert int(visible.sum()) == 1360
    assert int(all_hair.sum()) > int(visible.sum())
    # Completed face plate extends under hair by design: it is
    # overdraw territory, not ownership evidence.
    assert set(ownership) == {"neck"}
    assert set(completed) == {"face"}
    assert len(problems) == 2
    assert "joined" in problems[0] and "unknown" in problems[1]


def test_compare_names_face_overlap_and_crop_targets(tmp_path):
    visible, _all, ownership, completed, _p, _m = stored_masks(
        _result(str(tmp_path)))
    candidate = np.zeros((H, W), bool)
    candidate[5:25, 25:75] = True       # exact front hair
    candidate[25:45, 40:60] = True      # steals 20x20 of face
    candidate[100:110, 10:30] = True    # candidate-only blob
    out = compare_masks(candidate, visible, {**ownership, **completed})
    assert out["candidate_only_px"] == 400 + 200
    assert out["stored_only_px"] == 360  # the missed strand
    # 20x20 stolen face + 40x5 where front hair overlays the
    # completed face plate's top band.
    assert out["candidate_overlap"]["face"]["px"] == 600
    assert "neck" not in out["candidate_overlap"]
    assert out["candidate_only_components"][0]["bbox"] == [40, 25, 60, 45]
    assert out["stored_only_components"][0]["bbox"] == [20, 25, 28, 70]
    assert 0 < out["iou"] < 1


def test_unet_candidate_excludes_hair_base_from_visible():
    from amvcharsplit.maskbench import unet_candidate_masks
    cls = np.zeros((H, W), np.uint8)
    cls[5:25, 25:75] = 8      # front hair 1000
    cls[25:70, 20:28] = 1     # back hair 360
    cls[5:65, 30:70] = 7      # hair base overdraw (overwrites
    # part of front hair in argmax, as a real classmap would)
    cls[30:50, 40:60] = 6     # face, inside base rect
    cls[60:80, 42:58] = 2     # neck
    masks = unet_candidate_masks(cls)
    # Visible candidate = remaining front + back, never base.
    # Base rect minus face (20x20) minus neck overlap (5x16).
    assert int(masks["hair_base"].sum()) == 60 * 40 - 400 - 80
    assert int(masks["front+back"].sum()) == (
        int(masks["front"].sum()) + int(masks["back"].sum()))
    assert not (masks["front+back"] & masks["hair_base"]).any()
    assert int(masks["front+back+base"].sum()) == (
        int(masks["front+back"].sum())
        + int(masks["hair_base"].sum()))
    assert int(masks["face"].sum()) == 400
    assert int(masks["neck"].sum()) == 20 * 16
    # Judged like hair_seg: base overdraw is not candidate-only.
    visible = masks["front+back"].copy()
    out = compare_masks(masks["front+back"], visible, {})
    assert out["iou"] == 1.0 and out["candidate_only_px"] == 0


def test_skytnt_silhouette_references_and_prob(tmp_path):
    from amvcharsplit.maskbench import silhouette_masks, skytnt_prob
    d = _result(str(tmp_path))
    # Add a scene plate covering the whole canvas: it is not
    # figure and must not enter either silhouette reference.
    _png(os.path.join(d, "layers", "scene.png"), [(0, 0, W, H)])
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    manifest["layers"].append(
        {"name": "background", "file": "layers/scene.png",
         "kind": "cutout"})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    union_all, union_cutout, problems, _ = silhouette_masks(d)
    # Completed hair base/back hair/face extend the all-union
    # beyond visible cutouts; joined/unknown/scene excluded.
    assert int(union_all.sum()) > int(union_cutout.sum())
    assert not union_all[110, 50]   # joined strand territory
    assert not union_all[95, 50]    # unknown "hair" territory
    assert len(problems) == 3
    assert any("scene" in p for p in problems)

    class FakeSession:
        def get_inputs(self):
            return [type("I", (), {"name": "input_image"})()]

        def run(self, _out, feed):
            x = feed["input_image"]
            assert x.shape == (1, 3, 64, 64)
            # rembg isnet-anime: (x/255 - ImageNet mean) / 1.0;
            # a white frame reads 1-mean per channel.
            assert np.allclose(x[0, :, 0, 0],
                               1 - np.array([0.485, 0.456, 0.406]),
                               atol=1e-6)
            pred = np.zeros((1, 1, 64, 64), np.float32)
            pred[0, 0, :32] = 2.0
            pred[0, 0, 32:] = -2.0
            return [pred]

    rgb = np.full((H, W, 3), 255, np.uint8)
    prob = skytnt_prob(FakeSession(), rgb, size=64)
    assert prob.shape == (H, W)
    assert prob[0, 0] > 0.99 and prob[-1, 0] < 0.01

    class ConstantSession(FakeSession):
        def run(self, _out, feed):
            return [np.ones((1, 1, 64, 64), np.float32)]

    try:
        skytnt_prob(ConstantSession(), rgb, size=64)
    except ValueError as exc:
        assert "constant" in str(exc)
    else:
        raise AssertionError("constant skytnt output not refused")


def test_unet_v2_classes_not_silently_dropped():
    # Queue item 6 step 5: a 20-class classmap's bottomwear/
    # eyewear/headwear px must be censused and maskable --
    # before this, class_px looped the 17 v1 names and the
    # skirt crop vanished from the benchmark report.
    from amvcharsplit.maskbench import (UNET_CLASSES_V2,
                                        unet_candidate_masks)
    assert UNET_CLASSES_V2[17:] == ("bottomwear", "eyewear",
                                    "headwear")
    cls = np.zeros((H, W), np.uint8)
    cls[70:100, 30:70] = 17   # skirt 1200
    cls[35:38, 35:65] = 18    # frames 90
    cls[2:12, 30:70] = 19     # hat 400
    masks = unet_candidate_masks(cls)
    assert int(masks["bottomwear"].sum()) == 1200
    assert int(masks["eyewear"].sum()) == 90
    assert int(masks["headwear"].sum()) == 400
    # v2 ids are never visible hair
    assert not masks["front+back"].any()
