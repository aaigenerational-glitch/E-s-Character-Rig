"""Pose-prompted SAM pieces (cycle 5385): prompt building and
capsule constraint, synthetic masks only -- no weights in tests.
Fixture anchors are the cycle 5383 benchmark on John's
schoolgirl; the whole-jacket arm mask shape mirrors the cycle
5385 benchmark failure the capsule constraint fixes.
"""
import numpy as np

from amvcharsplit.pose import gate_anchors, limb_capsules
from amvcharsplit.samprompt import build_prompts, constrain_to_capsule

JOHN = {
    "nose": (66.9, 92.4), "eye-l": (86.4, 76.9),
    "eye-r": (52.3, 82.7), "ear-l": (106.8, 82.7),
    "ear-r": (40.7, 91.4), "shoulder-l": (113.6, 136.2),
    "shoulder-r": (38.7, 136.2), "elbow-l": (124.3, 202.3),
    "elbow-r": (21.2, 202.3), "wrist-l": (79.6, 166.3),
    "wrist-r": (50.4, 166.3), "hip-l": (100.0, 258.7),
    "hip-r": (47.5, 258.7), "knee-l": (92.2, 356.9),
    "knee-r": (57.2, 356.9), "ankle-l": (122.3, 434.7),
    "ankle-r": (60.1, 447.3)}


def test_prompts_cover_missing_pieces():
    prompts = build_prompts(JOHN)
    assert set(prompts) == {"arm-l", "arm-r", "hands",
                            "hand-l", "hand-r",
                            "leg-l", "leg-r"}
    # per-hand box from wrist+forearm geometry (verdict 10):
    # side ~0.9x forearm, centre past the wrist from elbow
    box = prompts["hand-l"]["box"]
    assert box[2] - box[0] > 25
    assert (box[0] + box[2]) / 2 > JOHN["wrist-l"][0] - 30
    # hands positives are the wrists leg-l mislabels
    assert (79.6, 166.3) in prompts["hands"]["pos"]
    # arm negatives include torso centre + other wrist
    assert (50.4, 166.3) in prompts["arm-l"]["neg"]


def test_gated_out_joints_omit_target():
    pts = dict(JOHN)
    del pts["elbow-l"], pts["wrist-l"]
    prompts = build_prompts(pts)
    assert "arm-l" not in prompts
    assert "hands" not in prompts
    assert "arm-r" in prompts


def test_capsule_constraint_cuts_jacket_to_sleeve():
    g = gate_anchors(JOHN, (160, 501))
    caps = limb_capsules(g)
    jacket = np.zeros((501, 160), dtype=bool)
    jacket[130:255, 12:140] = True  # whole-jacket SAM failure
    kept_l, stats_l = constrain_to_capsule(jacket, caps, "arm", "l")
    kept_r, _ = constrain_to_capsule(jacket, caps, "arm", "r")
    assert 0 < stats_l["kept_px"] < stats_l["sam_px"] // 2
    # sleeves are disjoint and on their own sides
    assert not (kept_l & kept_r).any()
    ys, xs = np.nonzero(kept_l)
    assert xs.mean() > 80
    ys, xs = np.nonzero(kept_r)
    assert xs.mean() < 80


def test_constraint_drops_detached_fragment():
    g = gate_anchors(JOHN, (160, 501))
    caps = limb_capsules(g)
    mask = np.zeros((501, 160), dtype=bool)
    mask[150:210, 110:135] = True   # sleeve block
    mask[430:445, 115:130] = True   # leg-capsule fragment
    kept, stats = constrain_to_capsule(mask, caps, "arm", "l")
    assert stats["kept_px"] > 0
    assert not kept[430:445, 115:130].any()


# --- apply stage (cycle 5386): sleeve creation on written layers

def _result_dir(tmp_path, extra_layers=()):
    import json
    import os

    from PIL import Image
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "layers"))
    # jacket donor: navy block x20-140 y130-255 (John anatomy:
    # sleeves ride the jacket section, arms missing)
    jacket = np.zeros((501, 160, 4), dtype=np.uint8)
    jacket[130:255, 20:140, :3] = (30, 40, 90)
    jacket[130:255, 20:140, 3] = 255
    Image.fromarray(jacket).save(
        os.path.join(d, "layers/L001_topwear_piece_01.png"))
    layers = [{"id": "L001", "name": "topwear piece 01",
               "file": "layers/L001_topwear_piece_01.png",
               "kind": "cutout", "z": 81, "parent": "topwear",
               "bbox": [20, 130, 140, 255],
               "pixels": int((jacket[:, :, 3] > 10).sum()),
               "in_composite": True}]
    for i, name in enumerate(extra_layers):
        plate = np.zeros((501, 160, 4), dtype=np.uint8)
        plate[150:210, 110:135, :3] = (240, 200, 170)
        plate[150:210, 110:135, 3] = 255
        fn = f"layers/L{10 + i:03d}_{name}.png"
        Image.fromarray(plate).save(os.path.join(d, fn))
        layers.append({"id": f"L{10 + i:03d}", "name": name,
                       "file": fn, "kind": "cutout", "z": 90,
                       "parent": None, "bbox": [110, 150, 135, 210],
                       "pixels": 1500, "in_composite": True})
    manifest = {"layers": layers,
                "composite_order": [r["name"] for r in layers]}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    source = np.zeros((501, 160, 3), dtype=np.uint8)
    source[130:255, 20:140] = (30, 40, 90)
    return d, source


def _piece(mask):
    return {"mask": mask, "sam_px": int(mask.sum()),
            "capsule_px": int(mask.sum()),
            "kept_px": int(mask.sum()), "pred_iou": 0.9}


def test_apply_creates_missing_sleeves_from_donor(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source = _result_dir(tmp_path)
    mask_l = np.zeros((501, 160), dtype=bool)
    mask_l[140:230, 105:138] = True   # left sleeve in jacket
    mask_r = np.zeros((501, 160), dtype=bool)
    mask_r[140:230, 22:52] = True
    hands = np.zeros((501, 160), dtype=bool)
    hands[160:185, 55:85] = True
    out = apply_sam_prompted(
        d, source, {"anchors": {}},
        pieces={"arm-l": _piece(mask_l),
                "arm-r": _piece(mask_r),
                "hands": _piece(hands)})
    assert out["applied"]
    names = [r["name"] for r in out["created"]]
    # viewer-side sleeve names; hands created since B2
    # (verdict 10, cycle 5393 -- was record-only)
    assert names == ["sleeve-r", "sleeve-l", "hands"]
    # created = moved + 52px sleeve tuck duplicated (not
    # moved) under the hand edge (verdict 10)
    assert out["created_px"] - out["moved_px"] == 52
    m = json.load(open(os.path.join(d, "manifest.json")))
    assert "sleeve-r" in m["composite_order"]
    donor = next(r for r in m["layers"]
                 if r["name"] == "topwear piece 01")
    assert donor["pixels"] == 120 * 125 - out["moved_px"]
    plate = np.array(Image.open(os.path.join(
        d, out["created"][0]["file"])).convert("RGBA"))
    assert (plate[mask_l, 3] == 255).all()
    assert (plate[mask_l, :3] == (30, 40, 90)).all()
    # sleeve clears the donor piece in z, parented to topwear
    assert out["created"][0]["z"] == 82
    assert out["created"][0]["parent"] == "topwear piece 01"


def test_apply_withholds_present_and_hair_mask(tmp_path):
    from amvcharsplit.samprompt import apply_sam_prompted
    d, source = _result_dir(tmp_path, extra_layers=("arm-r",))  # image-right arm
    mask_l = np.zeros((501, 160), dtype=bool)
    mask_l[140:230, 105:138] = True
    # arm-r mask sits on hair/background, no donor claim
    mask_r = np.zeros((501, 160), dtype=bool)
    mask_r[20:120, 10:40] = True
    out = apply_sam_prompted(
        d, source, {"anchors": {}},
        pieces={"arm-l": _piece(mask_l),
                "arm-r": _piece(mask_r)})
    assert not out["applied"]
    assert out["created"] == []
    assert "already present" in \
        out["withheld"]["sleeve-r"]["reasons"][0]
    assert out["withheld"]["sleeve-l"]["reasons"]


def test_apply_withholds_whole_garment_mask(tmp_path):
    from amvcharsplit.samprompt import apply_sam_prompted
    d, source = _result_dir(tmp_path)
    whole = np.zeros((501, 160), dtype=bool)
    whole[130:255, 20:140] = True  # capsule constraint failed
    out = apply_sam_prompted(
        d, source, {"anchors": {}},
        pieces={"arm-l": _piece(whole)})
    assert not out["applied"]
    assert any("whole garment" in r for r in
               out["withheld"]["sleeve-l"]["reasons"])


# --- leg arbitration (cycle 5387): colour-gated bottomwear px

def _leg_result_dir(tmp_path, with_leg=True):
    import json
    import os

    from PIL import Image
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "layers"))
    source = np.zeros((501, 160, 3), dtype=np.uint8)
    source[240:340, 30:130] = (30, 40, 90)       # skirt navy
    source[280:340, 45:70] = (240, 200, 170)     # thigh skin
    source[340:430, 45:70] = (240, 200, 170)     # shin skin
    source[430:460, 45:70] = (30, 40, 90)        # sock navy
    skirt = np.zeros((501, 160, 4), dtype=np.uint8)
    skirt[240:340, 30:130, :3] = source[240:340, 30:130]
    skirt[240:340, 30:130, 3] = 255  # skirt piece claims thigh
    Image.fromarray(skirt).save(
        os.path.join(d, "layers/L001_skirt_piece_01.png"))
    layers = [{"id": "L001", "name": "skirt piece 01",
               "file": "layers/L001_skirt_piece_01.png",
               "kind": "cutout", "z": 70, "parent": "skirt",
               "bbox": [30, 240, 130, 340], "pixels": 10000,
               "in_composite": True}]
    hos = np.zeros((501, 160, 4), dtype=np.uint8)
    hos[430:460, 45:70, :3] = (30, 40, 90)
    hos[430:460, 45:70, 3] = 255
    Image.fromarray(hos).save(
        os.path.join(d, "layers/L002_hosiery-l.png"))
    layers.append({"id": "L002", "name": "hosiery-l",
                   "file": "layers/L002_hosiery-l.png",
                   "kind": "cutout", "z": 45, "parent": None,
                   "bbox": [45, 430, 70, 460], "pixels": 750,
                   "in_composite": True})
    if with_leg:
        leg = np.zeros((501, 160, 4), dtype=np.uint8)
        leg[340:430, 45:70, :3] = (240, 200, 170)
        leg[340:430, 45:70, 3] = 255
        Image.fromarray(leg).save(
            os.path.join(d, "layers/L003_leg-l.png"))
        layers.append({"id": "L003", "name": "leg-l",
                       "file": "layers/L003_leg-l.png",
                       "kind": "cutout", "z": 40,
                       "parent": None,
                       "bbox": [45, 340, 70, 430],
                       "pixels": 2250, "in_composite": True})
    manifest = {"layers": layers,
                "composite_order": [r["name"] for r in layers]}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    mask = np.zeros((501, 160), dtype=bool)
    mask[280:460, 45:70] = True   # SAM leg: thigh+shin+sock
    mask[260:290, 100:125] = True  # skirt-bleed patch (navy)
    return d, source, mask


def test_apply_repairs_fused_leg_from_skirt(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, mask = _leg_result_dir(tmp_path)
    out = apply_sam_prompted(d, source, {"anchors": {}},
                             pieces={"leg-r": _piece(mask)})  # pose-r = image-left
    assert out["applied"] and out["created"] == []
    assert out["repaired"] == [
        {"name": "leg-l", "added_px": 1500,
         "claimed_by": {"skirt piece 01": 1500}}]
    m = json.load(open(os.path.join(d, "manifest.json")))
    by = {r["name"]: r for r in m["layers"]}
    assert by["leg-l"]["pixels"] == 2250 + 1500
    assert by["skirt piece 01"]["pixels"] == 10000 - 1500
    # hosiery sock px in the SAM mask never move
    assert by["hosiery-l"]["pixels"] == 750
    plate = np.array(Image.open(os.path.join(
        d, "layers/L003_leg-l.png")).convert("RGBA"))
    assert (plate[280:340, 45:70, 3] == 255).all()
    assert (plate[430:460, 45:70, 3] == 0).all()


def test_apply_creates_missing_leg(tmp_path):
    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, mask = _leg_result_dir(tmp_path, with_leg=False)
    out = apply_sam_prompted(d, source, {"anchors": {}},
                             pieces={"leg-r": _piece(mask)})  # pose-r = image-left
    assert out["applied"]
    assert [r["name"] for r in out["created"]] == ["leg-l"]
    assert out["created"][0]["pixels"] == 1500
    assert out["created"][0]["z"] == 40


def test_apply_withholds_skirt_coloured_leg_mask(tmp_path):
    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, _ = _leg_result_dir(tmp_path)
    navy = np.zeros((501, 160), dtype=bool)
    navy[245:300, 35:95] = True  # mask is skirt itself
    out = apply_sam_prompted(d, source, {"anchors": {}},
                             pieces={"leg-r": _piece(navy)})
    assert not out["applied"]
    assert out["withheld"]["leg-l"]["reasons"]


def test_apply_evacuates_garment_fused_into_leg(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, mask = _leg_result_dir(tmp_path)
    # leg-l plate also claims a navy skirt block (John leg-r
    # shape: garment fused INTO the leg section)
    source[250:320, 75:110] = (30, 40, 90)
    lp = os.path.join(d, "layers/L003_leg-l.png")
    plate = np.array(Image.open(lp).convert("RGBA"))
    plate[250:320, 75:110, :3] = (30, 40, 90)
    plate[250:320, 75:110, 3] = 255
    Image.fromarray(plate).save(lp)
    out = apply_sam_prompted(
        d, source, {"anchors": {"hip-r": (47.5, 240.0),
                          "knee-r": (57.2, 340.0)}},
        pieces={"leg-r": _piece(mask)})
    assert out["applied"]
    # 300px of the block sits under the SAM skirt-bleed
    # patch (inside mask) but the component touches the
    # skirt receiver along a real border, so it evacuates
    # whole (5389); receiver already claims it, added 0
    assert out["evacuated"] == [
        {"name": "leg-l", "removed_px": 2450,
         "added_px": 0, "to": "skirt piece 01"}]
    m = json.load(open(os.path.join(d, "manifest.json")))
    by = {r["name"]: r for r in m["layers"]}
    # shin + repaired thigh, skirt block gone whole
    assert by["leg-l"]["pixels"] == 2250 + 1500
    assert by["skirt piece 01"]["pixels"] == 10000 - 1500


def test_apply_evacuates_jacket_panel_above_hip(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, mask = _leg_result_dir(tmp_path)
    # jacket piece above the skirt; leg-l plate also claims a
    # navy jacket side panel touching it (John leg-r shape,
    # cycle 5388), a detached navy block, and skin hands
    source[130:240, 30:100] = (30, 40, 90)
    jacket = np.zeros((501, 160, 4), dtype=np.uint8)
    jacket[130:240, 30:90, :3] = (30, 40, 90)
    jacket[130:240, 30:90, 3] = 255
    Image.fromarray(jacket).save(
        os.path.join(d, "layers/L004_topwear_piece_01.png"))
    m = json.load(open(os.path.join(d, "manifest.json")))
    m["layers"].append(
        {"id": "L004", "name": "topwear piece 01",
         "file": "layers/L004_topwear_piece_01.png",
         "kind": "cutout", "z": 81, "parent": "topwear",
         "bbox": [30, 130, 90, 240], "pixels": 6600,
         "in_composite": True})
    m["composite_order"].append("topwear piece 01")
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    lp = os.path.join(d, "layers/L003_leg-l.png")
    plate = np.array(Image.open(lp).convert("RGBA"))
    plate[180:240, 90:100, :3] = (30, 40, 90)   # panel, touches
    plate[180:240, 90:100, 3] = 255
    plate[150:180, 120:140, :3] = (30, 40, 90)  # detached
    plate[150:180, 120:140, 3] = 255
    source[150:180, 120:140] = (30, 40, 90)
    plate[160:200, 45:70, :3] = (240, 200, 170)  # hands skin
    plate[160:200, 45:70, 3] = 255
    source[160:200, 45:70] = (240, 200, 170)
    # hem strip above the hip anchor touching the skirt
    # piece, not the jacket (5389 receiver-by-border)
    plate[225:240, 105:125, :3] = (30, 40, 90)
    plate[225:240, 105:125, 3] = 255
    source[225:240, 105:125] = (30, 40, 90)
    Image.fromarray(plate).save(lp)
    out = apply_sam_prompted(
        d, source,
        {"anchors": {"shoulder-r": (38.7, 130.0),
                     "hip-r": (47.5, 240.0),
                     "knee-r": (57.2, 340.0)}},
        pieces={"leg-r": _piece(mask)})
    assert out["applied"]
    assert {"name": "leg-l", "removed_px": 600,
            "added_px": 600,
            "to": "topwear piece 01"} in out["evacuated"]
    assert {"name": "leg-l", "removed_px": 300,
            "added_px": 300,
            "to": "skirt piece 01"} in out["evacuated"]
    plate = np.array(Image.open(lp).convert("RGBA"))
    assert (plate[180:240, 90:100, 3] == 0).all()    # panel gone
    assert (plate[150:180, 120:140, 3] == 255).all()  # detached stays
    assert (plate[160:200, 45:70, 3] == 255).all()    # hands stay


def test_apply_creates_hosiery_from_sock_fused_in_leg(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, _ = _leg_result_dir(tmp_path)
    # image-right leg-r: shin skin + navy sock fused below
    # knee; hosiery-l exists as pair colour reference,
    # hosiery-r missing (John leg-r shape, cycle 5390)
    source[340:430, 95:120] = (240, 200, 170)
    source[430:460, 95:120] = (30, 40, 90)
    leg = np.zeros((501, 160, 4), dtype=np.uint8)
    leg[340:460, 95:120, :3] = source[340:460, 95:120]
    leg[340:460, 95:120, 3] = 255
    Image.fromarray(leg).save(
        os.path.join(d, "layers/L004_leg-r.png"))
    m = json.load(open(os.path.join(d, "manifest.json")))
    m["layers"].append(
        {"id": "L004", "name": "leg-r",
         "file": "layers/L004_leg-r.png", "kind": "cutout",
         "z": 50, "parent": None, "bbox": [95, 340, 120, 460],
         "pixels": 3000, "in_composite": True})
    m["composite_order"].append("leg-r")
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    mask = np.zeros((501, 160), dtype=bool)
    mask[340:460, 95:120] = True
    out = apply_sam_prompted(
        d, source,
        {"anchors": {"hip-l": (107.0, 240.0),
                     "knee-l": (107.0, 340.0),
                     "ankle-l": (107.0, 460.0)}},
        pieces={"leg-l": _piece(mask)})  # pose-l = image-right
    assert out["applied"]
    assert [r["name"] for r in out["created"]] == ["hosiery-r"]
    assert out["created"][0]["pixels"] == 750
    assert out["created"][0]["parent"] == "leg-r"
    assert out["created"][0]["z"] == 51
    m = json.load(open(os.path.join(d, "manifest.json")))
    by = {r["name"]: r for r in m["layers"]}
    assert by["leg-r"]["pixels"] == 2250       # shin only
    assert by["hosiery-l"]["pixels"] == 750    # pair untouched
    assert "hosiery-r" in m["composite_order"]


def test_apply_moves_sock_strip_from_footwear(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, _ = _leg_result_dir(tmp_path)
    # footwear-l claims lower sock (navy, touching
    # hosiery-l) above a warm brown shoe (John cycle 5391:
    # neutral sock vs warm shoe, colour distance alone
    # would claim the shoe too)
    source[460:480, 45:70] = (30, 40, 90)
    source[480:501, 45:70] = (120, 70, 50)
    foot = np.zeros((501, 160, 4), dtype=np.uint8)
    foot[460:501, 45:70, :3] = source[460:501, 45:70]
    foot[460:501, 45:70, 3] = 255
    Image.fromarray(foot).save(
        os.path.join(d, "layers/L004_footwear-l.png"))
    m = json.load(open(os.path.join(d, "manifest.json")))
    m["layers"].append(
        {"id": "L004", "name": "footwear-l",
         "file": "layers/L004_footwear-l.png",
         "kind": "cutout", "z": 60, "parent": "leg-l",
         "bbox": [45, 460, 70, 501], "pixels": 1025,
         "in_composite": True})
    m["composite_order"].append("footwear-l")
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    mask = np.zeros((501, 160), dtype=bool)
    mask[340:460, 45:70] = True
    out = apply_sam_prompted(
        d, source,
        {"anchors": {"hip-r": (57.0, 240.0),
                     "knee-r": (57.0, 340.0),
                     "ankle-r": (57.0, 475.0)}},
        pieces={"leg-r": _piece(mask)})  # pose-r = image-left
    assert out["applied"]
    assert {"name": "footwear-l", "removed_px": 500,
            "added_px": 500, "to": "hosiery-l"} \
        in out["evacuated"]
    m = json.load(open(os.path.join(d, "manifest.json")))
    by = {r["name"]: r for r in m["layers"]}
    assert by["hosiery-l"]["pixels"] == 1250  # sock whole
    assert by["footwear-l"]["pixels"] == 525  # shoe only


def test_apply_creates_hosiery_from_sock_fused_in_footwear(tmp_path):
    import json
    import os

    from PIL import Image

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source, _ = _leg_result_dir(tmp_path)
    # John cycle 5428 shape: leg-r is shin only (3px sock
    # px), the whole navy sock is fused into footwear-r
    # above the brown shoe, hosiery-r missing, hosiery-l
    # is the pair colour reference.  Hosiery creation
    # searched only the leg and the sock strip only ran
    # when hosiery already existed, so the sock stayed
    # fused with the shoe.
    source[340:430, 95:120] = (240, 200, 170)
    source[430:460, 95:120] = (30, 40, 90)
    source[460:501, 95:120] = (120, 70, 50)
    leg = np.zeros((501, 160, 4), dtype=np.uint8)
    leg[340:430, 95:120, :3] = source[340:430, 95:120]
    leg[340:430, 95:120, 3] = 255
    Image.fromarray(leg).save(
        os.path.join(d, "layers/L004_leg-r.png"))
    foot = np.zeros((501, 160, 4), dtype=np.uint8)
    foot[430:501, 95:120, :3] = source[430:501, 95:120]
    foot[430:501, 95:120, 3] = 255
    Image.fromarray(foot).save(
        os.path.join(d, "layers/L005_footwear-r.png"))
    m = json.load(open(os.path.join(d, "manifest.json")))
    m["layers"].append(
        {"id": "L004", "name": "leg-r",
         "file": "layers/L004_leg-r.png", "kind": "cutout",
         "z": 50, "parent": None, "bbox": [95, 340, 120, 430],
         "pixels": 2250, "in_composite": True})
    m["layers"].append(
        {"id": "L005", "name": "footwear-r",
         "file": "layers/L005_footwear-r.png",
         "kind": "cutout", "z": 70, "parent": "leg-r",
         "bbox": [95, 430, 120, 501], "pixels": 1775,
         "in_composite": True})
    m["composite_order"] += ["leg-r", "footwear-r"]
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    mask = np.zeros((501, 160), dtype=bool)
    mask[340:460, 95:120] = True
    out = apply_sam_prompted(
        d, source,
        {"anchors": {"hip-l": (107.0, 240.0),
                     "knee-l": (107.0, 340.0),
                     "ankle-l": (107.0, 460.0)}},
        pieces={"leg-l": _piece(mask)})  # pose-l = image-right
    assert out["applied"]
    assert [r["name"] for r in out["created"]] == ["hosiery-r"]
    assert out["created"][0]["pixels"] == 750
    assert out["created"][0]["parent"] == "leg-r"
    assert out["created"][0]["claimed_by"] == \
        {"footwear-r": 750}
    m = json.load(open(os.path.join(d, "manifest.json")))
    by = {r["name"]: r for r in m["layers"]}
    assert by["leg-r"]["pixels"] == 2250       # shin untouched
    assert by["footwear-r"]["pixels"] == 1025  # shoe only
    assert by["hosiery-l"]["pixels"] == 750    # pair untouched


# --- B2 hands arbitration (verdict 10, cycle 5393) ---

def _hands_result_dir(tmp_path):
    """John anatomy: clasped hands claimed by leg-l, thigh
    below; jacket donor present, no hands section."""
    import json
    import os

    from PIL import Image
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "layers"))
    source = np.zeros((501, 160, 3), dtype=np.uint8)
    source[130:255, 20:140] = (30, 40, 90)      # jacket navy
    source[150:190, 55:95] = (240, 200, 170)    # clasped hands
    source[150:190, 53:55] = (20, 20, 25)       # hand outline
    source[300:430, 45:70] = (240, 200, 170)    # thigh+shin
    jacket = np.zeros((501, 160, 4), dtype=np.uint8)
    jacket[130:255, 20:140, :3] = source[130:255, 20:140]
    jacket[130:255, 20:140, 3] = 255
    jacket[150:190, 53:95, 3] = 0               # hands not jacket
    Image.fromarray(jacket).save(
        os.path.join(d, "layers/L001_topwear_piece_01.png"))
    leg = np.zeros((501, 160, 4), dtype=np.uint8)
    leg[150:190, 53:95, :3] = source[150:190, 53:95]
    leg[150:190, 53:95, 3] = 255                # hands in leg-l
    leg[300:430, 45:70, :3] = source[300:430, 45:70]
    leg[300:430, 45:70, 3] = 255
    Image.fromarray(leg).save(
        os.path.join(d, "layers/L002_leg-l.png"))
    layers = [
        {"id": "L001", "name": "topwear piece 01",
         "file": "layers/L001_topwear_piece_01.png",
         "kind": "cutout", "z": 81, "parent": "topwear",
         "bbox": [20, 130, 140, 255],
         "pixels": int((jacket[:, :, 3] > 10).sum()),
         "in_composite": True},
        {"id": "L002", "name": "leg-l",
         "file": "layers/L002_leg-l.png",
         "kind": "cutout", "z": 40, "parent": None,
         "bbox": [45, 150, 95, 430],
         "pixels": int((leg[:, :, 3] > 10).sum()),
         "in_composite": True}]
    manifest = {"layers": layers,
                "composite_order": [r["name"] for r in layers]}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return d, source


def test_apply_creates_clasped_hands_out_of_leg(tmp_path):
    import json

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source = _hands_result_dir(tmp_path)
    mask = np.zeros((501, 160), dtype=bool)
    mask[150:190, 55:95] = True          # SAM clasped mass
    g = gate_anchors(JOHN, (160, 501))
    out = apply_sam_prompted(d, source, g,
                             pieces={"hands": _piece(mask)})
    assert out["applied"], out
    assert [r["name"] for r in out["created"]] == ["hands"]
    rec = out["created"][0]
    # hands + 2px outline column travelled; no sleeve tuck
    # (no sleeve section), pivot = wrist midpoint
    assert rec["pixels"] == 40 * 40 + 40 * 2
    assert rec["claimed_by"] == {"leg-l": 40 * 42}
    assert rec["sam_prompted"]["clasped"] is True
    assert set(rec["sam_prompted"]["wrist_nulls"]) == {"l", "r"}
    assert abs(rec["pivot"][0] - 65.0) < 1
    m = json.load(open(d + "/manifest.json"))
    by = {r["name"]: r for r in m["layers"]}
    assert by["leg-l"]["pixels"] == 130 * 25   # thigh only
    assert "hands" in m["composite_order"]


def test_apply_separated_hands_named_by_viewer_side(tmp_path):
    import json

    from amvcharsplit.samprompt import apply_sam_prompted
    d, source = _hands_result_dir(tmp_path)
    # separated: pose hand-l sits image-right, hand-r
    # image-left, wrists far apart (not clasped)
    anchors = dict(JOHN)
    anchors["wrist-l"] = (120.0, 300.0)
    anchors["elbow-l"] = (125.0, 230.0)
    anchors["wrist-r"] = (35.0, 300.0)
    anchors["elbow-r"] = (30.0, 230.0)
    # donor leg-l must claim both masses for the fixture:
    # widen it under the hand blocks via source edit is
    # complex; instead claim from jacket by placing masks
    # inside the jacket block
    anchors["wrist-l"] = (120.0, 200.0)
    anchors["elbow-l"] = (125.0, 150.0)
    anchors["wrist-r"] = (35.0, 200.0)
    anchors["elbow-r"] = (30.0, 150.0)
    ml = np.zeros((501, 160), dtype=bool)
    ml[195:225, 108:132] = True
    mr = np.zeros((501, 160), dtype=bool)
    mr[195:225, 24:48] = True
    out = apply_sam_prompted(
        d, source, {"anchors": anchors},
        pieces={"hand-l": _piece(ml), "hand-r": _piece(mr)})
    assert out["applied"], out
    names = sorted(r["name"] for r in out["created"])
    assert names == ["hands-l", "hands-r"]
    by = {r["name"]: r for r in out["created"]}
    assert by["hands-r"]["pivot"] == [120.0, 200.0]
    assert by["hands-l"]["pivot"] == [35.0, 200.0]
    assert by["hands-l"]["sam_prompted"]["clasped"] is False


def test_apply_withholds_hands_present_and_donor_swallowing(
        tmp_path):
    from amvcharsplit.samprompt import apply_sam_prompted
    d, source = _hands_result_dir(tmp_path)
    # mask = nearly the whole leg-l (hands+thigh): >60% of
    # the donor, must withhold named, nothing created
    mask = np.zeros((501, 160), dtype=bool)
    mask[150:190, 53:95] = True
    mask[300:430, 45:70] = True
    g = gate_anchors(JOHN, (160, 501))
    out = apply_sam_prompted(d, source, g,
                             pieces={"hands": _piece(mask)})
    assert not out["applied"]
    assert "hands" in out["withheld"]
    assert any("donor" in r
               for r in out["withheld"]["hands"]["reasons"])
