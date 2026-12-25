"""Tests for the guarded skin anchor (amvcharsplit/protos.py,
split.py, qa.py).

The defect (fix loop 2026-11-23 (75), measured cycle 74 on
out_full_fix): the face layer is a hollow shell -- median Lab
[114,146,126] (hair-mauve), only 632/6,503 px pale skin -- while
the clean cheek-sample anchor is Lab [236,130,138]. _family_protos
shadowed the passed skin_proto with the face-layer median, so the
audit carved genuine face skin out as "topwear" and QA scored the
arms 96% topwear. The guard (protos._guarded_skin_anchor) keeps
the face median only when it agrees with the clean anchor (within
PROTO_MERGE_DIST); on disagreement it prefers the face layer's
own skin-rule-passing pixels, else the clean anchor. Pure
Lab/RGB fixtures on synthetic masks, no model needed.
Run: python tests/test_skin_anchor.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit.protos import PROTO_MERGE_DIST, _guarded_skin_anchor  # noqa: E402
from amvcharsplit.qa import (  # noqa: E402
    _family_shares, _prototype_groups, _recorded_skin_proto,
    _strict_gates)
from amvcharsplit.split import _family_protos, _lab  # noqa: E402

SHELL = np.array([114, 146, 126], dtype=np.float32)
SKIN = np.array([236, 130, 138], dtype=np.float32)
DRESS = np.array([237, 127, 128], dtype=np.float32)
HAIR = np.array([110, 160, 120], dtype=np.float32)

H, W = 100, 100


def _dist(a, b):
    return float(np.sqrt(((np.asarray(a, dtype=np.float32)
                           - np.asarray(b, dtype=np.float32)) ** 2).sum()))


def _shell_parts():
    """Split-side fixture: shell face (6,500 px: 5,870 hair-mauve +
    630 pale skin), pale arm, white dress. Returns
    (lab, parts, fg, skin_rule_mask)."""
    lab = np.zeros((H, W, 3), dtype=np.float32)
    face = np.zeros((H, W), bool)
    face[0:65, :] = True
    lab[face] = SHELL
    skin_px = np.zeros((H, W), bool)
    skin_px[0:7, 0:90] = True  # 630 px pale skin inside the face
    skin_px &= face
    lab[skin_px] = SKIN
    arm = np.zeros((H, W), bool)
    arm[65:85, :] = True
    lab[arm] = SKIN
    top = np.zeros((H, W), bool)
    top[85:100, :] = True
    lab[top] = DRESS
    parts = {"face": face, "arm-l": arm, "topwear": top}
    return lab, parts, face | arm | top, skin_px


def _shell_view():
    """QA-side fixture: same layout in RGB (shell [134,95,109],
    pale skin [246,230,214], white dress [234,235,234])."""
    def rgb(c):
        return np.tile(np.array(c, dtype=np.uint8), (H, W, 1))
    face_a = np.zeros((H, W), bool)
    face_a[0:65, :] = True
    face_rgb = rgb([134, 95, 109])
    face_rgb[0:7, 0:90] = [246, 230, 214]
    arm_a = np.zeros((H, W), bool)
    arm_a[65:85, :] = True
    arm_rgb = rgb([246, 230, 214])
    top_a = np.zeros((H, W), bool)
    top_a[85:100, :] = True
    top_rgb = rgb([234, 235, 234])
    hair_a = np.zeros((H, W), bool)
    hair_a[0:20, :] = True
    hair_rgb = rgb([200, 90, 120])
    return {"face": (face_a, face_rgb), "arm-l": (arm_a, arm_rgb),
            "topwear": (top_a, top_rgb), "back hair": (hair_a, hair_rgb)}


def _skin_group(view, **kw):
    groups = _prototype_groups(view, **kw)
    return next(g for g in groups if "skin" in g["members"])


# --- the guard itself (protos._guarded_skin_anchor) -------------------

def test_guard_agreement_keeps_recorded_anchor():
    # (508) the agree case now returns the RECORDED anchor, not
    # the face median: the face median is a re-derivation (split
    # reads it off the parts face in source Lab, QA off the
    # written face in completed-image Lab) and the two medians
    # drift -- on the measured schoolgirl the drift is 9.4 Lab,
    # which flips the leg/skin merge and blinds the audit carve
    # to a cluster QA then flags. The cheek anchor is the one
    # skin value both sides already share.
    face_med = np.array([232, 132, 136], dtype=np.float32)
    out = _guarded_skin_anchor(face_med, SKIN)
    assert np.allclose(out, SKIN), out  # 4.9 Lab apart: agree


def test_guard_disagreement_no_vals_uses_clean_anchor():
    out = _guarded_skin_anchor(SHELL, SKIN)
    assert np.allclose(out, SKIN), out


def test_guard_disagreement_vals_median_wins():
    vals = np.tile(SKIN, (100, 1))
    out = _guarded_skin_anchor(SHELL, SKIN, vals)
    assert np.allclose(out, SKIN), out


def test_guard_disagreement_few_vals_uses_clean_anchor():
    vals = np.tile(SKIN, (49, 1))
    out = _guarded_skin_anchor(SHELL, SKIN, vals)
    assert np.allclose(out, SKIN), out


def test_guard_no_clean_anchor_keeps_face_median():
    out = _guarded_skin_anchor(SHELL, None)
    assert np.allclose(out, SHELL), out


def test_guard_vals_overrule_poisoned_clean_anchor():
    # Bangs over the cheek box: the clean anchor is hair, the face
    # is genuinely skin. The face's own skin-rule pixels win.
    vals = np.tile(SKIN, (100, 1))
    out = _guarded_skin_anchor(SKIN, SHELL, vals)
    assert _dist(out, SKIN) < 1.0, out


def test_guard_support_check_prefers_clean_anchor():
    # The REAL shell distribution (measured on out_full_fix): the
    # face layer's skin-rule pixels are a 632 px pale-skin cluster
    # plus a larger mid-tone mauve-pink bulk, so their MEDIAN is a
    # mid-tone blend -- but the pale cluster CONFIRMS the cheek
    # anchor, so the clean anchor wins, not the median.
    mid = np.array([174, 134, 135], dtype=np.float32)
    vals = np.concatenate([np.tile(SKIN, (630, 1)),
                           np.tile(mid, (2000, 1))])
    assert _dist(np.median(vals, axis=0), mid) < 1.0  # median is mid
    out = _guarded_skin_anchor(SHELL, SKIN, vals)
    assert np.allclose(out, SKIN), out


def test_guard_no_support_falls_back_to_vals_median():
    # Same mid-tone bulk but NO pale cluster near the clean anchor:
    # the cheek sample has no support in the face layer, so the
    # skin-rule pixels' own median is the anchor.
    mid = np.array([174, 134, 135], dtype=np.float32)
    vals = np.tile(mid, (2000, 1))
    out = _guarded_skin_anchor(SHELL, SKIN, vals)
    assert np.allclose(out, mid), out


# --- split side (_family_protos) --------------------------------------

def test_split_shell_face_prefers_skin_rule_median():
    lab, parts, fg, mask = _shell_parts()
    protos, anchors, _ = _family_protos(
        lab, parts, None, None, fg, skin_proto=SKIN,
        skin_rule_mask=mask)
    assert _dist(protos["skin"], SKIN) < 1.0, protos["skin"]
    assert np.allclose(anchors["skin"], protos["skin"])


def test_split_shell_face_no_mask_falls_back_to_cheek_anchor():
    lab, parts, fg, _mask = _shell_parts()
    protos, _anchors, _ = _family_protos(
        lab, parts, None, None, fg, skin_proto=SKIN)
    assert np.allclose(protos["skin"], SKIN), protos["skin"]


def test_split_genuine_skin_face_keeps_recorded_anchor():
    lab, parts, fg, _mask = _shell_parts()
    # Genuine skin face: all pale, median 4.9 Lab from the anchor.
    lab[parts["face"]] = np.array([232, 132, 136], dtype=np.float32)
    protos, _anchors, _ = _family_protos(
        lab, parts, None, None, fg, skin_proto=SKIN)
    # (508) the agree case returns the recorded anchor (see the
    # guard test above); the split and QA then judge by the same
    # skin proto.
    assert np.allclose(protos["skin"], SKIN), protos["skin"]


def test_split_no_clean_anchor_keeps_face_median():
    lab, parts, fg, mask = _shell_parts()
    protos, _anchors, _ = _family_protos(
        lab, parts, None, None, fg, skin_rule_mask=mask)
    assert np.allclose(protos["skin"], SHELL), protos["skin"]


def test_split_poisoned_cheek_anchor_overruled_by_face_skin():
    lab, parts, fg, _mask = _shell_parts()
    lab[parts["face"]] = SKIN  # face genuinely skin throughout
    mask = parts["face"].copy()
    protos, _anchors, _ = _family_protos(
        lab, parts, None, None, fg, skin_proto=SHELL,
        skin_rule_mask=mask)
    assert _dist(protos["skin"], SKIN) < 1.0, protos["skin"]


# --- QA side (_prototype_groups + _recorded_skin_proto) ---------------

def test_qa_shell_face_prefers_recorded_skin_proto():
    view = _shell_view()
    skin_g = _skin_group(view, recorded_skin_proto=SKIN)
    assert _dist(skin_g["proto"], SKIN) < 5.0, skin_g["proto"]


def test_qa_shell_face_no_record_keeps_face_median():
    view = _shell_view()
    skin_g = _skin_group(view)
    assert _dist(skin_g["proto"], SHELL) < 5.0, skin_g["proto"]


def test_qa_agreeing_record_keeps_recorded_anchor():
    view = _shell_view()
    # Genuine skin face: all pale; the recorded anchor agrees.
    face_a, _rgb = view["face"]
    view["face"] = (face_a, np.tile(
        np.array([246, 230, 214], dtype=np.uint8), (H, W, 1)))
    # (508) the agree case returns the recorded anchor; here the
    # face median IS the anchor's colour, so the proto is SKIN
    # either way -- the assertion pins the recorded value.
    skin_g = _skin_group(view, recorded_skin_proto=SKIN)
    assert np.allclose(skin_g["proto"], SKIN), skin_g["proto"]


def test_recorded_skin_proto_valid():
    man = {"provenance": {"skin proto": json.dumps(
        {"version": 1, "proto": [236.0, 130.0, 138.0]})}}
    out = _recorded_skin_proto(man)
    assert out is not None and np.allclose(out, SKIN), out


# --- QA side: no face/neck layer (fix loop 2026-11-28 (529)) ---------
# Measured on the sheet front view (out_sheet_fix, f14ee1b): no face
# and no neck layer exist, so the skin pool is the two arm layers --
# and arm-l IS the misassigned legs (45,610 px of tights columns),
# so the pooled modal median lands on the tights grey
# [148,128,133] and every tights pixel inside a hair piece votes
# "skin" (piece 04: 26% skin, 930+450 px clusters). After 409+528
# move the columns out, the pool median moves to [163,134,131]
# and the vote worsens to 66%, tripping the carve's over-half
# guard (0 px selected). The split's recorded cheek-sample anchor
# is the clean skin measurement, so the no-face branch reuses the
# cycle-75 guard with the pool's own skin-rule pixels as support
# (710 of them sit within family distance of the recorded
# [234,131,135] on the measured view).

TIGHTS = np.array([148., 128., 133.])
LIGHT_HAIR = np.array([174., 141., 128.])


def _no_face_view():
    """No-face view: arms are tights grey (the poisoned pool) with
    a 100 px pale-skin patch in arm-l (the support); a back-hair
    piece holds a 30% tights block (the defect pattern). RGB values
    are exact Lab->RGB round-trips (cv2)."""
    import cv2

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    layers = {}
    al = np.zeros((H, W), bool)
    al[50:100, 0:50] = True
    rgb[al] = _rgb(TIGHTS)
    rgb[50:60, 0:10] = [246, 230, 214]  # pale skin support patch
    layers["arm-l"] = al
    ar = np.zeros((H, W), bool)
    ar[50:100, 50:100] = True
    rgb[ar] = _rgb(TIGHTS)
    layers["arm-r"] = ar
    bh = np.zeros((H, W), bool)
    bh[0:50, 0:100] = True
    rgb[bh] = _rgb(LIGHT_HAIR)
    layers["back hair"] = bh
    pc = np.zeros((H, W), bool)
    pc[0:30, 60:100] = True
    rgb[pc] = _rgb(LIGHT_HAIR)
    rgb[21:30, 60:100] = _rgb(TIGHTS)  # 360/1200 px tights block
    layers["back hair piece 04"] = pc
    tw = np.zeros((H, W), bool)
    tw[30:50, 0:100] = True
    rgb[tw] = _rgb(DRESS)
    layers["topwear"] = tw
    return {n: (m, rgb.copy()) for n, m in layers.items()}


def test_qa_no_face_recorded_skin_proto_beats_poisoned_pool():
    view = _no_face_view()
    # Control: no record -- the old behaviour, the pooled modal
    # median lands on the tights grey.
    skin_g = _skin_group(view)
    assert _dist(skin_g["proto"], TIGHTS) < 6.0, skin_g["proto"]
    # With the record: the skin group keeps the cheek anchor.
    skin_g = _skin_group(view, recorded_skin_proto=SKIN)
    assert _dist(skin_g["proto"], SKIN) < 5.0, skin_g["proto"]


def test_qa_no_face_tights_block_stops_voting_skin():
    view = _no_face_view()
    groups_old = _prototype_groups(view)
    per, _u = _family_shares(
        view["back hair piece 04"][0], view["back hair piece 04"][1],
        groups_old)
    skin_old = sum(s for g, (_c, s) in zip(groups_old, per)
                   if "skin" in g["members"])
    assert skin_old > 0.25, (skin_old, per)  # the defect reproduces
    groups = _prototype_groups(view, recorded_skin_proto=SKIN)
    per, _u = _family_shares(
        view["back hair piece 04"][0], view["back hair piece 04"][1],
        groups)
    skin_new = sum(s for g, (_c, s) in zip(groups, per)
                   if "skin" in g["members"])
    assert skin_new == 0.0, (skin_new, per)


def test_qa_no_face_poisoned_record_overruled_by_pool_support():
    # Bangs over the cheek box: the recorded anchor is hair-mauve,
    # but the pool's own skin-rule pixels support genuine pale
    # skin, so the guard returns their median -- not the poison.
    view = _no_face_view()
    skin_g = _skin_group(view, recorded_skin_proto=SHELL)
    assert _dist(skin_g["proto"], SKIN) < 5.0, skin_g["proto"]
    assert _dist(skin_g["proto"], SHELL) > 42.0, skin_g["proto"]


def test_recorded_skin_proto_absent_and_malformed():
    assert _recorded_skin_proto({}) is None
    assert _recorded_skin_proto({"provenance": {}}) is None
    assert _recorded_skin_proto(
        {"provenance": {"skin proto": "not json"}}) is None
    assert _recorded_skin_proto(
        {"provenance": {"skin proto": json.dumps(
            {"version": 2, "proto": [236.0, 130.0, 138.0]})}}) is None
    assert _recorded_skin_proto(
        {"provenance": {"skin proto": json.dumps(
            {"version": 1, "proto": None})}}) is None
    assert _recorded_skin_proto("not a dict") is None


# --- (508) schoolgirl leg/skin proto-confusion -----------------------
# Measured on out_school_measure (cycle 486 fresh split): the face
# holds a 1,163 px leg-coloured cluster (23% of the plate) that is
# genuine face skin -- the source median under it is [243,211,191],
# 32% of its pixels byte-identical to the source -- but QA flags
# it because the face-median skin proto [209,140,141] sits 14.6
# Lab from the leg proto [223,136,142] while the recorded cheek
# anchor [218,137,142] sits 5.1 from it: the 9.4 Lab wobble
# between the two skin derivations flips the leg/skin merge, so
# the audit's groups merge them (the cluster is skin) while QA's
# keep them apart (the cluster flags). The fix is the guard's
# agree case returning the recorded anchor -- the one skin value
# both sides share -- so both derivations merge leg+skin and the
# false-positive flag clears. RGB values below are the exact
# Lab->RGB round-trips of the measured schoolgirl protos
# (verified: Lab->RGB->Lab is exact for each).
SG_FACE_MED = np.array([209, 140, 141], dtype=np.float32)
SG_CHEEK = np.array([218, 137, 142], dtype=np.float32)
SG_LEG = np.array([223, 136, 142], dtype=np.float32)
SG_CLUSTER = np.array([225, 136, 142], dtype=np.float32)
SG_HAIR = np.array([91, 142, 137], dtype=np.float32)
SG_TOPWEAR = np.array([76, 132, 116], dtype=np.float32)

SG_RGB = {
    "face": [235, 195, 180],     # SG_FACE_MED
    "cluster": [247, 215, 195],  # SG_CLUSTER
    "leg": [245, 213, 193],      # SG_LEG
    "hair": [110, 75, 70],       # SG_HAIR
    "topwear": [67, 69, 89],     # SG_TOPWEAR
}


def test_guard_agreement_schoolgirl_geometry_keeps_anchor():
    # Exact schoolgirl values: face median 9.4 Lab from the cheek
    # anchor (agree), leg proto 5.1 from the anchor but 14.6 from
    # the median. The guard must return the anchor -- returning
    # the median is what flips the merge.
    assert abs(_dist(SG_FACE_MED, SG_CHEEK) - 9.4) < 0.2
    assert abs(_dist(SG_LEG, SG_CHEEK) - 5.1) < 0.2
    assert abs(_dist(SG_LEG, SG_FACE_MED) - 14.6) < 0.2
    out = _guarded_skin_anchor(SG_FACE_MED, SG_CHEEK)
    assert np.allclose(out, SG_CHEEK), out


def _schoolgirl_face_view(patch_rgb):
    """100x100 view mirroring the schoolgirl: face mostly
    face-median skin with a coherent 40x40 (1,600 px, 16%) patch
    in the lower face, a leg layer in the leg tone, plus hair and
    topwear so every family has a pool."""
    def rgb(c):
        return np.tile(np.array(c, dtype=np.uint8), (H, W, 1))
    face_a = np.ones((H, W), bool)
    face_rgb = rgb(SG_RGB["face"])
    face_rgb[40:80, 30:70] = patch_rgb
    leg_a = np.zeros((H, W), bool)
    leg_a[60:100, 70:100] = True
    top_a = np.zeros((H, W), bool)
    top_a[50:100, 20:60] = True
    hair_a = np.zeros((H, W), bool)
    hair_a[0:30, :] = True
    return {"face": (face_a, face_rgb),
            "leg-l": (leg_a, rgb(SG_RGB["leg"])),
            "topwear": (top_a, rgb(SG_RGB["topwear"])),
            "back hair": (hair_a, rgb(SG_RGB["hair"]))}


def test_qa_face_leg_cluster_is_skin_when_leg_skin_merge():
    # The defect: with the recorded cheek anchor, leg+skin merge
    # and the face's leg-toned lower skin is NOT a foreign cluster.
    view = _schoolgirl_face_view(SG_RGB["cluster"])
    fails, _warns = _strict_gates(
        view, facing="front", recorded_skin_proto=SG_CHEEK)
    assert not any("face contains leg-coloured cluster" in f
                   for f in fails), fails


def test_qa_face_hair_cluster_still_flags_when_leg_skin_merge():
    # Control: the merge must not hide REAL contamination -- a
    # hair-coloured patch in the same face still flags, pre- and
    # post-fix alike (hair merges with nothing here).
    view = _schoolgirl_face_view(SG_RGB["hair"])
    fails, _warns = _strict_gates(
        view, facing="front", recorded_skin_proto=SG_CHEEK)
    assert any("face contains hair-coloured cluster" in f
               for f in fails), fails


if __name__ == "__main__":
    import traceback
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    failed = 0
    for name in names:
        try:
            globals()[name]()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(names) - failed}/{len(names)} passed")
    sys.exit(1 if failed else 0)
