"""Tests for the carve-invariant hair group proto (qa.py, split.py).

The defect (fix loop 2026-11-28 (531/532), measured on the
post-409+528 sheet front view): the post-QA carve strips pale hair
highlights out of the hair layers (they vote skin/topwear), so the
hair group proto derived from the PLANNED post-carve view drops
[174,141,128] -> [167,141,127] -- 4,981 pale px out of the top-40%
pool, 858 dark px in, zero pixels re-coloured -- and borderline
leg-coloured clusters in the hair pieces (piece-04 comps 2-4,
424 px) flip their vote leg -> hair under the shifted ruler, so
the vote-stability guard (426) refuses them. The carve records
its pre-move hair group proto in the manifest provenance ("hair
group proto"); QA prefers it, so the ruler cannot move under the
carve's own side effects, and the guard + the final QA judge by
the same proto the carve judged by. Pure Lab/RGB fixtures on
synthetic masks, no model needed.
Run: python tests/test_hair_group_proto.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit.qa import (  # noqa: E402
    _family_shares, _prototype_groups, _recorded_hair_group_proto)
from amvcharsplit.split import _lab  # noqa: E402

# Target Lab values (OpenCV scale). All tones are near-achromatic
# (chroma < 15) so no second hair proto can ever derive -- the
# groups stay hair / leg / skin+topwear, exactly the 532 geometry.
PALE = np.array([200, 135, 130], dtype=np.float32)   # pale hair highlight
DARK = np.array([170, 135, 130], dtype=np.float32)   # dark hair mass
LEG = np.array([148, 128, 133], dtype=np.float32)    # leg grey
SKIN = np.array([234, 131, 135], dtype=np.float32)   # skin/topwear pale
PROBE = np.array([168, 131, 131], dtype=np.float32)  # borderline leg colour

H, W = 200, 200


def _dist(a, b):
    return float(np.sqrt(((np.asarray(a, dtype=np.float32)
                           - np.asarray(b, dtype=np.float32)) ** 2).sum()))


def _rgb(lab):
    """One RGB triple whose Lab round-trips to `lab` (+/-2)."""
    arr = np.array([[lab]], dtype=np.uint8)
    return tuple(int(v) for v in
                 cv2.cvtColor(arr, cv2.COLOR_Lab2RGB)[0, 0])


def _rect(a, rgb, x0, y0, x1, y1, colour):
    a[y0:y1, x0:x1] = True
    rgb[y0:y1, x0:x1] = colour


def _shift_views():
    """Pre/post pair reproducing the 532 proto shift at fixture
    scale. Pre: back hair is 60% pale highlight (rows 0-119) +
    40% dark mass (rows 120-199), so the pooled modal median --
    the hair group proto -- lands on the pale tone. Post: the
    pale highlight is stripped out of the hair (moved to
    topwear, the carve's action), so the proto drops to the dark
    tone. Leg grey sits between the two hair tones, and the
    probe colour votes leg under the pre proto but hair under
    the post proto -- the 531 vote flip.
    """
    pale, dark = _rgb(PALE), _rgb(DARK)
    leg, skin = _rgb(LEG), _rgb(SKIN)
    probe = _rgb(PROBE)
    views = []
    for post in (False, True):
        hair_a = np.zeros((H, W), bool)
        hair_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        if not post:
            _rect(hair_a, hair_rgb, 0, 0, 80, 120, pale)
        _rect(hair_a, hair_rgb, 0, 120, 80, 200, dark)
        leg_a = np.zeros((H, W), bool)
        leg_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        _rect(leg_a, leg_rgb, 80, 0, 120, 200, leg)
        top_a = np.zeros((H, W), bool)
        top_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        _rect(top_a, top_rgb, 120, 0, 160, 200, skin)
        if post:
            # the stripped highlight lands in topwear
            _rect(top_a, top_rgb, 0, 0, 80, 120, pale)
        face_a = np.zeros((H, W), bool)
        face_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        _rect(face_a, face_rgb, 160, 0, 200, 50, skin)
        views.append({"back hair": (hair_a, hair_rgb),
                      "leg-l": (leg_a, leg_rgb),
                      "topwear": (top_a, top_rgb),
                      "face": (face_a, face_rgb)})
    # a 10x10 probe patch in the borderline leg colour
    probe_a = np.zeros((H, W), bool)
    probe_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    _rect(probe_a, probe_rgb, 0, 0, 10, 10, probe)
    return views[0], views[1], (probe_a, probe_rgb)


def _hair_group(view, **kw):
    groups = _prototype_groups(view, **kw)
    return next(g for g in groups if g["members"] == frozenset({"hair"}))


def _probe_vote(probe, groups):
    per, unmatched = _family_shares(probe[0], probe[1], groups)
    assert unmatched == 0, (per, unmatched)
    best = max(range(len(groups)), key=lambda i: per[i][1])
    assert per[best][1] == 1.0, per
    return groups[best]["members"]


def test_recorded_hair_group_proto_freezes_carve_shift():
    pre, post, probe = _shift_views()
    hair_pre = _hair_group(pre)
    hair_post = _hair_group(post)
    # the shift reproduces: pale -> dark across the strip
    assert _dist(hair_pre["proto"], PALE) < 5.0, hair_pre["proto"]
    assert _dist(hair_post["proto"], DARK) < 5.0, hair_post["proto"]
    assert _dist(hair_pre["proto"], hair_post["proto"]) > 20.0
    # the borderline probe flips leg -> hair under the shift
    assert _probe_vote(probe, _prototype_groups(pre)) \
        == frozenset({"leg"})
    assert _probe_vote(probe, _prototype_groups(post)) \
        == frozenset({"hair"})
    # with the recorded pre-move proto the post view derives the
    # pre proto and the probe votes leg again
    frozen = _prototype_groups(
        post, recorded_hair_group_proto=hair_pre["proto"])
    hair_frozen = next(
        g for g in frozen if g["members"] == frozenset({"hair"}))
    assert _dist(hair_frozen["proto"], hair_pre["proto"]) < 1.0, \
        hair_frozen["proto"]
    assert _probe_vote(probe, frozen) == frozenset({"leg"})


def test_recorded_hair_group_proto_override_is_hair_only():
    # The record replaces the hair-only group's proto; a merged
    # hair+leg group (proto = pooled modal) is untouched -- the
    # override mirrors _hair_group_proto's scope.
    pre, _post, _probe = _shift_views()
    groups = _prototype_groups(
        pre, recorded_hair_group_proto=DARK)
    hair = next(g for g in groups
                if g["members"] == frozenset({"hair"}))
    assert _dist(hair["proto"], DARK) < 5.0, hair["proto"]


def test_recorded_hair_group_proto_absent_and_malformed():
    assert _recorded_hair_group_proto({}) is None
    assert _recorded_hair_group_proto({"provenance": {}}) is None
    assert _recorded_hair_group_proto(
        {"provenance": {"hair group proto": "not json"}}) is None
    assert _recorded_hair_group_proto(
        {"provenance": {"hair group proto": json.dumps(
            {"version": 2, "proto": [174.0, 141.0, 128.0]})}}) is None
    assert _recorded_hair_group_proto(
        {"provenance": {"hair group proto": json.dumps(
            {"version": 1, "proto": None})}}) is None
    assert _recorded_hair_group_proto(
        {"provenance": {"hair group proto": json.dumps(
            {"version": 1, "proto": [174.0, 141.0]})}}) is None
    assert _recorded_hair_group_proto("not a dict") is None
    out = _recorded_hair_group_proto(
        {"provenance": {"hair group proto": json.dumps(
            {"version": 1, "proto": [174.0, 141.0, 128.0]})}})
    assert out is not None and _dist(out, [174, 141, 128]) < 0.01, out


def test_lab_round_trip_sanity():
    # The fixture's RGB colours must actually land near their
    # target Lab values, or the shift assertions above are vacuous.
    for target in (PALE, DARK, LEG, SKIN, PROBE):
        got = _lab(np.tile(np.array(_rgb(target), dtype=np.uint8),
                           (4, 4, 1)))[0, 0]
        assert _dist(got, target) < 5.0, (target, got)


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
