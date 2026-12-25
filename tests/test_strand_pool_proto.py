"""Tests for the strand-pool hair proto (split.py, qa.py).

The defect (fix loop 2026-11-28 (557/558), measured on the stored
full-body output): 'Hair strand 01' sits exactly between the hair
and leg protos -- median Lab [144,128,135], 11.0 from hair [134]
and 9.0 from leg [154] -- so the nearest-proto vote calls 74% of
it leg (25.6% hair share, leg dominant), although it is a slice of
the front-hair mass. The pooled median over ALL strand pixels is
[141,128,136], 4.0 from the strand's dominant cluster: appending it
as a hair proto flips the strand to 99.0% hair / hair dominant and
leaves real legs intact. The fixture reproduces that geometry at
small scale (seeded noise, sigma 1.5): strand 01 ~[145] between
hair [134] and leg [154], strand 02 ~[139], pooled strand median
~[142]. Pure Lab/RGB fixtures on synthetic masks, no model needed.

GUARD (fix loop 2026-11-28 (559/560)): the pool proto is appended
only when it sits nearer a hair-containing pre-append proto than
any non-hair proto (G1, strict <, merged groups count hair-side;
fail closed when either side has no proto). Measured on the
pre-append groups of all three stored outputs (probe_cycle559):
real pools pass (measure 7.0 < 13.0, schoolgirl 18.7 < 43.4,
fix/488 9.1 < 18.0) and fully-leg pools reject (measure 20.0 >
0.0, schoolgirl 130.2 > 2.0, 488 15.5 > 7.3). The tests below
replay those stored-output numbers as fixture group lists.
Run: python tests/test_strand_pool_proto.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit.qa import _family_shares, _prototype_groups  # noqa: E402
from amvcharsplit.split import (  # noqa: E402
    _colour_family_groups, _dominant_family_group,
    _nearest_family_share, _lab, _strand_pool_proto_passes_guard)

H, W = 200, 200
HAIR = np.array([134.0, 128.0, 136.0], dtype=np.float32)
S1 = np.array([145.0, 128.0, 135.0], dtype=np.float32)
S2 = np.array([139.0, 128.0, 136.0], dtype=np.float32)
LEG = np.array([154.0, 128.0, 135.0], dtype=np.float32)
SKIN = np.array([205.0, 138.0, 132.0], dtype=np.float32)
TOP = np.array([236.0, 128.0, 128.0], dtype=np.float32)


def _dist(a, b):
    return float(np.sqrt(((np.asarray(a, dtype=np.float32)
                           - np.asarray(b, dtype=np.float32)) ** 2).sum()))


def _masks():
    m = {}
    m["back hair"] = np.zeros((H, W), bool)
    m["back hair"][:, 0:120] = True
    m["Hair strand 01"] = np.zeros((H, W), bool)
    m["Hair strand 01"][:, 120:140] = True
    m["Hair strand 02"] = np.zeros((H, W), bool)
    m["Hair strand 02"][:, 140:160] = True
    m["leg-l"] = np.zeros((H, W), bool)
    m["leg-l"][:, 160:180] = True
    m["leg-r"] = np.zeros((H, W), bool)
    m["leg-r"][:, 180:190] = True
    m["face"] = np.zeros((H, W), bool)
    m["face"][0:100, 190:200] = True
    m["topwear"] = np.zeros((H, W), bool)
    m["topwear"][100:200, 190:200] = True
    return m


def _build():
    """(lab, masks, fg, precut, rgb_img). Seeded noise, so the
    fixture is deterministic: strand 01 shares ~0.28 hair before
    the fix (measured 0.256 on the real output) and ~0.98 after
    (measured 0.990)."""
    rng = np.random.default_rng(0)
    masks = _masks()
    centres = {"back hair": HAIR, "Hair strand 01": S1,
               "Hair strand 02": S2, "leg-l": LEG, "leg-r": LEG,
               "face": SKIN, "topwear": TOP}
    lab = np.zeros((H, W, 3), dtype=np.float32)
    for nm, mk in masks.items():
        lab[mk] = rng.normal(centres[nm], 1.5,
                             size=(int(mk.sum()), 3)).astype(np.float32)
    lab = np.clip(lab, 0, 255)
    fg = np.zeros((H, W), bool)
    for mk in masks.values():
        fg |= mk
    precut = masks["Hair strand 01"] | masks["Hair strand 02"]
    rgb_img = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2RGB)
    return lab, masks, fg, precut, rgb_img


def _strand_pool_median(lab, masks):
    pool = np.concatenate([lab[masks["Hair strand 01"]],
                           lab[masks["Hair strand 02"]]])
    return np.median(pool, axis=0)


def _added_groups(new, old):
    """Groups in `new` with no (members, proto) match in `old`.
    Dict == cannot be used: protos are ndarrays. The 2.0 match
    line is the recorded-anchors dedup rule: a proto that moved
    by < 2 Lab across the derivation (the QA hair proto shifts
    [134,127,135] -> [134,127,136] when the strands join the
    pool) is the same group, not an added one."""
    return [g for g in new
            if not any(g["members"] == o["members"]
                       and _dist(g["proto"], o["proto"]) < 2.0
                       for o in old)]


def _hair_only_proto(groups):
    return next(g["proto"] for g in groups
                if g["members"] == frozenset({"hair"}))


def _hair_share_qa(alpha, rgb, groups):
    per, _un = _family_shares(alpha, rgb, groups)
    return sum(s for g, (_c, s) in zip(groups, per)
               if "hair" in g["members"])


def test_strand_pool_proto_flips_strand_01_split():
    lab, masks, fg, precut, _rgb = _build()
    old_parts = {k: v for k, v in masks.items()
                 if not k.startswith("Hair strand")}
    old = _colour_family_groups(lab, old_parts, None, precut, fg)
    new = _colour_family_groups(lab, masks, None, precut, fg)
    # Exactly one group is added, and it is the strand-pool proto.
    assert len(new) == len(old) + 1, (len(old), len(new))
    assert len(old) == 4, [sorted(g["members"]) for g in old]
    pool_med = _strand_pool_median(lab, masks)
    added = _added_groups(new, old)
    assert len(added) == 1, added
    assert added[0]["members"] == frozenset({"hair"})
    assert _dist(added[0]["proto"], pool_med) < 3.0, \
        (added[0]["proto"], pool_med)
    # The main hair proto does not move: the strands were never in
    # any pool (_part_family: None), so the old/new difference is
    # purely the appended proto.
    assert _dist(_hair_only_proto(old), _hair_only_proto(new)) < 2.0
    # The defect, then the fix: strand 01 goes leg-dominant /
    # minority-hair to hair-dominant / ~98% hair; strand 02 was
    # already hair; real legs do not move.
    assert _nearest_family_share(lab, masks["Hair strand 01"],
                                 old, "hair") < 0.50
    assert _nearest_family_share(lab, masks["Hair strand 01"],
                                 new, "hair") >= 0.90
    assert _dominant_family_group(lab, masks["Hair strand 01"],
                                  old)["members"] == frozenset({"leg"})
    assert "hair" in _dominant_family_group(
        lab, masks["Hair strand 01"], new)["members"]
    assert _nearest_family_share(lab, masks["Hair strand 02"],
                                 old, "hair") >= 0.90
    for leg in ("leg-l", "leg-r"):
        assert _nearest_family_share(lab, masks[leg],
                                     old, "hair") == 0.0
        assert _nearest_family_share(lab, masks[leg],
                                     new, "hair") == 0.0
        assert _dominant_family_group(lab, masks[leg],
                                      new)["members"] \
            == frozenset({"leg"})


def test_strand_pool_proto_flips_strand_01_qa():
    lab, masks, _fg, _precut, rgb_img = _build()
    lab_rb = _lab(rgb_img)
    old_view = {k: (v, rgb_img.copy()) for k, v in masks.items()
                if not k.startswith("Hair strand")}
    new_view = {k: (v, rgb_img.copy()) for k, v in masks.items()}
    old = _prototype_groups(old_view)
    new = _prototype_groups(new_view)
    # Exactly one group is added: the strand-pool proto, read back
    # through the written RGB (measured [141,128,135] on the real
    # output; the fixture's read-back median is [141,128,135]).
    assert len(new) == len(old) + 1, (len(old), len(new))
    assert len(old) == 4, [sorted(g["members"]) for g in old]
    pool_med = _strand_pool_median(lab_rb, masks)
    added = _added_groups(new, old)
    assert len(added) == 1, added
    assert added[0]["members"] == frozenset({"hair"})
    assert _dist(added[0]["proto"], pool_med) < 3.0, \
        (added[0]["proto"], pool_med)
    # The main hair proto does not move (the strands are a minority
    # of the QA hair pool, so the modal stays on the back hair).
    assert _dist(_hair_only_proto(old), _hair_only_proto(new)) < 2.0
    # The defect, then the fix, through the written RGB.
    a1, r1 = new_view["Hair strand 01"]
    assert _hair_share_qa(a1, r1, old) < 0.50
    assert _hair_share_qa(a1, r1, new) >= 0.90
    assert _dominant_family_group(lab_rb, a1,
                                  old)["members"] == frozenset({"leg"})
    assert "hair" in _dominant_family_group(
        lab_rb, a1, new)["members"]
    for leg in ("leg-l", "leg-r"):
        a, r = new_view[leg]
        assert _hair_share_qa(a, r, old) == 0.0
        assert _hair_share_qa(a, r, new) == 0.0
        assert _dominant_family_group(lab_rb, a,
                                      new)["members"] \
            == frozenset({"leg"})


def test_strand_pool_proto_floor_and_dedup():
    lab, masks, fg, precut, rgb_img = _build()
    # Floor: a 100 px strand pool cannot define a proto.
    tiny = np.zeros((H, W), bool)
    tiny[0:10, 120:130] = True
    tiny_parts = {"back hair": masks["back hair"],
                  "Hair strand 01": tiny,
                  "leg-l": masks["leg-l"],
                  "face": masks["face"],
                  "topwear": masks["topwear"]}
    base_parts = {k: v for k, v in tiny_parts.items()
                  if not k.startswith("Hair strand")}
    assert len(_colour_family_groups(lab, tiny_parts, None, precut, fg)) \
        == len(_colour_family_groups(lab, base_parts, None, precut, fg))
    tiny_view = {k: (v, rgb_img.copy()) for k, v in tiny_parts.items()}
    base_view = {k: (v, rgb_img.copy()) for k, v in base_parts.items()}
    assert len(_prototype_groups(tiny_view)) \
        == len(_prototype_groups(base_view))
    # Dedup: strands already at the hair colour add no proto --
    # the pool median is the hair proto itself.
    same_parts = dict(masks)
    same_parts["Hair strand 01"] = masks["Hair strand 01"]
    same_parts["Hair strand 02"] = masks["Hair strand 02"]
    lab_same = lab.copy()
    lab_same[masks["Hair strand 01"]] = HAIR
    lab_same[masks["Hair strand 02"]] = HAIR
    old_parts = {k: v for k, v in masks.items()
                 if not k.startswith("Hair strand")}
    assert len(_colour_family_groups(lab_same, same_parts, None,
                                     precut, fg)) \
        == len(_colour_family_groups(lab_same, old_parts, None,
                                     precut, fg))


def test_lab_round_trip_sanity():
    # The fixture's RGB colours must actually land near their
    # target Lab values, or the QA-side assertions are vacuous.
    lab, masks, _fg, _precut, rgb_img = _build()
    lab_rb = _lab(rgb_img)
    for nm, centre in (("back hair", HAIR), ("Hair strand 01", S1),
                       ("Hair strand 02", S2), ("leg-l", LEG),
                       ("face", SKIN), ("topwear", TOP)):
        got = np.median(lab_rb[masks[nm]], axis=0)
        assert _dist(got, centre) < 3.0, (nm, got, centre)


# --- G1 guard (560): stored-output group lists, probe_cycle559 ---
# Pre-append groups as printed by the 559 probe (protos rounded
# to 1 decimal); pools are the measured strand-pool medians and
# the fully-leg pool medians from the same probe.

def _mk_groups(spec):
    return [{"label": "/".join(sorted(members)),
             "proto": np.array(p, dtype=np.float32),
             "members": frozenset(members)}
            for p, members in spec]


def _guard_distances(groups, pool):
    dh = min((_dist(pool, g["proto"]) for g in groups
              if "hair" in g["members"]), default=None)
    dn = min((_dist(pool, g["proto"]) for g in groups
              if "hair" not in g["members"]), default=None)
    return dh, dn


MEASURE_GROUPS = _mk_groups([
    ([134.0, 128.0, 136.0], {"footwear", "hair"}),
    ([154.0, 128.0, 135.0], {"leg"}),
    ([203.0, 148.0, 126.0], {"skin"}),
    ([236.0, 128.0, 128.0], {"topwear"}),
    ([75.0, 152.0, 126.0], {"hair"}),
    ([104.5, 140.0, 131.0], {"hair"}),
])
SCHOOLGIRL_GROUPS = _mk_groups([
    ([76.0, 132.0, 116.0], {"bottomwear", "footwear", "topwear"}),
    ([91.0, 142.0, 137.0], {"hair"}),
    ([223.0, 136.0, 142.0], {"leg"}),
    ([209.0, 140.0, 141.0], {"skin"}),
    ([54.0, 147.0, 142.0], {"hair"}),
    ([84.0, 146.0, 141.5], {"hair"}),
])
FIX488_GROUPS = _mk_groups([
    ([236.0, 130.0, 137.0], {"bottomwear", "skin", "topwear"}),
    ([126.0, 128.0, 135.0], {"footwear"}),
    ([153.0, 128.0, 136.0], {"hair", "leg"}),
    ([195.0, 153.0, 126.0], {"hair"}),
    ([174.0, 140.5, 131.0], {"hair"}),
    ([74.0, 154.0, 125.0], {"hair"}),
    ([109.5, 141.0, 130.5], {"hair"}),
])


def test_strand_pool_guard_passes_real_pools():
    cases = [
        (MEASURE_GROUPS, [141.0, 128.0, 136.0], 7.0, 13.0),
        (SCHOOLGIRL_GROUPS, [109.0, 145.0, 141.0], 18.7, 43.4),
        (FIX488_GROUPS, [144.0, 128.0, 135.0], 9.1, 18.0),
    ]
    for groups, pool, exp_hair, exp_non in cases:
        dh, dn = _guard_distances(groups, pool)
        assert abs(dh - exp_hair) < 0.5, (pool, dh, exp_hair)
        assert abs(dn - exp_non) < 0.5, (pool, dn, exp_non)
        assert _strand_pool_proto_passes_guard(groups, pool), \
            (pool, dh, dn)


def test_strand_pool_guard_rejects_leg_pools():
    cases = [
        (MEASURE_GROUPS, [154.0, 128.0, 135.0], 20.0, 0.0),
        (SCHOOLGIRL_GROUPS, [221.0, 136.0, 142.0], 130.2, 2.0),
    ]
    for groups, pool, exp_hair, exp_non in cases:
        dh, dn = _guard_distances(groups, pool)
        assert abs(dh - exp_hair) < 0.5, (pool, dh, exp_hair)
        assert abs(dn - exp_non) < 0.5, (pool, dn, exp_non)
        assert not _strand_pool_proto_passes_guard(groups, pool), \
            (pool, dh, dn)
    # 488 dark-leg pool: the 559 probe prints the pool median
    # rounded to integers ([120,129,133]), so the recomputed
    # distances (16.1 / 6.4) sit within 1.0 of the probe's
    # 15.5 / 7.3; the verdict (reject) is what is asserted.
    dh, dn = _guard_distances(FIX488_GROUPS, [120.0, 129.0, 133.0])
    assert abs(dh - 15.5) < 1.0, (dh, dn)
    assert abs(dn - 7.3) < 1.0, (dh, dn)
    assert dh > dn
    assert not _strand_pool_proto_passes_guard(
        FIX488_GROUPS, [120.0, 129.0, 133.0])


def test_strand_pool_guard_fails_closed_empty_side():
    pool = [141.0, 128.0, 136.0]
    # Hair side only: no non-hair proto to compare against.
    assert not _strand_pool_proto_passes_guard(
        _mk_groups([([134.0, 128.0, 136.0], {"hair"})]), pool)
    # Non-hair side only: no hair proto to be near.
    assert not _strand_pool_proto_passes_guard(
        _mk_groups([([154.0, 128.0, 135.0], {"leg"})]), pool)
    assert not _strand_pool_proto_passes_guard([], pool)


def _leg_strands():
    """Fixture with both strands recoloured to the leg tone: a
    front hair that is ENTIRELY a misassigned leg. The pooled
    median is the leg proto itself, so the guard must reject the
    append on both sides -- the defect stays visible instead of
    being 'fixed' for the wrong reason."""
    lab, masks, fg, precut, _rgb = _build()
    lab_leg = lab.copy()
    for nm in ("Hair strand 01", "Hair strand 02"):
        lab_leg[masks[nm]] = LEG
    return lab_leg, masks, fg, precut


def test_strand_pool_guard_rejects_fully_leg_pool_split():
    lab_leg, masks, fg, precut = _leg_strands()
    old_parts = {k: v for k, v in masks.items()
                 if not k.startswith("Hair strand")}
    base = _colour_family_groups(lab_leg, old_parts, None, precut, fg)
    legged = _colour_family_groups(lab_leg, masks, None, precut, fg)
    assert len(legged) == len(base), (len(base), len(legged))
    assert not any(g["members"] == frozenset({"hair"})
                   and _dist(g["proto"], LEG) < 2.0 for g in legged)
    # The strand still votes leg: the guard refused to launder it.
    assert _nearest_family_share(lab_leg, masks["Hair strand 01"],
                                 legged, "hair") < 0.50
    assert _dominant_family_group(lab_leg, masks["Hair strand 01"],
                                  legged)["members"] \
        == frozenset({"leg"})


def test_strand_pool_guard_rejects_fully_leg_pool_qa():
    lab_leg, masks, _fg, _precut = _leg_strands()
    rgb_leg = cv2.cvtColor(lab_leg.astype(np.uint8),
                           cv2.COLOR_Lab2RGB)
    view = {k: (v, rgb_leg.copy()) for k, v in masks.items()}
    base_view = {k: (v, rgb_leg.copy()) for k, v in masks.items()
                 if not k.startswith("Hair strand")}
    base = _prototype_groups(base_view)
    legged = _prototype_groups(view)
    assert len(legged) == len(base), (len(base), len(legged))
    assert not any(g["members"] == frozenset({"hair"})
                   and _dist(g["proto"], LEG) < 2.0 for g in legged)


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
