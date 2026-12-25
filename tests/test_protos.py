"""Tests for amvcharsplit.protos -- the shared colour-prototype
primitives (fix-loop cycle 48, 2026-11-23).

Step 1 of the shared-proto-module design: split.py, qa.py and
regions.py each carried their own copy of the dominant-cluster
median (and their own FAMILY_LAB_DIST / PROTO_MERGE_DIST). The
copies agreed by inspection, but nothing enforced it -- and the
audit/carve vs QA proto drift measured in cycles 41/46 is exactly
the failure mode a second copy invites. These tests pin the shared
implementation and the sharing itself: the defect pattern is a pool
half contamination, where a plain median lands on a colour that
belongs to no family.
"""

import numpy as np

from amvcharsplit import protos, qa, regions
from amvcharsplit import split as partsplit


def test_modal_median_returns_dominant_cluster_not_plain_median():
    # 50 px hair [140,130,128] + 50 px leg [200,170,160]: the pool is
    # HALF contamination, exactly where a plain median breaks -- it
    # lands between the clusters (L 170, a 150, b 144: no family's
    # colour). The modal median must return the hair cluster (the
    # lexicographically-first largest bin on the tie).
    hair = np.tile(np.array([140.0, 130.0, 128.0], dtype=np.float32),
                   (50, 1))
    leg = np.tile(np.array([200.0, 170.0, 160.0], dtype=np.float32),
                  (50, 1))
    pool = np.concatenate([hair, leg], axis=0)
    got = protos._modal_median(pool)
    assert got is not None
    assert np.allclose(got, [140.0, 130.0, 128.0])
    plain = np.median(pool, axis=0)
    assert np.allclose(plain, [170.0, 150.0, 144.0])
    assert not np.allclose(got, plain)


def test_modal_median_empty_pool_is_none():
    assert protos._modal_median(np.zeros((0, 3), dtype=np.float32)) is None
    sel, share = protos._dominant_bin(np.zeros((0, 3), dtype=np.float32))
    assert len(sel) == 0 and share == 0.0


def test_dominant_bin_share_is_dominant_fraction():
    hair = np.tile(np.array([140.0, 130.0, 128.0], dtype=np.float32),
                   (60, 1))
    leg = np.tile(np.array([200.0, 170.0, 160.0], dtype=np.float32),
                  (40, 1))
    pool = np.concatenate([hair, leg], axis=0)
    _sel, share = protos._dominant_bin(pool)
    assert share == 0.6


def test_lab_dist_values_and_shape():
    lab = np.array([[[100.0, 128.0, 128.0], [110.0, 128.0, 128.0]],
                    [[100.0, 138.0, 128.0], [100.0, 128.0, 118.0]]],
                   dtype=np.float32)
    d = protos._lab_dist(lab, np.array([100.0, 128.0, 128.0],
                                       dtype=np.float32))
    assert d.shape == (2, 2)
    assert np.allclose(d, [[0.0, 10.0], [10.0, 10.0]])


def test_all_three_modules_share_the_same_implementation():
    # The point of the move: one implementation, not three copies
    # that can drift. Module attributes must be the same objects.
    assert partsplit._modal_median is protos._modal_median
    assert qa._modal_median is protos._modal_median
    assert regions._modal_median is protos._modal_median
    assert partsplit._lab_dist is protos._lab_dist
    # qa no longer imports _dominant_bin directly (cycle 49: the
    # dominant-bin call lives inside protos._merge_protos, which qa
    # calls) -- the sharing assertion for that helper moved to
    # test_merge_protos_is_shared_by_split_and_qa.
    assert partsplit.FAMILY_LAB_DIST == qa.FAMILY_LAB_DIST \
        == regions.FAMILY_LAB_DIST == 42.0
    assert partsplit.PROTO_MERGE_DIST == qa.PROTO_MERGE_DIST == 12.0


def test_modal_median_matches_old_regions_float64_version():
    # regions.py used to cast to float64 before binning; the shared
    # version does not. On integer-valued OpenCV Lab (the only input
    # in practice) the binning must agree exactly.
    rng = np.random.default_rng(48)
    pool = rng.integers(0, 256, size=(500, 3)).astype(np.float32)

    def _old_regions_modal_median(vals, binw=10.0):
        if len(vals) == 0:
            return None
        k = np.floor(np.asarray(vals, dtype=np.float64)
                     / binw).astype(np.int32)
        order = np.lexsort((k[:, 2], k[:, 1], k[:, 0]))
        ks = k[order]
        diff = np.any(ks[1:] != ks[:-1], axis=1)
        starts = np.concatenate(([0], np.nonzero(diff)[0] + 1))
        sizes = np.diff(np.concatenate((starts, [len(ks)])))
        best = int(starts[int(sizes.argmax())])
        sel = np.asarray(vals)[order[best:best + int(sizes.max())]]
        return np.median(sel, axis=0)

    got = protos._modal_median(pool)
    old = _old_regions_modal_median(pool)
    assert got is not None and old is not None
    assert np.allclose(got, old)


# --- cycle 49: _merge_protos, the shared split/QA merge rule --------
# Measured divergence on out_full_fix: split merged hair on its
# top-40% anchor [130,147,126] (21.4 Lab from footwear, separate)
# while QA merged on the pooled modal [135,128,136] (9.1 Lab,
# merged). The audit judged by groups QA would not build.

def _lab_pool(colours, counts):
    """Stacked Lab pool from (colour, count) pairs."""
    return np.concatenate([
        np.tile(np.array(c, dtype=np.float32), (n, 1))
        for c, n in zip(colours, counts)], axis=0)


def test_merge_protos_hair_uses_pooled_modal_when_confident():
    # Hair anchor A is the judgement proto, but the pool is 60% B:
    # the merge proto must be the pooled modal B, not the anchor.
    a = [130.0, 147.0, 126.0]
    b = [135.0, 128.0, 136.0]
    protos_in = {"hair": np.array(a, dtype=np.float32),
                 "footwear": np.array(b, dtype=np.float32)}
    fam_vals = {"hair": [_lab_pool([b, a], [60, 40])],
                "footwear": [_lab_pool([b], [100])]}
    merge = protos._merge_protos(protos_in, {}, fam_vals)
    assert np.allclose(merge["hair"], b)
    assert np.allclose(merge["footwear"], b)


def test_merge_protos_hair_falls_back_to_anchor_when_diffuse():
    # Six colours at ~17% each: no bin dominates, so the pooled
    # modal is noise and the merge proto must be the anchor.
    a = [130.0, 147.0, 126.0]
    cols = [[130.0, 147.0, 126.0], [135.0, 128.0, 136.0],
            [150.0, 120.0, 130.0], [120.0, 160.0, 120.0],
            [180.0, 140.0, 140.0], [100.0, 130.0, 150.0]]
    protos_in = {"hair": np.array(a, dtype=np.float32)}
    fam_vals = {"hair": [_lab_pool(cols, [10] * 6)]}
    merge = protos._merge_protos(protos_in, {}, fam_vals)
    assert np.allclose(merge["hair"], a)


def test_merge_protos_skin_keeps_anchor_and_others_pass_through():
    skin_anchor = [114.0, 146.0, 126.0]
    skin_modal = [200.0, 130.0, 130.0]  # poisoned pool modal
    topwear = [143.0, 143.0, 129.0]
    protos_in = {"skin": np.array(skin_anchor, dtype=np.float32),
                 "topwear": np.array(topwear, dtype=np.float32)}
    fam_vals = {"skin": [_lab_pool([skin_modal, skin_anchor], [80, 20])],
                "topwear": [_lab_pool([topwear], [100])]}
    merge = protos._merge_protos(
        protos_in, {"skin": np.array(skin_anchor, dtype=np.float32)},
        fam_vals)
    assert np.allclose(merge["skin"], skin_anchor)
    assert np.allclose(merge["topwear"], topwear)


def test_merge_protos_is_shared_by_split_and_qa():
    assert partsplit._merge_protos is protos._merge_protos
    assert qa._merge_protos is protos._merge_protos
    assert qa.MERGE_MODAL_MIN_SHARE == protos.MERGE_MODAL_MIN_SHARE == 0.20


def test_colour_family_groups_merges_hair_with_footwear_on_modal():
    # End-to-end on the measured out_full_fix geometry: the hair
    # pool is 40% anchor colour A (top of the figure) + 60% grey B
    # (below), footwear is grey B. The anchor sits 22.0 Lab from
    # footwear (separate under the old split rule); the pooled modal
    # is B itself (0 Lab -- merge). Split must now merge them, the
    # way QA already does on the real output.
    h, w = 100, 100
    a = np.array([130.0, 147.0, 126.0], dtype=np.float32)
    b = np.array([135.0, 128.0, 136.0], dtype=np.float32)
    lab = np.zeros((h, w, 3), dtype=np.float32)
    lab[:40] = a
    lab[40:] = b
    fg = np.ones((h, w), dtype=bool)
    hair_mask = np.ones((h, w), dtype=bool)
    footwear_mask = np.zeros((h, w), dtype=bool)
    footwear_mask[40:] = True
    groups = partsplit._colour_family_groups(
        lab, {"back hair": hair_mask, "footwear-l": footwear_mask},
        None, None, fg)
    merged = {g["members"] for g in groups}
    assert frozenset({"hair", "footwear"}) in merged
    # And the anchor alone would NOT have merged them (the defect):
    assert float(np.sqrt(((a - b) ** 2).sum())) > 12.0


def test_footwear_pool_is_hair_measured_back_view():
    # Fix loop 2026-11-26 (418): the stored cycle-403 sheet back
    # view -- the footwear pool is 96.9% above the top-40% cut
    # (22,508 px of locks + 704 px of boot), its modal the lock
    # brown [175,130,129], 18.9 Lab from the hair proto
    # [170,148,126]. Both conditions hold: the pool is hair.
    assert protos._footwear_pool_is_hair(
        np.array([175.0, 130.0, 129.0], dtype=np.float32),
        np.array([170.0, 148.0, 126.0], dtype=np.float32),
        0.969)
    # Genuine boots: the same colours, but the pool sits at the
    # feet (0.000 above the cut on the sheet side view and the
    # full-body) -- the position condition alone saves them.
    assert not protos._footwear_pool_is_hair(
        np.array([175.0, 130.0, 129.0], dtype=np.float32),
        np.array([170.0, 148.0, 126.0], dtype=np.float32),
        0.0)
    # Colour alone cannot separate them: the full-body boots sit
    # 9.1 Lab from the hair proto (the cycle-414 merged case) --
    # but at 0.000 above the cut the guard still does not fire.
    assert not protos._footwear_pool_is_hair(
        np.array([125.0, 128.0, 135.0], dtype=np.float32),
        np.array([134.0, 128.0, 136.0], dtype=np.float32),
        0.0)


def test_footwear_pool_is_hair_needs_both_conditions():
    # Top-heavy but the wrong colour: full-body topwear is 0.887
    # above the cut but 101 Lab from hair; side skin is 1.000
    # above the cut but 78 Lab from hair -- the colour condition
    # saves both. (The guard itself is footwear-only; the helper
    # is the colour+position predicate either caller uses.)
    assert not protos._footwear_pool_is_hair(
        np.array([235.0, 130.0, 137.0], dtype=np.float32),
        np.array([134.0, 128.0, 136.0], dtype=np.float32),
        0.887)
    # The threshold itself: 0.80 fires, just below does not.
    assert protos._footwear_pool_is_hair(
        np.array([175.0, 130.0, 129.0], dtype=np.float32),
        np.array([170.0, 148.0, 126.0], dtype=np.float32),
        0.80)
    assert not protos._footwear_pool_is_hair(
        np.array([175.0, 130.0, 129.0], dtype=np.float32),
        np.array([170.0, 148.0, 126.0], dtype=np.float32),
        0.79)
    # No hair modal: nothing to compare against, fails closed.
    assert not protos._footwear_pool_is_hair(
        np.array([175.0, 130.0, 129.0], dtype=np.float32),
        None, 0.969)
    assert not protos._footwear_pool_is_hair(
        None,
        np.array([170.0, 148.0, 126.0], dtype=np.float32),
        0.969)


def _hair_pool_two_tone():
    # A diffuse hair pool: six tones 20+ Lab apart, 100 px each --
    # no 10-unit bin holds more than 1/6 of the pool, under the
    # 0.20 line. The anchor is the measured back-view value.
    tones = [[170.0, 148.0, 126.0], [200.0, 140.0, 130.0],
             [130.0, 160.0, 120.0], [210.0, 150.0, 140.0],
             [150.0, 130.0, 150.0], [185.0, 170.0, 110.0]]
    return np.concatenate(
        [np.tile(np.array(t, dtype=np.float32), (100, 1))
         for t in tones], axis=0)


def test_hair_group_proto_falls_back_to_anchor_on_weak_modal():
    # Fix loop 2026-11-26 (419): the stored sheet back view's hair
    # pool modal share is 0.085 after the late carve (0.123 before),
    # and the modal median jumps [170,148,126] -> [204,145,126]
    # while the top-40% anchor barely moves -- so the after-groups
    # vote 2,583 lock pixels leg and the rehomed locks ship as leg
    # clusters inside the hair layers. A weak modal means the anchor
    # is the group proto.
    pool = _hair_pool_two_tone()
    _sel, share = protos._dominant_bin(pool)
    assert share < protos.MERGE_MODAL_MIN_SHARE
    fam_vals = {"hair": [pool]}
    protos_d = {"hair": np.array([170.0, 148.0, 126.0],
                                 dtype=np.float32)}
    got = protos._hair_group_proto(fam_vals, protos_d)
    assert got is not None
    assert np.allclose(got, [170.0, 148.0, 126.0])


def test_hair_group_proto_keeps_modal_on_confident_pool():
    # The full-body hair pool holds 0.290 in its modal bin: the
    # modal median stands, so the long-hair case the anchor rule
    # was written for is unchanged (the anchor would score its
    # dark back-hair mass 97% leg).
    pool = np.concatenate([
        np.tile(np.array([134.0, 128.0, 136.0], dtype=np.float32),
                (800, 1)),
        np.tile(np.array([200.0, 150.0, 130.0], dtype=np.float32),
                (200, 1))], axis=0)
    _sel, share = protos._dominant_bin(pool)
    assert share >= protos.MERGE_MODAL_MIN_SHARE
    fam_vals = {"hair": [pool]}
    protos_d = {"hair": np.array([143.0, 147.0, 127.0],
                                 dtype=np.float32)}
    assert protos._hair_group_proto(fam_vals, protos_d) is None


def test_hair_group_proto_fails_closed_without_pool_or_anchor():
    pool = _hair_pool_two_tone()
    assert protos._hair_group_proto({}, {"hair": np.array(
        [170.0, 148.0, 126.0], dtype=np.float32)}) is None
    assert protos._hair_group_proto({"hair": [pool]}, {}) is None
    assert protos._hair_group_proto({"leg": [pool]}, {"hair": np.array(
        [170.0, 148.0, 126.0], dtype=np.float32)}) is None


def test_hair_group_proto_boundary_share_keeps_modal():
    # Exactly at the line the modal stands: the fallback fires
    # only strictly below it, the same boundary _merge_protos uses.
    tones = [[170.0, 148.0, 126.0], [200.0, 140.0, 130.0],
             [130.0, 160.0, 120.0], [210.0, 150.0, 140.0],
             [150.0, 130.0, 150.0]]
    pool = np.concatenate(
        [np.tile(np.array(t, dtype=np.float32), (100, 1))
         for t in tones], axis=0)
    _sel, share = protos._dominant_bin(pool)
    assert share == protos.MERGE_MODAL_MIN_SHARE
    fam_vals = {"hair": [pool]}
    protos_d = {"hair": np.array([170.0, 148.0, 126.0],
                                 dtype=np.float32)}
    assert protos._hair_group_proto(fam_vals, protos_d) is None


def test_hair_group_proto_is_shared_by_split_and_qa():
    # Same-groups rule (cycle 48): the split-time derivation and
    # strict QA must judge by the same groups, so the helper lives
    # once in protos and both callers use that object.
    assert qa._hair_group_proto is protos._hair_group_proto
    assert partsplit._hair_group_proto is protos._hair_group_proto


def test_unusable_evidence_named_not_certified():
    # Cycle 5214: these primitives are the shared split/QA ruler,
    # so malformed evidence must not silently become a NaN proto
    # (every distance test against NaN is False) or fire a guard.
    import pytest
    pool = np.tile(np.array([140.0, 130.0, 128.0], dtype=np.float32),
                   (60, 1))
    nan_pool = pool.copy()
    nan_pool[:40] = np.nan
    # A NaN/inf-majority pool used to modal-median to [nan]*3.
    for bad in (None, [[140, 130, 128]] * 5, np.array([140.0, 130, 128]),
                np.zeros((2, 2, 3)), np.zeros((5, 2)),
                np.zeros((5, 4)), np.ones((5, 3), dtype=bool),
                nan_pool, 5.0):
        with pytest.raises(ValueError):
            protos._modal_median(bad)
        with pytest.raises(ValueError):
            protos._dominant_bin(bad)
    for bad_bw in (0, -10, float("nan"), float("inf"), "10", None, True):
        with pytest.raises(ValueError):
            protos._modal_median(pool, binw=bad_bw)
    lab = np.zeros((2, 2, 3), dtype=np.float32)
    for bad_lab, bad_proto in ((lab, 5.0), (lab, [1, 2]),
                               (lab, [np.nan, 0, 0]),
                               (np.zeros((2, 3)), [0, 0, 0]),
                               (None, [0, 0, 0])):
        with pytest.raises(ValueError):
            protos._lab_dist(bad_lab, bad_proto)
    # A NaN share used to slip past nan < 0.80 and fire the
    # footwear guard, dropping the family on no evidence.
    foot = np.array([175.0, 130.0, 129.0], dtype=np.float32)
    hair = np.array([170.0, 148.0, 126.0], dtype=np.float32)
    for bad_share in (float("nan"), 1.5, -1, "0.9", True):
        assert not protos._footwear_pool_is_hair(foot, hair, bad_share)
    assert not protos._footwear_pool_is_hair(
        [np.nan, 130, 129], hair, 0.969)
    assert protos._footwear_pool_is_hair(foot, hair, 0.969)
    # Merge/hair-group: NaN pools and protos refused, empty hair
    # pool fails closed instead of crashing on concatenate.
    with pytest.raises(ValueError):
        protos._merge_protos({"hair": hair}, {}, {"hair": [nan_pool]})
    with pytest.raises(ValueError):
        protos._merge_protos({"topwear": None}, {}, {})
    with pytest.raises(ValueError):
        protos._merge_protos({"skin": hair},
                             {"skin": [np.nan, 0, 0]}, {})
    with pytest.raises(ValueError):
        protos._merge_protos([], {}, {})
    assert protos._hair_group_proto({"hair": []},
                                    {"hair": hair}) is None
    with pytest.raises(ValueError):
        protos._hair_group_proto({"hair": [nan_pool]},
                                 {"hair": hair})
    # Skin anchor: unusable clean/support degrade to the fallback,
    # never to a NaN skin proto; neither side usable refuses.
    face = np.array([114.0, 146.0, 126.0], dtype=np.float32)
    clean = np.array([236.0, 130.0, 138.0], dtype=np.float32)
    assert np.allclose(
        protos._guarded_skin_anchor(
            face, clean, np.tile(np.array([np.nan] * 3), (60, 1))),
        clean)
    assert np.allclose(
        protos._guarded_skin_anchor(face, [np.nan, 130, 138]), face)
    assert np.allclose(
        protos._guarded_skin_anchor(None, clean), clean)
    with pytest.raises(ValueError):
        protos._guarded_skin_anchor([np.nan, 146, 126], None)
    # Healthy behaviour unchanged.
    assert np.allclose(protos._modal_median(pool), [140.0, 130.0, 128.0])
