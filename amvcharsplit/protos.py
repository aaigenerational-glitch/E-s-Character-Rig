"""Shared colour-prototype primitives for split.py, qa.py, regions.py.

Fix-loop step 1 (2026-11-23, cycle 48) of the shared-proto-module
design: the audit/carve in split.py and strict QA in qa.py must judge
a pixel by the SAME prototype groups -- cycles 39-47 measured, one
direction after another, that they do not (the carve's hair vote vs
QA's skin vote in the pale-pink zone, cycle 41; the audit's merged
groups vs QA's groups on the neck, cycle 46). Reconciling the group
DERIVATION is the remaining landing candidate; this module is its
first slice -- the duplicated pure helpers, moved here verbatim so
all three callers share one implementation and one set of numbers.

BEHAVIOUR-IDENTICAL move by design: _modal_median here is qa.py's
_dominant_bin + median (split.py's inline copy and regions.py's
float64 copy computed the same dominant-bin median; Lab inputs are
integer-valued OpenCV Lab, exact in either precision, so the
binning agrees). No flag count changes -- the next slices move the
group derivation itself (_family_protos / _prototype_groups) here.

Step 2 (2026-11-23, cycle 49): _merge_protos -- the merge-proto
selection both callers share. This one DOES change split behaviour:
split merged hair on its top-40% anchor while QA merged on the
pooled modal; the audit now merges the way QA does.
"""

import math

import numpy as np


# Unusable-evidence contract (fix loop 2026-12-16, cycle 5214):
# these primitives are the shared ruler split and QA judge by, so
# a malformed pool/proto must never silently become a NaN
# prototype (every distance comparison against NaN is False, so
# the family quietly stops matching anything) or certify a guard.
# Measured before the fix: a NaN-majority pool's modal median was
# [nan, nan, nan], a NaN above-cut share made
# _footwear_pool_is_hair fire (nan < 0.80 is False) and drop the
# footwear family, an empty hair pool list crashed
# _hair_group_proto on concatenate, and a NaN skin-rule pool made
# _guarded_skin_anchor return a NaN skin proto. Core evidence
# (pools, protos being returned, bin width) is refused with a
# named ValueError; auxiliary evidence with a documented
# fail-closed/fallback path (footwear guard, clean skin anchor,
# skin-rule support) degrades to that path instead. Healthy
# inputs are byte-identical.
def _check_pool(vals, name="pool"):
    if not isinstance(vals, np.ndarray) or vals.ndim != 2 \
            or vals.shape[1] != 3 or vals.dtype.kind not in "iuf" \
            or not np.isfinite(vals).all():
        raise ValueError(
            f"{name} must be a finite numeric (N, 3) Lab pool, "
            f"got {type(vals).__name__} "
            f"{getattr(vals, 'shape', None)} "
            f"{getattr(vals, 'dtype', None)}")
    return vals


def _proto_ok(proto):
    if isinstance(proto, np.ndarray):
        return proto.shape == (3,) and proto.dtype.kind in "iuf" \
            and bool(np.isfinite(proto).all())
    if isinstance(proto, (list, tuple)) and len(proto) == 3:
        return all(isinstance(x, (int, float))
                   and not isinstance(x, bool)
                   and math.isfinite(x) for x in proto)
    return False


def _check_proto(proto, name="proto"):
    if not _proto_ok(proto):
        raise ValueError(
            f"{name} must be three finite Lab numbers, "
            f"got {proto!r:.80}")
    return proto


def _check_binw(binw):
    if isinstance(binw, bool) \
            or not isinstance(binw, (int, float)) \
            or not math.isfinite(binw) or binw <= 0:
        raise ValueError(
            f"binw must be a positive finite number, got {binw!r}")
    return binw


# QA Gate 1's thresholds, shared so split-time judgements and
# strict-QA judgements agree (a strand dropped at split time must be
# one QA would flag, and vice versa).
FAMILY_LAB_DIST = 42.0    # Lab distance that counts as "same family"
PROTO_MERGE_DIST = 12.0   # prototypes closer than this are ONE family
# A family's pooled modal median is only trusted as its merge colour
# when the dominant colour bin actually dominates the pool (loop
# cycle, 2026-11-22 (27)): measured confident pools hold 41-71% in
# their modal bin, diffuse sheet-front pools only 6-8%.
MERGE_MODAL_MIN_SHARE = 0.20

# Footwear-pool poison line (fix loop 2026-11-26 (418)): a footwear
# colour pool that lives (almost) entirely in the figure's top 40%
# cannot be boots -- footwear lives at the feet -- so its modal is
# hair that was claimed as footwear, and the footwear prototype it
# defines is circular: the locks vote for the family their own
# colour defines. Measured on the stored cycle-403 sheet back view:
# the footwear pool is 96.9% above the cut (22,508 px of locks +
# 704 px of boot), its modal the lock brown [175,130,129], 18.9 Lab
# from the hair proto -- while genuine footwear pools sit at 0.000
# above the cut (sheet side view, full-body). Colour alone cannot
# separate them: the full-body boots sit 9.1 Lab from the hair
# proto (the cycle-414 merged case), so the position condition is
# what saves genuine boots, and the colour condition is what saves
# top-heavy non-footwear families (full-body topwear is 0.887 above
# the cut but 101 Lab from hair; side skin is 1.000 above the cut
# but 78 Lab from hair). Both conditions must hold, and the guard
# is footwear-only: no other family has a feet-only position prior.
FOOTWEAR_TOP_POISON_SHARE = 0.80


def _footwear_pool_is_hair(foot_modal, hair_modal, above_cut_share):
    """True when a footwear colour pool is really hair, not boots.

    foot_modal / hair_modal are the pooled modal medians of the two
    families; above_cut_share is the fraction of the footwear pool
    sitting above the figure's top-40% cut. Fires only when the
    pool is overwhelmingly high AND its modal sits within family
    distance of the hair modal -- either condition alone is a
    genuine case (brown boots near hair in colour, topwear/skin
    high in position). With no hair modal there is nothing to
    compare against, so the guard fails closed.
    """
    if foot_modal is None or hair_modal is None:
        return False
    # Fail closed on unusable evidence too: a NaN share used to
    # slip past the threshold test (nan < 0.80 is False) and fire
    # the guard, dropping the footwear family on no evidence.
    if not _proto_ok(foot_modal) or not _proto_ok(hair_modal) \
            or isinstance(above_cut_share, bool) \
            or not isinstance(above_cut_share, (int, float)) \
            or not math.isfinite(above_cut_share) \
            or not 0.0 <= above_cut_share <= 1.0:
        return False
    if above_cut_share < FOOTWEAR_TOP_POISON_SHARE:
        return False
    d = float(np.sqrt(((np.asarray(foot_modal, dtype=np.float32)
                        - np.asarray(hair_modal, dtype=np.float32))
                       ** 2).sum()))
    return d < FAMILY_LAB_DIST


def _lab_dist(lab, proto_lab):
    """Euclidean Lab distance of an (H, W, 3) Lab image to a proto."""
    if not isinstance(lab, np.ndarray) or lab.ndim != 3 \
            or lab.shape[2] != 3 or lab.dtype.kind not in "iuf" \
            or not np.isfinite(lab).all():
        raise ValueError(
            f"lab must be a finite numeric (H, W, 3) Lab image, "
            f"got {type(lab).__name__} "
            f"{getattr(lab, 'shape', None)} "
            f"{getattr(lab, 'dtype', None)}")
    _check_proto(proto_lab, "proto_lab")
    return np.sqrt(((lab - proto_lab) ** 2).sum(axis=2))


def _dominant_bin(vals, binw=10.0):
    """(pixels, share) of the largest 10-unit Lab bin in a pool.

    The dominant colour cluster: contamination lives in other bins,
    tens of Lab units away. Share is the bin's fraction of the pool
    -- a small share means the pool is diffuse and its modal is
    noise, not the family's colour (loop cycle, 2026-11-22 (27)).
    """
    _check_pool(vals)
    _check_binw(binw)
    if len(vals) == 0:
        return vals[:0], 0.0
    k = np.floor(vals / binw).astype(np.int32)
    order = np.lexsort((k[:, 2], k[:, 1], k[:, 0]))
    ks = k[order]
    diff = np.any(ks[1:] != ks[:-1], axis=1)
    starts = np.concatenate(([0], np.nonzero(diff)[0] + 1))
    sizes = np.diff(np.concatenate((starts, [len(ks)])))
    best = int(starts[int(sizes.argmax())])
    sel = vals[order[best:best + int(sizes.max())]]
    return sel, float(sizes.max()) / len(vals)


def _modal_median(vals, binw=10.0):
    """Median of the DOMINANT colour cluster in a Lab pixel pool.

    A plain median over a family's pooled pixels breaks exactly when
    it matters most: if half the "hair" pool is a redrawn leg, the
    median lands on a mauve-grey that is neither hair nor leg. The
    dominant cluster (largest 10-unit Lab bin) is the family's real
    colour -- contamination lives in other bins, tens of Lab units
    away.
    """
    _check_pool(vals)
    _check_binw(binw)
    if len(vals) == 0:
        return None
    sel, _share = _dominant_bin(vals, binw)
    return np.median(sel, axis=0)


def _merge_protos(protos, anchor_protos, fam_vals):
    """The prototype each family is MERGED by (shared split/QA rule).

    Two families merge when their merge protos sit within
    PROTO_MERGE_DIST: colour cannot tell them apart. The merge proto
    is NOT always the family's judgement proto:

    - skin keeps its face anchor (a pooled skin modal is poisonable
      -- loop cycle, 2026-11-21 (3));
    - hair merges on its POOLED MODAL median, not its top-40%
      anchor, when the modal bin holds >= MERGE_MODAL_MIN_SHARE of
      the pool -- the anchor flips 9.0 -> 23.8 Lab from the footwear
      proto when ~1,000 pink px join the top pool (measured
      full-body carve, cycle 27), splitting a group whose pooled
      modal never moved, while a diffuse pool's modal is noise and
      falls back to the anchor;
    - every other family merges on its (modal-median) proto.

    Split used to merge on the anchor proto for hair while QA merged
    on the pooled modal (cycle 49 probe, out_full_fix: split kept
    hair separate from footwear at 21.4 Lab while QA merged them at
    9.1 Lab -- the audit judged by groups QA would not build). Both
    callers now share this function, so the merge decision agrees
    given the same pools; the pools themselves still differ
    (pre-audit parts vs written layers).
    """
    for _name, _d in (("protos", protos),
                      ("anchor_protos", anchor_protos),
                      ("fam_vals", fam_vals)):
        if not isinstance(_d, dict):
            raise ValueError(
                f"{_name} must be a dict, "
                f"got {type(_d).__name__}")
    merge = {}
    for f, proto in protos.items():
        _check_proto(proto, f"protos[{f!r}]")
        if f == "skin" and f in anchor_protos:
            merge[f] = _check_proto(anchor_protos[f],
                                    "anchor_protos['skin']")
        elif f == "hair":
            pool = None
            if f in fam_vals and fam_vals[f]:
                if not isinstance(fam_vals[f], (list, tuple)):
                    raise ValueError(
                        "fam_vals['hair'] must be a list of Lab "
                        f"pools, got {type(fam_vals[f]).__name__}")
                pool = np.concatenate(
                    [_check_pool(p, "fam_vals['hair'] pool")
                     for p in fam_vals[f]])
            modal = _modal_median(pool) if pool is not None else None
            _sel, share = _dominant_bin(pool) if pool is not None \
                else (None, 0.0)
            if modal is not None and share >= MERGE_MODAL_MIN_SHARE:
                merge[f] = modal
            else:
                merge[f] = proto
        else:
            merge[f] = proto
    return merge


def _hair_group_proto(fam_vals, protos):
    """Group prototype for a hair-only group (shared split/QA rule).

    Fix loop 2026-11-26 (419): the pooled modal median is the hair
    group prototype ONLY when its dominant bin actually dominates
    the pool -- the same trust rule _merge_protos already applies
    to the merge proto. Measured on the stored cycle-403 sheet back
    view: the hair pool's modal share is 0.123 before the late
    carve and 0.085 after it (both under the 0.20 line), and the
    modal median jumps [170,148,126] -> [204,145,126] across the
    carve while the top-40% anchor median barely moves
    ([170,148,126] -> [170,145,126]). The plan homes 21,047 of
    the 22,508 lock pixels to hair under the before-groups; QA's
    after-groups vote 2,583 of them leg, so the rehomed locks ship
    as leg clusters inside the hair layers (strand 03 1,699 px,
    hair base 2,201 px). With a weak modal the anchor is the proto,
    so the after-groups carry [170,145,126] and the locks keep
    voting hair. A confident modal (>= 0.20 share -- measured
    full-body 0.290) keeps the modal median, so the long-hair
    full-body case the anchor rule was written for is unchanged.
    Merged groups (hair + another family) do not use this: their
    proto stays the modal median of the concatenated pools.
    Returns the anchor proto when the fallback fires, else None.
    """
    for _name, _d in (("fam_vals", fam_vals), ("protos", protos)):
        if not isinstance(_d, dict):
            raise ValueError(
                f"{_name} must be a dict, "
                f"got {type(_d).__name__}")
    if "hair" not in fam_vals or "hair" not in protos:
        return None
    if not isinstance(fam_vals["hair"], (list, tuple)):
        raise ValueError(
            "fam_vals['hair'] must be a list of Lab pools, "
            f"got {type(fam_vals['hair']).__name__}")
    if not fam_vals["hair"]:
        # No pool at all: fail closed like a missing pool (this
        # used to crash on concatenate, unlike _merge_protos).
        return None
    pool = np.concatenate(
        [_check_pool(p, "fam_vals['hair'] pool")
         for p in fam_vals["hair"]])
    _sel, share = _dominant_bin(pool)
    if share >= MERGE_MODAL_MIN_SHARE:
        return None
    return _check_proto(protos["hair"], "protos['hair']")


def _guarded_skin_anchor(face_median, clean_proto, skin_rule_vals=None):
    """Skin prototype when the face layer's median may be a shell.

    Loop cycle, 2026-11-23 (75): the face layer is a hollow shell
    (bangs + eyes + jaw outline, skin interior transparent) on the
    measured full-body split -- its median Lab is hair-mauve
    [114,146,126], 123.6 Lab from the clean cheek-sample anchor
    [236,130,138], and that poisoned median becomes the skin
    prototype: the audit then carves genuine face skin out of the
    face plate as "topwear" and QA scores the arms 96% topwear.
    "The face IS skin" is true only when the face layer actually
    holds skin.

    - clean_proto None: no clean anchor exists; keep the face
      median (unchanged behaviour -- every pre-fix caller).
    - face median within PROTO_MERGE_DIST of the clean anchor: the
      two derivations agree the face is skin; keep the CLEAN
      anchor (loop cycle, 2026-11-27 (508)). The face median is a
      re-derivation -- the split reads it off the parts face in
      source Lab, QA off the written face in completed-image Lab
      -- and the two medians drift: on the measured schoolgirl
      split the face median [209,140,141] sits 9.4 Lab from the
      cheek anchor [218,137,142], and the leg proto [223,136,142]
      sits 5.1 from the anchor but 14.6 from the median, so the
      leg/skin merge flips with the derivation -- the audit's
      groups merge them (the face's 1,163 px lower-face skin is
      skin) while QA's keep them apart (the same pixels flag as
      a leg cluster), and the face audit's carve is blind to a
      cluster QA then flags. The cheek anchor is the one skin
      value both sides already share (the split records it, QA
      reads it back), so returning it in the agree case makes the
      two derivations judge by the SAME skin proto, which is
      what the merge rule needs: a 9.4 Lab wobble must not flip
      a merge. The shell protection is untouched -- it lives in
      the disagree branch below.
    - they disagree (the shell condition): the face layer's own
      skin-rule-passing pixels decide WHICH anchor to trust, by a
      SUPPORT check, not by their median. Their median is a
      mid-tone blend on the real shell (measured [174,134,135]:
      the 632 pale skin px plus the shell's lighter mauve-pink
      tones, which also pass the HSV rule) -- using it as the
      anchor leaves the arms flagged topwear and the face's pale
      skin voting topwear. Instead: when >= 50 of those pixels sit
      within FAMILY_LAB_DIST of the clean anchor, the face layer
      itself confirms the cheek sample and the clean anchor wins;
      when (nearly) none do, the cheek sample has no support in
      the face layer -- e.g. bangs over the cheek box poisoned it
      -- and the skin-rule pixels' median (genuine face skin) is
      the anchor. With no skin-rule values at all, the clean
      anchor is the only skin evidence and wins.
    """
    # Unusable evidence (cycle 5214): an unusable clean anchor is
    # no anchor (the recorded-proto readers already fall back the
    # same way), unusable skin-rule values are no support, and an
    # unusable face median leaves the clean anchor as the only
    # skin evidence. With neither side usable there is no skin
    # proto to return -- refuse instead of returning NaN.
    clean = np.asarray(clean_proto, dtype=np.float32) \
        if _proto_ok(clean_proto) else None
    if not _proto_ok(face_median):
        if clean is not None:
            return clean
        raise ValueError(
            "face_median must be three finite Lab numbers when "
            f"no usable clean_proto exists, got {face_median!r:.80}")
    face_median = np.asarray(face_median, dtype=np.float32)
    if clean is None:
        return face_median
    if float(np.sqrt(((face_median - clean) ** 2).sum())) \
            <= PROTO_MERGE_DIST:
        return clean
    try:
        vals = _check_pool(skin_rule_vals, "skin_rule_vals") \
            if skin_rule_vals is not None else None
    except ValueError:
        vals = None
    if vals is not None and len(vals) >= 50:
        vals = np.asarray(vals, dtype=np.float32)
        near = np.sqrt(((vals - clean) ** 2).sum(axis=1))
        if int((near < FAMILY_LAB_DIST).sum()) >= 50:
            return clean
        return np.median(vals, axis=0)
    return clean
