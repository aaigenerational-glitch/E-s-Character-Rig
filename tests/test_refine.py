"""Tests for amvcharsplit.refine -- the SAM claim-order fragility
(fix-loop cycle 54, 2026-11-23).

The defect pattern, measured on the stored outputs: the accept test
judges the POST-claim mask size, so a SAM mask that passes its quality
gates (core recall, SAM score) can still be rejected purely because
earlier-claimed (higher-IoU) parts ate its pixels. Across 8 distinct
stored refine runs, 8 rejections are size-only with recall >= 0.78 and
score >= 0.86 -- including 5 parts in the single v6b run -- and the
front-hair case flipped between runs on the SAME SAM prediction
(28115 -> 409 px rejected vs 15030 px accepted). The current-tree
front hair sits 3 points above the 0.5 floor (0.532-0.535x prior),
processed last (lowest IoU, 0.30).

These tests do NOT change the accept rule -- that needs a heavy
re-split measurement first. They pin the instrumentation landed with
the defect: the report records the PRE-claim size (the mask SAM's
candidate would have produced with no claiming yet), so the next
re-split makes the fragility auditable, and the stored masks and
accept/reject decisions are byte-identical to the old code.

SAM is mocked: the refiner's _predict is replaced with canned
candidates, and _pred is pre-set so load() returns True without
touching the model.
"""

import numpy as np

from amvcharsplit.refine import SamRefiner


def _rect(H, W, r0, r1, c0, c1):
    m = np.zeros((H, W), bool)
    m[r0:r1, c0:c1] = True
    return m


def _fixture():
    """Two skin-family arms. arm-l's SAM candidate is broad and
    prior-faithful (IoU 0.625, claims first); arm-r's candidate is
    good (recall 1.00, score 0.90, IoU 0.385) but overlaps arm-l's
    claim so heavily that only 200 px survive the claim -- below the
    0.5x-prior floor -- while its pre-claim size (2600 px, 2.6x
    prior) would pass."""
    H, W = 100, 200
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (200, 60, 60)          # colour A everywhere ...
    img[25:65, 140:165] = (60, 60, 200)  # ... except arm-r's prior
    fg = np.ones((H, W), bool)
    parts = {
        "arm-l": _rect(H, W, 0, 100, 0, 100),     # 10000 px
        "arm-r": _rect(H, W, 25, 65, 140, 165),   # 1000 px
    }
    cand_l = _rect(H, W, 0, 100, 0, 160)          # 16000 px, IoU 0.625
    cand_r = _rect(H, W, 25, 65, 100, 165)        # 2600 px, IoU 0.385
    return img, fg, parts, cand_l, cand_r


def _mocked_refiner(cand_l, cand_r):
    r = SamRefiner()
    r._pred = object()  # load() short-circuits to True, no SAM import

    def _predict(img, pos, neg, box):
        # pos points come from the part's core: left half -> arm-l,
        # right half -> arm-r.
        xs = [p[0] for p in pos] if pos else [0]
        if sum(xs) / len(xs) < 100:
            return [cand_l], [0.90]
        return [cand_r], [0.90]

    r._predict = _predict
    return r


def test_claim_order_flip_is_reported_with_pre_claim_size():
    img, fg, parts, cand_l, cand_r = _fixture()
    r = _mocked_refiner(cand_l, cand_r)
    out, report = r.refine(img, parts, fg, face_box=None)
    by_name = dict(report)
    # arm-l claims first (higher IoU) and is accepted.
    assert "arm-l" in by_name
    assert by_name["arm-l"].startswith("refined: 10000 -> 16000 px")
    assert "pre-claim 16000 px" in by_name["arm-l"]
    assert np.array_equal(out["arm-l"], cand_l)
    # arm-r: SAM's own mask was fine (recall 1.00, score 0.90,
    # pre-claim 2600 px = 2.6x prior) but only 200 px survived the
    # claim, so the post-claim size test rejects it and the prior
    # is kept -- the report must show BOTH numbers.
    assert "arm-r" in by_name
    assert by_name["arm-r"].startswith(
        "SAM mask rejected (recall 1.00, score 0.90, 1000 -> 200, "
        "pre-claim 2600)")
    assert np.array_equal(out["arm-r"], parts["arm-r"])


def test_accepted_part_reports_pre_claim_size_equal_when_unclaimed():
    # arm-l is processed first, so nothing has claimed yet: its
    # pre-claim size equals its refined size.
    img, fg, parts, cand_l, cand_r = _fixture()
    r = _mocked_refiner(cand_l, cand_r)
    _, report = r.refine(img, parts, fg, face_box=None)
    by_name = dict(report)
    assert "refined: 10000 -> 16000 px (pre-claim 16000 px)" in \
        by_name["arm-l"]


def test_no_claim_overlap_means_pre_claim_equals_post_claim():
    # A single part with no competitor: pre-claim and post-claim
    # sizes agree, and the part is accepted unchanged.
    img, fg, parts, cand_l, cand_r = _fixture()
    r = _mocked_refiner(cand_l, cand_r)
    out, report = r.refine(img, {"arm-l": parts["arm-l"]}, fg,
                           face_box=None)
    by_name = dict(report)
    assert by_name["arm-l"].startswith("refined: 10000 -> 16000 px")
    assert "pre-claim 16000 px" in by_name["arm-l"]
    assert np.array_equal(out["arm-l"], cand_l)


def test_sam_unavailable_keeps_priors(monkeypatch):
    import amvcharsplit.refine as refinmod
    monkeypatch.setattr(refinmod, "sam_available", lambda: False)
    r = SamRefiner()
    img, fg, parts, _, _ = _fixture()
    out, report = r.refine(img, parts, fg, face_box=None)
    assert set(out) == set(parts)
    for k in parts:
        assert np.array_equal(out[k], parts[k])
    assert report == [("sam", "unavailable -- classical masks kept")]


def test_rejected_mask_reports_component_coherence():
    # Score-floor calibration (fix-loop cycle 80, 2026-11-23): the
    # live near-miss rejections are the schoolgirl neck (score 0.73,
    # 675 -> 1049 px) and footwear-l (0.79, 881 -> 864 px), and
    # their rejected masks are stored nowhere -- so the next probe
    # cannot tell a coherent candidate from a shredded one. The
    # report now records the rejected candidate's component count
    # and largest-component share (measured on the pre-claim mask,
    # the candidate as SAM + cleaning produced it).
    # Fixture: a single neck whose SAM candidate is one coherent
    # 900 px rect plus a 400 px island (31% of the mask, so the
    # component filter keeps it). Score 0.70 rejects it on the
    # floor alone: recall 1.00, size 3.25x prior passes.
    H, W = 100, 200
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (200, 60, 60)
    fg = np.ones((H, W), bool)
    parts = {"neck": _rect(H, W, 40, 60, 90, 110)}  # 400 px prior
    cand = _rect(H, W, 35, 65, 85, 115)             # 900 px main
    cand |= _rect(H, W, 35, 55, 130, 150)          # 400 px island
    r = SamRefiner()
    r._pred = object()  # load() short-circuits to True, no SAM import
    r._predict = lambda img, pos, neg, box: ([cand], [0.70])
    out, report = r.refine(img, parts, fg, face_box=None)
    by_name = dict(report)
    assert "neck" in by_name
    # Pinned prefix unchanged (cycle 54 test asserts the same shape
    # for arm-r); the coherence note is appended after "; prior kept".
    assert by_name["neck"].startswith(
        "SAM mask rejected (recall 1.00, score 0.70, 400 -> 1300, "
        "pre-claim 1300); prior kept")
    assert "rejected mask: 2 comps, largest 69%" in by_name["neck"]
    assert np.array_equal(out["neck"], parts["neck"])


def test_rejected_empty_mask_reports_zero_comps():
    # The full-body footwear-r live case: the candidate is empty
    # after cleaning (m_pre = 0), so the coherence note must read
    # 0 comps instead of dividing by zero. Fixture: a neck
    # candidate of four rim strips, each under the component
    # filter's 30% line and none touching the core, so _clean drops
    # them all -- while IoU 0.45 still selects the candidate and
    # recall 0.00 rejects it.
    H, W = 100, 200
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (200, 60, 60)
    fg = np.ones((H, W), bool)
    parts = {"neck": _rect(H, W, 40, 60, 90, 110)}  # 400 px prior
    cand = np.zeros((H, W), bool)
    # Half-open _rect: rows 40-42 is 2 rows, cols 90-110 is 20.
    cand |= _rect(H, W, 40, 42, 90, 110)   # top rim strip, 40 px
    cand |= _rect(H, W, 58, 60, 90, 110)   # bottom rim strip, 40 px
    cand |= _rect(H, W, 44, 56, 90, 93)    # left rim strip, 36 px
    cand |= _rect(H, W, 44, 56, 108, 110)  # right rim strip, 24 px
    # Total 140 px; largest share 40/140 = 28.6% < the 30% keep
    # line, and no strip touches the eroded core (rows 43-56,
    # cols 93-106), so _clean drops all four.
    r = SamRefiner()
    r._pred = object()  # load() short-circuits to True, no SAM import
    r._predict = lambda img, pos, neg, box: ([cand], [0.70])
    out, report = r.refine(img, parts, fg, face_box=None)
    by_name = dict(report)
    assert "neck" in by_name
    assert by_name["neck"].startswith(
        "SAM mask rejected (recall 0.00, score 0.70, 400 -> 0, "
        "pre-claim 0); prior kept")
    assert "rejected mask: 0 comps, largest 0%" in by_name["neck"]
    assert np.array_equal(out["neck"], parts["neck"])


def test_rejected_mask_must_not_shadow_the_lab_image():
    # Loop cycle 486 (2026-11-27): the schoolgirl re-split crashed
    # in refine._clean with IndexError (too many indices: _v is
    # 1-dimensional) -- the cycle-80 rejection branch recorded the
    # rejected mask's coherence with `_n, _lab =
    # cv2.connectedComponents(...)`, rebinding the closure's _lab
    # (the HxWx3 Lab image _clean's colour gate indexes) to the
    # 2-D label image. The next proposal's _clean then indexed
    # _lab[_ys, _xs] -> 1-D labels and _v[:, None, :] crashed.
    # The Nov 23 re-splits predated the line; the Nov 25 sheet
    # re-split got lucky on proposal order.
    # Fixture: arm-l is processed first (IoU 0.625 > 0.385) and
    # rejected on the score floor alone (0.70 < 0.80) with a
    # nonempty pre-claim mask, so the coherence note runs; arm-r
    # follows and its colour gate must still read the real Lab
    # image. Pre-fix this raises IndexError; post-fix arm-l is
    # rejected with its coherence note and arm-r refines normally.
    img, fg, parts, cand_l, cand_r = _fixture()
    r = SamRefiner()
    r._pred = object()  # load() short-circuits to True, no SAM import

    def _predict(img, pos, neg, box):
        xs = [p[0] for p in pos] if pos else [0]
        if sum(xs) / len(xs) < 100:
            return [cand_l], [0.70]
        return [cand_r], [0.90]

    r._predict = _predict
    out, report = r.refine(img, parts, fg, face_box=None)
    by_name = dict(report)
    assert by_name["arm-l"].startswith(
        "SAM mask rejected (recall 1.00, score 0.70, 10000 -> 16000, "
        "pre-claim 16000); prior kept")
    assert "rejected mask: 1 comps, largest 100%" in by_name["arm-l"]
    assert np.array_equal(out["arm-l"], parts["arm-l"])
    assert by_name["arm-r"].startswith(
        "refined: 1000 -> 2600 px (pre-claim 2600 px)")
    assert np.array_equal(out["arm-r"], cand_r)


# ----------------------------------------------------------------------
# Hi-res eye pass: eyewhite must be the sclera beside the iris, not
# the iris's own pale gradient -- and must not miss the sclera the
# eye mask stops short of. (fix loop 2026-11-26, cycle 430, defect
# (3).) Measured on the stored full-body split: the shipped
# eyewhite-l is 61 px, of which only a 16-px block-passing core is
# the pass's own white, 9/16 of it inside the fitted iris disc; and
# 88 l / 57 r QA-true-white face-plate pixels hug the disc, all
# passing the bright test, only 3 / 1 in the shipped eyewhite.
# The fixture reproduces both halves on the SAM path (stub SAM
# returns a tight disc+bar eye mask, as SAM does on the real eye):
# pre-fix the white IS the gradient and misses the sclera; post-fix
# it is the sclera and drops the gradient.
# ----------------------------------------------------------------------

def _synthetic_eye_fixture():
    """One eye at full res (200x200): saturated blue iris disc with a
    pale gradient cap at its bottom (bright, low-saturation -- the
    leak), a dark lash bar + pupil (the dark mass), and a bright
    white sclera crescent just below the disc (the missed sclera).
    Returns (img, face_box, fg, skin, hair, disc, grad, sclera,
    stub_sam)."""
    from amvcharsplit.refine import detect_eyes_hires  # noqa: F401
    H = W = 200
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (200, 170, 160)  # skin-ish background, not bright
    yy, xx = np.indices((H, W))
    disc = (xx - 95) ** 2 + (yy - 96) ** 2 <= 64
    img[disc] = (40, 80, 200)  # saturated blue iris
    # pale gradient: the disc's bottom cap in 3-px checker blocks
    # with the blue, so the saturated iris still reaches the disc's
    # bottom edge (as in the real art). 1-px checks do not survive
    # the pass's cubic upscale: the blur lifts their saturation
    # into the iris grow.
    grad = disc & (yy >= 100) & (((xx // 3 + yy // 3) % 2) == 0)
    img[grad] = (245, 235, 230)
    pupil = (xx - 95) ** 2 + (yy - 96) ** 2 <= 9
    img[pupil] = (20, 20, 25)
    bar = np.zeros((H, W), bool)
    bar[84:88, 84:106] = True
    img[bar] = (30, 25, 25)
    sclera = np.zeros((H, W), bool)
    sclera[104:110, 88:103] = True
    sclera &= ~disc
    img[sclera] = (250, 248, 245)
    face_box = (60, 40, 140, 160)
    fg = np.ones((H, W), bool)
    skin = np.zeros((H, W), bool)
    hair = np.zeros((H, W), bool)

    class _StubSam:
        """SAM whose eye mask is the disc + bar only -- the tight
        mask SAM returns on the real eye, cutting off the lower
        sclera crescent. Built in upscaled crop coords: the crop
        is the face box expanded 30% (cx1=36, cy1=4) at s=4."""

        def __init__(self):
            small = (disc | bar)[4:4 + 192, 36:36 + 128]
            self.mask_up = np.repeat(
                np.repeat(small, 4, axis=0), 4, axis=1)

        def segment_crop(self, up, pos, neg, box=None):
            return self.mask_up, 0.9

    return img, face_box, fg, skin, hair, disc, grad, sclera, _StubSam()


def test_hires_eye_white_is_sclera_not_iris_gradient():
    from amvcharsplit.refine import detect_eyes_hires
    img, face_box, fg, skin, hair, disc, grad, sclera, sam = \
        _synthetic_eye_fixture()
    out = detect_eyes_hires(img, face_box, fg, skin, hair, sam=sam)
    assert "l" in out, "the eye must be found"
    res = out["l"]
    assert "iris" in res and "white" in res
    white = res["white"]
    # the sclera crescent is recovered: the eye mask stops short of
    # it, so only the supplement can find it (pre-fix: 0/89).
    assert int((white & sclera).sum()) >= 0.8 * int(sclera.sum())
    # the iris's pale gradient is NOT white: it sits inside the
    # iris's own bbox ellipse (pre-fix: 24/24 of it shipped).
    assert int((white & grad).sum()) <= 0.1 * int(grad.sum())
    # ... and the white stays outside the iris disc altogether.
    assert int((white & disc).sum()) <= 0.1 * int(white.sum())
    # the iris itself is still found and is the disc, not the white.
    assert int((res["iris"] & disc).sum()) >= 0.5 * int(disc.sum())


def test_refine_names_unusable_evidence_instead_of_certifying_it():
    # Loop cycle 5218 (mirror of 5184-5217): refine was the last
    # unmirrored module.  A NaN SAM score refined a part ("SAM
    # score nan" in the report; nan < 0.80 is False so the floor
    # never fired), a score of 5.0 likewise, a NaN/reversed face
    # box built anatomical zones / eye bands in nonsense places,
    # 0/2 part/foreground/candidate masks cast to bool, a
    # wrong-shape or NaN candidate crashed the IoU arithmetic
    # unnamed, grey/NaN images crashed in cv2, an empty candidate
    # list crashed segment_crop on argmax, a NaN LaMa hole was
    # redrawn and returned as a finished fill, and an empty-mask
    # centroid returned (nan, nan).  Caller evidence now raises
    # named ValueErrors; model evidence degrades to the
    # documented fallback (prior kept / (None, 0) / classical
    # fill / ellipse eye) with the cause named in the report.
    import pytest

    from amvcharsplit import refine as R

    img, fg, parts, cand_l, cand_r = _fixture()
    good = parts["arm-r"]

    def mocked(cands, scores):
        r = SamRefiner()
        r._pred = object()
        r._predict = lambda img, pos, neg, box: (cands, scores)
        return r

    # --- model evidence degrades, prior kept, cause named ---
    for cands, scores in (
            ([good], [float("nan")]), ([good], [5.0]),
            ([good], [-0.1]), ([good.astype(int) * 2], [0.9]),
            ([np.ones((50, 50), bool)], [0.9]),
            ([np.full(good.shape, np.nan)], [0.9]),
            ([], []), ([good], []), ([good, good], [0.9]),
            ("nope", [0.9]), ([good], "nope")):
        r = mocked(cands, scores)
        out, report = r.refine(
            img, {"arm-r": good}, fg, face_box=None)
        assert np.array_equal(out["arm-r"], good)
        assert report[0][0] == "arm-r"
        assert report[0][1].startswith("SAM failed (")
        assert report[0][1].endswith("prior kept")
    # segment_crop: same evidence is (None, 0), not an argmax win
    for cands, scores in (([good], [float("nan")]), ([], []),
                          ([np.ones((5, 5), bool)], [0.9])):
        r = mocked(cands, scores)
        assert r.segment_crop(img, [[1, 1]], []) == (None, 0.0)
    # healthy segment_crop still picks the best score, first on ties
    r = mocked([cand_l, cand_r], [0.7, 0.9])
    mask, score = r.segment_crop(img, [[1, 1]], [],
                                 box=[0, 0, 200, 100])
    assert np.array_equal(mask, cand_r) and score == 0.9

    # --- caller evidence refused by name, before any model ---
    r = mocked([good], [0.9])
    bad_calls = [
        lambda: r.refine(np.zeros((100, 200), np.uint8),
                         parts, fg),
        lambda: r.refine(np.full(img.shape, np.nan), parts, fg),
        lambda: r.refine(img, [("arm-l", good)], fg),
        lambda: r.refine(img, {123: good}, fg),
        lambda: r.refine(img, {"arm-l": good.astype(int) * 2},
                         fg),
        lambda: r.refine(img, parts, np.full(fg.shape, 2)),
        lambda: r.refine(img, parts, fg,
                         face_box=(float("nan"), 0, 50, 50)),
        lambda: r.refine(img, parts, fg,
                         face_box=(80, 80, 20, 20)),
        lambda: r.segment_crop(img, [[float("nan"), 1]], []),
        lambda: r.segment_crop(img, "nope", []),
        lambda: r.segment_crop(img, [[1, 1]], [],
                               box=[10, 10, 5, 50]),
        lambda: R._part_family(None),
        lambda: R._part_family(123),
        lambda: R._sample_core_points(
            np.full((20, 20), 2), 3, 5),
        lambda: R._sample_core_points(
            np.ones((20, 20), bool), -1, 5),
        lambda: R._sample_core_points(
            np.ones((20, 20), bool), 3, float("nan")),
        lambda: R._centroid_of(np.zeros((5, 5), bool)),
        lambda: R._centroid_of(np.full((5, 5), np.nan)),
        lambda: R._close_eye(np.full((10, 10), 2),
                             np.ones((10, 10), bool)),
        lambda: R._close_eye(np.ones((10, 10), bool),
                             np.zeros((10, 10), bool)),
        lambda: R._largest_near(np.ones((10, 10), bool),
                                np.zeros((10, 10), bool)),
        lambda: R.SamRefiner()._zones(
            (float("nan"), 0, 50, 50), fg, 100, 200),
        lambda: R.SamRefiner()._zones(
            (20, 20, 60, 60), fg, float("nan"), 200),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()

    # --- LaMa: bad hole/image refused before load; empty hole
    # is still the documented None; NaN model output is None ---
    lama = R.LamaFiller()
    small = np.zeros((20, 20, 3), np.uint8)
    with pytest.raises(ValueError):
        lama.fill(small, np.full((20, 20), np.nan))
    with pytest.raises(ValueError):
        lama.fill(np.zeros((20, 20), np.uint8),
                  np.zeros((20, 20), bool))
    assert lama.fill(small, np.zeros((20, 20), bool)) is None

    class _FakeRes:
        def __init__(self, shape):
            self.shape = shape

        def permute(self, *axes):
            return self

        def numpy(self):
            return np.full(self.shape, np.nan, dtype=np.float32)

    class _FakeModel:
        def __call__(self, t_img, t_m):
            _, _, nh, nw = t_img.shape
            return [_FakeRes((nh, nw, 3))]

    lama._model = _FakeModel()
    hole = np.zeros((20, 20), bool)
    hole[8:12, 8:12] = True
    assert lama.fill(small, hole) is None

    # --- hi-res eyes: bad caller evidence refused; a bad SAM
    # eye mask falls back to the ellipse instead of crashing ---
    from amvcharsplit.refine import detect_eyes_hires
    e_img, face_box, e_fg, skin, hair, disc, grad, sclera, sam = \
        _synthetic_eye_fixture()
    for call in (
            lambda: detect_eyes_hires(
                e_img, (float("nan"), 0, 50, 50), e_fg, skin,
                hair),
            lambda: detect_eyes_hires(
                e_img, (80, 80, 20, 20), e_fg, skin, hair),
            lambda: detect_eyes_hires(
                np.zeros(e_img.shape[:2], np.uint8), face_box,
                e_fg, skin, hair),
            lambda: detect_eyes_hires(
                e_img, face_box, np.full(e_fg.shape, 2), skin,
                hair),
            lambda: detect_eyes_hires(
                e_img, face_box, e_fg, skin,
                np.full(hair.shape, np.nan)),
            lambda: detect_eyes_hires(
                e_img, face_box, e_fg, skin, hair, sam=object())):
        with pytest.raises(ValueError):
            call()

    class _BadSam:
        def segment_crop(self, up, pos, neg, box=None):
            return np.ones((5, 5), bool), float("nan")

    out = detect_eyes_hires(e_img, face_box, e_fg, skin, hair,
                            sam=_BadSam())
    assert "l" in out and "iris" in out["l"]

    # healthy spellings unchanged: 0/1 masks and integral-float
    # images are the same evidence bool/uint8 are
    r = mocked([good.astype(int)], [0.9])
    out, report = r.refine(img.astype(float),
                           {"arm-r": good.astype(int)},
                           fg.astype(int), face_box=None)
    assert "refined:" in report[0][1]
    assert out["arm-r"].dtype == bool
