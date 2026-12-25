"""Sheet view labelling fixtures (audit C5, loop cycle 5138).

Each fixture is a sheet layout the old inline labeller in
split_sheet got wrong, plus the canonical shapes it got right
(which must not regress):

* front+side was labelled front+back, and the "back" side view's
  iris/nose/mouth were then suppressed as back-view phantoms.
* 4+ figures got no side/back label at all.
* a detected profile outranked an undetected front showing both
  eyes (the measured sheet front shipped irises, no face layer).
"""
import inspect
import math

from amvcharsplit.viewlabel import label_sheet_views


def _band(x, w, h=200):
    return (x, 0, x + w, h)


FRONT = {"detected": True, "face_box": [0, 0, 90, 100],
         "front_score": 9.0, "eye_pair": True, "eye_single": False}
SIDE = {"detected": True, "face_box": [0, 0, 55, 100],
        "front_score": 6.0, "eye_pair": False, "eye_single": True}
BACK = {"detected": False, "face_box": None,
        "front_score": 1.0, "eye_pair": False, "eye_single": False}
BANDS3 = [_band(0, 120), _band(140, 70), _band(230, 115)]


def test_canonical_front_side_back_unchanged():
    labels, evidence = label_sheet_views([FRONT, SIDE, BACK], BANDS3)
    assert labels == ["front", "side", "back"]
    assert all(evidence)


def test_canonical_order_independent():
    labels, _ = label_sheet_views([BACK, FRONT, SIDE],
                                  [_band(0, 115), _band(135, 120),
                                   _band(275, 70)])
    assert labels == ["back", "front", "side"]


def test_front_side_sheet_side_is_not_back():
    # The regression: rest==1 was forced to "back", so finalise
    # suppressed the side view's facial features as phantoms.
    labels, evidence = label_sheet_views(
        [FRONT, SIDE], [_band(0, 120), _band(140, 70)])
    assert labels == ["front", "side"]
    assert "face/one eye" in evidence[1]


def test_front_back_sheet_stays_back():
    labels, _ = label_sheet_views([FRONT, BACK],
                                  [_band(0, 120), _band(140, 115)])
    assert labels == ["front", "back"]


def test_side_back_without_front():
    labels, _ = label_sheet_views([SIDE, BACK],
                                  [_band(0, 70), _band(90, 115)])
    assert labels == ["side", "back"]


def test_eye_pair_front_beats_detected_profile():
    # Detector missed the front (irises shipped, no face layer --
    # the measured sheet front) but found the profile. The old
    # rule labelled the profile "front".
    front_no_det = dict(FRONT, detected=False, face_box=None)
    labels, evidence = label_sheet_views(
        [front_no_det, SIDE, BACK], BANDS3)
    assert labels == ["front", "side", "back"]
    assert "pair" in evidence[0]


def test_second_front_pose_numbered_not_back():
    # front / front-detail / back: the detail pose has both eyes;
    # calling it side or back would suppress its features.
    labels, evidence = label_sheet_views([FRONT, dict(FRONT), BACK],
                                         BANDS3)
    assert labels[0] == "front"
    assert labels[1] == "view 2"
    assert "second front pose" in evidence[1]
    assert labels[2] == "back"


def test_four_figures_get_side_and_back():
    # front/side/back/detail: old code numbered all non-fronts.
    detail = dict(FRONT, front_score=7.0)
    labels, _ = label_sheet_views(
        [FRONT, SIDE, BACK, detail],
        BANDS3 + [_band(365, 100)])
    assert labels == ["front", "side", "back", "view 4"]


def test_expression_sheet_invents_no_side_or_back():
    # Four front poses (wide detected faces, no eye pair recorded
    # because iris naming was unsuffixed): conservative labelling
    # must not invent a side/back whose features get suppressed.
    pose = {"detected": True, "face_box": [0, 0, 95, 100],
            "front_score": 8.0, "eye_pair": False,
            "eye_single": False}
    labels, _ = label_sheet_views(
        [dict(pose) for _ in range(4)],
        [_band(i * 140, 120) for i in range(4)])
    assert labels[0] == "front"
    assert "side" not in labels and "back" not in labels


def test_no_evidence_anywhere_numbers_everything():
    blank = {"detected": False, "face_box": None, "front_score": 0.0,
             "eye_pair": False, "eye_single": False}
    labels, _ = label_sheet_views(
        [dict(blank) for _ in range(4)],
        [_band(i * 140, 120) for i in range(4)])
    # One conservative back (no evidence) is allowed among extras,
    # but no front/side may be invented.
    assert "front" not in labels and "side" not in labels


def test_failed_view_label_notes_elimination():
    failed_back = dict(BACK, failed=True)
    labels, evidence = label_sheet_views([FRONT, SIDE, failed_back],
                                         BANDS3)
    assert labels == ["front", "side", "back"]
    assert "split failed" in evidence[2]


def test_split_sheet_wiring_pin():
    # split_sheet must gather eye-side evidence, use the labeller,
    # and record the evidence in the manifest views.
    from amvcharsplit import split as split_mod
    src = inspect.getsource(split_mod.split_sheet)
    assert "label_sheet_views(per_view, bands)" in src
    assert 'info["eye_pair"]' in src
    assert 'info["eye_single"]' in src
    assert '"label_evidence": label_evidence[bi]' in src


def test_unusable_evidence_ignored_and_named_not_judged():
    # Loop cycle 5209: present-but-unusable evidence must count as
    # no evidence for that field (named in the evidence string),
    # never crash the sheet labelling or manufacture a label.
    def view(**kw):
        base = {"detected": True, "face_box": [0, 0, 90, 100],
                "front_score": 5.0, "eye_pair": False,
                "eye_single": False}
        base.update(kw)
        return base

    # A NaN aspect listed first used to win front over a healthy
    # wide face (max() keeps a NaN key); reversed / zero-height /
    # infinite boxes likewise manufactured front/profile evidence.
    for bad_box in ([0, 0, math.nan, 100], [90, 0, 0, 100],
                    [0, 50, 90, 50], [0, 0, math.inf, 100],
                    "abcd", [0, 0, 90], [0, 0, True, 100]):
        labels, evidence = label_sheet_views(
            [view(face_box=bad_box), view(face_box=[0, 0, 95, 100]),
             BACK], BANDS3)
        assert labels == ["side", "front", "back"], bad_box
        assert "ignored unusable evidence: face_box" in evidence[0]

    # A NaN front_score poisoned the no-detector search: the
    # healthy score-3 front was never labelled and a back was
    # invented.  A string/bool score competing with a number
    # crashed / silently counted as 1.
    labels, evidence = label_sheet_views(
        [view(detected=False, face_box=None, front_score=math.nan),
         view(detected=False, face_box=None, front_score=3.0),
         BACK], BANDS3)
    assert labels[1] == "front"
    assert "best front score" in evidence[1]
    assert "ignored unusable evidence: front_score" in evidence[0]
    for bad_score in ("9", True, math.inf):
        labels, evidence = label_sheet_views(
            [view(eye_pair=True, front_score=bad_score),
             view(eye_pair=True, front_score=5.0), BACK], BANDS3)
        assert labels == ["view 1", "front", "back"], bad_score
        assert "front_score" in evidence[0]

    # String flags are truthy ("false" read as a detected face /
    # eye pair); a string evidence entry crashed on .get().
    labels, evidence = label_sheet_views(
        [dict(FRONT, detected="false", eye_pair="false"),
         SIDE, BACK], BANDS3)
    assert "iris/eyewhite pair" not in evidence[0]
    assert "ignored unusable evidence: detected, eye_pair" \
        in evidence[0]
    labels, evidence = label_sheet_views(["front", SIDE, BACK],
                                         BANDS3)
    assert labels[1] == "side"
    assert "evidence record" in evidence[0]
    labels, _ = label_sheet_views("abc", BANDS3)
    assert "front" not in labels and "side" not in labels

    # A malformed figure band crashed the forced side/back branch;
    # it is not a narrow band and must sort last, named.
    for bad_band in ("abcd", (140, 0, 210), (210, 0, 140, 200),
                     (140, 0, math.nan, 200)):
        labels, evidence = label_sheet_views(
            [FRONT, BACK, BACK],
            [_band(0, 120), bad_band, _band(280, 115)])
        assert labels == ["front", "back", "side"], bad_band
        assert "figure band" in evidence[1]

    # Bands define the figures: a non-list bands argument is a
    # caller error, not evidence to ignore.
    try:
        label_sheet_views([FRONT], "abc")
    except ValueError:
        pass
    else:
        raise AssertionError("string bands must raise ValueError")

    # Healthy labelling is unchanged, evidence strings included.
    labels, evidence = label_sheet_views([FRONT, SIDE, BACK],
                                         BANDS3)
    assert labels == ["front", "side", "back"]
    assert not any("ignored" in e for e in evidence)
