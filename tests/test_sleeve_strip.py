"""Tests for the sleeve side-strip (amvcharsplit/split.py).

The rule (fix loop 2026-11-23 (72)): the torso core is the columns
covered in >=70% of the band rows (shoulder to hem); a run of rows
protruding >= 8 px past the core is a sleeve when it is tall and
narrow (aspect >= 2.5), starts in the shoulder band (top within
0.45 of the figure height), and is narrow (max protrusion <= 0.20
of the figure width) -- and only where the arm is missing or a
sliver (< 1.5% of the figure). Pure geometry on synthetic masks,
no model needed.

Cycle 366 adds the emit-store plumbing around the rule: the strip
is measured on the settled topwear, which survives in `completed`
after the piece split deletes the base from `parts` -- the old
call-site guard ("topwear" in parts) therefore skipped the strip
on every piece-split view (0/3 on out_sheet_fix, including the
side view, which ships no arm/sleeve layer at all). The source
mask is now resolved from either store, an already-named sleeve
is kept instead of overwritten, and the topwear carve touches
whichever store holds topwear. Run: python tests/test_sleeve_strip.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit.split import (  # noqa: E402
    _apply_sleeve_strips,
    _side_strip_sleeves,
    _sleeve_strip_source_mask,
)

W, H = 200, 300
FIG_BBOX = (10, 10, 180, 280)  # shoulder y=80, figure height 280
FIG_AREA = 20000               # sliver line = 300 px
HEM_Y = 230
NO_ARMS = {"l": None, "r": None}


def _mask(rects):
    m = np.zeros((H, W), bool)
    for (x0, y0, x1, y1) in rects:
        m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def _torso():
    return (70, 80, 130, 229)


def _sleeves():
    return [(50, 100, 69, 170), (131, 100, 150, 170)]


def _run(mask, arm_area=None):
    return _side_strip_sleeves(mask, FIG_BBOX, HEM_Y,
                               arm_area if arm_area is not None
                               else NO_ARMS, FIG_AREA)


def test_both_sleeves_cut():
    # torso + two sleeves + a skirt flare BELOW the hem (never seen)
    tw = _mask([_torso(), _sleeves()[0], _sleeves()[1],
                (40, 240, 160, 290)])
    strips, diag = _run(tw)
    assert set(strips) == {"l", "r"}, (strips.keys(), diag)
    assert strips["l"].sum() == 20 * 71, int(strips["l"].sum())
    assert strips["r"].sum() == 20 * 71, int(strips["r"].sum())
    assert strips["l"].sum() == _mask([_sleeves()[0]]).sum()
    assert (strips["l"] == _mask([_sleeves()[0]])).all()
    assert (strips["r"] == _mask([_sleeves()[1]])).all()
    assert "l: sleeve strip 1420 px" in diag, diag
    assert "r: sleeve strip 1420 px" in diag, diag


def test_low_flare_refused_by_top_band():
    # tall narrow protrusion, but its top sits at +0.50 figure
    # heights -- below the 0.45 shoulder band (the skirt pleats)
    tw = _mask([_torso(), (40, 150, 69, 224)])
    strips, diag = _run(tw)
    assert strips == {}, (strips, diag)
    assert "below the band" in diag, diag


def test_wide_flare_refused_by_width_cap():
    # tall, in-band, but 45 px wide = 0.25 figure widths -- the
    # full-body dress flare (90/105 px = 0.25/0.29 figure widths).
    # The torso runs the full band here so the flare columns stay
    # under the 70% core line (121/200 rows = 61%): a flare that
    # covered >=70% of the band rows would BE core, not a
    # protrusion -- that is the full-body flare's own margin
    # (229/342 rows = 67%).
    tw = _mask([(70, 80, 130, 279), (25, 100, 69, 220)])
    strips, diag = _side_strip_sleeves(tw, FIG_BBOX, 280,
                                       NO_ARMS, FIG_AREA)
    assert strips == {}, (strips, diag)
    assert "figure widths > 0.20" in diag, diag


def test_short_wide_noise_refused_by_aspect():
    # shoulder noise: short protrusions that fail the aspect gate
    tw = _mask([_torso(), (50, 100, 69, 105), (131, 100, 150, 105)])
    strips, diag = _run(tw)
    assert strips == {}, (strips, diag)
    assert "aspect" in diag, diag


def test_arm_exists_refuses_that_side_only():
    tw = _mask([_torso(), _sleeves()[0], _sleeves()[1]])
    strips, diag = _run(tw, {"l": 5000, "r": None})
    assert set(strips) == {"r"}, (strips.keys(), diag)
    assert "l: arm exists (5000 px)" in diag, diag


def test_arm_sliver_allows():
    tw = _mask([_torso(), _sleeves()[0], _sleeves()[1]])
    strips, diag = _run(tw, {"l": 100, "r": None})
    assert set(strips) == {"l", "r"}, (strips.keys(), diag)


def test_no_core_fails_closed():
    # a staircase garment: no column is covered in >=70% of the
    # band rows, so there is no torso core to measure against
    # (steps do not overlap in x: the widest column coverage is
    # 100/150 rows = 67%)
    tw = _mask([(70, 80, 110, 129), (120, 130, 160, 179),
                (70, 180, 110, 229)])
    strips, diag = _run(tw)
    assert strips == {}, (strips, diag)
    assert "no torso core" in diag, diag


def test_fragmented_strip_refused():
    # left sleeve split by a 2 px vertical seam into two equal
    # halves: the largest component is only 50% of the strip, so
    # the whole strip stays in topwear (fail closed)
    tw = _mask([_torso(), (50, 100, 58, 170), (61, 100, 69, 170),
                _sleeves()[1]])
    strips, diag = _run(tw)
    assert set(strips) == {"r"}, (strips.keys(), diag)
    assert "fragmented" in diag, diag


def test_speck_kept_out_of_strip():
    # a 1 px speck beside the left sleeve: the strip ships as the
    # largest component only, the speck stays out (measured
    # schoolgirl: 711 px sleeve + 1 px speck)
    tw = _mask([_torso(), _sleeves()[0], _sleeves()[1]])
    tw[105, 48] = True
    strips, diag = _run(tw)
    assert set(strips) == {"l", "r"}, (strips.keys(), diag)
    assert (strips["l"] == _mask([_sleeves()[0]])).all()
    assert int(strips["l"].sum()) == 1420


def test_no_hem_fails_closed():
    tw = _mask([_torso(), _sleeves()[0], _sleeves()[1]])
    strips, diag = _side_strip_sleeves(tw, FIG_BBOX, None,
                                       NO_ARMS, FIG_AREA)
    assert strips == {}, (strips, diag)
    assert "no hem" in diag, diag


def test_empty_topwear_fails_closed():
    strips, diag = _run(np.zeros((H, W), bool))
    assert strips == {}, (strips, diag)
    assert "no topwear" in diag, diag


# --- Cycle 366: emit-store plumbing -------------------------------

def _tw_parts():
    return _mask([_torso(), _sleeves()[0], _sleeves()[1]])


def test_source_mask_parts_only():
    tw = _tw_parts()
    got = _sleeve_strip_source_mask({"topwear": tw}, {})
    assert got is tw, got


def test_source_mask_completed_only():
    # THE cycle-366 defect pattern: the piece split deleted the
    # base from parts, so topwear survives only in completed.
    # The old guard ("topwear" in parts) skipped the strip here;
    # the resolver must return the completed mask.
    tw = _tw_parts()
    got = _sleeve_strip_source_mask({}, {"topwear": (None, tw)})
    assert got is tw, got


def test_source_mask_prefers_completed():
    ptw = _mask([_torso()])
    ctw = _tw_parts()
    got = _sleeve_strip_source_mask(
        {"topwear": ptw}, {"topwear": (None, ctw)})
    assert got is ctw, got


def test_source_mask_completed_empty_falls_back_to_parts():
    ptw = _tw_parts()
    got = _sleeve_strip_source_mask(
        {"topwear": ptw},
        {"topwear": (None, np.zeros((H, W), bool))})
    assert got is ptw, got


def test_source_mask_neither_store():
    assert _sleeve_strip_source_mask({}, {}) is None
    assert _sleeve_strip_source_mask(
        {"topwear": np.zeros((H, W), bool)}, {}) is None


def test_apply_both_sides_carves_both_stores():
    tw = _tw_parts()
    ctw = tw.copy()
    parts = {"topwear": tw}
    completed = {"topwear": (None, ctw)}
    parents = {}
    sl, sr = _mask([_sleeves()[0]]), _mask([_sleeves()[1]])
    notes = _apply_sleeve_strips(
        {"l": sl, "r": sr}, parts, completed, parents)
    assert parts["sleeve-l"] is sl and parts["sleeve-r"] is sr
    assert parents == {"sleeve-l": "topwear",
                       "sleeve-r": "topwear"}, parents
    assert not (parts["topwear"] & sl).any()
    assert not (parts["topwear"] & sr).any()
    assert not (completed["topwear"][1] & sl).any()
    assert not (completed["topwear"][1] & sr).any()
    assert "l: sleeve strip" in notes and "applied" in notes, notes
    assert "r: sleeve strip" in notes, notes


def test_apply_keeps_existing_sleeve():
    # Back-view pattern: the piece split already named sleeve-r
    # (its centroid rule). The strip must not overwrite it, and
    # the topwear carve must not touch the kept side's pixels.
    tw = _tw_parts()
    ctw = tw.copy()
    old_r = _mask([(131, 100, 150, 170)])
    parts = {"topwear": tw, "sleeve-r": old_r}
    completed = {"topwear": (None, ctw)}
    parents = {"sleeve-r": "topwear"}
    sl, sr = _mask([_sleeves()[0]]), _mask([_sleeves()[1]])
    notes = _apply_sleeve_strips(
        {"l": sl, "r": sr}, parts, completed, parents)
    assert parts["sleeve-r"] is old_r, "existing sleeve overwritten"
    assert "sleeve-l" in parts and "sleeve-r" in parts
    assert "r: sleeve exists (kept)" in notes, notes
    assert "l: sleeve strip" in notes and "applied" in notes, notes
    # kept side untouched in both stores; applied side carved
    assert (completed["topwear"][1] & sr).any(), \
        "kept strip must not be carved out of completed topwear"
    assert not (completed["topwear"][1] & sl).any()
    assert (parts["topwear"] & sr).any()
    assert not (parts["topwear"] & sl).any()


def test_apply_completed_only_topwear_no_keyerror():
    # The completed-only state the source-mask fix now reaches:
    # the old code carved parts["topwear"] unconditionally, which
    # would raise KeyError here. The strip must apply, carving
    # completed only, and leaving parts without a topwear key.
    tw = _tw_parts()
    parts = {}
    completed = {"topwear": (None, tw.copy())}
    parents = {}
    sl = _mask([_sleeves()[0]])
    notes = _apply_sleeve_strips(
        {"l": sl}, parts, completed, parents)
    assert parts["sleeve-l"] is sl
    assert "topwear" not in parts, parts
    assert not (completed["topwear"][1] & sl).any()
    assert "applied" in notes, notes


def test_apply_skips_sleeve_in_completed_only():
    tw = _tw_parts()
    old_r = _mask([(131, 100, 150, 170)])
    parts = {}
    completed = {"topwear": (None, tw.copy()), "sleeve-r": old_r}
    parents = {}
    sr = _mask([_sleeves()[1]])
    notes = _apply_sleeve_strips(
        {"r": sr}, parts, completed, parents)
    assert "sleeve-r" not in parts, "completed sleeve must be kept"
    assert completed["sleeve-r"] is old_r
    assert "r: sleeve exists (kept)" in notes, notes
    assert (completed["topwear"][1] & sr).any(), \
        "kept strip must not be carved out of completed topwear"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
