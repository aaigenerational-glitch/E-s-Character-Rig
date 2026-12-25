"""Face cascade record (audit C1): iris-blob diagnosis causes,
cascade summary, and the split.py wiring pin."""
import json
import os

import pytest

from amvcharsplit.facecascade import (
    cascade_entry,
    classify_iris_components,
    summarise_cascade,
)


def test_no_coloured_components_named():
    rec = classify_iris_components([])
    assert rec["cause"] == "no-coloured-components"
    assert rec["chosen_index"] is None
    assert rec["largest_px"] == 0


def test_all_too_small_is_size_binding():
    # A real iris on a small face: right shape, under the floor.
    rec = classify_iris_components([(180, 16, 14), (40, 8, 6)])
    assert rec["cause"] == "all-too-small"
    assert rec["largest_px"] == 180
    assert "180" in rec["detail"] and "250" in rec["detail"]


def test_all_wrong_aspect_is_aspect_binding():
    # Glasses frame / fringe merged into the iris colour: big
    # enough, far too wide.
    rec = classify_iris_components([(900, 90, 12)])
    assert rec["cause"] == "all-wrong-aspect"
    assert rec["rejected_wrong_aspect"] == 1


def test_both_constraints_binding_named():
    rec = classify_iris_components([(180, 16, 14), (900, 90, 12)])
    assert rec["cause"] == "too-small-and-wrong-aspect"


def test_specks_and_streaks_named():
    rec = classify_iris_components([(30, 30, 2), (20, 2, 20)])
    assert rec["cause"] == "only-specks-or-streaks"


def test_chosen_is_largest_plausible_first_on_ties():
    rec = classify_iris_components(
        [(300, 20, 18), (500, 24, 22), (500, 25, 21),
         (900, 90, 12)])
    assert rec["cause"] == "chosen"
    assert rec["chosen_index"] == 1
    assert rec["chosen_px"] == 500
    assert rec["plausible"] == 3


def test_filter_boundaries_match_historical_rule():
    # >=250 px passes size; aspect bounds are strict.
    assert classify_iris_components(
        [(250, 20, 18)])["cause"] == "chosen"
    assert classify_iris_components(
        [(249, 20, 18)])["cause"] == "all-too-small"
    assert classify_iris_components(
        [(400, 8, 20)])["cause"] == "all-wrong-aspect"  # 0.4
    assert classify_iris_components(
        [(400, 48, 20)])["cause"] == "all-wrong-aspect"  # 2.4


def test_summary_missing_carries_reasons():
    entries = [
        cascade_entry("face", "found", "skin region classified",
                      px=6000),
        cascade_entry("iris-l", "absent", "all-too-small",
                      largest_px=180),
        cascade_entry("eyebrow-l", "absent", "no eye found"),
        cascade_entry("eyebrow-r", "covered", "bangs",
                      hair_frac=0.83),
        cascade_entry("glasses", "rehomed",
                      "eye-pocket remainder", px=2524),
        cascade_entry("glasses", "found", "frames merged",
                      px=2524),
    ]
    rec = summarise_cascade(entries)
    json.dumps(rec)  # manifest-ready
    assert rec["missing"] == ["eyebrow-l", "eyebrow-r", "iris-l"]
    assert "glasses" in rec["found"]  # last entry wins
    assert "iris-l absent (all-too-small)" in rec["one_line"]
    assert rec["final"]["eyebrow-r"]["outcome"] == "covered"


def test_unknown_outcome_rejected():
    with pytest.raises(ValueError):
        cascade_entry("iris-l", "maybe", "?")


def test_split_wires_cascade_record():
    # The record is only useful if the live cascade writes it;
    # pin the wiring so silent absences cannot creep back.
    path = os.path.join(os.path.dirname(__file__), "..",
                        "amvcharsplit", "split.py")
    src = open(path).read()
    assert 'provenance["face cascade"]' in src
    assert "classify_iris_components" in src
    assert "summarise_cascade" in src


def test_eyewhite_glasses_absence_recorded_clears_omission_gate():
    # Loop cycle 5160, measured on out_school_fix: both eye
    # pockets' remainders were determined to be glasses frames
    # and the colour test found no white (eyewhite_px 0 on the
    # iris entries), yet no eyewhite outcome was recorded, so
    # the omission gate failed eyewhite-l/r as silent drops --
    # indistinguishable from a part nobody looked for.  The
    # cascade must carry the determination as a recorded
    # absence, and QA's notes scan must accept it.
    from amvcharsplit import qa
    entries = []
    for side in ("l", "r"):
        entries.append(cascade_entry(
            "glasses", "rehomed",
            f"eye-{side} pocket remainder is frames, "
            f"not eyewhite", px=1748))
        entries.append(cascade_entry(
            f"iris-{side}", "found", "classical zone scan",
            px=511, eyewhite_px=0, eyelash_px=93,
            white_source="pocket"))
        entries.append(cascade_entry(
            f"eyewhite-{side}", "absent",
            "eye pocket remainder is glasses frames and "
            "the colour test found no white; sclera not "
            "separable under the frames"))
        entries.append(cascade_entry(
            f"eyelash-{side}", "found",
            "dark rim of the finished eye island", px=93))
        entries.append(cascade_entry(
            f"eyebrow-{side}", "found",
            "primary brow-band rule", px=250))
    rec = summarise_cascade(entries)
    assert rec["final"]["eyewhite-l"]["outcome"] == "absent"
    assert "eyewhite-l" in rec["missing"]
    assert "eyewhite-r" in rec["missing"]
    # notes exactly as qa.analyse builds them from a manifest
    notes = "face cascade: " + json.dumps(rec)
    pixels = {"face": 1959, "iris-l (full circle)": 511,
              "iris-r (full circle)": 614, "eyelash-l": 93,
              "eyelash-r": 93, "eyebrow-l": 250,
              "eyebrow-r": 240, "neck": 300, "topwear": 5000,
              "hair base": 4000, "back hair": 3000,
              "leg-l": 2000, "leg-r": 2000,
              "footwear-l": 800, "footwear-r": 800}
    fails, _warns = qa._omission_gates(
        pixels, facing="front", notes=notes)
    assert not [f for f in fails if "eyewhite" in f], fails
    # without the eyewhite entries (the pre-fix record) the
    # same pixels DO fail -- the defect this fixture pins
    bare = summarise_cascade(
        [e for e in entries
         if not e["feature"].startswith("eyewhite")])
    fails, _warns = qa._omission_gates(
        pixels, facing="front",
        notes="face cascade: " + json.dumps(bare))
    assert sum("eyewhite" in f for f in fails) == 2, fails


def test_split_records_eyewhite_and_eyelash_outcomes():
    # Wiring pin (cycle 5160): every eye-stack determination
    # point records its outcome -- classical, hi-res, iris-
    # absent, zone-too-small, and the eyelash rim rebuild --
    # so no eyewhite/eyelash absence is silent again.
    path = os.path.join(os.path.dirname(__file__), "..",
                        "amvcharsplit", "split.py")
    src = open(path).read()
    assert '_casc(f"eyewhite-{side}", "found"' in src
    assert '_casc(f"eyewhite-{side}", "absent"' in src
    assert "sclera not" in src
    assert '_casc(f"eyelash-{side}", "found"' in src
    assert "no dark rim around the eye island" in src


def test_unusable_inputs_named_not_crashing_or_mislabelling():
    # Mirror of cycles 5184-5210: unusable evidence must be
    # named, never crash the record or certify a feature.
    import math
    bad_calls = [
        lambda: classify_iris_components(None),
        lambda: classify_iris_components("abc"),
        lambda: classify_iris_components([(300, 20)]),
        lambda: classify_iris_components([(300, 20, 18, 1)]),
        lambda: classify_iris_components([(math.nan, 20, 18)]),
        lambda: classify_iris_components([(math.inf, 20, 18)]),
        lambda: classify_iris_components([("300", 20, 18)]),
        lambda: classify_iris_components([(True, 20, 18)]),
        lambda: classify_iris_components([(300.9, 20, 18)]),
        lambda: classify_iris_components([(-5, 20, 18)]),
        lambda: classify_iris_components([(300, -20, 18)]),
        lambda: classify_iris_components([(300, 20, 0)]),
        lambda: classify_iris_components(
            [(300, 20, 18)], min_px=math.nan),
        lambda: classify_iris_components(
            [(300, 20, 18)], min_px=0),
        lambda: classify_iris_components(
            [(300, 20, 18)], aspect_min=math.nan),
        lambda: classify_iris_components(
            [(300, 20, 18)], aspect_min=3.0, aspect_max=1.0),
        lambda: cascade_entry(None, "found", "x"),
        lambda: cascade_entry("", "found", "x"),
        lambda: cascade_entry("face", "found", None),
        # NaN/inf evidence would write invalid JSON into the
        # manifest provenance record
        lambda: cascade_entry("face", "found", "x",
                              frac=math.nan),
        lambda: cascade_entry("face", "found", "x",
                              frac=math.inf),
        lambda: cascade_entry("face", "found", "x", px=[1, 2]),
        lambda: summarise_cascade(None),
        lambda: summarise_cascade("face"),
        lambda: summarise_cascade([["face", "found", "x"]]),
        # an unknown outcome read as "found" before
        lambda: summarise_cascade(
            [{"feature": "iris-l", "outcome": "maybe",
              "reason": "?"}]),
        lambda: summarise_cascade(
            [{"feature": "iris-l", "outcome": "absent"}]),
        lambda: summarise_cascade(
            [{"feature": 3, "outcome": "found", "reason": "x"},
             {"feature": "face", "outcome": "found",
              "reason": "y"}]),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()
    # healthy shapes unchanged
    assert classify_iris_components(
        [(300, 20, 18)])["cause"] == "chosen"
    rec = summarise_cascade(
        [cascade_entry("face", "found", "skin", px=6000,
                       hair_frac=0.5, white_source="pocket")])
    json.dumps(rec)
    assert rec["found"] == ["face"] and rec["missing"] == []
