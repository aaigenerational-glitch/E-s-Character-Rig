"""Audit C2: trained-model disagreement diagnosis.

106 stored manifests carry the face-disagreement warning with IoU
clustered at 0.19-0.23 and nothing else recorded, so shifted,
oversized-into-bangs and undersized-subset model faces were
indistinguishable after the fact.  These fixtures reproduce each
mechanism at a similar IoU and pin that the diagnosis separates
them, while the head_ok verdict stays the historical gate
(both faces present and IoU < 0.45 -> head masks ignored).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.modeltrust import (diagnose_face_disagreement,
                                     summarize)

# Canvas 120x100.  Heuristic face: rows 40-80, cols 30-70.
# Front hair (bangs): rows 10-40, same cols.  Face box = face bbox.
FACE_BOX = (30, 40, 70, 80)


def _scene(model_face_rows, model_face_cols=(30, 70), conf=None):
    cls = np.zeros((120, 100), dtype=np.uint8)
    cls[10:40, 30:70] = 8          # model front hair
    cls[40:80, 30:70] = 9          # model calls real face eyewhite
    r1, r2 = model_face_rows
    c1, c2 = model_face_cols
    cls[r1:r2, c1:c2] = 6          # model face
    heur = np.zeros((120, 100), bool)
    heur[40:80, 30:70] = True
    hair = np.zeros((120, 100), bool)
    hair[10:40, 30:70] = True
    parts = {"face": heur, "front hair": hair}
    return diagnose_face_disagreement(
        cls, heur, fg=np.ones((120, 100), bool), confidence=conf,
        face_box=FACE_BOX, parts=parts)


def test_agreement_trusts_head():
    rec = _scene((42, 78))
    assert rec["verdict"] == "agree"
    assert rec["head_ok"] is True
    assert rec["iou"] >= 0.45
    json.dumps(rec)  # provenance-ready


def test_bangs_as_face_is_oversized_into_hair():
    # Model face = bangs + top half of face: 1.25x area... widen
    # it so area ratio clears 1.4 while IoU stays in the stored
    # 0.19-0.23 cluster's neighbourhood.
    rec = _scene((5, 60), model_face_cols=(20, 80))
    assert rec["verdict"] == "disagree"
    assert rec["head_ok"] is False
    assert rec["cause"].startswith("oversized into hair")
    assert rec["model_face_by_part"]["front hair"] >= 0.25
    assert rec["precision"] < rec["recall"]
    # The other half of the taxonomy tell: real face read as
    # eyewhite is named in the evidence.
    assert any("eyewhite" in e for e in rec["cause_evidence"])


def test_shifted_face_is_alignment_not_size():
    # Same-size face displaced down by 30px (0.75 face heights).
    rec = _scene((70, 110))
    assert rec["verdict"] == "disagree"
    assert rec["cause"].startswith("shifted")
    assert rec["area_ratio"] == 1.0
    assert rec["centroid_shift_face_heights"][1] == 0.75


def test_undersized_subset_is_scale_or_threshold():
    # Model face = central quarter of the real face, all inside.
    rec = _scene((50, 70), model_face_cols=(40, 60))
    assert rec["verdict"] == "disagree"
    assert rec["cause"].startswith("undersized subset")
    assert rec["precision"] == 1.0
    assert rec["recall"] == 0.25


def test_no_model_face_is_named_not_silent():
    cls = np.zeros((120, 100), dtype=np.uint8)
    heur = np.zeros((120, 100), bool)
    heur[40:80, 30:70] = True
    rec = diagnose_face_disagreement(cls, heur, face_box=FACE_BOX)
    assert rec["verdict"] == "no-model-face"
    # Historical gate behaviour preserved, now recorded.
    assert rec["head_ok"] is True
    assert rec["iou"] is None


def test_no_heuristic_face_is_named_not_silent():
    cls = np.zeros((120, 100), dtype=np.uint8)
    cls[40:80, 30:70] = 6
    rec = diagnose_face_disagreement(cls, None, face_box=FACE_BOX)
    assert rec["verdict"] == "no-heuristic-face"
    assert rec["head_ok"] is True
    assert rec["model_face_px"] == 1600


def test_confidence_separates_confident_disagreement():
    conf = np.full((120, 100), 0.95)
    rec = _scene((70, 110), conf=conf)
    assert rec["confidence"]["mean_on_model_only"] == 0.95
    assert any("confident disagreement" in e
               for e in rec["cause_evidence"])
    conf_low = np.full((120, 100), 0.4)
    rec_low = _scene((70, 110), conf=conf_low)
    assert any("unconfident disagreement" in e
               for e in rec_low["cause_evidence"])


def test_summarize_names_cause_and_landing_part():
    rec = _scene((5, 60), model_face_cols=(20, 80))
    line = summarize(rec)
    assert "oversized into hair" in line
    assert "precision" in line
    assert "front hair" in line


def test_split_wires_diagnosis_into_trust_gate():
    # The diagnosis is only useful if the live gate records it;
    # pin the wiring so it cannot silently revert to bare IoU.
    path = os.path.join(os.path.dirname(__file__), "..",
                        "amvcharsplit", "split.py")
    src = open(path).read()
    assert 'provenance["model trust"]' in src
    assert "diagnose_face_disagreement" in src


def test_unusable_evidence_is_named_not_crashing_or_certifying():
    # Mirror of the stored-output hardening cycles: negative
    # class ids wrapped into real class names (-1 = "footwear",
    # -18 crashed), float/bool/string/scalar/empty classmaps
    # crashed or silently counted as face, numeric/scalar/
    # mismatched core masks were cast/broadcast/crashed,
    # NaN/inf/out-of-range confidence entered provenance as
    # invalid JSON or fake softmax evidence, an infinite
    # face-box height zeroed the shift and flipped the cause
    # to "mixed", unusable parts crashed or attributed
    # nothing, and summarize crashed on malformed records or
    # printed nan/None as a diagnosis.
    import pytest
    cls = np.zeros((120, 100), dtype=np.uint8)
    cls[70:110, 30:70] = 6
    heur = np.zeros((120, 100), bool)
    heur[40:80, 30:70] = True

    for cid in (-1, -17, -18):
        neg = np.full((120, 100), cid, dtype=np.int16)
        neg[0:10, 0:10] = 6
        rec = diagnose_face_disagreement(neg, heur)
        assert rec["heuristic_face_by_model_class"] == {
            f"class {cid}": 1.0}

    bad_maps = [None, 6, np.array([6, 6]), np.zeros((4, 4, 3),
                dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8),
                np.full((120, 100), 6.0), np.ones((120, 100), bool),
                np.full((120, 100), "6")]
    for bad in bad_maps:
        with pytest.raises(ValueError, match="classmap"):
            diagnose_face_disagreement(bad, heur)
    for kwargs in ({"heuristic_face": np.ones((10, 10), bool)},
                   {"heuristic_face": True},
                   {"heuristic_face": np.full((120, 100), 2)},
                   {"fg": np.zeros((10, 10), bool)},
                   {"fg": False},
                   {"fg": np.full((120, 100), 2)}):
        heur_arg = kwargs.pop("heuristic_face", heur)
        with pytest.raises(ValueError, match="bool mask"):
            diagnose_face_disagreement(cls, heur_arg, **kwargs)

    # Auxiliary evidence is dropped and named; the verdict and
    # cause still come from the usable geometry.
    for conf in (np.full((120, 100), np.nan),
                 np.full((120, 100), np.inf),
                 np.full((120, 100), 5.0),
                 np.full((120, 100), -1.0),
                 np.full((10, 10), 0.9),
                 np.full((120, 100), "x"),
                 np.ones((120, 100), bool), 0.9):
        rec = diagnose_face_disagreement(
            cls, heur, confidence=conf, face_box=FACE_BOX)
        assert rec["confidence"] is None
        assert rec["cause"].startswith("shifted")
        assert any("ignored unusable confidence" in e
                   for e in rec["cause_evidence"])
        json.dumps(rec, allow_nan=False)
    for box in ("abcd", (1, 2), (30, None, 70, 80),
                (30, 40, 70, float("inf")), (30, float("nan"),
                70, 80), (True, 40, 70, 80), (30, 40, 70, 80, 9)):
        rec = diagnose_face_disagreement(cls, heur, face_box=box)
        assert rec["cause"].startswith("shifted")
        assert rec["centroid_shift_face_heights"] == [0.0, 0.75]
        assert any("ignored unusable face_box" in e
                   for e in rec["cause_evidence"])
    # Finite no-height boxes keep the silent bbox fallback.
    rec = diagnose_face_disagreement(cls, heur,
                                     face_box=(0, 0, 0, 0))
    assert not any("face_box" in e for e in rec["cause_evidence"])
    for parts in ([("face", heur)], "face",
                  {"face": np.zeros((5, 5), bool)},
                  {"face": True},
                  {"face": np.full((120, 100), 2)},
                  {3: heur}):
        rec = diagnose_face_disagreement(cls, heur, parts=parts)
        assert rec["verdict"] == "disagree"
        assert any("ignored" in e and "part" in e or
                   "ignored unusable" in e
                   for e in rec["cause_evidence"])
    # A None part mask is still the caller's "absent", silent.
    rec = diagnose_face_disagreement(
        cls, heur, parts={"face": heur, "neck": None})
    assert rec["model_face_by_part"] == {"face": 0.25}
    assert not any("ignored" in e for e in rec["cause_evidence"])

    for record in (None, [], {}, {"cause": None},
                   {"cause": "x", "precision": "0.5",
                    "recall": 0.5, "area_ratio": 1},
                   {"cause": "x", "precision": float("nan"),
                    "recall": 0.5, "area_ratio": 1},
                   {"cause": "x", "precision": 0.5},
                   {"cause": "x",
                    "centroid_shift_face_heights": [0.1]},
                   {"cause": "x",
                    "centroid_shift_face_heights": "ab"},
                   {"cause": "x", "model_face_by_part": "face"},
                   {"cause": "x",
                    "model_face_by_part": {"face": "lots"}},
                   {"cause": "x",
                    "model_face_by_part": {"face": float("nan")}}):
        with pytest.raises(ValueError):
            summarize(record)
    # Healthy scene unchanged.
    rec = _scene((70, 110), conf=np.full((120, 100), 0.95))
    assert rec["cause"].startswith("shifted")
    assert "shifted" in summarize(rec)
