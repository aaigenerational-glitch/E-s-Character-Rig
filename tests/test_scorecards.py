"""Audit D6: training scorecards.

Fixtures replicate the stored traps: pipeline vs U-Net schemas in
one directory, round4's val_fb card sitting in the val chain (mean
looks like a regression, actually a different split + part set),
byte-identical parts between rounds, and a candidate that buys a
mean gain by sacrificing one family (gate must fail it).
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.scorecards import (FAMILIES, compare, family_means,
                                     family_of, format_report, gate,
                                     load_card, load_dir,
                                     section_problems, summarise)
from amvcharsplit.taxonomy import CLASSES

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _write(root, name, obj):
    path = os.path.join(root, name)
    with open(path, "w") as f:
        json.dump(obj, f)
    return path


def _pipeline(tag, split, parts):
    return {"tag": tag, "split": split, "n": 12,
            "mean_iou_full": dict(
                parts, _mean=sum(parts.values()) / len(parts))}


VAL = {"face": 0.87, "neck": 0.06, "back hair": 0.17,
       "topwear": 0.27, "arm-l": 0.43, "iris-l": 0.34}


def test_both_schemas_normalise_and_fb_card_splits_out():
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, "round0.json", _pipeline("baseline", "val",
                                               VAL))
        card = load_card(p)
        assert card["kind"] == "pipeline" and card["split"] == "val"
        assert "_mean" not in card["parts"]
        u = _write(d, "unet.json", {
            "tag": "round4", "val_miou": 0.75,
            "per_class": {"face": 0.94, "neck": 0.73},
            "val_fb_miou": 0.66,
            "per_class_fb": {"face": 0.89, "leg": 0.65},
            "data": ["train"], "epochs": 40})
        cards = load_card(u)
        assert [c["split"] for c in cards] == ["val", "val_fb"]
        assert all(c["kind"] == "unet" for c in cards)


def test_unknown_schema_is_reported_not_silently_skipped():
    with tempfile.TemporaryDirectory() as d:
        _write(d, "junk.json", {"tag": "x", "scores": {}})
        cards, problems = load_dir(d)
        assert cards == [] and len(problems) == 1


def test_val_fb_card_is_not_a_val_regression():
    with tempfile.TemporaryDirectory() as d:
        a = load_card(_write(d, "a.json",
                             _pipeline("round3", "val", VAL)))
        fb = dict(VAL, **{"leg-l": 0.60, "footwear-l": 0.68,
                          "face": 0.75})
        b = load_card(_write(d, "b.json",
                             _pipeline("round4", "val_fb", fb)))
        step = compare(a, b)
        assert not step["comparable"]
        assert step["mean_delta"] is None
        assert any("split" in r for r in
                   step["incomparable_reasons"])
        assert step["common_part_mean_delta"] is not None
        assert not gate(a, b)["pass"]


def test_pipeline_vs_unet_never_comparable():
    with tempfile.TemporaryDirectory() as d:
        a = load_card(_write(d, "a.json",
                             _pipeline("r", "val", VAL)))
        b = load_card(_write(d, "b.json", {
            "tag": "u", "val_miou": 0.9,
            "per_class": {"face": 0.94}}))[0]
        assert not compare(a, b)["comparable"]


def test_family_deltas_and_identical_parts_named():
    with tempfile.TemporaryDirectory() as d:
        a = load_card(_write(d, "a.json",
                             _pipeline("r1", "val", VAL)))
        better = dict(VAL, **{"back hair": 0.90, "neck": 0.19})
        b = load_card(_write(d, "b.json",
                             _pipeline("r2", "val", better)))
        step = compare(a, b)
        assert step["comparable"] and step["mean_delta"] > 0
        assert step["family_delta"]["hair"] > 0.7
        assert "face" in step["identical_parts"]


def test_gate_fails_family_sacrifice_despite_mean_gain():
    with tempfile.TemporaryDirectory() as d:
        a = load_card(_write(d, "a.json",
                             _pipeline("base", "val", VAL)))
        cand = dict(VAL, **{"back hair": 0.95, "topwear": 0.86,
                            "iris-l": 0.10})
        b = load_card(_write(d, "b.json",
                             _pipeline("cand", "val", cand)))
        verdict = gate(a, b)
        assert verdict["mean_delta"] > 0
        assert not verdict["pass"]
        assert any("eyes" in f or "iris-l" in f
                   for f in verdict["failures"])
        clean = load_card(_write(
            d, "c.json",
            _pipeline("clean", "val",
                      {k: v + 0.01 for k, v in VAL.items()})))
        assert gate(a, clean)["pass"]


def test_stored_corpus_chains_and_weakest():
    cards, problems = load_dir(os.path.join(
        ROOT, "training", "scorecards"))
    assert not problems and len(cards) >= 10
    summary = summarise(cards)
    assert "pipeline/val" in summary["chains"]
    assert "pipeline/val_fb" in summary["chains"]
    assert "unet/val" in summary["chains"]
    # The val chain improves baseline -> latest; the fb card must
    # not be inside it.
    val_tags = [c["tag"] for c in
                summary["chains"]["pipeline/val"]["cards"]]
    assert "round4" not in val_tags
    means = [c["mean"] for c in
             summary["chains"]["pipeline/val"]["cards"]]
    assert means[-1] > means[0] + 0.2
    report = format_report(cards, problems)
    assert "weakest in latest pipeline/val" in report
    assert "next-round gate" in report


def test_unusable_cards_refused_never_gate_passed():
    # A NaN candidate used to pass the gate (every comparison
    # against NaN is False), IoU 5.0/True/empty cards loaded
    # clean, a U-Net card with no val_miou got an invented mean
    # of 0.0, and wrong-shape cards crashed load_dir outright.
    import math
    bad = [
        {"tag": "nan", "split": "val",
         "mean_iou_full": {"face": float("nan"),
                           "_mean": float("nan")}},
        {"tag": "inf", "split": "val",
         "mean_iou_full": {"face": float("inf")}},
        {"tag": "over", "split": "val",
         "mean_iou_full": {"face": 5.0, "_mean": 9.9}},
        {"tag": "bool", "split": "val",
         "mean_iou_full": {"face": True}},
        {"tag": "neg", "split": "val",
         "mean_iou_full": {"face": -0.1}},
        {"tag": "str", "split": "val",
         "mean_iou_full": {"face": "0.9"}},
        {"tag": "empty", "split": "val", "mean_iou_full": {}},
        {"tag": "meanonly", "split": "val",
         "mean_iou_full": {"_mean": 0.9}},
        {"tag": "nomean", "per_class": {"face": 0.9}},
        {"tag": "nofbmean", "val_miou": 0.9,
         "per_class": {"face": 0.9},
         "per_class_fb": {"face": 0.8}},
        {"tag": "both", "split": "val", "val_miou": 0.9,
         "mean_iou_full": {"face": 0.9},
         "per_class": {"face": 0.9}},
        {"tag": 7, "split": "val",
         "mean_iou_full": {"face": 0.9}},
        {"tag": "x", "split": ["val"],
         "mean_iou_full": {"face": 0.9}},
        {"tag": "x", "split": "val", "mean_iou_full": "face"},
        [1, 2],
    ]
    with tempfile.TemporaryDirectory() as d:
        good = _write(d, "good.json",
                      _pipeline("base", "val", VAL))
        base = load_card(good)
        for i, obj in enumerate(bad):
            path = _write(d, f"bad{i}.json", obj)
            try:
                load_card(path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"bad card {i} loaded: {obj}")
        # load_dir names every bad card and still reads the good
        # one; a missing directory is a problem, not 0 clean cards.
        cards, problems = load_dir(d)
        assert [c["tag"] for c in cards] == ["base"], cards
        assert len(problems) == len(bad), problems
        cards, problems = load_dir(os.path.join(d, "nope"))
        assert cards == [] and len(problems) == 1
        # gate() on hand-built unusable cards fails, never passes.
        nan_card = dict(base, tag="nan", mean=float("nan"),
                        parts={k: float("nan") for k in VAL})
        assert math.isnan(nan_card["mean"])
        verdict = gate(base, nan_card)
        assert not verdict["pass"] and verdict["failures"]
        empty_card = dict(base, tag="empty", mean=0.0, parts={})
        assert not gate(empty_card, empty_card)["pass"]
        assert not gate(None, base)["pass"]
        assert not gate(base, [1, 2])["pass"]
        # CLI gate on an unusable candidate: clean rc 2.
        from amvcharsplit.split import main
        nan_path = _write(d, "nan.json", bad[0])
        assert main(["scorecards", "--gate", good,
                     nan_path]) == 2
        assert main(["scorecards", "--gate", good,
                     os.path.join(d, "missing.json")]) == 2
        assert main(["scorecards", "--gate", good, good]) == 0


def test_families_cover_every_emitted_class_through_taxonomy():
    # Cycle 5247: the literal family table listed only spellings
    # stored cards already carried, so hair strand/blush/hands/
    # sleeve/collar/bodice/bottomwear/belt/glasses/headwear/scene
    # and alias/view/piece/capitalised spellings fell into "other",
    # which family_means dropped -- a candidate trading bottomwear
    # + both sleeves away (-0.04 each, under the part line) passed
    # the family gate.  Every emitted base now sits in exactly one
    # family; recorded gaps and lookalikes stay visible "other".
    seen = {}
    for fam, bases in FAMILIES.items():
        for base in bases:
            assert base not in seen, base
            seen[base] = fam
    for base, (_fam, _kind, status) in CLASSES.items():
        if status == "emitted":
            assert family_of(base) == seen[base], base
        else:
            assert family_of(base) == "other", base
    spellings = {
        "hair strand 01": "hair", "blush-l": "face",
        "hands": "body", "sleeve-l": "garment", "collar": "garment",
        "bodice": "garment", "skirt": "garment",
        "bottomwear piece 01": "garment", "belt": "accessory",
        "glasses": "accessory", "headwear": "accessory",
        "background": "scene", "prop": "scene", "ears-l": "face",
        "legs": "body", "iris-l (full circle)": "eyes",
        "front topwear": "garment", "Face": "face",
        "hair": "hair", "tail-l": "hair",
        "topwearXYZ": "other", "faceplate": "other",
        "handwear": "other", "hosiery": "garment",
        "hosiery-l": "garment",
    }
    for name, fam in spellings.items():
        assert family_of(name) == fam, (name, family_of(name))
    assert family_of(None) == "other"
    # The gate escape, end to end: garment parts beyond topwear
    # collapse together and the family gate must fail it.
    parts = {"topwear": 0.50, "bottomwear": 0.50, "sleeve-l": 0.50,
             "sleeve-r": 0.50, "face": 0.50}
    with tempfile.TemporaryDirectory() as d:
        a = load_card(_write(d, "a.json",
                             _pipeline("base", "val", parts)))
        cand = dict(parts, **{"bottomwear": 0.46, "sleeve-l": 0.46,
                              "sleeve-r": 0.46})
        b = load_card(_write(d, "b.json",
                             _pipeline("cand", "val", cand)))
        verdict = gate(a, b)
        assert not verdict["pass"], verdict
        assert any("garment" in f for f in verdict["failures"])
        # Unknown parts are reported, not dropped from the table.
        odd = dict(a, parts={"face": 0.5, "mystery": 0.4})
        assert family_means(odd) == {"face": 0.5, "other": 0.4}
    # Stored cards keep their exact family means (no "other").
    cards, problems = load_dir(os.path.join(
        ROOT, "training", "scorecards"))
    assert not problems
    for card in cards:
        assert "other" not in family_means(card), card["tag"]


def test_joined_unknown_gap_parts_named_never_gate_passed():
    # Cycle 5284 (mirror of gate 10 / corpus 5283): a card
    # scoring "front hair combined" as one part filed it under
    # family "other" and, with the same joined part on both
    # sides, passed the next-round gate clean.  Unknown and
    # recorded-gap parts are now named per card and fail the
    # gate on either side; view-N, alias/capitalised, twin and
    # legacy synth hair spellings stay clean.
    joined = dict(VAL, **{"front hair combined": 0.50})
    with tempfile.TemporaryDirectory() as d:
        base = load_card(_write(d, "a.json",
                                _pipeline("base", "val", joined)))
        cand = load_card(_write(
            d, "b.json",
            _pipeline("cand", "val",
                      {k: v + 0.05 for k, v in joined.items()})))
        assert len(base["section_problems"]) == 1
        assert "front hair combined" in \
            base["section_problems"][0]
        verdict = gate(base, cand)
        assert not verdict["pass"] and verdict["comparable"]
        assert verdict["mean_delta"] > 0
        assert any("baseline section problem" in f
                   for f in verdict["failures"])
        assert any("candidate section problem" in f
                   for f in verdict["failures"])
        step = compare(base, cand)
        assert step["section_problems"]["from"] == \
            base["section_problems"]
        # Candidate-only join (incomparable part set): named
        # beside the incomparability, never just that.
        clean = load_card(_write(d, "c.json",
                                 _pipeline("clean", "val", VAL)))
        assert clean["section_problems"] == []
        verdict = gate(clean, cand)
        assert not verdict["pass"]
        assert any("candidate section problem" in f
                   for f in verdict["failures"])
        assert any("not comparable" in f
                   for f in verdict["failures"])
        # U-Net cards carry it too, per split.
        cards = load_card(_write(d, "u.json", {
            "tag": "u", "val_miou": 0.9,
            "per_class": {"face": 0.9, "handwear": 0.5},
            "val_fb_miou": 0.8,
            "per_class_fb": {"face": 0.8, "mystery": 0.5}}))
        assert "recorded-gap" in cards[0]["section_problems"][0]
        assert "unknown section" in \
            cards[1]["section_problems"][0]
        # Report + summary name it; CLI read is not clean.
        report = format_report([base], [])
        assert "section problem" in report
        summary = summarise([base])
        assert summary["chains"]["pipeline/val"]["cards"][0][
            "section_problems"] == base["section_problems"]
        from amvcharsplit.split import main
        assert main(["scorecards", d]) == 1
    # Hand-built cards: derived from part names, stale field
    # cannot hide a join; clean spellings stay clean.
    for name in ("view 1 face", "Face", "front topwear",
                 "face_inpainted", "hair", "tail-l", "fall",
                 "hosiery-l"):
        assert section_problems({"parts": {name: 0.5}}) == [], name
    for name in ("face+neck", "view 2 front hair combined",
                 "handwear", "topwearXYZ"):
        assert section_problems({"parts": {name: 0.5}}), name
    assert section_problems({"parts": {7: 0.5}})
    assert section_problems(None) == []
    # Stored cards: no section problems, gate still passes a
    # clean improvement.
    cards, problems = load_dir(os.path.join(
        ROOT, "training", "scorecards"))
    assert not problems
    assert all(c["section_problems"] == [] for c in cards)


if __name__ == "__main__":
    test_both_schemas_normalise_and_fb_card_splits_out()
    test_unknown_schema_is_reported_not_silently_skipped()
    test_val_fb_card_is_not_a_val_regression()
    test_pipeline_vs_unet_never_comparable()
    test_family_deltas_and_identical_parts_named()
    test_gate_fails_family_sacrifice_despite_mean_gain()
    test_stored_corpus_chains_and_weakest()
    test_unusable_cards_refused_never_gate_passed()
    test_families_cover_every_emitted_class_through_taxonomy()
    test_joined_unknown_gap_parts_named_never_gate_passed()
    print("test_scorecards: 10 passed")
