"""Hard-negative mining (audit C3): flag parsing, dedupe across
reruns, and the promotion gate that keeps unverified candidates
out of ground truth."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from amvcharsplit.hardneg import (classify_flag, format_report,
                                  mine_hard_negatives, promote,
                                  promotion_blockers)


def test_foreign_cluster_named_confusion():
    r = classify_flag("footwear-l contains hair-coloured cluster "
                      "(1,126px, 4% of the layer)")
    assert r["category"] == "foreign-cluster"
    assert r["label"] == "hair-in-footwear"
    assert (r["host_base"], r["host_side"]) == ("footwear", "l")
    assert r["px"] == 1126 and r["pct"] == 4.0


def test_piece_and_view_stripped_from_host():
    r = classify_flag("side: back hair piece 03 contains "
                      "skin-coloured cluster (100px, 12% of the layer)")
    assert r["host_base"] == "back hair"
    assert r["label"] == "body-in-back-hair"
    assert r["flag"].startswith("side:")  # original preserved


def test_fragmentation_severity_is_outside_largest():
    worse = classify_flag("leg-l: 33 separate components "
                          "(largest 29%), not one piece")
    better = classify_flag("leg-l: 3 separate components "
                           "(largest 93%), not one piece")
    assert worse["pct"] == 71.0 and better["pct"] == 7.0


def test_mostly_body_purity_and_giant_and_sliver():
    assert classify_flag(
        "Hair strand 02: 100% non-hair pixels (footwear 46%) "
        "-- layer is mostly body, not hair")["category"] == "hair-purity"
    g = classify_flag("arm-l: 9,000px = 40% of the figure -- too "
                      "large for a arm layer (cap 12%)")
    assert g["category"] == "giant-layer" and g["px"] == 9000
    assert classify_flag("arm-r is a sliver (0.1% of figure)"
                         )["category"] == "sliver-layer"


def test_missing_and_unclassified_never_dropped():
    assert classify_flag("arm-l missing: no arm or sleeve layer "
                         "on the l side")["category"] == "missing-part"
    r = classify_flag("something nobody has seen before")
    assert r["category"] == "unclassified" and r["host"] is None
    assert classify_flag(None)["category"] == "unclassified"


def test_current_qa_flag_wordings_classify():
    # Loop cycle 5240: hardneg's patterns predated gate 8's
    # "missing or empty" wording and gate 9's debris flag, so
    # 205 omission + 94 gate-9 stored fail flags mined as
    # unclassified (unpromotable, invisible to ranking), and
    # gate 7's eyewhite flag only matched the bare spelling.
    r = classify_flag(
        "front: eyewhite-l missing or empty: the eye stack is "
        "incomplete and no recorded absence -- omission gate")
    assert r["category"] == "missing-part", r
    assert (r["host_base"], r["host_side"]) == ("eyewhite", "l")
    r = classify_flag(
        "leg-l/leg-r missing or empty: footwear layers exist "
        "but no legs connect them and no recorded absence -- "
        "omission gate")
    assert r["category"] == "missing-part", r
    assert r["host_base"] == "leg-l/leg-r" and r["host_side"] is None
    assert classify_flag(
        "arm-l missing: no arm or sleeve layer on the l side"
    )["category"] == "missing-part"
    r = classify_flag(
        "front hair: 22% detached debris (24 stray components) "
        "-- debris/fragmentation gate")
    assert r["category"] == "detached-debris" and r["pct"] == 22.0, r
    assert r["host_base"] == "front hair"
    r = classify_flag(
        "hair base: 14% detached debris (136 stray components); "
        "248 components; 185 speck components (<=5px) -- "
        "debris/fragmentation gate")
    assert r["category"] == "detached-debris" and r["pct"] == 14.0, r
    r = classify_flag(
        "topwear: 104 components; 91 speck components (<=5px) "
        "-- debris/fragmentation gate")
    assert r["category"] == "fragmentation" and r["pct"] is None, r
    # Impossible share / unknown prong: still unclassified,
    # never ranked on a number nobody measured.
    for flag in (
            "topwear: 999% detached debris (3 stray components) "
            "-- debris/fragmentation gate",
            "topwear: something else -- debris/fragmentation gate"):
        assert classify_flag(flag)["category"] == "unclassified", flag
    for flag in (
            "front: front eyewhite-l: only 40% of its pixels "
            "are white -- eyewhite is not white",
            "view 1: eyewhite-r piece 01: only 40% of its "
            "pixels are white",
            "Eyewhite-l_inpainted: only 40% of its pixels "
            "are white"):
        r = classify_flag(flag)
        assert r["category"] == "eyewhite-not-white", (flag, r)
        assert r["host_base"] == "eyewhite" and r["pct"] == 60.0
    # The eyewhite wording on a non-eyewhite host is not
    # gate 7's flag and stays unclassified.
    assert classify_flag(
        "face: only 40% of its pixels are white"
    )["category"] == "unclassified"


def test_gate10_11_and_piece_span_wordings_classify():
    # Loop cycle 5241: gates 10/11 and the piece-span flag
    # postdated hardneg's patterns too -- the last 49 stored
    # unclassified flags were exactly these wordings.
    r = classify_flag(
        "leg-l: 63% of its 980 claimed pixels are "
        "semi-transparent fringe -- a feather ghost, not a "
        "solid piece -- alpha gate")
    assert r["category"] == "feather-ghost", r
    assert (r["host_base"], r["host_side"]) == ("leg", "l")
    assert r["px"] == 980 and r["pct"] == 63.0
    r = classify_flag(
        "side mouth: 1px layer shipped as a section, too "
        "small to animate -- structural gate")
    assert r["category"] == "degenerate-layer", r
    assert r["host_base"] == "mouth" and r["px"] == 1
    r = classify_flag(
        "side back hair piece 01: empty layer shipped as a "
        "section (0px) -- structural gate")
    assert r["category"] == "degenerate-layer", r
    assert r["host_base"] == "back hair" and r["px"] == 0
    r = classify_flag(
        "side: back hair piece 04: piece spans 120px = 74% "
        "of the figure height -- pieces not separated")
    assert r["category"] == "piece-too-tall", r
    assert r["host_base"] == "back hair"
    assert r["px"] == 120 and r["pct"] == 74.0
    r = classify_flag(
        "neck: layer file 'neck.png' is missing "
        "-- structural gate")
    assert r["category"] == "missing-layer-file", r
    assert r["host_base"] == "neck"
    # Aggregate writer defects classify with no host: counted
    # and ranked, but promotion still refuses them for naming
    # no single host part.
    ok = {"verifier": "John", "crop": "crops/x.png",
          "verdict": "confirmed"}
    for flag, category in (
            ("4,720 transparent pixels carry RGB across 3 "
             "layer(s) (back hair piece 04, leg-r, topwear) "
             "-- invisible source colour under the cutouts, "
             "a fringe hazard in AE -- alpha gate",
             "transparent-rgb"),
            ("output is 31% semi-transparent (9,000/29,000 "
             "claimed pixels) -- systematically feathered, "
             "not clean cel pieces -- alpha gate",
             "overall-feathered"),
            ("dangling/invalid parents: iris-l (full circle) "
             "-> missing 'eyewhite-l' -- the rig silently "
             "loses these links -- structural gate",
             "dangling-parents"),
            ("manifest disagrees with written PNGs: neck "
             "pixels manifest 1215 vs PNG 1176 "
             "-- structural gate", "manifest-disagreement"),
            ("duplicate layer names ['leg-l']: later layers "
             "shadow earlier ones in every name-keyed "
             "consumer -- structural gate", "duplicate-layers"),
            ("composite_order mismatch: composite_order is "
             "not z-sorted (draw order contradicts z-order) "
             "-- structural gate", "composite-mismatch")):
        r = classify_flag(flag)
        assert r["category"] == category, (flag, r)
        assert r["host"] is None and r["host_base"] is None
        assert promotion_blockers(
            {"category": category, "host_base": r["host_base"]},
            ok)
    r = classify_flag(
        "4,720 transparent pixels carry RGB across 3 layer(s) "
        "(leg-r) -- invisible source colour under the "
        "cutouts, a fringe hazard in AE -- alpha gate")
    assert r["px"] == 4720
    # Impossible shares stay unclassified, as everywhere else.
    for flag in (
            "leg-l: 999% of its 980 claimed pixels are "
            "semi-transparent fringe -- a feather ghost, not "
            "a solid piece -- alpha gate",
            "back hair piece 04: piece spans 120px = 174% of "
            "the figure height -- pieces not separated",
            "output is 131% semi-transparent (9,000/29,000 "
            "claimed pixels) -- systematically feathered, "
            "not clean cel pieces -- alpha gate"):
        assert classify_flag(flag)["category"] == \
            "unclassified", flag


def test_scene_layer_file_and_missing_view_wordings_classify():
    # Loop cycle 5242: gate 12 (scene), the layer-file gate
    # and the sheet missing-view flag postdated hardneg's
    # patterns too.  No stored qa.json carries them yet, so
    # the first such failure would have mined as unclassified.
    r = classify_flag(
        "front prop: parented to 'torso'; scene layers sit "
        "behind the character, never rigged to it "
        "-- scene gate")
    assert r["category"] == "scene-parented", r
    assert r["host_base"] == "prop"
    # A lookalike host is not a scene layer.
    assert classify_flag(
        "backgroundXYZ: parented to 'torso'; scene layers "
        "sit behind the character, never rigged to it "
        "-- scene gate")["category"] == "unclassified"
    for flag, category, host in (
            ("background is not first in composite_order "
             "('face' draws under the plate) -- scene gate",
             "scene-order", "background"),
            ("prop draws in front of the face in "
             "composite_order -- scene gate",
             "scene-order", "prop"),
            ("scene requested but no background plate "
             "shipped -- scene gate",
             "scene-missing-plate", "background"),
            ("scene requested but no prop layer and no "
             "recorded absence -- silent scene failure "
             "-- scene gate",
             "scene-missing-plate", "prop")):
        r = classify_flag(flag)
        assert r["category"] == category, (flag, r)
        assert r["host_base"] == host, (flag, r)
    # Coverage severity is the uncovered share, so a worse
    # plate ranks above a nearly-full one.
    r = classify_flag(
        "background plate covers 42.0% of the canvas; the "
        "plate contract is full-canvas -- scene gate")
    assert r["category"] == "scene-background-coverage", r
    assert r["host_base"] == "background" and r["pct"] == 58.0
    r = classify_flag(
        "prop: 120px shipped; split only emits a prop at "
        ">=400px, so this is stale or hand-edited "
        "-- scene gate")
    assert r["category"] == "scene-prop-too-small", r
    assert r["host_base"] == "prop" and r["px"] == 120
    r = classify_flag(
        "prop contains 4,652px of the face (100% of the "
        "face plate); character core in the furniture layer "
        "-- scene gate")
    assert r["category"] == "scene-prop-contains-face", r
    assert r["host_base"] == "prop" and r["foreign"] == "face"
    assert r["px"] == 4652 and r["pct"] == 100.0
    for flag in (
            "neck: layer file 'neck.png' is not a regular "
            "file (a folder sits where its PNG should be) "
            "-- layer-file gate",
            "side neck: layer file 'neck.png' is 100x100, "
            "not the 800x1000 canvas; layers are full-canvas "
            "plates, so it cannot be judged (or imported) "
            "in canvas coordinates -- layer-file gate",
            "neck: layer file 'neck.png' has no alpha "
            "channel (mode RGB); it is an opaque slab, not "
            "a cut-out section -- layer-file gate",
            "neck: layer file 'neck.png' is unreadable as "
            "an image (cannot identify image file "
            "'/x (1).png'); a corrupt or truncated copy "
            "-- layer-file gate"):
        r = classify_flag(flag)
        assert r["category"] == "layer-file-unusable", (flag, r)
        assert r["host_base"] == "neck", (flag, r)
    # The missing-view flag names a view, not a part: counted
    # and ranked, but promotion still refuses it.
    r = classify_flag(
        "back: view declared in manifest but has no layers "
        "-- its split failed or every layer was dropped; "
        "the sheet is incomplete")
    assert r["category"] == "missing-view", r
    assert r["host"] is None and r["host_base"] is None
    ok = {"verifier": "John", "crop": "crops/x.png",
          "verdict": "confirmed"}
    assert promotion_blockers(
        {"category": "missing-view",
         "host_base": r["host_base"]}, ok)
    # Impossible shares stay unclassified, as everywhere else.
    for flag in (
            "background plate covers 142.0% of the canvas; "
            "the plate contract is full-canvas -- scene gate",
            "prop contains 4652px of the face (150% of the "
            "face plate); character core in the furniture "
            "layer -- scene gate"):
        assert classify_flag(flag)["category"] == \
            "unclassified", flag


def _write_output(root, name, source, flags, layers=()):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "qa.json"), "w") as f:
        json.dump({"verdict": "fail", "fail_flags": flags}, f)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": f"/x/{source}",
                   "layers": list(layers)}, f)


def test_mine_dedupes_reruns_and_ranks_by_distinct_sources():
    tmp_path = tempfile.mkdtemp()
    flag = ("footwear-l contains hair-coloured cluster "
            "(126px, 4% of the layer)")
    strong = ("footwear-l contains hair-coloured cluster "
              "(4,440px, 90% of the layer)")
    layer = {"name": "footwear-l", "file": "footwear-l.png",
             "bbox": [1, 2, 3, 4]}
    # Same source rerun 3x + one other source; strongest example wins.
    for i in range(3):
        _write_output(tmp_path, f"rerun{i}", "a.jpg", [flag])
    _write_output(tmp_path, "other", "b.jpg", [strong], [layer])
    # A confusion repeated more often but on ONE source only.
    for i in range(5):
        _write_output(tmp_path, f"one{i}", "a.jpg",
                      ["neck: 4 separate components (largest 90%), "
                       "not one piece"])
    result = mine_hard_negatives(tmp_path)
    top = result["candidates"][0]
    assert top["label"] == "hair-in-footwear"
    assert top["occurrences"] == 4
    assert top["distinct_outputs"] == 4
    assert top["distinct_sources"] == 2
    assert top["max_pct"] == 90.0 and top["max_px"] == 4440
    assert top["crop_target"]["file"] == "footwear-l.png"
    assert top["crop_target"]["bbox"] == [1, 2, 3, 4]
    assert top["status"] == "unverified-candidate"
    assert top["ground_truth"] is False
    assert "none is ground truth" in format_report(result)


def test_promotion_gate():
    cand = {"category": "foreign-cluster", "host_base": "footwear",
            "status": "unverified-candidate", "ground_truth": False}
    assert promotion_blockers(cand, None)
    assert promotion_blockers(cand, {"verifier": "John",
                                     "verdict": "confirmed"})
    ok = {"verifier": "John", "crop": "crops/footwear-l.png",
          "verdict": "confirmed"}
    promoted = promote(cand, ok)
    assert promoted["ground_truth"] is True
    assert promoted["status"] == "verified"
    assert cand["ground_truth"] is False  # original untouched
    # Unclassified can never be promoted, however verified.
    bad = dict(cand, category="unclassified")
    try:
        promote(bad, ok)
    except ValueError as e:
        assert "unclassified" in str(e)
    else:
        raise AssertionError("unclassified promoted")


def test_unusable_inputs_never_promote_crash_or_read_clean():
    ok = {"verifier": "John", "crop": "crops/x.png",
          "verdict": "confirmed"}
    real = {"category": "foreign-cluster", "host_base": "footwear",
            "status": "unverified-candidate", "ground_truth": False}
    # Only a real mined candidate can become ground truth: an
    # empty/invented candidate, or a non-string verifier/crop,
    # used to flip ground_truth=True (or crash the gate).
    for bad_cand in ({}, {"category": None},
                     {"category": "whatever", "host_base": "leg"},
                     {"category": "foreign-cluster"},
                     {"category": "foreign-cluster", "host_base": " "},
                     [], "candidate", None):
        assert promotion_blockers(bad_cand, ok), bad_cand
        try:
            promote(bad_cand, ok)
        except ValueError:
            pass
        else:
            raise AssertionError(f"promoted {bad_cand!r}")
    for bad_ver in ({"verifier": 123, "crop": ["x"],
                     "verdict": "confirmed"},
                    {"verifier": "  ", "crop": " ",
                     "verdict": "confirmed"},
                    "John", [], None):
        assert promotion_blockers(real, bad_ver), bad_ver
    assert promote(real, ok)["ground_truth"] is True
    # A malformed or impossible percentage is not a measurement:
    # the flag stays unclassified (never ranked or promoted),
    # instead of crashing float() or ranking at 999% / -50%.
    for flag in (
            "leg-l contains hair-coloured cluster "
            "(10px, 1..2% of the layer)",
            "leg-l contains hair-coloured cluster "
            "(10px, 999% of the layer)",
            "leg-l: 3 separate components (largest 150%)",
            "eyewhite-l: only 150% of its pixels are white"):
        assert classify_flag(flag)["category"] == "unclassified", flag
    # Wrong-shape stored files are counted unreadable / lose
    # provenance, never crash the run or read as clean.
    tmp = tempfile.mkdtemp()

    def out(name, qa, manifest=None):
        d = os.path.join(tmp, name)
        os.makedirs(d)
        with open(os.path.join(d, "qa.json"), "w") as f:
            json.dump(qa, f)
        if manifest is not None:
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump(manifest, f)

    out("listqa", ["x"])
    out("stringflags", {"fail_flags": "leg-l missing"})
    out("noflags", {"verdict": "pass"})
    out("listmanifest", {"fail_flags": ["leg-l missing: x"]},
        ["not", "a", "dict"])
    out("badmanifest", {"fail_flags": ["arm-r missing: x"]},
        {"source": 123,
         "layers": [{"name": ["arm-r"], "file": "x.png"},
                    {"name": "arm-r", "file": 7, "bbox": "nope"}]})
    result = mine_hard_negatives(tmp)
    assert result["qa_files_scanned"] == 5
    assert result["qa_files_unreadable"] == 3
    hosts = {c["host_base"] for c in result["candidates"]}
    assert hosts == {"leg", "arm"}
    arm = next(c for c in result["candidates"]
               if c["host_base"] == "arm")
    assert arm["sources"] == []  # non-string source: no provenance
    assert arm["crop_target"]["file"] is None
    assert arm["crop_target"]["bbox"] is None
    # A missing root is an error, not "0 candidates, all clean".
    try:
        mine_hard_negatives(os.path.join(tmp, "nope"))
    except ValueError as e:
        assert "not a directory" in str(e)
    else:
        raise AssertionError("missing root read as clean")
    # top=-1 used to print "and 2 more" for one candidate.
    for bad_top in (-1, 1.5, "3", True, None):
        try:
            format_report(result, top=bad_top)
        except ValueError:
            pass
        else:
            raise AssertionError(f"top={bad_top!r} accepted")
    assert "hard-negative candidates" in format_report(result, top=0)


def test_cli_wiring_pin():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(root, "amvcharsplit", "split.py")).read()
    assert '"hard-negatives"' in src
    assert "from .hardneg import" in src


def test_unknown_combined_section_wordings_classify():
    # Loop cycle 5277: gate 10's unknown/combined flag (cycle
    # 5276) postdated hardneg's patterns -- the only two
    # unclassified flags in the stored corpus (2 of 8,072,
    # both sheet combine proofs) were this wording, so a
    # joined piece mined unranked with no crop target.  QA
    # writes the host as a repr; the recovered host must name
    # the manifest layer exactly for the crop target.
    both = ("'front hair combined': unknown section "
            "(combined/lookalike name, pixels unaccounted); "
            "combined layer of ['front back hair piece 01', "
            "'front back hair piece 02'] -- a joined piece, "
            "not its own section -- structural gate")
    r = classify_flag(both)
    # Both reasons in one flag: the joined piece owns it.
    assert r["category"] == "combined-layer", r
    assert r["host"] == "front hair combined"
    assert r["host_base"] == "front hair combined"
    assert r["host_family"] is None
    r = classify_flag(
        "'hair': unknown section (combined/lookalike name, "
        "pixels unaccounted) -- structural gate")
    assert r["category"] == "unknown-section", r
    assert r["host"] == "hair" and r["host_base"] == "hair"
    # A recorded combine under a known name, with and without
    # the constituent list.
    for flag in (
            "'hair strand 01': combined layer of "
            "['hair strand 01', 'hair strand 02'] -- a joined "
            "piece, not its own section -- structural gate",
            "'topwear': combined layer -- a joined piece, "
            "not its own section -- structural gate"):
        r = classify_flag(flag)
        assert r["category"] == "combined-layer", r
    assert classify_flag(
        "'hair strand 01': combined layer of ['a', 'b'] -- "
        "a joined piece, not its own section -- structural "
        "gate")["host_base"] == "hair strand"
    # Sheet view prefix is provenance, not part of the host.
    r = classify_flag("front: " + both)
    assert r["category"] == "combined-layer", r
    assert r["host"] == "front hair combined"
    # Unnamed hosts classify host-less: counted, but the
    # promotion gate still refuses them (no crop target).
    for flag, category in (
            ("None: unknown section (combined/lookalike "
             "name, pixels unaccounted) -- structural gate",
             "unknown-section"),
            ("'': unknown section (combined/lookalike name, "
             "pixels unaccounted) -- structural gate",
             "unknown-section"),
            ("None: unknown section (combined/lookalike "
             "name, pixels unaccounted); combined layer -- "
             "a joined piece, not its own section "
             "-- structural gate", "combined-layer")):
        r = classify_flag(flag)
        assert r["category"] == category, r
        assert r["host"] is None and r["host_base"] is None
        ok = {"verifier": "John", "crop": "crops/x.png",
              "verdict": "confirmed"}
        assert promotion_blockers(
            {"category": category, "host_base": None}, ok)
    # Reasons that disagree with the host are not QA's
    # wording (gate 10 always adds the unknown reason for an
    # unknown/non-string host, and never for a known one,
    # view-N sheet labels included): left unclassified.
    for flag in (
            "'face': unknown section (combined/lookalike "
            "name, pixels unaccounted) -- structural gate",
            "'view 1 face': unknown section "
            "(combined/lookalike name, pixels unaccounted) "
            "-- structural gate",
            "'hair': combined layer -- a joined piece, not "
            "its own section -- structural gate",
            "None: combined layer -- a joined piece, not "
            "its own section -- structural gate",
            "'front hair combined': unknown section "
            "(combined/lookalike name, pixels unaccounted) "
            "-- scene gate"):
        assert classify_flag(flag)["category"] == \
            "unclassified", flag
    # End to end: the mined candidate carries the crop target
    # of the combined layer itself.
    tmp_path = tempfile.mkdtemp()
    _write_output(
        tmp_path, "proof", "sheet.jpg", [both],
        [{"name": "front hair combined",
          "file": "layers/L046_front_hair_combined.png",
          "bbox": [120, 19, 137, 47]}])
    cand = mine_hard_negatives(tmp_path)["candidates"][0]
    assert cand["category"] == "combined-layer", cand
    assert cand["crop_target"]["layer"] == \
        "front hair combined"
    assert cand["crop_target"]["file"] == \
        "layers/L046_front_hair_combined.png"
    assert cand["crop_target"]["bbox"] == [120, 19, 137, 47]
