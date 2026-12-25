"""Audit B12: piece-count control prototype.

Fixture replicates the stored pattern: a completed topwear base
with numbered pieces carved from it -- one redundant duplicate
(same colour as the base underneath, stored full-body back-hair
03/04 + topwear piece 01), one empty piece (stored sheet side
back-hair 01/03), one foreign-colour piece that must NOT be
buried in the base, and enough coherent colour-close pieces to
exceed the topwear budget so the smallest are budget-merged.
Coherent hair strands are physics sections and are never merged.
A small coherent group must produce zero merges -- the judge is
not always-merge.  Merges never cross view/base/side.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from amvcharsplit.piececount import format_report, judge_pieces

W, H = 220, 180
TOP = (240, 230, 215, 255)
TOP_SHADE = (225, 210, 190, 255)
FOREIGN = (20, 30, 200, 255)
HAIR = (120, 80, 60, 255)


def _result(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, arr, parent) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        Image.fromarray(arr).save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname,
                       "kind": "cutout", "parent": parent})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def _rect(x0, y0, x1, y1, colour):
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[y0:y1, x0:x1] = colour
    return arr


def test_merges_drops_foreign_and_budget(tmp_path):
    specs = [("topwear", _rect(20, 20, 200, 160, TOP), None)]
    # piece 01: redundant duplicate of the base underneath.
    specs.append(("topwear piece 01",
                  _rect(30, 30, 80, 90, TOP), "topwear"))
    # piece 02: empty (stored sheet pattern).
    specs.append(("topwear piece 02",
                  np.zeros((H, W, 4), dtype=np.uint8), "topwear"))
    # piece 03: foreign colour mass on the base -- keep separate.
    specs.append(("topwear piece 03",
                  _rect(90, 30, 130, 90, FOREIGN), "topwear"))
    # pieces 04-08: coherent shaded panels, colour-close to base.
    # Budget is 4; kept after drop/merge/foreign = 03 + 04..08 = 6,
    # so the two smallest coherent panels budget-merge.
    for i, w in enumerate([50, 40, 30, 20, 10], start=4):
        x = 20 + (i - 4) * 36
        specs.append((f"topwear piece {i:02d}",
                      _rect(x, 110, x + w, 150, TOP_SHADE),
                      "topwear"))
    # Coherent strands: physics sections, never merged.
    specs.append(("hair base", _rect(20, 10, 200, 40, HAIR), None))
    specs.append(("Hair strand 01",
                  _rect(30, 10, 60, 170, HAIR), "hair base"))
    specs.append(("Hair strand 02",
                  _rect(80, 10, 110, 170, HAIR), "hair base"))

    d = _result(str(tmp_path), specs)
    out = os.path.join(str(tmp_path), "proto")
    report = judge_pieces(d, out)
    assert not report["problems"], format_report(report)
    groups = {(g["view"], g["base"]): g for g in report["groups"]}
    top = groups[(None, "topwear")]
    by_name = {r["name"]: r for r in top["pieces"]}
    assert by_name["topwear piece 01"]["verdict"] == \
        "merge-into-base"
    assert "redundant duplicate" in \
        by_name["topwear piece 01"]["reason"]
    assert by_name["topwear piece 02"]["verdict"] == "drop-empty"
    assert by_name["topwear piece 03"]["verdict"] == \
        "foreign-suspect-keep-separate"
    budget_merged = [r["name"] for r in top["pieces"]
                     if "budget merge" in r.get("reason", "")]
    assert sorted(budget_merged) == ["topwear piece 07",
                                     "topwear piece 08"], \
        format_report(report)
    assert top["pieces_after"] == top["budget"] == 4
    assert top["merged_file"]
    merged = np.asarray(Image.open(
        os.path.join(out, top["merged_file"])))
    assert (merged[:, :, 3] > 12).sum() == 180 * 140
    strands = groups[(None, "hair strand")]
    assert all(r["verdict"] == "keep-own-section"
               for r in strands["pieces"])
    s = report["summary"]
    assert s["merges_proposed"] == 3 and s["drops_proposed"] == 1
    assert s["layers_after_proposal"] == s["layers_before"] - 4
    # Input untouched.
    stored = np.asarray(Image.open(
        os.path.join(d, "layers/L001.png")))
    assert (stored == specs[1][1]).all()


def test_coherent_group_zero_merges(tmp_path):
    specs = [("back hair", _rect(20, 20, 200, 160, HAIR), None),
             ("back hair piece 01",
              _rect(30, 30, 90, 150, (150, 100, 70, 255)),
              "back hair"),
             ("back hair piece 03",
              _rect(110, 30, 170, 150, (100, 65, 50, 255)),
              "back hair")]
    d = _result(str(tmp_path), specs)
    report = judge_pieces(d, os.path.join(str(tmp_path), "proto"))
    g = report["groups"][0]
    assert all(r["verdict"] == "keep-own-section"
               for r in g["pieces"]), format_report(report)
    assert g["numbering_gaps"] == [2]
    assert g["renumber_kept"] == {"back hair piece 01": 1,
                                  "back hair piece 03": 2}
    assert report["summary"]["merges_proposed"] == 0
    assert report["summary"]["drops_proposed"] == 0


def test_unusable_plates_and_shapes_named(tmp_path):
    # Cycle 5207, mirror of edge-clean 5206: wrong shapes
    # crashed judge_pieces, an alpha-less base/piece converted
    # to a full-canvas slab, a thumbnail crashed the overlap
    # arithmetic, duplicate names overwrote the original
    # piece/base, a sibling-parent or missing-base merge was
    # counted with no merged file, a healthy edge-touching
    # piece crashed the composite, and an unreadable manifest
    # wrote no report.json.
    root = str(tmp_path)

    def specs():
        return [("topwear", _rect(20, 20, 200, 160, TOP), None),
                ("topwear piece 01",
                 _rect(30, 30, 80, 90, TOP), "topwear"),
                ("topwear piece 02",
                 _rect(90, 30, 130, 90, TOP_SHADE), "topwear")]

    counter = [0]

    def case(mutate=None, spec_list=None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        d = _result(sub, spec_list or specs())
        if mutate:
            with open(os.path.join(d, "manifest.json")) as f:
                man = json.load(f)
            mutate(d, man)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump(man, f)
        out = os.path.join(sub, "proto")
        return d, out, judge_pieces(d, out)

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    def group(report, base="topwear"):
        return next(g for g in report["groups"]
                    if g["base"] == base)

    def verdict(report, name, base="topwear"):
        return next(r["verdict"] for r in group(report, base)
                    ["pieces"] if r["name"] == name)

    # Wrong shapes beside a healthy group: named, pieces judge.
    def wrong_shapes(d, man):
        man["layers"] += ["oops", {"name": 7, "file": "x.png"},
                          {"file": "x.png"},
                          {"name": "neck", "file": 7},
                          {"name": "topwear piece 09",
                           "file": "layers/L001.png",
                           "parent": 7}]
    _d, _o, report = case(wrong_shapes)
    text = "\n".join(report["problems"])
    for needle in ("not an object", "unusable name 7",
                   "unusable name None", "unusable file 7",
                   "unusable parent 7"):
        assert needle in text, needle
    assert verdict(report, "topwear piece 01") == \
        "merge-into-base"
    assert verdict(report, "topwear piece 02") == \
        "keep-own-section"

    # List manifest / string layers / missing manifest:
    # named problems and report.json always written.
    for i, payload in enumerate(([1, 2], {"layers": "topwear"})):
        sub = os.path.join(root, f"shape{i}")
        os.makedirs(sub)
        with open(os.path.join(sub, "manifest.json"), "w") as f:
            json.dump(payload, f)
        out = os.path.join(sub, "proto")
        report = judge_pieces(sub, out)
        assert report["problems"] and not report["groups"]
        assert os.path.isfile(os.path.join(out, "report.json"))
    out = os.path.join(root, "missing_proto")
    report = judge_pieces(os.path.join(root, "nope"), out)
    assert report["problems"]
    assert os.path.isfile(os.path.join(out, "report.json"))

    # Alpha-less base: named slab, never a merge target; the
    # redundant piece keeps its own section instead of merging
    # into a base that does not exist as a cut-out.
    def flat_base(d, man):
        Image.new("RGB", (W, H), TOP[:3]).save(
            layer_file(d, man, "topwear"))
    _d, _o, report = case(flat_base)
    assert any("topwear:" in p and "no alpha" in p
               for p in report["problems"])
    assert group(report)["base_layer"] is None
    assert verdict(report, "topwear piece 01") == \
        "keep-own-section"
    assert report["summary"]["merges_proposed"] == 0

    # Alpha-less piece: listed unreadable, healthy piece judges.
    def flat_piece(d, man):
        Image.new("RGB", (W, H), TOP[:3]).save(
            layer_file(d, man, "topwear piece 01"))
    _d, _o, report = case(flat_piece)
    assert any("topwear piece 01:" in p and "no alpha" in p
               for p in report["problems"])
    assert verdict(report, "topwear piece 01") == "unreadable"
    assert verdict(report, "topwear piece 02") == \
        "keep-own-section"

    # Thumbnail piece listed first / thumbnail base: named,
    # healthy layers judged on the canvas.
    def thumb_piece_first(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "topwear piece 01"))
        man["layers"].reverse()
    _d, _o, report = case(thumb_piece_first)
    assert any("topwear piece 01:" in p and "10x10" in p
               for p in report["problems"])
    assert verdict(report, "topwear piece 01") == "unreadable"
    assert verdict(report, "topwear piece 02") == \
        "keep-own-section"

    def thumb_base(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "topwear"))
    _d, _o, report = case(thumb_base)
    assert any("topwear:" in p and "10x10" in p
               for p in report["problems"])
    assert group(report)["base_layer"] is None
    assert verdict(report, "topwear piece 01") == \
        "keep-own-section"

    # No canvas record: named, modal plate size judges.
    _d, _o, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing" in p
               for p in report["problems"])
    assert verdict(report, "topwear piece 01") == \
        "merge-into-base"

    # Duplicate piece both orders: first usable plate kept;
    # flat first + healthy duplicate judges the duplicate.
    def dup_piece(d, man):
        Image.fromarray(np.zeros((H, W, 4), dtype=np.uint8)).save(
            os.path.join(d, "layers", "dup.png"))
        man["layers"].append({"name": "topwear piece 01",
                              "file": "layers/dup.png",
                              "parent": "topwear"})
    _d, _o, report = case(dup_piece)
    assert any("duplicate" in p for p in report["problems"])
    names = [r["name"] for r in group(report)["pieces"]]
    assert names.count("topwear piece 01") == 1
    assert verdict(report, "topwear piece 01") == \
        "merge-into-base"

    def dup_flat_first(d, man):
        Image.fromarray(_rect(30, 30, 80, 90, TOP)).save(
            os.path.join(d, "layers", "dup.png"))
        Image.new("RGB", (W, H), TOP[:3]).save(
            layer_file(d, man, "topwear piece 01"))
        man["layers"].append({"name": "topwear piece 01",
                              "file": "layers/dup.png",
                              "parent": "topwear"})
    _d, _o, report = case(dup_flat_first)
    assert verdict(report, "topwear piece 01") == \
        "merge-into-base"

    # Duplicate base: the original base median still judges.
    def dup_base(d, man):
        Image.fromarray(_rect(0, 0, 5, 5, FOREIGN)).save(
            os.path.join(d, "layers", "dup.png"))
        man["layers"].append({"name": "topwear",
                              "file": "layers/dup.png"})
    _d, _o, report = case(dup_base)
    assert any("duplicate" in p for p in report["problems"])
    assert verdict(report, "topwear piece 01") == \
        "merge-into-base"

    # Directory where the base plate should be: named once,
    # pieces judged base-less.
    def dir_base(d, man):
        path = layer_file(d, man, "topwear")
        os.remove(path)
        os.makedirs(path)
    _d, _o, report = case(dir_base)
    named = [p for p in report["problems"]
             if p.startswith("topwear:")]
    assert len(named) == 1 and "not a" in named[0]
    assert group(report)["base_layer"] is None
    assert verdict(report, "topwear piece 01") == \
        "keep-own-section"

    # Sibling-piece parent with no base: overlap is measured
    # but never counted as a merge into a nonexistent base.
    _d, _o, report = case(spec_list=[
        ("topwear piece 01", _rect(20, 20, 200, 160, TOP), None),
        ("topwear piece 02", _rect(30, 30, 80, 90, TOP),
         "topwear piece 01")])
    assert verdict(report, "topwear piece 02") == \
        "keep-own-section"
    assert report["summary"]["merges_proposed"] == 0
    assert report["summary"]["layers_after_proposal"] == 2

    # Missing base plate + debris piece: drop-debris, not a
    # merge into a base that is not there.
    def missing_base(d, man):
        os.remove(layer_file(d, man, "topwear"))
        Image.fromarray(_rect(30, 30, 32, 32, TOP)).save(
            layer_file(d, man, "topwear piece 01"))
    _d, _o, report = case(missing_base)
    assert verdict(report, "topwear piece 01") == "drop-debris"
    assert report["summary"]["merges_proposed"] == 0

    # Healthy piece touching the canvas edge: composite is
    # clamped, not a boolean-index crash.
    def edge_piece(d, man):
        Image.fromarray(
            _rect(W - 40, H - 40, W, H, TOP_SHADE)).save(
            layer_file(d, man, "topwear piece 02"))
    _d, out, report = case(edge_piece)
    assert verdict(report, "topwear piece 02") == \
        "keep-own-section"
    assert os.path.isfile(os.path.join(out, "piece_groups.png"))

    # CLI: problems rc 1 even when pieces judged, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb_piece_first)
    assert partsplit.main(["piece-count", bad, "--out",
                           os.path.join(root, "cli_bad")]) == 1
    good, _o, _r = case()
    assert partsplit.main(["piece-count", good, "--out",
                           os.path.join(root, "cli_good")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["piece-count", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_inpainted_twins_excluded_not_pieces(tmp_path):
    # Cycle 5261: a numbered piece's _inpainted twin grouped as
    # a second piece (budget/numbering, keep-own-section for its
    # hidden territory, merge/drop for a redundant one), while
    # non-piece twins vanished uncounted.  Twins are completion
    # plates under their piece, never sections.
    specs = [("topwear", _rect(20, 20, 120, 120, TOP), None),
             ("topwear piece 01",
              _rect(30, 30, 80, 90, TOP), "topwear"),
             ("topwear piece 03",
              _rect(30, 100, 70, 115, TOP_SHADE), "topwear"),
             # Twin of piece 01, hidden territory to x=200: was
             # keep-own-section, a second "piece 01".
             ("topwear piece 01_inpainted",
              _rect(30, 30, 200, 90, TOP), "topwear"),
             # Capitalised twin inside the base: was a redundant
             # merge-into-base deleting the completion plate,
             # and it filled the piece-02 numbering gap.
             ("topwear piece 02_INPAINTED",
              _rect(30, 30, 80, 90, TOP), "topwear"),
             ("eyewhite-l",
              _rect(30, 130, 60, 150, (255, 255, 255, 255)),
              "face"),
             ("eyewhite-l_inpainted",
              _rect(25, 125, 65, 155, (255, 255, 255, 255)),
              "face"),
             # Twin alone: no strand group is invented for it.
             ("hair strand 01_inpainted",
              _rect(150, 10, 180, 170, HAIR), "hair base")]
    d = _result(str(tmp_path), specs)
    # A twin with a missing plate is excluded, not a problem
    # (debris mirror); QA owns manifest/plate disagreement.
    with open(os.path.join(d, "manifest.json")) as f:
        man = json.load(f)
    man["layers"].append(
        {"name": "topwear piece 04_inpainted",
         "file": "layers/nope.png", "kind": "cutout",
         "parent": "topwear"})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(man, f)
    out = os.path.join(str(tmp_path), "proto")
    report = judge_pieces(d, out)
    assert not report["problems"], format_report(report)
    assert report["excluded"] == {"inpainted": 5, "scene": 0}
    assert "excluded: 5 _inpainted" in format_report(report)
    assert [g["base"] for g in report["groups"]] == ["topwear"]
    top = report["groups"][0]
    assert [r["name"] for r in top["pieces"]] == [
        "topwear piece 01", "topwear piece 03"]
    assert top["pieces_before"] == 2
    assert top["numbering_gaps"] == [2]
    assert top["pieces"][0]["verdict"] == "merge-into-base"
    assert top["pieces"][1]["verdict"] == "keep-own-section"
    # Merged base carries no twin hidden territory.
    merged = np.array(Image.open(
        os.path.join(out, top["merged_file"])))
    assert int((merged[:, :, 3] > 12).sum()) == 100 * 100
    # Twins stay in the layer count; only the real merge goes.
    assert report["summary"]["layers_before"] == 9
    assert report["summary"]["layers_after_proposal"] == 8
    assert report["summary"]["piece_layers"] == 2


def test_scene_plates_excluded_not_pieces(tmp_path):
    # Cycle 5262: numbered scene pieces grouped like character
    # pieces -- a redundant background/prop piece on its plate
    # was merge-into-base (proposal deleting the scene section),
    # a debris prop piece merged away, scene pieces counted
    # toward budget/numbering.  Scene plates are not character
    # sections; lookalikes still judge as unknown.
    from amvcharsplit.piececount import SCENE_BASES
    from amvcharsplit.taxonomy import CLASSES
    assert set(SCENE_BASES) == {
        b for b, (_f, kind, _s) in CLASSES.items()
        if kind == "scene"}
    bg = (200, 220, 240, 255)
    prop = (90, 70, 50, 255)
    specs = [("background", _rect(0, 0, W, H, bg), None),
             ("background piece 01",
              _rect(10, 10, 60, 60, bg), "background"),
             ("prop", _rect(20, 100, 120, 170, prop), None),
             ("prop piece 01",
              _rect(30, 110, 60, 140, prop), "prop"),
             # Debris prop piece: was merge-into-base.
             ("prop piece 02",
              _rect(130, 110, 132, 112, prop), "prop"),
             ("front prop piece 01",
              _rect(150, 20, 180, 60, prop), None),
             ("Prop piece 03",
              _rect(70, 110, 100, 140, prop), "prop"),
             ("topwear", _rect(20, 20, 120, 120, TOP), None),
             ("topwear piece 01",
              _rect(30, 30, 80, 90, TOP), "topwear"),
             # Lookalike: not a scene plate, still unknown.
             ("backgroundXYZ piece 01",
              _rect(150, 100, 190, 150, (10, 10, 10, 255)), None)]
    d = _result(str(tmp_path), specs)
    # A scene layer with a missing plate is excluded, not a
    # problem (debris mirror); QA owns plate disagreement.
    with open(os.path.join(d, "manifest.json")) as f:
        man = json.load(f)
    man["layers"].append(
        {"name": "prop piece 04", "file": "layers/nope.png",
         "kind": "completed", "parent": "prop"})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(man, f)
    out = os.path.join(str(tmp_path), "proto")
    report = judge_pieces(d, out)
    assert report["excluded"] == {"inpainted": 0, "scene": 8}
    assert "8 scene layer(s)" in format_report(report)
    # Only the lookalike is a problem; no scene group exists.
    assert len(report["problems"]) == 1
    assert "backgroundXYZ piece 01" in report["problems"][0]
    assert [g["base"] for g in report["groups"]] == ["topwear"]
    top = report["groups"][0]
    assert [r["name"] for r in top["pieces"]] == [
        "topwear piece 01"]
    assert top["pieces"][0]["verdict"] == "merge-into-base"
    # Scene layers stay in the layer count; only the real
    # topwear merge leaves it.  No scene merged proposal.
    assert report["summary"]["layers_before"] == 11
    assert report["summary"]["layers_after_proposal"] == 10
    assert report["summary"]["piece_layers"] == 1
    assert report["summary"]["merges_proposed"] == 1
    merged = os.listdir(os.path.join(out, "merged"))
    assert merged == ["topwear (merged).png"], merged


def test_unknown_combined_twin_target_and_omission_named(tmp_path):
    # Cycle 5275: unknown _inpainted twin counted as a routine
    # exclusion, a baseless piece named its unknown parent as
    # merge target unmeasured, combined-only read zero-clean.
    specs = [("front hair combined",
              _rect(20, 10, 180, 40, HAIR), None),
             ("legs combined_inpainted",
              _rect(20, 90, 180, 170, HAIR), None),
             ("legs combined_inpainted",
              _rect(20, 90, 180, 170, HAIR), None),
             ("eyewhite-l_inpainted",
              _rect(40, 50, 80, 70, TOP), None),
             # No topwear base: parent is the combined layer.
             ("topwear piece 01",
              _rect(30, 60, 90, 120, TOP), "front hair combined"),
             ("topwear piece 02",
              _rect(100, 60, 160, 120, TOP), "background")]
    d = _result(str(tmp_path), specs)
    report = judge_pieces(d, os.path.join(str(tmp_path), "o"))
    text = "\n".join(report["problems"])
    assert "front hair combined: unknown base" in text
    assert text.count("legs combined_inpainted") == 1
    # Only the known twin is a routine exclusion.
    assert report["excluded"] == {"inpainted": 1, "scene": 0}
    pieces = report["groups"][0]["pieces"]
    assert [p["target"] for p in pieces] == [None, None]
    assert all("overlap_target_share" not in p for p in pieces)
    assert "no piece groups judged" not in text
    # Combined-only: unknown + omission, no invented group.
    sub = os.path.join(str(tmp_path), "only")
    os.makedirs(sub)
    d2 = _result(sub, [("eyes combined",
                        _rect(36, 56, 84, 84, HAIR), None)])
    r2 = judge_pieces(d2, os.path.join(sub, "o"))
    assert r2["groups"] == []
    text2 = "\n".join(r2["problems"])
    assert "eyes combined: unknown base" in text2
    assert "no piece groups judged" in text2
    # Healthy base-only stays silent: no pieces is clean here.
    sub3 = os.path.join(str(tmp_path), "baseonly")
    os.makedirs(sub3)
    d3 = _result(sub3, [("topwear", _rect(20, 20, 120, 120, TOP),
                         None)])
    r3 = judge_pieces(d3, os.path.join(sub3, "o"))
    assert r3["problems"] == []


def test_known_name_joined_layers_named_never_grouped(tmp_path):
    """Cycle 5290 (mirror of gate 10 / debris+edgeclean 5289):
    a join under a known name judged clean in every role --
    "topwear" combined_from topwear+bottomwear supplied the
    base median and absorbed merges, a kind-combined piece
    counted as a kept section, a joined twin counted as a
    routine exclusion, all problems [].  Joins are now named
    on the usable plate and never grouped (no base, piece,
    merge target, budget or numbering); clean spellings stay
    clean, an unknown join carries both reasons, joined-only
    names the omission."""
    root = str(tmp_path)

    def mutate(d, edits):
        path = os.path.join(d, "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        for idx, fields in edits.items():
            manifest["layers"][idx].update(fields)
        with open(path, "w") as f:
            json.dump(manifest, f)

    specs = [("topwear", _rect(20, 20, 200, 160, TOP), None),
             ("topwear piece 01",
              _rect(30, 30, 80, 90, TOP), "topwear"),
             ("topwear piece 02",
              _rect(90, 30, 130, 90, TOP_SHADE), "topwear"),
             ("topwear piece 03",
              _rect(140, 30, 180, 90, TOP_SHADE), "topwear"),
             ("eyewhite-l_inpainted",
              _rect(40, 50, 80, 70, TOP), None),
             ("front hair combined",
              _rect(20, 10, 180, 40, HAIR), None)]
    d = _result(root, specs)
    mutate(d, {0: {"combined_from": ["topwear",
                                     "bottomwear"]},
               2: {"kind": "combined"},
               4: {"combined_from": ["eyewhite-l",
                                     "eyewhite-r"]},
               5: {"combined_from": ["front hair",
                                     "back hair"]}})
    report = judge_pieces(d, os.path.join(root, "o"))
    text = "\n".join(report["problems"])
    for name in ("topwear", "topwear piece 02",
                 "eyewhite-l_inpainted",
                 "front hair combined"):
        assert f"{name}: combined layer" in text, name
    assert "front hair combined: unknown base" in text
    assert report["excluded"] == {"inpainted": 0, "scene": 0}
    group = report["groups"][0]
    assert group["base_layer"] is None
    assert [p["name"] for p in group["pieces"]] == \
        ["topwear piece 01", "topwear piece 03"]
    assert group["numbering_gaps"] == [2]
    # No joined base to merge into: nothing merges, the
    # redundant piece names no target.
    assert report["summary"]["merges_proposed"] == 0
    assert group["pieces"][0]["target"] is None
    assert group["pieces"][0]["verdict"] == "keep-own-section"

    # Clean spellings judge/merge normally.
    sub = os.path.join(root, "clean")
    os.makedirs(sub)
    d2 = _result(sub, specs[:3])
    mutate(d2, {0: {"combined_from": ["topwear", "topwear"]},
                1: {"combined_from": ["topwear piece 01"]},
                2: {"combined_from": "piece+base"}})
    r2 = judge_pieces(d2, os.path.join(sub, "o"))
    assert r2["problems"] == []
    assert r2["summary"]["merges_proposed"] == 1

    # Joined-only: join beside the omission, no group.
    sub3 = os.path.join(root, "only")
    os.makedirs(sub3)
    d3 = _result(sub3, [("topwear",
                         _rect(20, 20, 200, 160, TOP), None)])
    mutate(d3, {0: {"combined_from": ["topwear",
                                      "bottomwear"]}})
    r3 = judge_pieces(d3, os.path.join(sub3, "o"))
    assert r3["groups"] == []
    text3 = "\n".join(r3["problems"])
    assert "topwear: combined layer" in text3
    assert "no piece groups judged" in text3

    # Duplicate join skipped as a duplicate only; the clean
    # base still absorbs the redundant piece.
    sub4 = os.path.join(root, "dup")
    os.makedirs(sub4)
    d4 = _result(sub4, [specs[0], specs[0], specs[1]])
    mutate(d4, {1: {"combined_from": ["topwear",
                                      "bottomwear"]}})
    r4 = judge_pieces(d4, os.path.join(sub4, "o"))
    text4 = "\n".join(r4["problems"])
    assert "duplicate layer name" in text4
    assert "combined layer" not in text4
    assert r4["summary"]["merges_proposed"] == 1

    # Unusable joined piece named only for its plate and
    # not listed as an unreadable numbered piece.
    sub5 = os.path.join(root, "flat")
    os.makedirs(sub5)
    d5 = _result(sub5, specs[:3])
    Image.fromarray(np.dstack([
        np.full((H, W), 240, dtype=np.uint8),
        np.full((H, W), 230, dtype=np.uint8),
        np.full((H, W), 215, dtype=np.uint8)])).save(
        os.path.join(d5, "layers", "L001.png"))
    mutate(d5, {1: {"combined_from": ["topwear piece 01",
                                      "topwear piece 02"]}})
    r5 = judge_pieces(d5, os.path.join(sub5, "o"))
    text5 = "\n".join(r5["problems"])
    assert "no alpha channel" in text5
    assert "combined layer" not in text5
    group5 = r5["groups"][0]
    assert [p["name"] for p in group5["pieces"]] == \
        ["topwear piece 02"]
    assert group5["numbering_gaps"] == [1]
