"""Audit B8: missing-pair completion by mirror prototype.

Fixture replicates the stored patterns: eyebrow-l + arm-l with
no right side (schoolgirl), a leg-r claiming both legs so its
tiny leg-l must NOT be completed by mirroring the giant (sheet
front), both-missing ear, and a side view whose one-sided
sleeve/footwear must refuse.  Completed pieces are marked
invented, never recovered art.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.paircomplete import complete_pairs, format_report

W, H = 200, 320
SKIN = (240, 211, 195, 255)
BROW = (80, 55, 40, 255)
CLOTH = (60, 80, 160, 255)


def _png(path, blobs):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1, rgba in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = rgba
    img.save(path)


def _result(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 90, SKIN)]),
        ("topwear", [(55, 95, 145, 215, CLOTH)]),
        ("nose", [(97, 60, 103, 70, SKIN)]),
        # Complete pair: axis anchor, midpoint x=99.5.
        ("iris-l (full circle)", [(78, 45, 92, 59, BROW)]),
        ("iris-r (full circle)", [(108, 45, 122, 59, BROW)]),
        # Missing right brow, survivor left of axis.
        ("eyebrow-l", [(72, 34, 96, 40, BROW)]),
        # Missing right arm.
        ("arm-l", [(30, 110, 48, 200, SKIN)]),
        # Both-legs giant on the right, leg-l a 6px speck:
        # mirroring the giant would duplicate the defect.
        ("leg-r", [(70, 220, 130, 300, SKIN)]),
        ("leg-l", [(60, 220, 62, 223, SKIN)]),
        # Side view: one-sided is correct, must refuse.
        ("side face", [(20, 20, 50, 60, SKIN)]),
        ("side sleeve-l", [(24, 80, 40, 130, CLOTH)]),
        ("side footwear-l", [(18, 280, 48, 300, CLOTH)]),
    ]
    layers = []
    for name, blobs in specs:
        fname = f"layers/{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def _row(report, view, base):
    for v in report["views"]:
        if v["view"] == view:
            for row in v["pairs"]:
                if row["base"] == base:
                    return row
    raise AssertionError(f"{view} {base} missing: "
                         f"{format_report(report)}")


def test_pair_complete(tmp_path):
    result = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "out")
    report = complete_pairs(result, out)
    assert not report["problems"], format_report(report)
    assert "NOT recovered" in report["disclaimer"]

    brow = _row(report, None, "eyebrow")
    assert brow["verdict"] == "completed-mirror"
    assert brow["target"] == "eyebrow-r"
    assert brow["completed_px"] == 24 * 6
    assert brow["provenance"]["completed"] is True
    assert brow["provenance"]["method"] == "mirror"
    # Mirrored to the right of the axis, same y band.
    assert brow["bbox"][0] > 100 and brow["bbox"][1] == 34
    assert os.path.exists(os.path.join(
        out, "completed", "eyebrow-r_completed_mirror.png"))

    arm = _row(report, None, "arm")
    assert arm["verdict"] == "completed-mirror"
    assert arm["bbox"][0] > 150

    leg = _row(report, None, "leg")
    assert leg["verdict"] == "refused-survivor-spans-axis"
    assert not leg["completed"]
    assert leg["cross_axis_frac"] > 0.25

    ear = _row(report, None, "ear")
    assert ear["verdict"] == "no-source-both-missing"

    for base in ("sleeve", "footwear"):
        row = _row(report, "side", base)
        assert row["verdict"] == "refused-side-view"
        assert not row["completed"]

    assert os.path.exists(os.path.join(out, "report.json"))
    # Input untouched: no eyebrow-r appeared in the result.
    assert not os.path.exists(os.path.join(
        result, "layers", "eyebrow-r.png"))


def test_pair_complete_missing_manifest(tmp_path):
    report = complete_pairs(str(tmp_path),
                            os.path.join(str(tmp_path), "out"))
    assert report["problems"]
    assert not report["views"]


def test_pair_complete_names_unusable_plates_and_shapes(tmp_path):
    """Cycle 5203 (mirror of foreign-carve 5202): wrong shapes
    crashed, flat/thumbnail plates silently poisoned the axis
    or the survivor, a duplicate name kept the larger plate,
    and an unreadable manifest wrote no report.json.  Unusable
    plates are named problems; the healthy survivor mirrors."""
    root = str(tmp_path)
    n = [0]

    def case(mutate):
        n[0] += 1
        d = _result(os.path.join(root, f"c{n[0]}"))
        mpath = os.path.join(d, "manifest.json")
        with open(mpath) as f:
            man = json.load(f)
        mutate(d, man)
        with open(mpath, "w") as f:
            json.dump(man, f)
        out = os.path.join(root, f"c{n[0]}_out")
        return d, out, complete_pairs(d, out)

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    # Wrong shapes named, healthy eyebrow still mirrors.
    def wrong_shapes(d, man):
        man["layers"] = ["face", {"name": 7,
                                  "file": "layers/face.png"},
                         {"file": "layers/face.png"},
                         {"name": "neck", "file": 7}] \
            + man["layers"]
    _d, _o, report = case(wrong_shapes)
    assert len(report["problems"]) == 4, format_report(report)
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # List manifest / string layers / missing manifest:
    # named, report.json written even when nothing mirrors.
    for bad in ([1, 2], {"layers": "face"}):
        n[0] += 1
        d = os.path.join(root, f"c{n[0]}")
        os.makedirs(d)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(bad, f)
        out = os.path.join(root, f"c{n[0]}_out")
        report = complete_pairs(d, out)
        assert report["problems"] and not report["views"]
        assert os.path.exists(os.path.join(out, "report.json"))
    report = complete_pairs(root, os.path.join(root, "none_out"))
    assert report["problems"]
    assert os.path.exists(os.path.join(root, "none_out",
                                       "report.json"))

    # Alpha-less face: named, not an axis anchor/occluder;
    # eyebrow still mirrors off the iris pair.
    def flat_face(d, man):
        Image.new("RGB", (W, H), (240, 211, 195)).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(flat_face)
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Alpha-less survivor: named, not judged as a slab.
    def flat_brow(d, man):
        Image.new("RGB", (W, H), (80, 55, 40)).save(
            layer_file(d, man, "eyebrow-l"))
    _d, _o, report = case(flat_brow)
    assert any("eyebrow-l:" in p and "no alpha" in p
               for p in report["problems"])
    assert _row(report, None, "eyebrow")["verdict"] == \
        "no-source-both-missing"

    # Thumbnail survivor listed first / thumbnail face:
    # named, healthy layers judged on the canvas.
    def thumb_brow_first(d, man):
        img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        img.save(layer_file(d, man, "eyebrow-l"))
        man["layers"].sort(
            key=lambda l: l["name"] != "eyebrow-l")
    _d, _o, report = case(thumb_brow_first)
    assert any("eyebrow-l:" in p and "10x10" in p
               for p in report["problems"])
    assert _row(report, None, "eyebrow")["verdict"] == \
        "no-source-both-missing"

    def thumb_face(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(thumb_face)
    assert any("face:" in p and "10x10" in p
               for p in report["problems"])
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # No canvas record: named, modal plate size judges.
    _d, _o, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing" in p
               for p in report["problems"])
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Duplicate name both orders: first usable plate kept --
    # a larger right-side duplicate must not replace the
    # survivor, and a flat first + healthy duplicate mirrors
    # the duplicate.
    def dup_bigger(d, man):
        _png(os.path.join(d, "layers", "eyebrow-l2.png"),
             [(104, 34, 140, 42, BROW)])
        man["layers"].append(
            {"name": "eyebrow-l", "file": "layers/eyebrow-l2.png"})
    _d, _o, report = case(dup_bigger)
    assert any("duplicate" in p for p in report["problems"])
    brow = _row(report, None, "eyebrow")
    assert brow["verdict"] == "completed-mirror"
    assert brow["completed_px"] == 24 * 6

    def dup_flat_first(d, man):
        _png(os.path.join(d, "layers", "eyebrow-l2.png"),
             [(72, 34, 96, 40, BROW)])
        Image.new("RGB", (W, H), (80, 55, 40)).save(
            layer_file(d, man, "eyebrow-l"))
        man["layers"].append(
            {"name": "eyebrow-l", "file": "layers/eyebrow-l2.png"})
    _d, _o, report = case(dup_flat_first)
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Directory where the plate should be: named once.
    def dir_face(d, man):
        path = layer_file(d, man, "face")
        os.remove(path)
        os.makedirs(path)
    _d, _o, report = case(dir_face)
    named = [p for p in report["problems"]
             if p.startswith("face:")]
    assert len(named) == 1 and "not a" in named[0]

    # CLI: problems rc 1 even when a survivor mirrored,
    # healthy rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb_face)
    assert partsplit.main(["pair-complete", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    good, _o, _r = case(lambda d, m: None)
    assert partsplit.main(["pair-complete", good, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["pair-complete", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_both_missing_iris_eyelash_named_no_source(tmp_path):
    """Loop cycle 5235: EXPECTED_BOTH named eyebrow/ear/eyewhite
    but not iris/eyelash, so a front face with no iris or eyelash
    at all got no no-source row -- while a both-missing ear pair
    (warn-only in QA gate 8) was named.  Gate 8 FAILs a front
    face missing any of the eye stack; pair-complete must name
    every genuinely expected pair, and only those (blush/arm/
    sleeve/hands absence can be correct)."""
    from amvcharsplit import paircomplete

    # Registry pin: expected = paired minus the documented
    # optional four, so the next paired base cannot drift out.
    assert set(paircomplete.EXPECTED_BOTH) == \
        set(paircomplete.PAIRED_BASES) - {"blush", "arm",
                                          "sleeve", "hands"}

    def build(root, specs):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for name, blobs in specs:
            fname = f"layers/{name}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers}, f)
        return complete_pairs(d, os.path.join(root, "out"))

    # Front face, eyebrow pair present, iris/eyelash/eyewhite
    # both missing: all three named; optional pairs silent.
    report = build(str(tmp_path / "front"), [
        ("face", [(70, 20, 130, 90, SKIN)]),
        ("eyebrow-l", [(72, 34, 96, 40, BROW)]),
        ("eyebrow-r", [(104, 34, 128, 40, BROW)]),
        ("topwear", [(55, 95, 145, 215, CLOTH)]),
    ])
    rows = {r["base"]: r["verdict"]
            for v in report["views"] for r in v["pairs"]}
    for base in ("iris", "eyelash", "eyewhite", "ear"):
        assert rows[base] == "no-source-both-missing", rows
    for base in ("blush", "arm", "sleeve", "hands", "eyebrow"):
        assert base not in rows, rows

    # Back view: feature both-missing stays silent (a back iris
    # is a phantom), body pairs still named.
    report = build(str(tmp_path / "back"), [
        ("back topwear", [(55, 95, 145, 215, CLOTH)]),
    ])
    rows = {r["base"]: r["verdict"]
            for v in report["views"] for r in v["pairs"]}
    assert rows == {"leg": "no-source-both-missing",
                    "footwear": "no-source-both-missing"}, rows


def test_unknown_combined_layers_are_named_no_invented_view(tmp_path):
    """Cycle 5270 (mirror of foreign-carve 5269): an unknown
    layer (user-combined "front hair combined", bare "hair",
    an unknown _inpainted twin) went unnamed and, parsing
    viewless, invented a single view beside the sheet's real
    views carrying seven false no-source rows -- both stored
    sheet combine proofs carry exactly that view with
    problems []; in a single view it counted as an occluder,
    the unknown twin was silently counted as a routine
    excluded twin, and a combined-only manifest read
    problems [] beside the invented view.  Unknowns are now
    named problems, join no view and are never survivor,
    axis anchor or occluder; an unusable unknown plate is
    named only for its plate and a duplicate keeps its
    duplicate naming."""
    root = str(tmp_path)

    def build(sub, specs):
        d = os.path.join(root, sub, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers}, f)
        return d

    # Sheet-style front view: healthy eyebrow mirrors
    # unchanged, combined/bare/twin named, no invented
    # single view beside "front".
    specs = [
        ("front face", [(70, 20, 130, 90, SKIN)]),
        ("front iris-l (full circle)", [(78, 45, 92, 59, BROW)]),
        ("front iris-r (full circle)", [(108, 45, 122, 59, BROW)]),
        ("front eyebrow-l", [(72, 34, 96, 40, BROW)]),
        ("front hair combined", [(30, 0, 170, 40, BROW)]),
        ("hair", [(0, 140, 200, 160, BROW)]),
        ("hair combined_inpainted", [(50, 40, 150, 65, BROW)]),
        ("hair", [(0, 130, 200, 140, BROW)]),  # duplicate
    ]
    d = build("sheet", specs)
    report = complete_pairs(d, os.path.join(root, "sheet", "proto"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "hair", "hair combined_inpainted"]
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert report["excluded"]["inpainted"] == 0
    assert [v["view"] for v in report["views"]] == ["front"]
    brow = _row(report, "front", "eyebrow")
    assert brow["verdict"] == "completed-mirror"
    assert brow["completed_px"] == 24 * 6
    assert brow["overlap_px"] == 0

    # Single view: a bare "hair" plate covering the mirrored
    # brow is not an occluder -- a joined piece cannot flip
    # the completion to occluded-suspect.
    d = build("single", [
        ("face", [(70, 20, 130, 90, SKIN)]),
        ("iris-l (full circle)", [(78, 45, 92, 59, BROW)]),
        ("iris-r (full circle)", [(108, 45, 122, 59, BROW)]),
        ("eyebrow-l", [(72, 34, 96, 40, BROW)]),
        ("hair", [(100, 30, 132, 44, BROW)]),
    ])
    report = complete_pairs(d, os.path.join(root, "single", "proto"))
    assert any(p.startswith("hair: unknown")
               for p in report["problems"])
    brow = _row(report, None, "eyebrow")
    assert brow["verdict"] == "completed-mirror"
    assert brow["overlap_px"] == 0
    assert brow["overlap_by_layer"] == {}

    # Combined-only: omission named beside the unknown, no
    # invented view reading as seven no-source rows.
    d = build("only", [("topwear combined",
                        [(40, 100, 160, 160, CLOTH)])])
    report = complete_pairs(d, os.path.join(root, "only", "proto"))
    assert report["views"] == []
    assert any(p.startswith("topwear combined: unknown")
               for p in report["problems"])
    assert any("no judgeable layers" in p
               for p in report["problems"])

    # Flat (alpha-less) unknown plate: named for its plate
    # only, not twice; healthy survivor still mirrors.
    d = build("flat", specs[:4] + [specs[4]])
    with open(os.path.join(d, "manifest.json")) as f:
        combined_file = json.load(f)["layers"][-1]["file"]
    Image.new("RGB", (W, H), BROW[:3]).save(
        os.path.join(d, combined_file))
    report = complete_pairs(d, os.path.join(root, "flat", "proto"))
    named = [p for p in report["problems"]
             if p.startswith("front hair combined")]
    assert len(named) == 1 and "no alpha channel" in named[0]
    assert [v["view"] for v in report["views"]] == ["front"]
    assert _row(report, "front", "eyebrow")["verdict"] == \
        "completed-mirror"


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5288 (mirror of gate 10 / eye-stack 5287): a
    join under a known name judged clean in every role --
    "eyebrow-l" combined_from eyebrow-l+eyebrow-r mirrored
    as the clean survivor and a kind-combined face anchored
    the feature axis, all problems [].  Joined layers are
    now named and excluded from every role (pair member/
    survivor, axis anchor, occluder, view); a
    single-constituent rename, duplicate constituents and
    a non-list combined_from stay clean; an unknown joined
    layer carries both reasons and a joined _inpainted
    twin is named, not counted as a routine exclusion; a
    joined-only pair names the omission; an unusable
    joined plate is named only for its plate and a skipped
    duplicate join only as a duplicate."""
    root = str(tmp_path)
    seq = [0]

    def build(changes=None, appends=()):
        seq[0] += 1
        sub = os.path.join(root, f"c{seq[0]}")
        os.makedirs(sub)
        d = _result(sub)
        man_path = os.path.join(d, "manifest.json")
        with open(man_path) as f:
            man = json.load(f)
        for layer in man["layers"]:
            if layer["name"] in (changes or {}):
                layer.update(changes[layer["name"]])
        for name, blobs, extra in appends:
            fname = f"layers/extra_{seq[0]}_{len(man['layers'])}.png"
            _png(os.path.join(d, fname), blobs)
            man["layers"].append({"name": name, "file": fname,
                                  **extra})
        with open(man_path, "w") as f:
            json.dump(man, f)
        return d, os.path.join(sub, "proto")

    def combined(report):
        return [p for p in report["problems"]
                if ": combined layer" in p]

    d, out = build()
    healthy = complete_pairs(d, out)
    assert healthy["problems"] == []
    assert _row(healthy, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Joined survivor: named, not mirrored; the pair reads
    # both-missing and the healthy arm still mirrors.
    d, out = build({"eyebrow-l": {
        "combined_from": ["eyebrow-l", "eyebrow-r"]}})
    report = complete_pairs(d, out)
    assert [p.split(":")[0] for p in combined(report)] == [
        "eyebrow-l"]
    assert _row(report, None, "eyebrow")["verdict"] == \
        "no-source-both-missing"
    assert _row(report, None, "arm")["verdict"] == \
        "completed-mirror"

    # Kind-combined face: named, not an axis anchor; the
    # brow still mirrors off the iris pair midpoint.
    d, out = build({"face": {"kind": "combined"}})
    report = complete_pairs(d, out)
    assert [p.split(":")[0] for p in combined(report)] == ["face"]
    anchors = [a[0] for v in report["views"] if v["view"] is None
               for a in v["axes"]["feature"]["anchors"]]
    assert "face bbox centre" not in anchors
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Joined present side does not satisfy the missing side,
    # and a joined glasses plate over the mirror landing
    # zone is not an occluder.
    d, out = build(appends=[
        ("eyebrow-r", [(104, 34, 128, 40, BROW)],
         {"combined_from": ["eyebrow-l", "eyebrow-r"]}),
        ("glasses", [(100, 30, 132, 44, BROW)],
         {"combined_from": ["glasses", "iris-l"]}),
    ])
    report = complete_pairs(d, out)
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "eyebrow-r", "glasses"]
    brow = _row(report, None, "eyebrow")
    assert brow["verdict"] == "completed-mirror"
    assert brow["overlap_px"] == 0
    assert brow["overlap_by_layer"] == {}

    # Kind-combined topwear is not the weak body-axis
    # anchor: the arm refuses for no anchor instead of
    # mirroring about a joined piece's centroid.
    d, out = build({"topwear": {"kind": "combined"}})
    report = complete_pairs(d, out)
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    assert _row(report, None, "arm")["verdict"] == \
        "refused-no-axis-anchor"

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named, not a routine exclusion,
    # and no back view is invented by a joined back piece.
    d, out = build(appends=[
        ("front hair combined", [(30, 0, 170, 40, BROW)],
         {"combined_from": ["front hair", "back hair"]}),
        ("eyebrow-l_inpainted", [(72, 34, 96, 40, BROW)],
         {"combined_from": ["eyebrow-l", "eyebrow-r"]}),
        ("back leg-l", [(60, 220, 90, 300, SKIN)],
         {"combined_from": ["leg-l", "leg-r"]}),
    ])
    report = complete_pairs(d, out)
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "back leg-l", "eyebrow-l_inpainted",
        "front hair combined"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert report["excluded"]["inpainted"] == 0
    assert [v["view"] for v in report["views"]] == [None, "side"]
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, brow still mirrors.
    d, out = build({
        "eyebrow-l": {"combined_from": ["eyebrow-l"],
                      "kind": "combined"},
        "iris-l (full circle)": {
            "combined_from": ["iris-l", "iris-l"]},
        "face": {"combined_from": "face"},
    })
    report = complete_pairs(d, out)
    assert report["problems"] == [], format_report(report)
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"

    # Joined-only pair: omission named beside the join, no
    # view reading as a clean pass.
    sub = os.path.join(root, "only")
    d = os.path.join(sub, "result")
    os.makedirs(os.path.join(d, "layers"))
    _png(os.path.join(d, "layers", "0.png"),
         [(72, 34, 96, 40, BROW)])
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": [{"name": "eyebrow-l",
                               "file": "layers/0.png",
                               "kind": "combined"}]}, f)
    report = complete_pairs(d, os.path.join(sub, "proto"))
    assert report["views"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "eyebrow-l"]
    assert any("no judgeable layers" in p
               for p in report["problems"])

    # Unusable joined plate: named for its plate only.
    d, out = build({"face": {"kind": "combined"}})
    Image.new("RGB", (W, H), SKIN[:3]).save(
        os.path.join(d, "layers", "face.png"))
    report = complete_pairs(d, out)
    named = [p for p in report["problems"]
             if p.startswith("face")]
    assert len(named) == 1 and "no alpha channel" in named[0]
    assert combined(report) == []

    # Skipped duplicate join: named only as a duplicate,
    # the clean first plate still mirrors.
    d, out = build(appends=[
        ("eyebrow-l", [(72, 34, 96, 40, BROW)],
         {"combined_from": ["eyebrow-l", "eyebrow-r"]})])
    report = complete_pairs(d, out)
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert _row(report, None, "eyebrow")["verdict"] == \
        "completed-mirror"
