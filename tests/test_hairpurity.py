"""Audit B5: geometric hair-purity prototype.

Fixture replicates the stored full-body pattern: rooted front
hair with a long rooted strand, a back-hair giant spanning the
figure, a strand island in leg territory (the stored strand 01
at y=944-1200), a strand vouched for only by the giant, a
detached tip near the head, and a speck.  Geometry alone must
separate them; every pixel must be accounted for.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.hairpurity import format_report, judge_hair_purity

W, H = 160, 300
SKIN = (240, 211, 195, 255)
HAIR = (87, 50, 45, 255)
CLOTH = (60, 80, 160, 255)


def _png(path, blobs):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1, rgba in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = rgba
    img.save(path)


def _result(root, with_hair=True):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    # face_box [50,20,110,90]: chin 90, face height 70.
    specs = [
        ("face", [(55, 25, 105, 90, SKIN)]),
        ("leg-l", [(55, 190, 90, 290, CLOTH)]),
        ("topwear", [(45, 110, 115, 190, CLOTH)]),
    ]
    if with_hair:
        specs += [
            ("front hair", [(45, 10, 115, 32, HAIR),
                            (10, 290, 12, 292, HAIR)]),  # + speck
            # Long strand rooted through the front hair.
            ("hair strand 01", [(40, 30, 48, 120, HAIR)]),
            # Giant spanning the figure (height 265 > 3x70).
            ("back hair", [(100, 15, 120, 280, HAIR)]),
            # Island in leg territory, touching nothing hair:
            # leg-coloured mass stolen into a strand layer
            # (the stored full-body pattern).
            ("hair strand 02", [(60, 200, 80, 260, CLOTH)]),
            # Detached tip near the head, no body neighbour.
            ("hair strand 03", [(128, 40, 136, 70, HAIR)]),
            # Vouched for only by the giant, low down.
            ("hair strand 04", [(118, 240, 128, 280, HAIR)]),
            ("hair base", [(48, 12, 112, 92, HAIR)]),
        ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": None,
                       "pivot": [80.0, 90.0], "z": 10,
                       "kind": "cutout", "in_composite": True})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [50, 20, 110, 90],
                   "layers": layers, "warnings": []}, f)
    return d


def test_geometry_separates_hair_from_body(tmp_path):
    d = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "proto")
    report = judge_hair_purity(d, out)
    assert report["problems"] == []
    view = report["views"][0]
    assert view["anchor"] == "face"
    assert view["hair_base_connector_layers"] == 1
    rows = {r["name"]: r for r in view["layers"]}
    for row in rows.values():
        assert row["accounting_ok"]
    # Rooted front hair + long rooted strand stay plausible.
    assert rows["front hair"]["disposition_px"]["debris"] == 4
    assert rows["front hair"]["disposition_px"][
        "hair-plausible"] == 70 * 22
    assert rows["hair strand 01"]["disposition_px"][
        "hair-plausible"] == 8 * 90
    # Giant is rooted but flagged spanning, not clean.
    assert rows["back hair"]["disposition_px"][
        "hair-plausible"] == 20 * 265
    giant = [s for s in view["suspect_rows"]
             if s["layer"] == "back hair"]
    assert giant and giant[0]["spanning"]
    # Rows strictly below chin+2xface=230: y231..279 = 49 rows.
    assert giant[0]["px_below_chin_plus_2face"] == 20 * 49
    # Leg-territory island is body-suspect, receiver the leg.
    assert rows["hair strand 02"]["disposition_px"][
        "body-suspect"] == 20 * 60
    island = [s for s in view["suspect_rows"]
              if s["layer"] == "hair strand 02"]
    assert island[0]["body_receiver"] == "leg-l"
    # Detached tip near head: unresolved, not condemned.
    assert rows["hair strand 03"]["disposition_px"][
        "unresolved"] == 8 * 30
    # Giant-vouched strand is not clean-rooted.
    assert rows["hair strand 04"]["disposition_px"][
        "rooted-through-spanning"] == 10 * 40
    assert os.path.exists(
        os.path.join(out, "single_hair_body-suspect.png"))
    assert "body-suspect" in format_report(report)


def test_no_hair_layers_is_named_problem(tmp_path):
    d = _result(str(tmp_path), with_hair=False)
    report = judge_hair_purity(d, os.path.join(str(tmp_path), "p"))
    assert report["views"] == []
    assert any("no hair layers" in p for p in report["problems"])


def test_unusable_plates_and_shapes_are_named_not_judged(tmp_path):
    """Cycle 5200 (mirror of hair-base 5199): wrong shapes and
    unusable plates are named problems, never judged; the
    healthy hair still judges and report.json always lands."""
    root = str(tmp_path)
    seq = [0]

    def case(mutate):
        seq[0] += 1
        sub = os.path.join(root, f"c{seq[0]}")
        os.makedirs(sub)
        d = _result(sub)
        man_path = os.path.join(d, "manifest.json")
        with open(man_path) as f:
            man = json.load(f)
        mutate(d, man)
        with open(man_path, "w") as f:
            json.dump(man, f)
        out = os.path.join(sub, "proto")
        report = judge_hair_purity(d, out)
        assert os.path.exists(os.path.join(out, "report.json"))
        return d, report

    def rows(report):
        return {r["name"]: r for v in report["views"]
                for r in v["layers"]}

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    # Wrong shapes: named, healthy hair still judges.
    _d, report = case(lambda d, m: m.update(layers="face"))
    assert report["views"] == []
    assert any("layers is not a list" in p
               for p in report["problems"])
    for mutate, needle in [
            (lambda d, m: m["layers"].append("front hair"),
             "is not an object"),
            (lambda d, m: m["layers"].append(
                {"name": 7, "file": "layers/x.png"}),
             "unusable name 7"),
            (lambda d, m: m["layers"].append(
                {"file": "layers/x.png"}),
             "unusable name None"),
            (lambda d, m: m["layers"].append(
                {"name": "back hair", "file": 7}),
             "unusable file 7")]:
        _d, report = case(mutate)
        assert any(needle in p for p in report["problems"]), needle
        assert rows(report)["hair strand 02"][
            "disposition_px"]["body-suspect"] == 20 * 60

    # List manifest: named, nothing judged, report written.
    sub = os.path.join(root, "listman")
    os.makedirs(sub)
    d = _result(sub)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump([1, 2], f)
    out = os.path.join(sub, "proto")
    report = judge_hair_purity(d, out)
    assert report["views"] == []
    assert any("not a JSON object" in p for p in report["problems"])
    assert os.path.exists(os.path.join(out, "report.json"))

    # Missing manifest still writes report.json.
    empty = os.path.join(root, "empty")
    os.makedirs(empty)
    out = os.path.join(root, "empty_proto")
    report = judge_hair_purity(empty, out)
    assert any("unreadable" in p for p in report["problems"])
    assert os.path.exists(os.path.join(out, "report.json"))

    # Bad face boxes: named and dropped, face layer anchors.
    for box in ("abcd", [50, 20, 110, float("nan")],
                [110, 90, 50, 20]):
        _d, report = case(lambda d, m, b=box: m.update(face_box=b))
        assert any("face_box" in p and "unusable" in p
                   for p in report["problems"])
        assert rows(report)["hair strand 02"][
            "disposition_px"]["body-suspect"] == 20 * 60

    def flat(path):
        Image.new("RGB", (W, H), (200, 180, 160)).save(path)

    # Alpha-less face: excluded from the head zone, so the leg
    # island stays body-suspect (was hair-plausible slab-wide).
    def flat_face(d, man):
        flat(layer_file(d, man, "face"))
    _d, report = case(flat_face)
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert rows(report)["hair strand 02"][
        "disposition_px"]["body-suspect"] == 20 * 60

    # Alpha-less hair: not judged as a whole-canvas slab.
    def flat_hair(d, man):
        flat(layer_file(d, man, "front hair"))
    _d, report = case(flat_hair)
    assert any("front hair:" in p and "no alpha" in p
               for p in report["problems"])
    assert "front hair" not in rows(report)

    # Thumbnail body layer: named, not a silent receiver drop.
    def thumb_leg(d, man):
        Image.new("RGBA", (10, 10), CLOTH).save(
            layer_file(d, man, "leg-l"))
    _d, report = case(thumb_leg)
    assert any("leg-l:" in p and "10x10" in p
               for p in report["problems"])

    # Thumbnail hair listed first must not set the view shape.
    def thumb_hair_first(d, man):
        Image.new("RGBA", (10, 10), HAIR).save(
            os.path.join(d, "layers", "thumb.png"))
        man["layers"].insert(
            0, {"name": "back hair", "file": "layers/thumb.png"})
    _d, report = case(thumb_hair_first)
    assert any("back hair:" in p and "10x10" in p
               for p in report["problems"])
    assert rows(report)["front hair"]["claimed_px"] == 70 * 22 + 4

    # No canvas record: named, modal plate size judges.
    _d, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert rows(report)["hair strand 02"][
        "disposition_px"]["body-suspect"] == 20 * 60

    # Duplicate name: first usable plate judged once; a corrupt
    # first + healthy duplicate judges the duplicate.
    def dup(d, man):
        _png(os.path.join(d, "layers", "dup.png"),
             [(60, 200, 80, 260, HAIR)])
        man["layers"].append(
            {"name": "front hair", "file": "layers/dup.png"})
    _d, report = case(dup)
    assert any("duplicate layer name" in p
               for p in report["problems"])
    assert rows(report)["front hair"]["claimed_px"] == 70 * 22 + 4

    def dup_corrupt_first(d, man):
        flat(layer_file(d, man, "front hair"))
        _png(os.path.join(d, "layers", "dup.png"),
             [(45, 10, 115, 32, HAIR)])
        man["layers"].append(
            {"name": "front hair", "file": "layers/dup.png"})
    _d, report = case(dup_corrupt_first)
    assert rows(report)["front hair"]["claimed_px"] == 70 * 22

    # Directory where the plate should be: named once.
    def dir_hair(d, man):
        path = layer_file(d, man, "front hair")
        os.remove(path)
        os.makedirs(path)
    _d, report = case(dir_hair)
    named = [p for p in report["problems"]
             if p.startswith("front hair:")]
    assert len(named) == 1 and "not a" in named[0]

    # CLI: problems rc 1 even when hair judged, healthy rc 0,
    # unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _r = case(thumb_leg)
    assert partsplit.main(["hair-purity", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    healthy, _r = case(lambda d, m: None)
    assert partsplit.main(["hair-purity", healthy, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["hair-purity", healthy, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_headwear_is_a_body_receiver(tmp_path):
    """Cycle 5227: _BODY_BASES omitted headwear (and carried
    the dead alias "skirt", which parse_layer_name never
    returns), so an unrooted hair island sitting in hat
    territory read unresolved instead of body-suspect with
    headwear as receiver.  Every emitted class must be
    accounted for as judged hair, connector, anchor, body
    receiver, ignored feature or scene.
    """
    from amvcharsplit import hairpurity
    from amvcharsplit.taxonomy import CLASSES
    emitted = {b for b, (_f, _k, s) in CLASSES.items()
               if s == "emitted"}
    groups = [set(hairpurity._HAIR_BASES), {"hair base"},
              {"face"}, set(hairpurity._BODY_BASES),
              {"iris", "eyewhite", "eyelash", "eyebrow",
               "nose", "mouth", "blush", "ear", "glasses"},
              {"prop", "background"}]
    assert set().union(*groups) == emitted
    assert sum(len(g) for g in groups) == len(emitted)
    assert "skirt" not in hairpurity._BODY_BASES

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(55, 25, 105, 90, SKIN)]),
        ("front hair", [(45, 10, 115, 32, HAIR)]),
        ("headwear piece 01", [(125, 35, 150, 75, CLOTH)]),
        # Unrooted island inside the hat, touching no hair.
        ("hair strand 01", [(132, 45, 142, 65, HAIR)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [50, 20, 110, 90],
                   "layers": layers}, f)
    report = judge_hair_purity(d, os.path.join(str(tmp_path), "p"))
    assert report["problems"] == []
    rows = {r["name"]: r for r in report["views"][0]["layers"]}
    assert rows["front hair"]["disposition_px"][
        "hair-plausible"] == 70 * 22
    assert rows["hair strand 01"]["disposition_px"][
        "body-suspect"] == 10 * 20
    island = [s for s in report["views"][0]["suspect_rows"]
              if s["layer"] == "hair strand 01"]
    assert island[0]["body_receiver"] == "headwear piece 01"


def test_unknown_combined_layers_are_named_not_dropped(tmp_path):
    """Cycle 5264: a combined/lookalike layer vanished silently
    while the view's other hair judged clean (stored sheet
    front view: only "front hair combined" beside back hair,
    problems []).  Unknown layers are named problems, never
    judged as hair/body/head zone; healthy hair still judges;
    a duplicate is named once and an unusable unknown plate
    is named only for its plate, not twice."""
    root = str(tmp_path)
    d = _result(root)
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    healthy = judge_hair_purity(d, os.path.join(root, "h"))
    assert healthy["problems"] == []
    claimed = {r["name"]: r["claimed_px"]
               for r in healthy["views"][0]["layers"]}

    extra = [("front hair combined", [(10, 10, 40, 60, HAIR)]),
             ("hair", [(120, 10, 150, 60, HAIR)]),
             ("front hair combined_inpainted",
              [(10, 10, 40, 60, HAIR)]),
             # duplicate of the combined layer: named once
             ("front hair combined", [(10, 10, 40, 60, HAIR)])]
    for i, (name, blobs) in enumerate(extra):
        fname = f"layers/X{i:03d}.png"
        _png(os.path.join(d, fname), blobs)
        man["layers"].append({"name": name, "file": fname})
    # Unusable (alpha-less) unknown plate: plate problem only.
    Image.new("RGB", (W, H), (200, 180, 160)).save(
        os.path.join(d, "layers", "flat.png"))
    man["layers"].append({"name": "legs combined",
                          "file": "layers/flat.png"})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = judge_hair_purity(d, os.path.join(root, "p"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "front hair combined_inpainted",
        "hair"]
    assert any(p.startswith("legs combined:")
               and "no alpha" in p for p in report["problems"])
    assert not any("legs combined" in p for p in unknown)
    # Healthy hair judged exactly as before, combined px in
    # no layer row and no disposition.
    rows = {r["name"]: r for r in report["views"][0]["layers"]}
    assert {n: r["claimed_px"] for n, r in rows.items()} == claimed
    assert "unknown taxonomy class" in format_report(report)

    # Combined-only hair: omission AND the unknown are named,
    # never a clean-looking empty report.
    d2 = _result(os.path.join(root, "only"), with_hair=False)
    man_path = os.path.join(d2, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    _png(os.path.join(d2, "layers", "combined.png"),
         [(45, 10, 115, 60, HAIR)])
    man["layers"].append({"name": "front hair combined",
                          "file": "layers/combined.png"})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = judge_hair_purity(d2, os.path.join(root, "p2"))
    assert report["views"] == []
    assert any("front hair combined: unknown taxonomy class" in p
               for p in report["problems"])
    assert any("nothing to judge" in p
               for p in report["problems"])


def test_known_name_joined_layers_are_named_not_judged(tmp_path):
    """Cycle 5285: a join under a known name judged clean --
    "front hair" combined_from front+back hair was a judged
    row, a kind-combined face anchored the head zone, a
    joined leg received body-suspect proposals and a joined
    hair base connected roots, all with problems [].  Gate
    10's joined test now names and excludes them from every
    role; a single-constituent rename, duplicate
    constituents and a non-list combined_from stay clean;
    an unusable joined plate is named only for its plate."""
    root = str(tmp_path)
    d = _result(root)
    healthy = judge_hair_purity(d, os.path.join(root, "h"))
    assert healthy["problems"] == []
    claimed = {r["name"]: r["claimed_px"]
               for r in healthy["views"][0]["layers"]}
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    for layer in man["layers"]:
        if layer["name"] == "front hair":
            layer["combined_from"] = ["front hair", "back hair"]
        elif layer["name"] == "face":
            layer["kind"] = "combined"
        elif layer["name"] == "leg-l":
            layer["combined_from"] = ["leg-l", "leg-r"]
        elif layer["name"] == "hair base":
            layer["combined_from"] = ["hair base", "front hair"]
        elif layer["name"] == "hair strand 03":
            layer["combined_from"] = ["hair strand 03"]
            layer["kind"] = "combined"      # rename, clean
        elif layer["name"] == "hair strand 04":
            layer["combined_from"] = ["hair strand 04"] * 2
        elif layer["name"] == "topwear":
            layer["combined_from"] = "topwear"   # non-list
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = judge_hair_purity(d, os.path.join(root, "p"))
    joined = [p for p in report["problems"]
              if "combined layer" in p]
    assert sorted(p.split(":")[0] for p in joined) == [
        "face", "front hair", "hair base", "leg-l"]
    view = report["views"][0]
    rows = {r["name"]: r for r in view["layers"]}
    assert "front hair" not in rows
    assert {n: r["claimed_px"] for n, r in rows.items()} == {
        n: px for n, px in claimed.items() if n != "front hair"}
    assert view["hair_base_connector_layers"] == 0
    island = [s for s in view["suspect_rows"]
              if s["layer"] == "hair strand 02"]
    assert island and island[0]["body_receiver"] != "leg-l"
    assert "combined layer" in format_report(report)

    # Joined-only hair: joined problem AND omission named.
    d2 = _result(os.path.join(root, "only"), with_hair=False)
    man_path = os.path.join(d2, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    _png(os.path.join(d2, "layers", "joined.png"),
         [(45, 10, 115, 60, HAIR)])
    man["layers"].append(
        {"name": "front hair", "file": "layers/joined.png",
         "combined_from": ["front hair", "back hair"]})
    # Unusable joined plate: plate problem only.
    Image.new("RGB", (W, H), (200, 180, 160)).save(
        os.path.join(d2, "layers", "flat.png"))
    man["layers"].append(
        {"name": "back hair", "file": "layers/flat.png",
         "combined_from": ["back hair", "front hair"]})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = judge_hair_purity(d2, os.path.join(root, "p2"))
    assert report["views"] == []
    assert any(p.startswith("front hair: combined layer")
               for p in report["problems"])
    assert any(p.startswith("back hair:")
               and "no alpha" in p for p in report["problems"])
    assert not any(p.startswith("back hair: combined layer")
                   for p in report["problems"])
    assert any("nothing to judge" in p
               for p in report["problems"])


def test_apply_hair_purity_moves_body_suspect_only(tmp_path):
    """Queue item 2 third wiring step (cycle 5304): applying
    the judge moves the leg-territory strand island into
    leg-l (its named receiver; leg already claims the whole
    island, so nothing is added and the overlap is counted),
    while rooted front hair, the spanning giant, the
    giant-vouched strand, the unresolved tip and the speck
    stay visible in their hair layers, counted as kept.  A
    judge refusal (unknown joined layer) applies nothing."""
    import inspect

    from amvcharsplit.hairpurity import apply_hair_purity
    from amvcharsplit.split import split_image, split_sheet

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    d = _result(str(tmp_path))
    before = {n: claimed(d, n)[0] for n in
              ("front hair", "back hair", "hair strand 01",
               "hair strand 02", "hair strand 03",
               "hair strand 04", "leg-l")}
    summary = apply_hair_purity(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["moved_px"] == 20 * 60
    assert summary["added_px"] == 0
    assert summary["overlap_skipped_px"] == 20 * 60
    assert summary["withheld_px"] == 0
    assert summary["receivers"]["leg-l"]["donors"] == {
        "hair strand 02": 20 * 60}
    assert summary["kept_px"] == {
        "hair-plausible": 70 * 22 + 8 * 90 + 20 * 265,
        "rooted-through-spanning": 10 * 40,
        "unresolved": 8 * 30,
        "debris": 4}
    assert claimed(d, "hair strand 02")[0] == 0
    for name in ("front hair", "back hair", "hair strand 01",
                 "hair strand 03", "hair strand 04", "leg-l"):
        assert claimed(d, name)[0] == before[name], name
    # Manifest describes the shipped files after the move.
    man = json.load(open(os.path.join(d, "manifest.json")))
    for rec in man["layers"]:
        if rec["name"] in summary["records"]:
            assert rec["pixels"] == claimed(d, rec["name"])[0]
            assert summary["records"][rec["name"]]["pixels"] \
                == rec["pixels"]

    # Refusal: an unknown joined layer beside the fixture
    # means no file is modified.
    d2 = _result(os.path.join(str(tmp_path), "refuse"))
    man_path = os.path.join(d2, "manifest.json")
    man = json.load(open(man_path))
    _png(os.path.join(d2, "layers", "joined.png"),
         [(0, 270, 20, 290, HAIR)])
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    strand_before = claimed(d2, "hair strand 02")[0]
    summary = apply_hair_purity(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    assert claimed(d2, "hair strand 02")[0] == strand_before

    # Behind a flag, default off; sheet splits accept it
    # (preflight passes, missing input is then the error)
    # and aggregate the per-view record.
    assert inspect.signature(
        split_image).parameters["clean_hair"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_hair=True)
    except ValueError as e:
        raise AssertionError(f"clean_hair refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_hair"' in src
    assert 'manifest["hair_purity"]' in src


def test_apply_hair_purity_withholds_unproven_moves(tmp_path):
    """Cycle 5304 guards: a body-suspect component with no
    named receiver, one aimed at hands (B2 verdict pending)
    and one judged under the weak hair-top-band anchor are
    withheld whole -- their px stay in the hair layer."""
    from amvcharsplit.hairpurity import apply_hair_purity

    def build(root, specs, face_box=True):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for name, blobs in specs:
            fname = f"layers/{name}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname})
        man = {"canvas": {"width": W, "height": H},
               "layers": layers}
        if face_box:
            man["face_box"] = [50, 20, 110, 90]
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(man, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12)

    base = [("face", [(55, 25, 105, 90, SKIN)]),
            ("front hair", [(45, 10, 115, 32, HAIR)])]
    # Island below chin+2xface with no body layer near it:
    # geometry condemns it, but no receiver can be named.
    d = build(os.path.join(str(tmp_path), "norecv"), base + [
        ("hair strand 01", [(10, 240, 30, 280, HAIR)])])
    summary = apply_hair_purity(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"] == {"hair strand 01": {
        "px": 20 * 40, "reasons": {"no-receiver": 20 * 40}}}
    assert claimed(d, "hair strand 01") == 20 * 40

    # Island inside hands territory: hands are not wired as
    # confirmed hands before John's B2 verdict.
    d = build(os.path.join(str(tmp_path), "hands"), base + [
        ("hands", [(55, 190, 90, 290, SKIN)]),
        ("hair strand 01", [(60, 200, 80, 260, HAIR)])])
    summary = apply_hair_purity(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"]["hair strand 01"]["reasons"] == {
        "hands-receiver-pending-b2": 20 * 60}
    assert claimed(d, "hair strand 01") == 20 * 60
    assert claimed(d, "hands") == 35 * 100

    # No face in view: the weak hair-top-band anchor cannot
    # prove a move, even with a named leg receiver.
    d = build(os.path.join(str(tmp_path), "weak"), [
        ("front hair", [(45, 10, 115, 32, HAIR)]),
        ("leg-l", [(55, 190, 90, 290, CLOTH)]),
        ("hair strand 01", [(60, 200, 80, 260, HAIR)])],
        face_box=False)
    summary = apply_hair_purity(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"]["hair strand 01"]["reasons"] == {
        "weak-anchor": 20 * 60}
    assert claimed(d, "hair strand 01") == 20 * 60

    # Hair-coloured island beside a leg receiver: geometry
    # cannot tell long hair falling beside the leg from a
    # stolen leg mass, so the colour guard withholds it
    # (cycle 5304 stored measurement: pink hair beside
    # topwear/arm/leg).
    d = build(os.path.join(str(tmp_path), "colour"), base + [
        ("leg-l", [(55, 190, 90, 290, CLOTH)]),
        ("hair strand 01", [(60, 200, 80, 260, HAIR)])])
    summary = apply_hair_purity(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"]["hair strand 01"]["reasons"] == {
        "receiver-colour-mismatch": 20 * 60}
    assert claimed(d, "hair strand 01") == 20 * 60

    # Leg-coloured mass taller than a face height (70px):
    # a stolen body part spanning sections, withheld for
    # decomposition/redraw instead of rehoming whole into
    # whichever section adjacency names.
    d = build(os.path.join(str(tmp_path), "tall"), base + [
        ("leg-l", [(55, 190, 90, 290, CLOTH)]),
        ("hair strand 01", [(60, 200, 80, 285, CLOTH)])])
    summary = apply_hair_purity(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"]["hair strand 01"]["reasons"] == {
        "mass-too-tall-needs-decomposition": 20 * 85}
    assert claimed(d, "hair strand 01") == 20 * 85
