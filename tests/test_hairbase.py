"""Audit B4: hair-base silhouette repair prototype.

Fixture replicates the stored schoolgirl pattern: a hair base
that is a head underlay around the face AND a body silhouette
running down over the topwear/skirt, plus an unclaimed tail
outside every zone and a speck.  Long back hair over the torso
must stay kept (the hair union covers it); body pixels outside
the hair zone must be proposed back to the body layer claiming
them; every pixel must be accounted for.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.hairbase import clean_hair_base, format_report

W, H = 160, 240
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


def _result(root, with_base=True):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    # face_box [50,20,110,90]: chin 90, head width 60, margin 2.
    specs = [
        ("face", [(55, 25, 105, 90, SKIN)]),
        ("front hair", [(45, 10, 115, 30, HAIR)]),
        # Long back hair down the left side over the torso.
        ("back hair", [(35, 15, 50, 170, HAIR)]),
        ("topwear", [(45, 110, 115, 170, CLOTH)]),
        ("skirt", [(45, 170, 115, 210, CLOTH)]),
    ]
    if with_base:
        specs.append(("hair base", [
            (48, 12, 112, 92, HAIR),      # head underlay block
            (58, 40, 62, 44, (0, 0, 0, 0)),  # hole over face px:
            # painted over below -- see note in test
            (60, 95, 100, 205, HAIR),     # body silhouette column
            (38, 100, 48, 165, HAIR),     # under back hair: kept
            (130, 180, 140, 200, HAIR),   # unclaimed tail
            (10, 230, 12, 232, HAIR),     # 4px speck
        ]))
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        # The transparent blob must erase, not paint: draw opaque
        # blobs, then clear any alpha-0 rectangle.
        _png(os.path.join(d, fname),
             [b for b in blobs if b[4][3] > 0])
        img = Image.open(os.path.join(d, fname))
        px = img.load()
        for x0, y0, x1, y1, rgba in blobs:
            if rgba[3] == 0:
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        px[x, y] = (0, 0, 0, 0)
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": None,
                       "pivot": [80.0, 90.0], "z": 10,
                       "kind": "cutout", "in_composite": True})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [50, 20, 110, 90],
                   "layers": layers, "warnings": []}, f)
    return d


def test_body_silhouette_rehomed_and_accounted(tmp_path):
    d = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "proto")
    report = clean_hair_base(d, out)
    assert report["problems"] == []
    base = report["bases"][0]
    # head block 64x80=5120 minus 16 hole = 5104; body column
    # 40x110=4400; back-hair strip 10x65=650; tail 200; speck 4.
    assert base["claimed_px"] == 5104 + 4400 + 650 + 200 + 4
    assert base["accounting_ok"]
    disp = base["disposition_px"]
    assert disp["debris"] == 4
    # Body column below the allowed zone (face box bottom 90 +
    # margin 2 -> allowed to y=92; front/back hair union does
    # not cover x60-100 below y=32): rows 92..205 claimed by
    # topwear (110-170) and skirt (170-205); rows 95..110 are
    # body-claimed by nobody (gap) -> unresolved too.
    assert disp["body-rehome"] == 40 * (205 - 110)
    assert disp["unresolved"] == 200 + 40 * (110 - 95)
    # Kept: head block + column rows 95..92 overlap none... the
    # column starts at y=95, allowed ends y=92, so kept is the
    # head block plus the back-hair strip.
    assert disp["kept-underlay"] == 5104 + 650
    # The 16px hole is over face pixels: never redrawn over face.
    assert base["redrawn_hole_px"] == 0
    assert base["px_below_chin"] > 0
    rows = [r for r in base["component_rows"] if r["body_px"]]
    assert rows and rows[0]["rehome_candidate"] in (
        "topwear", "skirt")
    assert os.path.exists(os.path.join(out, "hair_base_clean.png"))
    assert "body-rehome" in format_report(report)


def test_missing_hair_base_is_named_problem(tmp_path):
    d = _result(str(tmp_path), with_base=False)
    report = clean_hair_base(d, os.path.join(str(tmp_path), "p"))
    assert report["bases"] == []
    assert any("no hair base" in p for p in report["problems"])


def test_unusable_plates_and_shapes_are_named_not_judged(tmp_path):
    """Cycle 5199 (mirror of face-plate 5198): wrong-shape
    manifests crashed, an alpha-less face made the allowed
    zone the whole canvas so the body silhouette read as all
    kept-underlay, an alpha-less hair base judged as a slab, a
    thumbnail body layer silently dropped from the rehome
    claimants, a thumbnail hair base judged in thumbnail
    coordinates, bad face boxes crashed or shrank the zone,
    and duplicate "hair base" layers overwrote each other's
    disposition PNGs.  All must be named problems, excluded,
    with the healthy hair base still partitioned and
    report.json always written.
    """
    root = str(tmp_path)
    face = {"name": "face", "file": "layers/face.png"}
    hair = {"name": "front hair", "file": "layers/hair.png"}
    body = {"name": "topwear", "file": "layers/body.png"}
    base = {"name": "hair base", "file": "layers/base.png"}
    canvas = {"width": 100, "height": 100}

    def img(blobs, size=(100, 100), mode="RGBA"):
        im = Image.new(mode, size,
                       (0, 0, 0, 0) if mode == "RGBA" else (0, 0, 0))
        px = im.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba if mode == "RGBA" else rgba[:3]
        return im

    good = {
        "layers/face.png": img([(35, 15, 65, 50, SKIN)]),
        "layers/hair.png": img([(30, 5, 70, 20, HAIR)]),
        "layers/body.png": img([(30, 60, 70, 95, CLOTH)]),
        # Head underlay 36x44=1584 + body column 20x35=700.
        "layers/base.png": img([(32, 8, 68, 52, HAIR),
                                (40, 55, 60, 90, HAIR)]),
    }
    thumb = img([(0, 0, 10, 10, HAIR)], size=(10, 10))
    healthy_disp = {"kept-underlay": 1584, "body-rehome": 600,
                    "unresolved": 100, "debris": 0}

    def case(name, manifest, files):
        d = os.path.join(root, name)
        for fname, content in files.items():
            path = os.path.join(d, fname)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if content == "DIR":
                os.makedirs(path, exist_ok=True)
            elif isinstance(content, bytes):
                with open(path, "wb") as f:
                    f.write(content)
            else:
                content.save(path)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        out = os.path.join(root, name + "_out")
        report = clean_hair_base(d, out)
        assert os.path.exists(os.path.join(out, "report.json")), name
        return d, report

    def manifest(layers, **kw):
        m = {"canvas": canvas, "face_box": [30, 10, 70, 50],
             "layers": layers}
        m.update(kw)
        return m

    # Wrong-shape manifests: named, nothing partitioned.
    for name, man, needle in [
            ("list_manifest", [1, 2], "not a JSON object"),
            ("string_layers", manifest("face"),
             "layers is not a list")]:
        _d, report = case(name, man, good)
        assert report["bases"] == []
        assert any(needle in p for p in report["problems"]), \
            (name, report["problems"])

    # Wrong-shape entries beside a healthy base: named,
    # skipped, healthy base still partitions.
    _d, report = case(
        "bad_entries",
        manifest(["face", {"name": 7, "file": "layers/hair.png"},
                  {"file": "layers/hair.png"},
                  {"name": "skirt", "file": 7},
                  face, hair, body, base]),
        good)
    for needle in ("not an object", "unusable name 7",
                   "unusable name None", "unusable file 7"):
        assert any(needle in p for p in report["problems"]), \
            (needle, report["problems"])
    assert [b["disposition_px"] for b in report["bases"]] == \
        [healthy_disp]

    # Alpha-less face: named and excluded from the allowed
    # zone -- the body silhouette must NOT read kept-underlay.
    _d, report = case(
        "flat_face", manifest([face, hair, body, base]),
        {**good, "layers/face.png":
         img([(35, 15, 65, 50, SKIN)], mode="RGB")})
    assert any("no alpha channel" in p
               for p in report["problems"])
    assert [b["disposition_px"] for b in report["bases"]] == \
        [healthy_disp]

    # Alpha-less hair base: not judged as a whole-canvas slab.
    _d, report = case(
        "flat_base", manifest([face, hair, body, base]),
        {**good, "layers/base.png":
         img([(32, 8, 68, 52, HAIR)], mode="RGB")})
    assert report["bases"] == []
    assert any("no alpha channel" in p
               for p in report["problems"])

    # Thumbnail plates: named and excluded; a thumbnail body
    # layer is not a silent rehome-claimant drop, a thumbnail
    # base is not judged in thumbnail coordinates.
    _d, report = case(
        "thumb_body", manifest([face, hair, body, base]),
        {**good, "layers/body.png": thumb})
    assert any("not the 100x100 canvas" in p
               for p in report["problems"])
    assert report["bases"][0]["disposition_px"][
        "body-rehome"] == 0
    _d, report = case(
        "thumb_base", manifest([face, hair, body, base]),
        {**good, "layers/base.png": thumb})
    assert report["bases"] == []
    assert any("not the 100x100 canvas" in p
               for p in report["problems"])

    # Bad face boxes: named, dropped, zone from hair/face
    # union only (kept shrinks, body-rehome unchanged).
    for name, fb in [("string_fb", "abcd"),
                     ("nan_fb", [30, 10, float("nan"), 50]),
                     ("reversed_fb", [70, 50, 30, 10])]:
        _d, report = case(
            name, manifest([face, hair, body, base], face_box=fb),
            good)
        assert any("face_box" in p and "unusable" in p
                   for p in report["problems"]), \
            (name, report["problems"])
        assert report["bases"][0]["disposition_px"][
            "body-rehome"] == 600
        assert report["bases"][0]["px_below_chin"] is None

    # No usable canvas: named, modal plate size still
    # excludes the thumbnail.
    man = manifest([face, hair, body, base])
    del man["canvas"]
    _d, report = case("no_canvas", man,
                      {**good, "layers/body.png": thumb})
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert [b["claimed_px"] for b in report["bases"]] == [2284]

    # Duplicate hair base: first usable plate judged once,
    # second named and skipped -- no silent PNG overwrite.
    # First corrupt: the healthy duplicate partitions instead.
    base2 = {"name": "hair base", "file": "layers/base2.png"}
    files = {**good,
             "layers/base2.png": img([(5, 5, 20, 20, HAIR)])}
    _d, report = case("dup_base",
                      manifest([face, hair, body, base, base2]),
                      files)
    assert [b["claimed_px"] for b in report["bases"]] == [2284]
    assert any("duplicate layer name" in p
               for p in report["problems"])
    _d, report = case(
        "dup_base_corrupt_first",
        manifest([face, hair, body, base, base2]),
        {**files, "layers/base.png": b"not a png"})
    assert [b["claimed_px"] for b in report["bases"]] == [225]
    assert any("unreadable" in p for p in report["problems"])
    assert not any("duplicate" in p for p in report["problems"])

    # Directory where the hair-base PNG should be: named once.
    _d, report = case("dir_base", manifest([face, hair, body, base]),
                      {**good, "layers/base.png": "DIR"})
    assert report["bases"] == []
    assert sum("hair base:" in p
               for p in report["problems"]) == 1

    # No hair base at all: report.json still written; a bad
    # back-hair bbox / face box in the giant note is named,
    # not a crash.
    back = {"name": "back hair", "file": "layers/hair.png",
            "bbox": "abcd"}
    _d, report = case("no_base_bad_bbox",
                      manifest([face, back]), good)
    assert report["bases"] == []
    assert any("bbox 'abcd' is unusable" in p
               for p in report["problems"])
    assert any("no hair base" in p for p in report["problems"])

    # CLI: problems are rc 1 even when a base partitioned,
    # healthy rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _r = case("cli_bad", manifest([face, hair, body, base]),
                   {**good, "layers/body.png": thumb})
    assert partsplit.main(["hair-base", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    healthy, _r = case("cli_good",
                       manifest([face, hair, body, base]), good)
    assert partsplit.main(["hair-base", healthy, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["hair-base", healthy, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_headwear_claims_hair_base_silhouette(tmp_path):
    """Cycle 5227: headwear is a worn accessory (30 stored
    layers, 28 manifests with both hair base and headwear;
    foreign.py already judges it a donor), but _BODY_BASES
    omitted it -- a hair-base silhouette duplicating a hat
    brim outside the allowed zone read unresolved ("could be
    a hair tip") instead of body-rehome to the headwear
    section it duplicates.  Every emitted class must land in
    exactly one of hair/feature/body/scene here, so the next
    missed class fails in tests, not in a stored verdict.
    """
    from amvcharsplit import hairbase
    from amvcharsplit.taxonomy import CLASSES
    emitted = {b for b, (_f, _k, s) in CLASSES.items()
               if s == "emitted"}
    groups = [set(hairbase._HAIR_BASES), {"hair base"},
              set(hairbase._FEATURE_BASES),
              set(hairbase._BODY_BASES),
              {"prop", "background"}]
    assert set().union(*groups) == emitted
    assert sum(len(g) for g in groups) == len(emitted)
    # Canonical bases only: parse_layer_name never returns an
    # alias spelling ("skirt" -> "bottomwear").
    assert "skirt" not in hairbase._BODY_BASES

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(55, 25, 105, 90, SKIN)]),
        ("front hair", [(45, 10, 115, 30, HAIR)]),
        # Wide hat brim, piece spelling: claims the strip the
        # hair base duplicates beyond the allowed zone.
        ("headwear piece 01", [(20, 5, 140, 10, CLOTH)]),
        ("hair base", [(48, 12, 112, 92, HAIR),   # underlay
                       (20, 5, 140, 10, HAIR)]),  # brim copy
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
    report = clean_hair_base(d, os.path.join(str(tmp_path), "p"))
    assert report["problems"] == []
    base = report["bases"][0]
    assert base["accounting_ok"]
    assert base["disposition_px"]["body-rehome"] > 0
    assert base["disposition_px"]["unresolved"] == 0
    rows = [r for r in base["component_rows"]
            if r.get("rehome_candidate") == "headwear piece 01"]
    assert rows and rows[0]["body_px"] > 0


def test_inpainted_twins_resolve_through_taxonomy(tmp_path):
    """Cycle 5259: the claimant loop excluded only the exact
    lowercase "_inpainted" suffix and a hair-base twin was
    itself partitioned as a second base.  A front-hair twin
    covering the body silhouette made it all kept-underlay, a
    topwear twin was the rehome receiver, a glasses twin
    blocked the hole redraw, and the twin base claimed the
    whole canvas.  Twins are completion redraws, never the
    shipped section, in any spelling; a twin alone is the
    no-hair-base omission, named as such."""
    root = str(tmp_path)

    def build(name, specs):
        d = os.path.join(root, name)
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (lname, blobs) in enumerate(specs):
            fname = f"layers/L{i:03d}.png"
            img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
            px = img.load()
            for x0, y0, x1, y1, rgba in blobs:
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        px[x, y] = rgba
            if lname == "hair base":
                for y in range(40, 48):
                    for x in range(45, 55):
                        px[x, y] = (0, 0, 0, 0)
            img.save(os.path.join(d, fname))
            layers.append({"name": lname, "file": fname})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": 100, "height": 100},
                       "face_box": [30, 10, 70, 50],
                       "layers": layers}, f)
        return d

    specs = [
        ("face", [(35, 15, 65, 35, SKIN)]),
        ("front hair", [(30, 5, 70, 20, HAIR)]),
        ("topwear", [(30, 60, 70, 75, CLOTH)]),
        # Variant-spelled twins: none may claim, receive, or
        # block the redraw.
        ("topwear_INPAINTED", [(30, 75, 70, 95, CLOTH)]),
        ("front hair_INPAINTED", [(40, 55, 60, 90, HAIR)]),
        ("glasses_INPAINTED", [(45, 40, 55, 48, CLOTH)]),
        ("hair base_inpainted", [(0, 0, 100, 100, HAIR)]),
        # Head block 36x44 minus the 10x8 hole, plus the body
        # column 20x35 below the allowed zone.
        ("hair base", [(32, 8, 68, 52, HAIR),
                       (40, 55, 60, 90, HAIR)]),
    ]
    d = build("result", specs)
    out = os.path.join(root, "proto")
    report = clean_hair_base(d, out)
    assert report["problems"] == []
    assert [b["name"] for b in report["bases"]] == ["hair base"]
    base = report["bases"][0]
    assert base["claimed_px"] == 36 * 44 - 80 + 700
    assert base["accounting_ok"]
    # Kept is the head block only: the front-hair twin does
    # not extend the allowed zone over the body column.
    assert base["disposition_px"] == {
        "kept-underlay": 36 * 44 - 80,
        # Real topwear claims column rows 60-75 only; the
        # twin's rows 75-90 stay unresolved, receiver is the
        # shipped topwear.
        "body-rehome": 20 * 15,
        "unresolved": 20 * 5 + 20 * 15,
        "debris": 0}
    rows = [r for r in base["component_rows"] if r["body_px"]]
    assert rows[0]["rehome_candidate"] == "topwear"
    # The glasses twin does not block the interior redraw.
    assert base["redrawn_hole_px"] == 80
    assert not os.path.exists(
        os.path.join(out, "hair_base_inpainted_clean.png"))

    # A twin alone is the omission, named -- not a partition.
    d2 = build("twin_only", [s for s in specs
                             if s[0] != "hair base"])
    report2 = clean_hair_base(d2, os.path.join(root, "p2"))
    assert report2["bases"] == []
    assert any("no hair base" in p
               and "hair base_inpainted" in p
               for p in report2["problems"])


def test_unknown_combined_layers_are_named_not_dropped(tmp_path):
    """Cycle 5265: a combined/lookalike layer vanished silently
    while the bases partitioned clean (stored sheet: side/back
    bases partitioned with problems [] while the front view's
    only front hair was "front hair combined").  Unknown layers
    are named problems, never allowed-zone/feature/body
    claimant; healthy partition unchanged; a duplicate is
    named as duplicate, not a second unknown; an unusable
    unknown plate is named only for its plate; with no hair
    base the unknown is named beside the omission."""
    root = str(tmp_path)
    d = _result(root)
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    healthy = clean_hair_base(d, os.path.join(root, "h"))
    assert healthy["problems"] == []
    disp = healthy["bases"][0]["disposition_px"]

    extra = [("front hair combined", [(10, 10, 40, 60, HAIR)]),
             ("hair", [(120, 10, 150, 60, HAIR)]),
             ("front hair combined_inpainted",
              [(10, 10, 40, 60, HAIR)]),
             # duplicate of the combined layer: duplicate
             # naming, not a second unknown line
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
    report = clean_hair_base(d, os.path.join(root, "p"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "front hair combined_inpainted",
        "hair"]
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert any(p.startswith("legs combined:")
               and "no alpha" in p for p in report["problems"])
    assert not any("legs combined" in p for p in unknown)
    # Healthy base partitions exactly as before: combined px
    # extend no allowed zone and claim no rehome.
    assert report["bases"][0]["disposition_px"] == disp
    assert "unknown taxonomy class" in format_report(report)

    # No hair base: omission AND the unknown are named.
    d2 = _result(os.path.join(root, "only"), with_base=False)
    man_path = os.path.join(d2, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    _png(os.path.join(d2, "layers", "combined.png"),
         [(45, 10, 115, 60, HAIR)])
    man["layers"].append({"name": "front hair combined",
                          "file": "layers/combined.png"})
    man["layers"].append({"name": "front hair combined",
                          "file": "layers/combined.png"})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_hair_base(d2, os.path.join(root, "p2"))
    assert report["bases"] == []
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert any("no hair base" in p for p in report["problems"])


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5286 (mirror of gate 10 / hair-purity 5285): a
    join under a known name judged clean in every role --
    "front hair" combined_from front+back hair extended the
    allowed zone, a kind-combined topwear claimed the body
    rehome, a joined face blocked the hole redraw and a
    joined hair base partitioned as the clean underlay, all
    problems [].  Joined layers are now named and excluded
    from every role; a single-constituent rename, duplicate
    constituents and a non-list combined_from stay clean; an
    unknown joined layer carries both reasons; a joined-only
    base names the omission, and with no base at all the join
    is named beside that omission; an unusable joined plate
    is named only for its plate and a skipped duplicate join
    only as a duplicate."""
    root = str(tmp_path)

    def build(tag, changes=None, with_base=True):
        d = _result(os.path.join(root, tag), with_base=with_base)
        if changes:
            man_path = os.path.join(d, "manifest.json")
            with open(man_path) as f:
                man = json.load(f)
            for layer in man["layers"]:
                if layer["name"] in changes:
                    layer.update(changes[layer["name"]])
            with open(man_path, "w") as f:
                json.dump(man, f)
        return d

    def combined(report):
        return [p for p in report["problems"]
                if ": combined layer" in p]

    healthy = clean_hair_base(build("healthy"),
                              os.path.join(root, "h"))
    assert healthy["problems"] == []
    disp = healthy["bases"][0]["disposition_px"]

    # Joined front hair: no allowed zone from a joined piece.
    report = clean_hair_base(
        build("front", {"front hair": {
            "combined_from": ["front hair", "back hair"]}}),
        os.path.join(root, "p1"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    got = report["bases"][0]["disposition_px"]
    assert got["kept-underlay"] == disp["kept-underlay"] - 367
    assert got["unresolved"] == disp["unresolved"] + 367

    # Kind-combined topwear: not a body claimant/receiver;
    # only the skirt still claims the silhouette column.
    report = clean_hair_base(
        build("top", {"topwear": {"kind": "combined"}}),
        os.path.join(root, "p2"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    got = report["bases"][0]["disposition_px"]
    assert got["body-rehome"] == 40 * (205 - 170)
    rows = [r for r in report["bases"][0]["component_rows"]
            if r["body_px"]]
    assert rows and rows[0]["rehome_candidate"] == "skirt"

    # Joined face: not a feature blocker, so the enclosed
    # 16px hole over its pixels is redrawn, not kept open.
    report = clean_hair_base(
        build("face", {"face": {
            "combined_from": ["face", "neck"]}}),
        os.path.join(root, "p3"))
    assert [p.split(":")[0] for p in combined(report)] == ["face"]
    assert report["bases"][0]["redrawn_hole_px"] == 16
    assert report["bases"][0]["disposition_px"] == disp

    # Joined-only hair base: named, not partitioned, and the
    # omission is named beside it.
    report = clean_hair_base(
        build("base", {"hair base": {
            "combined_from": ["hair base", "front hair"]}}),
        os.path.join(root, "p4"))
    assert report["bases"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "hair base"]
    assert any("no usable clean hair base" in p
               for p in report["problems"])
    assert "combined layer" in format_report(report)

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named too; healthy partition intact.
    d = build("unk")
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    _png(os.path.join(d, "layers", "X.png"),
         [(10, 10, 40, 60, HAIR)])
    man["layers"].append({
        "name": "front hair combined", "file": "layers/X.png",
        "combined_from": ["front hair", "back hair"]})
    _png(os.path.join(d, "layers", "Y.png"),
         [(10, 10, 40, 60, HAIR)])
    man["layers"].append({
        "name": "hair base_inpainted", "file": "layers/Y.png",
        "combined_from": ["hair base", "front hair"]})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_hair_base(d, os.path.join(root, "p5"))
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "front hair combined", "hair base_inpainted"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert report["bases"][0]["disposition_px"] == disp

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, partition unchanged.
    report = clean_hair_base(
        build("clean", {
            "front hair": {"combined_from": ["front hair"]},
            "topwear": {"combined_from": ["topwear", "topwear"]},
            "skirt": {"combined_from": "skirt+leg"},
            "face": {"kind": "combined",
                     "combined_from": ["face"]}}),
        os.path.join(root, "p6"))
    assert report["problems"] == []
    assert report["bases"][0]["disposition_px"] == disp

    # No hair base at all: the join is named beside the
    # omission, once despite a duplicate joined record.
    d = build("nobase", {"front hair": {
        "combined_from": ["front hair", "back hair"]}},
        with_base=False)
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    man["layers"].append(dict(man["layers"][1]))
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_hair_base(d, os.path.join(root, "p7"))
    assert report["bases"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    assert any("no hair base" in p for p in report["problems"])

    # Skipped duplicate join: duplicate naming only.
    d = build("dup")
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    dup = dict(man["layers"][1])
    dup["combined_from"] = ["front hair", "back hair"]
    man["layers"].append(dup)
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_hair_base(d, os.path.join(root, "p8"))
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert report["bases"][0]["disposition_px"] == disp

    # Unusable (alpha-less) joined plate: plate problem only.
    d = build("flat", {"topwear": {"kind": "combined"}})
    with open(os.path.join(d, "manifest.json")) as f:
        top_file = [layer["file"] for layer in
                    json.load(f)["layers"]
                    if layer["name"] == "topwear"][0]
    Image.new("RGB", (W, H), (200, 180, 160)).save(
        os.path.join(d, top_file))
    report = clean_hair_base(d, os.path.join(root, "p9"))
    assert combined(report) == []
    assert any(p.startswith("topwear:") and "no alpha" in p
               for p in report["problems"])
