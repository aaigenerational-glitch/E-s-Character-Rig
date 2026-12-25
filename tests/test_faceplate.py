"""Audit B3: blank face-plate prototype.

Fixture replicates the stored pattern: a skin face (two shading
bands) with an iris and mouth baked in under their feature
layers, a hair mass riding the face's edge, and a hair strand
crossing the interior.  The blank plate must be the skin shape
alone, holes redrawn in the nearest band's colour, every claimed
pixel accounted for, missing stack parts named.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.faceplate import clean_face_plate, format_report

W, H = 160, 160
SKIN = (240, 211, 195, 255)
SHADE = (215, 180, 160, 255)
HAIR = (87, 50, 45, 255)
DARK = (30, 30, 40, 255)
LIP = (170, 80, 90, 255)


def _png(path, blobs):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1, rgba in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = rgba
    img.save(path)


def _result(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": None,
                       "pivot": [80.0, 70.0], "z": 30,
                       "kind": "cutout", "in_composite": True})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers, "warnings": []}, f)
    return d


def test_blank_plate_partition_and_redraw(tmp_path):
    d = _result(str(tmp_path), [
        ("face", [(40, 20, 80, 120, SKIN),      # light band
                  (80, 20, 120, 120, SHADE),    # shade band
                  (55, 50, 70, 65, DARK),       # baked iris
                  (70, 95, 90, 105, LIP),       # baked mouth
                  (110, 20, 130, 120, HAIR),    # hair on edge
                  (85, 30, 90, 90, HAIR)]),     # interior strand
        ("iris-l (full circle)", [(55, 50, 70, 65, DARK)]),
        ("mouth", [(70, 95, 90, 105, LIP)]),
        ("front hair", [(128, 20, 150, 120, HAIR)]),
    ])
    out = os.path.join(str(tmp_path), "proto")
    report = clean_face_plate(d, out)
    assert report["problems"] == []
    face = report["faces"][0]
    assert face["claimed_px"] == 9000
    assert face["accounting_ok"]
    assert face["disposition_px"] == {
        "kept-skin": 6275, "baked-feature": 425,
        "foreign-rehome": 2300}
    # Plate is exactly the skin rect: interior holes redrawn,
    # edge hair carved and not grown into.
    assert face["plate_px"] == 7000
    assert face["plate_components"] == 1
    assert face["plate_bbox"] == [40, 20, 110, 120]
    assert face["plate_fill_ratio"] == 1.0
    assert face["baked_left_as_hole_px"] == 0
    assert face["redrawn_px"] == 725
    assert face["missing_stack_parts"] == [
        "iris-r", "eyewhite-l", "eyewhite-r", "eyebrow-l",
        "eyebrow-r", "eyelash-l", "eyelash-r", "nose"]
    foreign = {r["px"]: r for r in face["foreign_components"]}
    assert foreign[2000]["rehome_candidate"] == "front hair"
    assert foreign[2000]["redrawn_over_px"] == 0
    assert foreign[300]["redrawn_over_px"] == 300
    for fname in ("face_blank_plate.png",
                  "face_baked-features-removed.png",
                  "face_foreign-rehome.png", "report.json"):
        assert os.path.exists(os.path.join(out, fname))
    with Image.open(os.path.join(out, "face_blank_plate.png")) as img:
        px = img.load()
        assert px[62, 57] == SKIN     # iris hole, light band
        assert px[87, 60] == SHADE    # strand hole, shade band
        assert px[80, 100][3] == 255  # mouth hole filled
        assert px[80, 100][:3] != LIP[:3]
        assert px[120, 70][3] == 0    # edge hair carved
    assert sorted(os.listdir(d)) == ["layers", "manifest.json"]
    assert "accounting OK" in format_report(report)


def test_features_without_face_and_back_face_are_problems(tmp_path):
    d = _result(str(tmp_path), [
        ("front iris-l (full circle)", [(55, 50, 70, 65, DARK)]),
        ("front mouth", [(70, 95, 90, 105, LIP)]),
        ("back face", [(40, 20, 120, 120, SKIN)]),
    ])
    report = clean_face_plate(d, os.path.join(str(tmp_path), "proto"))
    assert report["faces"] == []
    assert any("no face layer" in p and "front" in p
               for p in report["problems"])
    assert any("phantom" in p for p in report["problems"])


def test_unusable_plates_and_shapes_are_named_not_judged(tmp_path):
    """Cycle 5198 (mirror of neck-clean 5197): wrong-shape
    manifests crashed, an alpha-less face plated as a
    full-canvas slab, an alpha-less feature's footprint
    covered the canvas, a thumbnail face judged in thumbnail
    coordinates while a thumbnail feature silently dropped,
    and duplicate "face" layers overwrote each other's plate
    PNGs.  All must be named problems, excluded, with the
    healthy face still plated and report.json always written.
    """
    root = str(tmp_path)
    face = {"name": "face", "file": "layers/face.png"}
    iris = {"name": "iris-l", "file": "layers/iris.png"}
    hair = {"name": "front hair", "file": "layers/hair.png"}
    canvas = {"width": W, "height": H}

    def img(blobs, size=(W, H), mode="RGBA"):
        im = Image.new(mode, size,
                       (0, 0, 0, 0) if mode == "RGBA" else (0, 0, 0))
        px = im.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba if mode == "RGBA" else rgba[:3]
        return im

    good = {
        "layers/face.png": img([(40, 20, 120, 120, SKIN),
                                (55, 50, 70, 65, DARK)]),
        "layers/iris.png": img([(55, 50, 70, 65, DARK)]),
        "layers/hair.png": img([(128, 20, 150, 120, HAIR)]),
    }
    thumb = img([(0, 0, 10, 10, HAIR)], size=(10, 10))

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
        report = clean_face_plate(d, out)
        assert os.path.exists(os.path.join(out, "report.json")), name
        return d, report

    def manifest(layers, **kw):
        m = {"canvas": canvas, "layers": layers}
        m.update(kw)
        return m

    # Wrong-shape manifests: named, nothing plated.
    for name, man, needle in [
            ("list_manifest", [1, 2], "not a JSON object"),
            ("string_layers", manifest("face"),
             "layers is not a list")]:
        _d, report = case(name, man, good)
        assert report["faces"] == []
        assert any(needle in p for p in report["problems"]), \
            (name, report["problems"])

    # Wrong-shape entries beside a healthy face: named,
    # skipped, healthy face still plates (8000px claimed,
    # 225px baked iris).
    _d, report = case(
        "bad_entries",
        manifest(["face", {"name": 7, "file": "layers/hair.png"},
                  {"file": "layers/hair.png"},
                  {"name": "topwear", "file": 7}, face, iris]),
        good)
    for needle in ("not an object", "unusable name 7",
                   "unusable name None", "unusable file 7"):
        assert any(needle in p for p in report["problems"]), \
            (needle, report["problems"])
    assert [(f["claimed_px"],
             f["disposition_px"]["baked-feature"])
            for f in report["faces"]] == [(8000, 225)]

    # Alpha-less plates: face not plated as a slab; feature
    # footprint does not swallow the face (iris reads missing).
    _d, report = case(
        "flat_face", manifest([face, iris]),
        {**good, "layers/face.png":
         img([(40, 20, 120, 120, SKIN)], mode="RGB")})
    assert report["faces"] == []
    assert any("no alpha channel" in p
               for p in report["problems"])
    _d, report = case(
        "flat_iris", manifest([face, iris]),
        {**good, "layers/iris.png":
         img([(55, 50, 70, 65, DARK)], mode="RGB")})
    assert any("no alpha channel" in p
               for p in report["problems"])
    assert [(f["claimed_px"],
             f["disposition_px"]["baked-feature"])
            for f in report["faces"]] == [(8000, 0)]
    assert "iris-l" in report["faces"][0]["missing_stack_parts"]

    # Thumbnail plates: named and excluded; healthy face
    # still plates beside a thumbnail feature.
    _d, report = case(
        "thumb_iris", manifest([face, iris, hair]),
        {**good, "layers/iris.png": thumb})
    assert any("not the 160x160 canvas" in p
               for p in report["problems"])
    assert [f["claimed_px"] for f in report["faces"]] == [8000]
    _d, report = case(
        "thumb_face", manifest([face, iris]),
        {**good, "layers/face.png": thumb})
    assert report["faces"] == []
    assert any("not the 160x160 canvas" in p
               for p in report["problems"])

    # No usable canvas: named, modal plate size still
    # excludes the thumbnail.
    man = manifest([face, iris, hair])
    del man["canvas"]
    _d, report = case("no_canvas", man,
                      {**good, "layers/iris.png": thumb})
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert [f["claimed_px"] for f in report["faces"]] == [8000]

    # Duplicate face: first usable plate judged once, second
    # named and skipped -- no silent PNG overwrite.  First
    # corrupt: the healthy duplicate plates instead.
    face2 = {"name": "face", "file": "layers/face2.png"}
    files = {**good,
             "layers/face2.png": img([(40, 20, 80, 80, SKIN)])}
    _d, report = case("dup_face", manifest([face, iris, face2]),
                      files)
    assert [f["claimed_px"] for f in report["faces"]] == [8000]
    assert any("duplicate layer name" in p
               for p in report["problems"])
    _d, report = case(
        "dup_face_corrupt_first", manifest([face, iris, face2]),
        {**files, "layers/face.png": b"not a png"})
    assert [f["claimed_px"] for f in report["faces"]] == [2400]
    assert any("unreadable" in p for p in report["problems"])
    assert not any("duplicate" in p for p in report["problems"])

    # Directory where the face PNG should be: named once.
    _d, report = case("dir_face", manifest([face, iris]),
                      {"layers/face.png": "DIR",
                       "layers/iris.png": good["layers/iris.png"]})
    assert report["faces"] == []
    assert sum("face:" in p for p in report["problems"]) == 1

    # CLI: problems are rc 1 even when a face plated,
    # healthy rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _r = case("cli_bad", manifest([face, iris, hair]),
                   {**good, "layers/iris.png": thumb})
    assert partsplit.main(["face-plate", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    healthy, _r = case("cli_good", manifest([face, iris]), good)
    assert partsplit.main(["face-plate", healthy, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["face-plate", healthy, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_view_and_feature_key_resolve_through_taxonomy():
    """Cycle 5231: _view_of stripped a view word by hand, so
    plain "back hair" invented a back view; feature keys must
    keep resolving sided/full-circle spellings through the
    taxonomy-backed _base_name."""
    from amvcharsplit.faceplate import _feature_key, _view_of

    assert _view_of("back hair") is None
    assert _view_of("back hair piece 01") is None
    assert _view_of("back back hair") == "back"
    assert _view_of("front face") == "front"
    assert _view_of("face") is None
    assert _view_of(7) is None
    assert _feature_key("front iris-l (full circle)") == (
        "front", "iris-l", "iris")
    assert _feature_key("iris-r") == (None, "iris-r", "iris")
    assert _feature_key("back hair") is None
    assert _feature_key("iris-l_inpainted") is None


def test_scene_plates_are_not_face_receivers(tmp_path):
    """Cycle 5245 (with neck-clean): the full-canvas background
    plate bordered the foreign hair mass on the face (484px
    ring) and won its receiver proposal over front hair
    (200px), with prop crowding the adjacency list.  Scene
    plates and _inpainted twins (any case) are now neither
    neighbours nor receivers; the feature key likewise refuses
    a capitalised-suffix twin."""
    from amvcharsplit.faceplate import _feature_key

    assert _feature_key("iris-l_INPAINTED") is None
    d = _result(str(tmp_path), [
        ("face", [(40, 20, 110, 120, SKIN),
                  (110, 20, 130, 120, HAIR)]),
        ("front hair", [(128, 20, 150, 120, HAIR)]),
        ("background", [(0, 0, W, H, (200, 200, 200, 255))]),
        ("prop", [(130, 20, 160, 120, (10, 10, 10, 255))]),
        ("eyewhite-l_INPAINTED", [(110, 20, 130, 120, HAIR)]),
    ])
    report = clean_face_plate(d, os.path.join(str(tmp_path), "proto"))
    assert report["problems"] == []
    rows = report["faces"][0]["foreign_components"]
    assert len(rows) == 1
    assert rows[0]["rehome_candidate"] == "front hair"
    assert not {a[0] for a in rows[0]["adjacent"]} & {
        "background", "prop", "eyewhite-l_INPAINTED"}


def test_unknown_combined_layers_are_named_not_receivers(tmp_path):
    """Cycle 5266 (mirror of hair-base 5265): an unknown layer
    (user-combined "front hair combined", bare "hair", an
    unknown _inpainted twin) sat in the neighbour set unnamed
    and won a foreign face mass's rehome proposal over the
    real front hair (484px ring vs 200) with problems []; a
    combined-only "face combined" read as a plain no-face
    omission.  Unknowns are now named problems and never
    neighbours/receivers; an unusable unknown plate is named
    only for its plate and a duplicate keeps its duplicate
    naming."""
    root = str(tmp_path)
    d = _result(root, [
        ("face", [(40, 20, 110, 120, SKIN),
                  (110, 20, 130, 120, HAIR)]),
        ("front hair", [(128, 20, 150, 120, HAIR)]),
        ("front hair combined", [(108, 18, 132, 122, HAIR)]),
        ("hair", [(0, 140, 160, 160, HAIR)]),
        ("hair combined_inpainted", [(0, 0, 160, 10, HAIR)]),
        ("hair", [(0, 130, 160, 140, HAIR)]),   # duplicate
    ])
    report = clean_face_plate(d, os.path.join(root, "proto"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "hair", "hair combined_inpainted"]
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    rows = report["faces"][0]["foreign_components"]
    assert len(rows) == 1
    assert rows[0]["rehome_candidate"] == "front hair"
    assert not {a[0] for a in rows[0]["adjacent"]} & {
        "front hair combined", "hair", "hair combined_inpainted"}

    # Combined-only face: omission named beside the unknown,
    # nothing plated as if the combined layer were the face.
    only = os.path.join(root, "only")
    d = _result(only, [("face combined",
                        [(40, 20, 120, 120, SKIN)])])
    report = clean_face_plate(d, os.path.join(only, "proto"))
    assert report["faces"] == []
    assert any("no face layer" in p for p in report["problems"])
    assert any(p.startswith("face combined: unknown")
               for p in report["problems"])

    # Flat (alpha-less) unknown plate: named for its plate
    # only, not twice; healthy face still plates.
    flat = os.path.join(root, "flat")
    d = _result(flat, [
        ("face", [(40, 20, 120, 120, SKIN)]),
        ("front hair combined", [(128, 20, 150, 120, HAIR)]),
    ])
    with open(os.path.join(d, "manifest.json")) as f:
        combined_file = json.load(f)["layers"][1]["file"]
    Image.new("RGB", (W, H), HAIR[:3]).save(
        os.path.join(d, combined_file))
    report = clean_face_plate(d, os.path.join(flat, "proto"))
    assert [f["claimed_px"] for f in report["faces"]] == [8000]
    named = [p for p in report["problems"]
             if p.startswith("front hair combined")]
    assert len(named) == 1 and "no alpha channel" in named[0]


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5286 (mirror of gate 10 / hair-purity 5285): a
    join under a known name judged clean in every role --
    "face" combined_from face+neck plated as the clean blank
    plate, a joined iris-l baked its footprint into the stack
    and a kind-combined front hair won the foreign mass's
    rehome proposal, all problems [].  Joined layers are now
    named and excluded from every role; a single-constituent
    rename and duplicate constituents stay clean; an unknown
    joined layer carries both reasons; a joined-only face
    names the omission and does not count as the view's face;
    an unusable joined plate is named only for its plate and
    a skipped duplicate join only as a duplicate."""
    root = str(tmp_path)

    def build(tag, specs, changes=None):
        d = _result(os.path.join(root, tag), specs)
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

    skin = [("face", [(40, 20, 120, 120, SKIN)]),
            ("front hair", [(128, 20, 150, 120, HAIR)])]

    # Joined-only face: named, not plated, omission beside it.
    report = clean_face_plate(
        build("face", skin, {"face": {
            "combined_from": ["face", "neck"]}}),
        os.path.join(root, "p1"))
    assert report["faces"] == []
    assert [p.split(":")[0] for p in combined(report)] == ["face"]
    assert any("no usable clean face" in p
               for p in report["problems"])
    assert "combined layer" in format_report(report)

    # Features beside only a joined face: face recovery is
    # still named -- the joined face is not the view's face.
    report = clean_face_plate(
        build("feat", [("face", [(40, 20, 120, 120, SKIN)]),
                       ("iris-l", [(55, 50, 70, 65, DARK)])],
              {"face": {"combined_from": ["face", "neck"]}}),
        os.path.join(root, "p2"))
    assert report["faces"] == []
    assert any("face recovery needed" in p
               for p in report["problems"])
    assert any("no usable clean face" in p
               for p in report["problems"])

    # Joined iris: no footprint, no stack entry, the dark
    # pixels read foreign and iris-l is named missing.
    report = clean_face_plate(
        build("iris",
              [("face", [(40, 20, 120, 120, SKIN),
                         (55, 50, 70, 65, DARK)]),
               ("iris-l", [(55, 50, 70, 65, DARK)])],
              {"iris-l": {"combined_from": ["iris-l", "iris-r"]}}),
        os.path.join(root, "p3"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "iris-l"]
    face = report["faces"][0]
    assert face["disposition_px"] == {
        "kept-skin": 7775, "baked-feature": 0,
        "foreign-rehome": 225}
    assert face["feature_stack"] == []
    assert "iris-l" in face["missing_stack_parts"]

    # Kind-combined front hair: never the rehome receiver.
    report = clean_face_plate(
        build("hair",
              [("face", [(40, 20, 110, 120, SKIN),
                         (110, 20, 130, 120, HAIR)]),
               ("front hair", [(108, 18, 132, 122, HAIR)])],
              {"front hair": {"kind": "combined"}}),
        os.path.join(root, "p4"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    rows = report["faces"][0]["foreign_components"]
    assert len(rows) == 1
    assert rows[0]["rehome_candidate"] is None
    assert "front hair" not in {a[0] for a in rows[0]["adjacent"]}

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named too; healthy face still plates.
    report = clean_face_plate(
        build("unk",
              [("face", [(40, 20, 120, 120, SKIN)]),
               ("front hair combined", [(128, 20, 150, 120, HAIR)]),
               ("iris-l_inpainted", [(55, 50, 70, 65, DARK)])],
              {"front hair combined": {
                   "combined_from": ["front hair", "back hair"]},
               "iris-l_inpainted": {
                   "combined_from": ["iris-l", "iris-r"]}}),
        os.path.join(root, "p5"))
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "front hair combined", "iris-l_inpainted"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert [f["claimed_px"] for f in report["faces"]] == [8000]

    # Clean spellings: single-constituent rename (also under
    # kind combined) and duplicate constituents stay clean.
    report = clean_face_plate(
        build("clean",
              [("face", [(40, 20, 120, 120, SKIN),
                         (55, 50, 70, 65, DARK)]),
               ("iris-l", [(55, 50, 70, 65, DARK)]),
               ("front hair", [(128, 20, 150, 120, HAIR)])],
              {"face": {"combined_from": ["face"]},
               "iris-l": {"kind": "combined",
                          "combined_from": ["iris-l"]},
               "front hair": {"combined_from": [
                   "front hair", "front hair"]}}),
        os.path.join(root, "p6"))
    assert report["problems"] == []
    assert report["faces"][0]["disposition_px"] == {
        "kept-skin": 7775, "baked-feature": 225,
        "foreign-rehome": 0}

    # Joined back face: combined and phantom both named, no
    # omission line for a back view.
    report = clean_face_plate(
        build("back", [("back face", [(40, 20, 120, 120, SKIN)])],
              {"back face": {"combined_from": ["face", "neck"]}}),
        os.path.join(root, "p7"))
    assert report["faces"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "back face"]
    assert any("phantom" in p for p in report["problems"])
    assert not any("no usable clean face" in p
                   for p in report["problems"])

    # Skipped duplicate join: duplicate naming only, the
    # clean first plate still plates.
    d = build("dup", [("face", [(40, 20, 120, 120, SKIN)])])
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    dup = dict(man["layers"][0])
    dup["combined_from"] = ["face", "neck"]
    man["layers"].append(dup)
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_face_plate(d, os.path.join(root, "p8"))
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert [f["claimed_px"] for f in report["faces"]] == [8000]

    # Unusable (alpha-less) joined plate: plate problem only.
    d = build("flat", skin, {"front hair": {"kind": "combined"}})
    with open(os.path.join(d, "manifest.json")) as f:
        hair_file = [layer["file"] for layer in
                     json.load(f)["layers"]
                     if layer["name"] == "front hair"][0]
    Image.new("RGB", (W, H), HAIR[:3]).save(
        os.path.join(d, hair_file))
    report = clean_face_plate(d, os.path.join(root, "p9"))
    assert combined(report) == []
    assert any(p.startswith("front hair:") and "no alpha" in p
               for p in report["problems"])
    assert [f["claimed_px"] for f in report["faces"]] == [8000]


def test_apply_face_plate_plates_and_moves_foreign_only(tmp_path):
    """Queue item 2 fifth wiring step (cycle 5306): applying
    the judge replaces the face with the blank plate (baked
    iris/mouth removed to their stack, holes redrawn
    nearest-band), moves the edge hair mass to front hair,
    and restores the interior strand -- no proven receiver --
    into the plate, withheld and counted.  A judge refusal
    (unknown joined layer) applies nothing."""
    import inspect

    from amvcharsplit.faceplate import apply_face_plate
    from amvcharsplit.split import split_image, split_sheet

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    d = _result(str(tmp_path), [
        ("face", [(40, 20, 80, 120, SKIN),
                  (80, 20, 120, 120, SHADE),
                  (55, 50, 70, 65, DARK),
                  (70, 95, 90, 105, LIP),
                  (110, 20, 130, 120, HAIR),
                  (85, 30, 90, 90, HAIR)]),
        ("iris-l (full circle)", [(55, 50, 70, 65, DARK)]),
        ("mouth", [(70, 95, 90, 105, LIP)]),
        ("front hair", [(128, 20, 150, 120, HAIR)]),
    ])
    front_before = claimed(d, "front hair")[0]
    summary = apply_face_plate(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["faces_applied"] == ["face"]
    assert summary["faces_withheld"] == []
    assert summary["baked_removed_px"] == 425
    assert summary["redrawn_px"] == 725
    assert summary["moved_px"] == 2000
    assert summary["added_px"] == 1800
    assert summary["overlap_skipped_px"] == 200
    assert summary["receivers"]["front hair"]["donors"] == {
        "face": 2000}
    assert summary["withheld"] == {"face": {
        "px": 300, "reasons": {"no-receiver": 300}}}
    assert summary["kept_px"] == {"kept-skin": 6275}
    # Blank plate 7000; withheld strand restored over its
    # redrawn hole (colour back, count unchanged).
    face_px, face_img = claimed(d, "face")
    assert face_px == 7000
    px = face_img.load()
    assert px[62, 57] == SKIN     # baked iris removed, redrawn
    assert px[80, 100][:3] != LIP[:3]   # baked mouth removed
    assert px[120, 70][3] == 0    # edge hair moved out
    assert px[87, 60] == HAIR     # strand withheld, visible
    assert claimed(d, "front hair")[0] == front_before + 1800
    man = json.load(open(os.path.join(d, "manifest.json")))
    for rec in man["layers"]:
        if rec["name"] in summary["records"]:
            assert rec["pixels"] == claimed(d, rec["name"])[0]

    # Refusal: an unknown joined layer beside the fixture
    # means no file is modified.
    d2 = _result(os.path.join(str(tmp_path), "refuse"), [
        ("face", [(40, 20, 120, 120, SKIN),
                  (55, 50, 70, 65, DARK)]),
        ("iris-l (full circle)", [(55, 50, 70, 65, DARK)]),
    ])
    man_path = os.path.join(d2, "manifest.json")
    man = json.load(open(man_path))
    _png(os.path.join(d2, "layers", "joined.png"),
         [(0, 140, 20, 155, HAIR)])
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    before = claimed(d2, "face")[0]
    summary = apply_face_plate(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    assert claimed(d2, "face")[0] == before

    # Behind a flag, default off; sheet splits accept it
    # (preflight passes, missing input is then the error)
    # and aggregate the per-view record.
    assert inspect.signature(
        split_image).parameters["clean_face"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_face=True)
    except ValueError as e:
        raise AssertionError(f"clean_face refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_face"' in src
    assert 'manifest["face_plate"]' in src


def test_apply_face_plate_withholds_unproven_faces(tmp_path):
    """Cycle 5306 guards from the stored crops: a face whose
    baked footprint channels to the silhouette edge and a
    face with no iris/eyewhite stack are withheld whole;
    foreign specks drop, and no-receiver / hands-receiver
    foreign components stay visible in the applied plate."""
    from amvcharsplit.faceplate import apply_face_plate

    def claimed(d, name="face"):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    # Baked iris touching the face edge: holes channel out.
    d = _result(os.path.join(str(tmp_path), "channel"), [
        ("face", [(40, 20, 120, 120, SKIN),
                  (40, 50, 70, 65, DARK)]),
        ("iris-l (full circle)", [(40, 50, 70, 65, DARK)]),
    ])
    before = claimed(d)[0]
    summary = apply_face_plate(d)
    assert summary["applied"] and summary["faces_applied"] == []
    assert summary["faces_withheld"] == ["face"]
    assert summary["withheld"]["face"]["reasons"] == {
        "baked-holes-channel-to-edge": before}
    assert claimed(d)[0] == before

    # Mouth only, no eye stack: not proven to be a face.
    d = _result(os.path.join(str(tmp_path), "noeye"), [
        ("face", [(40, 20, 120, 120, SKIN),
                  (70, 95, 90, 105, LIP)]),
        ("mouth", [(70, 95, 90, 105, LIP)]),
    ])
    before = claimed(d)[0]
    summary = apply_face_plate(d)
    assert summary["applied"] and summary["faces_applied"] == []
    assert summary["withheld"]["face"]["reasons"] == {
        "no-iris-eyewhite-stack": before}
    assert claimed(d)[0] == before

    # Applied face: speck drops, isolated foreign and
    # hands-touching foreign are withheld into the plate.
    d = _result(os.path.join(str(tmp_path), "parts"), [
        ("face", [(40, 20, 120, 120, SKIN),
                  (55, 50, 70, 65, DARK),      # baked iris
                  (45, 30, 47, 31, HAIR),      # 2px speck
                  (90, 30, 100, 40, HAIR),     # isolated 100px
                  (110, 80, 125, 100, HAIR)]),  # touches hands
        ("iris-l (full circle)", [(55, 50, 70, 65, DARK)]),
        ("hands", [(125, 80, 150, 100, SKIN)]),
    ])
    summary = apply_face_plate(d)
    assert summary["applied"] and summary["faces_applied"] == ["face"]
    assert summary["moved_px"] == 0
    assert summary["dropped_speck_px"] == 2
    assert summary["withheld"] == {"face": {
        "px": 400,
        "reasons": {"no-receiver": 100,
                    "hands-receiver-pending-b2": 300}}}
    _px, img = claimed(d)
    px = img.load()
    assert px[62, 57] == SKIN     # baked iris redrawn over
    assert px[45, 30] == SKIN     # speck dropped, hole redrawn
    assert px[95, 35] == HAIR     # isolated foreign withheld
    assert px[120, 90] == HAIR    # hands foreign withheld
