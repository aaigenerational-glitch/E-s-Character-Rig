"""Audit B2: neck connectivity-guarded cleanup prototype.

Fixture replicates the stored schoolgirl pattern: a true neck
column under the chin with a vertical gap, a skin hands mass
below it, a dark hair-side mass beside the face, a skin-coloured
fragment beside the face, and a speck -- all riding one neck
layer.  Every pixel must be accounted for; nothing is deleted.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.neckclean import clean_neck, format_report

W, H = 160, 220
SKIN = (240, 211, 195, 255)
HAIR = (87, 50, 45, 255)
CLOTH = (60, 80, 160, 255)


def _png(path, blobs):
    """blobs: [(x0, y0, x1, y1, rgba)] opaque rectangles."""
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
    # face_box [40,20,120,100]: chin 100, centre 80, column 60-100.
    specs = [
        ("face", [(45, 25, 100, 100, SKIN)]),
        ("front hair", [(20, 10, 140, 30, HAIR),
                        (118, 30, 140, 95, HAIR)]),
        ("topwear", [(30, 150, 130, 220, CLOTH),
                     (78, 122, 82, 126, CLOTH)]),  # collar px in gap
        ("neck", [
            (70, 100, 90, 118, SKIN),    # neck column, upper
            (70, 126, 90, 140, SKIN),    # neck column, lower (gap 8)
            (58, 144, 102, 172, SKIN),   # hands mass below column
            (100, 30, 118, 95, HAIR),    # dark hair-side mass
            (125, 40, 135, 70, SKIN),    # skin fragment beside face
            (10, 200, 12, 202, SKIN),    # 4px speck
        ]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": None,
                       "pivot": [80.0, 100.0], "z": 30,
                       "kind": "cutout", "in_composite": True})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [40, 20, 120, 100],
                   "layers": layers, "warnings": []}, f)
    return d


def test_neck_components_classified_and_accounted(tmp_path):
    d = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "proto")
    report = clean_neck(d, out)
    assert report["problems"] == []
    neck = report["necks"][0]
    # 360 + 280 column, 1232 hands, 1170 hair, 300 fragment, 4 speck
    assert neck["claimed_px"] == 3346
    assert neck["accounting_ok"]
    assert neck["disposition_px"] == {
        "neck": 640, "hands-candidate": 1232,
        "foreign-rehome": 1170, "unresolved": 300, "debris": 4}
    rows = {r["disposition"]: r for r in neck["component_rows"]
            if r["disposition"] != "neck"}
    assert rows["foreign-rehome"]["rehome_candidate"] == "front hair"
    assert rows["hands-candidate"]["px"] == 1232
    # Bridge fills the 8px gap across the 20px column minus the
    # 4x4 collar block topwear already claims: 160 - 16 = 144.
    assert neck["bridge_redrawn_px"] == 144
    for fname in ("neck_clean.png", "neck_hands-candidate.png",
                  "neck_foreign-rehome.png", "neck_unresolved.png",
                  "neck_debris.png", "report.json"):
        assert os.path.exists(os.path.join(out, fname))
    with Image.open(os.path.join(out, "neck_clean.png")) as img:
        px = img.load()
        assert px[75, 122][3] == 255      # bridged
        assert px[80, 124][3] == 0        # collar claim respected
        assert px[80, 160][3] == 0        # hands not in neck
        assert px[109, 60][3] == 0        # hair mass not in neck
    # Input folder untouched.
    assert sorted(os.listdir(d)) == ["layers", "manifest.json"]
    assert "accounting OK" in format_report(report)


def test_missing_neck_and_face_geometry_are_problems(tmp_path):
    d = os.path.join(str(tmp_path), "empty")
    os.makedirs(os.path.join(d, "layers"))
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": [], "warnings": []}, f)
    report = clean_neck(d, os.path.join(str(tmp_path), "proto"))
    assert report["necks"] == []
    assert any("no neck layer" in p for p in report["problems"])


def test_unusable_inputs_named_not_judged(tmp_path):
    """Cycle 5197 (mirror of debris 5196): wrong shapes crashed
    clean_neck (list manifest, string layers/layer, int name,
    string face_box), a NaN/reversed face_box classified
    against nonsense geometry unnamed, an alpha-less neck was
    classified as a full-canvas slab and an alpha-less face
    poisoned the skin prototype to the background, a
    thumbnail plate crashed adjacency, and duplicate "neck"
    layers overwrote each other's PNGs.  All must be named
    problems, excluded, with the healthy neck still judged
    and report.json written even when nothing classifies."""
    root = str(tmp_path)
    face = {"name": "face", "file": "layers/face.png",
            "bbox": [40, 20, 120, 100]}
    neck = {"name": "neck", "file": "layers/neck.png"}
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
        "layers/face.png": img([(45, 25, 100, 100, SKIN)]),
        "layers/neck.png": img([(70, 100, 90, 140, SKIN),
                                (100, 30, 118, 95, HAIR)]),
        "layers/hair.png": img([(118, 30, 140, 95, HAIR)]),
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
        report = clean_neck(d, out)
        assert os.path.exists(os.path.join(out, "report.json")), name
        return d, report

    def manifest(layers, **kw):
        m = {"canvas": canvas, "face_box": [40, 20, 120, 100],
             "layers": layers}
        m.update(kw)
        return m

    # Wrong-shape manifests: named, nothing classified.
    for name, man, needle in [
            ("list_manifest", [1, 2], "not a JSON object"),
            ("string_layers", manifest("neck"),
             "layers is not a list")]:
        _d, report = case(name, man, good)
        assert report["necks"] == []
        assert any(needle in p for p in report["problems"]), \
            (name, report["problems"])

    # Wrong-shape entries beside a healthy neck: named,
    # skipped, healthy neck still classifies (1970px).
    _d, report = case(
        "bad_entries",
        manifest(["neck", {"name": 7, "file": "layers/hair.png"},
                  {"file": "layers/hair.png"},
                  {"name": "topwear", "file": 7}, face, neck]),
        good)
    for needle in ("not an object", "unusable name 7",
                   "unusable name None", "unusable file 7"):
        assert any(needle in p for p in report["problems"]), \
            (needle, report["problems"])
    assert [n["claimed_px"] for n in report["necks"]] == [1970]

    # Unusable face_box: named, usable face bbox takes over.
    for name, box in [("box_string", "abcd"),
                      ("box_nan", [40, 20, float("nan"), 100]),
                      ("box_reversed", [120, 100, 40, 20]),
                      ("box_bool", [40, 20, True, 100])]:
        _d, report = case(name, manifest([face, neck],
                                         face_box=box), good)
        assert any("face_box" in p and "unusable" in p
                   for p in report["problems"]), \
            (name, report["problems"])
        assert report["face_box"] == [40.0, 20.0, 120.0, 100.0]
        assert [n["claimed_px"] for n in report["necks"]] == [1970]
    # ...and with no usable bbox either, geometry is refused.
    _d, report = case(
        "box_refused",
        manifest([{"name": "face", "file": "layers/face.png"},
                  neck], face_box=[120, 100, 40, 20]), good)
    assert report["necks"] == []
    assert any("no usable face_box" in p
               for p in report["problems"])

    # Alpha-less plates: neck not classified as a slab; face
    # does not poison the skin prototype.
    _d, report = case(
        "flat_neck", manifest([face, neck]),
        {**good, "layers/neck.png":
         img([(70, 100, 90, 140, SKIN)], mode="RGB")})
    assert report["necks"] == []
    assert any("no alpha channel" in p
               for p in report["problems"])
    _d, report = case(
        "flat_face", manifest([face, neck]),
        {**good, "layers/face.png":
         img([(45, 25, 100, 100, SKIN)], mode="RGB")})
    assert report["necks"] == []
    assert any("no alpha channel" in p
               for p in report["problems"])
    assert any("no usable face layer" in p
               for p in report["problems"])

    # Thumbnail plates: named, excluded, no broadcast crash;
    # healthy neck still classifies beside a thumbnail other.
    _d, report = case(
        "thumb_other", manifest([face, neck, hair]),
        {**good, "layers/hair.png": thumb})
    assert any("not the 160x220 canvas" in p
               for p in report["problems"])
    assert [n["claimed_px"] for n in report["necks"]] == [1970]
    _d, report = case(
        "thumb_neck", manifest([face, neck]),
        {**good, "layers/neck.png": thumb})
    assert report["necks"] == []
    assert any("not the 160x220 canvas" in p
               for p in report["problems"])

    # No usable canvas: named, modal plate size still
    # excludes the thumbnail.
    man = manifest([face, neck, hair])
    del man["canvas"]
    _d, report = case("no_canvas", man,
                      {**good, "layers/hair.png": thumb})
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert [n["claimed_px"] for n in report["necks"]] == [1970]

    # Duplicate neck: first usable plate judged once, second
    # named and skipped -- no silent PNG overwrite.
    neck2 = {"name": "neck", "file": "layers/neck2.png"}
    files = {**good,
             "layers/neck2.png": img([(70, 100, 90, 120, SKIN)])}
    _d, report = case("dup_neck", manifest([face, neck, neck2]),
                      files)
    assert [n["claimed_px"] for n in report["necks"]] == [1970]
    assert any("duplicate layer name" in p
               for p in report["problems"])
    # First neck corrupt: the healthy duplicate judges instead.
    _d, report = case(
        "dup_neck_corrupt_first", manifest([face, neck, neck2]),
        {**files, "layers/neck.png": b"not a png"})
    assert [n["claimed_px"] for n in report["necks"]] == [400]
    assert any("unreadable" in p for p in report["problems"])
    assert not any("duplicate" in p for p in report["problems"])

    # Directory where the neck PNG should be: named once.
    _d, report = case("dir_neck", manifest([face, neck]),
                      {"layers/face.png": good["layers/face.png"],
                       "layers/neck.png": "DIR"})
    assert report["necks"] == []
    assert sum("neck:" in p for p in report["problems"]) == 1

    # CLI: problems are rc 1 even when a neck classified,
    # healthy rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _r = case("cli_bad", manifest([face, neck, hair]),
                   {**good, "layers/hair.png": thumb})
    assert partsplit.main(["neck-clean", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    healthy, _r = case("cli_good", manifest([face, neck]), good)
    assert partsplit.main(["neck-clean", healthy, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["neck-clean", healthy, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_underlay_bases_resolve_through_taxonomy(tmp_path):
    """Cycle 5231: _base_name stripped a view word by hand, so
    plain "back hair" read as "hair" and piece suffixes stayed
    on ("hair base piece 01") -- 1,246 of 1,737 stored underlay
    layers escaped the never-propose-as-receiver exclusion and
    a foreign neck mass could be proposed a rehome into the
    completed back-hair/hair-base underlay.  Bases now resolve
    through the taxonomy in every emitted spelling."""
    from amvcharsplit.neckclean import _UNDERLAYS, _base_name
    from amvcharsplit.taxonomy import CLASSES

    for base, (_fam, _kind, status) in CLASSES.items():
        if status != "emitted":
            continue
        for spelling in (base, f"front {base}", f"back {base}",
                         f"{base} piece 01", f"side {base} piece 02",
                         base.upper()):
            assert _base_name(spelling) == base, spelling
        assert _base_name(f"{base}-l") == f"{base}-l"
        assert _base_name(f"front {base}-r piece 01") == f"{base}-r"
    # Aliases canonicalise; unknowns stay themselves.
    assert _base_name("skirt") == "bottomwear"
    assert _base_name("ears-l") == "ear-l"
    assert _base_name("legs") == "leg"
    assert _base_name("wig") == "wig"
    assert _base_name(7) == 7
    for spelling in ("back hair", "back hair piece 01",
                     "front back hair piece 04", "hair base",
                     "hair base piece 01", "side hair base"):
        assert _base_name(spelling) in _UNDERLAYS, spelling

    # End to end: a foreign neck mass whose only neighbours are
    # underlay pieces gets no receiver, named as unproven --
    # never a rehome into back hair / hair base.
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(45, 25, 95, 100, SKIN)]),
        ("back hair piece 01", [(118, 30, 140, 95, HAIR)]),
        ("hair base piece 01", [(100, 95, 140, 110, HAIR)]),
        ("neck", [(70, 100, 90, 140, SKIN),
                  (100, 30, 118, 95, HAIR)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [40, 20, 120, 100],
                   "layers": layers, "warnings": []}, f)
    report = clean_neck(d, os.path.join(str(tmp_path), "proto"))
    assert report["problems"] == []
    rows = [r for r in report["necks"][0]["component_rows"]
            if r["disposition"] == "foreign-rehome"]
    assert len(rows) == 1
    assert rows[0]["rehome_candidate"] is None
    assert "no non-underlay, non-scene, known neighbour" in rows[0]["why"]
    assert {a[0] for a in rows[0]["adjacent"]} == {
        "back hair piece 01", "hair base piece 01"}


def test_scene_plates_are_not_receivers_or_bridge_occupants(tmp_path):
    """Cycle 5245 (mirror of edge-clean 5243): scene plates
    were ordinary neighbours here, so the full-canvas
    background plate won the foreign-rehome receiver proposal
    (336px border vs front hair's 168), crowded real neighbours
    out of the adjacency list, and -- counted in
    claimed-by-others -- blocked the neck bridge redraw
    entirely (144px -> 0) on any scene output.  Background/prop
    in any emitted spelling and _inpainted twins (any case) are
    now neither receivers, neighbours, nor bridge occupants;
    lookalikes stay neighbours."""
    from amvcharsplit.neckclean import _SCENE_BASES, _is_scene_or_twin
    from amvcharsplit.taxonomy import CLASSES

    assert {b for b, (_f, kind, _s) in CLASSES.items()
            if kind == "scene"} == set(_SCENE_BASES)
    for spelling in ("background", "front background",
                     "Background piece 01", "prop", "side prop",
                     "PROP", "eyewhite-l_inpainted",
                     "front hair_INPAINTED"):
        assert _is_scene_or_twin(spelling), spelling
    for spelling in ("backgroundXYZ", "propXYZ", "scenery",
                     "front hair", "back hair piece 01", 7):
        assert not _is_scene_or_twin(spelling), spelling

    # End to end on the standard fixture plus a scene pair and
    # a capitalised-suffix twin claiming the bridge gap: the
    # bridge and the front-hair receiver are restored exactly.
    d = _result(str(tmp_path))
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    for name, blobs in [
            ("background", [(0, 0, W, H, (200, 200, 200, 255))]),
            ("prop", [(118, 30, 150, 95, (10, 10, 10, 255))]),
            ("front hair_INPAINTED",
             [(70, 118, 90, 126, HAIR)])]:
        fname = f"layers/{name}.png"
        _png(os.path.join(d, fname), blobs)
        man["layers"].append({"name": name, "file": fname})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_neck(d, os.path.join(str(tmp_path), "proto"))
    assert report["problems"] == []
    neck = report["necks"][0]
    assert neck["bridge_redrawn_px"] == 144
    rows = {r["disposition"]: r for r in neck["component_rows"]
            if r["disposition"] != "neck"}
    assert rows["foreign-rehome"]["rehome_candidate"] == "front hair"
    for row in rows.values():
        assert not {a[0] for a in row["adjacent"]} & {
            "background", "prop", "front hair_INPAINTED"}, row


def test_unknown_combined_layers_are_named_not_receivers(tmp_path):
    """Cycle 5267 (mirror of face-plate 5266): an unknown layer
    (user-combined "front hair combined", bare "hair", an
    unknown _inpainted twin) sat in the neighbour set unnamed,
    so on fixture it won a foreign neck mass's rehome proposal
    over the real front hair (336px ring vs 168) and blocked
    the bridge redraw entirely (144px -> 0) with problems [];
    the stored sheet proofs named only the missing neck, the
    ae-check proof only the missing face geometry, and a
    combined-only "neck combined" read as a plain omission.
    Unknowns are now named problems, never neighbours,
    receivers or bridge occupants; an unusable unknown plate
    is named only for its plate, a duplicate keeps its
    duplicate naming."""
    root = str(tmp_path)
    d = _result(os.path.join(root, "case"))
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    for name, blobs in [
            # Ring around the foreign hair mass + bridge gap.
            ("front hair combined",
             [(96, 26, 122, 99, HAIR), (70, 118, 90, 126, HAIR)]),
            ("hair", [(0, 0, 160, 10, HAIR)]),
            ("hair combined_inpainted", [(0, 205, 160, 220, HAIR)])]:
        fname = f"layers/{name}.png"
        _png(os.path.join(d, fname), blobs)
        man["layers"].append({"name": name, "file": fname})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_neck(d, os.path.join(root, "proto"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "hair", "hair combined_inpainted"]
    neck = report["necks"][0]
    assert neck["bridge_redrawn_px"] == 144
    assert neck["disposition_px"] == {
        "neck": 640, "hands-candidate": 1232,
        "foreign-rehome": 1170, "unresolved": 300, "debris": 4}
    rows = {r["disposition"]: r for r in neck["component_rows"]
            if r["disposition"] != "neck"}
    assert rows["foreign-rehome"]["rehome_candidate"] == "front hair"
    for row in rows.values():
        assert not {a[0] for a in row["adjacent"]} & {
            "front hair combined", "hair",
            "hair combined_inpainted"}, row

    def small(name, layers, blobs_by_file, **kw):
        d = os.path.join(root, name)
        os.makedirs(os.path.join(d, "layers"))
        for fname, blobs in blobs_by_file.items():
            _png(os.path.join(d, fname), blobs)
        man = {"canvas": {"width": W, "height": H},
               "face_box": [40, 20, 120, 100], "layers": layers}
        man.update(kw)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(man, f)
        return clean_neck(d, os.path.join(root, name + "_out"))

    # Combined-only neck: omission named beside the unknown,
    # nothing classified as if it were the neck.
    report = small(
        "only", [{"name": "neck combined", "file": "layers/c.png"}],
        {"layers/c.png": [(70, 100, 90, 140, SKIN)]})
    assert report["necks"] == []
    assert any(p.startswith("neck combined: unknown")
               for p in report["problems"])
    assert any("no neck layer" in p for p in report["problems"])

    # No face geometry beside a bare "hair" (stored ae-check
    # shape): unknown named beside the refusal.
    report = small(
        "nogeo",
        [{"name": "neck", "file": "layers/n.png"},
         {"name": "hair", "file": "layers/h.png"}],
        {"layers/n.png": [(70, 100, 90, 140, SKIN)],
         "layers/h.png": [(0, 0, 160, 10, HAIR)]},
        face_box=None)
    assert report["necks"] == []
    assert any(p.startswith("hair: unknown")
               for p in report["problems"])
    assert any("no usable face_box" in p
               for p in report["problems"])

    # Flat (alpha-less) unknown plate: named for its plate
    # only, healthy neck still classifies with bridge intact.
    d = _result(os.path.join(root, "flat"))
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    _png(os.path.join(d, "layers/combined.png"),
         [(70, 118, 90, 126, HAIR)])
    Image.open(os.path.join(d, "layers/combined.png")) \
        .convert("RGB").save(os.path.join(d, "layers/combined.png"))
    man["layers"].append({"name": "front hair combined",
                          "file": "layers/combined.png"})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = clean_neck(d, os.path.join(root, "flat_out"))
    named = [p for p in report["problems"]
             if p.startswith("front hair combined")]
    assert len(named) == 1 and "no alpha channel" in named[0]
    assert report["necks"][0]["bridge_redrawn_px"] == 144

    # Duplicate unknown: first named unknown, second keeps
    # its duplicate naming -- never two unknown lines.
    report = small(
        "dup",
        [{"name": "face", "file": "layers/f.png"},
         {"name": "neck", "file": "layers/n.png"},
         {"name": "hair", "file": "layers/h.png"},
         {"name": "hair", "file": "layers/h2.png"}],
        {"layers/f.png": [(45, 25, 100, 100, SKIN)],
         "layers/n.png": [(70, 100, 90, 140, SKIN)],
         "layers/h.png": [(0, 0, 160, 10, HAIR)],
         "layers/h2.png": [(0, 205, 160, 220, HAIR)]})
    assert sum(p.startswith("hair: unknown")
               for p in report["problems"]) == 1
    assert any("duplicate layer name" in p
               for p in report["problems"])
    assert [n["claimed_px"] for n in report["necks"]] == [800]


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5287 (mirror of gate 10 / hair-base 5286): a join
    under a known name judged clean in every role -- "front
    hair" combined_from front+back hair won the foreign
    mass's rehome proposal, a kind-combined topwear claimed
    bridge pixels, a joined face supplied the skin prototype
    (and its bbox the face geometry), and a joined neck
    classified as the clean neck, all problems [].  Joined
    layers are now named and excluded from every role; a
    single-constituent rename, duplicate constituents and a
    non-list combined_from stay clean; an unknown joined
    layer carries both reasons; a joined-only neck names the
    omission, and with no neck at all the join is named
    beside that omission; an unusable joined plate is named
    only for its plate and a skipped duplicate join only as
    a duplicate."""
    root = str(tmp_path)

    def build(tag, changes=None, appends=()):
        d = _result(os.path.join(root, tag))
        man_path = os.path.join(d, "manifest.json")
        with open(man_path) as f:
            man = json.load(f)
        for layer in man["layers"]:
            if layer["name"] in (changes or {}):
                layer.update(changes[layer["name"]])
        for name, blobs, extra in appends:
            fname = f"layers/{name}.png"
            _png(os.path.join(d, fname), blobs)
            man["layers"].append({"name": name, "file": fname,
                                  **extra})
        with open(man_path, "w") as f:
            json.dump(man, f)
        return d

    def combined(report):
        return [p for p in report["problems"]
                if ": combined layer" in p]

    healthy = clean_neck(build("healthy"),
                         os.path.join(root, "h"))
    assert healthy["problems"] == []
    disp = healthy["necks"][0]["disposition_px"]

    # Joined front hair: never the rehome receiver.
    report = clean_neck(
        build("front", {"front hair": {
            "combined_from": ["front hair", "back hair"]}}),
        os.path.join(root, "p1"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    neck = report["necks"][0]
    assert neck["disposition_px"] == disp
    rows = {r["disposition"]: r for r in neck["component_rows"]
            if r["disposition"] != "neck"}
    assert rows["foreign-rehome"]["rehome_candidate"] != \
        "front hair"
    assert "front hair" not in {
        a[0] for r in rows.values() for a in r["adjacent"]}

    # Kind-combined topwear: not a bridge occupant, so the
    # collar claim in the gap no longer blocks the redraw.
    report = clean_neck(
        build("top", {"topwear": {"kind": "combined"}}),
        os.path.join(root, "p2"))
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    assert report["necks"][0]["bridge_redrawn_px"] == 160

    # Joined face: not the skin prototype.
    report = clean_neck(
        build("face", {"face": {
            "combined_from": ["face", "neck"]}}),
        os.path.join(root, "p3"))
    assert report["necks"] == []
    assert [p.split(":")[0] for p in combined(report)] == ["face"]
    assert any("no usable face layer" in p
               for p in report["problems"])

    # Joined-only neck: named, not classified, omission named.
    report = clean_neck(
        build("neck", {"neck": {
            "combined_from": ["neck", "hands"]}}),
        os.path.join(root, "p4"))
    assert report["necks"] == []
    assert [p.split(":")[0] for p in combined(report)] == ["neck"]
    assert any("no usable clean neck" in p
               for p in report["problems"])
    assert "combined layer" in format_report(report)

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named too; healthy neck intact.
    report = clean_neck(
        build("unk", appends=[
            ("front hair combined", [(96, 26, 122, 99, HAIR),
                                     (70, 118, 90, 126, HAIR)],
             {"combined_from": ["front hair", "back hair"]}),
            ("front hair_inpainted", [(70, 118, 90, 126, HAIR)],
             {"combined_from": ["front hair", "back hair"]}),
        ]),
        os.path.join(root, "p5"))
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "front hair combined", "front hair_inpainted"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert report["necks"][0]["disposition_px"] == disp
    assert report["necks"][0]["bridge_redrawn_px"] == 144

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, classification unchanged.
    report = clean_neck(
        build("clean", {
            "front hair": {"combined_from": ["front hair"]},
            "topwear": {"combined_from": ["topwear", "topwear"]},
            "face": {"kind": "combined",
                     "combined_from": ["face"]},
            "neck": {"combined_from": "neck+hands"}}),
        os.path.join(root, "p6"))
    assert report["problems"] == []
    assert report["necks"][0]["disposition_px"] == disp
    assert report["necks"][0]["bridge_redrawn_px"] == 144

    def small(name, layers, blobs_by_file, **kw):
        d = os.path.join(root, name)
        os.makedirs(os.path.join(d, "layers"))
        for fname, blobs in blobs_by_file.items():
            _png(os.path.join(d, fname), blobs)
        man = {"canvas": {"width": W, "height": H},
               "face_box": [40, 20, 120, 100], "layers": layers}
        man.update(kw)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(man, f)
        return clean_neck(d, os.path.join(root, name + "_out"))

    # No neck at all: the join is named beside the omission,
    # once despite a duplicate joined record.
    joined_hair = {"name": "front hair", "file": "layers/h.png",
                   "combined_from": ["front hair", "back hair"]}
    report = small(
        "noneck", [joined_hair, dict(joined_hair)],
        {"layers/h.png": [(20, 10, 140, 30, HAIR)]})
    assert report["necks"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    assert any("no neck layer" in p for p in report["problems"])

    # Joined face bbox is not face geometry: refusal named
    # beside the join (plates uninspected on that path).
    report = small(
        "nogeo",
        [{"name": "neck", "file": "layers/n.png"},
         {"name": "face", "file": "layers/f.png",
          "bbox": [40, 20, 120, 100],
          "combined_from": ["face", "neck"]}],
        {"layers/n.png": [(70, 100, 90, 140, SKIN)],
         "layers/f.png": [(45, 25, 100, 100, SKIN)]},
        face_box=None)
    assert report["necks"] == []
    assert [p.split(":")[0] for p in combined(report)] == ["face"]
    assert any("no usable face_box" in p
               for p in report["problems"])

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
    report = clean_neck(d, os.path.join(root, "p7"))
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert report["necks"][0]["disposition_px"] == disp

    # Unusable (alpha-less) joined plate: plate problem only.
    d = build("flat", {"topwear": {"kind": "combined"}})
    with open(os.path.join(d, "manifest.json")) as f:
        top_file = [layer["file"] for layer in
                    json.load(f)["layers"]
                    if layer["name"] == "topwear"][0]
    Image.new("RGB", (W, H), (60, 80, 160)).save(
        os.path.join(d, top_file))
    report = clean_neck(d, os.path.join(root, "p8"))
    assert combined(report) == []
    assert any(p.startswith("topwear:") and "no alpha" in p
               for p in report["problems"])
    assert report["necks"][0]["bridge_redrawn_px"] == 160


def test_apply_neck_clean_moves_foreign_only(tmp_path):
    """Queue item 2 fourth wiring step (cycle 5305): applying
    the judge moves the dark hair-side mass out of the neck
    into front hair (its named receiver), drops the speck and
    adds the guarded bridge redraw to the neck plate, while
    the hands candidate (B2 verdict pending) and the
    unresolved skin fragment stay visible in the neck layer,
    counted.  A judge refusal (unknown joined layer) applies
    nothing."""
    import inspect

    from amvcharsplit.neckclean import apply_neck_clean
    from amvcharsplit.split import split_image, split_sheet

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    d = _result(str(tmp_path))
    front_before = claimed(d, "front hair")[0]
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["moved_px"] == 1170
    assert summary["added_px"] == 1170
    assert summary["overlap_skipped_px"] == 0
    assert summary["receivers"]["front hair"]["donors"] == {
        "neck": 1170}
    assert summary["dropped_debris_px"] == 4
    assert summary["bridge_redrawn_px"] == 144
    assert summary["withheld"] == {"neck": {
        "px": 1232,
        "reasons": {"hands-candidate-pending-b2": 1232}}}
    assert summary["kept_px"] == {"neck": 640, "unresolved": 300}
    # Neck plate: 3346 - 1170 moved - 4 debris + 144 bridge;
    # hands mass and unresolved fragment still in it.
    neck_px, neck_img = claimed(d, "neck")
    assert neck_px == 2316
    px = neck_img.load()
    assert px[80, 160][3] == 255     # hands withheld, visible
    assert px[130, 55][3] == 255     # unresolved kept visible
    assert px[109, 60][3] == 0       # hair mass moved out
    assert px[75, 122][3] == 255     # bridge redrawn
    assert px[80, 124][3] == 0       # collar claim respected
    assert claimed(d, "front hair")[0] == front_before + 1170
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
         [(0, 200, 20, 215, HAIR)])
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    summary = apply_neck_clean(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    assert claimed(d2, "neck")[0] == 3346

    # Behind a flag, default off; sheet splits accept it
    # (preflight passes, missing input is then the error)
    # and aggregate the per-view record.
    assert inspect.signature(
        split_image).parameters["clean_neck"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_neck=True)
    except ValueError as e:
        raise AssertionError(f"clean_neck refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_neck"' in src
    assert 'manifest["neck_clean"]' in src


def test_apply_neck_clean_withholds_unproven_moves(tmp_path):
    """Cycle 5305 guards: a foreign neck component with no
    named receiver and one whose only receiver is hands
    (B2 verdict pending) are withheld whole -- their px stay
    in the neck layer."""
    from amvcharsplit.neckclean import apply_neck_clean

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(45, 25, 100, 100, SKIN)]),
        ("hands", [(120, 150, 150, 190, SKIN)]),
        ("neck", [
            (70, 100, 90, 130, SKIN),    # true neck column
            (10, 180, 30, 205, HAIR),    # foreign, nothing near
            (100, 160, 120, 185, HAIR),  # foreign, touches hands
        ]),
    ]
    layers = []
    for name, blobs in specs:
        fname = f"layers/{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [40, 20, 120, 100],
                   "layers": layers}, f)
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"] == {"neck": {
        "px": 1000,
        "reasons": {"no-receiver": 500,
                    "hands-receiver-pending-b2": 500}}}
    man = json.load(open(os.path.join(d, "manifest.json")))
    rec = next(r for r in man["layers"] if r["name"] == "neck")
    img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
    assert sum(1 for a in img.getchannel("A").getdata()
               if a > 12) == 600 + 1000


def test_apply_neck_clean_withholds_leg_receiver_and_dwarfing_mass(tmp_path):
    """Cycle 5317 defect: John's 160px schoolgirl split --
    neck_clean moved the neck's whole 5,248px foreign mass
    into the fused torso+skirt+leg "leg-l" (adjacency alone
    proposed it) and shipped a 0px neck section.  A neck
    foreign mass is never proven leg/footwear/bottomwear by
    touching a fused lower body, and a mass dwarfing the
    kept neck column (>4x, or any mass with no kept column)
    is upstream mis-segmentation: both withheld whole, px
    staying visible in the neck.  The stored schoolgirl's
    legitimate ratio (487px hair mass, 204px kept) still
    moves -- covered by test_apply_neck_clean_moves_foreign_only
    (1170px vs 640px kept)."""
    from amvcharsplit.neckclean import apply_neck_clean

    def build(tag, specs):
        d = os.path.join(str(tmp_path), tag)
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for name, blobs in specs:
            fname = f"layers/{name}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "face_box": [40, 20, 120, 100],
                       "layers": layers}, f)
        return d

    def neck_px(d):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == "neck")
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata() if a > 12)

    # 5317 shape: no kept neck column; the neck's only mass is
    # foreign and borders only the fused leg-l.
    d = build("leg", [
        ("face", [(45, 25, 100, 100, SKIN)]),
        ("leg-l", [(30, 150, 130, 220, CLOTH)]),
        ("neck", [(40, 110, 120, 150, CLOTH)]),   # 3200px foreign
    ])
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"] == {"neck": {
        "px": 3200, "reasons": {"implausible-receiver-leg": 3200}}}
    assert neck_px(d) == 3200        # not emptied

    # Dwarfing mass to a plausible receiver: 20x20=400px kept
    # column, 100x50=5000px foreign hair mass touching front
    # hair -- withheld, not absorbed.
    d = build("dwarf", [
        ("face", [(45, 25, 100, 100, SKIN)]),
        ("front hair", [(118, 30, 140, 95, HAIR)]),
        ("neck", [(70, 100, 90, 120, SKIN),
                  (18, 30, 118, 80, HAIR)]),
    ])
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"] == {"neck": {
        "px": 5000, "reasons": {"mass-dwarfs-neck-column": 5000}}}
    assert neck_px(d) == 400 + 5000

    # No kept column, plausible receiver: still withheld --
    # the move would empty the neck section entirely.
    d = build("empty", [
        ("face", [(45, 25, 100, 100, SKIN)]),
        ("front hair", [(118, 30, 140, 95, HAIR)]),
        ("neck", [(100, 30, 118, 95, HAIR)]),     # 1170px foreign
    ])
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"] == {"neck": {
        "px": 1170,
        "reasons": {"would-empty-neck-no-kept-column": 1170}}}
    assert neck_px(d) == 1170


def test_apply_neck_clean_cuts_torso_garment_mass_to_own_piece(tmp_path):
    """Cycle 5354 (disposition design named by 5352's fresh
    split): the neck's whole foreign mass was jacket
    sleeves/torso below the chin bordering the fused leg-l
    (implausible receiver) and a topwear sliver -- withheld
    whole, it stayed labelled neck earning 11 flags.  A
    below-chin foreign mass with topwear-family border
    contact is now cut to its OWN topwear piece section
    (numbering continues, never merged into the existing
    topwear plate), the neck plate honestly empties, and
    the fused-arms defect is named on the record.  The
    leg-only and dwarfing-hair controls above still stay
    withheld in the neck."""
    from amvcharsplit.neckclean import apply_neck_clean

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(45, 25, 100, 100, SKIN)]),
        ("leg-l", [(30, 170, 130, 220, CLOTH)]),
        ("topwear", [(10, 105, 30, 170, (60, 160, 40, 255))]),
        ("topwear piece 01", [(140, 180, 150, 190, CLOTH)]),
        ("neck", [(30, 105, 130, 170, CLOTH)]),  # 6500px torso
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name.replace(' ', '_')}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"id": f"L{i:03d}", "name": name,
                       "file": fname, "z": 30 + 10 * i,
                       "parent": None, "pixels": 0,
                       "bbox": [0, 0, W, H]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [40, 20, 120, 100],
                   "composite_order": [n for n, _ in specs],
                   "layers": layers}, f)
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["moved_px"] == 0
    assert summary["withheld_px"] == 0
    assert summary["cut_px"] == 6500
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 02"]
    assert any("fused arms" in x for x in summary["defects"])
    man = json.load(open(os.path.join(d, "manifest.json")))
    by_name = {r["name"]: r for r in man["layers"]}
    piece = by_name["topwear piece 02"]
    assert piece["pixels"] == 6500
    assert piece["bbox"] == [30, 105, 130, 170]
    assert piece["split_from"] == "neck"
    assert "implausible-receiver-leg" in piece["neck_cut"]
    assert piece["parent"] == "topwear"
    assert "topwear piece 02" in man["composite_order"]
    # Neck honestly empty; existing topwear plate untouched.
    assert by_name["neck"]["pixels"] == 0
    assert summary["emptied"] == ["neck"]
    img = Image.open(os.path.join(
        d, by_name["topwear"]["file"])).convert("RGBA")
    assert sum(1 for a in img.getchannel("A").getdata()
               if a > 12) == 20 * 65
    img = Image.open(os.path.join(
        d, piece["file"])).convert("RGBA")
    assert sum(1 for a in img.getchannel("A").getdata()
               if a > 12) == 6500


def test_apply_neck_clean_cut_survives_hair_reclaim(tmp_path):
    """Cycle 5359: in the wired order hair reclaim runs
    before neck-clean, and on John's split the neck mass's
    only topwear-family border contact was the misnamed
    green lock itself (topwear 155px pre-reclaim, front
    hair piece 04 146px after) -- the 5354 torso-garment
    cut silently stopped firing and 5,140px of jacket
    stayed labelled neck.  Contact with a hair piece whose
    recorded hair_reclaim_donors include a garment donor
    counts as garment-territory contact, named as
    reclaimed; a piece reclaimed only from face does not.
    """
    from amvcharsplit.neckclean import apply_neck_clean

    def build(tag, donors):
        d = os.path.join(str(tmp_path), tag)
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(45, 25, 100, 100, SKIN)], {}),
            ("leg-l", [(30, 170, 130, 220, CLOTH)], {}),
            # the reclaimed lock where "topwear" used to be
            ("front hair piece 04",
             [(10, 105, 30, 170, (60, 160, 40, 255))],
             {"hair_reclaim_donors": donors}),
            ("neck", [(30, 105, 130, 170, CLOTH)], {}),
        ]
        layers = []
        for i, (name, blobs, extra) in enumerate(specs):
            fname = f"layers/L{i:03d}_{name.replace(' ', '_')}.png"
            _png(os.path.join(d, fname), blobs)
            rec = {"id": f"L{i:03d}", "name": name,
                   "file": fname, "z": 30 + 10 * i,
                   "parent": None, "pixels": 0,
                   "bbox": [0, 0, W, H]}
            rec.update(extra)
            layers.append(rec)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "face_box": [40, 20, 120, 100],
                       "composite_order": [n for n, _, _ in specs],
                       "layers": layers}, f)
        return d

    d = build("garment", {"face": 700, "neck": 500,
                          "topwear": 900})
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["cut_px"] == 6500
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01"]
    piece = summary["created"][0]
    assert "front hair piece 04 (reclaimed from topwear)" \
        in piece["neck_cut"]
    # never parented to the hair piece
    assert piece["parent"] == "neck"

    # Control: reclaimed from face only -- no garment
    # evidence, mass stays withheld in the neck.
    d = build("faceonly", {"face": 2100})
    summary = apply_neck_clean(d)
    assert summary["applied"] and summary["cut_px"] == 0
    assert summary["created"] == []
    assert summary["withheld_px"] == 6500
