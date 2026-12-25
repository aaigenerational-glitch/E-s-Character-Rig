"""Audit B7: foreign-cluster carve/re-home prototype.

Fixture replicates the stored patterns: a hair-coloured mass
CONNECTED to footwear (one component -- B1 debris analysis
cannot see it), a hair-coloured bridge splitting topwear
when carved, a dark outline on leg that must not be rehomed
as hair, and a shading band on arm with no receiver match.
Every donor px must be accounted for; receivers named; the
donor verdict must say clean-piece only when it is one.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.foreign import carve_foreign, format_report

W, H = 200, 320
SKIN = (240, 211, 195, 255)
HAIR = (120, 70, 50, 255)
CLOTH = (60, 80, 160, 255)
BOOT = (200, 200, 210, 255)
LINE = (25, 20, 20, 255)
SHADE = (150, 120, 90, 255)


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
        ("face", [(70, 20, 130, 80, SKIN)]),
        # Hair mass + a fall reaching both foreign clusters,
        # so the receiver genuinely touches what it receives.
        ("back hair", [(50, 10, 150, 60, HAIR),
                       (95, 60, 105, 260, HAIR)]),
        # Boot with a hair mass fused to its top edge: one
        # component, foreign cluster inside it.
        ("footwear-l", [(60, 260, 110, 310, BOOT),
                        (70, 240, 100, 260, HAIR)]),
        # Two cloth masses joined only by a hair bridge:
        # carving the bridge splits the donor.
        ("topwear", [(40, 100, 90, 160, CLOTH),
                     (110, 100, 160, 160, CLOTH),
                     (90, 120, 110, 140, HAIR)]),
        # Skin leg with a near-black outline: line art, never
        # carved as hair.
        ("leg-l", [(60, 170, 90, 250, SKIN),
                   (58, 170, 60, 250, LINE),
                   (90, 170, 92, 250, LINE)]),
        # Arm with a shading band far from skin, matching no
        # receiver: foreign-unresolved, kept visible.
        ("arm-l", [(20, 100, 40, 180, SKIN),
                   (20, 180, 40, 210, SHADE)]),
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


def _donor(report, name):
    for view in report["views"]:
        for row in view["donors"]:
            if row["name"] == name:
                return row
    raise AssertionError(f"donor {name} missing")


def test_foreign_carve(tmp_path):
    result = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "out")
    report = carve_foreign(result, out)
    assert not report["problems"], format_report(report)

    boot = _donor(report, "footwear-l")
    assert boot["components_before"] == 1
    assert boot["carved_px"] == 30 * 20
    assert boot["clusters"][0]["receiver"] == "back hair"
    assert boot["clusters"][0]["disposition"] == "carved-rehome"
    assert boot["verdict"] == "clean-piece"
    assert boot["largest_share_after"] == 1.0
    assert boot["accounting_ok"]

    top = _donor(report, "topwear")
    assert top["carved_px"] == 20 * 20
    assert top["verdict"] == "carve-splits-donor"
    assert top["components_after"] == 2
    assert top["accounting_ok"]

    leg = _donor(report, "leg-l")
    assert leg["carved_px"] == 0
    assert leg["line_art_px"] == 2 * 2 * 80
    assert leg["verdict"] == "no-foreign-cluster"
    assert leg["accounting_ok"]

    arm = _donor(report, "arm-l")
    assert arm["carved_px"] == 0
    assert arm["foreign_unresolved_px"] == 20 * 30
    assert arm["accounting_ok"]

    # Receiver additions + cleaned donor written; input intact.
    assert os.path.exists(os.path.join(
        out, "rehomed", "back_hair_additions.png"))
    assert os.path.exists(os.path.join(
        out, "cleaned", "footwear-l.png"))
    assert os.path.exists(os.path.join(out, "report.json"))
    with Image.open(os.path.join(
            result, "layers", "footwear-l.png")) as img:
        assert img.convert("RGBA").getpixel((80, 250)) == HAIR


def test_foreign_carve_missing_manifest(tmp_path):
    report = carve_foreign(str(tmp_path),
                           os.path.join(str(tmp_path), "out"))
    assert report["problems"]
    assert not report["views"]
    assert os.path.exists(os.path.join(str(tmp_path), "out",
                                       "report.json"))


def test_unusable_plates_and_shapes_are_named_not_carved(tmp_path):
    """Cycle 5202 (mirror of strand-sep 5201): wrong shapes
    and unusable plates are named problems, never carved;
    the healthy donor still carves and report.json always
    lands."""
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
        report = carve_foreign(d, out)
        assert os.path.exists(os.path.join(out, "report.json"))
        return d, out, report

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    _d, _o, healthy = case(lambda d, m: None)
    assert not healthy["problems"]
    assert _donor(healthy, "footwear-l")["carved_px"] == 30 * 20

    # Wrong shapes: named, healthy donor still carves.
    _d, _o, report = case(lambda d, m: m.update(layers="footwear-l"))
    assert report["views"] == []
    assert any("layers is not a list" in p
               for p in report["problems"])
    for mutate, needle in [
            (lambda d, m: m["layers"].append("footwear-l"),
             "is not an object"),
            (lambda d, m: m["layers"].append(
                {"name": 7, "file": "layers/x.png"}),
             "unusable name 7"),
            (lambda d, m: m["layers"].append(
                {"file": "layers/x.png"}),
             "unusable name None"),
            (lambda d, m: m["layers"].append(
                {"name": "neck", "file": 7}),
             "unusable file 7")]:
        _d, _o, report = case(mutate)
        assert any(needle in p for p in report["problems"]), needle
        assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # List manifest: named, nothing carved, report written.
    sub = os.path.join(root, "listman")
    os.makedirs(sub)
    d = _result(sub)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump([1, 2], f)
    out = os.path.join(sub, "proto")
    report = carve_foreign(d, out)
    assert report["views"] == []
    assert any("not a JSON object" in p for p in report["problems"])
    assert os.path.exists(os.path.join(out, "report.json"))

    def flat(path):
        Image.new("RGB", (W, H), (200, 200, 210)).save(path)

    # Alpha-less donor: not judged as a whole-canvas slab.
    def flat_donor(d, man):
        flat(layer_file(d, man, "footwear-l"))
    _d, _o, report = case(flat_donor)
    assert any("footwear-l:" in p and "no alpha" in p
               for p in report["problems"])
    assert all(row["name"] != "footwear-l"
               for v in report["views"] for row in v["donors"])

    # Alpha-less receiver: excluded, so the hair cluster has
    # no home and stays unresolved instead of carving to a slab.
    def flat_receiver(d, man):
        flat(layer_file(d, man, "back hair"))
    _d, _o, report = case(flat_receiver)
    assert any("back hair:" in p and "no alpha" in p
               for p in report["problems"])
    assert _donor(report, "footwear-l")["carved_px"] == 0

    # Thumbnail donor listed first must not set the view shape;
    # the healthy canvas-sized duplicate carves.
    def thumb_donor_first(d, man):
        Image.new("RGBA", (10, 10), BOOT).save(
            os.path.join(d, "layers", "thumb.png"))
        man["layers"].insert(
            0, {"name": "footwear-l", "file": "layers/thumb.png"})
    _d, _o, report = case(thumb_donor_first)
    assert any("footwear-l:" in p and "10x10" in p
               for p in report["problems"])
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # Thumbnail receiver: named, healthy donor still judged.
    def thumb_receiver(d, man):
        Image.new("RGBA", (10, 10), HAIR).save(
            layer_file(d, man, "back hair"))
    _d, _o, report = case(thumb_receiver)
    assert any("back hair:" in p and "10x10" in p
               for p in report["problems"])
    assert _donor(report, "footwear-l")["carved_px"] == 0

    # No canvas record: named, modal plate size judges.
    _d, _o, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # Duplicate name: first usable plate carved once (receiver
    # not double-counted); flat first + healthy duplicate
    # carves the duplicate.
    def dup(d, man):
        man["layers"].append(
            {"name": "footwear-l",
             "file": next(l["file"] for l in man["layers"]
                          if l["name"] == "footwear-l")})
    _d, _o, report = case(dup)
    assert any("duplicate layer name" in p
               for p in report["problems"])
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20
    receivers = [r for v in report["views"] for r in v["receivers"]]
    assert receivers == [{"receiver": "back hair",
                          "px": 30 * 20 + 20 * 20,
                          "donors": {"footwear-l": 30 * 20,
                                     "topwear": 20 * 20}}]

    def dup_flat_first(d, man):
        src = layer_file(d, man, "footwear-l")
        with open(src, "rb") as f:
            blob = f.read()
        with open(os.path.join(d, "layers", "dup.png"), "wb") as f:
            f.write(blob)
        flat(src)
        man["layers"].append(
            {"name": "footwear-l", "file": "layers/dup.png"})
    _d, _o, report = case(dup_flat_first)
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # Two donors sharing a basename keep both cleaned copies.
    def dup_basename(d, man):
        for sub_dir, colour in (("a", BOOT), ("b", CLOTH)):
            os.makedirs(os.path.join(d, "layers", sub_dir))
            _png(os.path.join(d, "layers", sub_dir, "x.png"),
                 [(10, 10, 50, 50, colour)])
        man["layers"] += [
            {"name": "leg-r", "file": "layers/a/x.png"},
            {"name": "arm-r", "file": "layers/b/x.png"}]
    _d, out, report = case(dup_basename)
    assert _donor(report, "leg-r")["cleaned_file"] == "x.png"
    assert _donor(report, "arm-r")["cleaned_file"] == "x_2.png"
    assert os.path.exists(os.path.join(out, "cleaned", "x.png"))
    assert os.path.exists(os.path.join(out, "cleaned", "x_2.png"))

    # Directory where the plate should be: named once.
    def dir_donor(d, man):
        path = layer_file(d, man, "footwear-l")
        os.remove(path)
        os.makedirs(path)
    _d, _o, report = case(dir_donor)
    named = [p for p in report["problems"]
             if p.startswith("footwear-l:")]
    assert len(named) == 1 and "not a" in named[0]

    # CLI: problems rc 1 even when a donor carved, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb_receiver)
    assert partsplit.main(["foreign-carve", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    good, _o, _r = case(lambda d, m: None)
    assert partsplit.main(["foreign-carve", good, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["foreign-carve", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_hands_collar_bodice_belt_headwear_are_donors(tmp_path):
    """Cycle 5224: collar/bodice are topwear pieces, hands is
    skin like arm, belt/headwear are worn accessories -- a hair
    mass fused to any of them is the same connected foreign
    cluster B7 exists to carve, but none were in DONOR_BASES,
    so they were silently never judged (49 bodice + 39 collar
    + 30 headwear + 4 belt layers in stored manifests)."""
    from amvcharsplit.foreign import DONOR_BASES
    from amvcharsplit.taxonomy import CLASSES
    # Registry walk: every emitted body skin/garment/worn-
    # accessory class is a donor except face/neck (own
    # prototypes), ear and glasses (face strokes).
    expected = {base for base, (_fam, kind, status)
                in CLASSES.items()
                if status == "emitted"
                and kind in ("skin", "garment", "accessory")} \
        - {"face", "neck", "ear", "glasses"}
    assert set(DONOR_BASES) == expected, (
        set(DONOR_BASES) ^ expected)

    root = str(tmp_path)
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    green = (30, 160, 60, 255)
    specs = [
        ("back hair", [(50, 10, 150, 60, HAIR),
                       (95, 60, 105, 320, HAIR)]),
        # Each new donor: own-colour mass with a hair blob
        # fused to its top edge (one component), touching the
        # hair fall so the receiver genuinely reaches it.
        ("hands", [(70, 80, 120, 120, SKIN),
                   (90, 60, 110, 80, HAIR)]),
        ("collar", [(70, 140, 120, 180, CLOTH),
                    (90, 120, 110, 140, HAIR)]),
        ("bodice", [(70, 200, 120, 240, CLOTH),
                    (90, 180, 110, 200, HAIR)]),
        ("belt", [(70, 260, 120, 285, BOOT),
                  (90, 240, 110, 260, HAIR)]),
        ("headwear", [(130, 80, 180, 120, green),
                      (130, 60, 150, 80, HAIR)]),
    ]
    layers = []
    for name, blobs in specs:
        fname = f"layers/{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    report = carve_foreign(d, os.path.join(root, "out"))
    assert not report["problems"], format_report(report)
    for name in ("hands", "collar", "bodice", "belt",
                 "headwear"):
        row = _donor(report, name)
        assert row["components_before"] == 1, name
        assert row["carved_px"] == 20 * 20, name
        assert row["clusters"][0]["receiver"] == "back hair", name
        assert row["verdict"] == "clean-piece", name
        assert row["accounting_ok"], name


def test_unknown_combined_layers_are_named_no_invented_view(tmp_path):
    """Cycle 5269 (mirror of eye-stack 5268): an unknown
    layer (user-combined "front hair combined", bare "hair",
    an unknown _inpainted twin) went unnamed and, parsing
    viewless with no family, invented an empty single view
    beside the sheet's real views -- both stored sheet
    combine proofs carry that spurious view with problems
    []; the unknown twin was silently counted as a routine
    excluded twin, and a combined-only manifest read
    problems [] beside an empty view.  Unknowns are now
    named problems, join no view and are never donor or
    receiver; an unusable unknown plate is named only for
    its plate and a duplicate keeps its duplicate naming."""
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

    # Sheet-style front view: hair mass fused to footwear
    # carves to the real front back hair, unchanged, while
    # the combined/bare/twin layers are named and invent
    # no view beside "front".
    specs = [
        ("front back hair", [(50, 10, 150, 60, HAIR),
                             (95, 60, 105, 260, HAIR)]),
        ("front footwear-l", [(60, 260, 110, 310, BOOT),
                              (70, 240, 100, 260, HAIR)]),
        ("front hair combined", [(30, 0, 170, 40, HAIR)]),
        ("hair", [(0, 140, 200, 160, HAIR)]),
        ("hair combined_inpainted", [(50, 40, 150, 65, HAIR)]),
        ("hair", [(0, 130, 200, 140, HAIR)]),  # duplicate
    ]
    d = build("sheet", specs)
    report = carve_foreign(d, os.path.join(root, "sheet", "proto"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "hair", "hair combined_inpainted"]
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    # The unknown twin is named, not counted as a routine
    # excluded completion; no invented single view.
    assert report["excluded"]["inpainted"] == 0
    assert [v["view"] for v in report["views"]] == ["front"]
    boot = _donor(report, "front footwear-l")
    assert boot["carved_px"] == 30 * 20
    assert boot["clusters"][0]["receiver"] == "front back hair"
    assert boot["verdict"] == "clean-piece"
    assert boot["accounting_ok"]

    # Combined-only: omission named beside the unknown, no
    # empty view reading as a clean pass.
    d = build("only", [("topwear combined",
                        [(40, 100, 160, 160, CLOTH)])])
    report = carve_foreign(d, os.path.join(root, "only", "proto"))
    assert report["views"] == []
    assert any(p.startswith("topwear combined: unknown")
               for p in report["problems"])
    assert any("no judgeable layers" in p
               for p in report["problems"])

    # Flat (alpha-less) unknown plate: named for its plate
    # only, not twice; healthy donor still carves.
    d = build("flat", specs[:2] + [specs[2]])
    with open(os.path.join(d, "manifest.json")) as f:
        combined_file = json.load(f)["layers"][-1]["file"]
    Image.new("RGB", (W, H), HAIR[:3]).save(
        os.path.join(d, combined_file))
    report = carve_foreign(d, os.path.join(root, "flat", "proto"))
    named = [p for p in report["problems"]
             if p.startswith("front hair combined")]
    assert len(named) == 1 and "no alpha channel" in named[0]
    assert [v["view"] for v in report["views"]] == ["front"]
    assert _donor(report, "front footwear-l")["carved_px"] == 30 * 20


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5288 (mirror of gate 10 / neck-clean 5287): a
    join under a known name judged clean in every role --
    "footwear-l" combined_from footwear-l+leg-l carved as a
    clean donor and a kind-combined "back hair" received
    1,000px, all problems [].  Joined layers are now named
    and excluded from every role (donor, receiver, view);
    a single-constituent rename, duplicate constituents and
    a non-list combined_from stay clean; an unknown joined
    layer carries both reasons and a joined _inpainted twin
    is named, not counted as a routine exclusion; a
    joined-only donor names the omission; an unusable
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
    healthy = carve_foreign(d, out)
    assert healthy["problems"] == []
    assert _donor(healthy, "footwear-l")["carved_px"] == 30 * 20

    # Joined donor: named, not carved; healthy topwear
    # still carves to the real receiver.
    d, out = build({"footwear-l": {
        "combined_from": ["footwear-l", "leg-l"]}})
    report = carve_foreign(d, out)
    assert [p.split(":")[0] for p in combined(report)] == [
        "footwear-l"]
    assert all(row["name"] != "footwear-l"
               for v in report["views"] for row in v["donors"])
    assert _donor(report, "topwear")["carved_px"] == 20 * 20

    # Kind-combined receiver: named, receives nothing, the
    # hair cluster stays unresolved instead of rehoming
    # into a joined piece.
    d, out = build({"back hair": {"kind": "combined"}})
    report = carve_foreign(d, out)
    assert [p.split(":")[0] for p in combined(report)] == [
        "back hair"]
    assert _donor(report, "footwear-l")["carved_px"] == 0
    assert [r for v in report["views"]
            for r in v["receivers"]] == []

    # Joined back-view donor invents no back view.
    d, out = build(appends=[
        ("back topwear", [(40, 100, 160, 160, CLOTH)],
         {"combined_from": ["topwear", "bottomwear"]})])
    report = carve_foreign(d, out)
    assert [p.split(":")[0] for p in combined(report)] == [
        "back topwear"]
    assert [v["view"] for v in report["views"]] == [None]
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named, not a routine exclusion.
    d, out = build(appends=[
        ("front hair combined", [(30, 0, 170, 40, HAIR)],
         {"combined_from": ["front hair", "back hair"]}),
        ("footwear-l_inpainted", [(60, 260, 110, 310, BOOT)],
         {"combined_from": ["footwear-l", "leg-l"]}),
    ])
    report = carve_foreign(d, out)
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "footwear-l_inpainted", "front hair combined"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert report["excluded"]["inpainted"] == 0
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, donor still carves.
    d, out = build({
        "footwear-l": {"combined_from": ["footwear-l"],
                       "kind": "combined"},
        "topwear": {"combined_from": ["topwear", "topwear"]},
        "leg-l": {"combined_from": "leg-l"},
    })
    report = carve_foreign(d, out)
    assert report["problems"] == [], format_report(report)
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20

    # Joined-only donor: omission named beside the join, no
    # view reading as a clean pass.
    sub = os.path.join(root, "only")
    d = os.path.join(sub, "result")
    os.makedirs(os.path.join(d, "layers"))
    _png(os.path.join(d, "layers", "0.png"),
         [(40, 100, 160, 160, CLOTH)])
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": [{"name": "topwear",
                               "file": "layers/0.png",
                               "kind": "combined"}]}, f)
    report = carve_foreign(d, os.path.join(sub, "proto"))
    assert report["views"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    assert any("no judgeable layers" in p
               for p in report["problems"])

    # Unusable joined plate: named for its plate only.
    d, out = build({"back hair": {"kind": "combined"}})
    Image.new("RGB", (W, H), HAIR[:3]).save(
        os.path.join(d, "layers", "back hair.png"))
    report = carve_foreign(d, out)
    named = [p for p in report["problems"]
             if p.startswith("back hair")]
    assert len(named) == 1 and "no alpha channel" in named[0]
    assert combined(report) == []

    # Skipped duplicate join: named only as a duplicate,
    # the clean first plate still carves.
    d, out = build(appends=[
        ("footwear-l", [(60, 260, 110, 310, BOOT)],
         {"combined_from": ["footwear-l", "leg-l"]})])
    report = carve_foreign(d, out)
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert _donor(report, "footwear-l")["carved_px"] == 30 * 20


def test_apply_foreign_carve_clean_piece_only(tmp_path):
    """Queue item 2 second wiring step (cycle 5303): applying
    the judge moves the hair mass fused to footwear-l into
    back hair (clean-piece donor), withholds the topwear
    bridge carve whole (it would split the donor -- its px
    stay in topwear and never reach back hair through the
    aggregated additions), and a judge refusal (unknown
    joined layer) applies nothing."""
    import inspect

    from amvcharsplit.foreign import apply_foreign_carve
    from amvcharsplit.split import split_image, split_sheet

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    d = _result(str(tmp_path))
    before = {n: claimed(d, n)[0] for n in
              ("footwear-l", "topwear", "back hair", "arm-l")}
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["carved_px"] == 30 * 20
    assert summary["withheld"] == {
        "topwear": {"px": 20 * 20,
                    "verdict": "carve-splits-donor",
                    "reason": "carve-splits-donor"}}
    assert summary["dropped_speck_px"] == 0
    assert summary["withheld_px"] == 20 * 20
    assert summary["unresolved_px"] == 20 * 30
    assert summary["receivers"]["back hair"]["donors"] == {
        "footwear-l": 30 * 20}
    # Back hair already claims a 5x20 strip of the boot's
    # hair mass (its fall), so 500px are added, 100 overlap.
    assert summary["added_px"] == 500
    assert summary["overlap_skipped_px"] == 100
    assert claimed(d, "footwear-l")[0] == before["footwear-l"] - 600
    assert claimed(d, "topwear")[0] == before["topwear"]
    hair_px, hair_img = claimed(d, "back hair")
    assert hair_px == before["back hair"] + 500
    assert hair_img.getpixel((80, 250)) == HAIR
    # The withheld bridge territory gained nothing.
    assert hair_img.getpixel((95, 130))[3] == 255  # own fall
    assert hair_img.getpixel((92, 130))[3] == 0
    assert claimed(d, "arm-l")[0] == before["arm-l"]
    # Manifest describes the shipped files after the carve.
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
         [(0, 290, 20, 310, HAIR)])
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    boot_before = claimed(d2, "footwear-l")[0]
    summary = apply_foreign_carve(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    assert claimed(d2, "footwear-l")[0] == boot_before

    # Behind a flag, default off; sheet splits accept it
    # (preflight passes, missing input is then the error)
    # and aggregate the per-view record.
    assert inspect.signature(
        split_image).parameters["clean_foreign"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_foreign=True)
    except ValueError as e:
        raise AssertionError(f"clean_foreign refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_foreign"' in src
    assert 'manifest["foreign_carve"]' in src


def test_apply_foreign_carve_receiver_gap_and_specks(tmp_path):
    """Cycle 5303 stored-measurement guards: a clean-piece
    carve whose cluster does not touch its receiver is
    withheld whole (footwear sole highlight colour-matching
    back hair must not land detached at foot level), and
    speck components the carve itself creates in the donor
    drop with it while pre-existing specks stay."""
    from amvcharsplit.foreign import apply_foreign_carve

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
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12)

    # Hair mass fused to footwear, back hair far above: the
    # judge carves it (gap within its 40px search) and the
    # donor remainder is a clean piece, but applying would
    # land it detached in back hair, so it is withheld.
    d = build(os.path.join(str(tmp_path), "gap"), [
        ("back hair", [(50, 10, 150, 60, HAIR),
                       (95, 60, 105, 220, HAIR)]),
        ("footwear-l", [(60, 260, 110, 310, BOOT),
                        (70, 240, 100, 260, HAIR)]),
    ])
    before = claimed(d, "footwear-l")
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["carved_px"] == 0
    assert summary["withheld"]["footwear-l"]["reason"] == \
        "receiver-gap"
    assert summary["withheld"]["footwear-l"]["verdict"] == \
        "clean-piece"
    assert claimed(d, "footwear-l") == before
    assert claimed(d, "back hair") == 100 * 50 + 10 * 160

    # Hair mass fused to arm-l enclosing two skin specks,
    # back hair fall touching the mass: carve applies, the
    # enclosed specks drop, a pre-existing detached speck
    # elsewhere in arm-l stays.
    d = build(os.path.join(str(tmp_path), "speck"), [
        ("back hair", [(50, 10, 150, 60, HAIR),
                       (95, 60, 105, 200, HAIR)]),
        ("arm-l", [(60, 200, 110, 300, SKIN),
                   (60, 180, 110, 200, HAIR),
                   (70, 185, 72, 187, SKIN),
                   (80, 190, 82, 192, SKIN),
                   (20, 300, 22, 302, SKIN)]),
    ])
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["carved_px"] == 50 * 20 - 8
    assert summary["dropped_speck_components"] == 2
    assert summary["dropped_speck_px"] == 8
    # Arm keeps its skin mass plus the pre-existing speck.
    assert claimed(d, "arm-l") == 50 * 100 + 4


def test_skin_below_chin_never_rehomes_to_face(tmp_path):
    """Cycle 5360: skin entirely below the face plate's bottom
    (chin line) fused in a garment/leg donor is neck/arm/hand
    skin, not face -- the judge named face receiver for 601px
    in leg-l on John's chained output. It stays unresolved in
    its donor, named; skin overlapping the face's vertical
    span still rehomes to face (control)."""
    def build(root, skin_blob):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("topwear", [(40, 100, 160, 200, CLOTH), skin_blob]),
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

    # Skin mass fused into topwear, entirely below chin (80).
    d = build(os.path.join(str(tmp_path), "below"),
              (80, 120, 120, 160, SKIN))
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "below_out"))
    top = _donor(report, "topwear")
    assert top["carved_px"] == 0
    assert top["accounting_ok"]
    cluster = top["clusters"][0]
    assert cluster["px"] == 40 * 40
    assert cluster["receiver"] is None
    assert cluster["disposition"] == \
        "unresolved-skin-below-chin"
    assert cluster["receiver_excluded_below_chin"] == "face"

    # Control: skin at face height fused into a cloth donor
    # beside the face still rehomes to face.
    d = build(os.path.join(str(tmp_path), "level"),
              (130, 30, 160, 70, SKIN))
    # Move the cloth donor up to face height for the control.
    _png(os.path.join(d, "layers", "topwear.png"),
         [(130, 20, 190, 80, CLOTH), (130, 30, 160, 70, SKIN)])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "level_out"))
    top = _donor(report, "topwear")
    assert top["clusters"][0]["receiver"] == "face"
    assert top["clusters"][0]["disposition"] == "carved-rehome"


def test_skin_anchor_prototype_for_garment_fused_leg(tmp_path):
    """Cycle 5361: leg-l on John's chained output is torso +
    skirt + one leg, so the navy garment median made the
    correct lower-leg skin read foreign-unresolved and the
    garment read own.  A skin-kind donor far from the face
    skin anchor with a substantial anchor-matching share
    takes the anchor as its own colour; the garment cluster
    is then foreign and rehomes to the touching topwear.
    Control: a tights leg (skin sliver under the share line)
    keeps its median prototype."""
    def build(root, leg_blobs):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            # Garment receiver touching the fused mass.
            ("topwear", [(20, 90, 180, 140, CLOTH)]),
            ("leg-l", leg_blobs),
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

    # Fused skirt/torso mass over a skin lower leg (skin
    # 40x80 of 40x190 claimed = 42% anchor share).
    d = build(os.path.join(str(tmp_path), "fused"),
              [(80, 110, 120, 220, CLOTH),
               (80, 220, 120, 300, SKIN)])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "fused_out"))
    leg = _donor(report, "leg-l")
    assert leg["donor_prototype"] == "skin-anchor"
    assert leg["skin_anchor_px"] == 40 * 80
    assert leg["accounting_ok"]
    # Skin is own now; the garment mass is the foreign
    # cluster and rehomes to the touching topwear.
    assert leg["foreign_unresolved_px"] == 0
    assert leg["carved_px"] == 40 * 110
    cluster = leg["clusters"][0]
    assert cluster["receiver"] == "topwear"
    assert cluster["disposition"] == "carved-rehome"
    assert leg["verdict"] == "clean-piece"

    # Control: tights leg, skin thigh sliver 40x10 of
    # 40x190 claimed = 5% -- median prototype stands, the
    # garment is own and nothing carves to topwear.
    d = build(os.path.join(str(tmp_path), "tights"),
              [(80, 110, 120, 120, SKIN),
               (80, 120, 120, 300, CLOTH)])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "tights_out"))
    leg = _donor(report, "leg-l")
    assert leg["donor_prototype"] == "median"
    assert leg["carved_px"] == 0
    assert leg["accounting_ok"]


def test_skin_anchor_garment_mass_cut_to_own_piece(tmp_path):
    """Cycle 5362: the garment mass in a skin-anchor leg
    colour-matched the much smaller footwear (navy sock) and
    was withheld receiver-too-small inside the leg (John's
    leg-l 10,649px / leg-r 4,713px).  It is now cut to its
    own garment piece -- topwear when it starts in the torso
    zone, bottomwear when it starts below -- never footwear,
    never merged into the existing garment plate.  Controls:
    a tights leg (median prototype) cuts nothing, and a
    hair-colour mass naming a small hair receiver stays
    unresolved."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)

    def build(root, specs):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), man

    # Torso-zone garment (bbox top 105 < chin 80 + 30):
    # topwear piece, leg remainder is the skin leg alone.
    d = build(os.path.join(str(tmp_path), "torso"), [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 100, 180, 110, green)]),
        ("footwear-l", [(80, 250, 110, 270, CLOTH)]),
        ("leg-l", [(80, 105, 120, 220, CLOTH),
                   (80, 220, 120, 300, SKIN)]),
    ])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "torso_out"))
    leg = _donor(report, "leg-l")
    assert leg["donor_prototype"] == "skin-anchor"
    cluster = leg["clusters"][0]
    assert cluster["disposition"] == "cut-own-piece"
    assert cluster["cut_base"] == "topwear"
    assert cluster["receiver"] == "footwear-l"
    assert leg["cut_px"] == 40 * 115
    assert leg["verdict"] == "clean-piece"
    assert leg["accounting_ok"]
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01"]
    assert summary["cut_px"] == 40 * 115
    assert claimed(d, "topwear piece 01")[0] == 40 * 115
    assert claimed(d, "leg-l")[0] == 40 * 80
    assert claimed(d, "footwear-l")[0] == 30 * 20
    assert claimed(d, "topwear")[0] == 160 * 10
    _px, man = claimed(d, "leg-l")
    assert "topwear piece 01" in man["composite_order"]
    rec = next(r for r in man["layers"]
               if r["name"] == "topwear piece 01")
    assert rec["parent"] == "topwear"
    assert "fused garment sections" in rec["foreign_cut"]

    # Below-torso garment (bbox top 160): bottomwear piece.
    d = build(os.path.join(str(tmp_path), "skirt"), [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 150, 180, 160, green)]),
        ("footwear-l", [(80, 285, 110, 305, CLOTH)]),
        ("leg-l", [(80, 160, 120, 260, CLOTH),
                   (80, 260, 120, 310, SKIN)]),
    ])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "skirt_out"))
    cluster = _donor(report, "leg-l")["clusters"][0]
    assert cluster["disposition"] == "cut-own-piece"
    assert cluster["cut_base"] == "bottomwear"
    summary = apply_foreign_carve(d)
    assert [r["name"] for r in summary["created"]] == [
        "bottomwear piece 01"]
    assert claimed(d, "leg-l")[0] == 40 * 50

    # Control: tights leg keeps its median prototype; the
    # garment is own and nothing is cut.
    d = build(os.path.join(str(tmp_path), "tights"), [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 100, 180, 110, green)]),
        ("footwear-l", [(80, 250, 110, 270, CLOTH)]),
        ("leg-l", [(80, 105, 120, 115, SKIN),
                   (80, 115, 120, 300, CLOTH)]),
    ])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "tights_out"))
    leg = _donor(report, "leg-l")
    assert leg["donor_prototype"] == "median"
    assert leg["cut_px"] == 0
    assert apply_foreign_carve(d)["created"] == []

    # Control: hair-colour mass in a skin-anchor arm naming
    # a small hair receiver is not garment colour; it stays
    # unresolved-receiver-too-small, never a garment piece.
    d = build(os.path.join(str(tmp_path), "hairmass"), [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 100, 180, 110, green)]),
        ("back hair", [(130, 105, 160, 135, HAIR)]),
        ("arm-l", [(80, 105, 120, 230, HAIR),
                   (80, 230, 120, 320, SKIN)]),
    ])
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "hairmass_out"))
    arm = _donor(report, "arm-l")
    assert arm["donor_prototype"] == "skin-anchor"
    assert arm["cut_px"] == 0
    assert arm["clusters"][0]["disposition"] == \
        "unresolved-receiver-too-small"
    assert arm["clusters"][0]["receiver"] == "back hair"


def test_garment_cut_applies_despite_split_skin_remainder(tmp_path):
    """Cycle 5362 stored measurement: cutting the garment
    out of John's leg-l/leg-r verdicts carve-splits-donor
    (hands + lower-leg skin masses the fusion hid).  The cut
    still applies -- withholding perpetuates the fused leg --
    with the fragmented remainder named as a defect."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 100, 180, 110, green)]),
        ("footwear-l", [(80, 250, 110, 270, CLOTH)]),
        # Skin above and below the garment, connected only
        # through it: the cut splits the remainder.
        ("leg-l", [(80, 85, 120, 105, SKIN),
                   (80, 105, 120, 220, CLOTH),
                   (80, 220, 120, 300, SKIN)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "z": 10 * (i + 1),
                       "pivot": [100.0, 160.0]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)
    report = carve_foreign(d, os.path.join(str(tmp_path), "out"))
    leg = _donor(report, "leg-l")
    assert leg["verdict"] == "carve-splits-donor"
    assert leg["cut_px"] == 40 * 115
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01"]
    assert any("remainder after garment cut" in x
               for x in summary["defects"])


def test_garment_cut_bridge_splits_sock_to_hosiery(tmp_path):
    """Cycle 5363: cycle 5362's cut pieces still fused skirt
    and sock -- John's topwear piece 02 (10,649px) is jacket +
    skirt + sock joined only by a 64-row, <=6px-wide outline
    bridge over the visible skin leg (207px), bottomwear
    piece 01 the same at 51 rows / 168px.  A leg donor's cut
    cluster with that bridge anatomy now cuts as two
    sections: upper garment piece + hosiery-l sock, bridge
    strokes kept in the leg donor.  Control: the same thin
    bridge with NO donor skin in its rows (a long dress's
    waist) stays one cut piece."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)

    def build(root, leg_blobs, footwear):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("topwear", [(20, 95, 180, 105, green)]),
            ("footwear-l", [footwear]),
            ("leg-l", leg_blobs),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec, man

    # Skirt (40x75) + 4px outline bridge (50 rows) over skin
    # leg + sock (30x60), all one garment-colour cluster.
    d = build(os.path.join(str(tmp_path), "bridge"), [
        (80, 105, 120, 180, CLOTH),
        (83, 180, 85, 230, CLOTH), (115, 180, 117, 230, CLOTH),
        (85, 180, 115, 230, SKIN),
        (85, 230, 115, 290, CLOTH),
    ], (80, 295, 110, 310, CLOTH))
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "bridge_out"))
    leg = _donor(report, "leg-l")
    assert leg["donor_prototype"] == "skin-anchor"
    cluster = leg["clusters"][0]
    assert cluster["disposition"] == "cut-own-piece"
    assert [(p["base"], p["px"]) for p in cluster["cut_parts"]] == [
        ("topwear", 40 * 75), ("hosiery", 30 * 60)]
    assert cluster["cut_bridge_px"] == 4 * 50
    assert cluster["cut_bridge_rows"] == [180, 230]
    assert cluster["cut_bridge_skin_px"] == 30 * 50
    assert leg["cut_px"] == 40 * 75 + 30 * 60
    assert leg["accounting_ok"]
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01", "hosiery-l"]
    assert summary["cut_px"] == 40 * 75 + 30 * 60
    assert claimed(d, "topwear piece 01")[0] == 40 * 75
    _px, hos, man = claimed(d, "hosiery-l")
    assert _px == 30 * 60
    assert hos["parent"] == "leg-l"
    assert hos["taxonomy"] == {"class": "hosiery",
                               "family": "hosiery",
                               "kind": "garment",
                               "status": "emitted",
                               "known": True}
    assert "bridge split" in hos["foreign_cut"]
    # Bridge strokes + skin stay in the leg donor.
    assert claimed(d, "leg-l")[0] == 30 * 50 + 4 * 50
    assert "hosiery-l" in man["composite_order"]

    # Control: same bridge, no skin in its rows (dress waist;
    # skin only below the sock for the anchor share) -- one
    # cut piece, no hosiery invented.
    d = build(os.path.join(str(tmp_path), "dress"), [
        (80, 105, 120, 180, CLOTH),
        (83, 180, 85, 230, CLOTH), (115, 180, 117, 230, CLOTH),
        (85, 230, 115, 290, CLOTH),
        (85, 290, 115, 320, SKIN),
    ], (20, 295, 50, 310, CLOTH))
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "dress_out"))
    leg = _donor(report, "leg-l")
    cluster = leg["clusters"][0]
    assert cluster["disposition"] == "cut-own-piece"
    assert [(p["base"], p["px"]) for p in cluster["cut_parts"]] == [
        ("topwear", 40 * 75 + 4 * 50 + 30 * 60)]
    assert "cut_bridge_px" not in cluster
    summary = apply_foreign_carve(d)
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01"]


def test_garment_cut_hem_seam_splits_jacket_from_skirt(tmp_path):
    """Cycle 5364: after the bridge split John's topwear
    piece 02 was still jacket + skirt fused (8,862px, rows
    146-322), joined at the jacket hem where row width
    pinches 72 -> 36/38 -> 62 (rows 250-251) between masses
    of 4,461 / 4,401px.  A topwear cut mass with that hem
    pinch below the torso zone now cuts as topwear above
    the pinch + its own bottomwear piece from the pinch
    rows down.  Controls: a monotonic A-line mass (no
    pinch) and a pinch with only a fringe below stay one
    piece -- no seam is invented."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)

    def build(root, leg_blobs, footwear):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("topwear", [(20, 95, 180, 105, green)]),
            ("footwear-l", [footwear]),
            ("leg-l", leg_blobs),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec, man

    # Jacket 40x80 + hem pinch 16x2 + skirt 50x80, skin leg
    # below for the anchor share.
    d = build(os.path.join(str(tmp_path), "seam"), [
        (80, 105, 120, 185, CLOTH),
        (92, 185, 108, 187, CLOTH),
        (75, 187, 125, 267, CLOTH),
        (85, 267, 115, 317, SKIN),
    ], (20, 295, 50, 310, CLOTH))
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "seam_out"))
    leg = _donor(report, "leg-l")
    assert leg["donor_prototype"] == "skin-anchor"
    cluster = leg["clusters"][0]
    assert cluster["disposition"] == "cut-own-piece"
    assert [(p["base"], p["px"]) for p in cluster["cut_parts"]] == [
        ("topwear", 40 * 80), ("bottomwear", 16 * 2 + 50 * 80)]
    assert cluster["cut_seam_rows"] == [185, 187]
    assert cluster["cut_seam_pinch_width"] == 16
    assert cluster["cut_seam_ref_width"] == 40
    assert leg["accounting_ok"]
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01", "bottomwear piece 01"]
    assert claimed(d, "topwear piece 01")[0] == 40 * 80
    px, skirt, man = claimed(d, "bottomwear piece 01")
    assert px == 16 * 2 + 50 * 80
    assert "hem-seam split" in skirt["foreign_cut"]
    assert "bottomwear piece 01" in man["composite_order"]
    assert claimed(d, "leg-l")[0] == 30 * 50

    # Control: monotonic A-line (jacket widening straight
    # into skirt, no pinch) stays one topwear piece.
    d = build(os.path.join(str(tmp_path), "aline"), [
        (80, 105, 120, 185, CLOTH),
        (75, 185, 125, 267, CLOTH),
        (85, 267, 115, 317, SKIN),
    ], (20, 295, 50, 310, CLOTH))
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "aline_out"))
    cluster = _donor(report, "leg-l")["clusters"][0]
    assert [(p["base"], p["px"]) for p in cluster["cut_parts"]] == [
        ("topwear", 40 * 80 + 50 * 82)]
    assert "cut_seam_rows" not in cluster

    # Control: pinch with only a fringe below (hem trim,
    # not a skirt mass) stays one piece.
    d = build(os.path.join(str(tmp_path), "fringe"), [
        (80, 105, 120, 185, CLOTH),
        (92, 185, 108, 187, CLOTH),
        (75, 187, 125, 197, CLOTH),
        (95, 197, 105, 317, SKIN),
    ], (20, 200, 50, 215, CLOTH))
    report = carve_foreign(
        d, os.path.join(str(tmp_path), "fringe_out"))
    cluster = _donor(report, "leg-l")["clusters"][0]
    assert [(p["base"], p["px"]) for p in cluster["cut_parts"]] == [
        ("topwear", 40 * 80 + 16 * 2 + 50 * 10)]
    assert "cut_seam_rows" not in cluster


def test_garment_cut_halves_from_two_donors_reunify(tmp_path):
    """Cycle 5365: John's skirt was cut as bottomwear
    piece 01 (4,401px from leg-l) + piece 02 (3,722px from
    leg-r) -- halves of one garment touching along 100px,
    zero overlap, same median colour, emitted as two piece
    sections.  Same-base garment cut parts from different
    donors that touch, do not overlap, share a median
    colour and overlap in y now reunify into ONE piece
    section.  Control: the same halves with a gap between
    them stay two pieces -- no garment is invented across
    empty canvas."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)

    def build(root, right_x0):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("topwear", [(20, 150, 180, 160, green)]),
            ("footwear-l", [(60, 285, 90, 305, CLOTH)]),
            ("footwear-r", [(110, 285, 140, 305, CLOTH)]),
            # Left skirt half fused in leg-l, skin below.
            ("leg-l", [(60, 160, 100, 260, CLOTH),
                       (70, 260, 90, 310, SKIN)]),
            # Right skirt half fused in leg-r, skin below.
            ("leg-r", [(right_x0, 160, right_x0 + 40, 260,
                        CLOTH),
                       (115, 260, 135, 310, SKIN)]),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec, man

    # Halves touching at x=100: one bottomwear section.
    d = build(os.path.join(str(tmp_path), "touching"), 100)
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["created"]] == [
        "bottomwear piece 01"]
    assert summary["cut_px"] == 80 * 100
    assert summary["reunified"] == [{
        "name": "bottomwear piece 01", "base": "bottomwear",
        "donors": ["leg-l", "leg-r"], "px": 80 * 100,
        "touch_px": 100, "colour_dist": 0.0}]
    px, skirt, man = claimed(d, "bottomwear piece 01")
    assert px == 80 * 100
    assert skirt["bbox"] == [60, 160, 140, 260]
    assert skirt["split_from_all"] == ["leg-l", "leg-r"]
    assert "reunified (cycle 5365)" in skirt["foreign_cut"]
    assert any("reunified 2 same-garment halves" in x
               for x in summary["defects"])
    assert claimed(d, "leg-l")[0] == 20 * 50
    assert claimed(d, "leg-r")[0] == 20 * 50
    assert man["composite_order"].count(
        "bottomwear piece 01") == 1

    # Control: 10px gap between halves -- two pieces.
    d = build(os.path.join(str(tmp_path), "gapped"), 110)
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["created"]] == [
        "bottomwear piece 01", "bottomwear piece 02"]
    assert summary["reunified"] == []
    assert claimed(d, "bottomwear piece 01")[0] == 40 * 100
    assert claimed(d, "bottomwear piece 02")[0] == 40 * 100


def test_garment_cut_reunifies_into_existing_piece(tmp_path):
    """Cycle 5366: John's jacket was split across STAGES --
    topwear piece 01 (5,201px sleeves/shoulders, cut from
    neck by neck-clean) and piece 02 (4,461px torso, cut
    from leg-l by foreign-carve) touch along 135px, zero
    overlap, median colour distance ~4: one garment, two
    sections, bbox-overlap QA flag.  Cycle 5365 reunified
    halves cut in one apply; a cut part that tiles an
    EXISTING same-base piece section (never the base
    garment plate, never a piece split from the same donor)
    under the same guards now joins that section instead of
    creating piece NN+1.  Controls: a different-colour
    existing piece and a gapped same-colour piece stay
    separate -- no garment is invented."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)

    def build(root, piece_blob):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("topwear", [(20, 100, 180, 110, green)]),
            ("footwear-l", [(80, 250, 110, 270, CLOTH)]),
            # Existing piece from an earlier stage (neck
            # cut): smaller than the fused cluster, so the
            # cluster still cuts rather than rehoming.
            ("topwear piece 01", [piece_blob]),
            ("leg-l", [(80, 105, 120, 220, CLOTH),
                       (80, 220, 120, 300, SKIN)]),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0],
                           "split_from": "neck"
                           if name == "topwear piece 01"
                           else None})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec, man

    # Touching same-colour piece (40x50 at x 40-80, cut mass
    # x 80-120): one jacket section, no piece 02 created.
    d = build(os.path.join(str(tmp_path), "touching"),
              (40, 105, 80, 155, CLOTH))
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["created"] == []
    assert summary["cut_px"] == 40 * 115
    assert summary["reunified"] == [{
        "name": "topwear piece 01", "base": "topwear",
        "donors": ["leg-l"], "px": 40 * 50 + 40 * 115,
        "added_px": 40 * 115, "existing": True,
        "touch_px": 50, "colour_dist": 0.0}]
    px, piece, man = claimed(d, "topwear piece 01")
    assert px == 40 * 50 + 40 * 115
    assert piece["pixels"] == px
    assert piece["bbox"] == [40, 105, 120, 220]
    assert piece["split_from_all"] == ["neck", "leg-l"]
    assert piece["reunified_cut"][0]["donors"] == ["leg-l"]
    assert "topwear piece 01" in summary["changed"]
    assert summary["records"]["topwear piece 01"][
        "reunified_cut"] == piece["reunified_cut"]
    assert man["composite_order"].count(
        "topwear piece 01") == 1
    assert not any(r["name"] == "topwear piece 02"
                   for r in man["layers"])
    assert claimed(d, "leg-l")[0] == 40 * 80

    # Control: different-colour touching piece stays its
    # own section; the cut creates piece 02.
    d = build(os.path.join(str(tmp_path), "diffcolour"),
              (40, 105, 80, 155, (200, 40, 40, 255)))
    summary = apply_foreign_carve(d)
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 02"]
    assert summary["reunified"] == []
    assert claimed(d, "topwear piece 01")[0] == 40 * 50

    # Control: same-colour piece with a 10px gap stays
    # separate; no garment invented across empty canvas.
    d = build(os.path.join(str(tmp_path), "gapped"),
              (30, 105, 70, 155, CLOTH))
    summary = apply_foreign_carve(d)
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 02"]
    assert summary["reunified"] == []
    assert claimed(d, "topwear piece 01")[0] == 40 * 50


def test_foreign_carve_post_neck_pass_cuts_leg_garment(tmp_path):
    """Cycle 5368 pipeline-order fix (defect proved by
    cycle 5367's fresh split of John's schoolgirl): the
    single foreign-carve pass ran BEFORE neck-clean, so the
    garment masses fused in leg-l/leg-r bordered no
    garment-family section yet -- the topwear piece
    neck-clean cuts from the neck did not exist -- and
    stayed fused in the legs (cut_px 0), while chained
    stored-copy measurement applying foreign last cut
    14,972px.  split_image now re-runs the same judge after
    neck-clean when both --clean-foreign and --clean-neck
    are on.  Fixture replicates the anatomy: leg garment
    mass touching only the neck mass (no garment contact,
    colour receiver footwear too small) cuts nothing on
    the first pass; neck-clean cuts its torso mass to
    topwear piece 01 bordering the leg mass; the post-neck
    pass then cuts the leg mass to its own section."""
    import inspect

    from amvcharsplit.foreign import apply_foreign_carve
    from amvcharsplit.neckclean import apply_neck_clean
    from amvcharsplit.split import split_image, split_sheet

    green = (30, 160, 60, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        # Green topwear sliver bordering the neck mass only,
        # far from the leg garment mass.
        ("topwear", [(10, 105, 30, 170, green)]),
        ("footwear-l", [(80, 285, 110, 305, CLOTH)]),
        # Torso garment mass labelled neck, below the chin.
        # Its colour differs from the leg garment mass, so
        # the neck itself is not a colour receiver for it
        # (on John's split the footwear colour won that
        # naming and the mass stayed unresolved).
        ("neck", [(30, 105, 130, 170, (160, 60, 80, 255))]),
        # Garment mass fused over the skin leg; it borders
        # the neck mass (not a garment family) and nothing
        # else garment-family.
        ("leg-l", [(80, 170, 120, 260, CLOTH),
                   (80, 260, 120, 310, SKIN)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name.replace(' ', '_')}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"id": f"L{i:03d}", "name": name,
                       "file": fname, "z": 30 + 10 * i,
                       "parent": None, "pivot": [100.0, 160.0],
                       "pixels": 0, "bbox": [0, 0, W, H]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [70, 20, 130, 80],
                   "composite_order": [n for n, _ in specs],
                   "layers": layers}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), man

    # First pass (pre-neck): no garment contact, no cut;
    # the leg mass stays fused and named unresolved.
    first = apply_foreign_carve(d)
    assert first["applied"] and first["problems"] == []
    assert first["cut_px"] == 0 and first["created"] == []
    assert claimed("leg-l")[0] == 40 * 140

    # Neck-clean creates the garment section the leg mass
    # borders.
    neck = apply_neck_clean(d)
    assert neck["applied"] and neck["problems"] == []
    assert [r["name"] for r in neck["created"]] == [
        "topwear piece 01"]
    assert claimed("leg-l")[0] == 40 * 140

    # Post-neck pass: the leg garment mass now cuts to its
    # own section; the leg remainder is the skin leg alone.
    second = apply_foreign_carve(d)
    assert second["applied"] and second["problems"] == []
    assert second["cut_px"] == 40 * 90
    assert [r["name"] for r in second["created"]] == [
        "bottomwear piece 01"]
    assert claimed("bottomwear piece 01")[0] == 40 * 90
    assert claimed("leg-l")[0] == 40 * 50
    _px, man = claimed("leg-l")
    assert man["composite_order"].count(
        "bottomwear piece 01") == 1

    # Wiring: split_image runs the stage again after the
    # neck-clean block, gated on both flags, recorded
    # separately; sheet splits aggregate the second pass.
    src = inspect.getsource(split_image)
    first_call = src.index('_run_foreign_carve_stage("foreign_carve"')
    neck_block = src.index("if clean_neck:")
    second_call = src.index('"foreign_carve_post_neck"')
    assert first_call < neck_block < second_call
    assert "if clean_foreign and clean_neck:" in src
    sheet_src = inspect.getsource(split_sheet)
    assert 'manifest["foreign_carve_post_neck"]' in sheet_src


def test_cut_donor_leftover_lineart_joins_garment_piece(tmp_path):
    """Cycle 5369: cutting John's garment masses out of
    leg-l/leg-r left the garment's own detail in the skin
    donor -- skirt pleat line art (274px dark strokes, the
    skirt piece showing white pleat gaps) and bow ribbons
    (126 + 82px pink) -- because near-black line art is
    excluded from carve candidacy and the bow matched no
    receiver.  A detail-sized leftover component far from
    the donor's own skin colour that touches one section
    cut/reunified in this apply dominantly joins that
    section; skin masses (hands/thigh, B2 pending) and
    detail touching no garment section stay in the leg."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)
    bow = (200, 100, 110, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 100, 80, 130, green)]),
        ("footwear-l", [(80, 250, 110, 270, CLOTH)]),
        # Garment mass fused over the skin leg, with its
        # pleat line art and bow trim riding the same
        # donor plate, a skin hands mass, and a dark line
        # far from the garment (control: stays).
        ("leg-l", [(80, 105, 120, 220, CLOTH),
                   (76, 120, 80, 200, LINE),
                   (64, 105, 80, 115, bow),
                   (30, 120, 60, 160, SKIN),
                   (80, 220, 120, 300, SKIN),
                   (20, 250, 24, 300, LINE)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "z": 10 * (i + 1),
                       "pivot": [100.0, 160.0]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    # Cycle 5378: the disjoint hands mass also cuts to
    # its own leg-l piece section.
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01", "leg-l piece 01"]
    assert claimed("leg-l piece 01")[0] == 30 * 40
    # Pleat line (4x80) + bow (16x10) join the piece.
    assert summary["leftover_rehomed"] == [{
        "donor": "leg-l", "target": "topwear piece 01",
        "px": 4 * 80 + 16 * 10, "components": 2}]
    px, piece = claimed("topwear piece 01")
    assert px == 40 * 115 + 4 * 80 + 16 * 10
    assert piece["pixels"] == px
    assert piece["leftover_rehome"][0]["donor"] == "leg-l"
    assert summary["records"]["topwear piece 01"][
        "leftover_rehome"] == piece["leftover_rehome"]
    # Skin leg + far dark line stay (hands mass cut to
    # leg-l piece 01 above, cycle 5378).
    assert claimed("leg-l")[0] == 40 * 80 + 4 * 50


def test_accent_trim_fused_with_skin_joins_garment(tmp_path):
    """Cycle 5370: John's red bow tails (93 + 51px, median
    ~(159,80,83)) are colour clusters inside the clasped-
    hands component of leg-l, far from the skin anchor and
    from every receiver median -- the navy jacket they
    belong to included -- so they stayed foreign-unresolved
    in the leg.  A saturated accent-trim cluster in a
    skin-kind donor below the chin, far from skin/hair
    medians, touching one garment-family section
    dominantly with zero overlap joins that section.
    Controls stay in the leg: identical red trim touching
    no garment section, a white cuff (low saturation),
    and a hair-coloured mass (hair receiver exists)."""
    from amvcharsplit.foreign import apply_foreign_carve
    bow = (190, 60, 70, 255)
    cuff = (235, 238, 242, 255)
    green = (30, 170, 60, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("back hair", [(50, 10, 150, 50, HAIR)]),
        ("front hair", [(20, 20, 60, 60, green)]),
        ("topwear piece 01", [(40, 100, 120, 180, CLOTH)]),
        # Skin column (hands + leg) with the bow tail and a
        # hair-coloured mass embedded against the jacket's
        # bottom edge, a white cuff, and red trim far from
        # any garment section.
        ("leg-l", [(60, 180, 110, 310, SKIN),
                   (78, 180, 92, 205, bow),
                   (95, 180, 109, 205, green),
                   (60, 210, 74, 230, cuff),
                   (65, 260, 79, 285, bow)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "z": 10 * (i + 1),
                       "pivot": [100.0, 160.0]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["trim_rehomed"] == [{
        "donor": "leg-l", "target": "topwear piece 01",
        "px": 14 * 25, "touch_px": 16}]
    px, piece = claimed("topwear piece 01")
    assert px == 80 * 80 + 14 * 25
    assert piece["pixels"] == px
    assert piece["trim_rehome"][0]["donor"] == "leg-l"
    assert summary["records"]["topwear piece 01"][
        "trim_rehome"] == piece["trim_rehome"]
    # Skin + cuff + far trim + hair-coloured mass stay.
    assert claimed("leg-l")[0] == 50 * 130 - 14 * 25


def test_accent_trim_joins_section_cut_in_same_apply(tmp_path):
    """Cycle 5370, fresh-split anatomy: in John's fresh
    output the jacket torso the bow tails border is still
    inside leg-l, so no existing garment section touches
    them.  The judge records a trim candidate and apply
    joins it to the topwear piece cut in the same apply
    that it borders dominantly."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (30, 160, 60, 255)
    bow = (190, 60, 70, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear", [(20, 100, 80, 130, green)]),
        ("footwear-l", [(80, 250, 110, 270, CLOTH)]),
        # Garment mass fused over the skin leg; skin hands
        # mass against it with the bow tail embedded,
        # bordering only the garment mass inside the donor.
        ("leg-l", [(80, 105, 130, 230, CLOTH),
                   (40, 120, 80, 190, SKIN),
                   (64, 140, 80, 165, bow),
                   (80, 230, 120, 300, SKIN)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "z": 10 * (i + 1),
                       "pivot": [100.0, 160.0]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    # Equal hands/thigh masses: no limb split (cycle
    # 5378 strictly-smaller guard).
    assert [r["name"] for r in summary["created"]] == [
        "topwear piece 01"]
    assert summary["trim_rehomed"] == [{
        "donor": "leg-l", "target": "topwear piece 01",
        "px": 16 * 25, "touch_px": 27}]
    px, piece = claimed("topwear piece 01")
    assert px == 50 * 125 + 16 * 25
    assert piece["pixels"] == px
    assert piece["trim_rehome"][0]["donor"] == "leg-l"
    # Skin hands + skin leg stay; bow left with jacket.
    assert claimed("leg-l")[0] == 40 * 70 + 40 * 70 - 16 * 25


def test_hair_debris_garment_donor_joins_hair_section(tmp_path):
    """Cycle 5371: John's base topwear is 160px of green
    strand fragments (largest component 100px, median
    (60,162,38)) while the real jacket is topwear piece 01
    (9,613px navy) -- the donor prototype IS the hair
    colour, so nothing reads foreign and the strand riding
    front hair piece 02 stays labelled topwear.  A
    fragmented garment donor matching a larger hair
    section and far from every same-family garment section
    is debris: hair-coloured components touching one hair
    section dominantly join it.  Controls stay: a green
    tip touching no hair section, a brown component, and
    a coherent single-mass green topwear (a real green
    jacket is not rehomed as hair on colour alone)."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (55, 155, 35, 255)

    def build(root, topwear_blobs):
        d = os.path.join(str(tmp_path), root)
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("front hair piece 01", [(20, 40, 60, 160, green)]),
            ("topwear piece 01", [(70, 100, 170, 220, CLOTH)]),
            ("topwear", topwear_blobs),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    # Strand overlapping the lock, green tip far below it,
    # brown component: only the strand joins the lock.
    d = build("debris", [(55, 120, 65, 170, green),
                         (30, 240, 38, 260, green),
                         (100, 240, 115, 260, HAIR)])
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["hair_debris_rehomed"] == [{
        "donor": "topwear", "target": "front hair piece 01",
        "px": 10 * 50, "touch_px": 246}]
    px, lock = claimed(d, "front hair piece 01")
    # 200px of the strand already overlapped the lock.
    assert px == 40 * 120 + 300
    assert lock["pixels"] == px
    assert lock["hair_debris_rehome"][0]["donor"] == "topwear"
    assert summary["records"]["front hair piece 01"][
        "hair_debris_rehome"] == lock["hair_debris_rehome"]
    # Tip + brown component stay, named as debris remainder.
    assert claimed(d, "topwear")[0] == 8 * 20 + 15 * 20
    assert any("strand debris" in s
               for s in summary["defects"])

    # Coherent green jacket control: one mass, same colour
    # as the lock, touching it -- stays topwear whole.
    d2 = build("jacket", [(55, 100, 115, 220, green)])
    summary2 = apply_foreign_carve(d2)
    assert summary2["hair_debris_rehomed"] == []
    assert claimed(d2, "topwear")[0] == 60 * 120


def test_hair_debris_speck_remainder_joins_hair_section(tmp_path):
    """Cycle 5375: the 60px remainder specks cycle 5371
    left in John's base topwear -- a 25px strand sliver
    whose median is hair shadow (15 outline px, 10 exact
    hair colour), a 19px exact-hair-colour strand tip
    4.5px below the lock touching only the jacket, and a
    16px brown hair-outline sliver touching only hair.
    The donor no longer qualifies on its largest-component
    prototype (that component is the shadow speck); its
    overall median is the hair colour.  Specks move on
    per-pixel evidence; a garment-coloured speck, an
    outline speck touching the garment, and a hair-colour
    speck far from every hair section stay."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (55, 155, 35, 255)
    brown = (92, 60, 61, 255)
    d = os.path.join(str(tmp_path), "specks")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("front hair piece 01", [(20, 40, 60, 240, green)]),
        ("topwear piece 01", [(66, 100, 170, 260, CLOTH),
                              (60, 210, 70, 230, CLOTH)]),
        ("topwear", [
            # Strand mass (cycle 5371 route) bulking the
            # donor median to the hair colour.
            (55, 40, 65, 50, green),
            # Outline-mixed strand sliver: half hair
            # colour, half dark outline, riding the lock.
            (58, 60, 60, 66, green),
            (60, 60, 62, 66, LINE),
            # Brown hair-outline sliver touching only
            # the lock.
            (18, 80, 20, 88, brown),
            # Exact-hair-colour strand tip 5px from the
            # lock, touching only the jacket.
            (64, 150, 66, 159, green),
            # Controls: garment-coloured speck on the
            # lock, outline speck touching lock+jacket,
            # hair-colour speck far below the lock.
            (56, 100, 60, 104, CLOTH),
            (56, 214, 60, 218, brown),
            (30, 280, 34, 284, green),
        ]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "z": 10 * (i + 1),
                       "pivot": [100.0, 160.0]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"]
                   if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    moved = sorted(r["px"] for r in
                   summary["hair_debris_rehomed"])
    assert moved == [16, 18, 24, 100]
    assert all(r["target"] == "front hair piece 01"
               for r in summary["hair_debris_rehomed"])
    px, lock = claimed("front hair piece 01")
    # Strand/sliver overlaps with the lock already claimed.
    assert px == 40 * 200 + 50 + 12 + 16 + 18
    assert lock["pixels"] == px
    tip = next(r for r in lock["hair_debris_rehome"]
               if r["px"] == 18)
    assert tip["touch_px"] == 0 and tip["gap_px"] == 5.0
    assert summary["records"]["front hair piece 01"][
        "hair_debris_rehome"] == lock["hair_debris_rehome"]
    # The three controls stay in the donor, named.
    assert claimed("topwear")[0] == 48
    assert any("strand debris" in s
               for s in summary["defects"])


def test_hair_debris_donor_emptied_whole_section_removed(tmp_path):
    """Cycle 5375: when every speck of John's debris
    topwear joins the hair lock, no empty topwear section
    ships -- the record and composite slot are removed
    and named, the jacket piece section remains."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (55, 155, 35, 255)
    brown = (92, 60, 61, 255)
    d = os.path.join(str(tmp_path), "emptied")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("front hair piece 01", [(20, 40, 60, 240, green)]),
        ("topwear piece 01", [(66, 100, 170, 260, CLOTH)]),
        ("topwear", [(55, 40, 65, 50, green),
                     (58, 60, 60, 66, green),
                     (60, 60, 62, 66, LINE),
                     (18, 80, 20, 88, brown),
                     (64, 150, 66, 159, green)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        rec = {"name": name, "file": fname,
               "z": 10 * (i + 1), "pivot": [100.0, 160.0]}
        if name in ("topwear piece 01", "face"):
            rec["parent"] = "topwear"
        layers.append(rec)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert [r["name"] for r in summary["removed"]] == [
        "topwear"]
    assert summary["removed"][0]["px"] == 158
    man = json.load(open(os.path.join(d, "manifest.json")))
    names = [l["name"] for l in man["layers"]]
    assert "topwear" not in names
    assert "topwear piece 01" in names
    assert "topwear" not in man["composite_order"]
    assert any("empty section is removed" in s
               for s in summary["defects"])
    # Rig children reparent to the real garment piece,
    # never dangle; the piece itself goes to root.
    by_name = {l["name"]: l for l in man["layers"]}
    assert by_name["face"]["parent"] == "topwear piece 01"
    assert "parent" not in by_name["topwear piece 01"]
    assert summary["removed"][0]["reparented"] == {
        "face": "topwear piece 01",
        "topwear piece 01": None}


def test_leftover_detail_joins_preexisting_garment_piece(tmp_path):
    """Cycle 5372: John's separate jacket outline
    fragments (39px, 2 components; further outline/cuff
    detail is diagonally fused to the hands mass and
    stays) border only topwear piece 01 -- cut from neck
    by neck-clean, reunified with the leg-l torso -- so
    cycle 5369 leftover logic, which only targeted
    sections cut/reunified in the same apply, left them
    in leg-l while the jacket lacked that outline.  A detail component in a donor
    recorded cut for a pre-existing garment piece, far
    from the donor's skin colour, touching that piece
    dominantly, with garment-plausible colour (near the
    piece median, dark outline, or neutral light cuff)
    joins it.  Controls stay: a saturated green strand
    touching the navy piece, and skin masses."""
    from amvcharsplit.foreign import apply_foreign_carve
    cuff = (200, 200, 208, 255)
    green = (55, 155, 35, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("topwear piece 01", [(70, 100, 170, 220, CLOTH)]),
        # Skin leg (main) + hands mass, dark jacket
        # outline and white cuff bordering the piece,
        # green strand bordering it too (control).
        ("leg-l", [(80, 230, 120, 310, SKIN),
                   (30, 120, 60, 160, SKIN),
                   (66, 120, 70, 170, LINE),
                   (64, 190, 70, 215, cuff),
                   (170, 120, 176, 160, green)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        rec = {"name": name, "file": fname,
               "z": 10 * (i + 1), "pivot": [100.0, 160.0]}
        if name == "topwear piece 01":
            rec["split_from_all"] = ["neck", "leg-l"]
        layers.append(rec)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    # Outline (4x50) + cuff (6x25) join the jacket piece.
    assert summary["leftover_rehomed"] == [{
        "donor": "leg-l", "target": "topwear piece 01",
        "px": 4 * 50 + 6 * 25, "components": 2}]
    px, piece = claimed("topwear piece 01")
    assert px == 100 * 120 + 4 * 50 + 6 * 25
    assert piece["pixels"] == px
    assert piece["leftover_rehome"][0]["donor"] == "leg-l"
    assert summary["records"]["topwear piece 01"][
        "leftover_rehome"] == piece["leftover_rehome"]
    # Skin masses + green strand stay; donor record synced.
    leg_px, leg = claimed("leg-l")
    assert leg_px == 40 * 80 + 30 * 40 + 6 * 40
    assert leg["pixels"] == leg_px


def test_neutral_cuff_fused_with_skin_joins_garment(tmp_path):
    """Cycle 5373: John's white cuffs (35 + 31px, medians
    ~(193,191,204)/(205,199,207)) are neutral colour
    clusters inside the clasped-hands component of leg-l,
    inside the far-from-donor line, so they never read
    foreign.  A neutral-to-blue light cluster in a
    skin-kind donor below the chin, far from hair
    medians, touching one garment section dominantly
    joins it -- even when the donor remainder is already
    fragmented (hands + thigh).  Controls stay: warm skin
    highlight (R-B ~39) touching the jacket, and an
    identical cuff touching no garment section."""
    from amvcharsplit.foreign import apply_foreign_carve
    cuff = (200, 198, 210, 255)
    highlight = (243, 222, 211, 255)
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("face", [(70, 20, 130, 80, SKIN)]),
        ("front hair", [(20, 20, 60, 60, (30, 160, 60, 255))]),
        ("topwear piece 01", [(40, 100, 120, 180, CLOTH)]),
        # Hands mass against the jacket's bottom edge with
        # a cuff and a warm highlight embedded; a second
        # skin mass (thigh) keeps the donor fragmented; a
        # borderless cuff rides the thigh.
        ("leg-l", [(60, 180, 110, 230, SKIN),
                   (62, 180, 76, 200, cuff),
                   (90, 180, 104, 200, highlight),
                   (60, 250, 110, 310, SKIN),
                   (62, 270, 76, 290, cuff)]),
    ]
    layers = []
    for i, (name, blobs) in enumerate(specs):
        fname = f"layers/{i}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname,
                       "z": 10 * (i + 1),
                       "pivot": [100.0, 160.0]})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers,
                   "composite_order":
                       [l["name"] for l in layers]}, f)

    def claimed(name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["cuff_rehomed"] == [{
        "donor": "leg-l", "target": "topwear piece 01",
        "px": 14 * 20, "touch_px": 16}]
    px, piece = claimed("topwear piece 01")
    assert px == 80 * 80 + 14 * 20
    assert piece["pixels"] == px
    assert piece["cuff_rehome"][0]["donor"] == "leg-l"
    assert summary["records"]["topwear piece 01"][
        "cuff_rehome"] == piece["cuff_rehome"]
    # Thigh + borderless cuff stay in leg-l; the hands
    # mass + highlight cut to leg-l piece 01 (cycle
    # 5378), cuff joined the jacket.
    assert claimed("leg-l")[0] == 50 * 60
    assert claimed("leg-l piece 01")[0] == \
        50 * 50 - 14 * 20


def test_garment_panel_column_joins_garment(tmp_path):
    """Cycle 5374: John's bottomwear piece 01 carries the
    jacket's right front panel as an 860px narrow column
    (rows 208-249, width <= 42) above the pleated skirt
    (row 250 widens 42 -> 96), touching topwear piece 01
    along 255px, zero overlap, median colour distance
    ~12 -- the skirt spike named since cycle 5365, while
    the jacket section lacks that panel.  Shape separates
    what shared navy colour cannot.  Controls stay: a
    column touching no garment section, an off-colour
    column, a wide column (no narrow panel), and the
    same shape on the base bottomwear plate."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (55, 155, 35, 255)

    def build(root, donor_name, jacket, column):
        d = os.path.join(str(tmp_path), root)
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("topwear piece 01", [jacket]),
            (donor_name, [column,
                          (40, 165, 160, 260, CLOTH)]),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    jacket = (40, 80, 110, 180, CLOTH)
    column = (110, 120, 125, 165, CLOTH)
    d = build("panel", "bottomwear piece 01", jacket, column)
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["column_rehomed"] == [{
        "donor": "bottomwear piece 01",
        "target": "topwear piece 01",
        "px": 15 * 45, "touch_px": 47}]
    px, piece = claimed(d, "topwear piece 01")
    assert px == 70 * 100 + 15 * 45
    assert piece["pixels"] == px
    assert piece["column_rehome"][0]["donor"] == \
        "bottomwear piece 01"
    assert summary["records"]["topwear piece 01"][
        "column_rehome"] == piece["column_rehome"]
    # Skirt remainder is its own section.
    assert claimed(d, "bottomwear piece 01")[0] == 120 * 95

    # Controls: no touch, off-colour, wide column, base
    # plate -- the column stays in the donor whole.
    for root, donor, jack, col in [
            ("notouch", "bottomwear piece 01",
             (40, 80, 90, 180, CLOTH), column),
            ("offcolour", "bottomwear piece 01", jacket,
             (110, 120, 125, 165, green)),
            ("wide", "bottomwear piece 01", jacket,
             (110, 120, 170, 165, CLOTH)),
            ("base", "bottomwear", jacket, column)]:
        d2 = build(root, donor, jack, col)
        summary2 = apply_foreign_carve(d2)
        assert summary2["column_rehomed"] == [], root
        col_px = (col[2] - col[0]) * (col[3] - col[1])
        assert claimed(d2, donor)[0] == 120 * 95 + col_px, root


def test_second_skin_mass_cut_to_own_limb_piece(tmp_path):
    """Cycle 5378: John's leg-l fuses the thigh (2,156px,
    rows 315-419) with a second major skin mass (1,164px,
    rows 135-205, chest height) by label alone -- moving
    the leg moves both.  A major skin component of a
    leg/arm base section vertically disjoint from the
    main mass cuts to its own sided piece section, never
    renamed hands/arm (B2 pending).  Controls stay: a
    second mass overlapping the main mass in y
    (full-body leg-r crossing mass) and an off-colour
    disjoint mass."""
    from amvcharsplit.foreign import apply_foreign_carve
    green = (55, 155, 35, 255)

    def build(root, second):
        d = os.path.join(str(tmp_path), root)
        os.makedirs(os.path.join(d, "layers"))
        specs = [
            ("face", [(70, 20, 130, 80, SKIN)]),
            ("leg-l", [(60, 220, 100, 310, SKIN), second]),
        ]
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/{i}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "z": 10 * (i + 1),
                           "pivot": [100.0, 160.0]})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers,
                       "composite_order":
                           [l["name"] for l in layers]}, f)
        return d

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"]
                   if r["name"] == name)
        img = Image.open(os.path.join(
            d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), rec

    # Chest-height skin mass, 60-row gap above the thigh.
    d = build("split", (65, 120, 105, 160, SKIN))
    summary = apply_foreign_carve(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["limb_split"] == [{
        "donor": "leg-l", "name": "leg-l piece 01",
        "px": 40 * 40, "y_gap_px": 60}]
    px, piece = claimed(d, "leg-l piece 01")
    assert px == 40 * 40 and piece["pixels"] == px
    assert piece["parent"] == "leg-l"
    assert piece["split_from"] == "leg-l"
    assert "never renamed hands/arm" in piece["foreign_cut"]
    assert claimed(d, "leg-l")[0] == 40 * 90

    # Controls: y-overlapping second mass and off-colour
    # disjoint mass stay in the donor whole.
    for root, second in [
            ("overlap", (110, 240, 150, 300, SKIN)),
            ("offcolour", (65, 120, 105, 160, green))]:
        d2 = build(root, second)
        summary2 = apply_foreign_carve(d2)
        assert summary2["limb_split"] == [], root
        assert claimed(d2, "leg-l")[0] == \
            40 * 90 + (second[2] - second[0]) * \
            (second[3] - second[1]), root
