"""Audit B6: strand separation without vertical bands.

Fixture replicates the stored failure pattern: two long
DIAGONAL locks (each crossing several of the six vertical
bands the fallback would cut), separated by a drawn dark
line, plus a leg-territory strand island (full-body strands
01/02) and a speck.  Geometry must keep each diagonal lock
one strand, exclude the island, and account for every pixel.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.strandsep import format_report, separate_strands

W, H = 200, 320
SKIN = (240, 211, 195, 255)
HAIR = (200, 120, 140, 255)      # pink: lines read far darker
LINE = (40, 25, 30, 255)


def _result(root, with_hair=True):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    # face_box [60,20,140,100]: chin 100.
    face = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for y in range(25, 100):
        for x in range(65, 135):
            face.putpixel((x, y), SKIN)
    # Two diagonal locks from the crown sweeping down-left and
    # down-right, dark separator line between them at the top.
    front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for y in range(10, 210):
        t = (y - 10) / 200.0
        left_c = int(85 - 55 * t)          # 85 -> 30
        right_c = int(115 + 55 * t)        # 115 -> 170
        for x in range(left_c - 16, left_c + 16):
            front.putpixel((x, y), HAIR)
        for x in range(right_c - 16, right_c + 16):
            front.putpixel((x, y), HAIR)
        if y < 90:                          # separator line
            for x in range(98, 102):
                front.putpixel((x, y), LINE)
    front.putpixel((5, 310), HAIR)          # speck
    island = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for y in range(250, 310):               # leg territory
        for x in range(80, 120):
            island.putpixel((x, y), HAIR)
    specs = [("face", face)]
    if with_hair:
        specs += [("front hair", front),
                  ("Hair strand 01", island)]
    layers = []
    for i, (name, img) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": None,
                       "pivot": [100.0, 100.0], "z": 10,
                       "kind": "cutout", "in_composite": True})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [60, 20, 140, 100],
                   "layers": layers, "warnings": []}, f)
    return d


def test_diagonal_locks_stay_whole(tmp_path):
    d = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "proto")
    report = separate_strands(d, out)
    assert report["problems"] == []
    view = report["views"][0]
    assert view["accounting_ok"]
    # Leg-territory island excluded, never re-stranded.
    assert view["excluded_island_px"] == 40 * 60
    assert view["debris_px"] == 1
    assert not view["seed_info"]["grouped_only"]
    # Two locks -> two strands, each one component, each
    # spanning the full diagonal (a vertical-band cut would
    # give ~6 x-slices, none spanning crown to tip).
    assert view["new_strands"] == 2
    for s in view["strands"]:
        assert s["components"] == 1
        assert s["bbox"][3] - s["bbox"][1] >= 190
        assert s["bbox"][2] - s["bbox"][0] >= 80
    left, right = view["strands"]
    assert left["bbox"][0] < 30 and right["bbox"][2] > 170
    assert os.path.exists(
        os.path.join(out, "single_strand_grouped.png"))
    assert os.path.exists(
        os.path.join(out, "single_strand_colourcoded.png"))
    assert "excluded island" in format_report(report)


def test_no_front_hair_is_named_problem(tmp_path):
    d = _result(str(tmp_path), with_hair=False)
    report = separate_strands(d, os.path.join(str(tmp_path),
                                              "p"))
    assert report["views"] == []
    assert any("nothing to separate" in p
               for p in report["problems"])


def test_unusable_plates_and_shapes_are_named_not_separated(tmp_path):
    """Cycle 5201 (mirror of hair-purity 5200): wrong shapes
    and unusable plates are named problems, never separated;
    the healthy hair still separates and report.json always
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
        report = separate_strands(d, out)
        assert os.path.exists(os.path.join(out, "report.json"))
        return d, report

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    _d, healthy = case(lambda d, m: None)
    territory = healthy["views"][0]["territory_px"]
    assert healthy["views"][0]["excluded_island_px"] == 40 * 60

    # Wrong shapes: named, healthy hair still separates.
    _d, report = case(lambda d, m: m.update(layers="front hair"))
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
        assert report["views"][0]["excluded_island_px"] == 40 * 60
        assert report["views"][0]["territory_px"] == territory

    # List manifest: named, nothing separated, report written.
    sub = os.path.join(root, "listman")
    os.makedirs(sub)
    d = _result(sub)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump([1, 2], f)
    out = os.path.join(sub, "proto")
    report = separate_strands(d, out)
    assert report["views"] == []
    assert any("not a JSON object" in p for p in report["problems"])
    assert os.path.exists(os.path.join(out, "report.json"))

    # Missing manifest still writes report.json.
    empty = os.path.join(root, "empty")
    os.makedirs(empty)
    out = os.path.join(root, "empty_proto")
    report = separate_strands(empty, out)
    assert any("unreadable" in p for p in report["problems"])
    assert os.path.exists(os.path.join(out, "report.json"))

    # Bad face boxes: named and dropped, face layer anchors.
    for box in ("abcd", [60, 20, 140, float("nan")],
                [140, 100, 60, 20]):
        _d, report = case(lambda d, m, b=box: m.update(face_box=b))
        assert any("face_box" in p and "unusable" in p
                   for p in report["problems"])
        assert report["views"][0]["excluded_island_px"] == 40 * 60

    def flat(path):
        Image.new("RGB", (W, H), (200, 180, 160)).save(path)

    # Alpha-less face (and no face box): excluded from the head
    # zone, so the leg island stays excluded (was rooted by the
    # full-canvas slab and re-stranded).
    def flat_face(d, man):
        flat(layer_file(d, man, "face"))
        man.pop("face_box")
    _d, report = case(flat_face)
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert report["views"][0]["excluded_island_px"] == 40 * 60

    # Alpha-less front hair: not separated as a canvas slab;
    # only the unrooted island remains, so nothing separates.
    def flat_hair(d, man):
        flat(layer_file(d, man, "front hair"))
    _d, report = case(flat_hair)
    assert any("front hair:" in p and "no alpha" in p
               for p in report["problems"])
    assert report["views"] == []

    # Thumbnail face: named, not a silent anchor drop.
    def thumb_face(d, man):
        Image.new("RGBA", (10, 10), SKIN).save(
            layer_file(d, man, "face"))
    _d, report = case(thumb_face)
    assert any("face:" in p and "10x10" in p
               for p in report["problems"])
    assert report["views"][0]["excluded_island_px"] == 40 * 60

    # Thumbnail front hair listed first must not set the shape;
    # the healthy canvas-sized duplicate separates.
    def thumb_hair_first(d, man):
        Image.new("RGBA", (10, 10), HAIR).save(
            os.path.join(d, "layers", "thumb.png"))
        man["layers"].insert(
            0, {"name": "front hair", "file": "layers/thumb.png"})
    _d, report = case(thumb_hair_first)
    assert any("front hair:" in p and "10x10" in p
               for p in report["problems"])
    assert report["views"][0]["territory_px"] == territory
    assert report["views"][0]["excluded_island_px"] == 40 * 60

    # No canvas record: named, modal plate size judges.
    _d, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert report["views"][0]["excluded_island_px"] == 40 * 60

    # Duplicate name: first usable plate separated once; a flat
    # first + healthy duplicate separates the duplicate.
    def dup(d, man):
        man["layers"].append(
            {"name": "front hair",
             "file": next(l["file"] for l in man["layers"]
                          if l["name"] == "Hair strand 01")})
    _d, report = case(dup)
    assert any("duplicate layer name" in p
               for p in report["problems"])
    assert report["views"][0]["territory_px"] == territory

    def dup_flat_first(d, man):
        src = layer_file(d, man, "front hair")
        with open(src, "rb") as f:
            blob = f.read()
        with open(os.path.join(d, "layers", "dup.png"), "wb") as f:
            f.write(blob)
        flat(src)
        man["layers"].append(
            {"name": "front hair", "file": "layers/dup.png"})
    _d, report = case(dup_flat_first)
    assert report["views"][0]["territory_px"] == territory
    assert report["views"][0]["excluded_island_px"] == 40 * 60

    # Directory where the plate should be: named once.
    def dir_hair(d, man):
        path = layer_file(d, man, "front hair")
        os.remove(path)
        os.makedirs(path)
    _d, report = case(dir_hair)
    named = [p for p in report["problems"]
             if p.startswith("front hair:")]
    assert len(named) == 1 and "not a" in named[0]

    # CLI: problems rc 1 even when hair separated, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _r = case(thumb_face)
    assert partsplit.main(["strand-sep", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    good, _r = case(lambda d, m: None)
    assert partsplit.main(["strand-sep", good, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["strand-sep", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_unknown_combined_layers_are_named_not_dropped(tmp_path):
    """Cycle 5264: a combined/lookalike layer vanished silently
    (stored sheet front view holds only "front hair combined"
    as its front hair, so the whole view was skipped with
    problems []).  Unknown layers are named problems, never
    strand territory or head zone; healthy hair still
    separates; a duplicate is named once and an unusable
    unknown plate is named only for its plate, not twice."""
    root = str(tmp_path)
    d = _result(root)
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    healthy = separate_strands(d, os.path.join(root, "h"))
    assert healthy["problems"] == []
    territory = healthy["views"][0]["territory_px"]

    def blob(fname, x0, y0, x1, y1):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for y in range(y0, y1):
            for x in range(x0, x1):
                img.putpixel((x, y), HAIR)
        img.save(os.path.join(d, fname))

    for i, name in enumerate(["front hair combined", "hair",
                              "front hair combined_inpainted",
                              "front hair combined"]):
        fname = f"layers/X{i:03d}.png"
        blob(fname, 10, 10, 60, 80)
        man["layers"].append({"name": name, "file": fname})
    Image.new("RGB", (W, H), (200, 180, 160)).save(
        os.path.join(d, "layers", "flat.png"))
    man["layers"].append({"name": "legs combined",
                          "file": "layers/flat.png"})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = separate_strands(d, os.path.join(root, "p"))
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert sorted(p.split(":")[0] for p in unknown) == [
        "front hair combined", "front hair combined_inpainted",
        "hair"]
    assert any(p.startswith("legs combined:")
               and "no alpha" in p for p in report["problems"])
    assert not any("legs combined" in p for p in unknown)
    # Territory and separation exactly as the healthy run.
    assert report["views"][0]["territory_px"] == territory
    assert report["views"][0]["excluded_island_px"] == 40 * 60
    assert "unknown taxonomy class" in format_report(report)

    # Combined-only front hair: the view no longer vanishes
    # unnamed -- unknown plus omission, never a clean report.
    d2 = _result(os.path.join(root, "only"), with_hair=False)
    man_path = os.path.join(d2, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for y in range(10, 120):
        for x in range(60, 140):
            img.putpixel((x, y), HAIR)
    img.save(os.path.join(d2, "layers", "combined.png"))
    man["layers"].append({"name": "front hair combined",
                          "file": "layers/combined.png"})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = separate_strands(d2, os.path.join(root, "p2"))
    assert report["views"] == []
    assert any("front hair combined: unknown taxonomy class" in p
               for p in report["problems"])
    assert any("nothing to separate" in p
               for p in report["problems"])


def test_known_name_joined_layers_are_named_not_separated(tmp_path):
    """Cycle 5285: a join under a known name separated clean
    -- "front hair" combined_from front+back hair was strand
    territory and a kind-combined face anchored the head
    zone, both with problems [].  Gate 10's joined test now
    names and excludes them; a single-constituent rename
    (kind combined included), duplicate constituents and a
    non-list combined_from stay clean; an unknown joined
    layer carries both reasons; an unusable joined plate is
    named only for its plate."""
    root = str(tmp_path)
    d = _result(root)
    healthy = separate_strands(d, os.path.join(root, "h"))
    assert healthy["problems"] == []
    territory = healthy["views"][0]["territory_px"]
    man_path = os.path.join(d, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)

    def write():
        with open(man_path, "w") as f:
            json.dump(man, f)

    # Clean spellings: rename, duplicate constituents,
    # non-list combined_from -- territory untouched.
    for layer in man["layers"]:
        if layer["name"] == "front hair":
            layer["combined_from"] = ["front hair"]
            layer["kind"] = "combined"
        elif layer["name"] == "Hair strand 01":
            layer["combined_from"] = ["Hair strand 01"] * 2
        elif layer["name"] == "face":
            layer["combined_from"] = "face"
    write()
    report = separate_strands(d, os.path.join(root, "clean"))
    assert report["problems"] == []
    assert report["views"][0]["territory_px"] == territory

    # Unknown joined layer: both reasons, territory intact.
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for y in range(10, 80):
        for x in range(10, 60):
            img.putpixel((x, y), HAIR)
    img.save(os.path.join(d, "layers", "unknown_joined.png"))
    man["layers"].append(
        {"name": "front hair combined",
         "file": "layers/unknown_joined.png",
         "combined_from": ["front hair", "back hair"]})
    write()
    report = separate_strands(d, os.path.join(root, "unk"))
    assert any(p.startswith(
        "front hair combined: unknown taxonomy class")
        for p in report["problems"])
    assert any(p.startswith(
        "front hair combined: combined layer")
        for p in report["problems"])
    assert report["views"][0]["territory_px"] == territory
    man["layers"].pop()

    # Known-name joins: named, excluded, omission named.
    for layer in man["layers"]:
        if layer["name"] == "front hair":
            layer["combined_from"] = ["front hair", "back hair"]
            layer["kind"] = "cutout"
        elif layer["name"] == "face":
            layer["kind"] = "combined"
            layer.pop("combined_from", None)
    write()
    report = separate_strands(d, os.path.join(root, "p"))
    joined = [p for p in report["problems"]
              if "combined layer" in p]
    assert sorted(p.split(":")[0] for p in joined) == [
        "face", "front hair"]
    assert report["views"] == []
    assert any("nothing to separate" in p
               for p in report["problems"])
    assert "combined layer" in format_report(report)

    # Unusable joined plate: plate problem only.
    d2 = _result(os.path.join(root, "only"), with_hair=False)
    man_path = os.path.join(d2, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    Image.new("RGB", (W, H), (200, 180, 160)).save(
        os.path.join(d2, "layers", "flat.png"))
    man["layers"].append(
        {"name": "front hair", "file": "layers/flat.png",
         "combined_from": ["front hair", "back hair"]})
    with open(man_path, "w") as f:
        json.dump(man, f)
    report = separate_strands(d2, os.path.join(root, "p2"))
    assert report["views"] == []
    assert any(p.startswith("front hair:")
               and "no alpha" in p for p in report["problems"])
    assert not any("combined layer" in p
                   for p in report["problems"])
