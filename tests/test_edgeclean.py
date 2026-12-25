"""Audit B11: edge cleanup prototype.

Fixture replicates the stored pattern: a hair piece with white
background fringe on its silhouette, RGB garbage under
transparent px, a single-px protrusion and notch, a fillable
pinhole, and an elongated gap between locks occupied by the
face layer (intentional -- must be kept, never filled).  Dark
line art on the silhouette must survive untouched.  A clean
layer must produce zero defects -- the judge is not always-fail.
Cleaned PNGs are redrawn proposals, not recovered art.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from amvcharsplit.edgeclean import clean_edges, format_report

W, H = 160, 140
HAIR = (90, 60, 120, 255)
LINE = (30, 25, 25, 255)
WHITE_FRINGE = (250, 248, 245, 160)
SKIN = (245, 220, 200, 255)


def _result(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, arr) in enumerate(specs):
        fname = f"layers/L{i:03d}.png"
        Image.fromarray(arr).save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname,
                       "kind": "cutout", "parent": None})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"layers": layers,
                   "canvas": {"width": W, "height": H}}, f)
    return d


def test_fringe_pinhole_and_intentional_gap(tmp_path):
    hair = np.zeros((H, W, 4), dtype=np.uint8)
    # Transparent-RGB garbage under alpha 0.
    hair[0:5, 0:5, :3] = (200, 30, 30)
    # Two locks with an elongated gap x=70..78 between them.
    hair[20:110, 30:70] = HAIR
    hair[20:110, 78:118] = HAIR
    hair[20:24, 70:78] = HAIR   # bridges close the gap into an
    hair[106:110, 70:78] = HAIR  # enclosed elongated hole
    # White fringe column on the left silhouette.
    hair[20:110, 29] = WHITE_FRINGE
    # Line art on the right silhouette: legitimate, keep.
    hair[20:110, 118] = LINE
    # Single-px protrusion and notch; fillable pinhole.
    hair[15, 50] = HAIR
    hair[20, 50] = 0  # notch on top edge
    hair[60:63, 45:48] = 0
    face = np.zeros((H, W, 4), dtype=np.uint8)
    face[20:110, 70:78] = SKIN  # occupies the lock gap

    d = _result(str(tmp_path), [("front hair", hair),
                                ("face", face)])
    out = os.path.join(str(tmp_path), "proto")
    report = clean_edges(d, out)
    assert not report["problems"]
    by_name = {r["name"]: r for r in report["layers"]}
    h = by_name["front hair"]
    assert h["verdict"] == "cleaned-proposal", format_report(report)
    assert h["transparent_rgb_px"] == 25
    assert h["fringe_suspect_px"] >= 80
    assert h["fringe_white_closer_px"] >= 80
    assert h["protrusion_px"] >= 1
    assert h["fill_hole_px"] == 9
    gaps = [x for x in h["holes"]
            if x["verdict"] != "fill-candidate"]
    assert gaps and gaps[0]["occupied_by_other_px"] > 0

    cleaned = np.asarray(Image.open(
        os.path.join(out, h["cleaned_file"])))
    # Transparent RGB cleared; fringe recoloured toward hair.
    assert (cleaned[0:5, 0:5] == 0).all()
    assert tuple(cleaned[50, 29, :3]) == HAIR[:3]
    assert cleaned[50, 29, 3] == 160  # alpha kept (matting)
    # Line silhouette untouched; gap NOT filled; pinhole filled.
    assert tuple(cleaned[50, 118]) == LINE
    assert (cleaned[24:106, 70:78, 3] == 0).all()
    assert (cleaned[60:63, 45:48, 3] == 255).all()
    # Interior byte-identical.
    assert (cleaned[30:40, 40:60] == hair[30:40, 40:60]).all()
    # Input untouched.
    stored = np.asarray(Image.open(
        os.path.join(d, "layers/L000.png")))
    assert (stored == hair).all()


def test_clean_layer_zero_defects(tmp_path):
    arm = np.zeros((H, W, 4), dtype=np.uint8)
    arm[30:90, 40:70] = SKIN
    arm[30:90, 40] = LINE  # line edge is not fringe
    d = _result(str(tmp_path), [("arm-l", arm)])
    report = clean_edges(d, os.path.join(str(tmp_path), "proto"))
    r = report["layers"][0]
    assert r["verdict"] == "clean", format_report(report)
    assert r["defects"] == []
    assert report["summary"]["cleaned_proposals"] == 0


def test_unusable_plates_and_shapes_named(tmp_path):
    # Cycle 5206, mirror of cel-complete 5205: wrong shapes
    # crashed clean_edges, an alpha-less face read clean as a
    # full-canvas slab (and kept a pinhole as an intentional
    # gap), a thumbnail judged clean in its own coordinates,
    # duplicate names judged the duplicate twice, duplicate
    # cleaned basenames overwrote each other, and an
    # unreadable manifest wrote no report.json.
    root = str(tmp_path)

    def hair_arr():
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[20:110, 30:118] = HAIR
        arr[60:65, 60:65] = 0       # pinhole the face occupies
        arr[0:2, 0:2, :3] = (200, 30, 30)
        return arr

    def face_arr():
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[50:80, 50:80] = SKIN    # occupies the pinhole
        arr[0:2, 0:2, :3] = (200, 30, 30)
        return arr

    counter = [0]

    def case(mutate=None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        d = _result(sub, [("front hair", hair_arr()),
                          ("face", face_arr())])
        if mutate:
            with open(os.path.join(d, "manifest.json")) as f:
                man = json.load(f)
            mutate(d, man)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump(man, f)
        out = os.path.join(sub, "proto")
        return d, out, clean_edges(d, out)

    def layer_file(d, man, name):
        return os.path.join(
            d, next(l["file"] for l in man["layers"]
                    if l["name"] == name))

    def row(report, name):
        return next(r for r in report["layers"]
                    if r["name"] == name)

    # Wrong shapes beside a healthy stack: named, both judge.
    def wrong_shapes(d, man):
        man["layers"] += ["face", {"name": 7, "file": "x.png"},
                          {"file": "x.png"},
                          {"name": "neck", "file": 7}]
    _d, _o, report = case(wrong_shapes)
    text = "\n".join(report["problems"])
    for needle in ("not an object", "unusable name 7",
                   "unusable name None", "unusable file 7"):
        assert needle in text, needle
    assert row(report, "front hair")["fill_hole_px"] == 0
    assert row(report, "face")["verdict"] == "cleaned-proposal"

    # List manifest / string layers / missing manifest:
    # named problems and report.json always written.
    for i, payload in enumerate(([1, 2], {"layers": "face"})):
        sub = os.path.join(root, f"shape{i}")
        os.makedirs(sub)
        with open(os.path.join(sub, "manifest.json"), "w") as f:
            json.dump(payload, f)
        out = os.path.join(sub, "proto")
        report = clean_edges(sub, out)
        assert report["problems"] and not report["layers"]
        assert os.path.isfile(os.path.join(out, "report.json"))
    out = os.path.join(root, "missing_proto")
    report = clean_edges(os.path.join(root, "nope"), out)
    assert report["problems"]
    assert os.path.isfile(os.path.join(out, "report.json"))

    # Alpha-less face / hair: named slabs, never judged whole
    # and never occupying the pinhole as an intentional gap.
    def flat_face(d, man):
        Image.new("RGB", (W, H), SKIN[:3]).save(
            layer_file(d, man, "face"))
    _d, _o, report = case(flat_face)
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert [r["name"] for r in report["layers"]] == ["front hair"]
    assert row(report, "front hair")["fill_hole_px"] == 25

    def flat_hair(d, man):
        Image.new("RGB", (W, H), HAIR[:3]).save(
            layer_file(d, man, "front hair"))
    _d, _o, report = case(flat_hair)
    assert any("front hair:" in p and "no alpha" in p
               for p in report["problems"])
    assert [r["name"] for r in report["layers"]] == ["face"]

    # Thumbnail face listed first / thumbnail hair: named,
    # healthy layer judged on the canvas.
    def thumb_face_first(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "face"))
        man["layers"].reverse()
    _d, _o, report = case(thumb_face_first)
    assert any("face:" in p and "10x10" in p
               for p in report["problems"])
    assert row(report, "front hair")["fill_hole_px"] == 25

    def thumb_hair(d, man):
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            layer_file(d, man, "front hair"))
    _d, _o, report = case(thumb_hair)
    assert any("front hair:" in p and "10x10" in p
               for p in report["problems"])
    assert row(report, "face")["claimed_px"] == 30 * 30

    # No canvas record: named, modal plate size judges.
    _d, _o, report = case(lambda d, m: m.pop("canvas"))
    assert any("canvas is missing" in p
               for p in report["problems"])
    assert row(report, "front hair")["fill_hole_px"] == 0
    assert row(report, "face")["claimed_px"] == 30 * 30

    # Duplicate name both orders: first usable plate kept;
    # flat first + healthy duplicate judges the duplicate.
    def dup_face(d, man):
        Image.fromarray(np.zeros((H, W, 4), dtype=np.uint8)).save(
            os.path.join(d, "layers", "face2.png"))
        man["layers"].append({"name": "face",
                              "file": "layers/face2.png"})
    _d, _o, report = case(dup_face)
    assert any("duplicate" in p for p in report["problems"])
    assert row(report, "face")["claimed_px"] == 30 * 30

    def dup_flat_first(d, man):
        Image.fromarray(face_arr()).save(
            os.path.join(d, "layers", "face2.png"))
        Image.new("RGB", (W, H), SKIN[:3]).save(
            layer_file(d, man, "face"))
        man["layers"].append({"name": "face",
                              "file": "layers/face2.png"})
    _d, _o, report = case(dup_flat_first)
    assert row(report, "face")["claimed_px"] == 30 * 30
    assert row(report, "front hair")["fill_hole_px"] == 0

    # Directory where the plate should be: named once.
    def dir_face(d, man):
        path = layer_file(d, man, "face")
        os.remove(path)
        os.makedirs(path)
    _d, _o, report = case(dir_face)
    named = [p for p in report["problems"]
             if p.startswith("face:")]
    assert len(named) == 1 and "not a" in named[0]

    # Duplicate cleaned basename: both copies survive.
    sub = os.path.join(root, "basenames")
    d = os.path.join(sub, "result")
    os.makedirs(os.path.join(d, "layers", "a"))
    os.makedirs(os.path.join(d, "layers", "b"))
    Image.fromarray(face_arr()).save(
        os.path.join(d, "layers", "a", "x.png"))
    arm = np.zeros((H, W, 4), dtype=np.uint8)
    arm[20:60, 20:60] = SKIN
    arm[0:2, 0:2, :3] = (200, 30, 30)
    Image.fromarray(arm).save(os.path.join(d, "layers", "b", "x.png"))
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": [
                       {"name": "face", "file": "layers/a/x.png"},
                       {"name": "arm-l",
                        "file": "layers/b/x.png"}]}, f)
    out = os.path.join(sub, "proto")
    report = clean_edges(d, out)
    files = [r["cleaned_file"] for r in report["layers"]]
    assert len(set(files)) == 2
    assert all(os.path.isfile(os.path.join(out, f))
               for f in files)

    # CLI: problems rc 1 even when layers judged, healthy
    # rc 0, unwritable --out a clean rc 2.
    from amvcharsplit import split as partsplit
    bad, _o, _r = case(thumb_face_first)
    assert partsplit.main(["edge-clean", bad, "--out",
                           os.path.join(root, "cli_bad")]) == 1
    good, _o, _r = case()
    assert partsplit.main(["edge-clean", good, "--out",
                           os.path.join(root, "cli_good")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["edge-clean", good, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_scene_plates_skipped_and_never_hole_occupants(tmp_path):
    # Cycle 5243: scene detection was a substring skip
    # ("scene", "background"), so "prop" was judged as a
    # character piece (stored out_scene prop 41,848px got a
    # cleaned proposal), a lookalike containing "background"
    # was skipped unjudged, and scene claimed px counted as
    # hole occupants -- the full-canvas background plate made
    # every enclosed hole "occupied", so no pinhole on a
    # scene output could ever be a fill candidate.
    from amvcharsplit.edgeclean import _is_scene
    from amvcharsplit.taxonomy import CLASSES
    for name in ("background", "prop", "front background",
                 "back prop", "Background", "PROP",
                 "background piece 01", "front prop piece 02",
                 "background_inpainted"):
        assert _is_scene(name), name
    for name in ("backgroundXYZ", "propXYZ", "scenery",
                 "scene", "front hair", "face", "headwear"):
        assert not _is_scene(name), name
    # Registry pin: exactly the taxonomy scene-kind bases.
    assert {b for b, (_f, kind, _s) in CLASSES.items()
            if kind == "scene"} == {"background", "prop"}

    hair = np.zeros((H, W, 4), dtype=np.uint8)
    hair[20:110, 30:118] = HAIR
    hair[60:65, 60:65] = 0   # pinhole: only scene covers it
    hair[80:85, 90:95] = 0   # hole the face occupies
    hair[0:2, 0:2, :3] = (200, 30, 30)
    face = np.zeros((H, W, 4), dtype=np.uint8)
    face[75:90, 85:100] = SKIN
    background = np.zeros((H, W, 4), dtype=np.uint8)
    background[:, :] = (240, 240, 240, 255)  # full-canvas plate
    prop = np.zeros((H, W, 4), dtype=np.uint8)
    prop[50:75, 50:75] = (120, 90, 60, 255)  # covers the pinhole
    prop[0:2, 0:2, :3] = (200, 30, 30)      # would be a defect
    lookalike = np.zeros((H, W, 4), dtype=np.uint8)
    lookalike[115:135, 10:40] = SKIN

    d = _result(str(tmp_path), [
        ("background", background), ("prop", prop),
        ("front prop", prop.copy()),
        ("front hair", hair), ("face", face),
        ("backgroundXYZ", lookalike)])
    report = clean_edges(d, os.path.join(str(tmp_path), "proto"))
    by_name = {r["name"]: r for r in report["layers"]}
    for name in ("background", "prop", "front prop"):
        assert by_name[name]["verdict"] == "skipped-scene", name
        assert "cleaned_file" not in by_name[name]
    # Scene cover does not keep the pinhole; face cover does.
    h = by_name["front hair"]
    assert h["fill_hole_px"] == 25, format_report(report)
    occupied = [x for x in h["holes"]
                if x["verdict"] != "fill-candidate"]
    assert len(occupied) == 1
    assert occupied[0]["occupied_by_other_px"] == 25
    # The lookalike is an unknown layer: named, never judged
    # or a hole occupant (cycle 5272; it read clean before).
    assert "backgroundXYZ" not in by_name
    assert any("backgroundXYZ: unknown taxonomy class" in p
               for p in report["problems"])


def test_unknown_combined_layers_named_never_judged(tmp_path):
    # Cycle 5272, mirror of debris 5271 / pair-complete 5270:
    # unknown layers (user-combined "front hair combined",
    # bare "hair", lookalikes) were judged as sections of
    # their own -- both stored sheet combine proofs judged
    # their combined layer a cleaned proposal with
    # problems [] -- and their claimed px occupied enclosed
    # holes in real layers, keeping pinholes as intentional
    # gaps; an unknown _inpainted twin judged clean beside a
    # bare "hair", and a combined-only manifest read clean.
    root = str(tmp_path)
    counter = [0]

    def case(specs, mutate=None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        d = _result(sub, specs)
        if mutate:
            with open(os.path.join(d, "manifest.json")) as f:
                man = json.load(f)
            mutate(d, man)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump(man, f)
        out = os.path.join(sub, "proto")
        return out, clean_edges(d, out)

    def clean_arr():
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[30:90, 40:70] = SKIN
        return arr

    # Combined layer covering the hair pinhole: named, no
    # row, no cleaned copy, pinhole is a fill candidate.
    hair = np.zeros((H, W, 4), dtype=np.uint8)
    hair[20:110, 30:118] = HAIR
    hair[60:65, 60:65] = 0
    combined = np.zeros((H, W, 4), dtype=np.uint8)
    combined[50:80, 50:80] = SKIN
    combined[0:2, 0:2, :3] = (200, 30, 30)  # would be a defect
    out, report = case([("front hair", hair),
                        ("front hair combined", combined)])
    assert [r["name"] for r in report["layers"]] == ["front hair"]
    assert report["layers"][0]["fill_hole_px"] == 25
    assert any("front hair combined: unknown taxonomy class" in p
               for p in report["problems"])
    assert report["summary"]["layers_judged"] == 1
    cleaned = os.listdir(os.path.join(out, "cleaned"))
    assert cleaned == [os.path.basename(
        report["layers"][0]["cleaned_file"])]

    # Bare "hair" and its unknown _inpainted twin: both
    # named, neither judged; the healthy face still judges.
    _out, report = case([("hair", clean_arr()),
                         ("hair_inpainted", clean_arr()),
                         ("face", clean_arr())])
    assert [r["name"] for r in report["layers"]] == ["face"]
    for name in ("hair", "hair_inpainted"):
        assert any(p.startswith(f"{name}: unknown taxonomy class")
                   for p in report["problems"]), name

    # Duplicate unknown: named once, duplicate still named.
    def dup_combined(d, man):
        Image.fromarray(clean_arr()).save(
            os.path.join(d, "layers", "comb2.png"))
        man["layers"].append({"name": "front hair combined",
                              "file": "layers/comb2.png"})
    _out, report = case([("front hair combined", clean_arr()),
                         ("face", clean_arr())], dup_combined)
    unknown = [p for p in report["problems"]
               if "unknown taxonomy class" in p]
    assert len(unknown) == 1
    assert any("duplicate" in p for p in report["problems"])
    assert [r["name"] for r in report["layers"]] == ["face"]

    # Flat unknown plate: named only for its plate, never
    # twice; the healthy face still judges.
    def flat_combined(d, man):
        fname = next(l["file"] for l in man["layers"]
                     if l["name"] == "front hair combined")
        Image.new("RGB", (W, H), HAIR[:3]).save(
            os.path.join(d, fname))
    _out, report = case([("front hair combined", clean_arr()),
                         ("face", clean_arr())], flat_combined)
    assert any("front hair combined:" in p and "no alpha" in p
               for p in report["problems"])
    assert not any("unknown taxonomy class" in p
                   for p in report["problems"])
    assert [r["name"] for r in report["layers"]] == ["face"]

    # Combined-only: unknown named beside the omission,
    # nothing judged, no clean pass.
    _out, report = case([("topwear combined", clean_arr())])
    assert report["layers"] == []
    assert any("topwear combined: unknown taxonomy class" in p
               for p in report["problems"])
    assert any("no judgeable layers" in p
               for p in report["problems"])
    assert report["summary"]["clean"] == 0


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    # Cycle 5289, mirror of gate 10 / foreign-carve 5288: a
    # join under a known name judged clean in every role --
    # "face" combined_from face+neck proposed a cleaned copy
    # and occupied the hair pinhole as an intentional gap, a
    # kind-combined "topwear" judged clean, all problems [].
    # Joined layers are now named and excluded from judging
    # and hole occupancy; a single-constituent rename,
    # duplicate constituents and a non-list combined_from
    # stay clean; an unknown joined layer carries both
    # reasons and a joined _inpainted twin is named; a
    # joined-only layer names the omission; an unusable
    # joined plate is named only for its plate and a skipped
    # duplicate join only as a duplicate.
    root = str(tmp_path)
    counter = [0]

    def case(specs, mutate=None):
        counter[0] += 1
        sub = os.path.join(root, f"case{counter[0]}")
        os.makedirs(sub)
        d = _result(sub, [(name, arr) for name, arr, _x in specs])
        with open(os.path.join(d, "manifest.json")) as f:
            man = json.load(f)
        for layer, (_name, _arr, extra) in zip(man["layers"],
                                               specs):
            layer.update(extra)
        if mutate:
            mutate(d, man)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(man, f)
        out = os.path.join(sub, "proto")
        return out, clean_edges(d, out)

    def combined(report):
        return [p for p in report["problems"]
                if ": combined layer" in p]

    def hair_arr():
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[20:110, 30:118] = HAIR
        arr[60:65, 60:65] = 0       # pinhole the face covers
        arr[0:2, 0:2, :3] = (200, 30, 30)
        return arr

    def face_arr():
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[50:80, 50:80] = SKIN    # occupies the pinhole
        arr[0:2, 0:2, :3] = (200, 30, 30)
        return arr

    def clean_arr():
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[30:90, 40:70] = SKIN
        return arr

    # Joined face covering the pinhole: named, no row, no
    # cleaned copy, pinhole is a fill candidate again.
    out, report = case([
        ("front hair", hair_arr(), {}),
        ("face", face_arr(),
         {"combined_from": ["face", "neck"]})])
    assert [p.split(":")[0] for p in combined(report)] == [
        "face"]
    assert [r["name"] for r in report["layers"]] == ["front hair"]
    assert report["layers"][0]["fill_hole_px"] == 25
    assert os.listdir(os.path.join(out, "cleaned")) == [
        os.path.basename(report["layers"][0]["cleaned_file"])]

    # Kind-combined layer judges nowhere beside a healthy one.
    _out, report = case([
        ("face", clean_arr(), {}),
        ("topwear", clean_arr(), {"kind": "combined"})])
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    assert [r["name"] for r in report["layers"]] == ["face"]

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named, not judged as a section.
    _out, report = case([
        ("face", clean_arr(), {}),
        ("front hair combined", clean_arr(),
         {"combined_from": ["front hair", "back hair"]}),
        ("neck_inpainted", clean_arr(),
         {"combined_from": ["neck", "face"]})])
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "front hair combined", "neck_inpainted"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert [r["name"] for r in report["layers"]] == ["face"]

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, pinhole still occupied.
    _out, report = case([
        ("front hair", hair_arr(),
         {"combined_from": ["front hair", "front hair"]}),
        ("face", face_arr(),
         {"combined_from": ["face"], "kind": "combined"}),
        ("topwear", clean_arr(), {"combined_from": "topwear"})])
    assert report["problems"] == [], format_report(report)
    by_name = {r["name"]: r for r in report["layers"]}
    assert by_name["front hair"]["fill_hole_px"] == 0
    assert set(by_name) == {"front hair", "face", "topwear"}

    # Joined-only layer: omission named beside the join.
    _out, report = case([
        ("topwear", clean_arr(), {"kind": "combined"})])
    assert report["layers"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    assert any("no judgeable layers" in p
               for p in report["problems"])
    assert report["summary"]["clean"] == 0

    # Unusable joined plate: named for its plate only.
    def flat_face(d, man):
        fname = next(l["file"] for l in man["layers"]
                     if l["name"] == "face")
        Image.new("RGB", (W, H), SKIN[:3]).save(
            os.path.join(d, fname))
    _out, report = case([
        ("front hair", hair_arr(), {}),
        ("face", face_arr(), {"kind": "combined"})], flat_face)
    assert combined(report) == []
    assert any("face:" in p and "no alpha" in p
               for p in report["problems"])
    assert [r["name"] for r in report["layers"]] == ["front hair"]
    assert report["layers"][0]["fill_hole_px"] == 25

    # Skipped duplicate join named only as a duplicate, the
    # clean first plate still judges and occupies; joined
    # first, the clean duplicate cannot replace it.
    def dup_face(extra):
        def mutate(d, man):
            Image.fromarray(face_arr()).save(
                os.path.join(d, "layers", "face2.png"))
            man["layers"].append({"name": "face",
                                  "file": "layers/face2.png",
                                  **extra})
        return mutate
    _out, report = case(
        [("front hair", hair_arr(), {}),
         ("face", face_arr(), {})],
        dup_face({"combined_from": ["face", "neck"]}))
    assert combined(report) == []
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    by_name = {r["name"]: r for r in report["layers"]}
    assert by_name["front hair"]["fill_hole_px"] == 0
    _out, report = case(
        [("front hair", hair_arr(), {}),
         ("face", face_arr(),
          {"combined_from": ["face", "neck"]})],
        dup_face({}))
    assert [p.split(":")[0] for p in combined(report)] == [
        "face"]
    assert sum("duplicate layer name" in p
               for p in report["problems"]) == 1
    assert [r["name"] for r in report["layers"]] == ["front hair"]
    assert report["layers"][0]["fill_hole_px"] == 25


def test_apply_edge_clean_cleans_and_withholds_overlap(tmp_path):
    """Queue item 2 eighth wiring step (cycle 5309): applying
    the judge replaces a cleaned-proposal layer in place
    (fringe recoloured alpha-kept, protrusion removed,
    pinhole filled, transparent RGB cleared, manifest
    pixels/bbox refreshed), while an added notch px another
    section already claims is withheld counted, never
    double-covered.  A judge refusal (unknown joined layer)
    applies nothing.  Behind a flag, default off; sheet
    splits accept and aggregate it."""
    import inspect

    from amvcharsplit.edgeclean import apply_edge_clean
    from amvcharsplit.split import split_image, split_sheet

    hair = np.zeros((H, W, 4), dtype=np.uint8)
    hair[0:5, 0:5, :3] = (200, 30, 30)      # transparent RGB
    hair[20:110, 30:70] = HAIR
    hair[20:110, 29] = WHITE_FRINGE          # white fringe
    hair[20:110, 70] = LINE                  # line silhouette
    hair[20:110, 71] = (100, 70, 130, 160)   # semi edge, no bleed
    hair[15, 50] = HAIR                      # protrusion
    hair[20, 50] = 0                         # notch, face-claimed
    hair[60:63, 45:48] = 0                   # fillable pinhole
    face = np.zeros((H, W, 4), dtype=np.uint8)
    face[20:30, 50] = SKIN                   # claims the notch px
    face[20:60, 90:120] = SKIN

    d = _result(str(tmp_path), [("front hair", hair),
                                ("face", face)])
    summary = apply_edge_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert "front hair" in summary["cleaned_applied"]
    assert summary["withheld"]["front hair"]["reasons"][
        "added-px-claimed-by-other-layer"] >= 1
    assert summary["added_px"] >= 9          # pinhole fill
    after = np.asarray(Image.open(
        os.path.join(d, "layers/L000.png")).convert("RGBA"))
    assert (after[0:5, 0:5] == 0).all()      # transparent RGB
    assert tuple(after[50, 29, :3]) == HAIR[:3]
    assert after[50, 29, 3] == 160           # alpha kept
    assert tuple(after[50, 70]) == LINE      # line art kept
    assert after[15, 50, 3] == 0             # protrusion gone
    assert after[20, 50, 3] == 0             # notch withheld
    # Semi edge without background-bleed evidence keeps its
    # stored colour (recolour withheld counted, cycle 5309
    # guard: semi recolour spread foreign colours).
    assert tuple(after[50, 71]) == (100, 70, 130, 160)
    assert summary["withheld"]["front hair"]["reasons"][
        "semi-edge-recolour-unproven"] >= 80
    assert (after[60:63, 45:48, 3] == 255).all()  # pinhole
    man = json.load(open(os.path.join(d, "manifest.json")))
    rec = next(r for r in man["layers"]
               if r["name"] == "front hair")
    assert rec["pixels"] == int((after[..., 3] > 12).sum())
    assert rec["bbox"] == [29, 20, 72, 110]

    # Judge refusal applies nothing.
    root2 = os.path.join(str(tmp_path), "refuse")
    os.makedirs(root2)
    d2 = _result(root2, [("front hair", hair), ("face", face)])
    man_path = os.path.join(d2, "manifest.json")
    man = json.load(open(man_path))
    Image.new("RGBA", (W, H), (0, 0, 0, 0)).save(
        os.path.join(d2, "layers", "joined.png"))
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "kind": "combined"})
    json.dump(man, open(man_path, "w"))
    summary = apply_edge_clean(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    stored = np.asarray(Image.open(
        os.path.join(d2, "layers/L000.png")).convert("RGBA"))
    assert np.array_equal(stored, hair)

    assert inspect.signature(
        split_image).parameters["clean_edge"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_edge=True)
    except ValueError as e:
        raise AssertionError(f"clean_edge refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src = inspect.getsource(split_sheet)
    assert '"clean_edge"' in src
    assert 'manifest["edge_clean"]' in src


def test_apply_edge_clean_leaves_clean_and_scene(tmp_path):
    """Cycle 5309: a clean layer and a scene plate are left
    byte-identical -- the stage must not repaint a layer
    the judge found no defect on, and scene plates are
    never character pieces."""
    from amvcharsplit.edgeclean import apply_edge_clean

    arm = np.zeros((H, W, 4), dtype=np.uint8)
    arm[30:90, 40:70] = SKIN
    arm[30:90, 40] = LINE
    bg = np.zeros((H, W, 4), dtype=np.uint8)
    bg[:, :] = (200, 210, 220, 255)
    d = _result(str(tmp_path), [("arm-l", arm),
                                ("background", bg)])
    summary = apply_edge_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["cleaned_applied"] == []
    assert summary["changed"] == []
    assert summary["withheld_px"] == 0
    stored = np.asarray(Image.open(
        os.path.join(d, "layers/L000.png")).convert("RGBA"))
    assert np.array_equal(stored, arm)
    stored_bg = np.asarray(Image.open(
        os.path.join(d, "layers/L001.png")).convert("RGBA"))
    assert np.array_equal(stored_bg, bg)


def test_apply_edge_clean_withholds_fragmenting_removal(tmp_path):
    """Cycle 5309 guard: protrusion removal that severs a
    1px diagonal bridge (every bridge px has <=1 claimed
    4-neighbour, so the judge proposes removing the whole
    bridge) is withheld counted -- the piece stays one
    component instead of gaining a separate-components
    flag, as hair strand 01 / footwear-l / leg-l did on
    the stored outputs unguarded."""
    from amvcharsplit.edgeclean import apply_edge_clean

    arm = np.zeros((H, W, 4), dtype=np.uint8)
    arm[20:60, 20:60] = SKIN
    arm[80:120, 80:120] = SKIN
    for i in range(20):
        arm[60 + i, 60 + i] = SKIN   # 1px diagonal bridge
    d = _result(str(tmp_path), [("arm-l", arm)])
    summary = apply_edge_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["removed_protrusion_px"] == 0
    assert summary["withheld"]["arm-l"]["reasons"][
        "protrusion-removal-fragments-piece"] == 20
    after = np.asarray(Image.open(
        os.path.join(d, "layers/L000.png")).convert("RGBA"))
    for i in range(20):
        assert after[60 + i, 60 + i, 3] == 255


def test_apply_edge_clean_withholds_foreign_coloured_fill(tmp_path):
    """Cycle 5309 guard: notch/pinhole fill takes the nearest
    claimed colour; a hole inside a foreign cluster riding
    the layer would be filled foreign (sheet front back
    hair: 6 of 17 added px >60 from its interior median,
    new purity flag).  Far-coloured added px are withheld
    counted; own-colour pinhole fill still applies."""
    from amvcharsplit.edgeclean import apply_edge_clean

    hair = np.zeros((H, W, 4), dtype=np.uint8)
    hair[20:110, 30:110] = HAIR
    hair[50:57, 50:57] = (30, 30, 220, 255)   # foreign cluster
    hair[52:55, 52:55] = 0                    # hole inside it
    hair[80:83, 80:83] = 0                    # own-colour pinhole
    d = _result(str(tmp_path), [("front hair", hair)])
    summary = apply_edge_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["withheld"]["front hair"]["reasons"][
        "added-px-colour-unproven"] == 9
    after = np.asarray(Image.open(
        os.path.join(d, "layers/L000.png")).convert("RGBA"))
    assert (after[52:55, 52:55, 3] == 0).all()
    assert (after[80:83, 80:83, 3] == 255).all()
