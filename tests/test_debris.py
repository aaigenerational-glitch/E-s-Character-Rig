"""Audit B1: debris disposition prototype.

Fixture replicates the stored patterns: a speck and a
line-gap fragment in front hair, a detached glasses temple
(stroke part, own colour), a strand fragment touching its
parent, a leg-coloured blob riding topwear against the leg
(rehome, receiver named), an isolated ambiguous blob
(unresolved, kept visible), and a scene layer excluded.
Every pixel must be accounted for; cleaned copies lose only
rehome+drop.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.debris import format_report, judge_debris

W, H = 160, 300
SKIN = (240, 211, 195, 255)
HAIR = (87, 50, 45, 255)
CLOTH = (60, 80, 160, 255)
LEG = (200, 170, 140, 255)
DARK = (30, 30, 30, 255)
GREY = (120, 120, 120, 255)


def _png(path, blobs):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = img.load()
    for x0, y0, x1, y1, rgba in blobs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                px[x, y] = rgba
    img.save(path)


def _result(root, with_layers=True):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    specs = []
    if with_layers:
        specs = [
            ("background", [(0, 0, W, 8, GREY)], None),
            ("face", [(55, 25, 105, 90, SKIN)], None),
            # main + speck (drop) + fragment 2px below main
            # (merge-parent via line-art gap).
            ("front hair", [(45, 10, 115, 32, HAIR),
                            (10, 290, 12, 292, HAIR),
                            (45, 34, 60, 45, HAIR)], None),
            # main strand + fragment touching parent front hair.
            ("hair strand 01", [(40, 30, 48, 120, HAIR),
                                (116, 14, 124, 30, HAIR)],
             "front hair"),
            # stroke part: detached temple, own colour.
            ("glasses", [(55, 50, 105, 56, DARK),
                         (112, 50, 132, 54, DARK)], None),
            # main + leg-coloured blob against leg-l (rehome)
            # + isolated grey blob (unresolved).
            ("topwear", [(45, 110, 115, 190, CLOTH),
                         (90, 195, 110, 215, LEG),
                         (10, 120, 25, 140, GREY)], None),
            ("leg-l", [(55, 190, 90, 290, LEG)], None),
        ]
    layers = []
    for i, (name, blobs, parent) in enumerate(specs):
        fname = f"layers/L{i:03d}_{name}.png"
        _png(os.path.join(d, fname), blobs)
        layers.append({"name": name, "file": fname, "pixels": 0,
                       "bbox": [0, 0, W, H], "parent": parent,
                       "pivot": [80.0, 90.0], "z": 10,
                       "kind": "cutout", "in_composite": True})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "face_box": [50, 20, 110, 90],
                   "layers": layers, "warnings": []}, f)
    return d


def test_every_detached_component_gets_a_destination(tmp_path):
    d = _result(str(tmp_path))
    out = os.path.join(str(tmp_path), "proto")
    report = judge_debris(d, out)
    assert report["problems"] == []
    assert report["excluded"] == {"inpainted": 0, "scene": 1}
    view = report["views"][0]
    rows = {r["name"]: r for r in view["layers"]}
    assert "background" not in rows
    for row in rows.values():
        assert row["accounting_ok"]
        # Cleaned loses only rehome + drop; unresolved stays.
        assert row["cleaned_px"] == row["claimed_px"] \
            - row["disposition_px"]["rehome"] \
            - row["disposition_px"]["drop-debris"]
    fh = rows["front hair"]["disposition_px"]
    assert fh["keep-main"] == 70 * 22
    assert fh["drop-debris"] == 4
    assert fh["merge-parent"] == 15 * 11
    strand = rows["hair strand 01"]["disposition_px"]
    assert strand["merge-parent"] == 8 * 16
    glasses = rows["glasses"]["disposition_px"]
    assert glasses["keep-secondary"] == 20 * 4
    top = rows["topwear"]["disposition_px"]
    assert top["rehome"] == 20 * 20
    assert top["unresolved"] == 15 * 20
    # Receiver named in ledger + summary + additions PNG.
    rehome = [i for i in view["ledger"]
              if i["disposition"] == "rehome"]
    assert len(rehome) == 1
    assert rehome[0]["layer"] == "topwear"
    assert rehome[0]["receiver"] == "leg-l"
    assert view["receivers"] == [
        {"receiver": "leg-l", "px": 400, "donors": {"topwear": 400}}]
    assert os.path.exists(
        os.path.join(out, "rehomed", "leg-l_additions.png"))
    assert os.path.exists(
        os.path.join(out, "single_debris_composite.png"))
    assert os.path.exists(os.path.join(out, "cleaned"))
    assert "rehome -> leg-l" in format_report(report)


def test_no_layers_is_named_problem(tmp_path):
    d = _result(str(tmp_path), with_layers=False)
    report = judge_debris(d, os.path.join(str(tmp_path), "p"))
    assert report["views"] == []
    assert any("no judgeable layers" in p for p in report["problems"])


def test_unusable_plates_and_shapes_are_named_not_judged(tmp_path):
    """Loop cycle 5196 (mirror of 5184/5188/5189): wrong-shape
    manifest/layers/layer crashed the judge, a nameless layer
    was judged clean as "?", an alpha-less plate read as one
    clean full-canvas keep-main mass, and a wrong-size
    thumbnail listed first set the view shape so the healthy
    layers were skipped.  Unusable plates are named problems,
    neither judged nor receivers; healthy layers still judge;
    cleaned copies never overwrite on a shared basename."""
    from amvcharsplit import split as partsplit

    root = str(tmp_path)
    face = {"name": "face", "file": "layers/face.png",
            "parent": None}
    hair = {"name": "front hair", "file": "layers/hair.png",
            "parent": None}
    canvas = {"width": W, "height": H}

    def case(name, manifest, files):
        d = os.path.join(root, name)
        os.makedirs(os.path.join(d, "layers"), exist_ok=True)
        for fname, img in files.items():
            path = os.path.join(d, fname)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if img == "DIR":
                os.makedirs(path, exist_ok=True)
            elif isinstance(img, bytes):
                with open(path, "wb") as f:
                    f.write(img)
            else:
                img.save(path)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        return d, judge_debris(d, os.path.join(root, name + "_out"))

    def plate(blobs, size=(W, H)):
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        px = img.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba
        return img

    good = {"layers/face.png": plate([(10, 10, 50, 50, SKIN)]),
            "layers/hair.png": plate([(10, 5, 50, 15, HAIR)])}
    thumb = plate([(0, 0, 10, 5, HAIR)], size=(10, 10))

    def judged(report):
        return [row["name"] for view in report["views"]
                for row in view["layers"]]

    # Wrong shapes: named, nothing crashes, healthy still judges.
    for name, manifest, needle in [
            ("list_manifest", [face], "not a JSON object"),
            ("string_layers", {"canvas": canvas, "layers": "face"},
             "layers is not a list"),
            ("string_layer",
             {"canvas": canvas, "layers": ["face", hair]},
             "not an object"),
            ("int_name", {"canvas": canvas, "layers": [
                {"name": 7, "file": "layers/face.png"}, hair]},
             "unusable name 7"),
            ("nameless", {"canvas": canvas, "layers": [
                {"file": "layers/face.png"}, hair]},
             "unusable name None"),
            ("int_file", {"canvas": canvas, "layers": [
                {"name": "face", "file": 7}, hair]},
             "unusable file 7"),
            ("int_parent", {"canvas": canvas, "layers": [
                dict(face, parent=7), hair]},
             "unusable parent 7")]:
        _d, report = case(name, manifest, good)
        assert any(needle in p for p in report["problems"]), \
            (name, report["problems"])
        assert "?" not in judged(report)
    _d, report = case("string_layer2",
                      {"canvas": canvas, "layers": ["face", hair]},
                      good)
    assert judged(report) == ["front hair"]

    # Unusable plates: named, excluded, healthy layer judges.
    for name, layers, files, needle in [
            ("no_alpha", [face, hair],
             {"layers/face.png": Image.new("RGB", (W, H), SKIN[:3]),
              "layers/hair.png": good["layers/hair.png"]},
             "no alpha channel"),
            ("thumb_first", [hair, face],
             {"layers/hair.png": thumb,
              "layers/face.png": good["layers/face.png"]},
             "not the 160x300 canvas"),
            ("dir_file", [face, hair],
             {"layers/face.png": "DIR",
              "layers/hair.png": good["layers/hair.png"]},
             "not a regular file"),
            ("corrupt", [face, hair],
             {"layers/face.png": b"not a png",
              "layers/hair.png": good["layers/hair.png"]},
             "unreadable")]:
        _d, report = case(name, {"canvas": canvas,
                                 "layers": layers}, files)
        assert any(needle in p for p in report["problems"]), \
            (name, report["problems"])
        assert len(judged(report)) == 1, (name, judged(report))
    # The thumbnail-first case judges the healthy face, not
    # the thumbnail in its own coordinates.
    _d, report = case("thumb_first2",
                      {"canvas": canvas, "layers": [hair, face]},
                      {"layers/hair.png": thumb,
                       "layers/face.png": good["layers/face.png"]})
    assert judged(report) == ["face"]

    # No usable canvas: named, modal plate size still excludes
    # the thumbnail.
    _d, report = case("no_canvas",
                      {"layers": [hair, face]},
                      {"layers/hair.png": thumb,
                       "layers/face.png": good["layers/face.png"]})
    assert any("canvas is missing or unusable" in p
               for p in report["problems"])
    assert judged(report) == ["face"]

    # Shared basename: both cleaned copies survive, named in rows.
    d, report = case("dup_basename",
                     {"canvas": canvas, "layers": [
                         {"name": "face", "file": "layers/a/x.png"},
                         {"name": "front hair",
                          "file": "layers/b/x.png"}]},
                     {"layers/a/x.png": good["layers/face.png"],
                      "layers/b/x.png": good["layers/hair.png"]})
    assert report["problems"] == []
    cleaned = sorted(os.listdir(os.path.join(
        root, "dup_basename_out", "cleaned")))
    assert cleaned == ["x.png", "x_2.png"]
    rows = {r["name"]: r for v in report["views"]
            for r in v["layers"]}
    assert rows["face"]["cleaned_file"] == "x.png"
    assert rows["front hair"]["cleaned_file"] == "x_2.png"

    # CLI: problems are rc 1 even when layers judged, healthy
    # rc 0, unwritable --out a clean rc 2.
    bad, _r = case("cli_bad", {"canvas": canvas,
                               "layers": [face, hair]},
                   {"layers/face.png":
                    Image.new("RGB", (W, H), SKIN[:3]),
                    "layers/hair.png": good["layers/hair.png"]})
    assert partsplit.main(["debris", bad, "--out",
                           os.path.join(root, "cli_bad_out")]) == 1
    assert partsplit.main(["debris", d, "--out",
                           os.path.join(root, "cli_good_out")]) == 0
    blocker = os.path.join(root, "blocker")
    with open(blocker, "w") as f:
        f.write("x")
    assert partsplit.main(["debris", d, "--out",
                           os.path.join(blocker, "out")]) == 2


def test_parent_reference_resolves_through_taxonomy(tmp_path):
    """Loop cycle 5254 (mirror of aeplan 5250): the merge
    target matched the recorded parent by exact spelling, so
    a strand fragment touching its parent recorded as
    "Front Hair" for the emitted "front hair" stayed
    unresolved instead of merge-parent.  A lookalike parent
    and an ambiguous one (both spellings shipped) still
    merge nowhere -- never guessed."""
    def case(root, specs):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (name, blobs, parent) in enumerate(specs):
            fname = f"layers/L{i:03d}.png"
            _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "parent": parent})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers}, f)
        report = judge_debris(d, os.path.join(root, "proto"))
        assert report["problems"] == []
        return {r["name"]: r for v in report["views"]
                for r in v["layers"]}

    strand = ("hair strand 01",
              [(40, 30, 48, 120, HAIR),
               (116, 14, 124, 30, HAIR)], None)
    hair = ("front hair", [(45, 10, 115, 32, HAIR)], None)
    # Variant-spelled parent: fragment merges into it.
    rows = case(os.path.join(str(tmp_path), "variant"),
                [hair, (strand[0], strand[1], "Front Hair")])
    disp = rows["hair strand 01"]["disposition_px"]
    assert disp["merge-parent"] == 8 * 16
    assert disp["unresolved"] == 0
    # Lookalike parent names no emitted section: unresolved.
    rows = case(os.path.join(str(tmp_path), "lookalike"),
                [hair, (strand[0], strand[1],
                        "front hair combined")])
    disp = rows["hair strand 01"]["disposition_px"]
    assert disp["merge-parent"] == 0
    assert disp["unresolved"] == 8 * 16
    # Both spellings shipped, parent in a third: ambiguous,
    # never guessed into either mass.
    rows = case(os.path.join(str(tmp_path), "ambiguous"),
                [hair,
                 ("Front Hair", [(45, 250, 115, 272, HAIR)],
                  None),
                 (strand[0], strand[1], "FRONT HAIR")])
    disp = rows["hair strand 01"]["disposition_px"]
    assert disp["merge-parent"] == 0
    assert disp["unresolved"] == 8 * 16


def test_unknown_combined_layers_named_never_judged(tmp_path):
    """Loop cycle 5271 (mirror of pair-complete 5270 /
    foreign-carve 5269): an unknown layer (user-combined
    "front hair combined", bare "hair", lookalikes) parses
    viewless with no family, so it invented a single view
    beside the sheet's real views and was judged there with
    problems [] -- both stored sheet combine proofs carried
    that view, its fragment merge-parented into itself.  Two
    unknown layers merge-parented into each other (both
    bases None read as same-base), a foreign mass inside an
    unknown layer rehomed out of a joined piece, an unknown
    _inpainted twin was silently counted as a routine
    excluded twin, and a combined-only manifest read
    problems [] beside the invented view.  Unknown layers
    (twins included) are now named problems on the usable
    plate only, join no view, and are never judged, a
    neighbour, a rehome receiver or a merge target."""
    def case(root, specs, canvas=True):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (name, blobs) in enumerate(specs):
            fname = f"layers/L{i:03d}.png"
            if blobs == "FLAT":
                Image.new("RGB", (W, H), HAIR[:3]).save(
                    os.path.join(d, fname))
            else:
                _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "parent": None})
        manifest = {"layers": layers}
        if canvas:
            manifest["canvas"] = {"width": W, "height": H}
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        out = os.path.join(root, "proto")
        return judge_debris(d, out), out

    def rows(report):
        return {r["name"]: r for v in report["views"]
                for r in v["layers"]}

    def unknown(report, name):
        return [p for p in report["problems"]
                if p.startswith(f"{name}: unknown taxonomy")]

    hair = ("front hair", [(45, 10, 115, 32, HAIR)])
    combined = ("front hair combined",
                [(45, 10, 115, 32, HAIR),
                 (116, 14, 124, 30, HAIR)])
    # Combined beside a healthy layer: named, no invented
    # view, healthy dispositions unchanged, no cleaned copy.
    report, out = case(os.path.join(str(tmp_path), "combined"),
                       [hair, combined])
    assert len(unknown(report, "front hair combined")) == 1
    assert [v["view"] for v in report["views"]] == [None]
    assert list(rows(report)) == ["front hair"]
    assert rows(report)["front hair"]["disposition_px"][
        "keep-main"] == 70 * 22
    assert sorted(os.listdir(os.path.join(out, "cleaned"))) == \
        ["L000.png"]
    # Two unknowns never merge-parent into each other.
    report, _out = case(
        os.path.join(str(tmp_path), "two_unknown"),
        [("front hair combined", [(45, 10, 115, 32, HAIR)]),
         ("hair combined", [(40, 100, 48, 190, HAIR),
                            (116, 14, 124, 30, HAIR)])])
    assert len(unknown(report, "front hair combined")) == 1
    assert len(unknown(report, "hair combined")) == 1
    assert report["views"] == []
    assert any("no judgeable layers" in p
               for p in report["problems"])
    # A foreign mass inside an unknown layer rehomes nowhere.
    report, _out = case(
        os.path.join(str(tmp_path), "unknown_donor"),
        [("front hair combined", [(45, 10, 115, 32, HAIR),
                                  (90, 195, 110, 215, LEG)]),
         ("leg-l", [(55, 190, 90, 290, LEG)])])
    assert len(unknown(report, "front hair combined")) == 1
    assert list(rows(report)) == ["leg-l"]
    assert report["views"][0]["receivers"] == []
    # Bare "hair" and an unknown twin are named too; the twin
    # is not counted as a routine excluded completion.
    report, _out = case(
        os.path.join(str(tmp_path), "bare_twin"),
        [hair, ("hair", [(45, 100, 115, 122, HAIR)]),
         ("front hair combined_inpainted",
          [(45, 200, 115, 222, HAIR)])])
    assert len(unknown(report, "hair")) == 1
    assert len(unknown(report,
                       "front hair combined_inpainted")) == 1
    assert report["excluded"] == {"inpainted": 0, "scene": 0}
    assert list(rows(report)) == ["front hair"]
    # Duplicate unknown named once; combined-only names the
    # unknown AND the omission.
    report, _out = case(os.path.join(str(tmp_path), "dup"),
                        [combined, combined])
    assert len(unknown(report, "front hair combined")) == 1
    assert report["views"] == []
    report, _out = case(os.path.join(str(tmp_path), "only"),
                        [("topwear combined",
                          [(45, 110, 115, 190, HAIR)])])
    assert len(unknown(report, "topwear combined")) == 1
    assert any("no judgeable layers" in p
               for p in report["problems"])
    # Unusable unknown plate named only for its plate.
    report, _out = case(os.path.join(str(tmp_path), "flat"),
                        [hair, ("front hair combined", "FLAT")])
    assert unknown(report, "front hair combined") == []
    assert any("no alpha channel" in p
               for p in report["problems"])
    assert list(rows(report)) == ["front hair"]


def test_known_name_joined_pieces_are_named_not_used(tmp_path):
    """Cycle 5289 (mirror of gate 10 / foreign-carve 5288):
    a join under a known name judged clean in every role --
    "front hair" combined_from front+back hair judged with
    its fragment merge-parented, a kind-combined "leg-l"
    received a 400px rehome, a joined parent merge-parented
    a strand fragment and a joined _inpainted twin counted
    as a routine exclusion, all problems [].  Joined layers
    are now named and excluded from every role (judged,
    neighbour, receiver, merge target, view); a
    single-constituent rename, duplicate constituents and a
    non-list combined_from stay clean; an unknown joined
    layer carries both reasons; a joined-only layer names
    the omission; an unusable joined plate is named only
    for its plate and a duplicate join once, while a clean
    layer sharing the name still judges."""
    def case(root, specs):
        d = os.path.join(root, "result")
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (name, blobs, extra) in enumerate(specs):
            fname = f"layers/L{i:03d}.png"
            if blobs == "FLAT":
                Image.new("RGB", (W, H), HAIR[:3]).save(
                    os.path.join(d, fname))
            else:
                _png(os.path.join(d, fname), blobs)
            layers.append({"name": name, "file": fname,
                           "parent": None, **extra})
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"canvas": {"width": W, "height": H},
                       "layers": layers}, f)
        out = os.path.join(root, "proto")
        return judge_debris(d, out), out

    def rows(report):
        return {r["name"]: r for v in report["views"]
                for r in v["layers"]}

    def combined(report):
        return [p for p in report["problems"]
                if ": combined layer" in p]

    hair = ("front hair", [(45, 10, 115, 32, HAIR),
                           (45, 34, 60, 45, HAIR)], {})
    top = ("topwear", [(45, 110, 115, 190, CLOTH),
                       (90, 195, 110, 215, LEG)], {})
    leg = ("leg-l", [(55, 190, 90, 290, LEG)], {})

    # Joined layer judged nowhere; healthy rehome still works
    # and no cleaned copy is written for the joined piece.
    report, out = case(os.path.join(str(tmp_path), "joined"),
                       [(hair[0], hair[1],
                         {"combined_from":
                          ["front hair", "back hair"]}),
                        top, leg])
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    assert set(rows(report)) == {"topwear", "leg-l"}
    assert rows(report)["topwear"]["disposition_px"][
        "rehome"] == 400
    assert sorted(os.listdir(os.path.join(out, "cleaned"))) == \
        ["L001.png", "L002.png"]

    # Kind-combined receiver receives nothing: the leg blob
    # stays unresolved instead of rehoming into a join.
    report, _out = case(os.path.join(str(tmp_path), "receiver"),
                        [top, (leg[0], leg[1],
                               {"kind": "combined"})])
    assert [p.split(":")[0] for p in combined(report)] == [
        "leg-l"]
    assert list(rows(report)) == ["topwear"]
    disp = rows(report)["topwear"]["disposition_px"]
    assert disp["rehome"] == 0 and disp["unresolved"] == 400
    assert report["views"][0]["receivers"] == []

    # Joined merge target: a strand fragment touching its
    # joined parent merges nowhere.
    strand = ("hair strand 01",
              [(40, 30, 48, 120, HAIR),
               (116, 14, 124, 30, HAIR)],
              {"parent": "front hair"})
    report, _out = case(
        os.path.join(str(tmp_path), "merge_target"),
        [(hair[0], [(45, 10, 115, 32, HAIR)],
          {"combined_from": ["front hair", "back hair"]}),
         strand])
    assert [p.split(":")[0] for p in combined(report)] == [
        "front hair"]
    disp = rows(report)["hair strand 01"]["disposition_px"]
    assert disp["merge-parent"] == 0
    assert disp["unresolved"] == 8 * 16

    # Joined back-view layer invents no back view.
    report, _out = case(
        os.path.join(str(tmp_path), "back_view"),
        [hair, ("back topwear", [(45, 110, 115, 190, CLOTH)],
                {"combined_from": ["topwear", "bottomwear"]})])
    assert [p.split(":")[0] for p in combined(report)] == [
        "back topwear"]
    assert [v["view"] for v in report["views"]] == [None]
    assert list(rows(report)) == ["front hair"]

    # Unknown joined layer carries both reasons; a joined
    # _inpainted twin is named, not a routine exclusion.
    report, _out = case(
        os.path.join(str(tmp_path), "unknown_twin"),
        [hair,
         ("front hair combined", [(45, 100, 115, 122, HAIR)],
          {"combined_from": ["front hair", "back hair"]}),
         ("face_inpainted", [(55, 200, 105, 265, SKIN)],
          {"combined_from": ["face", "neck"]})])
    assert sorted(p.split(":")[0] for p in combined(report)) == [
        "face_inpainted", "front hair combined"]
    assert sum("front hair combined: unknown taxonomy class"
               in p for p in report["problems"]) == 1
    assert report["excluded"] == {"inpainted": 0, "scene": 0}
    assert list(rows(report)) == ["front hair"]

    # Clean spellings: single-constituent rename (also under
    # kind combined), duplicate constituents, non-list
    # combined_from -- no problem, rehome still lands.
    report, _out = case(
        os.path.join(str(tmp_path), "clean"),
        [(hair[0], hair[1],
          {"combined_from": ["front hair"],
           "kind": "combined"}),
         (top[0], top[1],
          {"combined_from": ["topwear", "topwear"]}),
         (leg[0], leg[1], {"combined_from": "leg-l"})])
    assert report["problems"] == [], format_report(report)
    assert rows(report)["topwear"]["disposition_px"][
        "rehome"] == 400

    # Joined-only layer: omission named beside the join.
    report, _out = case(
        os.path.join(str(tmp_path), "only"),
        [(top[0], top[1], {"kind": "combined"})])
    assert report["views"] == []
    assert [p.split(":")[0] for p in combined(report)] == [
        "topwear"]
    assert any("no judgeable layers" in p
               for p in report["problems"])

    # Unusable joined plate: named for its plate only.
    report, _out = case(
        os.path.join(str(tmp_path), "flat"),
        [top, leg, (hair[0], "FLAT", {"kind": "combined"})])
    assert combined(report) == []
    assert any("front hair:" in p and "no alpha channel" in p
               for p in report["problems"])
    assert set(rows(report)) == {"topwear", "leg-l"}

    # Duplicate join named once; a clean layer sharing the
    # joined name still judges beside it.
    joined_hair = (hair[0], hair[1],
                   {"combined_from": ["front hair", "back hair"]})
    report, _out = case(os.path.join(str(tmp_path), "dup"),
                        [joined_hair, joined_hair])
    assert len(combined(report)) == 1
    assert report["views"] == []
    report, _out = case(os.path.join(str(tmp_path), "clean_dup"),
                        [hair, joined_hair])
    assert len(combined(report)) == 1
    assert list(rows(report)) == ["front hair"]
    assert rows(report)["front hair"]["disposition_px"][
        "keep-main"] == 70 * 22


def test_apply_debris_clean_rehomes_and_drops_in_place(tmp_path):
    """Queue item 2 first wiring step (cycle 5301): applying
    the judge to the written layers moves the leg-coloured
    blob out of topwear into leg-l, drops the front-hair
    speck, and leaves merge-parent/unresolved pixels visible
    in their donors; a judge refusal (unknown joined layer)
    applies nothing."""
    import inspect

    from amvcharsplit.debris import apply_debris_clean
    from amvcharsplit.split import main, split_image

    def claimed(d, name):
        man = json.load(open(os.path.join(d, "manifest.json")))
        rec = next(r for r in man["layers"] if r["name"] == name)
        img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
        return sum(1 for a in img.getchannel("A").getdata()
                   if a > 12), img

    d = _result(str(tmp_path))
    before = {n: claimed(d, n)[0] for n in
              ("front hair", "topwear", "leg-l", "glasses")}
    summary = apply_debris_clean(d)
    assert summary["applied"] and summary["problems"] == []
    assert summary["rehomed_px"] == 400
    assert summary["added_px"] == 400
    assert summary["overlap_skipped_px"] == 0
    assert summary["dropped_px"] == 4
    assert summary["unresolved_px"] == 15 * 20
    assert summary["receivers"]["leg-l"]["donors"] == {
        "topwear": 400}
    # Donor loses only rehome (unresolved grey blob stays),
    # receiver gains the blob in its own territory, speck
    # gone, merge-parent fragment and glasses untouched.
    assert claimed(d, "topwear")[0] == before["topwear"] - 400
    leg_px, leg_img = claimed(d, "leg-l")
    assert leg_px == before["leg-l"] + 400
    assert leg_img.getpixel((100, 205)) == LEG
    assert claimed(d, "front hair")[0] == before["front hair"] - 4
    assert claimed(d, "glasses")[0] == before["glasses"]
    # Manifest describes the shipped files after the clean.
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
         [(0, 250, 20, 270, HAIR)])
    man["layers"].append({
        "name": "front hair combined",
        "file": "layers/joined.png", "pixels": 400,
        "bbox": [0, 250, 20, 270], "parent": None,
        "pivot": [80.0, 90.0], "z": 10, "kind": "combined",
        "in_composite": True})
    json.dump(man, open(man_path, "w"))
    top_before = claimed(d2, "topwear")[0]
    summary = apply_debris_clean(d2)
    assert not summary["applied"]
    assert any("front hair combined" in p
               for p in summary["problems"])
    assert claimed(d2, "topwear")[0] == top_before

    # Behind a flag, default off, CLI exposes it.
    assert inspect.signature(
        split_image).parameters["clean_debris"].default is False
    try:
        main(["split", "--help"])
        raise AssertionError("argparse --help must exit")
    except SystemExit as e:
        assert e.code == 0


def test_own_colour_fragment_never_rehomes(tmp_path):
    """Cycle 5301 guard: a detached front-hair fragment whose
    colour is already own-colour (dist <=60 to donor) but
    closer to the glasses median stays in front
    hair -- it is a piece of its own section, and rehoming
    it polluted the schoolgirl glasses/neck crops."""
    d = os.path.join(str(tmp_path), "own")
    os.makedirs(os.path.join(d, "layers"))
    specs = [
        ("front hair", [(45, 10, 115, 32, HAIR),
                        (110, 40, 122, 79, (45, 35, 35, 255))]),
        ("glasses", [(55, 50, 115, 56, DARK)]),
        ("face", [(55, 25, 105, 90, SKIN)]),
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
                   "layers": layers, "warnings": []}, f)
    report = judge_debris(d, os.path.join(str(tmp_path), "out"))
    rows = {r["name"]: r for r in report["views"][0]["layers"]}
    assert rows["front hair"]["disposition_px"]["rehome"] == 0
    # Kept in its own section (large second mass), never
    # rehomed into glasses.
    assert rows["front hair"]["disposition_px"][
        "keep-secondary"] == 12 * 39


def test_sheet_split_accepts_clean_debris(tmp_path):
    """Cycle 5302: --clean-debris claimed to flow through sheet
    per-view splits (5301) but split_sheet's option allowlist
    rejected it, so a sheet --clean-debris split died in
    preflight. Valid sheet options must pass preflight (missing
    input is then the error); bogus options still refuse."""
    from amvcharsplit import split as partsplit
    try:
        partsplit.split_sheet("/nonexistent.png", str(tmp_path / "o"),
                              clean_debris=True)
    except ValueError as e:
        raise AssertionError(f"clean_debris refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    try:
        partsplit.split_sheet("/nonexistent.png", str(tmp_path / "o2"),
                              bogus_option=1)
    except ValueError:
        pass
    else:
        raise AssertionError("bogus sheet option should refuse")
    # Wiring pin: sheet manifest aggregates per-view debris.
    import inspect
    src = inspect.getsource(partsplit.split_sheet)
    assert '"clean_debris"' in src
    assert 'manifest["debris_clean"]' in src
