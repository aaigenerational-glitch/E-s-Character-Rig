"""AE import plan/report (audit A12): nothing silently skipped.

Fixture replicates the stored sheet manifest's failure pattern --
empty 0px sections, parents naming layers that were never emitted --
plus duplicate names (the old JSX name-keyed dict dropped one),
missing files, cyclic parents and an _inpainted twin.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.aeplan import (FAMILY_LABELS, PROBLEM_LABEL,
                                 check_result_dir, format_report,
                                 plan_import)


def _rec(id, name, pixels=100, parent=None, z=10, **kw):
    rec = {"id": id, "name": name, "file": f"layers/{id}.png",
           "pixels": pixels, "parent": parent, "z": z,
           "pivot": [10, 10], "in_composite": True}
    rec.update(kw)
    return rec


def _write_png(path, size=(100, 100), mode="RGBA"):
    """A real layer plate: ae-check inspects layer files since
    cycle 5184, so b"png" fixtures no longer read clean."""
    from PIL import Image
    Image.new(mode, size, (255, 0, 0, 255) if mode == "RGBA"
              else (255, 0, 0)).save(path)


def _manifest():
    return {"layers": [
        _rec("L001", "back hair", z=20),
        _rec("L002", "side back hair piece 01", pixels=0, z=21),
        _rec("L003", "face", z=40),
        _rec("L004", "iris-l (full circle)", parent="eyewhite-l", z=50),
        _rec("L005", "hair strand 01", parent="back hair", z=60),
        _rec("L006", "hair strand 01", parent="back hair", z=61),
        _rec("L007", "topwear", z=30),
        _rec("L008", "topwear_inpainted", z=29, in_composite=False),
        _rec("L009", "neck", parent="topwear", z=35),
        _rec("L010", "glasses", parent="glasses", z=55),
    ], "composite_order": ["back hair", "topwear", "neck", "face",
                           "iris-l (full circle)", "hair strand 01",
                           "glasses", "ghost layer"]}


def test_nothing_silently_skipped():
    plan = plan_import(_manifest(),
                       file_exists=lambda rel: rel != "layers/L009.png")
    names = [p["ae_name"] for p in plan["layers"]]
    # missing-file neck is the only unplanned layer, and it is named
    assert "neck" not in names
    assert len(names) == 9
    text = "\n".join(plan["problems"])
    assert "missing file for layer 'neck'" in text
    assert "empty layer (0 px)" in text
    assert "parent 'eyewhite-l' is not in the manifest" in text
    assert "duplicate layer name 'hair strand 01'" in text
    assert "parent is itself" in text
    assert "composite_order names unknown layer 'ghost layer'" in text


def test_duplicate_names_disambiguated_not_dropped():
    plan = plan_import(_manifest())
    strands = [p for p in plan["layers"] if p["name"] == "hair strand 01"]
    assert [p["ae_name"] for p in strands] == \
        ["hair strand 01", "hair strand 01 [L006]"]
    assert all(p["parent"] == "back hair" for p in strands)


def test_labels_by_family_and_problem_red():
    plan = plan_import(_manifest())
    by_name = {p["ae_name"]: p for p in plan["layers"]}
    assert by_name["back hair"]["label"] == FAMILY_LABELS["hair"]
    assert by_name["face"]["label"] == FAMILY_LABELS["skin"]
    assert by_name["topwear"]["label"] == FAMILY_LABELS["topwear"]
    assert by_name["side back hair piece 01"]["label"] == PROBLEM_LABEL


def test_composite_order_then_rest_by_z_and_twin_disabled():
    plan = plan_import(_manifest())
    names = [p["ae_name"] for p in plan["layers"]]
    assert names[:6] == ["back hair", "topwear", "neck", "face",
                         "iris-l (full circle)", "hair strand 01"]
    twin = [p for p in plan["layers"]
            if p["name"] == "topwear_inpainted"][0]
    assert twin["enabled"] is False
    assert all(p["enabled"] for p in plan["layers"] if p is not twin)


def test_cyclic_parents_reported_and_dropped():
    man = {"layers": [_rec("L1", "face", parent="neck"),
                      _rec("L2", "neck", parent="face")]}
    plan = plan_import(man)
    assert any("cyclic parent chain" in p for p in plan["problems"])
    # one link is broken, leaving a valid chain -- not both dropped
    assert sum(p["parent"] is None for p in plan["layers"]) == 1


def test_clean_manifest_reports_no_problems():
    man = {"layers": [_rec("L1", "back hair", z=20),
                      _rec("L2", "face", parent="back hair", z=40)]}
    plan = plan_import(man)
    assert plan["problems"] == []
    assert "no problems" in format_report(plan, 2)


def test_check_result_dir_includes_unassigned_rig_parts(tmp_path):
    man = {"canvas": {"width": 100, "height": 100},
           "layers": [_rec("L1", "face"), _rec("L2", "skirt", z=30)]}
    (tmp_path / "layers").mkdir()
    _write_png(tmp_path / "layers" / "L1.png")
    _write_png(tmp_path / "layers" / "L2.png")
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "rig.json").write_text(json.dumps({
        "parts": [{"layer": "face"}, {"layer": "skirt"}],
        "pins": [], "unassigned": ["skirt"]}))
    report, n = check_result_dir(str(tmp_path))
    assert n == 1
    assert "rig part 'skirt' is unassigned" in report


def test_check_result_dir_flags_stale_rig(tmp_path):
    # Loop cycle 5165: rig.json snapshots the layer set. After a
    # combine (or a re-split into the same folder) it named removed
    # layers -- whose PNGs still exist, so the AE rig builder
    # silently imported the pre-combine character -- and ae-check
    # said nothing. build_rig emits one part per manifest layer,
    # so any divergence is staleness.
    man = {"canvas": {"width": 100, "height": 100},
           "layers": [_rec("L1", "face"),
                      _rec("L2", "arms combined", z=30)]}
    (tmp_path / "layers").mkdir()
    _write_png(tmp_path / "layers" / "L1.png")
    _write_png(tmp_path / "layers" / "L2.png")
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "rig.json").write_text(json.dumps({
        "parts": [{"layer": "face"}, {"layer": "arm-l"},
                  {"layer": "arm-r"}],
        "pins": [{"layer": "arm-l", "pins": []}],
        "unassigned": ["arm-r"]}))
    report, n = check_result_dir(str(tmp_path))
    # one stale problem per removed name (sources merged, not
    # triple-counted across parts/pins/unassigned) + the merged
    # layer missing from the rig; no unassigned double-report for
    # a name that is not even a layer any more
    assert report.count("rig.json is stale") == 3, report
    assert "'arm-l' appears in rig parts/pins" in report
    assert "'arm-r' appears in rig parts/unassigned" in report
    assert "manifest layer 'arms combined' has no rig part" in report
    assert "is unassigned" not in report


def test_jsx_importers_pin_stack_order_explicitly():
    """Cycle 5163: the Panel/CEP importers added layers in reverse
    manifest order while the Rig importer added back-to-front --
    under any single layers.add() placement semantics one path
    stacked the character inside-out, and both ignored
    composite_order (where late-carve layers are inserted, while
    man.layers only appends them). All three JSX importers now
    pin the stack with moveToBeginning() in back-to-front order,
    which leaves the frontmost layer on top whatever add() does;
    the manifest importers mirror plan_import's order
    (composite_order first, remaining layers by z)."""
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    panel = open(os.path.join(root, "AMVCharSplit_Panel.jsx")).read()
    host = open(os.path.join(
        root, "cep-extension", "host", "CharSplit_Host.jsx")).read()
    rig = open(os.path.join(root, "AMVCharSplit_Rig.jsx")).read()
    for src in (panel, host):
        assert "man.composite_order" in src
        assert "moveToBeginning()" in src
        # the old reverse-manifest add loop is gone
        assert "man.layers.length - 1; i >= 0" not in src
    assert "partStack[si].moveToBeginning()" in rig
    # the order being pinned: a late-carve layer appended to
    # man.layers but inserted into composite_order stacks where
    # composite_order puts it, not on top of everything
    man = {"layers": [_rec("L1", "back hair", z=20),
                      _rec("L2", "face", z=40),
                      _rec("L3", "front hair", z=90),
                      _rec("L4", "neck", z=30)],
           "composite_order": ["back hair", "neck", "face",
                               "front hair"]}
    names = [p["name"] for p in plan_import(man)["layers"]]
    assert names == ["back hair", "neck", "face", "front hair"]


def test_ae_backend_calls_verify_success_markers(tmp_path, capsys):
    """Cycle 5167: csGenerate/csCombine (CEP host) and the Panel's
    Make Layers judged success by manifest.json existing. Combine
    runs on a folder that already has one, so that check could
    never fail -- a refused combine (unknown part, name collision
    with a survivor) reported "combined" and the comp was rebuilt
    from the un-combined layers; a failed re-split likewise left
    the previous split's manifest in the _Parts folder and the
    panel built the stale character while saying "Done". The CLI
    now prints explicit success markers ("split": true /
    "combined": true, mirroring restore's "restored": true) and
    every AE call site requires its marker."""
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    panel = open(os.path.join(root, "AMVCharSplit_Panel.jsx")).read()
    host = open(os.path.join(
        root, "cep-extension", "host", "CharSplit_Host.jsx")).read()
    assert '\'"split": true\'' in host
    assert '\'"combined": true\'' in host
    assert '\'"split": true\'' in panel
    # the vacuous manifest-existence success check is gone from
    # csCombine (csGenerate keeps it only after the marker check)
    combine_body = host.split("function csCombine")[1]
    assert "man.exists" not in combine_body.split("function ")[0]
    split_src = open(os.path.join(
        os.path.dirname(__file__), "..", "amvcharsplit",
        "split.py")).read()
    assert '"split": True' in split_src
    assert '"combined": True' in split_src
    # behaviour: a refused combine is a clean usage error
    # (return 2, cycle 5175 -- was a traceback), prints no
    # success marker, and leaves the manifest byte-identical --
    # exactly the state the old host check misread as success
    man = {"canvas": {"width": 8, "height": 8},
           "layers": [_rec("L1", "arm-l"), _rec("L2", "arm-r")],
           "composite_order": ["arm-l", "arm-r"], "warnings": []}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    before = (tmp_path / "manifest.json").read_bytes()
    from amvcharsplit.split import main
    rc = main(["combine", str(tmp_path), "--parts",
               "no-such-layer,also-missing", "--name", "merged"])
    assert rc == 2, rc
    out = capsys.readouterr().out
    assert '"combined": true' not in out
    assert "layers not found" in out
    assert (tmp_path / "manifest.json").read_bytes() == before


def test_sheet_root_import_flagged_and_refused_in_jsx(tmp_path):
    """Cycle 5177: rigging a multi-view sheet root was refused in
    cycle 5174, but importing one was not -- ae-check on the
    stored sheet said "43 layer(s) planned, no problems" and the
    CEP panel's open-earlier-result flow built that comp: three
    figures stacked on the root's downscaled overview canvas
    (268x188, vs 376x1360 for the front view alone), not a
    character anyone can rig or animate. plan_import now flags a
    sheet manifest, check_result_dir names only the view folders
    actually on disk, and both JSX importers refuse before
    importing anything."""
    man = {"canvas": {"width": 268, "height": 188},
           "views": [{"label": "side"}, {"label": "front"},
                     {"label": "back"}],
           "layers": [_rec("L1", "side face", z=40),
                      _rec("L2", "front face", z=40),
                      _rec("L3", "back hair", z=20)],
           "composite_order": ["back hair", "side face",
                               "front face"]}
    plan = plan_import(man)
    assert len(plan["problems"]) == 1, plan["problems"]
    assert "multi-view sheet result (views: side, front, back)" \
        in plan["problems"][0]
    assert "views/side, views/front, views/back" \
        in plan["problems"][0]
    # a single-figure manifest is untouched
    clean = {"layers": [_rec("L1", "face", z=40)]}
    assert plan_import(clean)["problems"] == []
    # check_result_dir names only on-disk view folders
    (tmp_path / "layers").mkdir()
    for lid in ("L1", "L2", "L3"):
        _write_png(tmp_path / "layers" / f"{lid}.png",
                       size=(268, 188))
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    report, n = check_result_dir(str(tmp_path))
    assert n == 1, report
    assert "no views/<label> folder" in report
    assert "sheet is incomplete" in report
    front = tmp_path / "views" / "front"
    front.mkdir(parents=True)
    (front / "manifest.json").write_text(json.dumps(clean))
    report, n = check_result_dir(str(tmp_path))
    assert n == 1, report
    assert "views/front" in report
    assert "views/side" not in report
    assert "views/back" not in report
    # both JSX importers refuse before importing anything
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    panel = open(os.path.join(root, "AMVCharSplit_Panel.jsx")).read()
    host = open(os.path.join(
        root, "cep-extension", "host", "CharSplit_Host.jsx")).read()
    for src in (panel, host):
        assert "multi-view sheet result" in src
        assert src.index("multi-view sheet result") < \
            src.index("importFile")
    assert 'return "ERROR:This is a multi-view sheet result' in host
    assert "return {count: 0, problems: problems}" in panel


def test_rig_jsx_verifies_rig_against_manifest(tmp_path):
    """Cycle 5178: AMVCharSplit_Rig.jsx read rig.json only, never
    manifest.json. Generating a sheet-root rig was refused in
    cycle 5174 and importing a sheet root in cycle 5177, but a
    rig.json already at a sheet root (pre-5174, or left untouched
    when re-split/combine regeneration warned STALE) still built
    the guessed cross-figure skeleton; any stale rig likewise
    built the pre-change character, missing files only logged
    after the build started. ae-check flags both; Rig.jsx now
    mirrors it and refuses before building anything."""
    # behavioural anchor: ae-check flags sheet + stale together
    man = {"canvas": {"width": 268, "height": 188},
           "views": [{"label": "front"}, {"label": "back"}],
           "layers": [_rec("L1", "front face", z=40),
                      _rec("L2", "back hair", z=20)],
           "composite_order": ["back hair", "front face"]}
    (tmp_path / "layers").mkdir()
    for lid in ("L1", "L2"):
        _write_png(tmp_path / "layers" / f"{lid}.png",
                       size=(268, 188))
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    rig = {"comp": {"name": "x_RIGGED"},
           "parts": [{"layer": "front face"},
                     {"layer": "removed layer"}],
           "pins": [{"layer": "removed layer"}],
           "unassigned": []}
    (tmp_path / "rig.json").write_text(json.dumps(rig))
    report, n = check_result_dir(str(tmp_path))
    assert "multi-view sheet result (views: front, back)" in report
    assert "rig.json is stale: 'removed layer'" in report
    assert "manifest layer 'back hair' has no rig part" in report
    assert n >= 3, report
    # Rig.jsx verifies against the manifest before building
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    src = open(os.path.join(root, "AMVCharSplit_Rig.jsx")).read()
    assert "function rigManifestProblem(folder, rig)" in src
    assert '"/manifest.json"' in src
    assert "multi-view sheet result (views: " in src
    assert "rig.json is stale: it does not match" in src
    assert "manifest.json in that folder could not be read" in src
    # only on-disk view folders are named as the way forward
    assert '"/views/" + label' in src
    assert "sheet is incomplete" in src
    # refusal happens before the undo group / any import
    call = src.index("rigManifestProblem(folder, rig)")
    assert call < src.index('app.beginUndoGroup("AMVCharSplit Rig")')
    assert call < src.index("importFile")
    assert "if (rigProblem) { alert(rigProblem); return; }" in src
    # a rig-only folder (no manifest) still builds, but says so
    assert "rig.json not verified" in src


def test_check_result_dir_reports_unreadable_rig_not_crash(tmp_path,
                                                           capsys):
    # Loop cycle 5180: ae-check is the diagnostic run BECAUSE an
    # import looks broken, but a corrupt rig.json crashed it with
    # a JSONDecodeError traceback (proven on a copy of the stored
    # schoolgirl result), a list-shaped rig crashed on rig.get(),
    # a string unassigned list iterated character by character
    # into false stale flags, and a missing folder / non-object
    # manifest tracebacked too -- unlike rig/restore/combine,
    # whose CLI refusals are clean rc 2 (cycles 5174/5175).
    man = {"canvas": {"width": 100, "height": 100},
           "layers": [_rec("L1", "face"), _rec("L2", "skirt", z=30)]}
    (tmp_path / "layers").mkdir()
    _write_png(tmp_path / "layers" / "L1.png")
    _write_png(tmp_path / "layers" / "L2.png")
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    for bad_rig in ("{corrupt", json.dumps(["not", "a", "rig"]),
                    json.dumps({"parts": [], "pins": [],
                                "unassigned": "skirt"})):
        (tmp_path / "rig.json").write_text(bad_rig)
        report, n = check_result_dir(str(tmp_path))
        assert "rig.json is unreadable" in report, report
        assert "regenerate it with the rig command" in report
        # the layers themselves still plan; no false stale flags
        assert "2 layer(s) planned" in report
        assert "rig.json is stale" not in report
        assert n == 1, report
    # a healthy rig still checks clean (no unreadable false alarm)
    (tmp_path / "rig.json").write_text(json.dumps({
        "parts": [{"layer": "face"}, {"layer": "skirt"}],
        "pins": [], "unassigned": []}))
    report, n = check_result_dir(str(tmp_path))
    assert n == 0 and "no problems" in report, report
    # non-object manifest: named usage error, not AttributeError
    (tmp_path / "manifest.json").write_text(json.dumps(["face"]))
    try:
        check_result_dir(str(tmp_path))
    except ValueError as e:
        assert "not a JSON object" in str(e)
    else:
        raise AssertionError("non-object manifest must refuse")
    # object manifest, wrong layers shape: same named refusal
    for bad_layers in ("face", ["face"]):
        (tmp_path / "manifest.json").write_text(
            json.dumps({"layers": bad_layers}))
        try:
            check_result_dir(str(tmp_path))
        except ValueError as e:
            assert "not a list of layer objects" in str(e)
        else:
            raise AssertionError("bad layers shape must refuse")
    (tmp_path / "manifest.json").write_text(json.dumps(["face"]))
    # CLI: missing folder and non-object manifest are clean rc 2
    from amvcharsplit.split import main
    assert main(["ae-check", str(tmp_path / "nope")]) == 2
    assert "ae-check:" in capsys.readouterr().out
    assert main(["ae-check", str(tmp_path)]) == 2
    assert "not a JSON object" in capsys.readouterr().out
    # CLI: corrupt rig is a reported problem (rc 1), not rc 2/crash
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "rig.json").write_text("{corrupt")
    assert main(["ae-check", str(tmp_path)]) == 1
    assert "rig.json is unreadable" in capsys.readouterr().out


def test_ae_importers_refuse_corrupt_or_wrong_shape_files():
    """Loop cycle 5181: ae-check learned to survive corrupt result
    files in cycle 5180, but the AE importers themselves still
    threw raw -- eval of a corrupt manifest in the CEP host and
    the Panel, canvas of a list manifest, name of a null layer,
    and in the Panel a manifest with no usable canvas threw only
    AFTER every layer file was imported and the undo group opened
    (canvas is read at addComp), leaving a partial import and an
    unclosed undo group. Rig.jsx likewise threw raw on a corrupt
    rig.json and mid-build (after nulls were added) on a
    wrong-shape one. All three now validate the shapes they
    dereference before the undo group / any import and refuse
    naming the ae-check / regenerate fix; a malformed pivot is
    the named no-pivot problem, not a mid-build setValue throw.
    Healthy stored manifests and a fresh build_rig output pass
    the validators (verified live in node this cycle)."""
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    panel = open(os.path.join(root, "AMVCharSplit_Panel.jsx")).read()
    host = open(os.path.join(
        root, "cep-extension", "host", "CharSplit_Host.jsx")).read()
    client = open(os.path.join(
        root, "cep-extension", "client", "main.js")).read()
    rig = open(os.path.join(root, "AMVCharSplit_Rig.jsx")).read()
    # both manifest importers parse guarded + validate pre-import
    for src, helper in ((panel, "function manifestProblem(man)"),
                        (host, "function csManifestProblem(man)")):
        assert helper in src
        assert "manifest.json could not be parsed" in src
        assert "is not a JSON object" in src
        assert "layers is not a list of layer objects" in src
        assert "no usable canvas width/height" in src
        assert "ae-check <result folder>" in src
        # validation runs before the build-comp undo group/import
        assert src.index(helper) < src.index(
            'app.beginUndoGroup("AMVCharSplit: build comp")')
        assert src.index("could not be parsed") < \
            src.index("importFile")
        # malformed pivot guarded, not dereferenced blindly
        assert "rec.pivot instanceof Array" in src
    assert 'return "ERROR:" + manProblem' in host
    assert "return {count: 0, problems: problems}" in panel
    assert "no manifest.json in " in panel
    # CEP client layer list survives a wrong-shape manifest too
    assert "Array.isArray(state.manifest.layers)" in client
    # Rig.jsx: guarded parse + shape validation before building
    assert "function rigShapeProblem(rig)" in rig
    assert "rig.json could not be parsed" in rig
    assert "no usable comp name/size/duration/fps" in rig
    assert "has no pins list" in rig
    assert "python -m amvcharsplit rig <result folder>" in rig
    call = rig.index("rigShapeProblem(rig)")
    assert call < rig.index('app.beginUndoGroup("AMVCharSplit Rig")')
    assert call < rig.index("importFile")


def test_check_result_dir_wrong_shape_fields_reported_not_crash(
        tmp_path):
    """Loop cycle 5182: the importers refuse a wrong-shape
    manifest naming ae-check as the diagnostic (cycle 5181), but
    ae-check itself still crashed on fields past layers -- a
    string taxonomy (AttributeError), non-list views /
    composite_order (TypeError), non-string name/file/parent
    (unhashable keys, os.path.join) -- a string composite_order
    iterated character by character into false unknown-layer
    flags, a nested-list rig unassigned crashed the stale check,
    and a canvas-less manifest (which both importers refuse)
    read as clean. Every wrong shape is now a named problem (or
    the same clean ValueError refusal for a missing layers list);
    the healthy manifest still checks clean."""
    import copy
    base = {"canvas": {"width": 100, "height": 100},
            "layers": [_rec("L1", "back hair")],
            "composite_order": ["back hair"]}
    (tmp_path / "layers").mkdir()
    _write_png(tmp_path / "layers" / "L1.png")

    def check(man, rig=None):
        (tmp_path / "manifest.json").write_text(json.dumps(man))
        rig_path = tmp_path / "rig.json"
        if rig is None:
            rig_path.unlink(missing_ok=True)
        else:
            rig_path.write_text(json.dumps(rig))
        return check_result_dir(str(tmp_path))

    report, n = check(copy.deepcopy(base))
    assert n == 0 and "no problems" in report, report
    # canvas the importers refuse must not read clean here
    for bad_canvas in (None, {"width": "100", "height": 100},
                       {"width": 0, "height": 100}):
        man = copy.deepcopy(base)
        if bad_canvas is None:
            del man["canvas"]
        else:
            man["canvas"] = bad_canvas
        report, n = check(man)
        assert n == 1 and "no usable canvas" in report, report
        assert "1 layer(s) planned" in report, report
    # missing layers list: same clean refusal as a wrong shape
    man = copy.deepcopy(base)
    del man["layers"]
    try:
        check(man)
    except ValueError as e:
        assert "not a list of layer objects" in str(e)
    else:
        raise AssertionError("missing layers must refuse")
    cases = [
        ("taxonomy", lambda m: m["layers"][0].update(
            taxonomy="hair"), "taxonomy is not an object"),
        ("composite int", lambda m: m.update(composite_order=5),
         "composite_order is not a list"),
        ("composite string", lambda m: m.update(
            composite_order="back hair"),
         "composite_order is not a list"),
        ("views int", lambda m: m.update(views=5),
         "views is not a list"),
        ("name list", lambda m: m["layers"][0].update(
            name=["back hair"]), "no usable name"),
        ("file int", lambda m: m["layers"][0].update(file=5),
         "missing file for layer 'back hair': 5"),
        ("parent list", lambda m: m["layers"][0].update(
            parent=["back hair"]), "is not a layer name"),
        ("pivot string", lambda m: m["layers"][0].update(
            pivot="xy"), "no pivot"),
    ]
    for label, mutate, needle in cases:
        man = copy.deepcopy(base)
        mutate(man)
        report, n = check(man)
        assert needle in report, (label, report)
        # no character-by-character false flags from a string
        assert "unknown layer 'b'" not in report, (label, report)
    # wrong-shape rig entries: unreadable, not a stale-check crash
    for bad_rig in ({"parts": [{"layer": "back hair"}], "pins": [],
                     "unassigned": [["back hair"]]},
                    {"parts": [{}], "pins": [], "unassigned": []}):
        report, n = check(copy.deepcopy(base), rig=bad_rig)
        assert n == 1 and "rig.json is unreadable" in report, report


def test_combine_restore_rig_refuse_wrong_shape_manifest(tmp_path,
                                                         capsys):
    """Loop cycle 5183: ae-check and the AE importers refuse a
    wrong-shape manifest cleanly (5180-5182), but combine /
    restore / rig -- the Python operations the panel drives on
    the same folder -- still dereferenced it blindly: list
    manifest, string layers, layer with no file, missing or
    string canvas threw raw TypeError/KeyError/AttributeError
    (CLI catches only OSError/ValueError: a traceback in the
    panel), and restore threw only AFTER writing the snapshot
    over manifest.json, half-restoring the folder.  All three
    now refuse with a named ValueError before writing anything;
    the healthy manifest shape passes the shared validator."""
    import copy

    from amvcharsplit.aeplan import manifest_shape_problem
    from amvcharsplit.rig import write_rig
    from amvcharsplit.split import (combine_layers, main,
                                    restore_original)

    base = {"canvas": {"width": 10, "height": 10},
            "layers": [_rec("L1", "arm-l", z=1, bbox=[0, 0, 5, 5]),
                       _rec("L2", "arm-r", z=2, bbox=[5, 0, 10, 5])],
            "composite_order": ["arm-l", "arm-r"]}
    assert manifest_shape_problem(copy.deepcopy(base)) is None
    assert manifest_shape_problem(
        copy.deepcopy(base), require_bbox=True) is None
    # bbox None (empty combine) is fine except for the rig
    empty = copy.deepcopy(base)
    empty["layers"][0]["bbox"] = None
    assert manifest_shape_problem(empty) is None
    assert "bbox" in manifest_shape_problem(
        empty, require_bbox=True)

    (tmp_path / "layers").mkdir()
    from PIL import Image
    for lid in ("L1", "L2"):
        Image.new("RGBA", (10, 10), (255, 0, 0, 255)).save(
            tmp_path / "layers" / f"{lid}.png")

    def mutate(man, kind):
        if kind == "list":
            return []
        if kind == "layers string":
            man["layers"] = "arm-l"
        elif kind == "no file":
            del man["layers"][0]["file"]
        elif kind == "no canvas":
            del man["canvas"]
        elif kind == "canvas string":
            man["canvas"] = "10x10"
        elif kind == "z string":
            man["layers"][1]["z"] = "front"
        elif kind == "composite string":
            man["composite_order"] = "arm-l"
        elif kind == "views label int":
            man["views"] = [{"label": 5}]
        elif kind == "warnings string":
            man["warnings"] = "oops"
        return man

    for kind in ("list", "layers string", "no file", "no canvas",
                 "canvas string", "z string", "composite string",
                 "views label int", "warnings string"):
        man = mutate(copy.deepcopy(base), kind)
        text = json.dumps(man)
        (tmp_path / "manifest.json").write_text(text)
        (tmp_path / "manifest_original.json").write_text(text)
        for op in (lambda: combine_layers(
                       str(tmp_path), ["arm-l"], "merged"),
                   lambda: restore_original(str(tmp_path)),
                   lambda: write_rig(str(tmp_path))):
            try:
                op()
            except ValueError as e:
                assert "ae-check" in str(e), (kind, e)
            else:
                raise AssertionError(f"{kind}: op must refuse")
        # nothing written: manifest untouched, no rig, no merged PNG
        assert (tmp_path / "manifest.json").read_text() == text, kind
        assert not (tmp_path / "rig.json").exists(), kind
        assert sorted(p.name for p in
                      (tmp_path / "layers").iterdir()) == \
            ["L1.png", "L2.png"], kind
    # CLI surface: clean rc 2, no success marker, no traceback
    (tmp_path / "manifest.json").write_text("[]")
    (tmp_path / "manifest_original.json").write_text("[]")
    assert main(["rig", str(tmp_path)]) == 2
    assert main(["restore", str(tmp_path)]) == 2
    assert main(["combine", str(tmp_path), "--parts", "arm-l",
                 "--name", "merged"]) == 2
    out = capsys.readouterr().out
    assert "ae-check" in out and "true" not in out, out


def test_ae_check_inspects_layer_files_not_just_existence(tmp_path):
    """Loop cycle 5184: plan_import only checked a layer file
    exists, so ae-check called a folder clean (4 planned, no
    problems, rc 0) when one layer PNG was corrupt text, one a
    5x5 thumbnail on a 10x10 canvas, and one a directory. In AE
    the corrupt/directory files throw out of importFile
    mid-build after earlier layers imported, the wrong-size
    plate lands misaligned under its pivot, and a flattened
    RGB export stacks as an opaque slab. ae-check now inspects
    every existing layer file; a fractional canvas (which
    combine/restore/rig already refuse) no longer reads clean
    either, and both JSX validators refuse unusable layer
    name/file and fractional canvas before importing."""
    man = {"canvas": {"width": 10, "height": 10},
           "layers": [_rec("L1", "face"), _rec("L2", "back hair", z=20),
                      _rec("L3", "topwear", z=30),
                      _rec("L4", "neck", z=35),
                      _rec("L5", "skirt", z=32)],
           "composite_order": ["back hair", "face", "neck", "skirt",
                               "topwear"]}
    (tmp_path / "layers").mkdir()
    _write_png(tmp_path / "layers" / "L1.png", size=(10, 10))
    (tmp_path / "layers" / "L2.png").write_text("not a png")
    _write_png(tmp_path / "layers" / "L3.png", size=(5, 5))
    (tmp_path / "layers" / "L4.png").mkdir()   # directory as PNG
    _write_png(tmp_path / "layers" / "L5.png", size=(10, 10),
               mode="RGB")                     # flattened, no alpha
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    report, n = check_result_dir(str(tmp_path))
    assert n == 4, report
    assert "'back hair'" in report and "unreadable as an image" in report
    assert "'topwear'" in report and "5x5, not the 10x10" in report
    assert "'neck'" in report and "not a regular file" in report
    assert "'skirt'" in report and "no alpha channel" in report
    assert "'face' file" not in report, report
    # healthy plates + integer canvas check clean again
    _write_png(tmp_path / "layers" / "L2.png", size=(10, 10))
    _write_png(tmp_path / "layers" / "L3.png", size=(10, 10))
    (tmp_path / "layers" / "L4.png").rmdir()
    _write_png(tmp_path / "layers" / "L4.png", size=(10, 10))
    _write_png(tmp_path / "layers" / "L5.png", size=(10, 10))
    report, n = check_result_dir(str(tmp_path))
    assert n == 0 and "no problems" in report, report
    # fractional canvas: refused by combine/restore/rig and now
    # named here instead of reading clean
    man["canvas"] = {"width": 10.5, "height": 10}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    report, n = check_result_dir(str(tmp_path))
    assert n == 1 and "no usable canvas" in report, report
    # both JSX importers refuse name/file-less layers and a
    # fractional canvas in their pre-import validators
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel in ("AMVCharSplit_Panel.jsx",
                os.path.join("cep-extension", "host",
                             "CharSplit_Host.jsx")):
        src = open(os.path.join(root, rel)).read()
        assert "has no usable name/file" in src, rel
        assert "man.canvas.width % 1 !== 0" in src, rel
        assert src.index("has no usable name/file") < \
            src.index("importFile"), rel


def test_jsx_importers_skip_unimportable_files_not_throw(tmp_path):
    """Loop cycle 5185: ae-check learned to name corrupt/directory
    layer files (5184), but all three AE importers still checked
    only file.exists before app.project.importFile with no
    try/catch -- a directory sitting where the PNG should be, a
    zero-length file, or any corrupt file passed exists and
    importFile threw mid-build, after beginUndoGroup and after
    earlier layers (or the rig comp + bone/controller nulls) were
    already added: partial import, unclosed undo group. Missing
    files were already skipped with a named problem; unimportable
    files now get the same treatment in the CEP host, the Panel
    and Rig.jsx. NOT verified in real AE."""
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel in ("AMVCharSplit_Panel.jsx", "AMVCharSplit_Rig.jsx",
                os.path.join("cep-extension", "host",
                             "CharSplit_Host.jsx")):
        src = open(os.path.join(root, rel)).read()
        # directory/empty guard present and before the import
        assert "is a directory or" in src, rel
        assert ".length === 0" in src, rel
        assert src.index("is a directory or") < \
            src.index("app.project.importFile"), rel
        # every importFile call is inside a try whose catch names
        # ae-check and skips the layer instead of throwing
        assert src.count("app.project.importFile") == \
            src.count("catch (eImport)"), rel
        assert "could not import" in src or \
            "could \" +\n" in src or "could " in src, rel
        assert "ae-check on this folder" in src, rel
    # Python anchor: ae-check names the same two shapes the JSX
    # guard skips (directory, zero-length) so the user is pointed
    # at a diagnostic that identifies the bad file
    man = {"canvas": {"width": 10, "height": 10},
           "layers": [_rec("L1", "face"), _rec("L2", "neck", z=35)],
           "composite_order": ["face", "neck"]}
    (tmp_path / "layers").mkdir()
    (tmp_path / "layers" / "L1.png").mkdir()        # directory
    (tmp_path / "layers" / "L2.png").write_bytes(b"")  # empty
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    report, n = check_result_dir(str(tmp_path))
    assert n == 2, report
    assert "'face'" in report and "not a regular file" in report
    assert "'neck'" in report and "unreadable as an image" in report


def test_references_resolve_through_taxonomy(tmp_path):
    """Loop cycle 5250: parent/composite/rig references resolved
    by exact spelling only, so "Face" for face, "skirt" for
    bottomwear, "ears-l" for ear-l and bare "iris-l" for
    "iris-l (full circle)" read as layers never emitted -- the
    child shipped unparented, the composite entry stacked by z,
    and ae-check called a same-section rig stale. Identity is
    view+base+side+piece+inpainted (full-circle is completeness,
    not identity); exact spelling wins, several identity matches
    are ambiguous (never guessed), lookalikes/view-mismatches/
    twin-mismatches never resolve. JSX importers mirror it."""
    man = {"layers": [
        _rec("L1", "face", z=10),
        _rec("L2", "bottomwear", z=20),
        _rec("L3", "ear-l", parent="Face", z=30),
        _rec("L4", "belt", parent="skirt", z=40),
        _rec("L5", "eyewhite-l", z=45),
        _rec("L6", "iris-l (full circle)", parent="eyewhite-l",
             z=50),
        _rec("L7", "neck", parent="ears-l", z=35),
        _rec("L8", "mouth", parent="faceplate", z=36),
        _rec("L9", "nose", parent="front face", z=37),
        _rec("L10", "blush-l", parent="face_inpainted", z=38),
    ], "composite_order": ["Face", "skirt", "ear-l", "belt",
                           "iris-l"]}
    plan = plan_import(man)
    by_name = {p["name"]: p for p in plan["layers"]}
    assert by_name["ear-l"]["parent"] == "face"
    assert by_name["belt"]["parent"] == "bottomwear"
    assert by_name["neck"]["parent"] == "ear-l"
    assert [p["name"] for p in plan["layers"][:5]] == [
        "face", "bottomwear", "ear-l", "belt",
        "iris-l (full circle)"]
    text = "\n".join(plan["problems"])
    assert "parent 'faceplate' is not in the manifest" in text
    assert "parent 'front face' is not in the manifest" in text
    assert "parent 'face_inpainted' is not in the manifest" in text
    assert "unknown layer" not in text
    # ambiguous identity: exact spelling wins, a third spelling
    # matching both shipped spellings is reported, not guessed
    man2 = {"layers": [_rec("L1", "Face"),
                       _rec("L2", "face", z=20),
                       _rec("L3", "neck", parent="FACE", z=30),
                       _rec("L4", "mouth", parent="Face", z=40)],
            "composite_order": ["FACE", "Face"]}
    plan2 = plan_import(man2)
    by2 = {p["name"]: p for p in plan2["layers"]}
    assert by2["neck"]["parent"] is None
    assert by2["mouth"]["parent"] == "Face"
    text2 = "\n".join(plan2["problems"])
    assert "parent 'FACE' matches multiple layers" in text2
    assert "composite_order names ambiguous layer 'FACE'" in text2
    # rig references: same section under another spelling is
    # not a stale rig, and its unassigned flag still reports
    man3 = {"canvas": {"width": 100, "height": 100},
            "layers": [_rec("L1", "face"),
                       _rec("L2", "bottomwear", z=30)]}
    (tmp_path / "layers").mkdir()
    _write_png(tmp_path / "layers" / "L1.png")
    _write_png(tmp_path / "layers" / "L2.png")
    (tmp_path / "manifest.json").write_text(json.dumps(man3))
    (tmp_path / "rig.json").write_text(json.dumps({
        "parts": [{"layer": "Face"}, {"layer": "skirt"}],
        "pins": [], "unassigned": ["skirt"]}))
    report, n = check_result_dir(str(tmp_path))
    assert "rig.json is stale" not in report, report
    assert "rig part 'skirt' is unassigned" in report
    assert n == 1, report
    # JSX mirrors carry the same resolver + wording
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel in ("AMVCharSplit_Panel.jsx",
                os.path.join("cep-extension", "host",
                             "CharSplit_Host.jsx")):
        src = open(os.path.join(root, rel)).read()
        assert "matches multiple layers under" in src, rel
        assert "composite_order names ambiguous" in src, rel
        assert '"skirt": "bottomwear"' in src, rel
        assert "parent is itself" in src, rel


def test_label_family_from_name_not_stored_taxonomy():
    """Loop cycle 5258: _family_of trusted the stored
    taxonomy.family blindly -- an unknown combined layer with a
    hair record imported labelled hair with no unknown-class
    problem, a topwear recorded as skin wore the skin label,
    and a face recorded as "garment" (not a family) got label
    0 unnamed.  Split derives the record from the name, so a
    disagreeing record is stale/hand-edited: named, never
    obeyed.  The JSX importers had the mirror defect -- no
    name fallback, so layers without a stored record (8,694
    of 9,678 stored) imported unlabelled while ae-check
    promised family colours."""
    from amvcharsplit.taxonomy import CLASSES
    # registry pin: every taxonomy family has a label colour
    assert set(FAMILY_LABELS) == {f for f, _k, _s in
                                  CLASSES.values()}
    man = {"layers": [
        _rec("L1", "front hair combined", taxonomy={
            "class": "front hair", "family": "hair",
            "known": True}),
        _rec("L2", "topwear", taxonomy={"family": "skin"}),
        _rec("L3", "face", z=20, taxonomy={"family": "garment"}),
        _rec("L4", "neck", z=30),          # no stored record
        _rec("L5", "skirt", z=40, taxonomy={
            "class": "skirt", "family": "bottomwear",
            "known": True}),                # alias class agrees
        _rec("L6", "ears-l", z=50, taxonomy={"family": "skin"}),
    ]}
    plan = plan_import(man)
    by_name = {p["name"]: p for p in plan["layers"]}
    combined = by_name["front hair combined"]
    assert combined["family"] is None
    assert combined["label"] == PROBLEM_LABEL  # 5297: red
    assert any("unknown section" in p
               for p in combined["problems"])
    assert by_name["topwear"]["family"] == "topwear"
    assert by_name["topwear"]["label"] == FAMILY_LABELS["topwear"]
    assert by_name["face"]["family"] == "skin"
    assert by_name["face"]["label"] == FAMILY_LABELS["skin"]
    text = "\n".join(plan["problems"])
    assert text.count("taxonomy record disagrees with layer "
                      "name") == 3, text
    # agreeing / absent records stay silent, labels from name
    for name, fam in (("neck", "skin"), ("skirt", "bottomwear"),
                      ("ears-l", "skin")):
        assert by_name[name]["family"] == fam
        assert by_name[name]["label"] == FAMILY_LABELS[fam]
        assert by_name[name]["problems"] == []
    # JSX mirrors derive the family from the name too, with the
    # same base->family registry and problem wording
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel, helper in (("AMVCharSplit_Panel.jsx", "familyOf"),
                        (os.path.join("cep-extension", "host",
                                      "CharSplit_Host.jsx"),
                         "csFamilyOf")):
        src = open(os.path.join(root, rel)).read()
        assert f"function {helper}(name)" in src, rel
        assert f"{helper}(rec.name)" in src, rel
        assert "rec.taxonomy.family;" not in src, rel
        assert "taxonomy record disagrees with layer " in src, rel
        assert "unknown section (combined/lookalike name, " \
            in src, rel
        for base, (fam, _kind, _status) in CLASSES.items():
            assert f'"{base}": "{fam}"' in src, (rel, base)


def test_jsx_taxonomy_record_judged_whole_like_aeplan():
    """Loop cycle 5260: cycle 5258 gave the JSX importers a
    family-only disagreement check, so AE import stayed silent
    where ae-check named the stale record -- class disagreeing
    inside one family (face recorded as neck, both skin),
    known/family recorded in a non-matching type, a record
    that is not an object, and every unknown layer (the stored
    "hair" recorded as skin: unknown-class only).  Both JSX
    importers now mirror aeplan._taxonomy_problem whole."""
    man = {"layers": [
        _rec("L1", "face", taxonomy={
            "class": "neck", "family": "skin", "known": True}),
        _rec("L2", "hair", z=20, taxonomy={"family": "skin"}),
        _rec("L3", "topwear", z=30, taxonomy={"family": 5}),
        _rec("L4", "neck", z=40, taxonomy="skin"),
        _rec("L5", "skirt", z=50, taxonomy={
            "class": " Skirt ", "family": "bottomwear",
            "known": True}),
        _rec("L6", "ears-l", z=60, taxonomy={
            "class": "ears", "family": "skin"}),
    ]}
    plan = plan_import(man)
    by_name = {p["name"]: p for p in plan["layers"]}
    assert any("class 'neck' recorded, name is 'face'" in p
               for p in by_name["face"]["problems"])
    hair = by_name["hair"]["problems"]
    assert any("unknown section" in p for p in hair)
    assert any("family 'skin' recorded, name is None" in p
               for p in hair)
    assert any("family 5 recorded" in p
               for p in by_name["topwear"]["problems"])
    assert any("taxonomy is not an object" in p
               for p in by_name["neck"]["problems"])
    assert by_name["skirt"]["problems"] == []
    assert by_name["ears-l"]["problems"] == []
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel, helper in (("AMVCharSplit_Panel.jsx",
                         "taxonomyProblem"),
                        (os.path.join("cep-extension", "host",
                                      "CharSplit_Host.jsx"),
                         "csTaxonomyProblem")):
        src = open(os.path.join(root, rel)).read()
        assert f"function {helper}(rec)" in src, rel
        assert f"var taxProblem = {helper}(rec);" in src, rel
        # the family-only else-if is gone: disagreement is
        # named even beside the unknown-class problem
        assert "typeof rec.taxonomy.family" not in src, rel
        for wording in ("taxonomy is not an object",
                        "recorded, name is",
                        "stale taxonomy or a hand-edited "
                        "manifest"):
            assert wording in src, (rel, wording)


def test_joined_piece_named_and_red_labelled_like_gate10():
    """Loop cycle 5281: mirror of strict QA gate 10 (5276) at
    the AE import -- an unknown combined name was named, but a
    join under a known name ("front hair" combined_from
    front+back hair, or kind "combined") imported as that
    section with its family label and "no problems".  Now
    named (record-level: beside a missing file too) and
    red-labelled; a single-constituent rename stays clean."""
    man = {"layers": [
        _rec("L1", "front hair", combined_from=[
            "front hair", "back hair"]),
        _rec("L2", "face", z=20, kind="combined"),
        _rec("L3", "neck", z=30, kind="combined",
             combined_from=["neck"]),
        _rec("L4", "front hair combined", z=40,
             kind="combined", combined_from=[
                 "front back hair piece 01",
                 "front back hair piece 02"]),
        _rec("L5", "topwear", z=50, combined_from=[
            "topwear", "sleeve-l"]),
    ]}
    plan = plan_import(
        man, file_exists=lambda rel: "L5" not in rel)
    by_name = {p["name"]: p for p in plan["layers"]}
    joined = by_name["front hair"]
    assert any("combined layer of ['front hair', 'back hair']"
               " -- a joined piece, not its own section" in p
               for p in joined["problems"])
    assert joined["label"] == PROBLEM_LABEL
    assert any("combined layer -- a joined piece" in p
               for p in by_name["face"]["problems"])
    assert by_name["face"]["label"] == PROBLEM_LABEL
    assert by_name["neck"]["problems"] == []
    assert by_name["neck"]["label"] == FAMILY_LABELS["skin"]
    unknown = by_name["front hair combined"]["problems"]
    assert any("unknown section" in p for p in unknown)
    assert any("combined layer of" in p for p in unknown)
    # missing plate: the join is still named, not imported
    assert "topwear" not in by_name
    assert any("missing file for layer 'topwear'" in p
               for p in plan["problems"])
    assert any("layer 'topwear': combined layer of" in p
               for p in plan["problems"])
    assert "no problems" not in format_report(plan, 5)
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel, helper in (("AMVCharSplit_Panel.jsx",
                         "combinedProblem"),
                        (os.path.join("cep-extension", "host",
                                      "CharSplit_Host.jsx"),
                         "csCombinedProblem")):
        src = open(os.path.join(root, rel)).read()
        assert f"function {helper}(rec)" in src, rel
        assert f"var joinProblem0 = {helper}(rec);" in src, rel
        assert f"var joinProblem = {helper}(rec);" in src, rel
        assert "a joined piece, " in src, rel
        assert "not its own section" in src, rel


def test_rig_that_rigs_a_joined_piece_is_named_and_refused(tmp_path):
    """Loop cycle 5292: the layer plan names a joined piece
    (5281) and build_rig leaves it boneless/unassigned (5279),
    but a rig.json written before 5279 still gives it a bone,
    hair physics and puppet pins -- ae-check verified only the
    rig's layer set, and Rig.jsx (the third AE importer, not
    covered by 5281) had no combined handling at all, so the
    join built as one rigged section with nothing said.  Now
    ae-check names the rigging and Rig.jsx refuses that rig;
    a boneless joined part builds named + red-labelled, and a
    single-constituent rename rigs clean."""
    man = {"canvas": {"width": 100, "height": 100}, "layers": [
        _rec("L1", "front hair", z=20, kind="combined",
             combined_from=["front hair", "back hair"]),
        _rec("L2", "face", z=40),
        _rec("L3", "neck", z=35, kind="combined",
             combined_from=["neck"]),
    ]}
    (tmp_path / "layers").mkdir()
    for lid in ("L1", "L2", "L3"):
        _write_png(tmp_path / "layers" / f"{lid}.png")
    (tmp_path / "manifest.json").write_text(json.dumps(man))

    def write_rig(front, pins):
        rig = {"parts": [front,
                         {"layer": "face", "bone": "BONE_HEAD"},
                         {"layer": "neck", "bone": "BONE_NECK"}],
               "pins": pins, "unassigned": []}
        (tmp_path / "rig.json").write_text(json.dumps(rig))

    # stale rig: bone + physics + pins on the join, all named
    write_rig({"layer": "front hair", "bone": "BONE_HEAD",
               "physics": {"group": "front"},
               "rotation_expr": "x"},
              [{"layer": "front hair",
                "pins": [{"name": "p1"}]}])
    report, n = check_result_dir(str(tmp_path))
    assert "rig.json rigs joined layer 'front hair' " \
        "(bone BONE_HEAD, hair physics, puppet pins): " \
        "combined layer of ['front hair', 'back hair']" in report
    assert "a joined piece gets no bone, physics or pins" \
        in report
    # the rename rigged with a bone is not named as joined
    assert "rigs joined layer 'neck'" not in report
    # pins alone (boneless part) still rig the join
    write_rig({"layer": "front hair", "bone": None},
              [{"layer": "front hair",
                "pins": [{"name": "p1"}]}])
    report, n = check_result_dir(str(tmp_path))
    assert "rigs joined layer 'front hair' (puppet pins)" \
        in report
    # current rig shape: boneless + unassigned, no rigging named
    rig = {"parts": [{"layer": "front hair", "bone": None},
                     {"layer": "face", "bone": "BONE_HEAD"},
                     {"layer": "neck", "bone": "BONE_NECK"}],
           "pins": [], "unassigned": ["front hair"]}
    (tmp_path / "rig.json").write_text(json.dumps(rig))
    report, n = check_result_dir(str(tmp_path))
    assert "rigs joined layer" not in report
    assert "layer 'front hair': combined layer of" in report
    assert "rig part 'front hair' is unassigned" in report
    # Rig.jsx mirrors it: combined test, refusal before the
    # undo group/import, boneless join logged + red-labelled
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    src = open(os.path.join(root, "AMVCharSplit_Rig.jsx")).read()
    assert "function combinedProblem(rec)" in src
    assert "var joinWhy = combinedProblem(man.layers[mi]);" in src
    assert "rig.json rigs a joined piece, so " in src
    assert "a joined piece is not its " in src
    assert "joined piece '\" + joinedName + \"': " in src
    assert "if (JOINED_PARTS[part.layer]) layer.label = 1;" in src
    call = src.index("rigManifestProblem(folder, rig)")
    assert call < src.index('app.beginUndoGroup("AMVCharSplit Rig")')
    assert src.index("rigs a joined piece") < \
        src.index("importFile")


def test_rig_that_rigs_an_unknown_section_is_named_and_refused(
        tmp_path):
    """Loop cycle 5295: ae-check names a rig that rigs a joined
    piece (5292) and build_rig leaves an unknown section
    boneless/unassigned too (5279), but a stale rig.json giving
    bare "hair" a bone, hair physics and puppet pins was named
    only as an unknown taxonomy class -- nothing said the rig
    rigs a piece that is not its own section, and Rig.jsx
    built it rigged, unlogged and unlabelled.  Now ae-check
    names the rigging and Rig.jsx refuses that rig; a boneless
    unknown part builds named + red-labelled, and scene /
    alias / known-twin / view-N sections rig clean."""
    man = {"canvas": {"width": 100, "height": 100}, "layers": [
        _rec("L1", "hair", z=20),
        _rec("L2", "face", z=40),
        _rec("L3", "background", z=0),
        _rec("L4", "skirt", z=30),
        _rec("L5", "face_inpainted", z=39, in_composite=False),
        _rec("L6", "view 1 front hair", z=25),
    ]}
    (tmp_path / "layers").mkdir()
    for lid in ("L1", "L2", "L3", "L4", "L5", "L6"):
        _write_png(tmp_path / "layers" / f"{lid}.png")
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    clean_parts = [
        {"layer": "face", "bone": "BONE_HEAD"},
        {"layer": "background", "bone": None},
        {"layer": "skirt", "bone": "BONE_TORSO"},
        {"layer": "face_inpainted", "bone": "BONE_HEAD"},
        {"layer": "view 1 front hair", "bone": "BONE_HEAD"}]

    def write_rig(hair_part, pins):
        rig = {"parts": [hair_part] + clean_parts,
               "pins": pins, "unassigned": ["background"]}
        (tmp_path / "rig.json").write_text(json.dumps(rig))

    # stale rig: bone + physics + pins on the unknown section
    write_rig({"layer": "hair", "bone": "BONE_HEAD",
               "physics": {"group": "front"},
               "rotation_expr": "x"},
              [{"layer": "hair", "pins": [{"name": "p1"}]}])
    report, n = check_result_dir(str(tmp_path))
    assert "rig.json rigs unknown layer 'hair' " \
        "(bone BONE_HEAD, hair physics, puppet pins): " \
        "unknown section (combined/lookalike name, " \
        "pixels unaccounted)" in report
    assert "an unknown section gets no bone, physics or pins" \
        in report
    # clean sections rigged with bones are not named unknown
    for name in ("face", "skirt", "face_inpainted",
                 "view 1 front hair"):
        assert f"rigs unknown layer '{name}'" not in report
    # pins alone (boneless part) still rig the unknown section
    write_rig({"layer": "hair", "bone": None},
              [{"layer": "hair", "pins": [{"name": "p1"}]}])
    report, n = check_result_dir(str(tmp_path))
    assert "rigs unknown layer 'hair' (puppet pins)" in report
    # current rig shape: boneless + unassigned, no rigging named
    rig = {"parts": [{"layer": "hair", "bone": None}]
           + clean_parts,
           "pins": [], "unassigned": ["background", "hair"]}
    (tmp_path / "rig.json").write_text(json.dumps(rig))
    report, n = check_result_dir(str(tmp_path))
    assert "rigs unknown layer" not in report
    assert "layer 'hair': unknown section" in report
    assert "rig part 'hair' is unassigned" in report
    # Rig.jsx mirrors it: unknown test, refusal before the
    # undo group/import, boneless unknown logged + red-labelled
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    src = open(os.path.join(root, "AMVCharSplit_Rig.jsx")).read()
    assert "function unknownProblem(rec)" in src
    assert "unknownProblem(man.layers[mi])" in src
    assert "rig.json rigs an unknown section, so " in src
    assert "unknown section '" in src
    assert "if (UNKNOWN_PARTS[part.layer]) layer.label = 1;" \
        in src
    assert src.index("rigs an unknown section") < \
        src.index("importFile")


def test_cep_client_layer_list_names_joined_pieces():
    """Loop cycle 5293: aeplan (5281), both JSX importers, the
    crop sheet (5282) and Rig.jsx (5292) all name a joined
    piece, but the CEP panel client's layer list showed only
    name + kind -- a join recorded under a KNOWN name ("face"
    combined_from face+neck, kind "cutout", the stored
    cycle5280 probe) listed and previewed as that clean
    section in the panel John inspects layers from.  The
    client now mirrors combinedProblem (wording verified
    byte-identical to aeplan._joined_problem under node on
    joined/kind-only/rename/duplicate/non-list/clean records),
    badges the row red with the joined reason, and names it
    in the preview title; a single-constituent rename stays
    clean."""
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    client = open(os.path.join(
        root, "cep-extension", "client", "main.js")).read()
    page = open(os.path.join(
        root, "cep-extension", "client", "index.html")).read()
    assert "function combinedProblem(rec)" in client
    assert "var joinProblem = combinedProblem(rec);" in client
    assert 'row.className += " joined";' in client
    assert "row.title = joinProblem;" in client
    assert 'join.className = "join";' in client
    assert "join.textContent = joinProblem;" in client
    assert 'rec.name + (joinProblem ? " -- " + joinProblem : "")' \
        in client
    assert "a joined piece, " in client
    assert "not its own section" in client
    # gate 10's joined test, not a kind-only check: several
    # distinct constituents, or kind combined without a single
    # constituent (the rename exemption)
    assert "(isList && nDistinct > 1)" in client
    assert 'rec.kind === "combined"' in client
    assert "!(isList && cons.length === 1)" in client
    # the badge is styled red, selected row included
    assert ".lrow.joined" in page
    assert ".lrow .join" in page
    assert ".lrow.sel .join" in page


def test_cep_client_layer_list_names_unknown_sections():
    """Loop cycle 5296: the CEP client named a joined piece
    (5293), but only on a recorded combine -- an unknown
    section with no combine record (bare "hair", "front hair
    combined" kind "cutout", "faceplate"; 24 of the 28 stored
    unknown records) still listed and previewed as a clean
    section, the last surface that did not name it.  The
    client now mirrors unknownProblem (aeplan._unknown_problem
    5295 / Rig.jsx; wording verified identical under node on
    37 records incl. scene/alias/known-twin/gap/view-N clean
    spellings and non-string names, REF_BASES checked against
    taxonomy.CLASSES), badges the row red beside any joined
    badge (both reasons for an unknown join), and names it
    in the preview title."""
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    client = open(os.path.join(
        root, "cep-extension", "client", "main.js")).read()
    page = open(os.path.join(
        root, "cep-extension", "client", "index.html")).read()
    assert "function unknownProblem(rec)" in client
    assert "function refIdentity(name)" in client
    assert "var unknownWhy = unknownProblem(rec);" in client
    assert 'row.className += " unknown";' in client
    assert 'unk.className = "join unknown-badge";' in client
    assert "unk.textContent = unknownWhy;" in client
    # both reasons: the unknown reason joins the row title
    # beside a joined reason instead of replacing it, and the
    # preview title appends it after any joined reason
    assert 'row.title + "; " + unknownWhy' in client
    assert '(unknownWhy ? " -- " + unknownWhy : "")' in client
    assert "unknown section (combined/lookalike name, " in client
    assert "pixels unaccounted)" in client
    # gate 10's unknown test, not a name blocklist: taxonomy
    # identity with the view-N retry, non-string names clean
    assert "if (refIdentity(rec.name)) return null;" in client
    assert r"/^view ([0-9]+) (.+)$/i" in client
    assert "if (m && refIdentity(m[2])) return null;" in client
    assert 'if (typeof rec.name !== "string") return null;' \
        in client
    # the badge is styled red like the joined badge
    assert ".lrow.unknown" in page
    assert ".lrow .join" in page


def test_unknown_section_red_labelled_and_view_n_known_clean():
    """Loop cycle 5297: the AE import named an unknown-only
    section "unknown taxonomy class (no label colour)" and
    imported it with label 0 -- the one surface where it
    entered AE unmarked (24 of the 28 stored unknown records
    are unknown-only; joined pieces were already red, 5281,
    and Rig.jsx/CEP/crop/contact all mark unknowns red) --
    and a missing plate hid the unknown reason entirely.
    The mirror defect: a "view N" sheet label on a known
    section ("view 2 face", viewlabel's numbered extra front
    pose) parsed unknown here while gate 10/build_rig/CEP
    retry past it, so it imported unlabelled with a false
    problem and an agreeing face/skin taxonomy record read
    as disagreeing.  Now: unknown named record-level with
    gate 10's wording and red-labelled in aeplan + both JSX
    importers (wording/family verified identical under node
    on 16 names); view-N known sections take their family
    label clean, view-N unknown stays unknown."""
    man = {"layers": [
        _rec("L1", "hair"),
        _rec("L2", "view 2 face", z=20, taxonomy={
            "class": "face", "family": "skin", "known": True}),
        _rec("L3", "view 2 hair", z=30),
        _rec("L4", "faceplate", z=40, kind="combined",
             combined_from=["face", "neck"]),
        _rec("L5", "background", z=0),
        _rec("L6", "face_inpainted", z=50, in_composite=False),
        _rec("L7", "skirt", z=60),
    ]}
    plan = plan_import(
        man, file_exists=lambda rel: "L1" not in rel)
    by_name = {p["name"]: p for p in plan["layers"]}
    # missing plate: the unknown reason is still named
    assert "hair" not in by_name
    assert any("layer 'hair': unknown section "
               "(combined/lookalike name, pixels "
               "unaccounted) -- red-labelled, not its own "
               "section" in p for p in plan["problems"])
    # view-N known: family label, no problems at all
    view_face = by_name["view 2 face"]
    assert view_face["family"] == "skin"
    assert view_face["label"] == FAMILY_LABELS["skin"]
    assert view_face["problems"] == []
    # view-N unknown and unknown+joined: red, both reasons
    assert by_name["view 2 hair"]["label"] == PROBLEM_LABEL
    assert any("unknown section" in p
               for p in by_name["view 2 hair"]["problems"])
    joined_unknown = by_name["faceplate"]
    assert joined_unknown["label"] == PROBLEM_LABEL
    assert any("unknown section" in p
               for p in joined_unknown["problems"])
    assert any("combined layer of" in p
               for p in joined_unknown["problems"])
    # scene / known twin / alias stay clean with family labels
    for name, fam in (("background", "scene"),
                      ("face_inpainted", "skin"),
                      ("skirt", "bottomwear")):
        assert by_name[name]["family"] == fam
        assert by_name[name]["label"] == FAMILY_LABELS[fam]
        assert by_name[name]["problems"] == []
    root = os.path.join(os.path.dirname(__file__), "..", "AE")
    for rel, unk, fam in (
            ("AMVCharSplit_Panel.jsx", "unknownProblem",
             "familyOf"),
            (os.path.join("cep-extension", "host",
                          "CharSplit_Host.jsx"),
             "csUnknownProblem", "csFamilyOf")):
        src = open(os.path.join(root, rel)).read()
        assert f"function {unk}(rec)" in src, rel
        assert f"var unknownProblem0 = {unk}(rec);" in src, rel
        assert f"var unknownProblem = {unk}(rec);" in src, rel
        assert "unknown taxonomy class (no label colour)" \
            not in src, rel
        assert "pixels unaccounted) -- red-labelled, " in src, rel
        # label is red for unknown beside joined/empty
        assert "joinProblem ||" in src, rel
        assert "unknownProblem)" in src, rel
        # family + taxonomy checks retry past view-N
        assert src.count(r"/^view ([0-9]+) (.+)$/i") >= 3, rel
