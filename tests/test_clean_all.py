"""Cycle 5380 (E's Char Rig queue item 3): --clean-all bundle.

Workflow defect: the clean/redraw stack was 25 boolean default-off
flags, unreachable from either AE panel -- a panel split ran the
bare cut-out default John rejected, and the fresh-split proof had
to hand-spell every flag. --clean-all is the default-path
candidate: one switch, every stage on, manifest records each
stage true individually. clean_hair_reclaim stays explicit (it
carries a model path).
"""
import inspect
import os

from amvcharsplit import split as split_mod

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_bundle_covers_every_boolean_clean_stage():
    params = inspect.signature(split_mod.split_image).parameters
    boolean_stages = {
        name for name, p in params.items()
        if name.startswith("clean_") and p.default is False
    }
    # clean_all itself is the bundle switch, not a stage.
    boolean_stages.discard("clean_all")
    assert set(split_mod.CLEAN_ALL_STAGES) == boolean_stages
    assert len(split_mod.CLEAN_ALL_STAGES) == len(
        set(split_mod.CLEAN_ALL_STAGES))


def test_expand_turns_all_on_and_leaves_reclaim_alone():
    out = split_mod.expand_clean_all(
        {"clean_face": False, "clean_hair_reclaim": "hair.onnx",
         "underlap": 6})
    assert all(out[name] is True
               for name in split_mod.CLEAN_ALL_STAGES)
    assert out["clean_hair_reclaim"] == "hair.onnx"
    assert out["underlap"] == 6


def test_cli_forwards_clean_all(monkeypatch):
    seen = {}

    def fake_split_image(input_path, out_dir, scene=False, **kw):
        seen.update(kw)
        return {"layers": [], "warnings": []}

    monkeypatch.setattr(split_mod, "split_image", fake_split_image)
    rc = split_mod.main(["split", "in.png", "-o", "out", "--clean-all"])
    assert rc == 0
    assert seen["clean_all"] is True
    # Individual stages stay off at the CLI layer; split_image
    # expands, so the manifest settings record the expansion.
    assert seen["clean_face"] is False


def test_cli_default_still_off(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        split_mod, "split_image",
        lambda i, o, scene=False, **kw: seen.update(kw) or
        {"layers": [], "warnings": []})
    assert split_mod.main(["split", "in.png", "-o", "out"]) == 0
    assert seen["clean_all"] is False


def test_panels_offer_clean_all_default_on():
    html = open(os.path.join(
        ROOT, "AE", "cep-extension", "client", "index.html")).read()
    assert 'id="cleanAll" checked' in html
    main_js = open(os.path.join(
        ROOT, "AE", "cep-extension", "client", "main.js")).read()
    assert 'chk("cleanAll")' in main_js
    host = open(os.path.join(
        ROOT, "AE", "cep-extension", "host",
        "CharSplit_Host.jsx")).read()
    assert 'a[10] === "1"' in host and "--clean-all" in host
    panel = open(os.path.join(
        ROOT, "AE", "AMVCharSplit_Panel.jsx")).read()
    assert "chkClean.value = true" in panel
    assert '" --clean-all"' in panel
