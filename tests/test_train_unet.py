"""Tests for train_unet's student-v2 wiring (queue item 6 steps 3-4).

--classes 20 grows the head append-only (bottomwear/eyewear/
headwear); the corpus guard refuses v2 samples in a v1 run and a
v2 run with no v2 px, and the checkpoint guard refuses a
head-width mismatch instead of partially loading. No training
runs here -- guards and shapes only. Run: python
tests/test_train_unet.py
"""
import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from training import train_unet as tu  # noqa: E402


def _split(root, name, max_id, samples=2):
    for i in range(samples):
        sdir = os.path.join(root, name, f"{name}_{i:04d}")
        os.makedirs(sdir)
        cm = np.zeros((8, 8), dtype=np.uint8)
        cm[0, 0] = max_id
        Image.fromarray(cm).save(os.path.join(sdir, "classmap.png"))


def test_class_setup_append_only():
    names17, w17 = tu.class_setup(17)
    names20, w20 = tu.class_setup(20)
    assert names20[:17] == names17 == tu.CLASS_NAMES
    assert names20[17:] == ["bottomwear", "eyewear", "headwear"]
    assert len(w17) == 17 and len(w20) == 20
    assert torch.equal(w20[:17], w17)
    try:
        tu.class_setup(19)
    except ValueError:
        pass
    else:
        raise AssertionError("class_setup(19) did not raise")


def test_unet_head_width_follows_classes():
    for nclass in (17, 20):
        model = tu.UNet(base=4, nclass=nclass)
        out = model(torch.zeros(1, 4, 32, 32))
        assert out.shape == (1, nclass, 32, 32), out.shape
    assert tu.UNet(base=4).head.out_channels == 17  # default v1


def test_check_corpus_guards():
    with tempfile.TemporaryDirectory() as td:
        _split(td, "train", 16)
        _split(td, "train_v2", 19)
        ok = tu.check_corpus(["train"], 17, data_root=td)
        assert ok["train"]["samples"] == 2
        assert ok["train"]["max_class_id"] == 16
        # full census: 2 samples of 8x8, one class-16 px each
        assert ok["train"]["class_px"][16] == 2
        assert ok["train"]["class_px"][0] == 2 * 63
        assert len(ok["train"]["class_px"]) == 17
        ok = tu.check_corpus(["train", "train_v2"], 20, data_root=td)
        assert ok["train_v2"]["max_class_id"] == 19
        assert ok["train_v2"]["class_px"][19] == 2
        assert ok["train_v2"]["v2_px"]["headwear"] == 2
        for dirs, nclass, why in (
                (["train_v2"], 17, "v2 samples in a v1 run"),
                (["train"], 20, "v2 run with no v2 px"),
                (["nope"], 17, "missing split")):
            try:
                tu.check_corpus(dirs, nclass, data_root=td)
            except ValueError:
                continue
            raise AssertionError(f"check_corpus allowed {why}")

def _part_sample(root, split, name, part, part_class, visible_px=4):
    """One sample whose visible `part` layer sits on classmap
    `part_class` px -- part_class=3 for skirt is the v1 fold."""
    sdir = os.path.join(root, split, name)
    os.makedirs(os.path.join(sdir, "gt_visible"))
    cm = np.zeros((8, 8), dtype=np.uint8)
    cm[0, :visible_px] = part_class
    Image.fromarray(cm).save(os.path.join(sdir, "classmap.png"))
    layer = np.zeros((8, 8, 4), dtype=np.uint8)
    layer[0, :visible_px] = (200, 30, 30, 255)
    Image.fromarray(layer).save(
        os.path.join(sdir, "gt_visible", part + ".png"))


def test_check_corpus_refuses_v1_skirt_in_v2_run():
    # Queue item 6 step 4: a v1 pleated-skirt split (visible
    # skirt labelled topwear 3) mixed into --classes 20 would
    # teach bottomwear as topwear. Refused by name even when a
    # clean v2 split rides along; the same split is fine in a
    # v1 run, and clean v2 parts pass with a px census.
    with tempfile.TemporaryDirectory() as td:
        _part_sample(td, "train_skirt", "train_skirt_0000",
                     "skirt", 3)
        _part_sample(td, "train_v2", "train_v2_0000", "skirt", 17)
        _part_sample(td, "train_v2", "train_v2_0001", "glasses", 18)
        ok = tu.check_corpus(["train_v2"], 20, data_root=td)
        assert ok["train_v2"]["v2_px"] == {
            "bottomwear": 4, "eyewear": 4, "headwear": 0}
        tu.check_corpus(["train_skirt"], 17, data_root=td)
        for dirs in (["train_skirt", "train_v2"], ["train_skirt"]):
            try:
                tu.check_corpus(dirs, 20, data_root=td)
            except ValueError as e:
                assert "train_skirt_0000" in str(e), e
                assert "skirt" in str(e), e
            else:
                raise AssertionError(
                    f"check_corpus allowed v1 skirt in {dirs}")
        # Glasses/headwear folds refuse the same way.
        _part_sample(td, "train_hat", "train_hat_0000",
                     "headwear", 8)
        try:
            tu.check_corpus(["train_hat", "train_v2"], 20,
                            data_root=td)
        except ValueError as e:
            assert "headwear" in str(e), e
        else:
            raise AssertionError("check_corpus allowed v1 headwear")


def test_eval_splits_primary_and_regression():
    # A v2 run is scored on val_v2 first, then the framings
    # train_v2 never shows, so forgetting cannot hide; without
    # val_v2 it falls back to val. A v1 run keeps val primary.
    with tempfile.TemporaryDirectory() as td:
        for split in ("val", "val_fb", "val_chibi", "val_v2"):
            os.makedirs(os.path.join(td, split))
        assert tu.eval_splits(20, data_root=td) == [
            "val_v2", "val", "val_fb", "val_chibi"]
        assert tu.eval_splits(17, data_root=td) == [
            "val", "val_fb", "val_chibi"]
        os.rmdir(os.path.join(td, "val_v2"))
        assert tu.eval_splits(20, data_root=td)[0] == "val"
        os.rmdir(os.path.join(td, "val_fb"))
        assert "val_fb" not in tu.eval_splits(20, data_root=td)


def test_load_init_refuses_head_mismatch():
    with tempfile.TemporaryDirectory() as td:
        v1 = os.path.join(td, "v1.pt")
        v2 = os.path.join(td, "v2.pt")
        torch.save(tu.UNet(base=4, nclass=17).state_dict(), v1)
        torch.save(tu.UNet(base=4, nclass=20).state_dict(), v2)
        tu.load_init(tu.UNet(base=4, nclass=17), v1, 17)
        tu.load_init(tu.UNet(base=4, nclass=20), v2, 20)
        for path, nclass in ((v1, 20), (v2, 17)):
            try:
                tu.load_init(tu.UNet(base=4, nclass=nclass), path,
                             nclass)
            except ValueError:
                continue
            raise AssertionError(
                f"load_init allowed {path} into {nclass} classes")


def test_measured_weights_raise_rare_classes_only():
    # Canonical 380-sample census shares (cycle 5348), scaled:
    # neck rarer than eyebrow yet hand-weighted half as much,
    # eyewear/headwear rarer still -- the defect behind the
    # absent neck class at inference (cycle 5299).
    px = [54041, 17072, 64, 10478, 1919, 267, 6214, 870, 5350,
          252, 278, 250, 109, 14, 48, 920, 662, 724, 32, 52]
    _names, hand = tu.class_setup(20)
    w, raised = tu.measured_class_weights(px, hand)
    assert len(w) == 20
    # raise-only: nothing loses weight, bg untouched
    assert all(float(w[i]) >= float(hand[i]) for i in range(20))
    assert abs(float(w[0]) - 0.4) < 1e-6
    # the underweighted rare classes are lifted by name
    for cid in (2, 13, 18, 19):  # neck, nose, eyewear, headwear
        assert cid in raised, (cid, raised)
        assert float(w[cid]) > float(hand[cid])
    assert float(w[2]) > 3.5  # neck 2.0 -> ~4.1
    # common classes keep their hand weight exactly
    for cid in (1, 3, 6, 8):  # back hair, topwear, face, front
        assert abs(float(w[cid]) - float(hand[cid])) < 1e-6
    # cap holds even for a near-absent class
    px2 = list(px)
    px2[13] = 1
    w2, _r = tu.measured_class_weights(px2, hand)
    assert float(w2[13]) <= 10.0
    # zero-px class keeps hand weight; width mismatch refuses
    px3 = list(px)
    px3[19] = 0
    w3, raised3 = tu.measured_class_weights(px3, hand)
    assert abs(float(w3[19]) - float(hand[19])) < 1e-6 and 19 not in raised3
    for bad_px, bad_hand in ((px[:17], hand), (px, hand[:17])):
        try:
            tu.measured_class_weights(bad_px, bad_hand)
        except ValueError:
            continue
        raise AssertionError("width mismatch not refused")


def test_preflight_plan_refuses_before_training():
    # Item 6 step 7: every refusal knowable before the heavy
    # retrain surfaces in the dry run -- v1 init beside
    # --classes 20, missing val_v2 primary, --out overwriting a
    # checkpoint, epochs < 1 -- and a clean plan names samples,
    # eval splits and the measured-weight raises. Writes nothing.
    with tempfile.TemporaryDirectory() as td:
        _split(td, "train", 16)
        _split(td, "train_v2", 19)
        for split in ("val", "val_v2"):
            os.makedirs(os.path.join(td, split))
        v1 = os.path.join(td, "v1.pt")
        torch.save(tu.UNet(base=4, nclass=17).state_dict(), v1)
        out = os.path.join(td, "round_v2.pt")
        plan = tu.preflight_plan(["train", "train_v2"], 20,
                                 out=out, epochs=30, data_root=td)
        assert plan["samples"] == 4
        assert plan["eval_splits"][0] == "val_v2"
        assert plan["weights_kind"] == "measured-raise-only"
        assert not os.path.exists(out)
        for kw, why in (
                (dict(init=v1), "v1 init into v2 run"),
                (dict(init=os.path.join(td, "nope.pt")),
                 "missing init"),
                (dict(out=v1), "out overwrites checkpoint"),
                (dict(epochs=0), "zero epochs")):
            try:
                tu.preflight_plan(["train", "train_v2"], 20,
                                  data_root=td, **kw)
            except ValueError:
                continue
            raise AssertionError(f"preflight allowed {why}")
        os.rmdir(os.path.join(td, "val_v2"))
        os.rmdir(os.path.join(td, "val"))
        try:
            tu.preflight_plan(["train", "train_v2"], 20,
                              data_root=td)
        except ValueError as e:
            assert "primary eval split" in str(e), e
        else:
            raise AssertionError("preflight allowed unscored run")




def test_check_corpus_ignore_px_counted_not_a_class():
    # Step 9: distilled samples carry IGNORE_ID px. They
    # are counted and excluded from census/max-id -- not
    # refused as class 255, and never counted as bg --
    # while an all-ignore sample and an id in
    # [nclass, IGNORE_ID) still refuse by name.
    with tempfile.TemporaryDirectory() as td:
        sdir = os.path.join(td, "distill", "distill_0000")
        os.makedirs(sdir)
        cm = np.zeros((8, 8), dtype=np.uint8)
        cm[0, 0] = 17
        cm[1, :] = tu.IGNORE_ID
        Image.fromarray(cm).save(os.path.join(sdir, "classmap.png"))
        ok = tu.check_corpus(["distill"], 20, data_root=td)
        assert ok["distill"]["ignore_px"] == 8
        assert ok["distill"]["max_class_id"] == 17
        assert ok["distill"]["class_px"][0] == 55
        assert ok["distill"]["v2_px"]["bottomwear"] == 1
        sdir2 = os.path.join(td, "blank", "blank_0000")
        os.makedirs(sdir2)
        Image.fromarray(np.full((8, 8), tu.IGNORE_ID,
                                dtype=np.uint8)).save(
            os.path.join(sdir2, "classmap.png"))
        _split(td, "badid", 200)
        for dirs, why in ((["blank"], "all-ignore sample"),
                          (["badid"], "id 200 in a v2 run")):
            try:
                tu.check_corpus(dirs, 20, data_root=td)
            except ValueError:
                continue
            raise AssertionError(f"check_corpus allowed {why}")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
