"""Train the AMVCharSplit segmentation U-Net on synthetic data.

Compact U-Net (PyTorch, CPU) mapping RGBA -> 17 part classes
(--classes 20: student-v2, queue item 6 step 3 -- appends
bottomwear/eyewear/headwear so a dark skirt, glasses and a hat
have somewhere to go instead of hair/face; needs a v2 corpus,
synth.py "v2" split). Each training round is a separate
invocation; rounds fine-tune from the previous round's checkpoint
(--init) on widened data. A checkpoint whose head width differs
from --classes is refused, never partially loaded: silently
randomising the new class rows (or dropping trained ones) would
make the round's scorecard lie about what it started from. Round
history + scorecards live in training/TRAINING_LOG.md.

Usage:
  python training/train_unet.py --tag round1 --epochs 30 \
      --data train --out training/checkpoints/round1.pt
  python training/train_unet.py --tag round2 --epochs 30 \
      --data train hard --init training/checkpoints/round1.pt \
      --out training/checkpoints/round2.pt
--export-onnx writes a candidate ONNX beside the checkpoint,
never over the shipped model; promotion to
amvcharsplit/models/segment_unet.onnx is judged by
distill.promotion_judge via training/export_onnx.py.
A --classes 20 run may mix the v1 portrait/hard/chibi/fullbody
splits (no skirt layer, label-clean) with train_v2; v1-schema
skirt/glasses/headwear samples are refused by check_corpus,
and the scorecard carries val/val_fb/val_chibi regression IoU
beside the val_v2 primary so forgetting cannot hide. A
Distilled samples (teacher labels converted by
distill.teacher_to_student, queue item 6 step 9) carry
IGNORE_ID px where the teacher cannot honestly label
(merged/withheld tags, overlap conflicts, unclaimed
arm/leg/hair-base foreground); loss/census/eval exclude
them, so unlabelled px never teach bg. A
--classes 20 run also raises its loss weights from the measured
corpus census (measured_class_weights, queue item 6 step 6):
the hand-set weights underweight the rarest classes -- neck is
0.14% of canonical-mix fg px at weight 2.0 while eyebrow is
0.24% at 4.0, and the neck class is absent at inference
(cycle 5299) -- so rare classes are lifted, never lowered.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

torch.set_num_threads(2)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "training", "data")
NCLASS = 17
CLASS_NAMES = ["bg", "back hair", "neck", "topwear", "arm", "ear",
               "face", "hair base", "front hair", "eyewhite", "iris",
               "eyelash", "eyebrow", "nose", "mouth", "leg", "footwear"]
# Student-v2 (queue item 6 step 3): append-only over v1, mirroring
# amvcharsplit/distill.py STUDENT_V2_CLASSES -- every v1 id keeps
# its meaning, so v1 and v2 scorecards stay comparable per class.
CLASS_NAMES_V2 = CLASS_NAMES + ["bottomwear", "eyewear", "headwear"]
# Distilled-sample ignore id (queue item 6 step 9, mirroring
# amvcharsplit/distill.py IGNORE_ID): px a teacher label
# cannot honestly assign (merged/withheld tags, overlap
# conflicts, unclaimed arm/leg/hair-base foreground). Never
# a class -- excluded from loss (ignore_index), census and
# eval denominators, so unlabelled px cannot teach bg.
IGNORE_ID = 255
IMG = 192
# small classes get more weight (inverse-ish frequency, hand-set;
# v2 tail from the cycle-5344 corpus census: bottomwear ~4.6% of
# px, eyewear ~0.17%, headwear ~0.46%)
CLASS_W = torch.tensor([0.4, 1.0, 2.0, 1.0, 2.0, 3.0, 1.0, 1.2, 1.0,
                        3.0, 4.0, 4.0, 4.0, 6.0, 6.0, 1.5, 3.0])
CLASS_W_V2 = torch.cat([CLASS_W, torch.tensor([1.0, 4.0, 3.0])])


def class_setup(nclass):
    """(names, weights) for --classes; anything else raises."""
    if nclass == 17:
        return CLASS_NAMES, CLASS_W
    if nclass == 20:
        return CLASS_NAMES_V2, CLASS_W_V2
    raise ValueError(f"unknown class count {nclass!r} (17 or 20)")


def measured_class_weights(class_px, hand_w):
    """Raise-only loss weights from a corpus class-px census.

    Queue item 6 step 6. The hand-set weights claim inverse-ish
    frequency but the canonical 380-sample census (cycle 5348)
    shows they miss the rarest classes: neck 0.140% of fg px at
    weight 2.0 (eyebrow 0.239% gets 4.0, mouth 0.105% gets
    6.0), eyewear 0.071% at 4.0, headwear 0.113% in only
    14/380 samples at 3.0 -- and neck/face ownership is exactly
    what fails at inference (neck absent, cycle 5299; a 56px
    magenta sliver under the chin in train_v2_21008 vs 3,550px
    of hat). Measured weight per fg class is
    2*sqrt(median_fg_share / share) -- sqrt-inverse frequency,
    scaled so a median-share class lands near the hand median
    -- capped at 10. The result is max(hand, measured): no
    class ever loses weight vs the shipped recipe, bg keeps
    its hand weight, and a class with zero census px keeps its
    hand weight (absence is check_corpus's refusal to make,
    not a weight to invent). Returns (weights, raised) where
    raised maps class id -> (hand, measured) for the log.
    """
    px = np.asarray(class_px, dtype=np.float64)
    hand = np.asarray(hand_w, dtype=np.float64)
    if px.shape != hand.shape:
        raise ValueError(f"census {px.shape} vs weights "
                         f"{hand.shape} width mismatch")
    fg = px[1:]
    if fg.sum() <= 0:
        raise ValueError("corpus census has no foreground px")
    shares = fg / fg.sum()
    present = shares[shares > 0]
    median_share = float(np.median(present))
    out = hand.copy()
    raised = {}
    for cid in range(1, len(px)):
        if shares[cid - 1] <= 0:
            continue
        measured = min(10.0, 2.0 * float(np.sqrt(
            median_share / shares[cid - 1])))
        if measured > hand[cid]:
            out[cid] = measured
            raised[cid] = (float(hand[cid]), measured)
    return torch.tensor(out, dtype=torch.float32), raised


class UNet(nn.Module):
    def __init__(self, base=16, nclass=NCLASS):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o),
                nn.ReLU(inplace=True))
        self.e1 = blk(4, base)
        self.e2 = blk(base, base * 2)
        self.e3 = blk(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = blk(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = blk(base * 2, base)
        self.head = nn.Conv2d(base, nclass, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


def load_sample(sdir, rng, augment):
    """Fast path: everything is pre-resized and cached by dataset();
    this just composites a random background + optional flip."""
    rgb, alpha, cmap = _CACHE[sdir]
    if augment and rng.random() < 0.5:
        rgb = rgb.flip(-1)
        alpha = alpha.flip(-1)
        cmap = cmap.flip(-1)
    bgc = torch.tensor([float(v) for v in rng.integers(0, 255, 3)],
                       dtype=torch.float32).view(3, 1, 1) / 255.0
    x = torch.cat([rgb * alpha + bgc * (1 - alpha), alpha], 0)
    return x, cmap


_CACHE = {}


def _preload(sdir):
    if sdir in _CACHE:
        return
    comp = Image.open(os.path.join(sdir, "composite.png")).convert("RGBA")
    cmap = Image.open(os.path.join(sdir, "classmap.png"))
    arr = np.asarray(comp).astype(np.float32) / 255.0
    rgb = torch.from_numpy(arr[:, :, :3].transpose(2, 0, 1))
    alpha = torch.from_numpy(arr[:, :, 3:4].transpose(2, 0, 1))
    rgb = nn.functional.interpolate(rgb[None], size=(IMG, IMG),
                                    mode="bilinear", align_corners=False)[0]
    alpha = nn.functional.interpolate(alpha[None], size=(IMG, IMG),
                                      mode="bilinear",
                                      align_corners=False)[0]
    y = torch.from_numpy(np.asarray(cmap).astype(np.int64))
    y = nn.functional.interpolate(y[None, None].float(), size=(IMG, IMG),
                                  mode="nearest")[0, 0].long()
    _CACHE[sdir] = (rgb, alpha, y)


def dataset(dirs, augment, seed=0):
    samples = []
    for d in dirs:
        base = os.path.join(DATA, d)
        for s in sorted(os.listdir(base)):
            samples.append(os.path.join(base, s))
    for s in samples:
        _preload(s)
    rng = np.random.default_rng(seed)

    def gen(epoch):
        order = rng.permutation(len(samples))
        for i in order:
            yield load_sample(samples[i], rng, augment)
    return samples, gen


def evaluate(model, dirs, class_names=CLASS_NAMES):
    model.eval()
    _samples, gen = dataset(dirs, augment=False, seed=99)
    nclass = len(class_names)
    inter = np.zeros(nclass)
    union = np.zeros(nclass)
    with torch.no_grad():
        for x, y in gen(0):
            pred = model(x[None]).argmax(1)[0].numpy()
            t = y.numpy()
            labelled = t != IGNORE_ID
            for c in range(nclass):
                p, g = (pred == c) & labelled, t == c
                inter[c] += (p & g).sum()
                union[c] += (p | g).sum()
    iou = {class_names[c]: float(inter[c] / union[c])
           for c in range(1, nclass) if union[c] > 0}
    model.train()
    return iou


# gt_visible part -> student-v2 class id. A v1 pleated-skirt
# sample carries a visible skirt layer whose px are labelled
# topwear class 3 (the fold behind dark skirts called hair,
# cycle 5299); mixing such a split (e.g. train_skirt) into a
# --classes 20 run would teach bottomwear px as topwear and
# silently undo the v2 schema. The v1 portrait/hard/chibi/
# fullbody splits carry no skirt/glasses/headwear layer at
# all, so they mix into a v2 run label-clean -- that mix is
# what stops a 60-sample v2-only run forgetting every other
# framing. Visible part px match their class exactly in the
# generated v2 corpus (measured cycle 5346), so any mismatch
# is a mislabelled sample, named and refused.
V2_PART_CLASS = {"skirt": 17, "glasses": 18, "headwear": 19}


def check_corpus(dirs, nclass, data_root=DATA):
    """Class-id census of the named splits vs --classes.

    A classmap id >= nclass (v2 samples in a 17-class run) raises
    here with the offending split named, instead of dying inside
    cross-entropy mid-epoch or -- worse -- being clipped. A
    20-class run whose corpus never shows ids 17-19 also raises:
    it would train three classes on zero px and report their
    absence as a score. A 20-class run also refuses any sample
    whose visible skirt/glasses/headwear layer px are not
    labelled 17/18/19 (v1-schema samples: skirt folded into
    topwear), naming split/sample/part. Returns per-split
    sample counts, the max id seen, the full per-class px
    census (class_px, feeding measured_class_weights), and
    (20-class runs) the bottomwear/eyewear/headwear px census.
    IGNORE_ID px (distilled samples, step 9) are counted as
    ignore_px and excluded from the census/max-id; ids in
    [nclass, IGNORE_ID) still raise, and a sample with zero
    labelled px raises by name (it can only produce a NaN
    loss batch, never evidence).
    """
    report = {}
    for d in dirs:
        base = os.path.join(data_root, d)
        if not os.path.isdir(base):
            raise ValueError(f"data split {d!r} not under {data_root}")
        max_id, samples, ignore_px = -1, 0, 0
        class_px = np.zeros(nclass, dtype=np.int64)
        for s in sorted(os.listdir(base)):
            cmap = os.path.join(base, s, "classmap.png")
            if not os.path.isfile(cmap):
                continue
            samples += 1
            cm = np.asarray(Image.open(cmap))
            labelled = cm != IGNORE_ID
            if not labelled.any():
                raise ValueError(
                    f"data split {d!r} sample {s!r}: every px "
                    f"is IGNORE_ID ({IGNORE_ID}) -- a distilled "
                    "sample with no labelled px teaches nothing")
            ignore_px += int((~labelled).sum())
            max_id = max(max_id, int(cm[labelled].max()))
            counts = np.bincount(cm[labelled].ravel(),
                                 minlength=nclass)
            class_px += counts[:nclass]
            if nclass != 20:
                continue
            for part, cid in V2_PART_CLASS.items():
                vis = os.path.join(base, s, "gt_visible",
                                   part + ".png")
                if not os.path.isfile(vis):
                    continue
                alpha = np.asarray(Image.open(vis))
                seen = alpha[:, :, 3] > 30 if alpha.ndim == 3 \
                    else alpha > 30
                bad = int((seen & (cm != cid)).sum())
                if bad:
                    raise ValueError(
                        f"data split {d!r} sample {s!r}: {bad} "
                        f"visible {part} px are not class {cid} "
                        f"({CLASS_NAMES_V2[cid]}) -- v1-schema "
                        "sample (skirt folded into topwear) must "
                        "not enter a --classes 20 run; regenerate "
                        "with class_schema='v2' or drop the split")
        if samples == 0:
            raise ValueError(f"data split {d!r} has no classmaps")
        if max_id >= nclass:
            raise ValueError(
                f"data split {d!r} holds class id {max_id} but "
                f"--classes is {nclass}: v2 samples must not enter "
                "a v1 run (use --classes 20)")
        report[d] = {"samples": samples, "max_class_id": max_id,
                     "ignore_px": ignore_px,
                     "class_px": [int(n) for n in class_px]}
        if nclass == 20:
            report[d]["v2_px"] = {
                CLASS_NAMES_V2[cid]: int(class_px[cid])
                for cid in (17, 18, 19)}
    if nclass == 20 and all(r["max_class_id"] < 17
                            for r in report.values()):
        raise ValueError(
            "--classes 20 but no split shows class ids 17-19 "
            "(bottomwear/eyewear/headwear): generate the v2 "
            "corpus first (python training/synth.py v2)")
    return report


def eval_splits(nclass, data_root=DATA):
    """Val splits a run is scored on, primary first.

    A v2 model's primary is val_v2 (the only split with
    bottomwear/eyewear/headwear support), but scoring it there
    alone would hide catastrophic forgetting of the portrait/
    fullbody/chibi framings its 60-sample v2 corpus never
    shows -- so val/val_fb/val_chibi ride along as regression
    splits whenever they exist. A v1 run keeps val primary.
    """
    primary = "val_v2" if (nclass == 20 and os.path.isdir(
        os.path.join(data_root, "val_v2"))) else "val"
    splits = [primary]
    for reg in ("val", "val_fb", "val_chibi"):
        if reg not in splits and os.path.isdir(
                os.path.join(data_root, reg)):
            splits.append(reg)
    return splits


def load_init(model, path, nclass):
    """Load --init, refusing a head-width mismatch by name."""
    state = torch.load(path)
    head = state.get("head.weight")
    if head is None:
        raise ValueError(f"{path}: no head.weight -- not a "
                         "train_unet checkpoint")
    if head.shape[0] != nclass:
        raise ValueError(
            f"{path}: checkpoint head has {head.shape[0]} classes "
            f"but --classes is {nclass}; refusing partial load "
            "(new class rows would start random / trained rows "
            "would drop silently)")
    model.load_state_dict(state)


def preflight_plan(data, nclass, init=None, out=None, epochs=30,
                   data_root=DATA):
    """Dry-run verdict for a training invocation (item 6 step 7).

    The v2 retrain is a heavy-window step; every refusal that can
    be known before training must surface in a light cycle, not
    after the window opens -- a v1 --init beside --classes 20, a
    missing val_v2 primary, an --out that would overwrite a
    shipped checkpoint, or a poisoned mix (check_corpus) would
    each burn or corrupt the run. Returns the plan (samples,
    eval splits, weights kind + raised classes); raises
    ValueError naming the refusal. Trains nothing, writes
    nothing.
    """
    if epochs < 1:
        raise ValueError(f"--epochs {epochs}: nothing to train")
    if out and os.path.exists(out):
        raise ValueError(
            f"--out {out} already exists: refusing to overwrite "
            "a checkpoint (pick a new tag/out)")
    class_names, class_w = class_setup(nclass)
    corpus = check_corpus(data, nclass, data_root=data_root)
    splits = eval_splits(nclass, data_root=data_root)
    if not os.path.isdir(os.path.join(data_root, splits[0])):
        raise ValueError(
            f"primary eval split {splits[0]} missing under "
            f"{data_root}: the run would train unscored")
    if init:
        if not os.path.isfile(init):
            raise ValueError(f"--init {init}: no such checkpoint")
        head = torch.load(init, map_location="cpu").get(
            "head.weight")
        if head is None:
            raise ValueError(f"{init}: no head.weight -- not a "
                             "train_unet checkpoint")
        if head.shape[0] != nclass:
            raise ValueError(
                f"{init}: checkpoint head has {head.shape[0]} "
                f"classes but --classes is {nclass}; refusing "
                "partial load (new class rows would start "
                "random / trained rows would drop silently)")
    weights_kind, raised = "hand", {}
    if nclass == 20:
        census = np.sum([r["class_px"] for r in corpus.values()],
                        axis=0)
        _w, raised_ids = measured_class_weights(census, class_w)
        weights_kind = "measured-raise-only"
        raised = {class_names[cid]: [hand, round(meas, 2)]
                  for cid, (hand, meas)
                  in sorted(raised_ids.items())}
    return {"data": list(data), "classes": nclass,
            "samples": sum(r["samples"] for r in corpus.values()),
            "per_split_samples": {k: r["samples"]
                                  for k, r in corpus.items()},
            "eval_splits": splits, "init": init, "out": out,
            "epochs": epochs, "weights_kind": weights_kind,
            "raised_weights": raised}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--data", nargs="+", default=["train"])
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--classes", type=int, default=17, choices=(17, 20),
                    help="17 = v1 student, 20 = student-v2 "
                         "(+bottomwear/eyewear/headwear, needs a "
                         "v2 corpus)")
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--preflight", action="store_true",
                    help="dry run: validate corpus/init/out/eval "
                         "splits and print the plan, train nothing")
    args = ap.parse_args()
    if args.preflight:
        plan = preflight_plan(args.data, args.classes,
                              init=args.init, out=args.out,
                              epochs=args.epochs)
        print(json.dumps(plan, indent=1))
        print("preflight ok: no training run, nothing written")
        return

    class_names, class_w = class_setup(args.classes)
    corpus = check_corpus(args.data, args.classes)
    print(f"corpus ok: {corpus}")
    weights_kind = "hand"
    if args.classes == 20:
        # Student-v2 is a fresh head, so its recipe may move:
        # lift the rare classes the hand weights underweight
        # (neck/eyewear/headwear) from the measured census.
        # v1 runs keep the hand weights byte-identical so
        # round scorecards stay comparable.
        census = np.sum([r["class_px"] for r in corpus.values()],
                        axis=0)
        class_w, raised = measured_class_weights(census, class_w)
        weights_kind = "measured-raise-only"
        for cid, (hand, meas) in sorted(raised.items()):
            print(f"  weight {class_names[cid]}: {hand} -> "
                  f"{meas:.2f} (census {int(census[cid])}px)")
    model = UNet(nclass=args.classes)
    if args.init:
        load_init(model, args.init, args.classes)
        print(f"init from {args.init}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss(weight=class_w,
                                ignore_index=IGNORE_ID)
    samples, gen = dataset(args.data, augment=True, seed=hash(args.tag) % 9999)
    print(f"{args.tag}: {len(samples)} samples, {args.epochs} epochs")
    t0 = time.time()
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        batch_x, batch_y = [], []
        for x, y in gen(ep):
            batch_x.append(x)
            batch_y.append(y)
            if len(batch_x) == 8:
                xb = torch.stack(batch_x)
                yb = torch.stack(batch_y)
                loss = lossf(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
                batch_x, batch_y = [], []
        sched.step()
        print(f"  epoch {ep + 1}/{args.epochs} loss {tot / max(nb, 1):.3f}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    # A v2 model is scored on the v2 val split when it exists;
    # scoring it on v1 val would leave bottomwear/eyewear/
    # headwear with zero support and no IoU at all.
    # Primary val first (val_v2 for a v2 model -- the only
    # split with bottomwear/eyewear/headwear support), then
    # val/val_fb/val_chibi as regression splits so a v2 run
    # cannot hide forgetting the framings train_v2 never shows.
    splits = eval_splits(args.classes)
    val_dir = splits[0]
    evals = {}
    for split in splits:
        iou_s = evaluate(model, [split], class_names)
        miou_s = float(np.mean(list(iou_s.values())))
        evals[split] = {"miou": miou_s, "per_class": iou_s}
        print(f"{args.tag} {split} mIoU {miou_s:.3f}")
        for k, v in iou_s.items():
            print(f"  {k:12s} {v:.3f}")
    iou, miou = evals[val_dir]["per_class"], evals[val_dir]["miou"]
    fb = evals.get("val_fb", {}).get("per_class", {})
    fb_miou = evals.get("val_fb", {}).get("miou")
    os.makedirs(os.path.join(ROOT, "training", "scorecards"), exist_ok=True)
    with open(os.path.join(ROOT, "training", "scorecards",
                           f"unet_{args.tag}.json"), "w") as f:
        json.dump({"tag": args.tag, "val_miou": miou, "per_class": iou,
                   "val_fb_miou": fb_miou, "per_class_fb": fb,
                   "evals": evals,
                   "data": args.data, "epochs": args.epochs,
                   "classes": args.classes, "val_dir": val_dir,
                   "weights": weights_kind,
                   "class_weights": [float(w) for w in class_w],
                   "seconds": time.time() - t0}, f, indent=2)
    if args.export_onnx:
        # Candidate export beside the checkpoint, NEVER over
        # the shipped model (queue item 6 step 8): promotion
        # to amvcharsplit/models/segment_unet.onnx goes
        # through training/export_onnx.py, whose guard runs
        # distill.promotion_judge on this run's scorecard
        # vs the shipped round4 baseline first.
        model.eval()
        out = os.path.join(
            os.path.dirname(os.path.abspath(args.out)),
            f"{args.tag}.onnx")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            torch.onnx.export(model, torch.zeros(1, 4, IMG, IMG), out,
                              input_names=["input"],
                              output_names=["logits"],
                              opset_version=13, dynamo=False,
                              dynamic_axes={"input": {2: "h", 3: "w"},
                                            "logits": {2: "h", 3: "w"}})
        except Exception as e:
            print(f"ONNX export failed ({e}); checkpoint saved -- "
                  f"export later with the legacy exporter + onnx pkg")
            return
        with open(out + ".json", "w") as f:
            json.dump({"classes": class_names, "input_size": IMG,
                       "tag": args.tag}, f, indent=2)
        print(f"ONNX exported -> {out} "
              f"({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
