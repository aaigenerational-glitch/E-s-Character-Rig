"""Ingest layered character PSDs into student-v2 training samples.

John's directive 2026-12-24: find PSD characters like his three-view
sheets and train the automation on them until splits/redraws/cutouts
reach consistent LayerPSD quality. A layered PSD is the only source
that carries BOTH truths at once:

* modal truth  -- what is visible in the composite (topmost layer
  wins per pixel), and
* amodal truth -- the complete piece under its occluders (each
  layer's full alpha), which is exactly the clean/redraw standard:
  hide the occluder, the piece below is still whole.

This module converts one PSD into one training sample directory:

    <out>/<sample_id>/
        composite.png      RGBA composite of visible layers
        labels_modal.png   uint8 class-id map, topmost visible layer
        labels_amodal/<class>.png   uint8 0/255 full-piece mask
        meta.json          layer->class mapping, unmapped report,
                           licence, source, view, character id

Class ids are student-v2 (amvcharsplit/distill.STUDENT_V2_CLASSES,
mirrored in training/train_unet.CLASS_NAMES_V2). Layer names are
matched fuzzily (Live2D/Cubism/Clip Studio naming varies: "Arm L",
"arm_l", "左腕", "Part_Arm_L", "Eye R white", "sclera_r" ...).
Anything that does not match is REPORTED in meta.json as unmapped
and its visible pixels become IGNORE_ID in the modal map -- never
silently taught as background, never guessed into a class.

Licence gate: every corpus entry must carry a licence manifest
entry (JSON: {"licence": ..., "source": ..., "character_id": ...,
"view": ...}). Ingestion REFUSES a PSD whose manifest entry is
missing or has an empty licence field. Unresolved-licence weights/
art never enter training (standing rule; AnimeSeg/Live2D-sample
precedent). The LayerPSD public sample PSD is a benchmark bar,
not training data, unless its licence says otherwise.

psd-tools is an optional dependency (not vendored): pass its path
via PSD_TOOLS_PATH or install it; import failure is a clear error,
not a silent skip.

Usage:
  python training/psd_ingest.py --psd char.psd --manifest entry.json \
      --out training/data/psd_corpus
  python training/psd_ingest.py --corpus-dir ~/workspace/scratch/psd_corpus_20261224 \
      --out training/data/psd_corpus
  (corpus-dir holds *.psd + corpus_manifest.json mapping
   filename -> {licence, source, character_id, view})
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amvcharsplit.distill import STUDENT_V2_CLASSES, IGNORE_ID  # noqa: E402

CLASS_ID = {name: i for i, name in enumerate(STUDENT_V2_CLASSES)}
# STUDENT_V2_CLASSES[0] is "bg"; background layers map there.
ALPHA_ON = 16  # alpha > this counts as piece pixel

# Fuzzy name rules, checked in order, first hit wins. Patterns run
# on the normalised name (lowercase, separators -> space). Order
# matters: specific feature names before generic containers
# ("eye white" before "eye", "front hair" before "hair",
# "lower body" before "body", "handwear/glove" is arm-class in v2
# -- gloves ride hands/arm, there is no handwear class).
_RULES = [
    ("bg", r"\b(background|bg|backdrop)\b"),
    ("eyewhite", r"(eye ?[lr]? ?white|sclera|white of (the )?eye)"),
    ("iris", r"\b(iris|pupil|eyeball)\b"),
    ("eyelash", r"(eyelash|lash|eyelid|lid line|upper lid)"),
    ("eyebrow", r"\b(eyebrow|brow)s?\b"),
    ("eyewear", r"\b(glasses|eyewear|spectacles|goggles)\b"),
    ("nose", r"\bnose\b"),
    ("mouth", r"\b(mouth|lips?|teeth|tongue)\b"),
    ("ear", r"\bears?\b"),
    ("front hair", r"(front hair|bangs|fringe|forelock|ahoge|"
                   r"side ?locks?|front strands?)"),
    ("back hair", r"(back hair|rear hair|hair back|long hair back|"
                  r"ponytail|twin ?tails?|braids?|hair tail)"),
    ("hair base", r"(hair base|scalp|hair cap|base hair)"),
    ("headwear", r"\b(hat|cap|hood(?!ie)|headwear|headband|"
                  r"hair ?ornament|ribbon)\b|^\s*bow\s*$"),
    ("face", r"\b(face|head skin|skin face|cheeks?|blush)\b"),
    ("neck", r"\bneck\b"),
    ("bottomwear", r"(skirt|bottomwear|pants|trousers|shorts|"
                   r"lower body|lowerbody|hips? garment)"),
    ("footwear", r"\b(shoes?|boots?|footwear|sandals?|sneakers?)\b"),
    ("leg", r"\b(legs?|thighs?|calves|calf|knees?|hosiery|"
            r"stockings?|socks?|tights)\b"),
    ("arm", r"\b(arms?|hands?|forearms?|upper ?arms?|sleeves?|"
            r"gloves?|handwear|gauntlets?|wrists?|fingers?)\b"),
    ("topwear", r"(torso|topwear|jacket|blazer|coat|shirt|dress|"
                r"bodice|collar|uniform|hoodie|vest|armor|armour|"
                r"chest|body(?! hair)|outfit|clothes|garment)"),
    ("back hair", r"\bhair\b"),  # bare "hair" = mass behind, safest
]

# Layers that are reference/whole-character duplicates or guides:
# reported as skipped, never labelled (they would double-teach
# every pixel and destroy the modal map).
_SKIP = re.compile(
    r"(whole|reference|ref\b|guide|template|sketch|lineart ref|"
    r"eyes,? brows and mouth|full body ref|merged|flattened)",
    re.IGNORECASE)


def normalise(name):
    return " ".join(re.sub(r"[_\-/|]+", " ", str(name).lower()).split())


def map_layer_name(name):
    """(class_name or None, reason). None = unmapped or skipped;
    reason distinguishes them for the report."""
    norm = normalise(name)
    if _SKIP.search(norm):
        return None, "skipped-reference"
    for cls, pat in _RULES:
        if re.search(pat, norm):
            return cls, f"rule:{pat[:24]}"
    return None, "unmapped"


def _load_psd_tools():
    extra = os.environ.get("PSD_TOOLS_PATH",
                           os.path.expanduser(
                               "~/workspace/scratch/psdtools_lib"))
    if os.path.isdir(extra) and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        from psd_tools import PSDImage
    except ImportError as e:
        raise RuntimeError(
            "psd-tools not available; install it or set "
            "PSD_TOOLS_PATH (expected at "
            "~/workspace/scratch/psdtools_lib)") from e
    return PSDImage


def _leaf_layers(psd):
    """Leaf layers back-to-front (PSD order), with group path.
    Hidden groups/layers are still returned flagged: amodal truth
    often lives in hidden 'whole parts' -- but reference layers
    are skipped by name rule, and hidden non-reference layers are
    amodal-only (they must not paint the modal map)."""
    out = []

    def walk(layers, path, group_visible):
        for layer in layers:
            vis = group_visible and bool(layer.visible)
            if layer.is_group():
                walk(layer, path + [layer.name], vis)
            elif layer.width > 0 and layer.height > 0:
                out.append((layer, path, vis))

    walk(psd, [], True)
    return out


def _layer_alpha(layer, width, height):
    """Full-canvas alpha (uint8) for one layer at its offset."""
    img = layer.composite()
    canvas = np.zeros((height, width), dtype=np.uint8)
    if img is None:
        return canvas
    arr = np.asarray(img.convert("RGBA"))[:, :, 3]
    x0, y0 = int(layer.left), int(layer.top)
    x1, y1 = x0 + arr.shape[1], y0 + arr.shape[0]
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, width), min(y1, height)
    if cx1 <= cx0 or cy1 <= cy0:
        return canvas
    canvas[cy0:cy1, cx0:cx1] = arr[cy0 - y0:cy1 - y0,
                                    cx0 - x0:cx1 - x0]
    return canvas


def check_manifest_entry(entry, psd_name):
    """Licence gate. Raises ValueError with the exact gap."""
    if not isinstance(entry, dict):
        raise ValueError(f"{psd_name}: no licence manifest entry; "
                         "refusing to ingest")
    licence = str(entry.get("licence") or "").strip()
    if not licence:
        raise ValueError(f"{psd_name}: manifest entry has no "
                         "'licence' field; refusing to ingest")
    if licence.lower() in ("unknown", "unresolved", "none", "?"):
        raise ValueError(f"{psd_name}: licence {licence!r} is "
                         "unresolved; benchmark only, not training")
    for field in ("source", "character_id"):
        if not str(entry.get(field) or "").strip():
            raise ValueError(f"{psd_name}: manifest entry missing "
                             f"{field!r}; refusing to ingest")
    return entry


def ingest_psd(psd_path, entry, out_dir):
    """Convert one PSD to a training sample. Returns meta dict."""
    check_manifest_entry(entry, os.path.basename(psd_path))
    PSDImage = _load_psd_tools()
    psd = PSDImage.open(psd_path)
    width, height = int(psd.width), int(psd.height)

    modal = np.zeros((height, width), dtype=np.uint8)  # bg
    amodal = {}          # class -> bool mask (union of its layers)
    mapped, unmapped, skipped = [], [], []
    # back-to-front: later (front) layers overwrite modal pixels.
    for layer, path, visible in _leaf_layers(psd):
        cls, reason = map_layer_name(layer.name)
        rec = {"layer": layer.name, "group": "/".join(path),
               "visible": visible, "class": cls, "reason": reason}
        if cls is None:
            (skipped if reason == "skipped-reference"
             else unmapped).append(rec)
            if visible and reason == "unmapped":
                alpha = _layer_alpha(layer, width, height)
                modal[alpha > ALPHA_ON] = IGNORE_ID
            continue
        alpha = _layer_alpha(layer, width, height)
        mask = alpha > ALPHA_ON
        rec["px"] = int(mask.sum())
        mapped.append(rec)
        amodal[cls] = mask if cls not in amodal else amodal[cls] | mask
        if visible:
            modal[mask] = CLASS_ID[cls]

    composite = psd.composite(color=None, alpha=0.0, ignore_preview=True)
    if composite is None:
        raise RuntimeError(f"{psd_path}: PSD has no composite")
    composite = composite.convert("RGBA")
    # foreground with no mapped/unmapped owner stays bg only where
    # truly transparent; opaque unowned px are IGNORE, not bg --
    # teaching them bg is how arms vanished in Rounds 5/6.
    comp_alpha = np.asarray(composite)[:, :, 3]
    unowned = (comp_alpha > ALPHA_ON) & (modal == CLASS_ID["bg"])
    modal[unowned] = IGNORE_ID

    sample_id = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                       f"{entry['character_id']}_"
                       f"{entry.get('view', 'front')}_"
                       f"{os.path.splitext(os.path.basename(psd_path))[0]}")
    sample_dir = os.path.join(out_dir, sample_id)
    os.makedirs(os.path.join(sample_dir, "labels_amodal"),
                exist_ok=True)
    composite.save(os.path.join(sample_dir, "composite.png"))
    Image.fromarray(modal).save(
        os.path.join(sample_dir, "labels_modal.png"))
    for cls, mask in sorted(amodal.items()):
        if cls == "bg":
            continue
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            os.path.join(sample_dir, "labels_amodal",
                         cls.replace(" ", "_") + ".png"))
    meta = {
        "sample_id": sample_id,
        "psd": os.path.basename(psd_path),
        "size": [width, height],
        "licence": entry["licence"],
        "source": entry["source"],
        "character_id": entry["character_id"],
        "view": entry.get("view", "front"),
        "classes_present": sorted(amodal.keys()),
        "mapped": mapped,
        "unmapped": unmapped,
        "skipped": skipped,
        "modal_ignore_px": int((modal == IGNORE_ID).sum()),
        "amodal_px": {c: int(m.sum()) for c, m in sorted(amodal.items())},
    }
    with open(os.path.join(sample_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def ingest_corpus(corpus_dir, out_dir):
    """Ingest every PSD in corpus_dir per corpus_manifest.json.
    Refuses the whole run if any PSD lacks a licence entry --
    partial ingestion would silently bias the corpus."""
    manifest_path = os.path.join(corpus_dir, "corpus_manifest.json")
    if not os.path.exists(manifest_path):
        raise ValueError(f"{corpus_dir}: no corpus_manifest.json; "
                         "refusing to ingest unlicensed corpus")
    with open(manifest_path) as f:
        manifest = json.load(f)
    psds = sorted(f for f in os.listdir(corpus_dir)
                  if f.lower().endswith(".psd"))
    if not psds:
        raise ValueError(f"{corpus_dir}: no .psd files")
    for name in psds:  # gate first, ingest second
        check_manifest_entry(manifest.get(name), name)
    return [ingest_psd(os.path.join(corpus_dir, name),
                       manifest[name], out_dir) for name in psds]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--psd")
    ap.add_argument("--manifest", help="JSON licence entry for --psd")
    ap.add_argument("--corpus-dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.corpus_dir:
        metas = ingest_corpus(args.corpus_dir, args.out)
    elif args.psd and args.manifest:
        with open(args.manifest) as f:
            entry = json.load(f)
        metas = [ingest_psd(args.psd, entry, args.out)]
    else:
        ap.error("give --corpus-dir or --psd + --manifest")
    for m in metas:
        print(f"{m['sample_id']}: {len(m['classes_present'])} classes, "
              f"{len(m['unmapped'])} unmapped, "
              f"{len(m['skipped'])} skipped, "
              f"ignore {m['modal_ignore_px']}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
