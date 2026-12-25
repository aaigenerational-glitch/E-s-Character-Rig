# Consistency training — LayerPSD-quality splits, redraws, cutouts

John's directive 2026-12-24: find layered PSD characters like his
three-view sheets and train the automation on them until it
*consistently* produces LayerPSD-quality splits/redraws/cutouts.
This is the loop spec. It replaces calendar rounds: Rounds 5/6
proved synthetic mIoU can rise while real-art QA falls, so nothing
here promotes on synthetic scores.

## The bar (what "consistent" means)

LayerPSD sample PSD, inspected layer by layer 2026-12-24: complete
arms with hands, bald blank face plate, neck/shoulders trapezoid,
armless torso, legs with hosiery, front/back hair whole masses,
full eye stacks (white/iris/lashes), brows, mouth. Every piece its
own section, hidden parts redrawn complete — hide the occluder,
the piece below is still whole. Their limits are our surpass
targets: arms one piece (we split elbow/wrist), legs together
(we split L/R), front-facing only (we do front/side/back),
no rig (we rig + hair physics + wind).

## Data: layered PSDs are the ground truth

`training/psd_ingest.py` converts each licensed layered PSD into:

- `composite.png` — the flat character (model input),
- `labels_modal.png` — student-v2 20-class visible-pixel truth
  (topmost layer wins; unmapped/unowned opaque px = IGNORE 255,
  never taught as background),
- `labels_amodal/<class>.png` — complete-piece truth under
  occluders (the redraw target),
- `meta.json` — layer→class mapping, unmapped/skipped report,
  licence, source, character id, view.

Corpus rules (hard):

1. **Licence manifest or refusal.** Every PSD needs
   `corpus_manifest.json` entry {licence, source, character_id,
   view}. Missing/empty/"unknown" licence = ingestion refuses the
   whole corpus run. Unresolved-licence art (AnimeSeg weights,
   Live2D samples, closed-splitter outputs incl. the LayerPSD
   sample) is benchmark-only, never training data.
2. **Character-disjoint splits.** Train/val/test split by
   `character_id`, never by image: front/side/back of one
   character stay in one partition, or consistency is memorised,
   not learned.
3. **Eval-only characters stay eval-only.** John's schoolgirl,
   full-body, sheet views (`training/hard_examples.json`) are the
   promotion gate, never training labels.
4. **Unmapped layers are data, not noise.** A rising unmapped
   rate means the name rules or the 20-class taxonomy are wrong
   for that source; fix the mapping, re-ingest, log it. Never
   force-map to fill a class.
5. Target corpus: ≥300 licence-clean characters, ≥100 with
   front+side+back, before claiming consistency. Below that,
   report corpus size with every score.

## Model inputs: pose-heatmap channels

Student-v2 U-Net input = RGBA + pose channels (research verdict
2026-12-24: keypoint heatmaps give +3.8–10.5% relative on part
segmentation; pose-guided priors +6 mIoU semi-supervised):

- 17 keypoint Gaussian heatmaps (`amvcharsplit/pose.py` KEYPOINTS,
  Stax124 anime RTMPose-x anchors, geometry-gated — SimCC score
  is flat/unusable, never a confidence),
- 4 limb-capsule distance channels (arm-l/r, leg-l/r from
  `pose.limb_capsules`), normalised distance, clipped,
- 1 neck-axis channel (shoulder-midpoint → ear-midpoint segment).
- Gated-out anchors = all-zero channels for that keypoint/limb;
  training includes pose-dropout augmentation (random channel
  zeroing + anchor jitter) so the model never depends on pose
  being present or perfect. Side view L/R collapse is a known
  gate-out case, trained as such.
- Two heads: modal 20-class + amodal per-class (sigmoid). The
  amodal head is what learns redraw completeness; modal-only
  training teaches cut-outs, which is the failure John rejected.

## The loop (defect-cell driven, not calendar)

1. **Ingest** new licensed PSDs; check unmapped report.
2. **Mine hard examples by defect cell** on held-out + eval-only
   characters. Cells (from fresh-split evidence): arm-missing,
   hands-in-leg, leg-fused-skirt, neck-speck/absent,
   face-rectangle/baked-features, iris-muddy, eyewhite-oversized,
   hair-fused-body, same-colour garment boundary
   (navy jacket/skirt), twin-tail/braid over shoulders, glasses
   over hair, hosiery/leg boundary, back-view face leakage,
   side-view single-eye-stack.
3. **Targeted data per failing cell**: oversample corpus
   characters exhibiting it; procedural synthetic occluded-layer
   samples (known complete layers, render occluded composite +
   amodal masks) for cells the corpus lacks — synthetic fills
   gaps, it never substitutes for real-art judgement.
4. **Train** (heavy gate: ≥3200 MB available, no competing
   split/train/whisper, not 08:00–11:00 ET; one run at a time).
   Fine-tune from previous checkpoint; head-width mismatch
   refused (existing train_unet rule).
5. **Judge** (below). Fail → back to 2 with the failing cells
   named. Pass → promotion candidate.
6. **Log** every cycle in TRAINING_LOG.md: corpus size/licences,
   cells targeted, per-class IoU held-out, consistency metric,
   crop-QA verdict, adopt/reject + why.

## Promotion gate (all must hold)

- **Fresh real-art crop QA**: split eval-only characters
  (John's schoolgirl/full-body/sheet + held-out PSD characters'
  composites) through the full default path; per-layer
  bounding-box crops inspected against the bar. Strict QA flags
  must not regress vs current baselines (schoolgirl 9 /
  full-body 8 / sheet 37 FAIL) and crops must agree — flag
  movement without crop improvement is not progress.
- **Per-class IoU on held-out characters** (modal + amodal):
  no class regresses >2 IoU points vs shipped model; arm, neck,
  face, iris, eyewhite must improve or hold — these are the
  defect classes.
- **Consistency metric** (below) ≥ threshold on held-out
  three-view characters.
- Synthetic mIoU is reported for diagnosis only. It never adopts.

## Consistency metric (front/side/back piece completeness)

For each held-out character with ≥2 views, per view, score the
expected piece set for that view (front: full set; side: single
eye stack, one arm/leg dominant; back: zero face features):

    completeness(view) = pieces present, own-section, and
                         amodally complete (hide-occluder crop
                         check) / pieces expected(view)
    consistency(character) = min over views of completeness
                             − 0.1 × cross-view contradictions
    (contradiction = piece complete in one view, fused/missing
     in another; face features in back view; hair/body fused)

Report mean + worst-character consistency. **Threshold to claim
"consistent LayerPSD quality": mean ≥ 0.9, worst ≥ 0.75, on
≥20 held-out three-view characters, with crop QA agreeing.**
Below that, the honest report is the number and the failing
cells — not "polished", not a contact sheet of blobs.

## Stopping rule

- **Success stop**: promotion gate passes twice consecutively on
  disjoint held-out sets (guards against a lucky split), then
  the loop drops to maintenance: ingest new PSDs, mine new
  defect cells from John's characters, retrain only on regression
  or new-cell evidence.
- **Stall stop**: three consecutive cycles with no held-out
  per-class IoU gain in targeted cells AND no consistency gain →
  stop training, escalate with diagnosis (data gap vs capacity
  vs label quality) and the specific corpus/architecture change
  needed. More epochs on the same data is not a plan.
- **Never stop** on synthetic scores, flag counts alone, or
  recomposition looks.

## Smoke-train gate

A training run (even smoke) needs: memory ≥3200 MB available,
licensed corpus samples ingested, character-disjoint split
written. Until then the state is "gated", stated plainly with
the missing piece named.
