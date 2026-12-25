# Hard-example set for student-v2 (2026-12-24)

Manifest: `training/hard_examples.json` — our four characters
(John's schoolgirl, schoolgirl, full-body, 3-view sheet) with
geometry-gated pose anchors (`amvcharsplit/pose.py`, cycle
5383 benchmark), limb capsules, hard labels (clasped hands,
same-navy jacket/skirt, twin-tails, glasses, hosiery,
three-view/tiny canvas, side profile, back view) and known
fresh-split defects per character.

Rules:

- **Eval only, never train.** These characters are the
  promotion gate (character-disjoint): fresh-split crop QA +
  per-class IoU here decides adoption; synthetic mIoU never
  does (Rounds 5/6 lesson).
- Training labels come from teacher pseudo-labels on
  licence-clean art + procedural synthetic with occluded-layer
  ground truth, hard-example mined toward the labels above
  (clasped hands, same-navy, twin-tails, glasses first).
- Pose anchors define where hands/arms/neck objectively are;
  a student that labels the wrist capsule region leg/topwear
  fails the clasped-hands check regardless of IoU.
- schoolgirl.jpg pose is pending (not copied from John's
  file); run `--pose-detector/--pose-keypoints` next heavy
  window and fill the manifest.
- No training run was made building this set (memory gate);
  next round follows the training job's weekly/memory gates.
