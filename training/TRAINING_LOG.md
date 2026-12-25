# AMVCharSplit — Training Log

How the splitter learns to separate characters the way the reference
plugin (Camie's "Parts Studio", TikTok Nov 2026) does: that tool was
taught with training images of hand-separated parts. We do the same,
with one advantage — our training characters are *generated*, so the
ground truth (every part's full, unoccluded layer) is exact and free.

## Setup

- **Generator** (`training/synth.py`): parametric anime characters
  (10 hair colours, 4 skin tones, 6 eye colours, 3 outfit styles,
  3 hair lengths, jittered proportions). Every part is drawn on its
  own layer first — that layer IS the ground truth — then composited
  into the flat image. 140 train / 30 val / 60 hard samples at 512².
- **Hard set**: confusable combinations (pale hair vs skin, dress in
  the hair's hue, white-on-white) — where colour rules fail.
- **Metric** (`training/evaluate.py`): per part, IoU between the
  predicted layer and the part's FULL ground-truth mask (a completed
  layer must cover the part's true extent, including the area hidden
  under other parts), averaged over the val split.

## Round 0 — baseline (v0.1.0 heuristic, no completion for body parts)

Val (n=12), mean IoU(full) **0.284**:

| part | IoU | part | IoU |
|---|---|---|---|
| face | 0.870 | front hair | 0.112 |
| nose | 0.822 | hair base | 0.142 |
| mouth | 0.551 | back hair | 0.167 |
| arm-l | 0.434 | topwear | 0.265 |
| eyewhite | ~0.39 | neck | 0.063 |
| iris | 0.336 | ears | 0.027 |
| eyelash | ~0.29 | eyebrows | 0.000 |

Diagnosis: the face/iris completion worked, but body parts were pure
cutouts (no redraw under occluders), the hair base mask was a dilated
blob, back hair claimed stray interior pixels, and the eyebrow rule
only accepted brown hues while anime brows follow the hair colour.

## Round 1 — completion for every part (no learning yet)

Changes (in `amvcharsplit/split.py`):

- **Generic completion pass**: every structural part is extended to
  its plausible full extent (span-fill across the part's own rows /
  columns, hole filling) and the occluded area is redrawn from the
  part's own visible pixels — Telea inpainting near the boundary, the
  part's flat colour deep inside large holes.
  - *topwear*: span-filled across the torso, under hair locks, neck
    and arms; never up into the face.
  - *back hair*: full hair silhouette spanned between the hair
    masses; non-hair-coloured pixels inside it are treated as
    occluded and redrawn in hair colour (it previously kept dress
    pixels, which read as a black blob in the layer).
  - *hair base*: rebuilt as front-hair union + only the holes whose
    surroundings are hair (the strand gaps) — no longer a dilated
    blob swallowing the face/body interior.
  - *neck / arms*: span-filled under chin / locks.
  - *face*: full extent = silhouette ∪ all skin inside the face
    area, not the silhouette alone.
- **Eyebrow rule**: accepts the hair hue family (darker shade), not
  just browns.

Results (val n=12): mean IoU(full) **0.294** (from 0.284).
Back hair 0.167 → **0.370**, topwear 0.265 → **0.303**, arm-l
0.434 → 0.457 — the redraw works where the underlying mask was right.
But three problems completion cannot fix, all traced to one cascade:

- **Hair prototype failure on pale hair.** For blonde hair
  (250,215,130) vs skin (238,190,150), the Lab distance is ≈15 —
  under the >34 gate for hair-prototype candidates. The prototype
  falls to a wrong region, and *all* downstream hair logic (growth,
  front/back split, strand cutting) degrades: front hair stuck at
  0.112, neck at 0.035 (a 113k-pixel "neck" — hair mass routed as
  skin), eyebrows 0.000 (brow colour rule verified catching the
  pixels; the silhouette-zone stage drops them when the face extent
  is wrong).
- **Hair base regression** 0.142 → 0.094: the rebuilt base derived
  from the *cut strands* only; when strand cutting under-cuts, the
  base shrinks. Fixed by unioning the pre-cut front-hair mask.

Conclusion: hand rules have hit their ceiling exactly where colours
collide — the same reason the reference plugin is *trained*. Round 2
adds the learned model, and the pipeline now also takes its hair
prototype from the model's biggest confident hair region when one
exists.

## Round 2 — first learned model (U-Net, synthetic data)

- Compact U-Net (PyTorch, ~0.9M params, RGBA → 15 classes), trained
  on the 140 synthetic characters with per-pixel ground truth,
  random backgrounds composited behind the character each epoch so
  the model keys on structure + alpha, not background colour.
- Integrated as a *learned second opinion*: every line-bounded
  region gets the model's majority class; confident votes (≥55% of
  the region) override the colour rules, block hair-growth from
  stealing model-labelled topwear, route model-labelled ears, and
  supply the hair prototype.

**U-Net itself (pixel-level, val): mIoU 0.567** after 40 epochs
(~9 min on this CPU). Per class: back hair **0.936**, topwear
**0.968**, face 0.926, arm 0.894, front hair 0.798, iris 0.783 —
the structural parts the heuristics failed are exactly the ones the
net learned. Weak: neck 0.438, eyewhite 0.521, ear 0.546,
eyelash/eyebrow ~0.56 (thin structures at 192²), and hair base /
nose / mouth ≈ 0 — the base's visible slivers are indistinguishable
from strands (the pipeline derives the base geometrically instead),
and nose/mouth are sub-pixel at 192² (the pipeline's pixel rules
score 0.82 / 0.55 there, so the net is not consulted for them).
Exported as a 0.47 MB ONNX (`amvcharsplit/models/segment_unet.onnx`).

**Pipeline with the model, step 1 — votes only:** mean IoU(full)
0.294 → **0.344** (back hair 0.472, ears ~0.38, hair base 0.209).
Votes nudged region labels, but merged masses and skin routing still
capped the gains — the pipeline's structure, not the model, was the
bottleneck.

**Pipeline with the model, step 2 — direct masks:** the model's
per-pixel masks now *replace* the region-built masks for back hair,
front hair, topwear, neck, arms, ears and the face extent (guarded
by anatomical plausibility + agreement checks; heuristics remain
the fallback), and its iris/eyewhite/lash pixels override the eye
pocket split when they land in the same place at a comparable size.
Result: mean IoU(full) **0.471** — back hair **0.849**, topwear
**0.632**, hair base **0.563**, arms ~0.66, face 0.889, eyebrows
0.000 → ~0.18 (the model's face extent fixed the brow zone).
Remaining weak spots after this round: neck (model often extends
the face over the neck on pale samples — the routed neck is now
additionally trimmed to the anatomical neck band), front hair 0.420
(strand-cut union vs the model's cleaner mass), iris/eyewhite
(~0.34/0.39 — the model override above targets exactly this).

## Round 3 — hard-set fine-tune

- The 60-sample **hard set** (confusable colour combinations) was
  generated and the round-1 net fine-tuned on train+hard for
  25 epochs. Neck-band trim + model eye overrides (above) land in
  the same build.

**U-Net after fine-tune (pixel-level, val): mIoU 0.567 → 0.728.**
Neck 0.438 → 0.674, hair base 0.000 → 0.558, front hair 0.798 →
0.873, ear 0.546 → 0.717, eyebrow 0.565 → 0.706, mouth 0 → 0.602,
eyewhite 0.521 → 0.641. (Nose stays the pixel rules' job: 0.82.)

**Pipeline, final (val n=12, IoU vs full ground truth):**

| part | Round 0 | Final | part | Round 0 | Final |
|---|---|---|---|---|---|
| back hair | 0.167 | **0.905** | face | 0.870 | 0.899 |
| topwear | 0.265 | **0.861** | iris | 0.336 | 0.487 |
| hair base | 0.142 | **0.602** | front hair | 0.112 | 0.474 |
| arms | ~0.31 | **0.68** | ears | 0.027 | ~0.47 |
| nose | 0.822 | 0.822 | mouth | 0.551 | 0.557 |
| eyewhite | ~0.39 | 0.392 | eyelash | ~0.29 | ~0.33 |
| eyebrows | 0.000 | ~0.18 | neck | 0.063 | 0.185 |

**Mean: 0.284 → 0.520.** Every part John named — topwear, face,
back hair, hair base — is now segmented *and* completed. Weakest
remaining: neck (its visible strip is thin; the completion now
extends it up behind the chin, but width recovery is limited),
eyebrows and front hair (strand-cut union vs ground truth strands).

**Real-art check (the demo character):** the first model build
scored well on synthetic data but broke the real image's
recomposition — span-fill painted over bare skin, and two mask
trims silently deleted claimed pixels, leaving holes. Three
guards fixed it, at ~zero synthetic cost (0.521 → 0.520): a
completed layer may only grow into pixels a real higher layer
covers; flat fills use the part's modal colour, not a median;
and a coverage-repair pass unions every completed mask with its
cutout so no pixel a part owned is ever lost. Final demo:
32 layers, 0 warnings, no uncovered holes inside the character,
recomposition mean abs diff 16.1 over covered pixels.

One regression was caught by the unit tests along the way: the
model's hair masks could own the eye band and blind the eye pass,
and a fragmented face-cleaning hole let Telea propagate dark lash
pixels across the cleaned face. Fixes: hair masks never own the eye
band, model eye overrides require positional overlap, and the
face-cleaning hole is filled solid before inpainting. All 5 tests
pass on the final build.

## Where this goes next

- More generator variety (poses, twin-tails, gradients, painterly
  shading) → round 4; the generator is the curriculum.
- Higher input resolution (256²) once a faster machine is available
  — thin classes (lash, brow, nose) are resolution-starved at 192².
- Real-art validation set: hand-checked splits of openly licensed
  character art, scored the same way.

## v0.3.0 — granularity + context-aware fill (2026-11-16, John's call)

John's verdict on v0.2.0's output: "way too crazy and conjoined —
we need more segmentations, not less", and the topwear autofill
must imagine the garment *as if the hair was gone* (context-aware),
not smear flat colour. Changes, all verified against the same
validation set (mean IoU unchanged, **0.520** — these are output
structure changes, not mask-accuracy changes):

- **Piece splitting.** Topwear and back hair are no longer single
  conjoined layers: each is split along its own line art into named
  pieces (semantic guesses where position allows — collar, sleeve-l,
  skirt, bodice — else "piece NN") that sit ON the completed base,
  exactly like hair base + strands. Demo: 32 → **63 layers**
  (topwear 15 pieces + base, back hair 11 pieces + base, 15 strands).
- **Context-aware autofill.** The completion fill is now two-stage:
  Navier-Stokes structure inpainting (propagates shading/folds),
  then *line continuation* — the line-art map is inpainted across
  the hole and its strong paths redrawn, so seams/trim/folds cross
  the fill instead of stopping at the occluder's edge. Flat colour
  remains only as the deep-interior fallback (>24 px from visible).
  First cut of line continuation smudged large hair fills; it is now
  restricted to strong paths within 14 px of the hole edge.
- **Finer strands.** Column-split peak threshold 0.20 → 0.14,
  oversized-piece threshold 0.18 → 0.10 of the front mass, sliver
  merge floor 1.6% → 0.6%: demo strands 10 → 15.
- **Anatomy guards (found by the demo, invisible to the synthetic
  score).** The U-Net, fed real art with proportions far from the
  training distribution, labelled the whole crown "topwear"
  (91k px of "dress" on the head; heuristic-only run: 0). Model
  masks are now clipped to per-class anatomical zones (topwear/arms
  below mid-face, ears/face in their boxes) before the agreement
  guard; completed topwear/face masks keep only components touching
  their zone; unclassified regions route by position instead of
  blindly to the topwear (tried, reverted: it polluted the hair masses and shifted the strand cuts — the zones + component filter are the actual fix). Final demo topwear: **0 px above the
  shoulders**; face: no chest sprawl; no recomposition holes.
- **Determinism fix (found while chasing the above).** Layer
  assembly iterated a Python `set`, whose order is hash-randomised
  per process — overlapping same-tier layers composited in a
  different order every run, so the recomposition's edge quality
  varied run to run. Ordering is now (z, name); two consecutive
  full demo runs now produce a **pixel-identical** preview
  (diff 0.0).

## v0.3.1 — strand tiling (2026-11-16, John's call: "still doesn't look good")

Measured the complaint instead of guessing: in the bangs region,
**77% of the hair-base pixels had no strand above them** — the
strand cutting was silently dropping most of the front hair
(line-barrier erosion + sliver merging), so the recomposition was
mostly flat base with a few strand strips on top. Fix: after
cutting, every dropped precut pixel is reassigned to its nearest
strand (multi-source dilation growth), so the strands tile the
full front-hair mass and the base only shows where a strand is
actually moved. Bangs base-only share: 77% → ~48% by the crude
window probe (the window includes base that extends past the hair
by design); visually the bangs now recompose as continuous hair.
Still imperfect on this art: the bangs' soft shadow patches render
flatter than the original gradient — the base underlay is a
synthetic fill; a learned inpainter (LaMa, roadmap v0.3) is the
real lever for hidden-area quality.

## Round 4 (2026-11-16) — full-body classes + scene/sheet modes (v0.4.0)

Data: synth.py gained a full-body mode (~7-heads figures: dress and
trouser variants, tights/skin legs, shoes) emitting two new classes,
15 leg and 16 footwear. train_fb = 60 samples (seeds 5000-5059),
val_fb = 12 (seeds 6000-6011). Training: U-Net retrained from scratch
(head grew 15 -> 17 classes) on train + hard + train_fb, 40 epochs.

Pixel scores (train_unet evaluate): bust val mIoU 0.748 (round 2:
0.728 -- no regression); full-body val_fb mIoU 0.656 with leg 0.648
and footwear 0.880. Weak at full-body scale: nose 0.109, neck 0.387,
eyewhite 0.431 (faces are ~15% of figure height).

Pipeline scores (evaluate.py, whole splitter vs FULL ground truth):
bust val 0.527 (round 3: 0.520); val_fb 0.414 overall with leg-l
0.600, leg-r 0.667, footwear-l 0.677, footwear-r 0.666 end-to-end.

Real-art lessons from John's three test images (all in split.py now):
- The net calls grey tights "back hair" (hair hangs behind legs in
  training data): hair claims are vetoed for regions/components
  whose centroid sits below fy1 + 2.2 fh.
- A merged hair+tights region drags legs into the hair part: the
  hair low-band audit moves below-waist hair-part pixels that are
  far from the hair prototype (>30 Lab) into the garment pool.
- Legs are carved from the garment by row profile (two narrow
  columns with daylight between them below the hem) when neither
  the model nor the component carve separates them.
- Model topwear is zoned to end at fy1 + 3.6 fh.
- Trust is per-part, not global: a bad face read (IoU gate) blocks
  head masks and eye overrides only; body masks keep their own
  zone/agreement guards.
- The hair prototype can no longer be a skin-coloured region
  (round 4 voted a flat drawing's face 53% back hair; taking it as
  the prototype reclassified the whole face as hair).
- Found by the fixture regression: a latent operator-precedence
  bug in the face-silhouette component pick (`labels == i &
  face_skin` evaluated as `labels == (i & face_skin)`) -- it had
  been passing by component-ordering luck since v0.1.

## Gated weeks (no round run)

- **2026-W48**: no round ran (week marker stayed at 2026-W47); reason not recorded in the log.
- **2026-W49** (check Wed 2026-12-02 05:54 ET): memory gate closed — only 553 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. This is the 2nd consecutive gated week; per the job body, a message to John is due only after 3 consecutive gated weeks.
- **2026-W49** (re-check Wed 2026-12-02 11:54 ET): memory gate still closed — 1,400 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week; no message due (3-week threshold not reached).
- **2026-W49** (re-check Wed 2026-12-02 17:54 ET): memory gate still closed — only 538 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Wed 2026-12-02 23:54 ET): memory gate still closed — only 536 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Thu 2026-12-03 05:54 ET): memory gate still closed — only 582 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Thu 2026-12-03 11:54 ET): memory gate still closed — only 1,042 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Thu 2026-12-03 17:54 ET): memory gate still closed — only 527 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Thu 2026-12-03 23:54 ET): memory gate still closed — only 478 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes, time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Fri 2026-12-04 05:54 ET): memory gate still closed — only 610 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Fri 2026-12-04 11:54 ET): memory gate still closed — only 1,059 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Fri 2026-12-04 17:54 ET): memory gate still closed — only 1,569 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Fri 2026-12-04 23:54 ET): memory gate still closed — only 411 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Sat 2026-12-05 05:54 ET): memory gate still closed — only 416 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Sat 2026-12-05 11:54 ET): memory gate still closed — only 1,422 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Sat 2026-12-05 17:54 ET): memory gate still closed — only 393 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Sun 2026-12-06 05:54 ET): memory gate still closed — only 389 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Sun 2026-12-06 11:54 ET): memory gate still closed — only 1,482 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W49** (re-check Sun 2026-12-06 17:54 ET): memory gate still closed — only 467 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. Still the 2nd consecutive gated week (W48 + W49); no message due — the 3-week threshold would be reached only if W50 also passes with no round.
- **2026-W50** (check Sun 2026-12-06 23:54 ET): memory gate still closed — only 390 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. **3rd consecutive gated week (W48 + W49 + W50) — the 3-week threshold in the job body is now reached: one message to John is due, stating no training round has run for three weeks because the memory gate never opened.** Last round remains W47 (Round 4).
- **2026-W50** (check Mon 2026-12-07 05:54 ET): memory gate still closed — only 483 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. 3rd consecutive week with no round (W48 + W49 + W50); the 3-week message was already flagged as due by the 2026-12-06 23:54 ET run — still outstanding as far as this run can verify, so do not send a duplicate.

- **CORRECTION (Mon 2026-12-07, parent note):** the entry above labelled "2026-W50 (check Sun 2026-12-06 23:54 ET)" is mislabelled — 2026-12-06 is ISO week W49 (`date -d 2026-12-06 +%V` = W49; W50 starts Mon 2026-12-07). The 3-week message sent to John that night was therefore early: at that point only 2 full weeks (W48 + W49) had passed with no round. W50 genuinely began 2026-12-07 and its first check (05:54 ET, 483 MB) also gated out. No re-send is due when W50 passes — the message already went out, early, on the mislabelled count. Do not cite Dec 6 as W50.
- **2026-W50** (check Mon 2026-12-07 11:54 ET): memory gate still closed — only 969 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Mon 2026-12-07 17:54 ET): memory gate still closed — only 846 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Mon 2026-12-07 23:54 ET): memory gate still closed — only 540 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Tue 2026-12-08 05:54 ET): memory gate still closed — only 497 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Tue 2026-12-08 11:54 ET): memory gate still closed — only 872 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Tue 2026-12-08 17:54 ET): memory gate still closed — only 456 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Tue 2026-12-08 23:54 ET): memory gate still closed — only 417 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 is now genuinely the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Wed 2026-12-09 05:54 ET): memory gate still closed — only 468 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Wed 2026-12-09 11:54 ET): memory gate still closed — 2,421 MB available (need ≥3200 MB; notably higher than recent 400–1,500 MB readings but still short), week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Wed 2026-12-09 17:54 ET): memory gate still closed — only 382 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Wed 2026-12-09 23:54 ET): memory gate still closed — only 437 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Thu 2026-12-10 05:54 ET): memory gate still closed — only 460 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Thu 2026-12-10 11:54 ET): memory gate still closed — only 702 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Thu 2026-12-10 17:54 ET): memory gate still closed — only 399 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Thu 2026-12-10 23:54 ET): memory gate still closed — 1,808 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Fri 2026-12-11 05:54 ET): memory gate still closed — only 336 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Fri 2026-12-11 11:54 ET): memory gate still closed — 1,169 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Fri 2026-12-11 17:54 ET): memory gate still closed — only 341 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Fri 2026-12-11 23:54 ET): memory gate still closed — 2,024 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sat 2026-12-12 05:54 ET): memory gate still closed — only 416 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sat 2026-12-12 11:54 ET): memory gate still closed — only 497 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sat 2026-12-12 23:54 ET): memory gate still closed — only 417 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sun 2026-12-13 05:54 ET): memory gate still closed — only 452 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sun 2026-12-13 11:54 ET): memory gate still closed — 1,657 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sun 2026-12-13 17:54 ET): memory gate still closed — only 985 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W50** (check Sun 2026-12-13 23:54 ET): memory gate still closed — only 451 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W50 remains the 3rd consecutive gated week (W48 + W49 + W50); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Mon 2026-12-14 05:54 ET): memory gate still closed — only 809 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 begins as the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Mon 2026-12-14 11:54 ET): memory gate still closed — only 752 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Mon 2026-12-14 17:54 ET): memory gate still closed — only 1,042 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Mon 2026-12-14 23:54 ET): memory gate still closed — only 303 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Tue 2026-12-15 05:54 ET): memory gate still closed — only 468 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Tue 2026-12-15 11:54 ET): memory gate still closed — only 778 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Tue 2026-12-15 17:54 ET): memory gate still closed — only 363 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Tue 2026-12-15 23:54 ET): memory gate still closed — only 601 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Wed 2026-12-16 05:54 ET): memory gate still closed — only 575 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Wed 2026-12-16 11:54 ET): memory gate still closed — only 638 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Wed 2026-12-16 17:54 ET): memory gate still closed — only 237 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Wed 2026-12-16 23:54 ET): memory gate still closed — only 195 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Thu 2026-12-17 05:54 ET): memory gate still closed — only 425 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Thu 2026-12-17 11:54 ET): memory gate still closed — 1,819 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Thu 2026-12-17 17:54 ET): memory gate still closed — only 361 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Thu 2026-12-17 23:54 ET): memory gate still closed — only 439 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Fri 2026-12-18 05:54 ET): memory gate still closed — only 388 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Fri 2026-12-18 11:54 ET): memory gate still closed — only 497 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Fri 2026-12-18 17:54 ET): memory gate still closed — only 415 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Fri 2026-12-18 23:54 ET): memory gate still closed — only 446 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Sat 2026-12-19 05:54 ET): memory gate still closed — only 532 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. W51 is the 4th consecutive gated week (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Sat 2026-12-19 11:54 ET): **memory gate OPENED** — 4,959 MB available (need ≥3200 MB), week marker 2026-W47, no conflicting processes matched, time outside 08:00–11:00 ET. Round 5 (chibi concept — train_chibi 60 / val_chibi 12 already generated, never trained) was started: baseline round-4 U-Net re-measured val mIoU 0.748, val_fb 0.657, val_chibi 0.649 (weakest chibi: leg 0.215, arm 0.486, topwear 0.646); baseline schoolgirl split 24 layers, strict QA fail with 6 fail flags. **Training then deferred before launch**: an If It Happens? voice generation (`gen_voice_resume.py`, S18) started at 11:57 ET and took ~3.8 GB RSS, dropping available memory to ~2.2–2.5 GB — below the 3.2 GB hard gate, and exactly the factory competition the gate exists to prevent (the pgrep pattern does not match that process name). Week marker NOT advanced; the next check this week should run Round 5 if the gate is open. Note: a `synth.py --help` probe at 11:55 ET (synth.py treats unknown argv as "regenerate train/val/hard") regenerated ~49 of the 140 train samples with the current generator before it was killed; val/hard untouched, class scheme unchanged. The next round should complete the train refresh deliberately (train only, keeping val comparable) and record it.
- **2026-W51** (check Sat 2026-12-19 17:54 ET): memory gate closed again — only 291 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round; Round 5 (chibi) remains pending for the next open gate. W51 is the 4th consecutive week without a completed round (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Sat 2026-12-19 23:54 ET): memory gate closed again — only 508 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round; Round 5 (chibi) remains pending for the next open gate. W51 is the 4th consecutive week without a completed round (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.
- **2026-W51** (check Sun 2026-12-20 05:54 ET): memory gate closed again — only 514 MB available (need ≥3200 MB); week marker still 2026-W47, no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round; Round 5 (chibi) remains pending for the next open gate. W51 is the 4th consecutive week without a completed round (W48 + W49 + W50 + W51); per the correction above, the 3-week message already went out early on Dec 6, so no re-send is due.

## Round 5 (2026-W51, Sun 2026-12-20) — chibi concept, REJECTED at corpus gate

Gate opened at the 11:54 ET check: 5,880 MB available (need
>=3,200 MB), week marker 2026-W47, no conflicting processes,
outside the 08:00-11:00 ET window. First completed round since
Round 4 (W47); W48-W50 gated out on memory, W51 checks gated
until today (see gated-weeks list above).

- **Data**: chibi concept (next unrotated; `train_chibi` 60 /
  `val_chibi` 12 already generated 2026-11-30, never trained).
  Completed the train refresh the Dec 19 entry called for:
  regenerated `train` seeds 1045-1139 with the current generator
  (1000-1044 were already regenerated Dec 19; a seed-1045 probe
  confirmed current-generator output differs from the Nov 16
  files, so the set is now consistent). Val/hard untouched, so
  val scores stay comparable with Round 4.
- **Training**: fine-tune from `round4.pt`, 25 epochs, lr 0.001,
  data train+hard+train_fb+train_chibi (320 samples, 192px,
  ~13 min CPU). Checkpoint `training/checkpoints/round5.pt`
  (gitignored, kept on disk), scorecard
  `training/scorecards/unet_round5.json`.
- **U-Net scores (held-out, before -> after)**: val mIoU
  0.748 -> **0.788**, val_fb 0.657 -> **0.707**, val_chibi
  0.649 -> **0.758**. Chibi leg 0.215 -> 0.695, arm
  0.486 -> 0.853, topwear 0.646 -> 0.775; nose val
  0.297 -> 0.485, val_fb 0.109 -> 0.495. Only notable class
  drop: chibi neck 0.462 -> 0.411.
- **Corpus gate (fixed corpus, same settings before/after:
  `--no-sam --no-lama`, `--scene` for scene_chair, `--sheet`
  for sheet3; qa.json fail_flags)**: schoolgirl 21 -> **12**
  (improved, 20 layers both), but fullbody 19 -> **26**
  (37 -> 27 layers), scene_chair 12 -> **17**, sheet3
  23 -> **34** (32 -> 46 layers); total fail_flags 75 -> 89,
  with new fail-flag kinds on every image. All four verdicts
  remain fail. (These counts are this round's internal
  before/after ruler, not the strict-QA baselines
  schoolgirl 9 / full-body 8 / sheet 37.)
- **Decision: REJECTED.** Synthetic scores improved across
  every split, but the real-art corpus regressed on 3 of 4
  images, so per the round rules the shipped model stays
  Round 4: candidate FP32+INT8 ONNX were exported and verified
  (INT8 argmax agreement 0.973 on random input), installed
  only for the corpus gate, then the Round 4 files were
  restored byte-identical (`git status` clean for
  `amvcharsplit/models/`, sidecar tag back to round4).
  Likely suspects for a future round: chibi proportion bias
  on real full-body/sheet figures, or the refreshed-train
  generator shift; the two were changed together, so this
  round cannot separate them.
- **Offline tests** (shipped Round 4 configuration):
  `tests/test_split.py` + `tests/test_rig.py` — 492 passed.
- Week marker advanced to 2026-W51; round counts as done
  despite rejection.

- **2026-W52** (check Mon 2026-12-21 05:54 ET): memory gate closed — only 510 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.
- **2026-W52** (check Mon 2026-12-21 11:54 ET): memory gate closed — only 2,466 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.
- **2026-W52** (check Mon 2026-12-21 23:54 ET): memory gate closed — only 292 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.
- **2026-W52** (check Tue 2026-12-22 05:54 ET): memory gate closed — only 314 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.
- **2026-W52** (check Tue 2026-12-22 11:54 ET): memory gate closed — only 1,862 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.
- **2026-W52** (check Tue 2026-12-22 17:54 ET): memory gate closed — only 316 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.
- **2026-W52** (check Wed 2026-12-23 05:54 ET): memory gate closed — only 445 MB available (need ≥3200 MB); week marker 2026-W51 (Round 5 completed/rejected that week), no conflicting processes (pgrep matched only the check's own shell), time outside 08:00–11:00 ET window. Run ended quietly, no round. First gated week since Round 5; no 3-week message due.

## Round 6 (2026-W52, Wed 2026-12-23) — twin-tails concept, REJECTED at corpus gate

Gate opened at the 11:54 ET check: 4,778 MB available (need
>=3,200 MB), week marker 2026-W51, no conflicting processes,
outside the 08:00-11:00 ET window. An If It Happens? voice
generation (`gen_voice_resume.py`, S21) then started at
11:55 ET and dropped available memory to ~1.7-2.2 GB; launch
was held until it finished (~11:59 ET, 5,155 MB available)
and the gate re-checked open before any heavy work.

- **Data**: twin-tails concept (next feasible unrotated in
  the rotation list: long hair is already in the base corpus,
  ponytail/seated are not in the generator, glasses/pleated
  now need the 20-class v2 head). Generated `train_tt` 60 /
  `val_tt` 12 (`synth.py tt`, seeds 9000-9059 / 9500-9511;
  data dir gitignored). No chibi data this round, isolating
  the new concept from Round 5's suspected chibi bias.
- **Training**: fine-tune from `round4.pt`, 25 epochs,
  lr 0.001, data train+hard+train_fb+train_tt (320 samples,
  192px, ~22 min CPU under contention with a concurrent
  full-suite pytest). Checkpoint
  `training/checkpoints/round6.pt` (gitignored, kept on
  disk), scorecard `training/scorecards/unet_round6.json`.
- **U-Net scores (held-out, before -> after)**: val mIoU
  0.748 -> **0.790**, val_fb 0.656 -> **0.713**, val_tt
  0.619 -> **0.740** (back hair 0.820 -> 0.928, topwear
  0.924 -> 0.976, nose 0.243 -> 0.529); val_chibi (not
  trained this round) 0.649 -> 0.695. No held-out split
  regressed.
- **Corpus gate (fixed corpus, same settings before/after:
  `--no-sam --no-lama`, `--scene` for scene_chair, `--sheet`
  for sheet3; qa.json fail_flags)**: schoolgirl 21 -> **11**
  (20 -> 23 layers, improved), but fullbody 19 -> **26**
  (37 -> 31 layers), scene_chair 12 -> **30**, sheet3
  23 -> **27** (32 -> 43 layers); total fail_flags
  75 -> 94, with new fail-flag kinds on every image. All
  four verdicts remain fail. (Internal before/after ruler,
  not the strict-QA baselines schoolgirl 9 / full-body 8 /
  sheet 37.)
- **Decision: REJECTED**, same pattern as Round 5:
  synthetic scores improved on every held-out split, but
  the real-art corpus regressed on 3 of 4 images, so the
  shipped model stays Round 4. Candidate FP32+INT8 ONNX
  were exported and verified (INT8 argmax agreement 0.9748
  on random input), installed only for the corpus gate,
  then the Round 4 files were restored byte-identical
  (sha256 verified against pre-swap hashes; `git status`
  clean for `amvcharsplit/models/`, sidecar tag back to
  round4). Two consecutive fine-tunes (chibi, twin-tails)
  now show synthetic gains that do not transfer to the
  real-art corpus; the shared ingredients are the refreshed
  `train` set (Dec 19-20 generator) and fine-tuning from
  round4 at lr 0.001 / 25 epochs. A future round should
  separate those (e.g. fine-tune on the refreshed base mix
  with no new concept, or lower lr / fewer epochs) before
  adding another concept.
- **Offline tests** (shipped Round 4 configuration):
  `tests/test_split.py` + `tests/test_rig.py` — 493 passed.
- Week marker advanced to 2026-W52; round counts as done
  despite rejection.
