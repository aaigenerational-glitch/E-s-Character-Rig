# AMVCharSplit v0.8 — Improvement Plan

*Written 2026-11-17, from John's direction (research-driven improvement,
a worked example of GOOD, constant scheduled training, decided pipeline
options, and a colorize checkbox) and the 2026-11-17 research sweep
(`~/workspace/research_notes/amvcharsplit-research-20261117-1307/report.md`).
Status: plan + first plumbing (colorize detection/flags, new test image)
landed; the engine work below is the build order, not yet done.*

---

## 0. Reference images — what defines "good"

In `examples/reference/`:

| File | What it actually shows |
|---|---|
| `target_taxonomy_ui.jpg` | A splitter UI mockup: two-tier part list (Major / Detailed) around a full character. Our target layer contract (§1). |
| `target_parts_layout.jpg` | The **numbered exploded diagram**: standing schoolgirl on the left, her split beside her in 10 numbered parts (§3). |
| `target_exploded_numbered.jpg` | A **parts-layout sheet**: every garment piece drawn complete, front *and* back views (blazer front/back, shirt front/back, two skirts, legs, sleeves, wigs). The standard for completion: a piece is drawn as if nothing ever covered it. |
| `good_vs_bad_cutout.jpg` | BAD (✗): parts cut with holes, white gaps, missing chunks — moving a part tears the character. GOOD (✓): every part a complete, filled, clean-edged closed shape, fully separated. |

> **Filename note:** the two middle files' names are swapped relative
> to their contents — the numbered diagram lives in
> `target_parts_layout.jpg`, the layout sheet in
> `target_exploded_numbered.jpg`. This plan refers to images by
> content. The schoolgirl test image (§3) was cropped from the
> numbered diagram, i.e. from `target_parts_layout.jpg`.

---

## 1. Target taxonomy — the canonical layer contract

Adopt the reference UI's two-tier list as the contract every split is
judged against. A split that cannot produce a tier's layer must say
why in `warnings`/`provenance` (the v0.7 "covered by bangs, not
separable" note is the model for honest absence) — silent absence is
a defect.

### Major parts

| Contract name | Current layer name(s) | Status / gap |
|---|---|---|
| Back Hair | `back hair` + `back hair piece NN` | exists |
| Front Hair | `hair base` + `Hair strand NN` | exists (strands over a completed base) |
| Arms | `arm-l/r`, `sleeve-l/r` | exists; sleeve vs arm split is inconsistent across images — unify: `arm` = skin, `sleeve` = garment, both per side |
| Topwear | `topwear` + `topwear piece NN` | exists |
| Legs | `leg-l/r` | exists; **gap:** hosiery (knee socks / tights) is baked into the leg — no `hosiery` class yet |
| Bottomwear | `skirt` | exists for skirts; **rename/alias to `bottomwear`** in the manifest contract (keep `skirt` as the emitted name until the cascade lands, then alias both ways in the AE builders) |
| Shoes | `footwear-l/r` | exists; contract name in UI copy = Shoes, layer name stays `footwear-*` |

### Detailed parts

| Contract name | Current layer name(s) | Status / gap |
|---|---|---|
| Face | `face` (blank plate, completed) | exists — must contain **no** baked-in features (§2) |
| Eyes | `eyewhite-l/r` (+ `_inpainted` twins), `iris-l/r (full circle)` | exists |
| Eyebrows | `eyebrow-l/r` (+ `_inpainted` twins) | exists (v0.7 fallback) |
| Mouth | `mouth` | exists |
| Glasses | — | **GAP: no accessory class at all.** Glasses, hair ribbons, chokers, hats currently get absorbed into hair/topwear. New class `glasses` + generic `accessory` in the cascade taxonomy (§5, step 3) |
| Ears | `ears-l/r` | exists |
| Nose | `nose` | exists |
| Neck | `neck` | exists |
| (ours, extra) | `eyelash-l/r`, `handwear-l/r`, `prop`, `background` | lashes exist (v0.7); **handwear is a gap** — hands exist only inside arm/sleeve layers, but clasped/overlapping hands (see §3) need their own layer to animate |

Z-order/parenting contract (already in `split.py`/`rig.py`, kept):
features parent to `face`, irises to eyewhites, strands to
`hair base`, `glasses`/`accessory` parent to `face`/`topwear`
respectively and sit **above** the features they overlap.

---

## 2. The GOOD standard, per stage

Derived from `good_vs_bad_cutout.jpg` (✓ column) and the numbered
diagram. These are acceptance criteria, not aspirations — the QA
gates in §4 check them.

**Splitting**
- Every part is a **complete closed shape**: its silhouette is the
  part's true silhouette, not the visible-region silhouette.
- No foreign pixels: a layer contains only its own part (the v0.6
  failures — a leg inside back hair, a boot inside a hair piece —
  are exactly the ✗ column).
- Clean edges: no white/background fringe, no detached debris
  (QA detached-fraction gate), L/R pairs within sane asymmetry.
- Every contract layer (§1) present, or an honest recorded absence.

**Cleaning**
- The face plate carries **no baked-in features**: no iris pixels,
  no lash/brow residue (QA face-iris gate), no hair chunks at the
  hairline.
- No segmentation residue anywhere: no smeared inpaint ghosts of
  removed parts on neighbouring layers, no screentone/text remnants
  on panel sources.
- Cleaning never invents: where art is genuinely ambiguous the layer
  records it instead of hallucinating detail.

**Redrawing (completion)**
- Hidden areas are filled **in the part's own palette**: flat cel
  colour first, line continuation at the edges, learned inpainting
  only where a gradient/pattern genuinely continues (§5, step 1).
  A completed layer must never contain a redrawn *other* part.
- **The face exists twice** (numbered diagram, parts 4 + 5): the
  blank plate *and* the features stack that recomposes the faced
  look. Our manifest already models this as `face` + feature layers;
  the standard is that hiding all feature layers leaves a clean,
  complete, *usable* blank face — not a smeared one.
- Garment pieces are completed front-and-back whole (the layout
  sheet): a sleeve is a full sleeve, not the visible crescent.

**Rigging**
- Parenting hierarchy per §1; pivots at anatomical joints; puppet
  pins at joints (guide + attach flow already shipped in v0.5).
- Hair moves as **one system**: a single driver (head angular
  velocity on a CTRL null) feeds every strand chain; strands differ
  only by 1–2 frames of phase lag and a group gain; shared wind;
  no independent per-strand wiggle (§5, step 4).
- A rig is only "good" if moving any single part opens no gap —
  which is why completion (§2) is a rigging requirement, not a
  cosmetic one.

---

### Enforceable gates (qa.py strict QA, v0.8 — added 2026-11-17)

The standard above is now mechanised as **hard pass/fail gates** in
`amvcharsplit/qa.py` (constants block at the top of the strict-gates
section). `qa.json` carries `"verdict": "pass" | "fail"` and
`"fail_flags"` (the fail-level subset; everything older stays a
warning), and the manifest mirrors them as `qa_verdict` /
`qa_fail_flags`. A sheet fails if **any** view fails. Colour method:
family prototypes are anchored as in split.py — hair from the
figure's top region, skin from the face layer, the rest from their
dominant colour cluster (a plain pooled median breaks when the
pool is half contamination) — pixels assigned to the nearest
prototype, match = Lab distance < 42 (the threshold split.py's
purity check uses); prototypes within 12 Lab of each other merge
(colour cannot separate a white dress from white boots).

| Gate | Rule | Threshold |
|---|---|---|
| 1. Hair purity | every hair layer (back hair + pieces, hair base, each strand): hair-family share of its opaque pixels; skin share; largest single foreign family | **fail** if hair < 85%, skin > 2%, or any foreign family > 5% |
| 2. Foreign-colour contamination | every structural layer: cluster of a *different* family's colour | **fail** if > 3% of the layer or > 300 px |
| 3. Arm completeness | front views: arm/sleeve layer present per side; pair balance; size vs the whole figure | **fail** if a side is missing, the smaller arm < 40% of the larger, or either arm < 1.5% of the figure. Side/back views: missing arms = warning only |
| 4. Joined / fused pieces | one-piece layers (arm/leg/footwear pairs, face, neck, every strand and piece): connected components; piece sets: bbox height vs figure height, sibling bbox overlap | **fail** if largest component < 90% or second component > 5%; a piece spanning > 60% of the figure height, or sibling bboxes overlapping > 50% of the smaller |
| 5. Double coverage | pairwise opaque overlap of structural siblings (face plate + ears excluded — features-over-plate is the intended stack; `*_inpainted` twins excluded; a base and *its own* pieces exempt, pieces of the same parent overlapping *each other* are not) | **fail** if overlap > 8% of the smaller layer |

First strict run (2026-11-17, over the saved v6 outputs — see
`examples/user_tests/results/strict_qa_v6_report.md`): both v6
results **fail**, which is the point — these are the gates the v0.8
pipeline (§5) has to pass, not a description of current output.

## 3. Worked example — the schoolgirl (acceptance test)

Source: the standing figure in the numbered diagram, cropped to
`examples/user_tests/schoolgirl.jpg`.

> **Provenance / honesty note:** cropped with PIL from
> `examples/reference/target_parts_layout.jpg` (the file holding the
> numbered diagram — see §0), box (50, 32)–(210, 533). The crop is
> **160×501 px — low resolution**, upscaled ×3 by the sheet/split
> path in practice; fine detail (lash strokes, glasses rims) sits at
> the edge of what the pixels support, and the expected manifest
> below is written with that limit in mind. She is a hard case on
> purpose: side ponytail, glasses, pleated skirt, knee socks, and
> **hands clasped over her chest** — overlapping hands are where
> arm/hand separation usually dies.

The diagram's 10 numbered parts map to our contract as:
1 = front hair (bangs), 2 = back hair + ponytail, 3 = glasses,
4 = face **with** features, 5 = blank face plate, 6 = ribbon
(accessory), 7/8 = arm-l / arm-r (sleeves), 9 = torso (shirt + neck),
10 = skirt (bottomwear).

### Expected layer manifest (what a GOOD split of her emits)

| # | Layer | Kind | Parent | Acceptance check |
|---|---|---|---|---|
| 1 | `back hair` | completed | — | full hair silhouette incl. ponytail mass; zero skin/dress pixels (tall-hair QA gate) |
| 2 | `back hair piece 01…` | cutout | back hair | each ≥50% hair-family pixels (purity gate) |
| 3 | `hair base` | completed | — | bangs area fully tiled by strands above it |
| 4 | `Hair strand 01…N` | cutout | hair base | bangs + both side locks as separate strands; no strand is a non-hair region |
| 5 | `neck` | completed | — | only the neck band; no chest sprawl |
| 6 | `leg-l`, `leg-r` | completed | bottomwear | clean columns, pair asymmetry < ×1.6; socks region noted (hosiery class pending §1) |
| 7 | `footwear-l`, `footwear-r` | cutout | leg-l/r | each ONE coherent loafer anchored at its leg's bottom (anchor sweep) |
| 8 | `bottomwear` (skirt) | completed | — | full pleated skirt incl. the part behind the legs; pleat lines continue across the fill |
| 9 | `topwear` | completed | — | blazer whole: lapels, buttons, the chest area behind the clasped hands filled in blazer palette — **not** skin, **not** hands |
| 10 | `topwear piece NN` | cutout | topwear | collar/lapel pieces only; purity gate applies |
| 11 | `arm-l`, `arm-r` | completed | topwear | full sleeves to the wrist |
| 12 | `handwear-l`, `handwear-r` | cutout | arm-l/r | the clasped hands as their own layers over the chest — **the make-or-break layers of this image** (class is a §1 gap; until it lands, hands must at minimum not be baked into `topwear`) |
| 13 | `face` | completed | — | blank plate: no iris/lash/brow pixels (face-iris QA gate), no hair spikes at the hairline |
| 14 | `eyewhite-l/r` + `_inpainted` twins | cutout/completed | face | both sides present (mirror rescue if one fails) |
| 15 | `iris-l/r (full circle)` | completed | eyewhite-l/r | full discs, symmetric, real-art colour |
| 16 | `eyelash-l/r` | cutout | face | dark rims hugging the eye outline, not blobs |
| 17 | `eyebrow-l/r` + `_inpainted` twins | cutout/completed | face | both present, or an honest "covered by bangs" note per side |
| 18 | `nose`, `mouth` | cutout | face | present, small, on the face midline/lower third |
| 19 | `ears-l/r` | cutout | face | at least the visible side-lock-side ear; honest absence otherwise |
| 20 | `glasses` | cutout | face | **NEW class (§1 gap):** both rims + bridge + temples as one layer, above eyes/brows in z; until the class lands, glasses pixels must not contaminate `eyebrow-*` or the face plate |
| 21 | `accessory` (ribbon) | cutout | topwear | the chest ribbon as its own layer (today it would be swallowed by a topwear piece) |

Plus `preview_all.png` recomposition ≈ the source (necessary, never
sufficient) and a `qa.json` with **zero flags** on rows 1–20.

A future split of `schoolgirl.jpg` is judged against this table row
by row. Rows 12, 20, 21 are expected to fail until the §5 cascade
adds the missing classes — they are recorded as known-gap rows, not
quietly dropped from the table.

---

## 4. Training program — constant, scheduled, gated

### Corpus of test concepts

Fixed corpus: every round is scored on the same images. Sources are
license-clean by construction — **synthetic generator first**; the
research is explicit that Danbooru-derived sets are a license trap
(their "MIT" covers tags/compilation, not images) and are **not**
used, in any round, ever.

| Concept | Corpus image | Source / licence |
|---|---|---|
| Long straight hair, full body | `examples/user_tests/fullbody.jpg` | John's test image (already in repo) |
| Seated pose, scene + furniture | `examples/user_tests/scene_chair.jpg` | John's test image |
| Multi-view sheet | `examples/user_tests/sheet3.jpg` | John's test image |
| Ponytail + glasses + pleated uniform + clasped hands | `examples/user_tests/schoolgirl.jpg` | Cropped 2026-11-17 from the reference diagram John supplied (§3); low-res, provenance recorded there |
| Twin-tails | generator render | Own synthetic generator (`training/synth.py`) — pixel-perfect ground truth by construction |
| Chibi proportions | generator render | Own synthetic generator |
| Male character | generator render | Own synthetic generator |
| B&W manga panel | generator render, greyscale + screentone pass | Own synthetic generator + procedural screentone (FFT-friendly dot patterns); doubles as the colorize test fixture |
| Hair/face variety for distillation | Live2D sample models, teacher-labelled | Live2D sample data under its Free Material License: **ship trained weights only, never redistribute model files**; teacher = the research's SAM body-parsing model, run once, slowly, offline |

New concepts enter the corpus only with a source + licence note in
this table. No exceptions, no "found on the internet" images as
training data (user-supplied *test* images like John's three are
evaluation fixtures, not training data, unless John says otherwise).

### Cadence

- **One training round per week** (aligned with the Wednesday
  checkpoint rhythm), plus an eval-only pass whenever a pipeline
  change lands (§5 steps each end with a corpus eval).
- A round = expand generator variety and/or distill teacher labels →
  train the small U-Net (frozen encoder, 256–384 px, distill /
  fine-tune only — CPU-realistic per the research) → export ONNX
  (INT8) → corpus eval → keep or revert by the gates below. Reverts
  are normal outcomes, recorded in `training/TRAINING_LOG.md`.

### Eval gates (a round or pipeline change ships only if ALL hold)

1. **No QA regression on the fixed corpus:** for each of
   `fullbody.jpg`, `scene_chair.jpg`, `sheet3.jpg`, `schoolgirl.jpg`,
   the new `qa.json` flag set contains no flag the previous accepted
   run didn't have, and detached-fraction / pair-asymmetry numbers
   do not worsen.
2. **Per-layer visual audit** of the fullbody + schoolgirl splits
   (the two hardest): back hair, face, both footwear, strand list,
   eyewhite pair, brow/lash presence — read layer by layer, never
   graded by recomposition.
3. **§3 table:** the schoolgirl split's passing rows do not decrease;
   known-gap rows (12/20/21) are re-checked and their status updated
   in this plan.
4. Offline tests stay green (split + rig suites).

### Resource gate (hard rule, learned 2026-11-16)

Training and heavy splits run **only** when ≥ 3.2 GB RAM is free,
**never** during 08:00–11:00 ET factory windows, and **one at a
time**. (Splits starved the If It Happens? Chatterbox voice retries
on 2026-11-16; the `amvcharsplit-v07-verify` cron already encodes
this gate for verification runs — training rounds use the same
gate, checked before launch, not assumed.)

---

## 5. Pipeline decisions — the v0.8 build order

Decided from the research report's ranked top-5. Each step ends with
a §4 corpus eval.

**Step 1 — Redrawing swap (first; attacks the most visible defect).**
LaMa → **AnimeLaMa** (the anime/manga LaMa fine-tune, via IOPaint's
ONNX/ROI conventions — IOPaint itself is archived, so pin/vendor,
don't depend on upstream) for gradient/pattern holes; **MI-GAN**
(MIT, ~14 MB) for small holes; and **"flat cel first"** as the
default for large flat occlusions: dominant-colour fill + Poisson
seam + line-stub continuation, generative fill last. The v0.7
oversized-hole guard (flat fill when hole > 2× visible) already
points this way; step 1 makes the flat fill *good* (shade bands,
line stubs) instead of a single flat colour.

**Step 2 — Cleaning.**
MangaCleaner-style ONNX inpainting with dynamic-ROI padding for
text/screentone removal on panel sources; **FFT descreening** for
screentone (never blur denoisers — they destroy halftone structure
the splitter relies on); a comic-text detector (ogkalu, Apache-2.0
ONNX — *not* dmMaze's GPL-3.0 one) so scene/panel inputs can strip
lettering before splitting. Clean line-art extraction (sketchKeras
lineage, Apache-2.0) feeds both cleaning QA and step 1's line
continuation.

**Step 3 — Cascade segmentation (replaces heuristic-first).**
Silhouette (BiRefNet, kept; ISNet-anime as the evaluated
alternative) → **distilled U-Net on the 19-class taxonomy** (the
research's teacher taxonomy, extended with `glasses`, `accessory`,
`handwear`, `hosiery` → our §1 contract) → **face-crop U-Net**
(siyeong0 Anime-Face-Segmentation, MIT) for the detailed tier →
GroundingDINO-T (Apache-2.0) + MobileSAM as the named-part rescue
for classes the cascade misses. Heuristics remain as fallback and
as sanity voters, not as the primary signal.

**Step 4 — Rig + hair coupling.**
Rebuild the AE hair system to the production pattern:
- **One driver:** `CTRL_MASTER` computes head angular velocity once;
  every strand chain reads it. Strands differ only by phase lag
  (1–2 frames) and group gain; one shared wind control; clamp +
  low-pass on every output; **independent wiggle() is banned** in
  generated expressions.
- Named CTRL parameters in the Live2D style (Hair Physics, Hair
  Sway, Hair Stiffness, Idle Sway sliders already exist — they get
  wired to the single driver instead of per-strand springs).
- Defaults seeded from Live2D's Hiyori reference tuning (front hair
  pendulum length 3 / mobility 0.95 / delay 0.9; back hair 15 /
  0.95 / 0.8; skirt 10 / 0.9 / 0.6), translated to our spring params.
- **Verlet baking:** an ExtendScript frame-loop pass bakes true
  verlet chain simulation to keyframes for final renders (AE
  expressions are stateless; the live analytic spring stays for
  interactive posing, the bake is for finals).
- Duik Ángela (GPLv3) is the recommended *external* companion for
  users — never copied into this codebase.

**Step 4 addendum — practitioner notes (2026-11-17 TikTok sweep,
`docs/TIKTOK_NOTES_2026-11-17.md`).** Three working animators
(mattxs21, ukekimdokja, ayatobct) independently confirm or sharpen
several step-4/step-1 choices. Design notes only — none of this is
implemented yet:

- **Duplicate-and-heal is the manual completion pass.** ukekimdokja's
  method — duplicate the part onto its own layer, erase it from the
  donor layer, flat-fill the hole with a similar colour — is exactly
  our cutout + completed-twin pattern, and the fill is a *flat
  similar colour*. Practitioner confirmation for the v0.7 rule (and
  step 1's "flat cel first"): large completion areas take flat
  palette fill, not generative redraw.
- **Completion margins sized by expected motion range.** ukekimdokja
  paints the base *past* the eyelid area, over part of the eye white,
  "since some of the graphs require more movement" — our underlap /
  completion margins should be sized by how far the part above them
  is expected to travel, not a fixed few px. A fixed margin tears
  exactly where eased motion overshoots.
- **Eyelid-covers-eyeball QA rule for blink rigs.** An upper-lid
  piece must be able to cover the whole eyeball (or half of it, if a
  lower lid exists) — encode as a QA check on eyelid layers:
  lid height ≥ eyeball height for a full blink. Blink itself =
  puppet-pin bend on the lid pieces + an eased graph, with the
  keyframes copied as a reusable "blink cycle" preset (mattxs21).
- **Pin layout + head anchor.** mattxs21's strand layout is
  root / middle / tip puppet pins (the same 3-point layout our
  PIN_MAP uses), and the head/hair group's **anchor point sits at
  the neck**, so the head turns around the neck rather than its own
  centre — adopt anchor-at-neck as the HEAD-group default in the rig
  builder.
- **"Group strands" panel option.** ukekimdokja: separating every
  strand is optional — per-strand layers *or* one grouped chunk are
  both legitimate, grouped when fine control isn't needed. Add a
  "group strands" option next to Cut hair in the panel, so strand
  granularity is a user choice, not a fixed output.
- **Comp organisation is a feature.** ayatobct renames and
  colour-marks layers and pre-composes per part group ("Hairs
  Front") before animating. The comp builder should emit AE label
  colours and automatic pre-comp grouping by part family (hair,
  face features, garments, limbs) to match how practitioners
  actually organise an MMV project.
- **Optional 3D-layer z-ladder for parallax.** ayatobct gets depth
  from real 3D layers (Draft 3D), not depth maps: optionally enable
  3D on layers with a small z-offset ladder by part depth
  (back hair < body < front hair) so a camera move produces instant
  parallax.

**Step 5 — Data engine.**
The §4 corpus machinery made permanent: generator expansion
(twin-tails, chibi, male, B&W/screentone), the Live2D-sample
distillation path, ONNX INT8 export, and the weekly-round loop
with its gates. This step is what makes steps 1–3 keep improving
instead of being one-off fixes.

---

## 6. Colorize option — design (plumbing landed with this plan)

**Semantics.** A checkbox, off by default: *"AI colorize (B&W
sources only)"*. It is only meaningful when the source is detected
black-and-white. Default behaviour for a B&W source is to **keep it
black-and-white** — colorizing someone's manga panel unasked would
be vandalism, not a feature.

**Detection (landed).** `detect_bw()` in `split.py`: mean HSV
saturation over foreground pixels < `BW_SAT_THRESHOLD` (25 / 255,
≈10%) ⇒ B&W. Foreground-only, so a coloured backdrop can't make a
B&W character read as colour. Known edge: a sepia- or tint-toned
scan reads as colour — recorded as a limitation, not silently
"fixed".

**Pipeline position (decided).** Colorization applies to the loaded
image **after cleaning (§5 step 2) and before splitting**, so every
layer inherits the colour and the splitter's colour-family logic
(hair prototype, part palettes) works on real colour. The hook point
is marked in `split_image` where detection already runs.

**What landed with this plan (honest staging):**
- CLI: `--colorize` / `--no-colorize` (default off).
- Manifest: `source_is_bw` (bool) + `colorize`
  (`"requested"` / `"off"` / `"not_applicable"`) +
  `settings.colorize`.
- Provenance: B&W + off → *"B&W source: kept black-and-white
  (colorize off)"*; B&W + requested → *"colorize requested…"* **plus
  a warning that the engine is not implemented yet and the split is
  still B&W**; colour source + flag → no-op with a warning.
- Both AE panels: the checkbox, wired through the same path as the
  other checkboxes (ScriptUI appends `--colorize`; CEP passes it as
  arg 10 through the host — appended at the end so older saved arg
  strings stay compatible).
- Offline test: `test_bw_detection` (greyscale/screentone synthetic
  ⇒ B&W; colour synthetic ⇒ not; foreground-only judgement;
  manifest fields present).

**Engine (staged, NOT landed — nothing is faked).** Evaluated
options, in the plan's preference order:
1. **Reference-guided palette colorization (local, deterministic):**
   the user supplies a colour reference (e.g. the same character in
   colour); per-region palette transfer onto the cleaned B&W art.
   No training-data problem, CPU-trivial, and the colours are the
   *user's* character's colours. This is the v1 engine candidate.
2. **Per-part palette fill:** split in B&W first, assign a palette
   per semantic part (§1 classes), composite. Needs the part map —
   which argues for a two-pass design; kept as the v2 refinement,
   not the v1, because the decided pipeline position is pre-split.
3. **Learned colorizers** (style2paints / PaintsChainer lineage —
   the research's pointer for an open-source line): licences and
   weights must be verified per-model before any adoption, and
   CPU cost is unproven. **Toona's colorizer is rejected** (closed
   cloud, uploads). No learned colorizer ships until its licence +
   CPU feasibility are verified the same way §4 verifies everything
   else.

Until an engine lands, `--colorize` on a B&W source produces a
correct B&W split whose manifest honestly says `"requested"`.

---

## 7. What this plan deliberately does NOT do

- No cloud splitters/colorizers as dependencies (imagetolayers,
  MangaCutter, Toona — all rejected in the research; their *product
  conventions* — named layers, manifest + rest-image export — are
  adopted, their services are not).
- No Danbooru-derived training data, in any round, ever (§4).
- No version bump: VERSION stays 0.6.0 until a re-split passes the
  §4 gates on real art (the standing v0.7 rule).
- No heavy runs outside the §4 resource gate.
