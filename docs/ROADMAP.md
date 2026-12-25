# AMVCharSplit — Overview & Roadmap

*Standalone tool (split out of the AMVFX project on 2026-11-16 at John's
direction). This document is the full record: what the reference video
showed, what was built, which AI models are used, what else is needed,
and where it goes next.*

> **Current status (v0.7.0, 2026-12-25 front/side/back one-click
> pipeline; QA baselines measured 2026-12-15):** strict per-layer
> QA still **FAILs** on all three reference images — schoolgirl 9
> fail flags, full-body 8, 3-pose sheet 37 (the drops from 10/10 are
> recorded-absence accounting, not better segmentation). No split has passed
> strict QA; pieces are still largely cut out rather than cleaned
> and redrawn to the reference standard, and that stage is the
> headline gap. v0.7.0 is a feature pipeline (view selector,
> cut+clean+redraw+auto-rig, installer/updater), AE-unverified —
> not a QA pass and not polished pieces. Sections 2–5 below are
> the **historical** build record (v0.1–v0.6, Nov 2026): their
> layer counts, "0 warnings" and candidate-model lists describe
> those builds, not today's measured quality. LaMa and MobileSAM,
> listed as candidates in §3, were adopted in v0.6.0. See README
> "Status" and §6 below for the current honest limits.

---

## 1. What the reference video showed

**Source:** TikTok by **Camie (@camix.bruh)**, video
`7706210514736581901` — https://www.tiktok.com/@camix.bruh/video/7706210514736581901
(1:41, posted ~10 Nov 2026; 16.7K likes / 10K saves at viewing time).
Watched in full via TikTok's official embed player; nothing was
downloaded, liked, or signed into.

**The product in the video — "CAMIE PARTS STUDIO" v1.8.1** — is Camie's
own unfinished After Effects plugin. It is a work-in-progress demo, not
a release: he says it is not public yet, will be shared via his Discord,
and will likely come out with/after his "pack" video. No model names,
code, dataset, or download link appear in the video.

### The workflow it demonstrates

One click on **"Make Layers"** takes a single flat anime character
image inside After Effects 2024 and produces a set of separate,
individually selectable PNG layers in a new composition — every part
named, each ready to animate with normal Transform controls.

Panel inventory (docked right side of AE):

- "Image to split (Blank = selected layer in AE)" + Browse
- Checkboxes: **Remove the background first**, **Cut hair strands**,
  **Irises + hidden face parts** (second demo: "Full-circle irises")
- Dropdowns: **Upscale first: 2x**, **Memory: auto**
- Big **Make Layers** button; **Advanced** section
- **Open an earlier result…** / **Open results folder**
- Preview pane: "All layers together" or a single named piece,
  **Zoom to piece** and **Show context** checkboxes, checkerboard
  (transparency) background
- **LAYERS** list with per-layer thumbnails and buttons
  **Restore / Combine / Cut hair / All**; clicking a layer selects it
  in After Effects. Footer: "Layers are in After Effects. Click a
  layer to see it and select it in After Effects."
- (A second, unrelated panel of his — "CAMIE CUTS CORNER" toolkit —
  is visible but is not the product being demoed.)

### Results shown

- **Demo 1 (pink-haired girl): 25 layers** — iris L (full circle),
  eyewhite-l/r plus `eyewhite-[l/r]_inpainted` duplicates, iris-l,
  eyebrow-l/r plus an inpainted eyebrow, headwear, nose, mouth, face,
  ears-l/r, neck, topwear, handwear-l/r, back hair, front hair.
- Pressing **Cut hair** on the front hair splits it into individual
  strands ("Hair strand 01…10+"), count rising to **37 layers**, with a
  **Hair base** layer underneath the strands. **Combine** merges two
  badly cut strands ("Hair strand 04+05"), count back to 34.
- **Demo 2 (teal-haired girl): 27 layers**, including Hair strand
  00–11, eyelash-l/r, full-circle Iris R/L, and a project folder of
  PNGs (L001–L022) grouped into "Hair strands" / "Iris fx".

### How the "redraw" works — evidence in the video

He never names a model or shows an inpainting step; the completion is
visible in the outputs and in the "Irises + hidden face parts" option:

1. **Irises are rebuilt as complete circles** — "iris L (full circle)" —
   not just the visible crescent, so an eye can look around.
2. **`*_inpainted` twin layers** (eyewhites, eyebrows) sit behind the
   visible versions with the occluding part filled in, so moving the
   visible part doesn't leave a hole.
3. **The face is a clean, blank layer** — no features baked in — so
   eyes/brows/nose/mouth move over it.
4. **A Hair base sits under the cut strands**, so moving a strand
   doesn't expose empty space.
5. Hair splitting was **taught with training images** (a collage in the
   video shows hand-segmented hair examples and Live2D-style physics
   diagrams). He calls the plugin "vibe-coded" and early.

No finished animation, rig, or Live2D model is produced in the video —
the output is the layered cutout itself.

### Design decisions we took from it

- One-click split; **named semantic layers**, not anonymous masks.
- **Completion is a first-class feature**, equal to the cutting.
- Hair strands are a **second pass**, with **Combine** as the repair
  tool and **Restore** to get the original split back.
- Panel UX: source = file *or selected AE layer*; preview + clickable
  layer list that selects in AE; results kept in folders you can reopen.

---

## 2. What AMVCharSplit is (v0.3.0, built 2026-11-16)

A clean-room reimplementation of that workflow as a **standalone,
local, free** tool — no API keys, nothing uploaded, CPU-only.

### Pipeline (`python -m amvcharsplit split image.png -o result/`)

1. **Foreground matte** — the image's own alpha if present, else the
   BiRefNet lite model (below).
2. **Face location** — anime face detector (below); skin-blob fallback
   that needs no download.
3. **Line-art segmentation** — cel outlines bound connected regions;
   regions are classified (skin / hair / clothing / neck / arms /
   ears…) by colour prototypes sampled from the image itself plus
   position rules, with hair grown into shadowed areas by hue family.
   **Since v0.2.0 a trained U-Net's per-pixel masks take over the
   structural parts** (back/front hair, topwear, neck, arms, ears,
   face extent) and its iris/eyewhite/lash pixels refine the eye
   pass — see §3 and `training/TRAINING_LOG.md`.
4. **Face features, pixel-wise** — eyes found as non-skin "pockets"
   inside the face silhouette; iris / pupil / lash split by iris
   geometry; brows by a hair-hue-family stroke rule; nose and mouth
   by colour distance inside silhouette-anchored zones.
5. **Completion (the redraw)** — clean blank face (OpenCV Telea
   inpainting over a solid feature hole); **full-circle irises**
   (fitted disc, mirror-fill, vertical gradient, pupil +
   highlights); **inpainted twins** for eyewhites (iris hole filled)
   and eyebrows (completed under hair); **hair base** under the
   strands; **underlap** (a few px of growth) on movable parts so
   joints don't tear. **Since v0.2.0 every structural part is
   completed the same way** — topwear span-filled across the torso
   under locks/neck/arms, back hair completed to its full silhouette
   in hair colour, neck extended behind the chin, arms column-filled
   — so no layer has an occluder-shaped bite taken out of it.
6. **Hair strand cutting** — front hair split along its line art, with
   column-projection subdivision for large unlined masses, sliver
   merging, and a vertical-band fallback. **Since v0.3.0 the same
   base + pieces pattern applies to the topwear and back hair:**
   each splits along its line art into named pieces (collar,
   sleeves, skirt, bodice when position allows) over its completed
   base, and the completion fill is context-aware (structure
   inpainting + line continuation, so the garment reads as if the
   hair was never there).
7. **Outputs** — same-canvas RGBA PNGs in `layers/`; `manifest.json`
   (name, kind `cutout`/`completed`/`combined`, z-order, **pivot**,
   **parent**, bbox, pixel count) plus `manifest_original.json`;
   `preview_all.png`, `preview_exploded.png`, `contact_sheet.png`.
   Leftover line pixels are claimed by neighbouring parts so the stack
   **recomposes into the original character**.

Also: `python -m amvcharsplit combine result/ --parts a,b --name x`
(the panel's Combine), `--upscale 1|2` (classical cubic + unsharp),
`--no-remove-bg / --no-cut-hair / --no-complete-hidden /
--no-face-detect`, `--underlap N`, `--line-sensitivity F`.
A 1600×1600 image takes ~1.5–2.5 minutes on CPU.

### After Effects integration (`AE/`)

- **CEP panel** (`AE/cep-extension/`, bundle `com.amvcharsplit.panel`):
  mirrors the reference panel — source field + **Use selected timeline
  layer** (footage → its file; precomp → rendered to a temp movie),
  Browse, the three checkboxes, Upscale + Memory selects, Advanced
  (install folder, Python, underlap, line sensitivity), **Make
  Layers**, preview pane (Zoom to piece / Show context), clickable
  **LAYERS** list, **Restore / Combine / Cut hair / All**, Open earlier
  result / results folder.
- **ScriptUI panel** (`AE/AMVCharSplit_Panel.jsx`): compact dockable
  panel, same source modes and one-button split + build.
- **Comp building** (both): PNGs imported into a project folder; layers
  stacked by z-order; each layer's **anchor point and position set to
  its pivot** (full-canvas layers stay aligned, parts rotate around
  their own centres); **parenting applied** (features → face,
  irises → eyewhites, strands → hair base).

### Verified results

- Demo character (1600×1600, pink hair / white dress, generated to
  resemble the video's character): **42 layers, 21 hair strands,
  0 warnings** — back hair, neck, topwear, arm-l/r, face, hair base,
  21 strands, eyewhite twins + eyewhites, full-circle irises,
  eyelashes, eyebrows + twins, nose, mouth. Recomposition matches the
  original (earlier measured run: mean abs diff 9.22 over covered
  pixels); the exploded preview shows genuinely separated, movable
  parts.
- `tests/test_split.py`: 5 tests on a synthetic character, fully
  offline (alpha matte + detector skipped) — manifest/core layers,
  same-canvas + ≥90% coverage, face cleaned under the eyes, iris is a
  full circle, combine works. **All pass.**
- AE JSX/JS syntax-checked with Node; manifest XML validated.
  **Not yet run inside a real After Effects** (no AE on the build
  machine) — same status as AMVFX's AE code.

---

## 3. AI models used

| Piece | Model / method | License | Notes |
|---|---|---|---|
| Foreground matte | **BiRefNet** lite ONNX (`onnx-community/BiRefNet_512x512-ONNX`) | MIT | Only used when the image has no usable alpha. 512px export + memory-frugal ONNX session (the 1024px export OOMs small machines). |
| Face detection | **deepghs/anime_face_detection** `face_detect_v1.4_s` (YOLO ONNX) | MIT | Downloaded from Hugging Face on first use, cached locally. YOLO decode + NMS implemented in NumPy. Skin-blob fallback if unavailable/offline. |
| Face cleaning | OpenCV **Telea inpainting** | (library, BSD) | Classical, not learned. Fills feature holes on the face layer. |
| Iris completion | Geometry + mirror-fill + gradient | — | Fitted disc; no model. |
| Segmentation & classification | **Own U-Net** (15 classes, trained on synthetic characters with exact ground truth — see below) + line-art regions + colour/position rules as fallback | Own model (MIT) | The net's per-pixel masks drive the structural parts; heuristics remain the fallback (`--no-model`) and handle fine features (nose/mouth beat the net at 192²). |
| Hair strands | Line-art barriers + column projection | — | Classical, applied to the model's front-hair mass. |
| Upscale 2x | Cubic + unsharp | — | Classical; no AI upscaler yet. |

**Evaluated and rejected**

- `deepghs/anime_eye_detection` — **OpenRAIL** license (use
  restrictions), rejected under the license-first rule. Eyes are done
  by colour/geometry instead.
- Various research anime-segmentation models — unclear or
  non-commercial licenses; cannot ship.

**Candidate future models (license check first, as always)**

- **LaMa** inpainting (Apache-2.0) — much better face/hair completion
  than Telea.
- **Real-ESRGAN / Real-CUGAN** anime upscalers (BSD-style code; check
  weights + training-data terms) — for the "Upscale first" option.
- **SAM 2** (Apache-2.0) — click-to-fix segmentation corrections in
  the panel.
- A **purpose-trained parts model** — the real fix for segmentation
  quality; blocked on a license-clean annotated dataset (§5).

Runtime: Python 3.10+, NumPy, OpenCV, ONNX Runtime, Pillow,
huggingface_hub (first-run model download ~ tens of MB, then cached).

---

## 4. Other pieces needed

- **After Effects 15+** for the panels (CEP CSXS 9+ or ScriptUI).
  Install today is developer-mode (copy the folder, set
  `PlayerDebugMode=1`) or the ScriptUI Panels folder.
- **A signed `.zxp`** for one-click installs requires Adobe's
  `ZXPSignCmd`, which ships only for **macOS/Windows** — a Mac/Win
  machine (or CI runner) is needed to produce release builds.
- **First-run model downloads** from Hugging Face (BiRefNet + face
  detector). Offline works after caching; images with alpha + the
  skin-blob fallback work with no downloads at all.
- **An installer** (later): Python environment + models + both panels,
  in the spirit of AMVFX's installer but standalone.
- **Test corpus**: a handful of license-clean anime character images
  (varied hair, outfits, line weights) to regression-test
  classification quality — currently one demo image + one synthetic.
- **A real AE machine** for the first in-AE verification pass.

---

## 5. Roadmap

- **v0.1.0 — MVP (done, 2026-11-16).** Pipeline + CLI, CEP + ScriptUI
  panels, combine/restore, demo + tests, this document. Standalone
  project, separate from AMVFX.
- **v0.2 — First contact with real AE.** Run both panels in After
  Effects, fix whatever ExtendScript/CEP reality disagrees with,
  persist panel settings, produce a signed `.zxp` on a Mac/Win
  machine, write the install guide with screenshots.
- **v0.2.0 — Trained segmentation + completion for every part
  (done, 2026-11-16).** The v0.1 build only *cut*: body parts were
  not redrawn under occluders, the hair base was a dilated blob, and
  back hair kept dress pixels. Fixed the way the reference plugin
  does it — **training**: a parametric generator renders characters
  with exact per-part ground truth (full unoccluded layers), a
  compact U-Net learns the separation over multiple rounds
  (baseline rules 0.284 → completion pass 0.294 → model votes 0.344
  → model masks 0.471 → hard-set fine-tune + neck/eye fixes
  **0.520** mean IoU vs full ground truth on held-out characters),
  and every structural part is now completed/redrawn to its full
  extent. Full record: `training/TRAINING_LOG.md`. Remaining weak:
  neck, eyebrows, strand-level front hair.
- **v0.3.0 — Granularity + context-aware fill (done, 2026-11-16).**
  v0.2.0's output read as conjoined masses. Now the big parts split
  like the hair does: topwear and back hair emit a completed base
  (the context-aware autofill — the garment as if the hair was
  gone: structure inpainting + line continuation across the hole)
  plus named pieces over it (collar / sleeves / skirt / bodice when
  position allows), strand cutting is finer, and per-class
  anatomical zones keep the model's masks honest on real art.
  Demo: 63 layers. Record in `training/TRAINING_LOG.md`.
- **v0.4.0 — Full body, scenes, sheets (done, 2026-11-16).** John's
  three test images drove this round. (1) **Full-body support**:
  leg and footwear parts (synthetic generator gained a full-body
  mode; training round 4 added classes 15/16 — pixel IoU leg 0.648 /
  footwear 0.880, pipeline 0.60–0.68 end-to-end), a hair low-band
  audit (merged hair+tights regions hand their non-hair pixels to
  the garment pool) and a row-profile leg carve (two narrow columns
  below the hem). (2) **Scene mode** (`--scene`): foreground-first
  decomposition — background plate (foreground hole inpainted with
  line continuation), a `prop` layer for furniture the matte/
  classifier can separate (completed across the character), then
  the character pieces; body-core and hair-colour vetoes keep the
  prop from eating the character. Honest state: the plate works;
  prop extraction on painterly, intertwined art (a character
  sitting IN the furniture) is weak — an instance-segmentation
  model (SAM-class) is the real fix and the next training step.
  (3) **Sheet mode** (`--sheet`): multi-view character sheets are
  banded by matte column projection, each view split independently
  at high upscale, layers recombined onto the sheet canvas and
  labelled side / front / back from face-detector and part
  evidence. Also fixed en route: a latent operator-precedence bug
  in the face-silhouette component pick that component ordering
  had been masking since v0.1. Demo: 69 layers; bust pipeline
  score 0.527 (was 0.520). Record: `training/TRAINING_LOG.md`.
- **v0.5.0 — Rigging: bones, IK, hair physics (done, 2026-11-16).**
  `python -m amvcharsplit rig <result>` generates rig.json from a
  split manifest: a bone hierarchy placed from the parts' own
  geometry (limb joints are row-profile medians of the real pixels,
  so split debris can't drag a hip to the waist), two-bone IK
  chains for arms/legs with the bend branch solved and verified in
  Python at build time, per-strand spring parameters, and puppet-
  pin specs. `AE/AMVCharSplit_Rig.jsx` builds the rigged comp:
  bones as nulls, parts parented with pivots, IK rotation
  expressions driven by CTRL_HAND/FOOT nulls, and hair physics —
  a damped spring per strand/hair mass driven by BONE_HEAD's
  angular velocity (fling) and tilt (lean), plus idle sway; gains
  were tuned by simulating the exact expression math (a 25° head
  snap now flings hair ~20° and settles in ~2 s; the first tuning
  flung 65–78°, which the simulation caught before AE ever saw
  it). Global controls on CTRL_MASTER. **Puppet pins are the one
  hard platform limit**: Adobe never exposed pin creation to
  scripting (API-created pins are disabled; the mesh exists only
  after a human clicks with the Puppet Pin tool — Duik has the
  same constraint), so the builder draws PIN_GUIDE markers +
  PIN_MAP.txt; pins placed and renamed by hand are then wired by
  re-running the script in Attach mode (pin Position expressions
  follow the IK joints; garment hem pins follow weighted bone
  blends — the AE-native form of skinning weights). Verified:
  rig tests (incl. IK reconstruction and fragment-resistance),
  JSX + all 17 generated expression templates syntax-checked.
  NOT yet run in a real After Effects — first-run quirks are
  possible; the build log lands in the comp comment.
- **v0.6.0 — Real segmentation foundation (done, 2026-11-16).**
  John's verdict on v0.4.0 ("still isn't good", per-layer
  inspection confirmed: eyes baked into the face, debris in the
  legs, dress shredded) traced to grading by recomposition and a
  192px toy U-Net that doesn't transfer to real art. v0.6 replaces
  the foundation instead of patching it: **MobileSAM** (Apache-2.0,
  local) refines every part mask at native resolution, prompted
  from the prior's eroded core with neighbour negatives, accepted
  only on core-recall / score / size containment and clipped to
  per-part anatomical zones; **LaMa** (Apache-2.0, local) replaces
  classical inpainting inside completion; a **high-res eye pass**
  works on a 3–4× face crop (dark-lash anchoring in the eye band,
  SAM eye mask with ellipse trim, hue-grown iris, and a
  symmetry-first mirror rescue: a side that reads messy — white
  sprawl, mostly-black iris — is replaced by the mirrored clean
  side, cut from the real art); a **footwear rescue** rebuilds a
  boot from its own leg column when the prior fails validity; a
  **debris sweep** drops components far from each part's main
  mass; scene mode gains a **SAM furniture pass** (saturated-red
  anchors → SAM recovers furniture the body-core veto deleted,
  incl. parts the matte called background — the saved alpha no
  longer lets the matte zero out prop pixels). Per-layer **QA**
  (`qa.json`: detached fraction, L/R asymmetry, iris presence)
  ships with every split. Verified on John's three test images
  with per-layer visual inspection: full-body — legs 31,687 /
  31,744 px (were debris-filled and 25k/39k asymmetric), both
  eyes clean and symmetric (were: no eye layers at all), rescued
  boot layer coherent; scene — chair prop now includes the seat
  cushion (53.9k px mask, were 8.5k of side slivers); sheet —
  52 layers, views labelled side/front/back, detail bounded by
  the 268×188 source. Known remaining defects: footwear-l still
  fragments on the full-body image (asymmetry ×2.7 flagged by
  QA), face plate can carry small hair chunks at the hairline,
  scene prop span-fill can catch slivers of the sitter's clothes.
  Models are NOT bundled (MobileSAM ~41 MB, LaMa ~206 MB, both
  fetched separately; `--no-sam` / `--no-lama` fall back to the
  v0.5 pipeline). SAM/LaMa stages roughly double CPU time and
  peak memory — run one split at a time on small machines.
- **v0.7 — Per-layer defect fixes (started 2026-11-16; still
  unproven — no re-split has passed strict QA as of 2026-12-14, so
  VERSION remains 0.6.0).**
  Code fixes landed from a per-layer audit of the v6l full-body
  split; **not yet verified by a re-split** (version stays 0.6.0
  until one passes). (1) Completion oversized-hole guard: a hole
  >2× the visible part is flat/mode-filled with edge-only line
  continuation — LaMa/NS may no longer redraw a leg/boot/face
  inside back hair or hair base. (2) Face hole rebuilt from the
  FINAL hi-res eye/brow/lash masks (dilate 3) with an iris-colour
  residual check + re-run; QA flags `face: iris pixels remain in
  face layer`. (3) Footwear anchor sweep: the boot component is
  the one touching its leg's bottom rows (or the lowest), not the
  largest — kills the leg-slab footwear-l. (4) Hair purity:
  strands and back-hair/topwear pieces <50% family-coloured are
  dropped and re-homed via leftover-claim / the completed base.
  (5) Eyewhite mirror rescue in `split.py` and
  `refine.detect_eyes_hires` (v6l had eyewhite-l, no eyewhite-r).
  (6) QA gates: tall (>85% canvas height) hair layers >10%
  non-hair-coloured in the original are flagged. (7) Brow/lash
  extraction: v6l shipped NO eyebrow and NO eyelash layers at all
  (the primary brow rule's per-component ≥90 px filter drops a
  native-res brow stroke fragmented by bang lines, silently; the
  lash wiring depended on the hi-res dict's "lash" entry surviving
  its downscale/hair clip and was only wired on one branch).
  Eyelashes are now derived from the FINAL eye masks for every eye
  (eye island minus iris ∪ eyewhite, cleaned to the upper-rim
  components) and folded into the face-cleaning hole; brows get a
  per-eye band fallback (bang-line fragments dropped, the rest
  grouped before shape filtering against the iris size) that emits
  the cutout + inpainted twin, or records "eyebrow-{side}: covered
  by bangs, not separable" when hair fills >70% of the band. QA
  flags one-sided eyebrow pairs, a brow missing with no bangs
  note, and wholesale missing brow/lash features. Offline tests
  (5 split + 3 rig) pass; the heavy SAM/LaMa re-split that proves
  these on the three test images is still to come.
- **v0.3 — Completion quality.** LaMa inpainting option (replacing/
  complementing Telea), AI upscale option (license-cleared), edge
  defringing, more generator variety (poses, twin-tails, gradients)
  → training round 4, 256² model input when a faster machine is
  available, real-art validation set.
- **v0.4 — Workflow depth.** Batch folder mode; multi-character images
  (split per detected face, merged manifest); PSD export alongside
  the AE comp; panel-side click-to-fix (SAM 2) for misclassified
  regions; strand editor touch-ups beyond Combine.
- **v1.0 — Release polish.** Installer (env + models + panels),
  example gallery, docs site, tagged release.

**Risks / open questions**

- Learned segmentation can still mislabel art far from the training
  distribution (painterly, chibi, busy backgrounds); more generator
  variety + a real-art validation set are the v0.3 fix, Combine +
  Restore the manual ones until then.
- Adobe is steering developers from CEP to UXP; AE's UXP support is
  still limited, CEP remains the practical route today — recheck at
  v0.4.
- Left/right assignment for back-hair masses at the frame edges is
  genuinely ambiguous from one flat image; may need a user toggle.
- Centre bangs can stay partly grouped when the art has no separating
  line art (the column-projection fallback helps, imperfectly).

## 6. Honest limits today (2026-12-15)

- **Quality:** strict QA FAILs on every reference image (schoolgirl
  9, full-body 8, sheet 37 fail flags). Output is still mostly
  cut-out: occluded/empty areas are not yet cleaned and redrawn as
  complete shapes to the reference standard; the cleaning/redrawing
  prototypes are not wired into `split`. Never judge by layer count
  or recomposition — per-layer crops only.
- **Taxonomy gap:** `handwear` has no class of its own; `hosiery`
  is emitted only for a sock mass bridge-split out of a fused
  garment piece (tights still ride the leg);
  glasses/bottomwear training classes are undecided, so those
  pieces ride neighbouring classes and can fuse or vanish.
- Single character (largest face wins); cel-shaded art works best;
  the U-Net was trained on synthetic characters, so unusual real art
  can still be mislabelled (heuristics + `--no-model` fallback kept);
  neck / eyebrow / strand-level scores are the weakest.
- **Unverified:** AE panels and rig in real After Effects; blink /
  eye-motion judged from stored manifests only (schoolgirl lids are
  mostly invented — 22% skin in the travel path).
- **Cost:** a full SAM/LaMa split needs roughly 3.2 GB of free RAM
  and minutes of CPU; upscale is classical, not AI. VERSION stays
  0.6.0 until strict QA passes with crop inspection agreeing.
