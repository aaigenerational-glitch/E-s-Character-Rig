# AMVCharSplit

Split **one flat anime character image** into separate, animatable
After Effects layers — back hair, neck, clothing, arms, a **clean blank
face**, eyewhites, **full-circle irises**, eyelashes, eyebrows, nose,
mouth, and the front hair **cut into individual strands** over a hair
base — with the parts that were hidden behind other parts **redrawn**
(completed), so pieces can actually move without leaving holes.

Clean-room, standalone, **local and free**: no API keys, nothing
uploaded, CPU-only. Inspired by the workflow of Camie's "Parts Studio"
demo (TikTok, Nov 2026) — see [docs/ROADMAP.md](docs/ROADMAP.md) for
the full overview of what that video showed, the models used, and the
roadmap.

## Status (v0.7.0 — front/side/back one-click pipeline, 2026-12-25; QA measured 2026-12-15 — read this first)

**v0.7.0:** pick **Front / Side / Back** view in the CEP panel (or CLI `--view front|side|back`), one click **Cut + Clean + Redraw + Auto-Rig**: character finder/pick, clean-all redraw stack, view rules (back = zero face features, side = one eye stack/profile plate, front = full face), then auto-rig with named limbs, IK, guided pins and hair physics + wind presets. Installer/updater in `installer/`. AE-unverified; strict QA still FAILs (below) — feature-complete pipeline, not polished pieces.

The paragraph above is the **target**, not the current result. On the
three reference images the strict per-layer QA (`qa.json`) still
**FAILs**: schoolgirl 9 fail flags, full-body 8, 3-pose sheet 37
(the Dec 15 drops from 10/10 are recorded-absence accounting for
unemitted eyebrows, not better segmentation — the pieces are still
missing).
No split has passed strict QA yet, and pieces are still largely
**cut out rather than cleaned and redrawn** to the reference standard
(complete closed shapes, blank face plate with features only in their
own layers) — that cleaning/redrawing stage is the headline gap, with
prototypes (`neck-clean`, `face-plate`, `hair-base`, …) not yet wired
into `split`. Judge a result by its `qa.json` verdict and per-layer
crops (`crop-sheet`), never by layer count or recomposition.

Known limits: taxonomy gap — `handwear` has no class of its own
(gloves ride skin/garment); `hosiery` is emitted only for a sock
mass bridge-split out of a fused garment piece (tights still ride
the leg), and
glasses/bottomwear training classes are undecided; the AE panels and
rig have **not been verified in real After Effects**; a full
SAM/LaMa split needs roughly 3.2 GB of free RAM and minutes of CPU —
run one split at a time on small machines. Pieces are not polished until a split passes strict QA with crop inspection agreeing.

## Quick start

```bash
pip install -r requirements.txt
python -m amvcharsplit split character.png -o result_folder --clean-all --view front
python -m amvcharsplit find-characters panel.png -o chars --pick 1 --then-split --view side
python -m amvcharsplit combine result_folder --parts "eyebrow-l,eyebrow-r" --name "brows"
```

Options: `--no-remove-bg`, `--no-cut-hair`, `--no-complete-hidden`,
`--no-face-detect`, `--upscale 1|2`, `--underlap N` (0–30 px),
`--line-sensitivity F` (0.4–2.5). Out-of-range values, a
`--palette` without `--colorize`, and `--scene` with `--sheet`
are refused up front instead of being silently ignored or
failing after the split. First run downloads two small MIT models
(BiRefNet matte + anime face detector) from Hugging Face and caches
them locally; images with their own alpha need neither the matte model
nor (with `--no-face-detect`) the detector.

**v0.6 refinement (on by default):** with the MobileSAM and LaMa
weights present (see Models), every part mask is re-cut by SAM at
native resolution, hidden-part completion uses LaMa inpainting, the
eyes are segmented on a high-res face crop with a symmetry rescue,
and every split ships a `qa.json` per-layer quality report. Disable
with `--no-sam` / `--no-lama` for the lighter v0.5 pipeline.

Modes: `--scene` for a character in a setting (adds a background
plate layer and a completed `prop` layer for furniture, foreground
first); `--sheet` for multi-view character sheets (each view split
independently and labelled side / front / back). Full-body images
get leg and footwear parts automatically.

## Rigging (bones, IK, hair physics)

A split result can be turned into a live rigged 2D model in After
Effects:

```bash
python -m amvcharsplit rig result_folder     # writes rig.json + PIN_MAP.txt
```

Then in AE: File > Scripts > Run Script File… >
`AE/AMVCharSplit_Rig.jsx`, and pick the result folder. It builds a
comp with a bone hierarchy (ROOT > TORSO > NECK > HEAD, plus
shoulder/elbow/wrist and hip/knee/ankle chains), every part
parented to its bone, two-bone IK on the arms and legs driven by
CTRL_HAND / CTRL_FOOT nulls, and **hair physics**: each strand and
hair mass runs a damped-spring expression driven by the head bone,
so keyframing BONE_HEAD makes front and back hair lag, wave and
settle on their own. Global controls live on CTRL_MASTER (Hair
Physics on/off, Hair Sway, Hair Stiffness, Idle Sway, per-group
Hair Gain, the wind vector — Direction/Strength/Gust plus seeded
Turbulence — Master Amp/Freq/Delay trims, and IK toggles; wind
presets Still/Soft/Normal/Windy/Storm ship in rig.json).

Puppet pins: Adobe does not let scripts *create* pins (they come
out disabled — the mesh only exists after a human clicks with the
Puppet Pin tool). The builder therefore draws red PIN_GUIDE
markers at the exact joint positions (also listed in PIN_MAP.txt).
Place the pins by hand, rename them as listed, run the script
again and choose **Attach**: each pin gets a Position expression
following the IK joints, so single-layer arms and legs truly bend,
and the garment hem pins follow weighted blends of the root and
hip bones.

Outputs in the result folder: `layers/` (same-canvas RGBA PNGs),
`manifest.json` + `manifest_original.json` (name, kind, z-order,
pivot, parent, bbox per layer), `preview_all.png`,
`preview_exploded.png`, `contact_sheet.png`.

Demo: the stored result in `examples/demo_result/` has **62 layers**
(see `examples/contact_sheet.png`), but it is a **historical
2026-11-16 result with no `qa.json`** — never scored by the current
gates, 24 of its layers are numbered sub-pieces, and it has `arm-l`
only (no `arm-r`, legs, footwear or skirt). It is **not** evidence of
a passing split; see `examples/README.md` for the full inventory.

## After Effects

- **CEP panel** — `AE/cep-extension/` (preview, clickable LAYERS list,
  Restore / Combine / Cut hair / All). Developer-mode install: copy the
  folder to `%APPDATA%\Adobe\CEP\extensions\com.amvcharsplit.panel\`
  (Windows) or `~/Library/Application Support/Adobe/CEP/extensions/com.amvcharsplit.panel/`
  (macOS), set `PlayerDebugMode` to `1` for your CSXS version, restart
  AE, open **Window > Extensions > AMVCharSplit**. A signed `.zxp`
  needs Adobe's signer on macOS/Windows (no Linux signer exists).
- **ScriptUI panel** — copy `AE/AMVCharSplit_Panel.jsx` into AE's
  `Scripts/ScriptUI Panels/` folder, restart AE, open
  **Window > AMVCharSplit_Panel.jsx**. Enable "Allow Scripts to Write
  Files and Access Network" (Preferences > Scripting & Expressions).
  AE pauses while a split runs (~1.5–2.5 min on CPU).

Both panels default **Clean + redraw hidden parts (full stack)** on:
that passes `--clean-all`, the whole clean/redraw stack (blank face
plate, separate brows/lashes/eyes/nose/mouth/ears, hair passes,
palette-band fill, overdraw under hair/arms/collar) as one switch
instead of 25 hand-spelled `--clean-*` flags; uncheck it for the bare
cut-out split. `--clean-hair-reclaim MODEL` (local hair_seg ONNX)
stays explicit. The stack is the default-path candidate, not yet
proven on a fresh split — strict QA baselines still FAIL
(schoolgirl 9 / full-body 8 / sheet 37).

Both panels take a file **or the selected timeline layer** (footage →
its file on disk; a precomp is rendered to a temp movie first), then
build a comp: layers stacked in z-order, anchor point + position set
to each part's pivot, parenting applied (features → face, irises →
eyewhites, strands → hair base).

## Models (all local; MIT / Apache-2.0)

- **Part refinement: MobileSAM** (Apache-2.0, ~41 MB, fetched
  separately — the code looks for `mobile_sam.pt` in
  `~/workspace/tools/models/`; absent = skipped). Re-cuts each part
  mask at native resolution under containment + anatomical-zone
  guards.
- **Pose-prompted pieces: MobileSAM ONNX** (Apache-2.0 encoder/decoder,
  user-supplied paths, never vendored). Pose anchors prompt pieces the
  colour pipeline cannot create (missing arms, clasped hands, fused
  leg); arm/leg masks are intersected with their pose capsule -- raw
  SAM returns the whole jacket for a sleeve prompt. Wired behind
  `--sam-encoder`/`--sam-decoder` + pose anchors (default off):
  missing `sleeve-l/r` sections are created from capsule-constrained
  px claimed by topwear donors; `leg-l/r` are created/repaired from
  colour-gated bottomwear px only (hosiery/footwear never move,
  skirt-coloured bleed stays skirt), and garment px fused into a
  leg section evacuates back to bottomwear between hip and knee;
  sections are named viewer-side like the rest of the manifest;
  clasped hands become one `hands` section evacuated from any donor
  (separated hands `hands-l/r`, wrist pivot, sleeve tuck duplicated
  under the wrist edge). Stored-copy
  measurement on John's split cleared the arm-missing flags; a fresh
  split must still prove it in-pipeline.
- **Completion inpainting: LaMa** (Apache-2.0, ~206 MB, fetched
  separately as `big-lama.pt` in the same folder).
  Falls back to classical CV when absent.
- **Segmentation prior: our own U-Net** (0.47 MB ONNX in
  `amvcharsplit/models/`), trained on synthetic characters rendered
  with exact per-part ground truth — see `training/TRAINING_LOG.md`
  for the rounds and scorecards (validation mean IoU vs full ground
  truth: 0.284 heuristic baseline → **0.520** with the trained model
  + completion). Heuristic rules remain as fallback (`--no-model`)
  and still handle the finest features.
- Foreground matte: BiRefNet lite ONNX (only when the image has no
  usable alpha).
- Face detection: deepghs/anime_face_detection v1.4_s ONNX, with a
  no-download skin-blob fallback.
- Completion otherwise is classical computer vision (span-fill +
  Telea inpainting + flat-colour deep fill, geometric iris
  completion).

## Tests

```bash
for t in tests/test_*.py; do PYTHONPATH=. python "$t" || break; done
PYTHONPATH=. python -m pytest -q tests/test_facecascade.py tests/test_browrecover.py tests/test_headcrop.py \
  tests/test_protos.py tests/test_refine.py tests/test_sceneqa.py \
  tests/test_taxonomy.py tests/test_viewlabel.py  # pytest-only files
```

67 test files (synthetic fixtures + stored-output judges), all
offline. A green suite proves the fixtures, not a real-art split —
only a fresh split passing strict QA plus per-layer crop inspection
does that.

## License

MIT (see `LICENSE`). Model weights keep their own licenses (above).
