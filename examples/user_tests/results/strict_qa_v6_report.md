# Strict QA — v6 outputs re-graded (2026-11-17)

The five strict gates from `docs/PLAN_v08.md` §2 (implemented in `amvcharsplit/qa.py`) run over the two saved v6 results — layer PNGs only, no model runs. The previous qa.json files are backed up as `qa_v6.json` in each result dir; the new strict qa.json replaces them. Both results **FAIL**. That is the correct verdict: these are the defects the v0.8 pipeline has to stop producing.

**The gates, in one line each:** (1) hair layers must be ≥85% hair-coloured, ≤2% skin, ≤5% any other family, and their dominant colour must be hair; (2) no structural layer may hold >3% (or >300px) of another family's colour, or have a foreign dominant colour; (3) front views need both arms, balanced (smaller ≥40% of larger) and ≥1.5% of the figure each; (4) parts that must be one piece must be one connected component (largest ≥90%, second ≤5%), pieces may not span >60% of the figure or overlap sibling bboxes >50%; (5) structural siblings may not overlap >8% of the smaller layer (base + its own pieces exempt).

## Full-body split — `out_full_v6l`

**Verdict: FAIL** — 102 fail flags (113 flags total incl. warnings).

Fail flags by gate: Gate 1: 16, Gate 2: 40, Gate 4: 2, Gate 5: 44.

### Gate 1 — hair purity (16)

- Hair strand 01: 13% non-hair pixels (other/unmatched 5%, footwear/leg 4%, bottomwear/skin/topwear 3%) -- fails hair purity
- Hair strand 02: 83% non-hair pixels (footwear/leg 33%, other/unmatched 30%, bottomwear/skin/topwear 21%) -- layer is mostly body, not hair
- Hair strand 03: 83% non-hair pixels (other/unmatched 33%, bottomwear/skin/topwear 29%, footwear/leg 21%) -- layer is mostly body, not hair
- Hair strand 04: 16% non-hair pixels (other/unmatched 14%, bottomwear/skin/topwear 1%) -- fails hair purity
- Hair strand 05: 46% non-hair pixels (other/unmatched 26%, footwear/leg 14%, bottomwear/skin/topwear 5%) -- fails hair purity
- Hair strand 06: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- Hair strand 06: 50% non-hair pixels (footwear/leg 50%) -- layer is mostly body, not hair
- back hair: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- back hair: 71% non-hair pixels (footwear/leg 44%, other/unmatched 17%, bottomwear/skin/topwear 9%) -- layer is mostly body, not hair
- back hair piece 01: dominant colour is bottomwear/skin/topwear-coloured, not hair -- layer is not hair at all
- back hair piece 01: 90% non-hair pixels (bottomwear/skin/topwear 70%, footwear/leg 13%, other/unmatched 7%) -- layer is mostly body, not hair
- back hair piece 03: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- back hair piece 03: 53% non-hair pixels (footwear/leg 53%) -- layer is mostly body, not hair
- back hair piece 04: 99% non-hair pixels (other/unmatched 91%, footwear/leg 4%, bottomwear/skin/topwear 4%) -- layer is mostly body, not hair
- back hair piece 05: 90% non-hair pixels (other/unmatched 53%, bottomwear/skin/topwear 29%, footwear/leg 8%) -- layer is mostly body, not hair
- hair base: 34% non-hair pixels (footwear/leg 25%, other/unmatched 5%, bottomwear/skin/topwear 4%) -- fails hair purity

### Gate 2 — foreign-colour contamination (40)

- Hair strand 01 contains bottomwear/skin/topwear-coloured cluster (108px, 3% of the layer)
- Hair strand 01 contains footwear/leg-coloured cluster (141px, 4% of the layer)
- Hair strand 02 contains bottomwear/skin/topwear-coloured cluster (607px, 21% of the layer)
- Hair strand 02 contains footwear/leg-coloured cluster (966px, 33% of the layer)
- Hair strand 03 contains bottomwear/skin/topwear-coloured cluster (4072px, 29% of the layer)
- Hair strand 03 contains footwear/leg-coloured cluster (2870px, 21% of the layer)
- Hair strand 05 contains bottomwear/skin/topwear-coloured cluster (131px, 5% of the layer)
- Hair strand 05 contains footwear/leg-coloured cluster (363px, 14% of the layer)
- Hair strand 06 contains footwear/leg-coloured cluster (11128px, 50% of the layer)
- arm-l contains footwear/leg-coloured cluster (1812px, 10% of the layer)
- arm-l contains hair-coloured cluster (1454px, 8% of the layer)
- arm-r contains footwear/leg-coloured cluster (2173px, 10% of the layer)
- arm-r contains hair-coloured cluster (1605px, 8% of the layer)
- back hair contains bottomwear/skin/topwear-coloured cluster (9726px, 9% of the layer)
- back hair contains footwear/leg-coloured cluster (45794px, 44% of the layer)
- back hair piece 01 contains bottomwear/skin/topwear-coloured cluster (4797px, 70% of the layer)
- back hair piece 01 contains footwear/leg-coloured cluster (875px, 13% of the layer)
- back hair piece 03 contains footwear/leg-coloured cluster (9553px, 53% of the layer)
- back hair piece 04 contains bottomwear/skin/topwear-coloured cluster (91px, 4% of the layer)
- back hair piece 04 contains footwear/leg-coloured cluster (103px, 4% of the layer)
- back hair piece 05 contains bottomwear/skin/topwear-coloured cluster (862px, 29% of the layer)
- back hair piece 05 contains footwear/leg-coloured cluster (243px, 8% of the layer)
- face contains footwear/leg-coloured cluster (850px, 11% of the layer)
- face contains hair-coloured cluster (646px, 8% of the layer)
- footwear-l contains bottomwear/skin/topwear-coloured cluster (165px, 5% of the layer)
- footwear-l contains hair-coloured cluster (552px, 17% of the layer)
- footwear-r contains bottomwear/skin/topwear-coloured cluster (934px, 11% of the layer)
- footwear-r contains hair-coloured cluster (2146px, 24% of the layer)
- hair base contains bottomwear/skin/topwear-coloured cluster (1464px, 4% of the layer)
- hair base contains footwear/leg-coloured cluster (9463px, 25% of the layer)
- leg-l contains hair-coloured cluster (9208px, 28% of the layer)
- leg-r contains hair-coloured cluster (12214px, 37% of the layer)
- neck contains footwear/leg-coloured cluster (584px, 16% of the layer)
- neck contains hair-coloured cluster (337px, 9% of the layer)
- skirt contains footwear/leg-coloured cluster (2084px, 3% of the layer)
- skirt contains hair-coloured cluster (492px, 1% of the layer)
- topwear contains footwear/leg-coloured cluster (4525px, 5% of the layer)
- topwear contains hair-coloured cluster (7515px, 9% of the layer)
- topwear piece 02: dominant colour is hair-coloured, not topwear -- layer is not topwear at all
- topwear piece 02 contains hair-coloured cluster (4304px, 95% of the layer)

### Gate 4 — joined / fused pieces (2)

- footwear-l: 3 separate components (largest 51%), not one piece
- Hair strand 02 and Hair strand 03: piece bboxes overlap 91% -- pieces not separated

### Gate 5 — double coverage (44)

- Hair strand 01 and Hair strand 03 double-cover 20% of Hair strand 01
- Hair strand 01 and arm-l double-cover 8% of Hair strand 01
- Hair strand 01 and back hair double-cover 51% of Hair strand 01
- Hair strand 01 and skirt double-cover 32% of Hair strand 01
- Hair strand 01 and topwear double-cover 77% of Hair strand 01
- Hair strand 02 and Hair strand 03 double-cover 71% of Hair strand 02
- Hair strand 02 and back hair double-cover 96% of Hair strand 02
- Hair strand 03 and arm-l double-cover 9% of Hair strand 03
- Hair strand 03 and back hair double-cover 83% of Hair strand 03
- Hair strand 03 and skirt double-cover 16% of Hair strand 03
- Hair strand 03 and topwear double-cover 37% of Hair strand 03
- Hair strand 04 and back hair double-cover 88% of Hair strand 04
- Hair strand 04 and leg-l double-cover 19% of Hair strand 04
- Hair strand 04 and leg-r double-cover 25% of Hair strand 04
- Hair strand 04 and skirt double-cover 17% of Hair strand 04
- Hair strand 04 and topwear double-cover 11% of Hair strand 04
- Hair strand 05 and arm-r double-cover 9% of Hair strand 05
- Hair strand 05 and back hair double-cover 93% of Hair strand 05
- Hair strand 05 and back hair piece 02 double-cover 49% of back hair piece 02
- Hair strand 06 and back hair double-cover 96% of Hair strand 06
- Hair strand 06 and leg-r double-cover 99% of Hair strand 06
- arm-r and skirt double-cover 9% of arm-r
- arm-r and topwear double-cover 16% of arm-r
- arm-r and topwear piece 02 double-cover 48% of topwear piece 02
- back hair and footwear-l double-cover 62% of footwear-l
- back hair and footwear-r double-cover 15% of footwear-r
- back hair and hair base double-cover 100% of hair base
- back hair and leg-l double-cover 63% of leg-l
- back hair and leg-r double-cover 96% of leg-r
- back hair and neck double-cover 100% of neck
- back hair and topwear double-cover 14% of topwear
- back hair and topwear piece 01 double-cover 81% of topwear piece 01
- back hair piece 01 and hair base double-cover 73% of back hair piece 01
- back hair piece 02 and hair base double-cover 81% of back hair piece 02
- back hair piece 02 and topwear double-cover 13% of back hair piece 02
- back hair piece 03 and footwear-l double-cover 35% of footwear-l
- back hair piece 03 and leg-l double-cover 98% of back hair piece 03
- back hair piece 04 and footwear-r double-cover 73% of back hair piece 04
- footwear-l and leg-l double-cover 51% of footwear-l
- hair base and leg-r double-cover 51% of leg-r
- hair base and topwear double-cover 10% of hair base
- neck and topwear piece 01 double-cover 12% of neck
- skirt and topwear double-cover 96% of skirt
- skirt and topwear piece 02 double-cover 27% of topwear piece 02

## 3-pose sheet — `out_sheet_v6`

**Verdict: FAIL** — 209 fail flags (228 flags total incl. warnings; strict warnings: 2).

Fail flags by view: side: 79, front: 44, back: 86.

- ⚠ warning: side: no arm layers at all in this side view
- ⚠ warning: back: no arm layers at all in this back view

### View: side

**Gate 1 — hair purity** (16)

- Hair strand 02: dominant colour is footwear-coloured, not hair -- layer is not hair at all
- Hair strand 02: 100% non-hair pixels (footwear 46%, other/unmatched 45%, skin 9%) -- layer is mostly body, not hair
- Hair strand 03: dominant colour is footwear-coloured, not hair -- layer is not hair at all
- Hair strand 03: 100% non-hair pixels (footwear 71%, other/unmatched 16%, topwear 7%, skin 5%) -- layer is mostly body, not hair
- Hair strand 04: 100% non-hair pixels (other/unmatched 50%, footwear 28%, topwear 16%, skin 6%) -- layer is mostly body, not hair
- Hair strand 05: dominant colour is footwear-coloured, not hair -- layer is not hair at all
- Hair strand 05: 100% non-hair pixels (other/unmatched 50%, footwear 47%, skin 2%, topwear 1%) -- layer is mostly body, not hair
- Hair strand 06: 100% non-hair pixels (other/unmatched 74%, skin 26%) -- layer is mostly body, not hair
- back hair: 89% non-hair pixels (other/unmatched 51%, footwear 19%, topwear 10%, skin 8%) -- layer is mostly body, not hair
- back hair piece 01: dominant colour is footwear-coloured, not hair -- layer is not hair at all
- back hair piece 01: 99% non-hair pixels (other/unmatched 43%, footwear 36%, skin 12%, topwear 7%) -- layer is mostly body, not hair
- back hair piece 02: 69% non-hair pixels (footwear 30%, other/unmatched 19%, topwear 17%, skin 3%) -- layer is mostly body, not hair
- back hair piece 03: 69% non-hair pixels (footwear 38%, other/unmatched 18%, skin 9%, topwear 4%) -- layer is mostly body, not hair
- back hair piece 04: 81% non-hair pixels (other/unmatched 50%, footwear 14%, topwear 11%, skin 7%) -- layer is mostly body, not hair
- hair base: dominant colour is footwear-coloured, not hair -- layer is not hair at all
- hair base: 100% non-hair pixels (other/unmatched 49%, footwear 40%, skin 11%) -- layer is mostly body, not hair

**Gate 2 — foreign-colour contamination** (31)

- Hair strand 02 contains footwear-coloured cluster (26px, 46% of the layer)
- Hair strand 02 contains skin-coloured cluster (5px, 9% of the layer)
- Hair strand 03 contains footwear-coloured cluster (40px, 71% of the layer)
- Hair strand 03 contains skin-coloured cluster (3px, 5% of the layer)
- Hair strand 03 contains topwear-coloured cluster (4px, 7% of the layer)
- Hair strand 04 contains footwear-coloured cluster (28px, 28% of the layer)
- Hair strand 04 contains skin-coloured cluster (6px, 6% of the layer)
- Hair strand 04 contains topwear-coloured cluster (16px, 16% of the layer)
- Hair strand 05 contains footwear-coloured cluster (47px, 47% of the layer)
- Hair strand 06 contains skin-coloured cluster (23px, 26% of the layer)
- back hair contains footwear-coloured cluster (383px, 19% of the layer)
- back hair contains skin-coloured cluster (162px, 8% of the layer)
- back hair contains topwear-coloured cluster (204px, 10% of the layer)
- back hair piece 01 contains footwear-coloured cluster (57px, 36% of the layer)
- back hair piece 01 contains skin-coloured cluster (19px, 12% of the layer)
- back hair piece 01 contains topwear-coloured cluster (11px, 7% of the layer)
- back hair piece 02 contains footwear-coloured cluster (19px, 30% of the layer)
- back hair piece 02 contains skin-coloured cluster (2px, 3% of the layer)
- back hair piece 02 contains topwear-coloured cluster (11px, 17% of the layer)
- back hair piece 03 contains footwear-coloured cluster (21px, 38% of the layer)
- back hair piece 03 contains skin-coloured cluster (5px, 9% of the layer)
- back hair piece 03 contains topwear-coloured cluster (2px, 4% of the layer)
- back hair piece 04 contains footwear-coloured cluster (179px, 14% of the layer)
- back hair piece 04 contains skin-coloured cluster (86px, 7% of the layer)
- back hair piece 04 contains topwear-coloured cluster (140px, 11% of the layer)
- footwear-l contains skin-coloured cluster (11px, 10% of the layer)
- footwear-l contains topwear-coloured cluster (7px, 7% of the layer)
- hair base contains footwear-coloured cluster (110px, 40% of the layer)
- hair base contains skin-coloured cluster (30px, 11% of the layer)
- topwear contains footwear-coloured cluster (267px, 21% of the layer)
- topwear contains skin-coloured cluster (78px, 6% of the layer)

**Gate 4 — joined / fused pieces** (1)

- back hair piece 04: piece spans 120px = 74% of the figure height -- pieces not separated

**Gate 5 — double coverage** (31)

- Hair strand 01 and Hair strand 02 double-cover 50% of Hair strand 01
- Hair strand 01 and back hair double-cover 97% of Hair strand 01
- Hair strand 01 and back hair piece 01 double-cover 50% of Hair strand 01
- Hair strand 02 and Hair strand 03 double-cover 36% of Hair strand 02
- Hair strand 02 and back hair double-cover 100% of Hair strand 02
- Hair strand 02 and back hair piece 01 double-cover 21% of Hair strand 02
- Hair strand 03 and Hair strand 04 double-cover 39% of Hair strand 03
- Hair strand 03 and back hair double-cover 96% of Hair strand 03
- Hair strand 03 and back hair piece 01 double-cover 20% of Hair strand 03
- Hair strand 04 and Hair strand 05 double-cover 42% of Hair strand 05
- Hair strand 04 and back hair double-cover 98% of Hair strand 04
- Hair strand 04 and back hair piece 01 double-cover 23% of Hair strand 04
- Hair strand 04 and topwear double-cover 17% of Hair strand 04
- Hair strand 05 and Hair strand 06 double-cover 40% of Hair strand 06
- Hair strand 05 and back hair double-cover 99% of Hair strand 05
- Hair strand 05 and topwear double-cover 13% of Hair strand 05
- Hair strand 06 and back hair double-cover 99% of Hair strand 06
- Hair strand 06 and topwear double-cover 19% of Hair strand 06
- back hair and footwear-l double-cover 19% of footwear-l
- back hair and footwear-r double-cover 45% of footwear-r
- back hair and hair base double-cover 100% of hair base
- back hair and topwear double-cover 36% of topwear
- back hair piece 01 and hair base double-cover 24% of back hair piece 01
- back hair piece 01 and topwear double-cover 45% of back hair piece 01
- back hair piece 02 and topwear double-cover 47% of back hair piece 02
- back hair piece 03 and topwear double-cover 42% of back hair piece 03
- back hair piece 04 and footwear-l double-cover 24% of footwear-l
- back hair piece 04 and footwear-r double-cover 55% of footwear-r
- back hair piece 04 and topwear double-cover 11% of back hair piece 04
- footwear-l and footwear-r double-cover 10% of footwear-r
- hair base and topwear double-cover 10% of hair base

### View: front

**Gate 1 — hair purity** (1)

- back hair: 50% non-hair pixels (skin/topwear 41%, other/unmatched 9%) -- layer is mostly body, not hair

**Gate 2 — foreign-colour contamination** (5)

- arm-r contains footwear/hair-coloured cluster (6px, 12% of the layer)
- back hair contains skin/topwear-coloured cluster (1498px, 41% of the layer)
- footwear-l contains skin/topwear-coloured cluster (23px, 20% of the layer)
- footwear-r contains skin/topwear-coloured cluster (17px, 19% of the layer)
- topwear contains footwear/hair-coloured cluster (274px, 17% of the layer)

**Gate 3 — arm completeness** (2)

- arm-l is a sliver (0.7% of figure)
- arm-r is a sliver (1.4% of figure)

**Gate 4 — joined / fused pieces** (9)

- footwear-l: 2 separate components (largest 69%), not one piece
- footwear-r: 3 separate components (largest 56%), not one piece
- Hair strand 01 and Hair strand 02: piece bboxes overlap 89% -- pieces not separated
- Hair strand 02 and Hair strand 03: piece bboxes overlap 57% -- pieces not separated
- Hair strand 03 and Hair strand 04: piece bboxes overlap 67% -- pieces not separated
- Hair strand 03 and Hair strand 05: piece bboxes overlap 56% -- pieces not separated
- Hair strand 04 and Hair strand 05: piece bboxes overlap 100% -- pieces not separated
- Hair strand 04 and Hair strand 06: piece bboxes overlap 67% -- pieces not separated
- Hair strand 05 and Hair strand 06: piece bboxes overlap 67% -- pieces not separated

**Gate 5 — double coverage** (27)

- Hair strand 01 and Hair strand 02 double-cover 83% of Hair strand 02
- Hair strand 01 and Hair strand 03 double-cover 40% of Hair strand 03
- Hair strand 01 and Hair strand 04 double-cover 22% of Hair strand 04
- Hair strand 01 and Hair strand 05 double-cover 11% of Hair strand 05
- Hair strand 01 and back hair double-cover 100% of Hair strand 01
- Hair strand 02 and Hair strand 03 double-cover 61% of Hair strand 02
- Hair strand 02 and Hair strand 04 double-cover 33% of Hair strand 02
- Hair strand 02 and Hair strand 05 double-cover 22% of Hair strand 02
- Hair strand 02 and back hair double-cover 100% of Hair strand 02
- Hair strand 03 and Hair strand 04 double-cover 78% of Hair strand 04
- Hair strand 03 and Hair strand 05 double-cover 56% of Hair strand 05
- Hair strand 03 and Hair strand 06 double-cover 25% of Hair strand 06
- Hair strand 03 and back hair double-cover 100% of Hair strand 03
- Hair strand 04 and Hair strand 05 double-cover 72% of Hair strand 04
- Hair strand 04 and Hair strand 06 double-cover 38% of Hair strand 06
- Hair strand 04 and back hair double-cover 100% of Hair strand 04
- Hair strand 05 and Hair strand 06 double-cover 69% of Hair strand 06
- Hair strand 05 and back hair double-cover 100% of Hair strand 05
- Hair strand 06 and back hair double-cover 100% of Hair strand 06
- arm-l and back hair double-cover 100% of arm-l
- arm-l and footwear-l double-cover 70% of arm-l
- arm-r and back hair double-cover 100% of arm-r
- arm-r and topwear double-cover 38% of arm-r
- back hair and footwear-l double-cover 95% of footwear-l
- back hair and footwear-r double-cover 54% of footwear-r
- back hair and hair base double-cover 100% of hair base
- back hair and topwear double-cover 100% of topwear

### View: back

**Gate 1 — hair purity** (17)

- Hair strand 01: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- Hair strand 01: 85% non-hair pixels (footwear/leg 44%, other/unmatched 28%, topwear 12%) -- layer is mostly body, not hair
- Hair strand 02: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- Hair strand 02: 67% non-hair pixels (footwear/leg 33%, other/unmatched 31%, topwear 2%) -- layer is mostly body, not hair
- Hair strand 03: dominant colour is topwear-coloured, not hair -- layer is not hair at all
- Hair strand 03: 74% non-hair pixels (topwear 32%, footwear/leg 29%, other/unmatched 13%) -- layer is mostly body, not hair
- Hair strand 04: 67% non-hair pixels (topwear 31%, footwear/leg 25%, other/unmatched 11%) -- layer is mostly body, not hair
- Hair strand 05: dominant colour is topwear-coloured, not hair -- layer is not hair at all
- Hair strand 05: 83% non-hair pixels (footwear/leg 46%, topwear 20%, other/unmatched 17%) -- layer is mostly body, not hair
- Hair strand 06: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- Hair strand 06: 100% non-hair pixels (footwear/leg 77%, topwear 19%, other/unmatched 4%) -- layer is mostly body, not hair
- back hair: 61% non-hair pixels (footwear/leg 42%, other/unmatched 14%, topwear 5%) -- layer is mostly body, not hair
- back hair piece 01: 24% non-hair pixels (other/unmatched 14%, footwear/leg 8%, topwear 3%) -- fails hair purity
- back hair piece 02: 59% non-hair pixels (footwear/leg 38%, other/unmatched 17%, topwear 5%) -- layer is mostly body, not hair
- back hair piece 03: dominant colour is footwear/leg-coloured, not hair -- layer is not hair at all
- back hair piece 03: 77% non-hair pixels (footwear/leg 53%, topwear 13%, other/unmatched 10%) -- layer is mostly body, not hair
- hair base: 76% non-hair pixels (footwear/leg 49%, other/unmatched 21%, topwear 7%) -- layer is mostly body, not hair

**Gate 2 — foreign-colour contamination** (27)

- Hair strand 01 contains footwear/leg-coloured cluster (81px, 44% of the layer)
- Hair strand 01 contains topwear-coloured cluster (22px, 12% of the layer)
- Hair strand 02 contains footwear/leg-coloured cluster (84px, 33% of the layer)
- Hair strand 03 contains footwear/leg-coloured cluster (66px, 29% of the layer)
- Hair strand 03 contains topwear-coloured cluster (73px, 32% of the layer)
- Hair strand 04 contains footwear/leg-coloured cluster (51px, 25% of the layer)
- Hair strand 04 contains topwear-coloured cluster (63px, 31% of the layer)
- Hair strand 05 contains footwear/leg-coloured cluster (75px, 46% of the layer)
- Hair strand 05 contains topwear-coloured cluster (33px, 20% of the layer)
- Hair strand 06 contains footwear/leg-coloured cluster (87px, 77% of the layer)
- Hair strand 06 contains topwear-coloured cluster (21px, 19% of the layer)
- back hair contains footwear/leg-coloured cluster (1441px, 42% of the layer)
- back hair contains topwear-coloured cluster (170px, 5% of the layer)
- back hair piece 01 contains footwear/leg-coloured cluster (9px, 8% of the layer)
- back hair piece 02 contains footwear/leg-coloured cluster (919px, 38% of the layer)
- back hair piece 02 contains topwear-coloured cluster (113px, 5% of the layer)
- back hair piece 03 contains footwear/leg-coloured cluster (56px, 53% of the layer)
- back hair piece 03 contains topwear-coloured cluster (14px, 13% of the layer)
- footwear-l contains topwear-coloured cluster (10px, 18% of the layer)
- footwear-r: dominant colour is topwear-coloured, not footwear -- layer is not footwear at all
- footwear-r contains hair-coloured cluster (10px, 14% of the layer)
- footwear-r contains topwear-coloured cluster (17px, 24% of the layer)
- hair base contains footwear/leg-coloured cluster (313px, 49% of the layer)
- hair base contains topwear-coloured cluster (43px, 7% of the layer)
- leg-l contains hair-coloured cluster (8px, 5% of the layer)
- leg-l contains topwear-coloured cluster (51px, 32% of the layer)
- topwear contains footwear/leg-coloured cluster (12px, 22% of the layer)

**Gate 4 — joined / fused pieces** (9)

- Hair strand 03: 3 separate components (largest 81%), not one piece
- Hair strand 04: 2 separate components (largest 88%), not one piece
- Hair strand 05: 2 separate components (largest 84%), not one piece
- Hair strand 06: 2 separate components (largest 84%), not one piece
- footwear-l: 2 separate components (largest 80%), not one piece
- footwear-r: 2 separate components (largest 67%), not one piece
- back hair piece 02: piece spans 154px = 94% of the figure height -- pieces not separated
- back hair piece 01 and back hair piece 02: piece bboxes overlap 100% -- pieces not separated
- back hair piece 02 and back hair piece 03: piece bboxes overlap 74% -- pieces not separated

**Gate 5 — double coverage** (33)

- Hair strand 01 and Hair strand 02 double-cover 54% of Hair strand 01
- Hair strand 01 and back hair double-cover 100% of Hair strand 01
- Hair strand 01 and back hair piece 02 double-cover 57% of Hair strand 01
- Hair strand 02 and Hair strand 03 double-cover 34% of Hair strand 03
- Hair strand 02 and back hair double-cover 100% of Hair strand 02
- Hair strand 02 and back hair piece 01 double-cover 21% of back hair piece 01
- Hair strand 02 and back hair piece 02 double-cover 24% of Hair strand 02
- Hair strand 03 and Hair strand 04 double-cover 48% of Hair strand 04
- Hair strand 03 and back hair double-cover 100% of Hair strand 03
- Hair strand 03 and back hair piece 01 double-cover 17% of back hair piece 01
- Hair strand 03 and back hair piece 02 double-cover 19% of Hair strand 03
- Hair strand 04 and Hair strand 05 double-cover 41% of Hair strand 05
- Hair strand 04 and back hair double-cover 100% of Hair strand 04
- Hair strand 04 and back hair piece 01 double-cover 21% of back hair piece 01
- Hair strand 04 and back hair piece 02 double-cover 10% of Hair strand 04
- Hair strand 05 and Hair strand 06 double-cover 50% of Hair strand 06
- Hair strand 05 and back hair double-cover 100% of Hair strand 05
- Hair strand 05 and back hair piece 01 double-cover 16% of back hair piece 01
- Hair strand 05 and back hair piece 02 double-cover 13% of Hair strand 05
- Hair strand 06 and back hair double-cover 99% of Hair strand 06
- Hair strand 06 and back hair piece 02 double-cover 54% of Hair strand 06
- back hair and footwear-l double-cover 61% of footwear-l
- back hair and footwear-r double-cover 86% of footwear-r
- back hair and hair base double-cover 100% of hair base
- back hair and leg-l double-cover 62% of leg-l
- back hair and topwear double-cover 65% of topwear
- back hair piece 01 and hair base double-cover 33% of back hair piece 01
- back hair piece 02 and footwear-r double-cover 42% of footwear-r
- back hair piece 02 and hair base double-cover 26% of hair base
- back hair piece 02 and topwear double-cover 25% of topwear
- back hair piece 03 and footwear-r double-cover 38% of footwear-r
- footwear-l and leg-l double-cover 82% of footwear-l
- leg-l and topwear double-cover 38% of topwear

## What this means

The v6 splitter's hair layers are, measurably, mostly body: the full-body back hair is 71% non-hair pixels (44% leg/footwear-coloured), "Hair strand 06" is the right leg, and three of five back-hair pieces are body fragments. Arms pass on the full-body split but are absent entirely in the sheet's side and back views (warnings) and mere slivers in front (0.7% and 1.4% of the figure). Garment layers double-cover each other throughout (topwear × skirt is the worst pair). None of this is new information about v6 — it is the same defect list as the manual audit, now produced automatically, with numbers, on every split. A future split that passes these gates has earned it.
