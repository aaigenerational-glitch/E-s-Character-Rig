# Examples — what is actually in here

Nothing in this folder is evidence of a passing split. No split has
passed strict QA yet (measured 2026-12-15: schoolgirl 9 fail flags,
full-body 8, 3-pose sheet 37 — all FAIL, pieces still largely cut out
rather than cleaned and redrawn). Judge any result by its `qa.json`
verdict and per-layer crops, never by layer count or recomposition.

## `demo_character.png` + `demo_result/` — historical, unscored

The stored demo result is from **2026-11-16**, the project's first day.
It predates the strict QA gates entirely: there is **no `qa.json`** in
`demo_result/`, and it has never been scored by the current ruler, so
no verdict — pass or fail — can be quoted for it.

Its **62 layers** are not 62 body parts. 24 of them are numbered
sub-pieces (10 `back hair piece NN` + 14 `topwear piece NN`), and
several are `_inpainted` duplicates shipped alongside the originals
(eyewhites, eyebrows). Whole parts are missing: it has `arm-l` only —
**no `arm-r`, no legs, no footwear, no skirt/bottomwear** — because
the demo character is a bust and the early pipeline emitted what it
found without recording absences. `examples/contact_sheet.png`,
`preview_all.png` and `preview_exploded.png` show this same historical
result. Treat all of it as a format illustration (manifest shape,
layer naming, z-order), not a quality claim. A fresh demo split with
a real `qa.json` replaces this section when one is run and measured.

## `reference/` — the target, not our output

John's gold-standard reference images (target parts layout, exploded
numbered sheet, taxonomy UI, good-vs-bad cut-out). These set the
cleaned-and-redrawn standard the splitter is measured against; they
were not produced by this tool. Note: `target_exploded_numbered.jpg`
and `target_parts_layout.jpg` filenames are swapped relative to their
contents.

## `user_tests/` — reference inputs and old result sheets

`schoolgirl.jpg`, `fullbody.jpg`, `sheet3.jpg` and `scene_chair.jpg`
are the reference inputs the strict-QA baselines above are measured
on (plus `turnaround_modl.*`, an extra sheet input). `results/` holds
contact sheets / previews from older runs and `strict_qa_v6_report.md`
— historical evidence for those runs only; current baselines come
from fresh splits scored by the current QA, not from these sheets.
