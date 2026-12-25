# E's Char Rig — Studio (base application)

Photoshop-like desktop editor for the full character workflow, running
locally against the same Python backend as the After Effects panel.
Nothing is uploaded anywhere.

## Run

```sh
python app/server.py            # opens http://127.0.0.1:8765/
python app/server.py --port 9000 --no-browser
```

Windows: double-click `Start-ECharRig-Studio.bat`.
macOS/Linux: `./start-studio.sh`.

Optional Electron shell (if Electron is installed):

```sh
cd app && npm install && npm start
```

Electron just hosts the same local app; the browser version is identical.

## What it does

- **Canvas + layers** — visibility, order, opacity, rename, duplicate,
  merge down; zoom/pan; undo/redo.
- **Manual tools** — brush, eraser, clone stamp (Alt-click sets source),
  colour picker/eyedropper, fill/autofill (tolerance), rectangle +
  lasso selection (tools and AI stay inside the selection).
- **AI autocomplete redraw** — redraws the selection (or transparent
  holes) with inpaint + palette-lock to the layer's own cel colours.
- **Character pipeline** — Find Characters in an image/manga panel
  (numbered picks, speech bubbles excluded), front/side/back view,
  weapon keep/remove, B&W keep vs AI-colourise checkbox, one-click
  Cut + Clean + Redraw + Auto-Rig with hair physics.
- **Manual rig editor** — place/drag puppet-pin guides and nulls,
  build IK chains (root/mid/end, bend direction, stiffness, angle
  limits), hair-physics wind presets + direction/strength/gust.
- **Live test** — 60fps canvas preview: drag the whole character and
  hair sways by mouse force/speed/direction (verlet strands, roots
  locked, lag/overshoot/settle), wind direction/strength/gust/
  turbulence/seed + presets, IK end handles pose limbs (two-bone
  solve), head-shake and dash-stop trail buttons, idle sway,
  play/pause, and 3s keyframe bake export (JSON + inside `rig.json`).
- **PSD** — import layered PSDs, export layered PSDs
  (names/order/opacity/visibility preserved).
- **Send to After Effects** — downloads a bundle (PNG layers,
  `rig.json`, `SendToAE.jsx`). In AE: File > Scripts > Run Script
  File > `SendToAE.jsx`. Layers, null hierarchy, `CTRL_MASTER`
  hair-physics/wind controls and two-bone IK expressions build
  automatically. Puppet pins are **guided**: ExtendScript cannot
  create puppet pins, so `PIN_` guide nulls mark exactly where to
  click once with the Puppet Pin tool; naming/wiring then follows
  `rig.json`.

## Honest limits

- Split quality is the backend's current quality: strict QA can still
  flag pieces (check each layer; fix by hand with the tools above).
- AI autocomplete is inpaint + palette-lock, not a generative model;
  it completes flats/line areas, it will not invent detailed anatomy.
- PSD support is 8-bit RGB (raw + PackBits RLE layers); 16-bit/CMYK/
  PSB are refused with a clear error.
- The AE bundle is generated ExtendScript; verify on your AE version.
