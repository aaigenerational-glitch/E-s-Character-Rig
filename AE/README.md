# AMVCharSplit for After Effects

Two ways to run AMVCharSplit from inside After Effects. Both drive your
**local** AMVCharSplit install (`python -m amvcharsplit ...`) and then
import the PNG layers from the result's `manifest.json` into a comp:
every part on its own layer, stacked in z-order, anchor point AND
position set to the part's pivot (parts stay aligned but rotate around
their own centres), parenting applied (features → face, irises →
eyewhites, strands → hair base).

Set the **AMVCharSplit install folder** and **Python** command in each
panel to point at your checkout (the folder containing the
`amvcharsplit` package) and its Python.

## Option 1 — CEP extension (full panel)

`cep-extension/` mirrors the reference workflow: source field + **Use
selected timeline layer**, Browse, checkboxes (Remove background / Cut
hair strands / Irises + hidden face parts), Upscale + Memory selects,
Advanced (underlap, line sensitivity), **Make Layers**, a preview pane
(Zoom to piece / Show context), a clickable **LAYERS** list with
**Restore / Combine / Cut hair / All**, and Open earlier result /
results folder.

**Installer/updater:** `../installer/Install-ECharRig.bat` (Windows) or
`../installer/install.sh` (macOS) detects After Effects, installs the
panel, sets `PlayerDebugMode` with your OK, and updates from GitHub
(`-Update` / `--update`, with backup + rollback). See
`../installer/INSTALL.md`. Manual equivalent: copy `cep-extension/` to
`%APPDATA%\Adobe\CEP\extensions\com.amvcharsplit.panel\` (Windows) or
`~/Library/Application Support/Adobe/CEP/extensions/com.amvcharsplit.panel/`
(macOS), set `PlayerDebugMode` to `1` for CSXS.9/10/11, restart AE,
open **Window > Extensions > AMVCharSplit**.

A signed `.zxp` can only be produced on macOS/Windows (Adobe's
`ZXPSignCmd` has no Linux build):

```sh
ZXPSignCmd -selfSignedCert US CA "AMVCharSplit" "AMVCharSplit Dev" cert.p12 password
ZXPSignCmd -sign cep-extension AMVCharSplit_CEP.zxp cert.p12 password http://timestamp.digicert.com
```

## Option 2 — ScriptUI panel (compact)

Copy `AMVCharSplit_Panel.jsx` into:

- Windows: `C:\Program Files\Adobe\Adobe After Effects <version>\Support Files\Scripts\ScriptUI Panels\`
- macOS: `/Applications/Adobe After Effects <version>/Scripts/ScriptUI Panels/`

Restart AE, open **Window > AMVCharSplit_Panel.jsx**. Enable
"Allow Scripts to Write Files and Access Network" in Preferences >
Scripting & Expressions. One **Make Layers** button splits and builds
the comp.

## Choosing the source

- **Pick a file** — any character image on disk.
- **Use selected timeline layer** — a footage layer resolves to its
  file on disk; a composition/precomp is rendered to a temp movie
  through the render queue first; anything else reports a
  plain-language error.

Note: AE pauses while the split runs (~1.5–2.5 min on CPU) — the
backend is a blocking local process in both panels, same as other
script-driven tools.
