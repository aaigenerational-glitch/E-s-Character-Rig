# Installing E's Char Rig (CEP panel) into After Effects

The installer copies the CEP panel (`AE/cep-extension/`) **and the
Python backend** (`amvcharsplit/` + `requirements.txt` + `VERSION`,
into a `backend/` folder inside the extension) into Adobe's per-user
CEP extensions folder, which every installed After Effects version
reads:

- Windows: `%APPDATA%\Adobe\CEP\extensions\com.amvcharsplit.panel\`
- macOS: `~/Library/Application Support/Adobe/CEP/extensions/com.amvcharsplit.panel/`

It first reports which After Effects installs it found (app folders, plus
the registry on Windows), verifies the extension manifest
(`com.amvcharsplit.panel`, AEFT host), stamps the real product version
from `VERSION` into the installed copy, and — with your OK — sets
`PlayerDebugMode=1` for CSXS 9–12. That flag is Adobe's developer mode:
**the panel is unsigned, so AE will not load it without it.** A signed
`.zxp` would not need it (see `AE/README.md`).

It also detects Python (Windows: the `py` launcher first, then
`python`/`python3` and the usual per-user / Program Files installs —
bare `python3` on Windows is usually the Microsoft Store stub; macOS:
`python3`, Homebrew and `/usr/local/bin` paths), checks it is 3.9+ and
can import `numpy`/`PIL`/`cv2`, and writes `settings.json` in the
extension folder:

```json
{ "toolDir": "<extension>/backend", "python": "<detected Python>" }
```

(`python` is `""` when none was found.) If Python or the packages are
missing, the installer prints the exact next step — install Python
3.9+, then `python -m pip install -r "<extension>/backend/requirements.txt"`
— instead of failing silently later in the panel. Set
`ES_CHAR_RIG_PYTHON=/path/to/python` to force a specific interpreter.
Other keys already in your `settings.json` are preserved across
installs/updates; `toolDir`/`python` are rewritten to the bundled
backend and the detected Python.

## Windows

Double-click **`Install-ECharRig.bat`**, or from PowerShell:

```powershell
cd installer
.\install.ps1            # install from this checkout
.\install.ps1 -Update    # download latest from GitHub and install it
.\install.ps1 -Rollback  # restore the newest backup
.\install.ps1 -DryRun    # show every action, change nothing
```

## macOS

```sh
cd installer
./install.sh             # install from this checkout
./install.sh --update    # download latest from GitHub and install it
./install.sh --rollback  # restore the newest backup
./install.sh --dry-run   # show every action, change nothing
```

Then restart After Effects and open
**Window > Extensions > AMVCharSplit** (the E's Char Rig panel). The
panel loads `settings.json` on open and auto-checks the paths; blank
Backend/Python fields mean auto-detect. If anything still looks wrong
(moved Python, old install), click **Fix paths** (Advanced in the
QA / Export tab, or beside the status line): it re-finds the bundled
backend and a working Python, fills the fields, saves `settings.json`,
and names exactly what is missing if it cannot.

## Updating

`-Update` / `--update` reads `VERSION` from
[github.com/aaigenerational-glitch/E-s-Character-Rig](https://github.com/aaigenerational-glitch/E-s-Character-Rig)
(no token needed), compares it with the installed version, and only
downloads the repo zip when GitHub is newer. Before replacing anything it
backs the current panel up to `Adobe\CEP\es-char-rig-backups\`
(Windows) / `Adobe/CEP/es-char-rig-backups/` (macOS) and preserves your
`settings.json`. `-Rollback` / `--rollback` restores the newest backup
(settings preserved again).

The panel itself has a **Check for updates** button (bottom of the
panel): it shows the installed version and whether GitHub has a newer
one. Applying the update stays with the installer, so files are never
replaced under a running panel.

## Options

| Windows | macOS | Meaning |
|---|---|---|
| `-Yes` | `--yes` | no prompts (including PlayerDebugMode) |
| `-NoDebug` | `--no-debug` | don't set PlayerDebugMode (panel won't load unsigned) |
| `-Symlink` | `--symlink` | link the checkout instead of copying (dev) |
| `-ExtensionsDir DIR` | `--extensions-dir DIR` | override CEP extensions folder |
| `-ZipFile FILE` | `--zip-file FILE` | update from a local repo zip (offline) |

## Notes

- Per-user install: no admin rights needed, works for every AE version
  on the machine. The system-wide CEP folder is not touched.
- The panel drives the bundled backend in
  `<extension>/backend/`; you should not need to set the **Backend
  folder** / **Python** fields (Advanced, QA / Export tab) by hand —
  leave them blank for auto-detect or use **Fix paths**. Pointing
  Backend folder at a dev checkout also works.
- "The system cannot find the path specified" / "splitter did not
  finish" from an older install means the panel was pointing at a
  folder/Python that does not exist (the old `~/AMVCharSplit` +
  `python3` defaults). Re-run the installer, then **Fix paths**.
- Uninstall: delete the `com.amvcharsplit.panel` folder from the CEP
  extensions folder above and restart AE.
