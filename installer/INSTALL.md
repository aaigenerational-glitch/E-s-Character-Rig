# Installing E's Char Rig (CEP panel) into After Effects

The installer copies the CEP panel (`AE/cep-extension/`) into Adobe's
per-user CEP extensions folder, which every installed After Effects
version reads:

- Windows: `%APPDATA%\Adobe\CEP\extensions\com.amvcharsplit.panel\`
- macOS: `~/Library/Application Support/Adobe/CEP/extensions/com.amvcharsplit.panel/`

It first reports which After Effects installs it found (app folders, plus
the registry on Windows), verifies the extension manifest
(`com.amvcharsplit.panel`, AEFT host), stamps the real product version
from `VERSION` into the installed copy, and — with your OK — sets
`PlayerDebugMode=1` for CSXS 9–12. That flag is Adobe's developer mode:
**the panel is unsigned, so AE will not load it without it.** A signed
`.zxp` would not need it (see `AE/README.md`).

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
**Window > Extensions > AMVCharSplit** (the E's Char Rig panel).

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
- The panel drives your local Python backend; set the
  **AMVCharSplit install folder** and **Python** fields in the panel's
  Advanced section (QA / Export tab) to this checkout.
- Uninstall: delete the `com.amvcharsplit.panel` folder from the CEP
  extensions folder above and restart AE.
