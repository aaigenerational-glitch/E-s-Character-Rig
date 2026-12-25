<#
E's Char Rig - CEP panel installer / updater (Windows).
  .\install.ps1                 install from this checkout
  .\install.ps1 -Update         check GitHub, download + install latest
  .\install.ps1 -Rollback       restore the newest backup
  .\install.ps1 -DryRun         print every action, change nothing
  .\install.ps1 -Yes            no prompts (incl. PlayerDebugMode)
  .\install.ps1 -NoDebug        do not set PlayerDebugMode
  .\install.ps1 -Symlink        junction instead of copy (dev checkout)
  .\install.ps1 -ExtensionsDir DIR   override CEP extensions folder
  .\install.ps1 -ZipFile FILE   update from a local zip (offline/tests)

The Python backend (amvcharsplit\ + requirements.txt + VERSION) is
bundled into <extension>\backend\ and settings.json is written with
{toolDir: <extension>\backend, python: <detected or "">}, so the
panel never depends on a hand-cloned folder or a guessed Python
(bare python3 on Windows is usually the Microsoft Store stub).
$env:ES_CHAR_RIG_PYTHON forces a specific interpreter.

The panel is unsigned, so After Effects only loads it with
PlayerDebugMode=1 (Adobe's developer mode for CEP). The installer asks
before setting it. A signed .zxp would not need it.
#>
param(
  [switch]$Update, [switch]$Rollback, [switch]$DryRun, [switch]$Yes,
  [switch]$NoDebug, [switch]$Symlink,
  [string]$ExtensionsDir = "",
  [string]$ZipFile = "",
  [string]$VersionUrl = "https://raw.githubusercontent.com/aaigenerational-glitch/E-s-Character-Rig/main/VERSION",
  [string]$Source = ""
)
$ErrorActionPreference = "Stop"
$ExtId = "com.amvcharsplit.panel"
$ZipUrl = "https://codeload.github.com/aaigenerational-glitch/E-s-Character-Rig/zip/refs/heads/main"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Source) { $Source = Join-Path $ScriptDir "..\AE\cep-extension" }
$VersionFile = Join-Path $ScriptDir "..\VERSION"
$RepoRoot = [IO.Path]::GetFullPath((Join-Path $ScriptDir ".."))
if (-not $ExtensionsDir) {
  $ExtensionsDir = Join-Path $env:APPDATA "Adobe\CEP\extensions"
}
$Dest = Join-Path $ExtensionsDir $ExtId
$BackupRoot = Join-Path (Split-Path -Parent $ExtensionsDir) "es-char-rig-backups"

function Say($m) { Write-Host $m }
function Run($desc, [scriptblock]$action) {
  if ($DryRun) { Say "[dry-run] $desc" } else { & $action }
}
function Compare-Version($a, $b) {
  $pa = $a.Split('.'); $pb = $b.Split('.')
  $n = [Math]::Max($pa.Count, $pb.Count)
  for ($i = 0; $i -lt $n; $i++) {
    $x = if ($i -lt $pa.Count) { [int]$pa[$i] } else { 0 }
    $y = if ($i -lt $pb.Count) { [int]$pb[$i] } else { 0 }
    if ($x -lt $y) { return -1 }; if ($x -gt $y) { return 1 }
  }
  return 0
}
function Detect-AfterEffects {
  $found = $false
  foreach ($base in @("$env:ProgramFiles\Adobe", "${env:ProgramFiles(x86)}\Adobe")) {
    if (Test-Path $base) {
      Get-ChildItem $base -Directory -Filter "Adobe After Effects*" -ErrorAction SilentlyContinue |
        ForEach-Object { Say "  After Effects: $($_.FullName)"; $script:found = $true }
    }
  }
  # registry: HKLM\SOFTWARE\Adobe\After Effects\<ver>\InstallPath
  $reg = "HKLM:\SOFTWARE\Adobe\After Effects"
  if (Test-Path $reg) {
    Get-ChildItem $reg | ForEach-Object {
      $p = (Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue).InstallPath
      if ($p) { Say "  After Effects (registry $($_.PSChildName)): $p"; $script:found = $true }
    }
  }
  if (-not $found) { Say "  After Effects: not found (panel still installs per-user; AE picks it up when present)" }
}
function Installed-Version {
  $vf = Join-Path $Dest "version.txt"
  if (Test-Path $vf) { return (Get-Content $vf -Raw).Trim() }
  $m = Join-Path $Dest "CSXS\manifest.xml"
  if (Test-Path $m) {
    if ((Get-Content $m -Raw) -match 'ExtensionBundleVersion="([^"]+)"') { return $Matches[1] }
  }
  return "none"
}
function Verify-Ext($dir) {
  $m = Join-Path $dir "CSXS\manifest.xml"
  if (-not (Test-Path $m)) { throw "No CSXS\manifest.xml in $dir" }
  $xml = Get-Content $m -Raw
  if ($xml -notmatch [regex]::Escape("ExtensionBundleId=`"$ExtId`"")) {
    throw "Manifest bundle id is not $ExtId ($m)" }
  if ($xml -notmatch 'Host Name="AEFT"') {
    throw "Manifest does not declare After Effects (AEFT) host" }
  if (-not (Test-Path (Join-Path $dir "client\index.html")) -or
      -not (Test-Path (Join-Path $dir "host\CharSplit_Host.jsx"))) {
    throw "Extension payload incomplete in $dir" }
}

function Probe-Python($cand) {
  # Returns @{Version="3.12"; DepsOk=$true/$false} or $null.
  $exe = $cand; $pre = @()
  if ($cand.Contains(" ") -and -not (Test-Path $cand)) {
    $parts = $cand -split ' ', 2
    $exe = $parts[0]; $pre = @($parts[1])
  }
  $prev = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $out = & $exe @pre -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    $ver = (@($out) -join "").Trim()
    if ($ver -notmatch '^(\d+)\.(\d+)$') { return $null }
    if ([int]$Matches[1] -lt 3 -or
        ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -lt 9)) {
      return $null
    }
    & $exe @pre -c 'import numpy,PIL,cv2' 2>$null | Out-Null
    return @{ Version = $ver; DepsOk = ($LASTEXITCODE -eq 0) }
  } catch { return $null }
  finally { $ErrorActionPreference = $prev }
}
function Detect-Python {
  # py launcher first (bare python3 is usually the Store stub), then
  # PATH names, then the usual per-user / Program Files installs.
  # A candidate must run and be >= 3.9; one that also imports the
  # core deps (numpy, PIL, cv2) wins over an earlier one that does not.
  $cands = @()
  if ($env:ES_CHAR_RIG_PYTHON) {
    $cands = @($env:ES_CHAR_RIG_PYTHON)
  } else {
    $cands += @("py -3", "py", "python", "python3")
    $globs = @()
    if ($env:LOCALAPPDATA) {
      $globs += "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe" }
    if ($env:ProgramFiles) {
      $globs += "$env:ProgramFiles\Python3*\python.exe" }
    if (${env:ProgramFiles(x86)}) {
      $globs += "${env:ProgramFiles(x86)}\Python3*\python.exe" }
    $globs += "C:\Python3*\python.exe"
    foreach ($g in $globs) {
      Get-ChildItem $g -ErrorAction SilentlyContinue |
        Sort-Object { [int]($_.Directory.Name -replace '\D', '') } -Descending |
        ForEach-Object { $cands += $_.FullName }
    }
  }
  $best = @{ Python = ""; Version = ""; DepsOk = $false }
  foreach ($cand in ($cands | Select-Object -Unique)) {
    $probe = Probe-Python $cand
    if (-not $probe) { continue }
    if ($probe.DepsOk) {
      return @{ Python = $cand; Version = $probe.Version; DepsOk = $true }
    }
    if (-not $best.Python) {
      $best = @{ Python = $cand; Version = $probe.Version; DepsOk = $false }
    }
  }
  return $best
}
function Report-Python($info, $toolDir) {
  $req = Join-Path $toolDir "requirements.txt"
  if (-not $info.Python) {
    Say "WARNING: no Python 3.9+ found. The panel is installed, but splitting needs Python."
    Say "NEXT STEP: install Python 3.9 or newer (python.org, tick the py launcher / 'Add python.exe to PATH'), then run:"
    Say "  py -3 -m pip install -r `"$req`""
    Say "Then open the panel and click 'Fix paths' (Advanced, QA / Export tab)."
  } elseif ($info.DepsOk) {
    Say "Python: $($info.Python) ($($info.Version), numpy/Pillow/opencv OK)"
  } else {
    Say "Python: $($info.Python) ($($info.Version)) found, but numpy/Pillow/opencv are missing."
    Say "NEXT STEP: install the backend packages, then click 'Fix paths' in the panel:"
    $pyCmd = if ($info.Python -match '^[A-Za-z]+ -') { $info.Python }
             else { "`"$($info.Python)`"" }
    Say "  $pyCmd -m pip install -r `"$req`""
  }
}
function Write-Settings($preserved, $toolDir, $python) {
  # Other keys in a preserved settings.json survive; toolDir/python
  # are always rewritten to the bundled backend + detected Python.
  $cfg = $null
  if ($preserved -and (Test-Path $preserved)) {
    try { $cfg = Get-Content $preserved -Raw | ConvertFrom-Json }
    catch { $cfg = $null }
  }
  if (-not $cfg) { $cfg = [pscustomobject]@{} }
  $cfg | Add-Member -NotePropertyName toolDir -NotePropertyValue $toolDir -Force
  $cfg | Add-Member -NotePropertyName python -NotePropertyValue $python -Force
  $json = $cfg | ConvertTo-Json
  # UTF-8 without BOM: JSON.parse in the panel chokes on a BOM.
  [IO.File]::WriteAllText((Join-Path $Dest "settings.json"), $json,
    (New-Object Text.UTF8Encoding($false)))
}

function Backup-Current {
  if (-not (Test-Path $Dest)) { return }
  $stamp = Get-Date -Format "yyyyMMddHHmmss"
  $bk = Join-Path $BackupRoot "$ExtId-$(Installed-Version)-$stamp"
  Say "Backing up current install -> $bk"
  Run "mkdir $BackupRoot; copy $Dest -> $bk" {
    New-Item -ItemType Directory -Force $BackupRoot | Out-Null
    Copy-Item $Dest $bk -Recurse
  }
}
function Install-From($src, $ver, $repoRoot) {
  Verify-Ext $src
  if (-not (Test-Path (Join-Path $repoRoot "amvcharsplit\__main__.py"))) {
    throw "No Python backend at $repoRoot\amvcharsplit\__main__.py. The installer bundles the backend from the repo root; run it from a full checkout or a full repo zip, not the panel folder alone."
  }
  Say "Installing E's Char Rig v$ver -> $Dest"
  $pyInfo = Detect-Python
  $toolDir = if ($Symlink) { $repoRoot } else { Join-Path $Dest "backend" }
  $settings = $null
  $sf = Join-Path $Dest "settings.json"
  if (Test-Path $sf) { $settings = [IO.Path]::GetTempFileName(); Copy-Item $sf $settings }
  Backup-Current
  if ($DryRun) {
    Say "[dry-run] replace $Dest with $src (settings.json preserved)"
    Say "[dry-run] bundle backend $repoRoot\amvcharsplit + requirements.txt + VERSION -> $Dest\backend"
    Say "[dry-run] write $Dest\settings.json {toolDir: $toolDir, python: $(if ($pyInfo.Python) { $pyInfo.Python } else { 'none found' })}"
    Report-Python $pyInfo $toolDir
  }
  Run "replace $Dest with $src, bundle backend, write settings.json" {
    New-Item -ItemType Directory -Force $ExtensionsDir | Out-Null
    if (Test-Path $Dest) { Remove-Item $Dest -Recurse -Force }
    if ($Symlink) {
      New-Item -ItemType Junction -Path $Dest -Target (Resolve-Path $src) | Out-Null
    } else {
      Copy-Item $src $Dest -Recurse
      # stamp the real product version (manifest ships 0.1.0)
      Set-Content (Join-Path $Dest "version.txt") $ver
      Set-Content (Join-Path $Dest "client\version.js") `
        "window.ES_CHAR_RIG_VERSION = `"$ver`";"
      $mp = Join-Path $Dest "CSXS\manifest.xml"
      (Get-Content $mp -Raw) -replace 'ExtensionBundleVersion="[^"]+"', `
        "ExtensionBundleVersion=`"$ver`"" | Set-Content $mp -NoNewline
      # bundle the Python backend inside the extension so the panel
      # works without a separate checkout (the old path error)
      $backend = Join-Path $Dest "backend"
      New-Item -ItemType Directory -Force $backend | Out-Null
      Copy-Item (Join-Path $repoRoot "amvcharsplit") `
        (Join-Path $backend "amvcharsplit") -Recurse
      Get-ChildItem $backend -Recurse -Directory -Filter "__pycache__" `
        -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
      foreach ($extra in "requirements.txt", "VERSION") {
        $extraSrc = Join-Path $repoRoot $extra
        if (Test-Path $extraSrc) { Copy-Item $extraSrc $backend }
      }
      if (-not (Test-Path (Join-Path $backend "amvcharsplit\__main__.py"))) {
        throw "Backend bundle incomplete: $backend\amvcharsplit\__main__.py missing after copy."
      }
      Say "Bundled backend: $backend (amvcharsplit + requirements.txt + VERSION)"
    }
    Write-Settings $settings $toolDir $pyInfo.Python
    Say "Wrote $Dest\settings.json (toolDir: $toolDir, python: $(if ($pyInfo.Python) { $pyInfo.Python } else { 'none found' }))"
    Report-Python $pyInfo $toolDir
  }
  if ($settings) { Remove-Item $settings -Force -ErrorAction SilentlyContinue }
  if (-not $DryRun) { Verify-Ext $Dest }
  Say "$(if ($DryRun) { '[dry-run] would install' } else { 'Installed' }): $Dest (v$ver)"
}

function Set-DebugMode {
  if ($NoDebug) {
    Say "Skipping PlayerDebugMode (-NoDebug). Unsigned panel will NOT load in AE without it."
    return
  }
  if (-not $Yes -and -not $DryRun) {
    $ans = Read-Host "Set PlayerDebugMode=1 for CSXS 9-12 (required for this unsigned panel)? [y/N]"
    if ($ans -notmatch '^(y|yes)$') {
      Say "Skipped. Panel will not load until PlayerDebugMode=1 is set."; return
    }
  }
  foreach ($v in 9,10,11,12) {
    Run "reg HKCU\Software\Adobe\CSXS.$v PlayerDebugMode=1" {
      $key = "HKCU:\Software\Adobe\CSXS.$v"
      New-Item -Path $key -Force | Out-Null
      New-ItemProperty -Path $key -Name PlayerDebugMode -Value "1" `
        -PropertyType String -Force | Out-Null
    }
  }
}

$mode = if ($Rollback) { "rollback" } elseif ($Update -or $ZipFile) { "update" } else { "install" }
Say "E's Char Rig installer ($mode)"
Detect-AfterEffects
Say "CEP extensions folder: $ExtensionsDir"
Say "Currently installed: $(Installed-Version)"

switch ($mode) {
  "install" {
    $ver = (Get-Content $VersionFile -Raw).Trim()
    Install-From $Source $ver $RepoRoot
    Set-DebugMode
  }
  "update" {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("escharrig-" + [guid]::NewGuid())
    New-Item -ItemType Directory $tmp | Out-Null
    try {
      if ($ZipFile) { $zip = $ZipFile; $remote = "local-zip" }
      else {
        $remote = (Invoke-WebRequest $VersionUrl -UseBasicParsing).Content.Trim()
        $cur = Installed-Version
        Say "Latest on GitHub: v$remote (installed: $cur)"
        if ($cur -ne "none" -and (Compare-Version $remote $cur) -ne 1) {
          Say "Already up to date."; return
        }
        $zip = Join-Path $tmp "repo.zip"
        Say "Downloading $ZipUrl"
        if (-not $DryRun) { Invoke-WebRequest $ZipUrl -OutFile $zip -UseBasicParsing }
      }
      if ($DryRun) {
        Say "[dry-run] unzip $zip, verify AE\cep-extension + amvcharsplit backend, backup + replace $Dest, bundle backend, preserve settings.json"
        return
      }
      Expand-Archive $zip -DestinationPath (Join-Path $tmp "unzipped")
      $root = Get-ChildItem (Join-Path $tmp "unzipped") -Recurse -Directory `
        -Filter "cep-extension" | Select-Object -First 1
      if (-not $root) { throw "Zip has no AE\cep-extension" }
      # repo zip root holds amvcharsplit\ beside AE\; find the
      # backend source too, not just the panel
      $zipRepoRoot = Split-Path -Parent (Split-Path -Parent $root.FullName)
      if (-not (Test-Path (Join-Path $zipRepoRoot "amvcharsplit\__main__.py"))) {
        $pkg = Get-ChildItem (Join-Path $tmp "unzipped") -Recurse -Directory `
          -Filter "amvcharsplit" | Select-Object -First 1
        if ($pkg) { $zipRepoRoot = Split-Path -Parent $pkg.FullName }
      }
      if (-not (Test-Path (Join-Path $zipRepoRoot "amvcharsplit\__main__.py"))) {
        throw "Zip has no amvcharsplit backend (amvcharsplit\__main__.py); download the full repo zip."
      }
      if ($remote -eq "local-zip") {
        $vf = Get-ChildItem (Join-Path $tmp "unzipped") -Recurse -File `
          -Filter "VERSION" | Select-Object -First 1
        $remote = (Get-Content $vf.FullName -Raw).Trim()
        $cur = Installed-Version
        Say "Zip version: v$remote (installed: $cur)"
        if ($cur -ne "none" -and (Compare-Version $remote $cur) -ne 1) {
          Say "Already up to date (zip is not newer)."; return
        }
      }
      Install-From $root.FullName $remote $zipRepoRoot
      Set-DebugMode
    } finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
  }
  "rollback" {
    $latest = Get-ChildItem $BackupRoot -Directory -Filter "$ExtId-*" `
      -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending |
      Select-Object -First 1
    if (-not $latest) { throw "No backup in $BackupRoot" }
    Say "Rolling back to $($latest.FullName)"
    if ($DryRun) { Say "[dry-run] replace $Dest with $($latest.FullName)"; return }
    $settings = $null
    $sf = Join-Path $Dest "settings.json"
    if (Test-Path $sf) { $settings = [IO.Path]::GetTempFileName(); Copy-Item $sf $settings }
    if (Test-Path $Dest) { Remove-Item $Dest -Recurse -Force }
    Copy-Item $latest.FullName $Dest -Recurse
    if ($settings) {
      Copy-Item $settings (Join-Path $Dest "settings.json")
      Remove-Item $settings -Force
    }
    Verify-Ext $Dest
    if (-not (Test-Path (Join-Path $Dest "backend\amvcharsplit\__main__.py"))) {
      Say "WARNING: this backup has no bundled backend ($Dest\backend). Reinstall with the installer, or open the panel and click 'Fix paths'."
    }
    Say "Rolled back: $Dest (v$(Installed-Version))"
  }
}
Say "Restart After Effects, then Window > Extensions > AMVCharSplit (E's Char Rig)."
