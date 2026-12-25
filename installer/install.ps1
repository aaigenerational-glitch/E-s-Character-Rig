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
function Install-From($src, $ver) {
  Verify-Ext $src
  Say "Installing E's Char Rig v$ver -> $Dest"
  $settings = $null
  $sf = Join-Path $Dest "settings.json"
  if (Test-Path $sf) { $settings = [IO.Path]::GetTempFileName(); Copy-Item $sf $settings }
  Backup-Current
  Run "replace $Dest with $src (settings.json preserved)" {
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
    }
    if ($settings) { Copy-Item $settings (Join-Path $Dest "settings.json") }
  }
  if ($settings) { Remove-Item $settings -Force -ErrorAction SilentlyContinue }
  if (-not $DryRun) { Verify-Ext $Dest }
  Say "Installed: $Dest (v$ver)"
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
    Install-From $Source $ver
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
        Say "[dry-run] unzip $zip, verify AE\cep-extension, backup + replace $Dest, preserve settings.json"
        return
      }
      Expand-Archive $zip -DestinationPath (Join-Path $tmp "unzipped")
      $root = Get-ChildItem (Join-Path $tmp "unzipped") -Recurse -Directory `
        -Filter "cep-extension" | Select-Object -First 1
      if (-not $root) { throw "Zip has no AE\cep-extension" }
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
      Install-From $root.FullName $remote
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
    Say "Rolled back: $Dest (v$(Installed-Version))"
  }
}
Say "Restart After Effects, then Window > Extensions > AMVCharSplit (E's Char Rig)."
