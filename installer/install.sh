#!/bin/sh
# E's Char Rig — CEP panel installer / updater (macOS; also runs on Linux
# for dry-run testing). Windows: use Install-ECharRig.bat / install.ps1.
#
#   ./install.sh                 install from this checkout
#   ./install.sh --update        check GitHub, download + install latest
#   ./install.sh --rollback      restore the newest backup
#   ./install.sh --dry-run       print every action, change nothing
#   ./install.sh --yes           no prompts (incl. PlayerDebugMode)
#   ./install.sh --no-debug      do not set PlayerDebugMode
#   ./install.sh --symlink       symlink instead of copy (dev checkout)
#   ./install.sh --extensions-dir DIR   override CEP extensions folder
#   ./install.sh --zip-file FILE update from a local zip (offline/tests)
#   ./install.sh --version-url URL      override remote VERSION url
#
# The panel is unsigned, so After Effects only loads it with
# PlayerDebugMode=1 (Adobe's developer mode for CEP). The installer asks
# before setting it. A signed .zxp would not need it.
set -eu

EXT_ID="com.amvcharsplit.panel"
REPO="aaigenerational-glitch/E-s-Character-Rig"
VERSION_URL="https://raw.githubusercontent.com/$REPO/main/VERSION"
ZIP_URL="https://codeload.github.com/$REPO/zip/refs/heads/main"
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SRC_EXT="$SCRIPT_DIR/../AE/cep-extension"
SRC_VERSION_FILE="$SCRIPT_DIR/../VERSION"

MODE="install"; DRY=0; YES=0; DEBUG=1; LINK=0
EXT_DIR=""; ZIP_FILE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --update) MODE="update" ;;
    --rollback) MODE="rollback" ;;
    --dry-run) DRY=1 ;;
    --yes|-y) YES=1 ;;
    --no-debug) DEBUG=0 ;;
    --symlink) LINK=1 ;;
    --extensions-dir) EXT_DIR="$2"; shift ;;
    --zip-file) ZIP_FILE="$2"; shift; MODE="update" ;;
    --version-url) VERSION_URL="$2"; shift ;;
    --source) SRC_EXT="$2"; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '%s\n' "$*"; }
run() { if [ "$DRY" = 1 ]; then say "[dry-run] $*"; else "$@"; fi; }

# --- version compare: echoes -1, 0 or 1 for $1 vs $2 ---------------------
ver_cmp() {
  awk -v a="$1" -v b="$2" 'BEGIN{
    na=split(a,A,"."); nb=split(b,B,".");
    n=(na>nb?na:nb);
    for(i=1;i<=n;i++){ x=A[i]+0; y=B[i]+0;
      if(x<y){print -1; exit} if(x>y){print 1; exit} }
    print 0 }'
}

# --- detect After Effects + CEP folders ----------------------------------
detect_ae() {
  found=0
  for d in "/Applications"/Adobe\ After\ Effects* \
           "${AE_APPS_DIR:-/nonexistent}"/Adobe\ After\ Effects*; do
    [ -d "$d" ] || continue
    say "  After Effects: $d"; found=1
  done
  [ "$found" = 1 ] || say "  After Effects: not found in /Applications (panel still installs per-user; AE picks it up when present)"
}

if [ -z "$EXT_DIR" ]; then
  EXT_DIR="$HOME/Library/Application Support/Adobe/CEP/extensions"
fi
DEST="$EXT_DIR/$EXT_ID"
BACKUP_ROOT="$(dirname -- "$EXT_DIR")/es-char-rig-backups"

installed_version() {
  if [ -f "$DEST/version.txt" ]; then tr -d ' \t\r\n' < "$DEST/version.txt";
  elif [ -f "$DEST/CSXS/manifest.xml" ]; then
    sed -n 's/.*ExtensionBundleVersion="\([^"]*\)".*/\1/p' "$DEST/CSXS/manifest.xml" | head -1
  else echo "none"; fi
}

verify_ext() { # $1 = extension dir; fails loudly if manifest is wrong
  m="$1/CSXS/manifest.xml"
  [ -f "$m" ] || { echo "ERROR: no CSXS/manifest.xml in $1" >&2; exit 1; }
  grep -q "ExtensionBundleId=\"$EXT_ID\"" "$m" || {
    echo "ERROR: manifest bundle id is not $EXT_ID ($m)" >&2; exit 1; }
  grep -q 'Host Name="AEFT"' "$m" || {
    echo "ERROR: manifest does not declare After Effects (AEFT) host" >&2; exit 1; }
  [ -f "$1/client/index.html" ] && [ -f "$1/host/CharSplit_Host.jsx" ] || {
    echo "ERROR: extension payload incomplete in $1" >&2; exit 1; }
}

backup_current() {
  [ -e "$DEST" ] || return 0
  stamp=$(date +%Y%m%d%H%M%S)
  bk="$BACKUP_ROOT/$EXT_ID-$(installed_version)-$stamp"
  say "Backing up current install -> $bk"
  run mkdir -p "$BACKUP_ROOT"
  if [ "$DRY" = 1 ]; then say "[dry-run] cp -R $DEST $bk"; else cp -R "$DEST" "$bk"; fi
}

install_from() { # $1 = source extension dir, $2 = version
  verify_ext "$1"
  say "Installing E's Char Rig v$2 -> $DEST"
  # preserve user settings across replace
  settings=""
  if [ -f "$DEST/settings.json" ]; then
    settings=$(mktemp); cp "$DEST/settings.json" "$settings"
  fi
  backup_current
  run mkdir -p "$EXT_DIR"
  if [ "$DRY" = 1 ]; then
    say "[dry-run] replace $DEST with $1 (settings.json preserved)"
  else
    rm -rf "$DEST"
    if [ "$LINK" = 1 ]; then ln -s "$1" "$DEST"; else cp -R "$1" "$DEST"; fi
    if [ "$LINK" = 0 ]; then
      # stamp the real product version (manifest ships 0.1.0)
      printf '%s\n' "$2" > "$DEST/version.txt"
      printf 'window.ES_CHAR_RIG_VERSION = "%s";\n' "$2" > "$DEST/client/version.js"
      # portable in-place edit (BSD + GNU sed)
      sed "s/ExtensionBundleVersion=\"[^\"]*\"/ExtensionBundleVersion=\"$2\"/" \
        "$DEST/CSXS/manifest.xml" > "$DEST/CSXS/manifest.xml.tmp"
      mv "$DEST/CSXS/manifest.xml.tmp" "$DEST/CSXS/manifest.xml"
    fi
    [ -n "$settings" ] && cp "$settings" "$DEST/settings.json"
  fi
  [ -n "$settings" ] && rm -f "$settings"
  [ "$DRY" = 1 ] || verify_ext "$DEST"
  say "Installed: $DEST (v$2)"
}

set_debug_mode() {
  [ "$DEBUG" = 1 ] || { say "Skipping PlayerDebugMode (--no-debug). Unsigned panel will NOT load in AE without it."; return 0; }
  if [ "$YES" = 0 ] && [ "$DRY" = 0 ]; then
    printf 'Set PlayerDebugMode=1 for CSXS 9-12 (required for this unsigned panel)? [y/N] '
    read -r ans
    case "$ans" in y|Y|yes|YES) ;; *) say "Skipped. Panel will not load until PlayerDebugMode=1 is set."; return 0 ;; esac
  fi
  for v in 9 10 11 12; do
    if command -v defaults >/dev/null 2>&1; then
      run defaults write "com.adobe.CSXS.$v" PlayerDebugMode 1
    else
      say "[skip] 'defaults' not available (not macOS): would set com.adobe.CSXS.$v PlayerDebugMode=1"
    fi
  done
}

fetch() { # $1 url $2 outfile
  case "$1" in
    file://*) cp "${1#file://}" "$2" ;;
    *) if command -v curl >/dev/null 2>&1; then curl -fsSL "$1" -o "$2";
       else wget -q "$1" -O "$2"; fi ;;
  esac
}

say "E's Char Rig installer ($MODE)"
detect_ae
say "CEP extensions folder: $EXT_DIR"
say "Currently installed: $(installed_version)"

case "$MODE" in
  install)
    ver=$(tr -d ' \t\r\n' < "$SRC_VERSION_FILE")
    install_from "$SRC_EXT" "$ver"
    set_debug_mode
    ;;
  update)
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    if [ -n "$ZIP_FILE" ]; then
      zip="$ZIP_FILE"; remote="local-zip"
    else
      fetch "$VERSION_URL" "$tmp/VERSION"
      remote=$(tr -d ' \t\r\n' < "$tmp/VERSION")
      cur=$(installed_version)
      say "Latest on GitHub: v$remote (installed: $cur)"
      if [ "$cur" != "none" ] && [ "$(ver_cmp "$remote" "$cur")" != "1" ]; then
        say "Already up to date."; exit 0
      fi
      zip="$tmp/repo.zip"
      say "Downloading $ZIP_URL"
      [ "$DRY" = 1 ] || fetch "$ZIP_URL" "$zip"
    fi
    if [ "$DRY" = 1 ]; then
      say "[dry-run] unzip $zip, verify AE/cep-extension, backup + replace $DEST, preserve settings.json"
      exit 0
    fi
    unzip -q "$zip" -d "$tmp/unzipped"
    root=$(find "$tmp/unzipped" -maxdepth 4 -type d -name cep-extension | head -1)
    [ -n "$root" ] || { echo "ERROR: zip has no AE/cep-extension" >&2; exit 1; }
    if [ "$remote" = "local-zip" ]; then
      vf=$(find "$tmp/unzipped" -maxdepth 4 -name VERSION | head -1)
      remote=$(tr -d ' \t\r\n' < "$vf")
      cur=$(installed_version)
      say "Zip version: v$remote (installed: $cur)"
      if [ "$cur" != "none" ] && [ "$(ver_cmp "$remote" "$cur")" != "1" ]; then
        say "Already up to date (zip is not newer)."; exit 0
      fi
    fi
    install_from "$root" "$remote"
    set_debug_mode
    ;;
  rollback)
    latest=$(ls -dt "$BACKUP_ROOT"/"$EXT_ID"-* 2>/dev/null | head -1 || true)
    [ -n "$latest" ] || { echo "ERROR: no backup in $BACKUP_ROOT" >&2; exit 1; }
    say "Rolling back to $latest"
    if [ "$DRY" = 1 ]; then say "[dry-run] replace $DEST with $latest"; exit 0; fi
    settings=""
    [ -f "$DEST/settings.json" ] && { settings=$(mktemp); cp "$DEST/settings.json" "$settings"; }
    rm -rf "$DEST"; cp -R "$latest" "$DEST"
    [ -n "$settings" ] && { cp "$settings" "$DEST/settings.json"; rm -f "$settings"; }
    verify_ext "$DEST"
    say "Rolled back: $DEST (v$(installed_version))"
    ;;
esac

say "Restart After Effects, then Window > Extensions > AMVCharSplit (E's Char Rig)."
