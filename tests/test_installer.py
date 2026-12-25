"""Installer/updater tests: run installer/install.sh against fake
CEP/AE directories (no Adobe, no network). Windows install.ps1 is
checked statically (no PowerShell on this VM)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SH = os.path.join(ROOT, "installer", "install.sh")
EXT_ID = "com.amvcharsplit.panel"


def _run(args, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(["sh", SH] + args, capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _fake_env(td):
    apps = os.path.join(td, "Applications")
    os.makedirs(os.path.join(apps, "Adobe After Effects 2025"))
    ext = os.path.join(td, "CEP", "extensions")
    os.makedirs(ext)
    return apps, ext


def test_dry_run_changes_nothing_and_detects_ae():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        out = _run(["--dry-run", "--extensions-dir", ext],
                   {"AE_APPS_DIR": apps})
        assert "Adobe After Effects 2025" in out
        assert "[dry-run]" in out
        assert "bundle backend" in out
        assert "settings.json" in out
        assert not os.path.exists(os.path.join(ext, EXT_ID))


def test_install_stamps_version_and_verifies_manifest():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        out = _run(["--yes", "--no-debug", "--extensions-dir", ext],
                   {"AE_APPS_DIR": apps})
        dest = os.path.join(ext, EXT_ID)
        ver = open(os.path.join(ROOT, "VERSION")).read().strip()
        assert open(os.path.join(dest, "version.txt")).read().strip() == ver
        assert ver in open(os.path.join(dest, "client", "version.js")).read()
        manifest = open(os.path.join(dest, "CSXS", "manifest.xml")).read()
        assert f'ExtensionBundleVersion="{ver}"' in manifest
        assert f'ExtensionBundleId="{EXT_ID}"' in manifest
        assert os.path.isfile(os.path.join(dest, "client", "index.html"))
        assert "Installed:" in out


def _make_repo_zip(path, version, with_backend=True):
    src = os.path.join(ROOT, "AE", "cep-extension")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("E-s-Character-Rig-main/VERSION", version + "\n")
        z.write(os.path.join(ROOT, "requirements.txt"),
                "E-s-Character-Rig-main/requirements.txt")
        for base, _dirs, files in os.walk(src):
            for f in files:
                full = os.path.join(base, f)
                rel = os.path.relpath(full, src)
                z.write(full, "E-s-Character-Rig-main/AE/cep-extension/" + rel)
        if with_backend:
            pkg = os.path.join(ROOT, "amvcharsplit")
            for base, dirs, files in os.walk(pkg):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for f in files:
                    full = os.path.join(base, f)
                    rel = os.path.relpath(full, ROOT)
                    z.write(full, "E-s-Character-Rig-main/" + rel)


def test_update_from_zip_preserves_settings_and_backs_up():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        _run(["--yes", "--no-debug", "--extensions-dir", ext],
             {"AE_APPS_DIR": apps})
        dest = os.path.join(ext, EXT_ID)
        with open(os.path.join(dest, "settings.json"), "w") as fh:
            fh.write('{"toolDir": "/stale/old", "custom": "keep-me"}')
        zpath = os.path.join(td, "repo.zip")
        _make_repo_zip(zpath, "9.9.9")
        out = _run(["--yes", "--no-debug", "--extensions-dir", ext,
                    "--zip-file", zpath], {"AE_APPS_DIR": apps})
        assert "v9.9.9" in out
        assert open(os.path.join(dest, "version.txt")).read().strip() == "9.9.9"
        # other settings keys survive; toolDir/python are rewritten
        # to the bundled backend + detected Python
        cfg = json.load(open(os.path.join(dest, "settings.json")))
        assert cfg["custom"] == "keep-me"
        assert cfg["toolDir"] == os.path.join(dest, "backend")
        assert "python" in cfg
        assert os.path.isfile(os.path.join(
            dest, "backend", "amvcharsplit", "__main__.py"))
        backups = os.path.join(td, "CEP", "es-char-rig-backups")
        assert os.path.isdir(backups) and os.listdir(backups)
        # same zip again: not newer -> no-op
        out = _run(["--yes", "--no-debug", "--extensions-dir", ext,
                    "--zip-file", zpath], {"AE_APPS_DIR": apps})
        assert "Already up to date" in out


def test_rollback_restores_previous_version():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        _run(["--yes", "--no-debug", "--extensions-dir", ext],
             {"AE_APPS_DIR": apps})
        ver = open(os.path.join(ROOT, "VERSION")).read().strip()
        zpath = os.path.join(td, "repo.zip")
        _make_repo_zip(zpath, "9.9.9")
        _run(["--yes", "--no-debug", "--extensions-dir", ext,
              "--zip-file", zpath], {"AE_APPS_DIR": apps})
        out = _run(["--rollback", "--extensions-dir", ext],
                   {"AE_APPS_DIR": apps})
        dest = os.path.join(ext, EXT_ID)
        assert open(os.path.join(dest, "version.txt")).read().strip() == ver
        assert "Rolled back" in out


def test_windows_and_panel_wiring_present():
    ps1 = open(os.path.join(ROOT, "installer", "install.ps1")).read()
    for needle in ("PlayerDebugMode", "APPDATA", "Adobe\\CEP\\extensions",
                   "E-s-Character-Rig", "Rollback", "settings.json",
                   "Compare-Version", "Detect-Python", "Write-Settings",
                   "py -3", "Programs\\Python\\Python3*",
                   "amvcharsplit\\__main__.py", "backend",
                   "NEXT STEP", "pip install", "ES_CHAR_RIG_PYTHON"):
        assert needle in ps1, needle
    sh = open(os.path.join(ROOT, "installer", "install.sh")).read()
    for needle in ("detect_python", "/opt/homebrew/bin/python3",
                   "/usr/local/bin/python3", "backend/amvcharsplit",
                   "NEXT STEP", "ES_CHAR_RIG_PYTHON"):
        assert needle in sh, needle
    bat = open(os.path.join(ROOT, "installer", "Install-ECharRig.bat")).read()
    assert "install.ps1" in bat
    html = open(os.path.join(ROOT, "AE", "cep-extension", "client",
                             "index.html")).read()
    assert 'id="checkUpdate"' in html and "version.js" in html
    main = open(os.path.join(ROOT, "AE", "cep-extension", "client",
                             "main.js")).read()
    assert "raw.githubusercontent.com" in main
    assert "ES_CHAR_RIG_VERSION" in main
    assert os.path.isfile(os.path.join(ROOT, "installer", "INSTALL.md"))


def test_install_bundles_backend_and_writes_settings():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        out = _run(["--yes", "--no-debug", "--extensions-dir", ext],
                   {"AE_APPS_DIR": apps,
                    "ES_CHAR_RIG_PYTHON": sys.executable})
        dest = os.path.join(ext, EXT_ID)
        backend = os.path.join(dest, "backend")
        assert os.path.isfile(os.path.join(
            backend, "amvcharsplit", "__main__.py"))
        assert os.path.isfile(os.path.join(backend, "requirements.txt"))
        assert os.path.isfile(os.path.join(backend, "VERSION"))
        for base, dirs, _files in os.walk(backend):
            assert "__pycache__" not in dirs
        cfg = json.load(open(os.path.join(dest, "settings.json")))
        assert cfg["toolDir"] == backend
        assert cfg["python"] == sys.executable
        assert "Bundled backend" in out
        assert "settings.json" in out


def test_missing_python_prints_next_step_not_silent_failure():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        out = _run(["--yes", "--no-debug", "--extensions-dir", ext],
                   {"AE_APPS_DIR": apps,
                    "ES_CHAR_RIG_PYTHON": "/nonexistent/python"})
        dest = os.path.join(ext, EXT_ID)
        assert "NEXT STEP" in out
        assert "pip install" in out
        assert "requirements.txt" in out
        assert "Fix paths" in out
        cfg = json.load(open(os.path.join(dest, "settings.json")))
        assert cfg["toolDir"] == os.path.join(dest, "backend")
        assert cfg["python"] == ""
        assert os.path.isfile(os.path.join(
            dest, "backend", "amvcharsplit", "__main__.py"))


def test_update_zip_without_backend_fails_loudly():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        zpath = os.path.join(td, "repo.zip")
        _make_repo_zip(zpath, "9.9.9", with_backend=False)
        env = dict(os.environ, AE_APPS_DIR=apps)
        r = subprocess.run(
            ["sh", SH, "--yes", "--no-debug", "--extensions-dir", ext,
             "--zip-file", zpath], capture_output=True, text=True, env=env)
        assert r.returncode != 0
        assert "no amvcharsplit backend" in (r.stdout + r.stderr)


if __name__ == "__main__":
    for fn in (test_dry_run_changes_nothing_and_detects_ae,
               test_install_stamps_version_and_verifies_manifest,
               test_update_from_zip_preserves_settings_and_backs_up,
               test_rollback_restores_previous_version,
               test_windows_and_panel_wiring_present,
               test_install_bundles_backend_and_writes_settings,
               test_missing_python_prints_next_step_not_silent_failure,
               test_update_zip_without_backend_fails_loudly):
        fn()
        print(f"ok {fn.__name__}")
