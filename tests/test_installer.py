"""Installer/updater tests: run installer/install.sh against fake
CEP/AE directories (no Adobe, no network). Windows install.ps1 is
checked statically (no PowerShell on this VM)."""
import os
import shutil
import subprocess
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


def _make_repo_zip(path, version):
    src = os.path.join(ROOT, "AE", "cep-extension")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("E-s-Character-Rig-main/VERSION", version + "\n")
        for base, _dirs, files in os.walk(src):
            for f in files:
                full = os.path.join(base, f)
                rel = os.path.relpath(full, src)
                z.write(full, "E-s-Character-Rig-main/AE/cep-extension/" + rel)


def test_update_from_zip_preserves_settings_and_backs_up():
    with tempfile.TemporaryDirectory() as td:
        apps, ext = _fake_env(td)
        _run(["--yes", "--no-debug", "--extensions-dir", ext],
             {"AE_APPS_DIR": apps})
        dest = os.path.join(ext, EXT_ID)
        with open(os.path.join(dest, "settings.json"), "w") as fh:
            fh.write('{"toolDir": "/keep/me"}')
        zpath = os.path.join(td, "repo.zip")
        _make_repo_zip(zpath, "9.9.9")
        out = _run(["--yes", "--no-debug", "--extensions-dir", ext,
                    "--zip-file", zpath], {"AE_APPS_DIR": apps})
        assert "v9.9.9" in out
        assert open(os.path.join(dest, "version.txt")).read().strip() == "9.9.9"
        assert "/keep/me" in open(os.path.join(dest, "settings.json")).read()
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
                   "Compare-Version"):
        assert needle in ps1, needle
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


if __name__ == "__main__":
    for fn in (test_dry_run_changes_nothing_and_detects_ae,
               test_install_stamps_version_and_verifies_manifest,
               test_update_from_zip_preserves_settings_and_backs_up,
               test_rollback_restores_previous_version,
               test_windows_and_panel_wiring_present):
        fn()
        print(f"ok {fn.__name__}")
