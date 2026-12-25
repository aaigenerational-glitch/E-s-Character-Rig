"""E's Char Rig Studio base app: server API + frontend wiring.

Runs the real HTTP server on an ephemeral port (no browser, no AE).
Pipeline/finder subprocess paths are covered by their own tests; here
health, static UI, autocomplete, PSD roundtrip via API and AE bundle
export are exercised end to end.
"""
import base64
import io
import json
import os
import sys
import threading
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, ROOT)

import server as app_server  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402


def _serve():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app_server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1]


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _png_url(color, size=(60, 80), hole=False):
    from PIL import Image
    img = Image.new("RGBA", size, color)
    if hole:
        for x in range(20, 40):
            for y in range(30, 50):
                img.putpixel((x, y), (0, 0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_health_and_static_ui():
    srv, base = _serve()
    try:
        with urllib.request.urlopen(base + "/api/health", timeout=10) as r:
            health = json.loads(r.read())
        assert health["ok"] and health["backend"]
        assert health["version"] == open(
            os.path.join(ROOT, "VERSION")).read().strip()
        with urllib.request.urlopen(base + "/", timeout=10) as r:
            html = r.read().decode()
        for needle in ("Find Characters", "Cut + Clean + Redraw + Auto-Rig",
                       "Send to After Effects", "Import PSD", "Export PSD",
                       "AI autocomplete", "Keep weapon", "Remove weapon",
                       "AI colourise", 'data-view="front"',
                       'data-view="side"', 'data-view="back"',
                       'data-tool="clone"', 'data-tool="eyedropper"',
                       'data-tool="fill"', "addPin", "addIk",
                       "liveToggle", "headShake", "dashStop", "bakeBtn",
                       "idleSway", "windTurb"):
            assert needle in html, needle
        js = open(os.path.join(ROOT, "app", "static", "app.js")).read()
        for needle in ("/api/find", "/api/pipeline", "/api/autocomplete",
                       "/api/psd/import", "/api/export/psd",
                       "/api/export/ae", "floodFill", "cloneSegment",
                       "seedRigFromPipeline", "stepPhysics", "solveIK",
                       "buildStrands", "finishBake", "requestAnimationFrame",
                       "hairBake"):
            assert needle in js, needle
    finally:
        srv.shutdown()


def test_autocomplete_fills_hole_palette_locked():
    srv, base = _serve()
    try:
        layer = _png_url((200, 40, 60, 255), hole=True)
        # mask = the hole
        from PIL import Image
        mask = Image.new("L", (60, 80), 0)
        for x in range(20, 40):
            for y in range(30, 50):
                mask.putpixel((x, y), 255)
        buf = io.BytesIO(); mask.save(buf, "PNG")
        mask_url = "data:image/png;base64," + base64.b64encode(
            buf.getvalue()).decode()
        doc = _post(base, "/api/autocomplete",
                    {"layer": layer, "mask": mask_url})
        assert doc["filled_px"] == 400
        raw = base64.b64decode(doc["layer"].split(",", 1)[1])
        out = Image.open(io.BytesIO(raw)).convert("RGBA")
        r, g, b, a = out.getpixel((30, 40))
        assert a == 255 and r > 120 and g < 110  # palette red, not hole
    finally:
        srv.shutdown()


def test_psd_and_ae_export_via_api():
    srv, base = _serve()
    try:
        payload = {
            "canvas": {"width": 60, "height": 80},
            "layers": [
                {"name": "back hair", "png": _png_url((30, 30, 90, 255)),
                 "opacity": 255, "visible": True, "hair": True,
                 "pivot": [30, 10]},
                {"name": "face", "png": _png_url((240, 210, 190, 255)),
                 "opacity": 200, "visible": True, "pivot": [30, 30]},
            ],
            "project": {
                "name": "TestChar", "view": "front",
                "pins": [{"name": "pin_1", "x": 30, "y": 12,
                          "layer": "back hair"}],
                "nulls": [{"name": "null_root", "x": 30, "y": 70},
                          {"name": "null_mid", "x": 20, "y": 45},
                          {"name": "null_end", "x": 12, "y": 25}],
                "ik_chains": [{"name": "ik_arm", "root": "null_root",
                               "mid": "null_mid", "end": "null_end",
                               "bend_direction": 1, "stiffness": 50,
                               "limits": [-150, 150]}],
                "hair_physics": {"wind": {"direction": 0, "strength": 40,
                                          "gust": 25, "turbulence": 25,
                                          "seed": 1, "preset": "Normal"}},
            },
        }
        doc = _post(base, "/api/export/psd", payload)
        assert doc["bytes"] > 100
        back = _post(base, "/api/psd/import", {"psd": doc["psd"]})
        assert [l["name"] for l in back["layers"]] == ["back hair", "face"]
        assert back["layers"][1]["opacity"] == 200

        ae = _post(base, "/api/export/ae", payload)
        z = zipfile.ZipFile(io.BytesIO(base64.b64decode(ae["zip"])))
        names = z.namelist()
        assert "SendToAE.jsx" in names and "rig.json" in names
        assert sum(n.endswith(".png") for n in names) == 2
        jsx = z.read("SendToAE.jsx").decode()
        assert "CTRL_MASTER" in jsx and "PIN_pin_1" in jsx
        rig = json.loads(z.read("rig.json"))
        assert rig["ik_chains"][0]["name"] == "ik_arm"
        assert rig["pins"][0]["name"] == "pin_1"
    finally:
        srv.shutdown()


if __name__ == "__main__":
    test_health_and_static_ui(); print("ok health/static")
    test_autocomplete_fills_hole_palette_locked(); print("ok autocomplete")
    test_psd_and_ae_export_via_api(); print("ok psd/ae export")
