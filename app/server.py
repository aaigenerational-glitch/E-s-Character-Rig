#!/usr/bin/env python3
"""E's Char Rig base application server (local only).

Serves the Photoshop-like editor in app/static and bridges it to the
local Python backend (same package the AE panel runs):

  GET  /api/health          version / python / backend probe
  POST /api/find            {image: dataURL} -> character candidates
  POST /api/pipeline        {image, view, weapon, colorize}
                            -> split --clean-all layers + manifest + rig
  POST /api/autocomplete    {layer: dataURL, mask: dataURL}
                            -> inpaint + palette-lock redraw of the mask
  POST /api/psd/import      {psd: base64} -> layers
  POST /api/export/psd      {canvas, layers:[{name,png,opacity,visible}]}
                            -> {psd: base64}
  POST /api/export/ae       {project, layers:[{name,png,...}]}
                            -> {zip: base64, jsx, rig} PNG layers +
                               SendToAE.jsx + rig.json
  POST /api/export/pngs     same payload -> zip of PNG layers + rig.json

Run:  python app/server.py [--port 8765] [--no-browser]
Everything stays on this machine; no uploads anywhere.
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
STATIC = os.path.join(APP_DIR, "static")
sys.path.insert(0, ROOT)


def _version():
    try:
        with open(os.path.join(ROOT, "VERSION")) as fh:
            return fh.read().strip()
    except OSError:
        return "0.0.0"


def _data_url_bytes(url):
    if not url or "," not in url:
        raise ValueError("expected a data URL")
    return base64.b64decode(url.split(",", 1)[1])


def _png_data_url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def _run_backend(args, timeout=900):
    """Run `python -m amvcharsplit ...` in ROOT; return (rc, output)."""
    proc = subprocess.run(
        [sys.executable, "-m", "amvcharsplit"] + args,
        cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _layer_payload(folder, manifest):
    layers = []
    for rec in manifest.get("layers", []):
        path = os.path.join(folder, rec.get("file", ""))
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            png = _png_data_url(fh.read())
        layers.append({
            "name": rec.get("name", "layer"), "png": png,
            "pivot": rec.get("pivot"), "parent": rec.get("parent"),
            "z": rec.get("z", 0), "kind": rec.get("kind", ""),
            "opacity": 255, "visible": rec.get("in_composite", True),
        })
    layers.sort(key=lambda l: l["z"])
    return layers


def api_find(body):
    raw = _data_url_bytes(body["image"])
    with tempfile.TemporaryDirectory(prefix="escharrig-find-") as td:
        src = os.path.join(td, "source.png")
        with open(src, "wb") as fh:
            fh.write(raw)
        out = os.path.join(td, "characters")
        rc, log = _run_backend(["find-characters", src, "-o", out, "--json"])
        doc_path = os.path.join(out, "characters.json")
        if not os.path.isfile(doc_path):
            raise RuntimeError("Character finder did not finish. " + log[-800:])
        with open(doc_path) as fh:
            doc = json.load(fh)
        candidates = []
        for rec in doc.get("characters", []):
            cand = {"index": rec.get("index"), "score": rec.get("score"),
                    "source": rec.get("source")}
            for key in ("cutout", "thumb"):
                p = os.path.join(out, rec.get(key, ""))
                if os.path.isfile(p):
                    with open(p, "rb") as fh:
                        cand[key] = _png_data_url(fh.read())
            candidates.append(cand)
        return {"candidates": candidates, "log": log[-400:]}


def api_pipeline(body):
    raw = _data_url_bytes(body["image"])
    view = body.get("view", "front")
    if view not in ("front", "side", "back"):
        raise ValueError("view must be front, side or back")
    with tempfile.TemporaryDirectory(prefix="escharrig-split-") as td:
        src = os.path.join(td, "source.png")
        with open(src, "wb") as fh:
            fh.write(raw)
        out = os.path.join(td, "parts")
        args = ["split", src, "-o", out, "--clean-all", "--view", view,
                "--remove-weapon" if body.get("weapon") == "remove"
                else "--keep-weapon"]
        if body.get("colorize"):
            args.append("--colorize")
        rc, log = _run_backend(args)
        man_path = os.path.join(out, "manifest.json")
        if '"split": true' not in log or not os.path.isfile(man_path):
            raise RuntimeError("Cut/clean/redraw did not finish. " + log[-1200:])
        with open(man_path) as fh:
            manifest = json.load(fh)
        rig = None
        rig_path = os.path.join(out, "rig.json")
        if os.path.isfile(rig_path):
            with open(rig_path) as fh:
                rig = json.load(fh)
        return {"canvas": manifest.get("canvas"),
                "layers": _layer_payload(out, manifest),
                "manifest": {k: manifest.get(k) for k in
                             ("canvas", "settings", "view")},
                "rig": rig, "log": log[-400:]}


def api_autocomplete(body):
    """AI autocomplete redraw: inpaint the masked region, then
    palette-lock the result to the layer's own cel palette so the
    redrawn area matches the existing flats instead of drifting."""
    import numpy as np
    from PIL import Image
    layer = Image.open(io.BytesIO(_data_url_bytes(body["layer"]))).convert("RGBA")
    mask_img = Image.open(io.BytesIO(_data_url_bytes(body["mask"]))).convert("L")
    if mask_img.size != layer.size:
        mask_img = mask_img.resize(layer.size)
    arr = np.asarray(layer).copy()
    mask = (np.asarray(mask_img) > 127).astype(np.uint8)
    if mask.sum() == 0:
        # No selection: complete transparent holes inside the layer bbox.
        mask = (arr[:, :, 3] == 0).astype(np.uint8)
        if mask.sum() == 0:
            raise ValueError("Select an area (or leave transparent holes) "
                             "for AI autocomplete to redraw.")
    try:
        import cv2
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, mask, 6, cv2.INPAINT_TELEA)
        rgb = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
    except Exception:
        rgb = arr[:, :, :3].copy()
        keep = mask == 0
        if keep.any():
            rgb[mask == 1] = np.median(rgb[keep], axis=0)
    # Palette-lock: snap redrawn pixels to the layer's dominant colours.
    keep = (mask == 0) & (arr[:, :, 3] > 0)
    if keep.sum() > 50:
        px = arr[:, :, :3][keep]
        # quantise to 5 bits/channel, take the 24 most common colours
        q = (px >> 3).astype(np.int32)
        keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
        vals, counts = np.unique(keys, return_counts=True)
        top = vals[np.argsort(-counts)[:24]]
        palette = np.stack([(top // 1024) << 3,
                            ((top // 32) % 32) << 3,
                            (top % 32) << 3], axis=1).astype(np.float32)
        region = rgb[mask == 1].astype(np.float32)
        if len(region):
            d = ((region[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
            snapped = palette[np.argmin(d, axis=1)]
            # keep some inpaint shading: 70% palette, 30% inpaint
            rgb[mask == 1] = (0.7 * snapped + 0.3 * region).astype(np.uint8)
    out = arr.copy()
    out[:, :, :3] = np.where(mask[:, :, None] == 1, rgb, arr[:, :, :3])
    out[:, :, 3] = np.where(mask == 1, 255, arr[:, :, 3])
    buf = io.BytesIO()
    Image.fromarray(out, "RGBA").save(buf, "PNG")
    return {"layer": _png_data_url(buf.getvalue()),
            "filled_px": int(mask.sum())}


def api_psd_import(body):
    from amvcharsplit import psdio
    raw = base64.b64decode(body["psd"])
    with tempfile.TemporaryDirectory(prefix="escharrig-psd-") as td:
        path = os.path.join(td, "import.psd")
        with open(path, "wb") as fh:
            fh.write(raw)
        doc = psdio.read_psd(path)
    layers = []
    for rec in doc["layers"]:
        buf = io.BytesIO()
        rec["rgba"].save(buf, "PNG")
        layers.append({"name": rec["name"], "png": _png_data_url(buf.getvalue()),
                       "offset": list(rec.get("offset", (0, 0))),
                       "opacity": rec.get("opacity", 255),
                       "visible": rec.get("visible", True)})
    return {"canvas": {"width": doc["width"], "height": doc["height"]},
            "layers": layers}


def _decode_layers(body):
    from PIL import Image
    layers = []
    for rec in body.get("layers", []):
        img = Image.open(io.BytesIO(_data_url_bytes(rec["png"]))).convert("RGBA")
        layers.append({"name": rec.get("name", "layer"), "rgba": img,
                       "offset": tuple(rec.get("offset", (0, 0))),
                       "opacity": int(rec.get("opacity", 255)),
                       "visible": bool(rec.get("visible", True)),
                       "pivot": rec.get("pivot"),
                       "parent": rec.get("parent"),
                       "hair": bool(rec.get("hair", False))})
    if not layers:
        raise ValueError("No layers to export.")
    return layers


def api_export_psd(body):
    from amvcharsplit import psdio
    canvas = body.get("canvas") or {}
    layers = _decode_layers(body)
    w = int(canvas.get("width") or layers[0]["rgba"].width)
    h = int(canvas.get("height") or layers[0]["rgba"].height)
    with tempfile.TemporaryDirectory(prefix="escharrig-psd-") as td:
        path = os.path.join(td, "character.psd")
        psdio.write_psd(path, layers, (w, h))
        with open(path, "rb") as fh:
            raw = fh.read()
    return {"psd": base64.b64encode(raw).decode(), "bytes": len(raw)}


def api_export_bundle(body, with_jsx):
    """PNG layers + rig.json (+ SendToAE.jsx) as a zip."""
    from amvcharsplit import aeexport
    canvas = body.get("canvas") or {}
    layers = _decode_layers(body)
    w = int(canvas.get("width") or layers[0]["rgba"].width)
    h = int(canvas.get("height") or layers[0]["rgba"].height)
    project = dict(body.get("project") or {})
    project.setdefault("name", "ECharRig_Character")
    project["canvas"] = {"width": w, "height": h}
    project["layers"] = [{
        "name": l["name"], "file": "layers/%02d_%s.png" % (
            i, "".join(c if c.isalnum() or c in "-_" else "_"
                       for c in l["name"])),
        "pivot": l.get("pivot") or [w // 2, h // 2],
        "parent": l.get("parent"), "opacity": l["opacity"],
        "visible": l["visible"], "hair": l.get("hair", False),
    } for i, l in enumerate(layers)]
    # Normalise app rig editor shapes ({x,y}) to aeexport shapes ({pos}).
    def _pos(item):
        return item.get("pos") or [item.get("x", w // 2),
                                   item.get("y", h // 2)]
    project["nulls"] = [{"name": n["name"], "pos": _pos(n),
                         "parent": n.get("parent")}
                        for n in project.get("nulls", [])]
    project["pins"] = [{"name": p["name"], "pos": _pos(p),
                        "layer": p.get("layer"),
                        "parent_null": p.get("parent_null") or p.get("parent")}
                       for p in project.get("pins", [])]
    null_pos = {n["name"]: n["pos"] for n in project["nulls"]}
    chains = []
    for ch in project.get("ik_chains", []):
        lim = ch.get("limits") or [20, 170]
        chains.append({
            "name": ch.get("name", "ik"), "root": ch["root"],
            "mid": ch["mid"], "end": ch["end"],
            "bend_direction": 1 if (ch.get("bend_direction", 1) or 1) > 0 else -1,
            # app slider 0..100 (stiff) -> aeexport 0..1 (0 = full IK)
            "stiffness": max(0.0, min(1.0,
                             (ch.get("stiffness", 50) or 0) / 100.0)),
            "limits": [max(5, min(175, abs(lim[0]))),
                       max(10, min(179, abs(lim[1])))],
            "root_pos": null_pos.get(ch["root"]),
            "mid_pos": null_pos.get(ch["mid"]),
            "end_pos": null_pos.get(ch["end"]),
        })
    project["ik_chains"] = chains
    wind = (project.get("hair_physics") or {}).get("wind") or {}
    project["controls"] = {
        "Wind Direction": wind.get("direction", 0),
        "Wind Strength": wind.get("strength", 0),
        "Wind Gust": wind.get("gust", 25),
        "Wind Turbulence": wind.get("turbulence", 0),
        "Wind Seed": wind.get("seed", 1),
    }
    rig = {"name": project["name"], "canvas": project["canvas"],
           "view": project.get("view", "front"),
           "layers": project["layers"],
           "pins": project.get("pins", []),
           "nulls": project.get("nulls", []),
           "ik_chains": project.get("ik_chains", []),
           "hair_physics": project.get("hair_physics", {}),
           "guided_pins_note": "ExtendScript cannot create puppet pins; "
                               "PIN_ guide nulls mark where to click with "
                               "the Puppet Pin tool."}
    jsx = aeexport.generate_ae_jsx(project) if with_jsx else ""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rec, layer in zip(project["layers"], layers):
            png = io.BytesIO()
            layer["rgba"].save(png, "PNG")
            z.writestr(rec["file"], png.getvalue())
        z.writestr("rig.json", json.dumps(rig, indent=2))
        if with_jsx:
            z.writestr("SendToAE.jsx", jsx)
            z.writestr("README_AE.txt",
                       "In After Effects: File > Scripts > Run Script File "
                       "> SendToAE.jsx (keep it beside the layers/ folder). "
                       "Layers, nulls, CTRL_MASTER hair-physics/wind "
                       "controls and IK expressions are built for you. "
                       "Puppet pins are guided: click each PIN_ guide with "
                       "the Puppet Pin tool (ExtendScript cannot create "
                       "pins), then rename/wire per rig.json.\n")
    return {"zip": base64.b64encode(buf.getvalue()).decode(),
            "jsx": jsx, "rig": rig}


ROUTES = {
    "/api/find": api_find,
    "/api/pipeline": api_pipeline,
    "/api/autocomplete": api_autocomplete,
    "/api/psd/import": api_psd_import,
    "/api/export/psd": api_export_psd,
    "/api/export/ae": lambda b: api_export_bundle(b, True),
    "/api/export/pngs": lambda b: api_export_bundle(b, False),
}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=STATIC, **kw)

    def log_message(self, fmt, *args):
        sys.stderr.write("[escharrig-app] " + fmt % args + "\n")

    def _json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/health":
            backend = os.path.isfile(os.path.join(
                ROOT, "amvcharsplit", "__main__.py"))
            return self._json(200, {"ok": True, "version": _version(),
                                    "python": sys.version.split()[0],
                                    "backend": backend, "root": ROOT})
        if self.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if not fn:
            return self._json(404, {"error": "unknown endpoint " + self.path})
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            self._json(200, fn(body))
        except Exception as exc:  # clear error to the UI, never a hang
            self._json(400, {"error": str(exc)})


def main(argv=None):
    ap = argparse.ArgumentParser(description="E's Char Rig base application")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = "http://127.0.0.1:%d/" % args.port
    print("E's Char Rig v%s base app: %s" % (_version(), url))
    print("Backend: %s (python %s)" % (ROOT, sys.version.split()[0]))
    if not args.no_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
