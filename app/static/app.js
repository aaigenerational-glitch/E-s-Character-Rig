"use strict";
/* E's Char Rig Studio — Photoshop-like base application.
   Layers are full-canvas offscreen canvases (bottom-to-top array).
   Tools edit the active layer; selection masks brush/fill/autocomplete.
   Pipeline, finder, PSD and AE export run on the local server. */
const $ = id => document.getElementById(id);
const state = {
  W: 0, H: 0, layers: [], active: -1, tool: "brush", view: "front",
  sourceDataUrl: "", zoom: 1, panX: 40, panY: 30,
  selection: null,           // canvas mask or null
  cloneSrc: null, cloneOff: null,
  pins: [], nulls: [], ikChains: [],
  undo: [], redo: [], placing: null, // "pin" | "null"
  wind: {direction: 0, strength: 0, gust: 25, turbulence: 0, seed: 1,
         preset: "Still"},
};
const view = $("view"), overlay = $("overlay");
const vctx = view.getContext("2d"), octx = overlay.getContext("2d");

function status(t, err) {
  const el = $("status"); el.textContent = t;
  el.className = err ? "error" : "";
}
async function api(path, body) {
  const r = await fetch(path, {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body || {})});
  const doc = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(doc.error || ("HTTP " + r.status));
  return doc;
}
function busy(btn, on, label) {
  if (!btn) return;
  btn.disabled = on;
  if (label) { btn.dataset.old = btn.textContent; btn.textContent = label; }
  else if (btn.dataset.old) btn.textContent = btn.dataset.old;
}
function download(name, blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
const b64ToBlob = (b64, type) => new Blob(
  [Uint8Array.from(atob(b64), c => c.charCodeAt(0))], {type});

/* ---------------- document / layers ---------------- */
function makeCanvas(w, h) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  return c;
}
function newDocument(w, h) {
  state.W = w; state.H = h; state.layers = []; state.active = -1;
  state.selection = null; state.pins = []; state.nulls = [];
  state.ikChains = []; state.undo = []; state.redo = [];
  view.width = overlay.width = w; view.height = overlay.height = h;
  $("emptyHint").style.display = "none";
  $("docInfo").textContent = w + " × " + h + " px";
  fitZoom(); renderLayers(); renderRig(); draw();
}
function addLayer(name, img, opts) {
  opts = opts || {};
  const c = makeCanvas(state.W, state.H);
  const ctx = c.getContext("2d");
  if (img) {
    const ox = (opts.offset && opts.offset[0]) || 0;
    const oy = (opts.offset && opts.offset[1]) || 0;
    ctx.drawImage(img, ox, oy);
  }
  const layer = {name: name || "Layer", canvas: c,
    opacity: opts.opacity == null ? 255 : opts.opacity,
    visible: opts.visible !== false, pivot: opts.pivot || null,
    parent: opts.parent || null, kind: opts.kind || "",
    hair: /hair/i.test(name || "")};
  state.layers.push(layer);
  state.active = state.layers.length - 1;
  return layer;
}
const activeLayer = () => state.layers[state.active] || null;

function draw() {
  if (state.live && state.live.on) return drawLive();
  vctx.clearRect(0, 0, state.W, state.H);
  for (const l of state.layers) {
    if (!l.visible) continue;
    vctx.globalAlpha = l.opacity / 255;
    vctx.drawImage(l.canvas, 0, 0);
  }
  vctx.globalAlpha = 1;
  drawOverlay();
  applyTransform();
}
function applyTransform() {
  $("canvasHolder").style.transform =
    `translate(${state.panX}px,${state.panY}px) scale(${state.zoom})`;
  $("zoomLabel").textContent = Math.round(state.zoom * 100) + "%";
}
function fitZoom() {
  if (!state.W) return;
  const r = $("stage").getBoundingClientRect();
  state.zoom = Math.max(0.05, Math.min((r.width - 70) / state.W,
                                       (r.height - 60) / state.H, 2));
  state.panX = Math.max(15, (r.width - state.W * state.zoom) / 2);
  state.panY = Math.max(15, (r.height - state.H * state.zoom) / 2);
  applyTransform();
}
function drawOverlay() {
  octx.clearRect(0, 0, state.W, state.H);
  if (state.selection) {
    octx.save();
    octx.globalAlpha = 0.35; octx.fillStyle = "#2ea6ff";
    octx.drawImage(state.selection, 0, 0);
    octx.restore();
  }
  if (!$("showRig").checked) return;
  const dot = (x, y, color, label, square) => {
    octx.save();
    octx.fillStyle = color; octx.strokeStyle = "#fff"; octx.lineWidth = 1.5;
    octx.beginPath();
    if (square) octx.rect(x - 6, y - 6, 12, 12);
    else octx.arc(x, y, 7, 0, Math.PI * 2);
    octx.fill(); octx.stroke();
    octx.fillStyle = "#fff"; octx.font = "bold 11px sans-serif";
    octx.fillText(label, x + 10, y - 8);
    octx.restore();
  };
  // IK chain lines first
  octx.save(); octx.strokeStyle = "#35d99a"; octx.lineWidth = 2.5;
  for (const ch of state.ikChains) {
    const pts = [ch.root, ch.mid, ch.end].map(n =>
      state.nulls.find(x => x.name === n)).filter(Boolean);
    if (pts.length === 3) {
      octx.beginPath(); octx.moveTo(pts[0].x, pts[0].y);
      octx.lineTo(pts[1].x, pts[1].y); octx.lineTo(pts[2].x, pts[2].y);
      octx.stroke();
    }
  }
  octx.restore();
  state.nulls.forEach(n => dot(n.x, n.y, "#7c5cff", n.name, true));
  state.pins.forEach(p => dot(p.x, p.y, "#ff9f2e", p.name, false));
}

/* ---------------- undo ---------------- */
function snapshot() {
  if (!state.W) return;
  state.undo.push({
    layers: state.layers.map(l => ({...l,
      canvas: (() => { const c = makeCanvas(state.W, state.H);
        c.getContext("2d").drawImage(l.canvas, 0, 0); return c; })()})),
    active: state.active,
    pins: JSON.parse(JSON.stringify(state.pins)),
    nulls: JSON.parse(JSON.stringify(state.nulls)),
    ikChains: JSON.parse(JSON.stringify(state.ikChains)),
  });
  if (state.undo.length > 40) state.undo.shift();
  state.redo = [];
}
function restore(snap) {
  state.layers = snap.layers; state.active = snap.active;
  state.pins = snap.pins; state.nulls = snap.nulls;
  state.ikChains = snap.ikChains;
  renderLayers(); renderRig(); draw();
}
$("undoBtn").onclick = () => {
  if (!state.undo.length) return status("Nothing to undo.");
  const cur = {layers: state.layers, active: state.active,
    pins: state.pins, nulls: state.nulls, ikChains: state.ikChains};
  state.redo.push(cur); restore(state.undo.pop());
};
$("redoBtn").onclick = () => {
  if (!state.redo.length) return status("Nothing to redo.");
  state.undo.push({layers: state.layers, active: state.active,
    pins: state.pins, nulls: state.nulls, ikChains: state.ikChains});
  restore(state.redo.pop());
};

/* ---------------- layers panel ---------------- */
function renderLayers() {
  const box = $("layers"); box.innerHTML = "";
  $("layerCount").textContent = state.layers.length
    ? "(" + state.layers.length + ")" : "";
  // top layer first in the panel, like Photoshop
  [...state.layers].reverse().forEach((l, ri) => {
    const i = state.layers.length - 1 - ri;
    const row = document.createElement("div");
    row.className = "lrow" + (i === state.active ? " sel" : "");
    const eye = document.createElement("button");
    eye.textContent = l.visible ? "👁" : "—";
    eye.title = "Toggle visibility";
    eye.onclick = e => { e.stopPropagation(); l.visible = !l.visible;
      renderLayers(); draw(); };
    const img = document.createElement("img");
    img.src = l.canvas.toDataURL();
    const nm = document.createElement("div"); nm.className = "nm";
    nm.textContent = l.name; nm.title = "Double-click to rename";
    nm.ondblclick = e => { e.stopPropagation();
      const v = prompt("Layer name", l.name);
      if (v) { snapshot(); l.name = v; l.hair = /hair/i.test(v);
        renderLayers(); } };
    const kind = document.createElement("div"); kind.className = "kind";
    kind.textContent = l.kind || "";
    const up = document.createElement("button"); up.textContent = "↑";
    up.title = "Move up";
    up.onclick = e => { e.stopPropagation(); moveLayer(i, 1); };
    const dn = document.createElement("button"); dn.textContent = "↓";
    dn.title = "Move down";
    dn.onclick = e => { e.stopPropagation(); moveLayer(i, -1); };
    row.append(eye, img, nm, kind, up, dn);
    row.onclick = () => { state.active = i;
      $("layerOpacity").value = Math.round(l.opacity / 255 * 100);
      renderLayers(); };
    box.appendChild(row);
  });
}
function moveLayer(i, dir) {
  const j = i + dir;
  if (j < 0 || j >= state.layers.length) return;
  snapshot();
  [state.layers[i], state.layers[j]] = [state.layers[j], state.layers[i]];
  state.active = j; renderLayers(); draw();
}
$("addLayer").onclick = () => { if (!state.W) return;
  snapshot(); addLayer("Layer " + (state.layers.length + 1));
  renderLayers(); draw(); };
$("dupLayer").onclick = () => { const l = activeLayer(); if (!l) return;
  snapshot(); const c = addLayer(l.name + " copy", l.canvas,
    {opacity: l.opacity, visible: l.visible, pivot: l.pivot,
     parent: l.parent, kind: l.kind});
  renderLayers(); draw(); };
$("delLayer").onclick = () => { if (state.active < 0) return;
  snapshot(); state.layers.splice(state.active, 1);
  state.active = Math.min(state.active, state.layers.length - 1);
  renderLayers(); draw(); };
$("mergeDown").onclick = () => {
  if (state.active <= 0) return status("No layer below to merge into.");
  snapshot();
  const top = state.layers[state.active], below = state.layers[state.active - 1];
  const ctx = below.canvas.getContext("2d");
  ctx.globalAlpha = top.opacity / 255; ctx.drawImage(top.canvas, 0, 0);
  ctx.globalAlpha = 1;
  state.layers.splice(state.active, 1); state.active -= 1;
  renderLayers(); draw();
};
$("layerOpacity").oninput = e => { const l = activeLayer(); if (!l) return;
  l.opacity = Math.round(e.target.value / 100 * 255); draw(); };

/* ---------------- tools ---------------- */
document.querySelectorAll("#tools [data-tool]").forEach(b => {
  b.onclick = () => setTool(b.dataset.tool);
});
function setTool(t) {
  state.tool = t;
  document.querySelectorAll("#tools [data-tool]").forEach(b =>
    b.classList.toggle("on", b.dataset.tool === t));
  overlay.style.cursor = t === "pan" ? "grab" : "crosshair";
}
const KEYS = {v: "move", b: "brush", e: "eraser", s: "clone",
              i: "eyedropper", g: "fill", m: "select", l: "lasso", h: "pan"};
document.addEventListener("keydown", e => {
  if (/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") $("undoBtn").click();
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") $("redoBtn").click();
  else if (KEYS[e.key.toLowerCase()]) setTool(KEYS[e.key.toLowerCase()]);
  else if (e.key === "Escape") { state.selection = null; draw(); }
});
function canvasPos(e) {
  const r = overlay.getBoundingClientRect();
  return {x: (e.clientX - r.left) / state.zoom,
          y: (e.clientY - r.top) / state.zoom};
}
function hexRgb(hex) {
  return [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16),
          parseInt(hex.slice(5, 7), 16)];
}
function applySelectionClip(ctx) {
  if (!state.selection) return;
  ctx.save();
  ctx.globalCompositeOperation = "destination-in";
  // clip by drawing selection into a temp and using it as alpha mask:
  // simpler: caller strokes on temp canvas then masks (see strokeTo)
  ctx.restore();
}
function strokeSegment(layer, from, to, erase) {
  // paint on a temp, mask by selection, composite onto the layer
  const tmp = makeCanvas(state.W, state.H);
  const t = tmp.getContext("2d");
  t.lineCap = t.lineJoin = "round";
  t.lineWidth = +$("brushSize").value;
  t.strokeStyle = $("fgColor").value;
  t.globalAlpha = +$("brushOpacity").value / 100;
  t.beginPath(); t.moveTo(from.x, from.y); t.lineTo(to.x, to.y); t.stroke();
  if (state.selection) {
    t.globalCompositeOperation = "destination-in";
    t.globalAlpha = 1; t.drawImage(state.selection, 0, 0);
  }
  const ctx = layer.canvas.getContext("2d");
  ctx.save();
  if (erase) ctx.globalCompositeOperation = "destination-out";
  ctx.drawImage(tmp, 0, 0);
  ctx.restore();
}
function cloneSegment(layer, from, to) {
  if (!state.cloneOff) return status(
    "Alt-click to set the clone source first.", true);
  const size = +$("brushSize").value;
  const tmp = makeCanvas(state.W, state.H);
  const t = tmp.getContext("2d");
  const dx = to.x - from.x, dy = to.y - from.y;
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 2));
  for (let s = 0; s <= steps; s++) {
    const x = from.x + dx * s / steps, y = from.y + dy * s / steps;
    t.save();
    t.beginPath(); t.arc(x, y, size / 2, 0, Math.PI * 2); t.clip();
    t.globalAlpha = +$("brushOpacity").value / 100;
    t.drawImage(layer.canvas, state.cloneOff.x, state.cloneOff.y);
    t.restore();
  }
  if (state.selection) {
    t.globalCompositeOperation = "destination-in";
    t.drawImage(state.selection, 0, 0);
  }
  layer.canvas.getContext("2d").drawImage(tmp, 0, 0);
}
function floodFill(layer, start) {
  const ctx = layer.canvas.getContext("2d");
  const img = ctx.getImageData(0, 0, state.W, state.H);
  const d = img.data, W = state.W, H = state.H;
  const sx = Math.floor(start.x), sy = Math.floor(start.y);
  if (sx < 0 || sy < 0 || sx >= W || sy >= H) return;
  const si = (sy * W + sx) * 4;
  const target = [d[si], d[si + 1], d[si + 2], d[si + 3]];
  const [fr, fg, fb] = hexRgb($("fgColor").value);
  const tol = +$("fillTol").value;
  const sel = state.selection
    ? state.selection.getContext("2d").getImageData(0, 0, W, H).data : null;
  const match = i => Math.abs(d[i] - target[0]) <= tol &&
    Math.abs(d[i + 1] - target[1]) <= tol &&
    Math.abs(d[i + 2] - target[2]) <= tol &&
    Math.abs(d[i + 3] - target[3]) <= tol &&
    (!sel || sel[i + 3] > 0);
  const stack = [[sx, sy]], seen = new Uint8Array(W * H);
  while (stack.length) {
    const [x, y] = stack.pop();
    if (x < 0 || y < 0 || x >= W || y >= H || seen[y * W + x]) continue;
    const i = (y * W + x) * 4;
    if (!match(i)) continue;
    seen[y * W + x] = 1;
    d[i] = fr; d[i + 1] = fg; d[i + 2] = fb; d[i + 3] = 255;
    stack.push([x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]);
  }
  ctx.putImageData(img, 0, 0);
}
function pickColour(p) {
  // sample the composited view
  const d = vctx.getImageData(Math.floor(p.x), Math.floor(p.y), 1, 1).data;
  const hex = "#" + [d[0], d[1], d[2]]
    .map(v => v.toString(16).padStart(2, "0")).join("");
  $("fgColor").value = hex;
  status("Picked " + hex + " (alpha " + d[3] + ").");
}

let drag = null;
overlay.addEventListener("pointerdown", e => {
  if (!state.W) return;
  overlay.setPointerCapture(e.pointerId);
  const p = canvasPos(e);
  if (state.live && state.live.on && livePointerDown(e, p)) return;
  // rig placement / dragging wins over tools
  if (state.placing) {
    snapshot();
    const n = state.placing === "pin" ? state.pins.length + 1
                                      : state.nulls.length + 1;
    const item = {name: (state.placing === "pin" ? "pin_" : "null_") + n,
                  x: Math.round(p.x), y: Math.round(p.y),
                  layer: state.placing === "pin" && activeLayer()
                    ? activeLayer().name : null,
                  parent: null};
    (state.placing === "pin" ? state.pins : state.nulls).push(item);
    status(item.name + " placed at " + item.x + "," + item.y + ".");
    state.placing = null; renderRig(); draw(); return;
  }
  const hit = [...state.pins, ...state.nulls].find(it =>
    Math.hypot(it.x - p.x, it.y - p.y) < 12 / state.zoom + 6);
  if (hit && $("showRig").checked) {
    snapshot(); drag = {kind: "rig", item: hit}; return;
  }
  const layer = activeLayer();
  if (state.tool === "pan" || e.button === 1) {
    drag = {kind: "pan", sx: e.clientX, sy: e.clientY,
            px: state.panX, py: state.panY}; return;
  }
  if (state.tool === "eyedropper") return pickColour(p);
  if (!layer) return status("Add or select a layer first.", true);
  if (state.tool === "clone" && e.altKey) {
    state.cloneSrc = p;
    state.cloneOff = null; // set on first stroke start
    state.clonePending = p;
    return status("Clone source set — now paint where it should copy to.");
  }
  snapshot();
  if (state.tool === "fill") { floodFill(layer, p); renderLayers(); draw(); return; }
  if (state.tool === "move") {
    drag = {kind: "move", layer, start: p,
            orig: (() => { const c = makeCanvas(state.W, state.H);
              c.getContext("2d").drawImage(layer.canvas, 0, 0); return c; })()};
    return;
  }
  if (state.tool === "select" || state.tool === "lasso") {
    drag = {kind: state.tool, start: p, pts: [p]}; return;
  }
  if (state.tool === "clone" && state.clonePending) {
    state.cloneOff = {x: state.clonePending.x - p.x,
                      y: state.clonePending.y - p.y};
    state.clonePending = null;
  }
  drag = {kind: "stroke", last: p};
  if (state.tool === "clone") cloneSegment(layer, p, p);
  else strokeSegment(layer, p, p, state.tool === "eraser");
  draw();
});
overlay.addEventListener("pointermove", e => {
  if (!drag) return;
  const p = canvasPos(e), layer = activeLayer();
  if (drag.kind === "pan") {
    state.panX = drag.px + e.clientX - drag.sx;
    state.panY = drag.py + e.clientY - drag.sy;
    applyTransform();
  } else if (drag.kind === "rig") {
    drag.item.x = Math.round(p.x); drag.item.y = Math.round(p.y); draw();
  } else if (drag.kind === "move" && layer) {
    const ctx = layer.canvas.getContext("2d");
    ctx.clearRect(0, 0, state.W, state.H);
    ctx.drawImage(drag.orig, p.x - drag.start.x, p.y - drag.start.y);
    draw();
  } else if (drag.kind === "stroke" && layer) {
    if (state.tool === "clone") cloneSegment(layer, drag.last, p);
    else strokeSegment(layer, drag.last, p, state.tool === "eraser");
    drag.last = p; draw();
  } else if (drag.kind === "select" || drag.kind === "lasso") {
    drag.pts.push(p);
    drawOverlay();
    octx.save(); octx.strokeStyle = "#2ea6ff"; octx.setLineDash([5, 4]);
    octx.beginPath();
    if (drag.kind === "select") {
      octx.rect(drag.start.x, drag.start.y,
                p.x - drag.start.x, p.y - drag.start.y);
    } else {
      octx.moveTo(drag.pts[0].x, drag.pts[0].y);
      drag.pts.forEach(q => octx.lineTo(q.x, q.y));
    }
    octx.stroke(); octx.restore();
  }
});
overlay.addEventListener("pointerup", e => {
  if (!drag) return;
  const p = canvasPos(e);
  if (drag.kind === "select" || drag.kind === "lasso") {
    const sel = makeCanvas(state.W, state.H);
    const s = sel.getContext("2d"); s.fillStyle = "#fff";
    s.beginPath();
    if (drag.kind === "select") {
      s.rect(drag.start.x, drag.start.y,
             p.x - drag.start.x, p.y - drag.start.y);
    } else {
      s.moveTo(drag.pts[0].x, drag.pts[0].y);
      drag.pts.forEach(q => s.lineTo(q.x, q.y));
      s.closePath();
    }
    s.fill(); state.selection = sel;
    status("Selection set — brush/fill/autocomplete stay inside it. " +
           "Esc clears.");
  }
  if (drag.kind === "stroke" || drag.kind === "move") renderLayers();
  if (drag.kind === "rig") renderRig();
  drag = null; draw();
});
$("stage").addEventListener("wheel", e => {
  if (!state.W) return;
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.12 : 1 / 1.12;
  state.zoom = Math.max(0.03, Math.min(8, state.zoom * f));
  applyTransform();
}, {passive: false});
$("zoomIn").onclick = () => { state.zoom *= 1.25; applyTransform(); };
$("zoomOut").onclick = () => { state.zoom /= 1.25; applyTransform(); };
$("zoomFit").onclick = fitZoom;
$("showRig").onchange = draw;

/* ---------------- open / import ---------------- */
function loadImage(src) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => res(img); img.onerror = rej; img.src = src;
  });
}
async function openImageDataUrl(dataUrl, name) {
  const img = await loadImage(dataUrl);
  newDocument(img.naturalWidth, img.naturalHeight);
  state.sourceDataUrl = dataUrl;
  addLayer(name || "Source", img);
  renderLayers(); draw();
  status("Opened " + state.W + "×" + state.H +
         ". Find Characters, or run the pipeline directly.");
}
$("openImage").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const reader = new FileReader();
  reader.onload = () => openImageDataUrl(reader.result, f.name);
  reader.readAsDataURL(f);
};
$("openPsd").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  status("Importing PSD layers…");
  try {
    const buf = new Uint8Array(await f.arrayBuffer());
    let bin = ""; buf.forEach(b => bin += String.fromCharCode(b));
    const doc = await api("/api/psd/import", {psd: btoa(bin)});
    newDocument(doc.canvas.width, doc.canvas.height);
    for (const rec of doc.layers) {
      addLayer(rec.name, await loadImage(rec.png),
        {offset: rec.offset, opacity: rec.opacity, visible: rec.visible});
    }
    state.sourceDataUrl = view.toDataURL();
    renderLayers(); draw();
    status("PSD imported: " + doc.layers.length + " layer(s).");
  } catch (err) { status("PSD import failed: " + err.message, true); }
};
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("drop", e => {
  e.preventDefault();
  const f = e.dataTransfer.files[0]; if (!f) return;
  if (/\.psd$/i.test(f.name)) {
    $("openPsd").files = e.dataTransfer.files;
    $("openPsd").dispatchEvent(new Event("change"));
  } else {
    const reader = new FileReader();
    reader.onload = () => openImageDataUrl(reader.result, f.name);
    reader.readAsDataURL(f);
  }
});

/* ---------------- pipeline ---------------- */
document.querySelectorAll("#viewSeg button").forEach(b => {
  b.onclick = () => {
    state.view = b.dataset.view;
    document.querySelectorAll("#viewSeg button").forEach(x =>
      x.classList.toggle("on", x === b));
  };
});
function currentSourceDataUrl() {
  // pipeline runs on the picked character / opened image; if the user
  // edited layers since, composite is the honest current source.
  return state.sourceDataUrl || (state.W ? view.toDataURL() : "");
}
$("findBtn").onclick = async () => {
  const src = currentSourceDataUrl();
  if (!src) return status("Open an image or manga panel first.", true);
  busy($("findBtn"), true, "Finding characters…");
  try {
    const doc = await api("/api/find", {image: src});
    const box = $("candidates"); box.innerHTML = "";
    if (!doc.candidates.length) status("No characters found.", true);
    doc.candidates.forEach(cand => {
      const cell = document.createElement("div");
      cell.className = "cand";
      cell.innerHTML = "<img alt=''><div>#" + cand.index + "</div>";
      cell.querySelector("img").src = cand.thumb || cand.cutout;
      cell.title = "Character " + cand.index + " — click to select";
      cell.onclick = async () => {
        document.querySelectorAll(".cand").forEach(c =>
          c.classList.remove("sel"));
        cell.classList.add("sel");
        await openImageDataUrl(cand.cutout, "Character " + cand.index);
        status("Character " + cand.index + " selected. Choose view, " +
               "then Cut + Clean + Redraw + Auto-Rig.");
      };
      box.appendChild(cell);
    });
    if (doc.candidates.length)
      status(doc.candidates.length + " character(s) found — click one.");
  } catch (err) { status("Finder failed: " + err.message, true); }
  busy($("findBtn"), false);
};
$("pipelineBtn").onclick = async () => {
  const src = currentSourceDataUrl();
  if (!src) return status("Open an image first.", true);
  busy($("pipelineBtn"), true, "Cutting · cleaning · redrawing · rigging…");
  status("Running the local pipeline (about 1–2 min on CPU)…");
  try {
    const doc = await api("/api/pipeline", {
      image: src, view: state.view,
      weapon: $("removeWeapon").checked ? "remove" : "keep",
      colorize: $("colorize").checked,
    });
    snapshot();
    newDocument(doc.canvas.width, doc.canvas.height);
    state.sourceDataUrl = src;
    for (const rec of doc.layers) {
      addLayer(rec.name, await loadImage(rec.png),
        {opacity: rec.opacity, visible: rec.visible, pivot: rec.pivot,
         parent: rec.parent, kind: rec.kind});
    }
    seedRigFromPipeline(doc.rig);
    renderLayers(); renderRig(); draw();
    status(doc.layers.length + " layers cut/cleaned/redrawn (" +
           state.view + " view). Edit pieces, place pins/nulls, " +
           "then Send to After Effects. Strict QA may still flag " +
           "pieces — check each layer.");
  } catch (err) { status("Pipeline failed: " + err.message, true); }
  busy($("pipelineBtn"), false);
};
function seedRigFromPipeline(rig) {
  if (!rig) return;
  const bones = rig.bones || rig.nulls || [];
  for (const b of bones) {
    const pos = b.position || b.pos || b.pivot;
    if (b.name && pos) state.nulls.push(
      {name: b.name, x: Math.round(pos[0]), y: Math.round(pos[1]),
       parent: b.parent || null});
  }
  for (const ch of (rig.ik_chains || rig.ik || [])) {
    if (ch.root && ch.mid && ch.end) state.ikChains.push({
      name: ch.name || ("ik_" + (state.ikChains.length + 1)),
      root: ch.root, mid: ch.mid, end: ch.end,
      bend_direction: ch.bend_direction || ch.bend || 1,
      stiffness: ch.stiffness == null ? 50 : ch.stiffness,
      limits: ch.limits || [-150, 150]});
  }
  for (const p of (rig.pins || rig.guided_pins || [])) {
    const pos = p.position || p.pos;
    if (pos) state.pins.push({name: p.name || ("pin_" + (state.pins.length + 1)),
      x: Math.round(pos[0]), y: Math.round(pos[1]),
      layer: p.layer || null, parent: p.parent || null});
  }
}
$("autocompleteBtn").onclick = async () => {
  const layer = activeLayer();
  if (!layer) return status("Select a layer first.", true);
  busy($("autocompleteBtn"), true, "Redrawing…");
  try {
    snapshot();
    let mask;
    if (state.selection) mask = state.selection.toDataURL();
    else {
      // transparent holes as the mask
      const m = makeCanvas(state.W, state.H);
      const mctx = m.getContext("2d");
      const src = layer.canvas.getContext("2d")
        .getImageData(0, 0, state.W, state.H);
      const out = mctx.createImageData(state.W, state.H);
      for (let i = 0; i < src.data.length; i += 4) {
        if (src.data[i + 3] === 0) {
          out.data[i] = out.data[i + 1] = out.data[i + 2] = 255;
          out.data[i + 3] = 255;
        }
      }
      mctx.putImageData(out, 0, 0); mask = m.toDataURL();
    }
    const doc = await api("/api/autocomplete",
      {layer: layer.canvas.toDataURL(), mask});
    const img = await loadImage(doc.layer);
    const ctx = layer.canvas.getContext("2d");
    ctx.clearRect(0, 0, state.W, state.H); ctx.drawImage(img, 0, 0);
    renderLayers(); draw();
    status("AI autocomplete redrew " + doc.filled_px +
           " px (inpaint + palette-lock). Undo if it guessed wrong.");
  } catch (err) { status("Autocomplete failed: " + err.message, true); }
  busy($("autocompleteBtn"), false);
};
$("autofillBtn").onclick = () => {
  const layer = activeLayer();
  if (!layer) return status("Select a layer first.", true);
  if (!state.selection)
    return status("Select an area first (M/L), then Autofill.", true);
  snapshot();
  const ctx = layer.canvas.getContext("2d");
  const tmp = makeCanvas(state.W, state.H);
  const t = tmp.getContext("2d");
  t.fillStyle = $("fgColor").value; t.fillRect(0, 0, state.W, state.H);
  t.globalCompositeOperation = "destination-in";
  t.drawImage(state.selection, 0, 0);
  ctx.drawImage(tmp, 0, 0);
  renderLayers(); draw();
  status("Autofilled selection with " + $("fgColor").value + ".");
};

/* ---------------- rig editor ---------------- */
$("addPin").onclick = () => { state.placing = "pin";
  status("Click the canvas to place a puppet pin guide."); };
$("addNull").onclick = () => { state.placing = "null";
  status("Click the canvas to place a null."); };
function renderRig() {
  const box = $("rigList"); box.innerHTML = "";
  const row = (item, arr, icon) => {
    const div = document.createElement("div"); div.className = "rigrow";
    const nm = document.createElement("span"); nm.className = "nm";
    nm.textContent = icon + " " + item.name + " (" + item.x + "," + item.y + ")" +
      (item.layer ? " · " + item.layer : "");
    nm.title = "Double-click to rename";
    nm.ondblclick = () => { const v = prompt("Name", item.name);
      if (v) { snapshot(); item.name = v; renderRig(); draw(); } };
    const del = document.createElement("button"); del.textContent = "✕";
    del.onclick = () => { snapshot();
      arr.splice(arr.indexOf(item), 1); renderRig(); draw(); };
    div.append(nm, del); box.appendChild(div);
  };
  state.nulls.forEach(n => row(n, state.nulls, "▣"));
  state.pins.forEach(p => row(p, state.pins, "●"));
  state.ikChains.forEach(ch => {
    const div = document.createElement("div"); div.className = "rigrow";
    div.innerHTML = "<span class='nm'>IK " + ch.name + ": " + ch.root +
      " → " + ch.mid + " → " + ch.end + " · bend " +
      (ch.bend_direction > 0 ? "+" : "−") + " · stiff " + ch.stiffness +
      " · " + ch.limits[0] + "°…" + ch.limits[1] + "°</span>";
    const del = document.createElement("button"); del.textContent = "✕";
    del.onclick = () => { snapshot();
      state.ikChains.splice(state.ikChains.indexOf(ch), 1);
      renderRig(); draw(); };
    div.appendChild(del); box.appendChild(div);
  });
  for (const id of ["ikRoot", "ikMid", "ikEnd"]) {
    const sel = $(id), old = sel.value; sel.innerHTML = "";
    state.nulls.forEach(n => {
      const o = document.createElement("option");
      o.value = o.textContent = n.name; sel.appendChild(o);
    });
    if (old) sel.value = old;
  }
}
$("addIk").onclick = () => {
  const root = $("ikRoot").value, mid = $("ikMid").value,
        end = $("ikEnd").value;
  if (!root || !mid || !end || new Set([root, mid, end]).size < 3)
    return status("Place 3 nulls and pick distinct root/mid/end.", true);
  snapshot();
  state.ikChains.push({
    name: "ik_" + (state.ikChains.length + 1), root, mid, end,
    bend_direction: +$("ikBend").value,
    stiffness: +$("ikStiff").value,
    limits: [+$("ikMin").value, +$("ikMax").value]});
  renderRig(); draw();
  status("IK chain added — it exports as nulls + two-bone IK expressions.");
};
document.querySelectorAll("#windPresets button").forEach(b => {
  b.onclick = () => {
    const presets = {Still: [0, 0, 0], Soft: [20, 15, 10],
      Normal: [40, 25, 25], Windy: [70, 45, 50], Storm: [100, 70, 85]};
    const [str, gust, turb] = presets[b.dataset.preset];
    $("windStr").value = str; $("windGust").value = gust;
    if ($("windTurb")) $("windTurb").value = turb;
    state.wind = {direction: +$("windDir").value, strength: str,
      gust, turbulence: turb, seed: 1, preset: b.dataset.preset};
    status("Wind preset " + b.dataset.preset +
           " (direction stays yours). Exports to CTRL_MASTER.");
  };
});

/* ---------------- export ---------------- */
function exportPayload() {
  if (!state.layers.length) throw new Error("No layers to export.");
  state.wind.direction = +$("windDir").value;
  state.wind.strength = +$("windStr").value;
  state.wind.gust = +$("windGust").value;
  return {
    canvas: {width: state.W, height: state.H},
    layers: state.layers.map(l => ({
      name: l.name, png: l.canvas.toDataURL(), opacity: l.opacity,
      visible: l.visible, pivot: l.pivot, parent: l.parent, hair: l.hair})),
    project: {name: "ECharRig_Character", view: state.view,
      pins: state.pins, nulls: state.nulls, ik_chains: state.ikChains,
      hair_physics: {wind: state.wind, bake: state.hairBake || null}},
  };
}
$("exportPsd").onclick = async () => {
  try {
    busy($("exportPsd"), true, "Writing PSD…");
    const doc = await api("/api/export/psd", exportPayload());
    download("character.psd", b64ToBlob(doc.psd, "image/vnd.adobe.photoshop"));
    status("PSD exported (" + Math.round(doc.bytes / 1024) +
           " KB, layers/opacity/visibility preserved).");
  } catch (err) { status("PSD export failed: " + err.message, true); }
  busy($("exportPsd"), false);
};
$("exportPngs").onclick = async () => {
  try {
    busy($("exportPngs"), true, "Packing…");
    const doc = await api("/api/export/pngs", exportPayload());
    download("character_layers.zip", b64ToBlob(doc.zip, "application/zip"));
    status("PNG layers + rig.json exported.");
  } catch (err) { status("Export failed: " + err.message, true); }
  busy($("exportPngs"), false);
};
$("sendAE").onclick = async () => {
  try {
    busy($("sendAE"), true, "Building AE comp…");
    const doc = await api("/api/export/ae", exportPayload());
    download("SendToAfterEffects.zip",
             b64ToBlob(doc.zip, "application/zip"));
    status("AE bundle downloaded: unzip, then in After Effects " +
           "File > Scripts > Run Script File > SendToAE.jsx. Layers, " +
           "nulls, CTRL_MASTER hair physics/wind and IK build " +
           "automatically; puppet pins are guided (click each PIN_ " +
           "guide once).");
  } catch (err) { status("AE export failed: " + err.message, true); }
  busy($("sendAE"), false);
};

/* ---------------- boot ---------------- */
fetch("/api/health").then(r => r.json()).then(h => {
  $("versionBadge").textContent = "v" + h.version;
  status("Ready — backend " + (h.backend ? "found" : "MISSING") +
         ", Python " + h.python + ". Open an image to start.");
}).catch(() => status("Server health check failed.", true));
renderRig();

/* ---------------- live test: hair physics + auto rig ----------------
   Verlet strand per hair layer/lock: roots locked at the layer top,
   points integrate wind + character acceleration (mouse drag force /
   speed / direction), spring constraints give lag, overshoot, settle.
   Hair layers render as horizontal slices displaced by the strand
   curve (root rows unmoved, tips move most). IK end handles drag with
   two-bone solving for the mid joint. Bake records per-frame strand
   tip offsets + null positions and exports them in rig.json. */
state.live = {
  on: false, playing: true, raf: 0, lastT: 0, time: 0,
  offset: {x: 0, y: 0}, vel: {x: 0, y: 0}, accel: {x: 0, y: 0},
  dragging: null, strands: [], bake: null, fps: 0,
};
function hairLayers() {
  const hs = state.layers.filter(l => l.visible &&
    (l.hair || /hair/i.test(l.name)));
  return hs.length ? hs : state.layers.filter(l => l.visible).slice(-1);
}
function layerBBox(layer) {
  const ctx = layer.canvas.getContext("2d");
  const img = ctx.getImageData(0, 0, state.W, state.H).data;
  let x0 = state.W, y0 = state.H, x1 = -1, y1 = -1;
  for (let y = 0; y < state.H; y += 2) {
    for (let x = 0; x < state.W; x += 2) {
      if (img[(y * state.W + x) * 4 + 3] > 8) {
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
  }
  return x1 < 0 ? {x0: 0, y0: 0, x1: state.W, y1: state.H}
                : {x0, y0, x1, y1};
}
function buildStrands() {
  state.live.strands = hairLayers().map((layer, li) => {
    const bb = layerBBox(layer);
    const locks = 5, pts = 9, strands = [];
    for (let k = 0; k < locks; k++) {
      const fx = locks === 1 ? 0.5 : k / (locks - 1);
      const rootX = bb.x0 + (bb.x1 - bb.x0) * (0.15 + 0.7 * fx);
      const points = [];
      for (let i = 0; i < pts; i++) {
        const y = bb.y0 + (bb.y1 - bb.y0) * i / (pts - 1);
        points.push({x: rootX, y, px: rootX, py: y,
                     restX: rootX, restY: y});
      }
      strands.push({layer, bb, points, phase: li * 1.7 + k * 0.9});
    }
    return strands;
  }).flat();
}
function windForce(t, phase) {
  const dir = (+$("windDir").value || 0) * Math.PI / 180;
  const str = (+$("windStr").value || 0) / 100;
  const gust = (+$("windGust").value || 0) / 100;
  const turb = (+$("windTurb").value || 0) / 100;
  const seed = +$("windSeed").value || 1;
  const g = 1 + gust * Math.sin(t * 1.9 + seed + phase);
  const n = turb * Math.sin(t * 5.3 + seed * 3.1 + phase * 2.7) *
            Math.cos(t * 3.7 + phase);
  const mag = str * 900 * g;
  return {x: Math.cos(dir) * mag + n * 260,
          y: Math.sin(dir) * mag * 0.35 + n * 90};
}
function stepPhysics(dt) {
  const L = state.live;
  L.time += dt;
  const stiff = (+$("hairStiff").value || 45) / 100;   // 0.05..1
  const damp = 0.86 + stiff * 0.1;
  // character motion: free velocity decays; dragging sets accel in
  // livePointerMove. Hair feels -accel (inertia) like real follow-through.
  if (!L.dragging || L.dragging.kind !== "char") {
    L.offset.x += L.vel.x * dt; L.offset.y += L.vel.y * dt;
    L.vel.x *= Math.pow(0.12, dt); L.vel.y *= Math.pow(0.12, dt);
    // spring back toward rest so dash-stop trails then settles home
    L.accel.x = -L.offset.x * 14 - L.vel.x * 2.2;
    L.accel.y = -L.offset.y * 14 - L.vel.y * 2.2;
    L.vel.x += L.accel.x * dt; L.vel.y += L.accel.y * dt;
  }
  const idle = $("idleSway").checked ? 26 : 0;
  for (const s of L.strands) {
    const wind = windForce(L.time, s.phase);
    const segLen = (s.bb.y1 - s.bb.y0) / (s.points.length - 1);
    s.points.forEach((p, i) => {
      if (i === 0) { // root locked to character
        p.x = p.restX + L.offset.x; p.y = p.restY + L.offset.y;
        p.px = p.x; p.py = p.y; return;
      }
      const f = i / (s.points.length - 1);
      const sway = idle * Math.sin(L.time * 1.6 + s.phase + f * 2.2);
      const ax = wind.x * f + sway - L.accel.x * 26 * f;
      const ay = 300 * f + wind.y * f - L.accel.y * 26 * f;
      const nx = p.x + (p.x - p.px) * damp + ax * dt * dt;
      const ny = p.y + (p.y - p.py) * damp + ay * dt * dt;
      p.px = p.x; p.py = p.y; p.x = nx; p.y = ny;
    });
    // constraints: segment length + spring toward rest pose (stiffness)
    for (let iter = 0; iter < 3; iter++) {
      for (let i = 1; i < s.points.length; i++) {
        const a = s.points[i - 1], b = s.points[i];
        let dx = b.x - a.x, dy = b.y - a.y;
        const d = Math.hypot(dx, dy) || 1;
        const diff = (d - segLen) / d;
        b.x -= dx * diff; b.y -= dy * diff;
        const rx = b.restX + L.offset.x, ry = b.restY + L.offset.y;
        b.x += (rx - b.x) * stiff * 0.16;
        b.y += (ry - b.y) * stiff * 0.10;
      }
    }
  }
  if (L.bake) {
    L.bake.frames.push({
      t: +(L.time - L.bake.t0).toFixed(3),
      offset: {x: +L.offset.x.toFixed(2), y: +L.offset.y.toFixed(2)},
      strands: L.strands.map(s => s.points.map(p =>
        [+(p.x - L.offset.x).toFixed(1), +(p.y - L.offset.y).toFixed(1)])),
      nulls: state.nulls.map(n => ({name: n.name, x: n.x, y: n.y})),
    });
    if (L.time - L.bake.t0 >= 3) finishBake();
  }
}
function strandDisplacement(layer, y) {
  // average strand deflection at height y for this layer
  let dx = 0, dy = 0, n = 0;
  for (const s of state.live.strands) {
    if (s.layer !== layer) continue;
    const f = Math.max(0, Math.min(1,
      (y - s.bb.y0) / Math.max(1, s.bb.y1 - s.bb.y0)));
    const idx = f * (s.points.length - 1);
    const i0 = Math.floor(idx), i1 = Math.min(s.points.length - 1, i0 + 1);
    const t = idx - i0, a = s.points[i0], b = s.points[i1];
    dx += (a.x + (b.x - a.x) * t) - (a.restX + (b.restX - a.restX) * t)
          - state.live.offset.x;
    dy += (a.y + (b.y - a.y) * t) - (a.restY + (b.restY - a.restY) * t)
          - state.live.offset.y;
    n++;
  }
  return n ? {x: dx / n, y: dy / n} : {x: 0, y: 0};
}
function drawLive() {
  const L = state.live;
  vctx.clearRect(0, 0, state.W, state.H);
  const hair = new Set(hairLayers());
  for (const layer of state.layers) {
    if (!layer.visible) continue;
    vctx.globalAlpha = layer.opacity / 255;
    if (!hair.has(layer) || !L.strands.length) {
      vctx.drawImage(layer.canvas, L.offset.x, L.offset.y);
    } else {
      // slice-displace: root rows locked, tips follow the strand curve
      const slice = 6;
      for (let y = 0; y < state.H; y += slice) {
        const d = strandDisplacement(layer, y + slice / 2);
        vctx.drawImage(layer.canvas, 0, y, state.W, slice,
          L.offset.x + d.x, y + L.offset.y + d.y * 0.35,
          state.W, slice);
      }
    }
  }
  vctx.globalAlpha = 1;
  drawOverlay();
  // strand debug curves + IK skeleton on overlay
  octx.save();
  octx.strokeStyle = "rgba(53,217,154,.55)"; octx.lineWidth = 1.5;
  for (const s of L.strands) {
    octx.beginPath();
    s.points.forEach((p, i) => i ? octx.lineTo(p.x, p.y)
                                 : octx.moveTo(p.x, p.y));
    octx.stroke();
  }
  octx.restore();
  applyTransform();
}
function solveIK(chain, target) {
  const root = state.nulls.find(n => n.name === chain.root);
  const mid = state.nulls.find(n => n.name === chain.mid);
  const end = state.nulls.find(n => n.name === chain.end);
  if (!root || !mid || !end) return;
  const l1 = Math.hypot(mid.x - root.x, mid.y - root.y) || 1;
  const l2 = Math.hypot(end.x - mid.x, end.y - mid.y) || 1;
  let dx = target.x - root.x, dy = target.y - root.y;
  let d = Math.hypot(dx, dy) || 1;
  const maxD = (l1 + l2) * 0.999, minD = Math.abs(l1 - l2) * 1.001;
  d = Math.max(minD, Math.min(maxD, d));
  const ux = dx / (Math.hypot(dx, dy) || 1),
        uy = dy / (Math.hypot(dx, dy) || 1);
  end.x = Math.round(root.x + ux * d);
  end.y = Math.round(root.y + uy * d);
  const a = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  const bend = chain.bend_direction >= 0 ? 1 : -1;
  mid.x = Math.round(root.x + ux * a - uy * h * bend);
  mid.y = Math.round(root.y + uy * a + ux * h * bend);
}
function livePointerDown(e, p) {
  const L = state.live;
  // IK end handle first
  for (const ch of state.ikChains) {
    const end = state.nulls.find(n => n.name === ch.end);
    if (end && Math.hypot(end.x + L.offset.x - p.x,
                          end.y + L.offset.y - p.y) < 16 / state.zoom + 8) {
      L.dragging = {kind: "ik", chain: ch};
      status("IK handle " + ch.end + " — drag to pose " + ch.name + ".");
      return true;
    }
  }
  if ($("liveDragChar").checked) {
    L.dragging = {kind: "char", start: p,
      off0: {...L.offset}, last: p, lastT: performance.now(),
      vel: {x: 0, y: 0}};
    return true;
  }
  return false;
}
overlay.addEventListener("pointermove", e => {
  const L = state.live;
  if (!L.on || !L.dragging) return;
  const p = canvasPos(e), now = performance.now();
  if (L.dragging.kind === "char") {
    const dt = Math.max(1, now - L.dragging.lastT) / 1000;
    const vx = (p.x - L.dragging.last.x) / dt;
    const vy = (p.y - L.dragging.last.y) / dt;
    // mouse force: acceleration from velocity change drives hair inertia
    L.accel.x = (vx - L.dragging.vel.x) / dt;
    L.accel.y = (vy - L.dragging.vel.y) / dt;
    L.dragging.vel = {x: vx, y: vy};
    L.vel = {x: vx, y: vy};
    L.offset.x = L.dragging.off0.x + (p.x - L.dragging.start.x);
    L.offset.y = L.dragging.off0.y + (p.y - L.dragging.start.y);
    L.dragging.last = p; L.dragging.lastT = now;
  } else if (L.dragging.kind === "ik") {
    solveIK(L.dragging.chain,
            {x: p.x - L.offset.x, y: p.y - L.offset.y});
    renderRig();
  }
});
overlay.addEventListener("pointerup", () => {
  const L = state.live;
  if (L.on && L.dragging) {
    // release: keep mouse velocity -> overshoot + settle
    L.dragging = null;
  }
});
function liveLoop(t) {
  const L = state.live;
  if (!L.on) return;
  const dt = Math.min(0.033, Math.max(0.001, (t - L.lastT) / 1000 || 0.016));
  L.lastT = t; L.fps = Math.round(1 / dt);
  if (L.playing) {
    // fixed-substep verlet for stability at 60fps
    stepPhysics(dt / 2); stepPhysics(dt / 2);
  }
  drawLive();
  $("liveInfo").textContent =
    "Live: " + L.fps + " fps · " + L.strands.length +
    " hair strands · offset " + Math.round(L.offset.x) + "," +
    Math.round(L.offset.y) + " · wind " + $("windStr").value +
    " @ " + $("windDir").value + "°" +
    (L.bake ? " · baking…" : "");
  L.raf = requestAnimationFrame(liveLoop);
}
$("liveToggle").onclick = () => {
  const L = state.live;
  if (!state.W) return status("Open a character first.", true);
  L.on = !L.on;
  $("liveToggle").textContent = L.on ? "■ Stop live test" : "▶ Live test";
  $("livePlay").disabled = !L.on;
  if (L.on) {
    buildStrands();
    L.offset = {x: 0, y: 0}; L.vel = {x: 0, y: 0};
    L.accel = {x: 0, y: 0}; L.lastT = performance.now();
    status("Live test on: drag the character — hair sways with lag/" +
           "overshoot/settle. Drag IK end handles to pose limbs.");
    L.raf = requestAnimationFrame(liveLoop);
  } else {
    cancelAnimationFrame(L.raf);
    $("liveInfo").textContent = "Live test off.";
    draw();
  }
};
$("livePlay").onclick = () => {
  state.live.playing = !state.live.playing;
  $("livePlay").textContent = state.live.playing ? "Pause" : "Play";
};
$("headShake").onclick = () => {
  if (!state.live.on) $("liveToggle").click();
  state.live.vel.x += 520; state.live.accel.x += 2600;
  setTimeout(() => { state.live.vel.x -= 1040;
                     state.live.accel.x -= 5200; }, 130);
  setTimeout(() => { state.live.vel.x += 520; }, 260);
  status("Head shake — watch hair lag, overshoot, settle.");
};
$("dashStop").onclick = () => {
  if (!state.live.on) $("liveToggle").click();
  state.live.vel.x += 900; state.live.accel.x += 4200;
  status("Dash-stop: character dashes, hair trails behind, then settles.");
};
$("bakeBtn").onclick = () => {
  if (!state.live.on) $("liveToggle").click();
  state.live.bake = {t0: state.live.time, frames: []};
  status("Baking 3s of keyframes — drag/shake/wind now…");
};
function finishBake() {
  const bake = state.live.bake; state.live.bake = null;
  state.hairBake = {fps: 60, duration: 3,
    wind: {...state.wind, direction: +$("windDir").value,
           strength: +$("windStr").value, gust: +$("windGust").value,
           turbulence: +$("windTurb").value, seed: +$("windSeed").value},
    frames: bake.frames};
  download("hair_bake_keyframes.json", new Blob(
    [JSON.stringify(state.hairBake, null, 2)], {type: "application/json"}));
  status("Baked " + bake.frames.length +
         " keyframes — downloaded, and included in rig.json on export.");
}
// wind inputs feed live physics + export immediately
["windDir", "windStr", "windGust", "windTurb", "windSeed"].forEach(id => {
  $(id).addEventListener("input", () => {
    state.wind = {direction: +$("windDir").value,
      strength: +$("windStr").value, gust: +$("windGust").value,
      turbulence: +$("windTurb").value, seed: +$("windSeed").value,
      preset: state.wind.preset || "Custom"};
  });
});
