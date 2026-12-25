"""Minimal PSD (Photoshop) import/export for E's Char Rig.

Dependency-free (numpy + Pillow only; psd-tools is NOT required) so
the base app can exchange layered files with Photoshop / Clip Studio
/ Krita without a native or pip-installed PSD library.

Supported subset, deliberately narrow and honest about it:

- write: PSD version 1, RGB, 8-bit, one RGBA plane set per layer,
  uncompressed (raw) channel data, ``norm`` blending, a merged
  composite image at the end of the file.  Layer names are stored
  both as the legacy Pascal string and as a Unicode ``luni`` block,
  so non-Latin names survive.
- read: PSD version 1, RGB, 8-bit, 3- or 4-channel layers (alpha
  optional), raw or PackBits RLE channel data.  Extra sections
  (colour-mode data, image resources, layer masks, blending ranges,
  additional-layer-info blocks, global mask, user-mask channels) are
  skipped by length, so files written by real Photoshop open as long
  as they stay inside the subset above.
- anything outside the subset -- PSB (version 2), 16/32-bit depth,
  CMYK / Lab / grayscale colour modes, ZIP-compressed channels --
  raises ``ValueError`` naming the unsupported feature instead of
  returning half-decoded pixels.

Layer order everywhere in this module is bottom-to-top (back to
front), matching the order layer records are stored in the file.
"""
import struct

import numpy as np
from PIL import Image

__all__ = ["write_psd", "read_psd"]

_SIGNATURE = b"8BPS"
_BLEND_SIGNATURE = b"8BIM"
_COLOR_MODE_RGB = 3
_COLOR_MODES = {0: "bitmap", 1: "grayscale", 2: "indexed",
                3: "RGB", 4: "CMYK", 7: "multichannel",
                8: "duotone", 9: "Lab"}
# Channel ids in a layer record: 0/1/2 = R/G/B, -1 = transparency
# (alpha), -2 = user layer mask, -3 = real user layer mask.
_CHANNEL_IDS = (0, 1, 2, -1)


# --------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------

def _canvas_size(canvas):
    """Normalise ``canvas`` to ``(width, height)`` ints.

    Accepts a ``(width, height)`` pair or a dict with ``width`` /
    ``height`` keys (the shape rig.json / aeexport projects use)."""
    if isinstance(canvas, dict):
        width, height = canvas.get("width"), canvas.get("height")
    else:
        try:
            width, height = canvas
        except (TypeError, ValueError):
            raise ValueError(
                "canvas must be a (width, height) pair or a dict "
                f"with width/height, got {canvas!r}") from None
    width, height = int(width), int(height)
    if not (1 <= width <= 30000 and 1 <= height <= 30000):
        raise ValueError(
            f"canvas size {width}x{height} outside PSD v1 range "
            "1..30000 per side")
    return width, height


def _as_rgba_array(rgba, name):
    """Normalise a layer image to a uint8 HxWx4 numpy array.

    Accepts a PIL Image (any mode; converted to RGBA) or an
    HxWx3 / HxWx4 numpy array.  Float arrays in 0..1 are scaled to
    0..255; other numeric arrays are clipped to 0..255."""
    if isinstance(rgba, Image.Image):
        return np.asarray(rgba.convert("RGBA"), dtype=np.uint8)
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"layer {name!r}: rgba must be a PIL Image or an "
            f"HxWx3/HxWx4 array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        if arr.size and arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=2)
    return np.ascontiguousarray(arr)


def _normalise_layer(layer, index):
    if not isinstance(layer, dict):
        raise ValueError(f"layer {index}: expected dict, got "
                         f"{type(layer).__name__}")
    name = str(layer.get("name") or f"Layer {index + 1}")
    if "rgba" not in layer:
        raise ValueError(f"layer {name!r}: missing 'rgba' image")
    arr = _as_rgba_array(layer["rgba"], name)
    offset = layer.get("offset") or (0, 0)
    try:
        ox, oy = int(offset[0]), int(offset[1])
    except (TypeError, IndexError, ValueError):
        raise ValueError(
            f"layer {name!r}: offset must be an (x, y) pair, "
            f"got {offset!r}") from None
    opacity = layer.get("opacity", 255)
    if isinstance(opacity, bool) or not isinstance(
            opacity, (int, float)):
        raise ValueError(
            f"layer {name!r}: opacity must be a number 0..255, "
            f"got {opacity!r}")
    opacity = int(round(opacity))
    if not 0 <= opacity <= 255:
        raise ValueError(
            f"layer {name!r}: opacity {opacity} outside 0..255")
    return {"name": name, "arr": arr, "offset": (ox, oy),
            "opacity": opacity,
            "visible": bool(layer.get("visible", True))}


def _composite(layers, width, height):
    """Merged RGBA composite: alpha-over, bottom-to-top, honouring
    per-layer opacity and visibility (hidden layers do not paint)."""
    acc = np.zeros((height, width, 4), dtype=np.float64)
    for layer in layers:
        if not layer["visible"] or layer["opacity"] == 0:
            continue
        arr = layer["arr"].astype(np.float64) / 255.0
        ox, oy = layer["offset"]
        lh, lw = arr.shape[:2]
        x0, y0 = max(ox, 0), max(oy, 0)
        x1, y1 = min(ox + lw, width), min(oy + lh, height)
        if x1 <= x0 or y1 <= y0:
            continue
        src = arr[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        a = src[:, :, 3:4] * (layer["opacity"] / 255.0)
        dst = acc[y0:y1, x0:x1]
        dst[:, :, :3] = src[:, :, :3] * a + dst[:, :, :3] * (
            dst[:, :, 3:4] * (1.0 - a))
        dst[:, :, 3:4] = a + dst[:, :, 3:4] * (1.0 - a)
    out = np.zeros((height, width, 4), dtype=np.uint8)
    alpha = acc[:, :, 3]
    nz = alpha > 0
    rgb = np.zeros((height, width, 3), dtype=np.float64)
    rgb[nz] = acc[:, :, :3][nz] / alpha[nz][:, None]
    out[:, :, :3] = np.clip(np.rint(rgb * 255.0), 0, 255)
    out[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255)
    return out


# --------------------------------------------------------------------
# writing
# --------------------------------------------------------------------

def _pascal_name(name):
    """Legacy layer name: Pascal string padded to a multiple of 4
    bytes total.  Non-Latin-1 characters degrade to '?' here; the
    exact name rides in the 'luni' block written alongside."""
    raw = name.encode("latin-1", "replace")[:255]
    field = bytes([len(raw)]) + raw
    field += b"\x00" * (-len(field) % 4)
    return field


def _luni_block(name):
    """Additional-layer-info block carrying the exact Unicode name."""
    utf16 = name.encode("utf-16-be")
    data = struct.pack(">I", len(name)) + utf16
    return (_BLEND_SIGNATURE + b"luni"
            + struct.pack(">I", len(data)) + data)


def _layer_record(layer):
    arr = layer["arr"]
    height, width = arr.shape[:2]
    ox, oy = layer["offset"]
    # Channel data: 2-byte compression field (0 = raw) + plane.
    channel_data = []
    for cid in _CHANNEL_IDS:
        plane = arr[:, :, cid if cid >= 0 else 3]
        channel_data.append(struct.pack(">H", 0)
                            + plane.tobytes())
    extra = (
        struct.pack(">I", 0)          # layer mask data: none
        + struct.pack(">I", 0)        # blending ranges: none
        + _pascal_name(layer["name"])
        + _luni_block(layer["name"]))
    # Flags: bit 1 set means HIDDEN (Adobe's "visible" bit is
    # inverted in the file); bit 3 = Photoshop 5.0+ marker.
    flags = 0x08 | (0x00 if layer["visible"] else 0x02)
    record = struct.pack(
        ">iiiiH", oy, ox, oy + height, ox + width,
        len(_CHANNEL_IDS))
    for cid, data in zip(_CHANNEL_IDS, channel_data):
        record += struct.pack(">hI", cid, len(data))
    record += _BLEND_SIGNATURE + b"norm"
    record += struct.pack(">BBBB", layer["opacity"], 0, flags, 0)
    record += struct.pack(">I", len(extra)) + extra
    return record, channel_data


def write_psd(path, layers, canvas):
    """Write ``layers`` to ``path`` as a PSD v1 RGB 8-bit file.

    ``layers`` is a list of dicts, bottom-to-top::

        {"name": str,
         "rgba": PIL Image | HxWx4 (or HxWx3) numpy array,
         "offset": (x, y),      # top-left on canvas, default (0, 0)
         "opacity": 0..255,     # default 255
         "visible": bool}       # default True

    ``canvas`` is ``(width, height)`` or ``{"width": w,
    "height": h}``.  Channel data is stored uncompressed; a merged
    composite of the visible layers is included as the file's image
    data section.  Returns ``str(path)``.
    """
    width, height = _canvas_size(canvas)
    norm = [_normalise_layer(layer, i)
            for i, layer in enumerate(layers)]
    if len(norm) > 32767:
        raise ValueError(f"too many layers for PSD v1: {len(norm)}")

    records, channel_blobs = [], []
    for layer in norm:
        record, data = _layer_record(layer)
        records.append(record)
        channel_blobs.extend(data)
    layer_info = struct.pack(">h", len(norm)) + b"".join(
        records) + b"".join(channel_blobs)
    if len(layer_info) % 2:
        layer_info += b"\x00"
    # Layer/mask section: layer info + empty global layer mask.
    layer_mask = (struct.pack(">I", len(layer_info)) + layer_info
                  + struct.pack(">I", 0))
    if len(layer_mask) % 2:
        layer_mask += b"\x00"

    merged = _composite(norm, width, height)
    image_data = struct.pack(">H", 0) + b"".join(
        merged[:, :, c].tobytes() for c in range(4))

    out = b"".join([
        _SIGNATURE,
        struct.pack(">H", 1),          # version 1 (not PSB)
        b"\x00" * 6,                   # reserved
        struct.pack(">HIIHH", 4, height, width, 8,
                    _COLOR_MODE_RGB),
        struct.pack(">I", 0),          # colour mode data: none
        struct.pack(">I", 0),          # image resources: none
        struct.pack(">I", len(layer_mask)), layer_mask,
        image_data,
    ])
    with open(path, "wb") as fh:
        fh.write(out)
    return str(path)


# --------------------------------------------------------------------
# reading
# --------------------------------------------------------------------

class _Reader:
    """Bounds-checked big-endian cursor over the file bytes."""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, count, what="data"):
        if count < 0 or self.pos + count > len(self.data):
            raise ValueError(
                f"truncated PSD: wanted {count} bytes of {what} "
                f"at offset {self.pos}, file is "
                f"{len(self.data)} bytes")
        chunk = self.data[self.pos:self.pos + count]
        self.pos += count
        return chunk

    def unpack(self, fmt, what="field"):
        return struct.unpack(
            fmt, self.take(struct.calcsize(fmt), what))

    def u8(self):
        return self.unpack(">B")[0]

    def u16(self):
        return self.unpack(">H")[0]

    def i16(self):
        return self.unpack(">h")[0]

    def u32(self):
        return self.unpack(">I")[0]

    def i32(self):
        return self.unpack(">i")[0]

    def skip(self, count, what="section"):
        self.take(count, what)


def _packbits_decode(data, expected):
    """Decode one PackBits row to exactly ``expected`` bytes."""
    out = bytearray()
    i = 0
    while len(out) < expected:
        if i >= len(data):
            raise ValueError(
                "truncated PackBits row: "
                f"{len(out)}/{expected} bytes decoded")
        header = data[i]
        i += 1
        if header < 128:               # copy next header+1 literals
            count = header + 1
            if i + count > len(data):
                raise ValueError("truncated PackBits literal run")
            out += data[i:i + count]
            i += count
        elif header > 128:             # repeat next byte 257-header
            if i >= len(data):
                raise ValueError("truncated PackBits repeat run")
            out += bytes([data[i]]) * (257 - header)
            i += 1
        # header == 128 is a no-op
    if len(out) != expected:
        raise ValueError(
            f"PackBits row decoded to {len(out)} bytes, "
            f"expected {expected}")
    return bytes(out)


def _decode_channel(blob, width, height, layer_name):
    """Decode one channel blob (compression field + data) to a
    uint8 (height, width) plane."""
    if width <= 0 or height <= 0:
        return np.zeros((max(height, 0), max(width, 0)),
                        dtype=np.uint8)
    if len(blob) < 2:
        raise ValueError(
            f"layer {layer_name!r}: channel data too short")
    compression = struct.unpack(">H", blob[:2])[0]
    body = blob[2:]
    if compression == 0:               # raw
        need = width * height
        if len(body) < need:
            raise ValueError(
                f"layer {layer_name!r}: raw channel has "
                f"{len(body)} bytes, expected {need}")
        plane = np.frombuffer(body[:need], dtype=np.uint8)
        return plane.reshape(height, width).copy()
    if compression == 1:               # PackBits RLE
        counts_len = 2 * height
        if len(body) < counts_len:
            raise ValueError(
                f"layer {layer_name!r}: RLE row-count table "
                "truncated")
        counts = struct.unpack(f">{height}H", body[:counts_len])
        rows, pos = [], counts_len
        for count in counts:
            rows.append(_packbits_decode(
                body[pos:pos + count], width))
            pos += count
        return np.frombuffer(b"".join(rows),
                             dtype=np.uint8).reshape(
                                 height, width).copy()
    raise ValueError(
        f"layer {layer_name!r}: unsupported channel compression "
        f"{compression} (only raw=0 and PackBits RLE=1 are "
        "supported; ZIP-compressed PSDs need re-saving without "
        "ZIP compression)")


def _read_extra_name(reader, extra_end, fallback):
    """Parse a layer record's extra data, returning the best name.

    Mask data, blending ranges and unknown additional-info blocks
    are skipped by length; a Unicode 'luni' name wins over the
    legacy Pascal name."""
    mask_len = reader.u32()
    reader.skip(mask_len, "layer mask data")
    ranges_len = reader.u32()
    reader.skip(ranges_len, "layer blending ranges")
    name_len = reader.u8()
    raw = reader.take(name_len, "layer name")
    # Pascal name field is padded to a multiple of 4 bytes total.
    reader.skip(-(1 + name_len) % 4, "layer name padding")
    name = raw.decode("latin-1") or fallback
    while reader.pos + 12 <= extra_end:
        signature = reader.take(4, "additional info signature")
        if signature not in (_BLEND_SIGNATURE, b"8B64"):
            break                      # unknown tail: stop cleanly
        key = reader.take(4, "additional info key")
        length = reader.u32()
        if reader.pos + length > extra_end:
            break                      # corrupt tail: keep name
        block = reader.take(length, "additional info block")
        if key == b"luni" and len(block) >= 4:
            count = struct.unpack(">I", block[:4])[0]
            try:
                unicode_name = block[4:4 + 2 * count].decode(
                    "utf-16-be")
            except UnicodeDecodeError:
                unicode_name = ""
            if unicode_name:
                name = unicode_name
        if length % 2 and reader.pos < extra_end:
            reader.skip(1, "additional info padding")
    # Whatever remains of the extra field is not needed.
    if reader.pos < extra_end:
        reader.skip(extra_end - reader.pos, "layer extra data")
    return name


def read_psd(path):
    """Read a PSD v1 RGB 8-bit file.

    Returns::

        {"width": int, "height": int,
         "layers": [{"name": str, "rgba": PIL Image (RGBA),
                     "offset": (x, y), "opacity": 0..255,
                     "visible": bool}, ...]}   # bottom-to-top

    Raw and PackBits RLE channel data are supported, with 3- or
    4-channel layers (a missing alpha channel reads as fully
    opaque).  PSB, non-8-bit depth, non-RGB colour modes and
    ZIP-compressed channels raise ``ValueError``.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    reader = _Reader(data)
    if reader.take(4, "signature") != _SIGNATURE:
        raise ValueError("not a PSD file: missing '8BPS' signature")
    version = reader.u16()
    if version == 2:
        raise ValueError(
            "unsupported PSD variant: PSB (version 2, large "
            "document) -- re-save as PSD v1")
    if version != 1:
        raise ValueError(f"unsupported PSD version {version}")
    reader.skip(6, "reserved header bytes")
    channels = reader.u16()
    height = reader.u32()
    width = reader.u32()
    depth = reader.u16()
    color_mode = reader.u16()
    if depth != 8:
        raise ValueError(
            f"unsupported PSD bit depth {depth}: only 8-bit "
            "channels are supported")
    if color_mode != _COLOR_MODE_RGB:
        mode = _COLOR_MODES.get(color_mode, f"mode {color_mode}")
        raise ValueError(
            f"unsupported PSD colour mode {mode}: only RGB is "
            "supported")
    if channels not in (3, 4):
        raise ValueError(
            f"unsupported PSD channel count {channels}: only "
            "3 (RGB) or 4 (RGBA) are supported")

    reader.skip(reader.u32(), "colour mode data")
    reader.skip(reader.u32(), "image resources")
    section_len = reader.u32()
    section_end = reader.pos + section_len
    if section_end > len(data):
        raise ValueError("truncated PSD: layer/mask section runs "
                         "past end of file")
    layers = []
    if section_len:
        layer_info_len = reader.u32()
        layer_info_end = min(reader.pos + layer_info_len,
                             section_end)
        count = abs(reader.i16()) if layer_info_len else 0
        records = []
        for index in range(count):
            top, left, bottom, right = reader.unpack(
                ">iiii", "layer rectangle")
            n_channels = reader.u16()
            channel_specs = []
            for _ in range(n_channels):
                cid = reader.i16()
                clen = reader.u32()
                channel_specs.append((cid, clen))
            signature = reader.take(4, "blend signature")
            if signature not in (_BLEND_SIGNATURE, b"8B64"):
                raise ValueError(
                    f"layer {index}: bad blend signature "
                    f"{signature!r}")
            reader.skip(4, "blend mode key")
            opacity = reader.u8()
            reader.skip(1, "clipping flag")
            flags = reader.u8()
            reader.skip(1, "layer record filler")
            extra_len = reader.u32()
            extra_end = reader.pos + extra_len
            if extra_end > len(data):
                raise ValueError(
                    f"layer {index}: extra data runs past end "
                    "of file")
            name = _read_extra_name(
                reader, extra_end, f"Layer {index + 1}")
            records.append({
                "name": name, "rect": (top, left, bottom, right),
                "channels": channel_specs, "opacity": opacity,
                # Bit 1 set means hidden (inverted in the file).
                "visible": not bool(flags & 0x02),
            })
        # Channel image data follows all records, layer by layer,
        # in the order each record lists its channels.  Mask
        # channels (-2/-3) are consumed and discarded.
        for record in records:
            top, left, bottom, right = record["rect"]
            lw, lh = right - left, bottom - top
            planes = {}
            for cid, clen in record["channels"]:
                blob = reader.take(clen, "channel image data")
                if cid in _CHANNEL_IDS:
                    planes[cid] = _decode_channel(
                        blob, lw, lh, record["name"])
            rgba = np.zeros((max(lh, 0), max(lw, 0), 4),
                            dtype=np.uint8)
            for cid in (0, 1, 2):
                if cid in planes:
                    rgba[:, :, cid] = planes[cid]
            rgba[:, :, 3] = planes.get(
                -1, np.full(rgba.shape[:2], 255, dtype=np.uint8))
            layers.append({
                "name": record["name"],
                "rgba": Image.fromarray(rgba, "RGBA"),
                "offset": (left, top),
                "opacity": record["opacity"],
                "visible": record["visible"],
            })
        # Global layer mask info and any additional sections after
        # the layer info are not needed; the merged composite that
        # follows the section is likewise ignored on read.
        _ = layer_info_end
    return {"width": int(width), "height": int(height),
            "layers": layers}
