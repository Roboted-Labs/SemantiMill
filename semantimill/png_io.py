"""Minimal 8-bit PNG reader and writer (standard library only).

Supports greyscale and RGB images with 8 bits per channel, which is all the
renderer and perception code exchange. Arrays may be nested lists or any
object with ``shape`` and ``tobytes()`` (such as a NumPy ``uint8`` array).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOUR_TYPES = {0: 1, 2: 3}


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def _raw_rows(image: Any) -> tuple[int, int, int, bytes]:
    shape = getattr(image, "shape", None)
    if shape is not None and hasattr(image, "tobytes"):
        if len(shape) == 2:
            height, width, channels = shape[0], shape[1], 1
        elif len(shape) == 3 and shape[2] in (1, 3):
            height, width, channels = shape
        else:
            raise ValueError("image must be H x W or H x W x 3")
        if str(getattr(image, "dtype", "uint8")) != "uint8":
            raise ValueError("image must have dtype uint8")
        data = image.tobytes()
        return int(width), int(height), int(channels), data
    rows = [list(row) for row in image]
    if not rows or not rows[0]:
        raise ValueError("image must be non-empty")
    width = len(rows[0])
    channels = 1 if isinstance(rows[0][0], int) else len(rows[0][0])
    if channels not in (1, 3):
        raise ValueError("pixels must be integers or RGB triples")
    data = bytearray()
    for row in rows:
        if len(row) != width:
            raise ValueError("image rows must all have the same length")
        for pixel in row:
            values = (pixel,) if channels == 1 else tuple(pixel)
            if len(values) != channels or any(not 0 <= int(v) <= 255 for v in values):
                raise ValueError("pixel values must be 0..255")
            data.extend(int(v) for v in values)
    return width, len(rows), channels, bytes(data)


def encode_png(image: Any, *, compression: int = 6) -> bytes:
    width, height, channels, data = _raw_rows(image)
    stride = width * channels
    if len(data) != stride * height:
        raise ValueError("image data does not match its shape")
    filtered = b"".join(b"\x00" + data[row * stride:(row + 1) * stride] for row in range(height))
    colour_type = 0 if channels == 1 else 2
    header = struct.pack(">IIBBBBB", width, height, 8, colour_type, 0, 0, 0)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(filtered, compression))
        + _chunk(b"IEND", b"")
    )


def write_png(path: Path | str, image: Any, *, compression: int = 6) -> None:
    Path(path).write_bytes(encode_png(image, compression=compression))


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def decode_png(payload: bytes) -> tuple[int, int, int, bytes]:
    """Return ``(width, height, channels, pixel_bytes)`` for an 8-bit grey or RGB PNG."""

    if not payload.startswith(_SIGNATURE):
        raise ValueError("not a PNG file")
    position = len(_SIGNATURE)
    header = None
    compressed = bytearray()
    while position < len(payload):
        (length,) = struct.unpack(">I", payload[position:position + 4])
        kind = payload[position + 4:position + 8]
        body = payload[position + 8:position + 8 + length]
        position += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            break
    if header is None:
        raise ValueError("PNG has no header")
    width, height, depth, colour_type, _, _, interlace = header
    if depth != 8 or colour_type not in _COLOUR_TYPES or interlace != 0:
        raise ValueError("only non-interlaced 8-bit greyscale or RGB PNGs are supported")
    channels = _COLOUR_TYPES[colour_type]
    stride = width * channels
    raw = zlib.decompress(bytes(compressed))
    if len(raw) != (stride + 1) * height:
        raise ValueError("PNG data length does not match its header")
    output = bytearray(stride * height)
    previous = bytearray(stride)
    for row in range(height):
        start = row * (stride + 1)
        kind = raw[start]
        line = bytearray(raw[start + 1:start + 1 + stride])
        if kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif kind == 2:
            for i in range(stride):
                line[i] = (line[i] + previous[i]) & 0xFF
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif kind == 4:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                upper_left = previous[i - channels] if i >= channels else 0
                line[i] = (line[i] + _paeth(left, previous[i], upper_left)) & 0xFF
        elif kind != 0:
            raise ValueError(f"unsupported PNG filter type {kind}")
        output[row * stride:(row + 1) * stride] = line
        previous = line
    return width, height, channels, bytes(output)


def read_png(path: Path | str) -> tuple[int, int, int, bytes]:
    return decode_png(Path(path).read_bytes())


def read_png_array(path: Path | str) -> Any:
    """Read a PNG into a NumPy ``uint8`` array (needs NumPy)."""

    import numpy as np

    width, height, channels, data = read_png(path)
    array = np.frombuffer(data, dtype=np.uint8)
    return array.reshape((height, width) if channels == 1 else (height, width, channels)).copy()
