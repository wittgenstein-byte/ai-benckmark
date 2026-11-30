"""Minimal pure-Python PNG encoder fallback used when Pillow is not installed."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    chunk = chunk_type + data
    crc = zlib.crc32(chunk) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rows_rgb: list[bytes] | bytearray) -> bytes:
    """Encode raw 8-bit RGB scanlines into a valid PNG byte stream."""
    if width <= 0 or height <= 0:
        raise ValueError("PNG width and height must be positive")

    raw_scanlines = bytearray()
    if isinstance(rows_rgb, (bytes, bytearray)):
        stride = width * 3
        if len(rows_rgb) != height * stride:
            raise ValueError("RGB buffer length does not match width * height * 3")
        for y in range(height):
            raw_scanlines.append(0)  # filter type 0 (None)
            start = y * stride
            raw_scanlines.extend(rows_rgb[start : start + stride])
    else:
        if len(rows_rgb) != height:
            raise ValueError("Row count does not match height")
        for row in rows_rgb:
            if len(row) != width * 3:
                raise ValueError("Row byte length does not match width * 3")
            raw_scanlines.append(0)
            raw_scanlines.extend(row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_scanlines), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def write_solid_rgb_png(path: str | Path, width: int, height: int, rgb: tuple[int, int, int]) -> Path:
    """Write a solid-color RGB PNG image to disk using only Python stdlib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    row = bytes(rgb) * width
    out.write_bytes(encode_rgb_png(width, height, [row] * height))
    return out


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgb(path: str | Path) -> tuple[int, int, bytearray] | None:
    """Decode an 8-bit non-interlaced PNG (Gray/RGB/RGBA) to `(width, height, rgb_bytes)` in stdlib."""
    data = Path(path).read_bytes()
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR" and len(chunk_data) >= 13:
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk_data[:13])
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0 or bit_depth != 8 or interlace != 0 or not idat_parts:
        return None
    channels = {0: 1, 2: 3, 6: 4}.get(color_type)
    if channels is None:
        return None

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * channels
    if len(raw) < height * (1 + stride):
        return None

    recon = bytearray(height * stride)
    for y in range(height):
        f_type = raw[y * (1 + stride)]
        row_in = raw[y * (1 + stride) + 1 : y * (1 + stride) + 1 + stride]
        row_off = y * stride
        prev_off = (y - 1) * stride
        for i in range(stride):
            x = row_in[i]
            a = recon[row_off + i - channels] if i >= channels else 0
            b = recon[prev_off + i] if y > 0 else 0
            c = recon[prev_off + i - channels] if (y > 0 and i >= channels) else 0
            if f_type == 0:
                val = x
            elif f_type == 1:
                val = (x + a) & 0xFF
            elif f_type == 2:
                val = (x + b) & 0xFF
            elif f_type == 3:
                val = (x + ((a + b) >> 1)) & 0xFF
            elif f_type == 4:
                val = (x + _paeth(a, b, c)) & 0xFF
            else:
                return None
            recon[row_off + i] = val

    if channels == 3:
        return width, height, recon
    rgb = bytearray(width * height * 3)
    if channels == 1:
        for idx, lum in enumerate(recon):
            rgb[idx * 3 : idx * 3 + 3] = bytes((lum, lum, lum))
    else:  # RGBA
        for idx in range(width * height):
            rgb[idx * 3 : idx * 3 + 3] = recon[idx * 4 : idx * 4 + 3]
    return width, height, rgb
