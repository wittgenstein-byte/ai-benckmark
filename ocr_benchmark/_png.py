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
