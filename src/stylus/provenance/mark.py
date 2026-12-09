"""A block watermark that can survive the short, high-quality mp4 encode.

Least-significant-bit tricks disappear under libx264. These are solid 4x4
black or white cells holding 8 bytes: the ASCII magic ``STYL`` and the first
4 bytes of the output id. The cells sit just below the top banner, inset
from the red border.
"""

from __future__ import annotations

from PIL import Image

_MAGIC = b"STYL"
_CELL = 4
_ORIGIN = (16, 40)


def embed_mark(image: Image.Image, ident: str) -> Image.Image:
    payload = _MAGIC + bytes.fromhex(ident[:8])
    marked = image.convert("RGB").copy()
    pixels = marked.load()
    bits = _bits(payload)
    origin_x, origin_y = _ORIGIN
    for index, bit in enumerate(bits):
        x0 = origin_x + index * _CELL
        if x0 + _CELL > marked.width or origin_y + _CELL > marked.height:
            break
        color = (255, 255, 255) if bit else (0, 0, 0)
        for y in range(origin_y, origin_y + _CELL):
            for x in range(x0, x0 + _CELL):
                pixels[x, y] = color
    return marked


def read_mark(image: Image.Image) -> str | None:
    """Return the 8 hex characters of the id prefix, or None."""

    image = image.convert("RGB")
    pixels = image.load()
    origin_x, origin_y = _ORIGIN
    bits: list[int] = []
    for index in range(8 * 8):
        x = origin_x + index * _CELL + _CELL // 2
        y = origin_y + _CELL // 2
        if x >= image.width or y >= image.height:
            return None
        red, green, blue = pixels[x, y][:3]
        bits.append(1 if (red + green + blue) > 380 else 0)
    raw = _unbits(bits)
    if raw[:4] != _MAGIC:
        return None
    return raw[4:].hex()


def _bits(payload: bytes) -> list[int]:
    bits: list[int] = []
    for byte in payload:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def _unbits(bits: list[int]) -> bytes:
    out = bytearray()
    for start in range(0, len(bits), 8):
        value = 0
        for bit in bits[start : start + 8]:
            value = (value << 1) | bit
        out.append(value)
    return bytes(out)
