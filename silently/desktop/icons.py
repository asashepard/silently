"""Crisp programmatic brand icon rendering and pure-Python PNG / ICO / ICNS / HICON encoders.

Zero external runtime dependencies beyond NumPy + Python stdlib (`zlib`, `struct`, `ctypes`).
"""

from __future__ import annotations

import os
import struct
import sys
import zlib
from functools import lru_cache

import numpy as np

from silently import paths

# Brand tokens matching silently.sh / setup.html
BG_DARK = (11, 12, 14)        # #0b0c0e
BORDER_DARK = (35, 35, 40)    # #232328
MARK_LIGHT = (244, 244, 242)  # #f4f4f2

BADGE_COLORS: dict[str, tuple[int, int, int]] = {
    "listening": (45, 212, 191),  # #2dd4bf teal
    "holding": (37, 99, 235),     # #2563eb signal blue
    "reading": (37, 99, 235),     # #2563eb signal blue
    "mic": (245, 158, 11),        # #f59e0b amber
    "error": (248, 113, 113),     # #f87171 coral red
}

# Exact canonical Silently `[ ]` mark in a 328x328 viewBox from assets/wordmark-light.svg:
# M0 0H68V63H43V164H68V265H43V328H0Z M285 0H328V328H260V265H285V164H260V63H285Z
_MARK_VIEWBOX = 328.0
_MARK_RECTS: tuple[tuple[float, float, float, float], ...] = (
    # Left bracket
    (0.0, 0.0, 68.0, 63.0),
    (0.0, 63.0, 43.0, 164.0),
    (0.0, 164.0, 68.0, 265.0),
    (0.0, 265.0, 43.0, 328.0),
    # Right bracket
    (285.0, 0.0, 328.0, 63.0),
    (260.0, 63.0, 328.0, 164.0),
    (285.0, 164.0, 328.0, 265.0),
    (260.0, 265.0, 328.0, 328.0),
)

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICNS_CHUNKS: tuple[tuple[bytes, int], ...] = (
    (b"ic07", 128),
    (b"ic08", 256),
    (b"ic09", 512),
    (b"ic10", 1024),
)


def _assets_dir() -> str:
    return getattr(paths, "ASSETS_DIR", os.path.join(paths.ROOT, "assets"))


def _over_composite(
    dst_rgb: np.ndarray,
    dst_a: np.ndarray,
    src_rgb: tuple[int, int, int],
    src_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Straight-alpha Porter-Duff 'over' composite for float32 RGB arrays in [0, 255]."""
    src_vec = np.asarray(src_rgb, dtype=np.float32)[None, None, :]
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = (src_vec * src_a[..., None] + dst_rgb * (dst_a * (1.0 - src_a))[..., None]) / safe_a[..., None]
    out_rgb = np.where(out_a[..., None] > 1e-6, out_rgb, 0.0)
    return out_rgb, out_a


def render_icon_rgba(
    size: int,
    *,
    badge: str | None = None,
    rounded: bool = True,
    border: bool = True,
    margin_ratio: float | None = None,
) -> np.ndarray:
    """Render the Silently `[ ]` brand icon as a crisp `(size, size, 4)` uint8 RGBA array."""
    if size <= 0:
        raise ValueError(f"Icon size must be positive, got {size}")

    # Pixel coordinates: pixel i spans [i, i+1], center at i + 0.5
    coords = np.arange(size, dtype=np.float32)
    px0 = coords[None, :]
    py0 = coords[:, None]
    cx_grid = px0 + 0.5
    cy_grid = py0 + 0.5

    if margin_ratio is None:
        margin_ratio = 0.0 if size <= 24 else 0.04
    margin = size * float(margin_ratio)
    box_size = max(1.0, size - 2.0 * margin)
    center = size * 0.5

    if rounded:
        half = box_size * 0.5
        radius = box_size * 0.225
        dx = np.abs(cx_grid - center) - (half - radius)
        dy = np.abs(cy_grid - center) - (half - radius)
        dist = (
            np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
            + np.minimum(np.maximum(dx, dy), 0.0)
            - radius
        )
        bg_alpha = np.clip(0.5 - dist, 0.0, 1.0)
    else:
        dist = np.maximum(np.abs(cx_grid - center), np.abs(cy_grid - center)) - (box_size * 0.5)
        bg_alpha = np.ones((size, size), dtype=np.float32)

    bg_vec = np.asarray(BG_DARK, dtype=np.float32)[None, None, :]
    if border and size >= 24:
        bw = max(1.0, box_size * 0.015)
        inner_cov = np.clip(0.5 - (dist + bw), 0.0, 1.0)
        border_vec = np.asarray(BORDER_DARK, dtype=np.float32)[None, None, :]
        rgb = inner_cov[..., None] * bg_vec + (1.0 - inner_cov[..., None]) * border_vec
    else:
        rgb = np.broadcast_to(bg_vec, (size, size, 3)).copy()
    alpha = bg_alpha

    # Analytical subpixel area coverage for the 8 disjoint mark rectangles
    mark_ratio = 0.62 if size <= 24 else 0.57
    mark_px = box_size * mark_ratio
    scale = mark_px / _MARK_VIEWBOX
    ox = (size - mark_px) * 0.5
    oy = (size - mark_px) * 0.5

    mark_cov = np.zeros((size, size), dtype=np.float32)
    for rx0, ry0, rx1, ry1 in _MARK_RECTS:
        sx0 = ox + rx0 * scale
        sx1 = ox + rx1 * scale
        sy0 = oy + ry0 * scale
        sy1 = oy + ry1 * scale
        cov_x = np.clip(np.minimum(px0 + 1.0, sx1) - np.maximum(px0, sx0), 0.0, 1.0)
        cov_y = np.clip(np.minimum(py0 + 1.0, sy1) - np.maximum(py0, sy0), 0.0, 1.0)
        mark_cov += cov_x * cov_y
    mark_cov = np.clip(mark_cov, 0.0, 1.0) * bg_alpha

    mark_vec = np.asarray(MARK_LIGHT, dtype=np.float32)[None, None, :]
    rgb = mark_cov[..., None] * mark_vec + (1.0 - mark_cov[..., None]) * rgb

    # Optional status dot badge in bottom-right corner
    badge_rgb = BADGE_COLORS.get(badge) if badge else None
    if badge_rgb is not None:
        dot_r = max(1.8, size * 0.145)
        ring_r = dot_r + max(0.9, size * 0.045)
        bc = size - dot_r - max(0.6, size * 0.025)
        d_dot = np.hypot(cx_grid - bc, cy_grid - bc)
        ring_a = np.clip(0.5 - (d_dot - ring_r), 0.0, 1.0)
        dot_a = np.clip(0.5 - (d_dot - dot_r), 0.0, 1.0)
        rgb, alpha = _over_composite(rgb, alpha, BG_DARK, ring_a)
        rgb, alpha = _over_composite(rgb, alpha, badge_rgb, dot_a)

    out = np.empty((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return out


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png(rgba: np.ndarray) -> bytes:
    """Encode an `(H, W, 4)` uint8 RGBA NumPy array into a PNG byte buffer."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA array, got {arr.shape}")
    h, w, _ = arr.shape
    # Filter type 0 (None) at start of each scanline
    raw = np.zeros((h, w * 4 + 1), dtype=np.uint8)
    raw[:, 1:] = arr.reshape(h, w * 4)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def encode_ico(entries: list[tuple[int, bytes]]) -> bytes:
    """Encode a list of `(size, png_bytes)` pairs as a multi-resolution `.ico` file."""
    count = len(entries)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    dir_parts: list[bytes] = []
    payloads: list[bytes] = []
    for size, png_data in entries:
        dim = 0 if size >= 256 else int(size)
        dir_parts.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_data), offset))
        payloads.append(png_data)
        offset += len(png_data)
    return header + b"".join(dir_parts) + b"".join(payloads)


def encode_icns(chunks: list[tuple[bytes, bytes]]) -> bytes:
    """Encode a list of `(os_type_4bytes, png_bytes)` chunks as a macOS `.icns` file."""
    body_parts: list[bytes] = []
    for ostype, png_data in chunks:
        if len(ostype) != 4:
            raise ValueError(f"ICNS OSType must be 4 bytes, got {ostype!r}")
        body_parts.append(ostype + struct.pack(">I", 8 + len(png_data)) + png_data)
    body = b"".join(body_parts)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def generate_brand_assets(assets_dir: str | None = None) -> dict[str, str]:
    """Generate `silently.ico`, `silently.icns`, and `icon-512.png` in `assets_dir`."""
    out_dir = assets_dir or _assets_dir()
    os.makedirs(out_dir, exist_ok=True)

    ico_entries = [
        (sz, encode_png(render_icon_rgba(sz, rounded=True, border=(sz >= 24))))
        for sz in ICO_SIZES
    ]
    ico_path = os.path.join(out_dir, "silently.ico")
    with open(ico_path, "wb") as f:
        f.write(encode_ico(ico_entries))

    icns_entries = [
        (tag, encode_png(render_icon_rgba(sz, rounded=True, border=True, margin_ratio=0.097)))
        for tag, sz in ICNS_CHUNKS
    ]
    icns_path = os.path.join(out_dir, "silently.icns")
    with open(icns_path, "wb") as f:
        f.write(encode_icns(icns_entries))

    png512_path = os.path.join(out_dir, "icon-512.png")
    with open(png512_path, "wb") as f:
        f.write(encode_png(render_icon_rgba(512, rounded=True, border=True, margin_ratio=0.04)))

    return {"ico": ico_path, "icns": icns_path, "png": png512_path}


def ensure_ico_path() -> str:
    """Return path to `silently.ico`, generating it into DATA_DIR or ASSETS_DIR if missing."""
    candidate = os.path.join(_assets_dir(), "silently.ico")
    if os.path.isfile(candidate):
        return candidate
    cache_dir = os.path.join(paths.DATA_DIR, "assets")
    cached = os.path.join(cache_dir, "silently.ico")
    if not os.path.isfile(cached):
        generate_brand_assets(cache_dir)
    return cached


@lru_cache(maxsize=32)
def render_tray_png_bytes(size: int = 64, badge: str | None = None) -> bytes:
    """Cached PNG bytes for a tray/menu-bar icon."""
    return encode_png(render_icon_rgba(size, badge=badge, rounded=True, border=(size >= 24)))


def load_pil_icon(size: int = 64, badge: str | None = None):
    """Return a `PIL.Image.Image` for `pystray` when Pillow is installed, else None."""
    try:
        from PIL import Image
    except ImportError:
        return None
    rgba = render_icon_rgba(size, badge=badge, rounded=True, border=(size >= 24))
    return Image.fromarray(rgba, mode="RGBA")


def create_win32_hicon(rgba: np.ndarray) -> int:
    """Create a 32-bit alpha-blended Win32 `HICON` from an `(H, W, 4)` RGBA array."""
    if sys.platform != "win32":
        raise RuntimeError("create_win32_hicon is only available on Windows")

    import ctypes
    from ctypes import wintypes

    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    bgra = np.ascontiguousarray(arr[..., [2, 1, 0, 3]])
    raw_bytes = bgra.tobytes()

    class BITMAPV5HEADER(ctypes.Structure):
        _fields_ = [
            ("bV5Size", wintypes.DWORD),
            ("bV5Width", wintypes.LONG),
            ("bV5Height", wintypes.LONG),
            ("bV5Planes", wintypes.WORD),
            ("bV5BitCount", wintypes.WORD),
            ("bV5Compression", wintypes.DWORD),
            ("bV5SizeImage", wintypes.DWORD),
            ("bV5XPelsPerMeter", wintypes.LONG),
            ("bV5YPelsPerMeter", wintypes.LONG),
            ("bV5ClrUsed", wintypes.DWORD),
            ("bV5ClrImportant", wintypes.DWORD),
            ("bV5RedMask", wintypes.DWORD),
            ("bV5GreenMask", wintypes.DWORD),
            ("bV5BlueMask", wintypes.DWORD),
            ("bV5AlphaMask", wintypes.DWORD),
            ("bV5CSType", wintypes.DWORD),
            ("bV5Endpoints", ctypes.c_byte * 36),
            ("bV5GammaRed", wintypes.DWORD),
            ("bV5GammaGreen", wintypes.DWORD),
            ("bV5GammaBlue", wintypes.DWORD),
            ("bV5Intent", wintypes.DWORD),
            ("bV5ProfileData", wintypes.DWORD),
            ("bV5ProfileSize", wintypes.DWORD),
            ("bV5Reserved", wintypes.DWORD),
        ]

    class ICONINFO(ctypes.Structure):
        _fields_ = [
            ("fIcon", wintypes.BOOL),
            ("xHotspot", wintypes.DWORD),
            ("yHotspot", wintypes.DWORD),
            ("hbmMask", wintypes.HBITMAP),
            ("hbmColor", wintypes.HBITMAP),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
    user32.CreateIconIndirect.restype = wintypes.HICON
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.c_void_p,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.UINT, wintypes.UINT, ctypes.c_void_p]
    gdi32.CreateBitmap.restype = wintypes.HBITMAP
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL

    bvh = BITMAPV5HEADER()
    bvh.bV5Size = ctypes.sizeof(BITMAPV5HEADER)
    bvh.bV5Width = w
    bvh.bV5Height = -h  # Top-down DIB
    bvh.bV5Planes = 1
    bvh.bV5BitCount = 32
    bvh.bV5Compression = 3  # BI_BITFIELDS
    bvh.bV5RedMask = 0x00FF0000
    bvh.bV5GreenMask = 0x0000FF00
    bvh.bV5BlueMask = 0x000000FF
    bvh.bV5AlphaMask = 0xFF000000

    hdc = user32.GetDC(None)
    bits_ptr = ctypes.c_void_p()
    hbm_color = gdi32.CreateDIBSection(hdc, ctypes.byref(bvh), 0, ctypes.byref(bits_ptr), None, 0)
    user32.ReleaseDC(None, hdc)
    if not hbm_color or not bits_ptr.value:
        raise ctypes.WinError(ctypes.get_last_error())

    hbm_mask = None
    try:
        ctypes.memmove(bits_ptr.value, raw_bytes, len(raw_bytes))
        hbm_mask = gdi32.CreateBitmap(w, h, 1, 1, None)
        if not hbm_mask:
            raise ctypes.WinError(ctypes.get_last_error())
        ii = ICONINFO(fIcon=True, xHotspot=0, yHotspot=0, hbmMask=hbm_mask, hbmColor=hbm_color)
        hicon = user32.CreateIconIndirect(ctypes.byref(ii))
        if not hicon:
            raise ctypes.WinError(ctypes.get_last_error())
        return int(hicon)
    finally:
        if hbm_mask:
            gdi32.DeleteObject(hbm_mask)
        gdi32.DeleteObject(hbm_color)


def destroy_win32_hicon(hicon: int | None) -> None:
    """Release a Win32 `HICON` handle created by `create_win32_hicon`."""
    if sys.platform != "win32" or not hicon:
        return
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.DestroyIcon.argtypes = [wintypes.HICON]
    user32.DestroyIcon.restype = wintypes.BOOL
    user32.DestroyIcon(wintypes.HICON(hicon))


def get_tray_hicon(size: int = 32, badge: str | None = None) -> int:
    """Render and return a fresh Win32 `HICON` for the system tray."""
    rgba = render_icon_rgba(size, badge=badge, rounded=True, border=(size >= 24))
    return create_win32_hicon(rgba)


if __name__ == "__main__":
    out = generate_brand_assets()
    for kind, path in out.items():
        print(f"{kind}: {path} ({os.path.getsize(path):,} bytes)")
