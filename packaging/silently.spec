# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for Silently Desktop (Windows & macOS)."""

import os
import re
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

__version__ = "0.1.0"
_init_py = os.path.join(ROOT, "silently", "__init__.py")
if os.path.isfile(_init_py):
    with open(_init_py, encoding="utf-8", errors="replace") as _f:
        _m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', _f.read())
    if _m:
        __version__ = _m.group(1).strip()

datas = [
    (os.path.join(ROOT, "prompts", "*.txt"), "prompts"),
    (os.path.join(ROOT, "assets", "*"), "assets"),
    (os.path.join(ROOT, "silently", "demo", "static", "*.html"), "silently/demo/static"),
    (os.path.join(ROOT, "silently", "demo", "context.txt"), "silently/demo"),
    (os.path.join(ROOT, "silently", "recognizer", "models", "*.json"), "silently/recognizer/models"),
]
datas += collect_data_files("_sounddevice_data")
try:
    datas += collect_data_files("certifi")
except Exception:
    pass

hiddenimports = [
    "serial",
    "serial.tools",
    "serial.tools.list_ports",
    "websockets",
    "scipy.signal",
    "sounddevice",
    "_sounddevice",
    "cffi",
    "_cffi_backend",
    "pycparser",
    "webview",
    "pystray",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "silently",
    "silently.app",
    "silently.board",
    "silently.mic",
    "silently.detector",
    "silently.audio_out",
    "silently.adpcm",
    "silently.config",
    "silently.keys",
    "silently.paths",
    "silently.enroll",
    "silently.enroll.enroll",
    "silently.enroll.signal_core",
    "silently.enroll.signal_game",
    "silently.demo",
    "silently.demo.web",
    "silently.demo.session",
    "silently.demo.client",
    "silently.demo.typer",
    "silently.demo.typing_text",
    "silently.demo.memory",
    "silently.demo.runner",
    "silently.desktop.pill",
    "silently.recognizer",
    "silently.recognizer.recall",
    "silently.train",
    "silently.train.speaker_data",
    "silently.train.prep",
]
hiddenimports += collect_submodules("bleak")
hiddenimports += collect_submodules("websockets")
hiddenimports += collect_submodules("silently.desktop")
for _opt_pkg in ("pystray", "webview"):
    try:
        hiddenimports += collect_submodules(_opt_pkg)
    except Exception:
        pass
if sys.platform == "win32":
    try:
        hiddenimports += collect_submodules("winrt")
    except Exception:
        pass

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "modal",
    "anthropic",
    "jiwer",
    "matplotlib",
    "pandas",
    "pytest",
    "IPython",
    "jupyter",
]

_icon_candidate = os.path.join(
    ROOT,
    "assets",
    "silently.ico" if sys.platform == "win32" else "silently.icns",
)
_icon = _icon_candidate if os.path.exists(_icon_candidate) else None

a = Analysis(
    [os.path.join(ROOT, "silently", "desktop", "shell.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Silently",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Silently",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Silently.app",
        icon=_icon,
        bundle_identifier="sh.silently.desktop",
        version=__version__,
        info_plist={
            "CFBundleName": "Silently",
            "CFBundleDisplayName": "Silently",
            "CFBundleShortVersionString": __version__,
            "CFBundleVersion": __version__,
            "NSHighResolutionCapable": True,
            "NSBluetoothAlwaysUsageDescription": "Silently connects to your Silently neckband over Bluetooth LE.",
            "NSMicrophoneUsageDescription": "Silently streams audio from your Silently neckband.",
            "NSAppleEventsUsageDescription": "Silently uses System Events to type recognized speech into your active app.",
        },
    )
