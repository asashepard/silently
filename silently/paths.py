"""Central paths for Silently.

Tracked assets (prompts, static HTML, fitted model configs) live inside the repo
or inside the frozen app bundle. Personal recordings, live sessions, training
runs, logs, and memory notes live under data/ and memory/ (or OS user data dir
when running as a frozen desktop app) and can be overridden via SILENTLY_DATA_DIR.
"""

import os
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE_DIR)

IS_FROZEN = bool(getattr(sys, "frozen", False) or os.environ.get("SILENTLY_FROZEN") == "1")

if getattr(sys, "_MEIPASS", None):
    BUNDLE_DIR = sys._MEIPASS
elif IS_FROZEN:
    _exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    _parent_dir = os.path.dirname(_exe_dir)
    if os.path.exists(os.path.join(_exe_dir, "prompts")):
        BUNDLE_DIR = _exe_dir
    elif os.path.exists(os.path.join(_parent_dir, "prompts")):
        BUNDLE_DIR = _parent_dir
    else:
        BUNDLE_DIR = ROOT
else:
    BUNDLE_DIR = ROOT


def _pick_dir(*candidates: str) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[-1]


PROMPTS_DIR = _pick_dir(
    os.path.join(BUNDLE_DIR, "prompts"),
    os.path.join(ROOT, "prompts"),
)
ASSETS_DIR = _pick_dir(
    os.path.join(BUNDLE_DIR, "assets"),
    os.path.join(ROOT, "assets"),
)
STATIC_DIR = _pick_dir(
    os.path.join(BUNDLE_DIR, "silently", "demo", "static"),
    os.path.join(BUNDLE_DIR, "static"),
    os.path.join(PACKAGE_DIR, "demo", "static"),
)
MODELS_DIR = _pick_dir(
    os.path.join(BUNDLE_DIR, "silently", "recognizer", "models"),
    os.path.join(BUNDLE_DIR, "models"),
    os.path.join(PACKAGE_DIR, "recognizer", "models"),
)


def default_user_root() -> str:
    """Return the OS-standard per-user writable data root for Silently."""
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "Silently")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Silently")
    return os.path.expanduser("~/.local/share/silently")


if os.environ.get("SILENTLY_DATA_DIR"):
    DATA_DIR = os.environ["SILENTLY_DATA_DIR"]
    MEMORY_DIR = os.path.join(DATA_DIR, "memory")
elif IS_FROZEN:
    _user_root = default_user_root()
    DATA_DIR = os.path.join(_user_root, "data")
    MEMORY_DIR = os.path.join(_user_root, "memory")
else:
    DATA_DIR = os.path.join(ROOT, "data")
    MEMORY_DIR = os.path.join(ROOT, "memory")

TAKES_DIR = os.path.join(DATA_DIR, "takes")
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
RUNS_DIR = os.path.join(DATA_DIR, "runs")
LOGS_DIR = os.path.join(DATA_DIR, "logs")
