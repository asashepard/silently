"""Central paths for Silently.

Tracked assets (prompts, static HTML, fitted model configs) live inside the repo.
Personal recordings, live sessions, training runs, and memory notes live under
data/ and memory/ (gitignored) and can be overridden via SILENTLY_DATA_DIR.
"""

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE_DIR)

PROMPTS_DIR = os.path.join(ROOT, "prompts")
STATIC_DIR = os.path.join(PACKAGE_DIR, "demo", "static")
MODELS_DIR = os.path.join(PACKAGE_DIR, "recognizer", "models")

DATA_DIR = os.environ.get("SILENTLY_DATA_DIR", os.path.join(ROOT, "data"))
TAKES_DIR = os.path.join(DATA_DIR, "takes")
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
RUNS_DIR = os.path.join(DATA_DIR, "runs")
MEMORY_DIR = os.path.join(ROOT, "memory")
