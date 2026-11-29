"""Load API keys from the environment or Silently's .env file (never printed)."""

import os
import sys

from silently.paths import ROOT

ENV = os.path.join(ROOT, ".env")


def key(name: str, required: bool = True):
    value = os.environ.get(name)
    if not value and os.path.exists(ENV):
        with open(ENV, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k.strip() == name:
                    value = v.strip().strip('"').strip("'")
    if not value and required:
        sys.exit(f"No {name}: set it in the environment or in {os.path.abspath(ENV)}")
    return value
