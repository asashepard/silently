"""Load API keys from the environment or Silently's .env file (never printed)."""

import os
import sys

from silently.paths import IS_FROZEN, ROOT, default_user_root

ENV = os.path.join(default_user_root() if IS_FROZEN else ROOT, ".env")


def key(name: str, required: bool = True):
    value = os.environ.get(name)
    candidates = [ENV]
    root_env = os.path.join(ROOT, ".env")
    if root_env not in candidates:
        candidates.append(root_env)
    if not value:
        for env_path in candidates:
            if not os.path.exists(env_path):
                continue
            with open(env_path, encoding="utf-8") as f:
                for line in f:
                    k, _, v = line.strip().partition("=")
                    if k.strip() == name:
                        value = v.strip().strip('"').strip("'")
            if value:
                break
    if not value and required:
        sys.exit(f"No {name}: set it in the environment or in {os.path.abspath(ENV)}")
    return value
