"""Local user configuration stored in data/config.json (gitignored)."""

import json
import os
import threading

from silently.paths import DATA_DIR

CONFIG_PATH = os.path.join(DATA_DIR, "config.json")
_LOCK = threading.Lock()

DEFAULTS = {
    "mode": "cloud",            # "cloud" (Silently Cloud access code) or "self_hosted" (BYO Modal + Anthropic)
    "cloud_url": "https://asa-40821--silently-cloud-api.us-east.modal.run",
    "cloud_token": "",          # 6-character Silently Cloud access code
    "speaker_name": "",         # speaker label used in data/takes/manifest.tsv
    "consent_enrollment": False,
    "consent_at": "",
    "self_hosted_url": "",
    "self_hosted_tags": "",
    "typer_enabled": True,
    "typer_plain": False,
    "pill_enabled": True,
    "ptt_hotkey": "ralt",       # "ralt" | "ctrl_space" | "off"
}


def load() -> dict:
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if k in DEFAULTS})
        except Exception:
            pass
    # Environment variables always override saved defaults when set
    if os.environ.get("SILENTLY_CLOUD_URL"):
        cfg["cloud_url"] = os.environ["SILENTLY_CLOUD_URL"].rstrip("/")
    if os.environ.get("SILENTLY_TOKEN"):
        cfg["cloud_token"] = os.environ["SILENTLY_TOKEN"].strip()
    if os.environ.get("SILENTLY_URL"):
        cfg["self_hosted_url"] = os.environ["SILENTLY_URL"].strip()
    return cfg


def save(updates: dict) -> dict:
    with _LOCK:
        cfg = load()
        for k, v in updates.items():
            if k in DEFAULTS:
                cfg[k] = v.rstrip("/") if k == "cloud_url" and isinstance(v, str) else v
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        tmp = CONFIG_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, CONFIG_PATH)
        return cfg


def active_endpoint(cfg: dict | None = None, url_override: str = "", token_override: str = "") -> tuple[str, str]:
    """Return (recognize_url, bearer_token) for the active mode."""
    c = cfg if cfg is not None else load()
    if url_override:
        tok = token_override or (c["cloud_token"] if c.get("mode") == "cloud" else "")
        return url_override, tok
    if c.get("mode") == "cloud" and c.get("cloud_url") and (token_override or c.get("cloud_token")):
        base = c["cloud_url"].rstrip("/")
        url = base if base.endswith("/recognize") else f"{base}/v1/recognize"
        return url, token_override or c["cloud_token"]
    return c.get("self_hosted_url", ""), token_override or ""
