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
    "recognition_engine": "auto",   # "auto" | "fast" | "personal"
    "speech_style": "whisper",      # "whisper" | "dysphonic" | "silent" | "custom"
    "hw_gain": 40,                  # board PDM gain 0..80 (40 = 0 dB)
    "ble_address": "",              # paired band BLE MAC / UUID address
    "band_id": "",                  # hardware chip ID from status (id=...)
}

SPEECH_STYLES = {
    "whisper": {
        "label": "Quiet whisper",
        "description": "Natural soft whisper — balanced sensitivity and responsive pause detection.",
        "hw_gain": 40,
        "end_pause": 0.7,
        "max_talk": 12.0,
        "detector_mode": "auto",
        "mic_boost": 0.0,
    },
    "dysphonic": {
        "label": "Soft or hoarse voice (dysphonia)",
        "description": "Weak, breathy, or strained voice. Higher microphone gain and more patient pause detection.",
        "hw_gain": 52,
        "end_pause": 1.0,
        "max_talk": 16.0,
        "detector_mode": "sensitive",
        "mic_boost": 6.0,
    },
    "silent": {
        "label": "Near-silent mouthing",
        "description": "Minimal airflow behind closed lips. Highest sensitivity; pairs best with a personal trained model.",
        "hw_gain": 60,
        "end_pause": 0.85,
        "max_talk": 14.0,
        "detector_mode": "sensitive",
        "mic_boost": 9.0,
    },
    "custom": {
        "label": "Custom settings",
        "description": "Keep your own manually tuned gain and timing settings.",
        "hw_gain": 40,
        "end_pause": 0.75,
        "max_talk": 12.0,
        "detector_mode": "auto",
        "mic_boost": 0.0,
    },
}


def speech_style_defaults(style: str) -> dict:
    """Return recommended acoustic and detector defaults for a speech style."""
    key_name = (style or "whisper").strip().lower()
    return dict(SPEECH_STYLES.get(key_name, SPEECH_STYLES["whisper"]))


def has_fast_stt(cfg: dict | None = None) -> tuple[bool, str]:
    """Return (available, source_or_reason) for Fast Mode (Soniox) speech recognition."""
    c = cfg if cfg is not None else load()
    if c.get("mode") == "cloud" and c.get("cloud_url") and c.get("cloud_token"):
        return True, "cloud"
    try:
        from silently.keys import key
        if key("SONIOX_API_KEY", required=False):
            return True, "soniox_key"
    except Exception:
        pass
    return False, "Fast mode needs a Silently Cloud access code or SONIOX_API_KEY in .env."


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
