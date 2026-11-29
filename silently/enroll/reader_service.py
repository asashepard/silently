"""Readability scorer for the Signal Game (silently.enroll.signal_game).

Deploy once (models come from the silently-models volume):
    python -m modal deploy silently/enroll/reader_service.py

Stop manually:
    python -m modal app stop silently-reader
"""

import os

import modal

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(PACKAGE_DIR)
TAGS = tuple(os.environ.get("SILENTLY_READER_TAGS", "D12-v3,D12-v2,D12-ctc").split(","))
IDLE = int(os.environ.get("SILENTLY_READER_IDLE", 180))
MODELS_VOLUME = os.environ.get("SILENTLY_MODELS_VOLUME", "silently-models")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "transformers==4.57.1", "numpy", "scipy", "huggingface_hub")
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download as s; "
        "[s(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.tiktoken']) for m in "
        "('openai/whisper-large-v3', 'openai/whisper-large-v2')]\""
    )
    .env({"HF_HUB_OFFLINE": "1", "SCORE_CHUNK": "40", "PYTHONPATH": "/root/silently", "SILENTLY_DATA_DIR": "/root/silently/data"})
    .add_local_dir(PACKAGE_DIR, "/root/silently/silently", ignore=["__pycache__/**", "**/__pycache__/**"])
)
app = modal.App(os.environ.get("SILENTLY_READER_APP", "silently-reader"), image=image)
models = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=True)


@app.cls(gpu="A10G", volumes={"/root/silently/data/runs/lab": models}, timeout=600, scaledown_window=IDLE, max_containers=1)
@modal.concurrent(max_inputs=4)
class Reader:
    @modal.enter()
    def load(self):
        import threading
        import numpy as np
        import torch
        from silently.recognizer import ascore
        from silently.train.train import loud_trim

        self.np, self.torch, self.A, self.trim = np, torch, ascore, loud_trim
        self.gpu = threading.Lock()
        self.m = {t: ascore.load_run(t)[:2] for t in TAGS}
        with torch.no_grad():
            self.silence = {
                t: m.model.encoder(ascore.feats(p, [np.zeros(16000 * 3, np.float32)])).last_hidden_state
                for t, (m, p) in self.m.items()
            }

    @modal.method()
    def warm(self):
        return True

    @modal.method()
    def read(self, raw: bytes, text: str) -> dict:
        """raw: int16 mono 16 kHz PCM bytes -> {"read_w": nats per word, "per_model": ...}"""
        import re

        np, A = self.np, self.A
        x = self.trim(np.frombuffer(raw, np.int16), True)
        words = max(1, len(re.findall(r"[A-Za-z']+", text)))
        per = {}
        with self.gpu, self.torch.no_grad():
            for t, (m, p) in self.m.items():
                enc = m.model.encoder(A.feats(p, [x])).last_hidden_state
                per[t] = A.score_variants(m, p, enc, [text])[0] - A.score_variants(m, p, self.silence[t], [text])[0]
        return {"read_w": sum(per.values()) / len(per) / words, "per_model": per}
