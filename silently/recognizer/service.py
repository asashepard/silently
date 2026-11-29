"""Modal GPU web endpoint for the Silently speech recognizer.

One-time setup (with Modal logged in):
    python -m modal volume create silently-models
    python -m modal secret create silently-anthropic ANTHROPIC_API_KEY=<your key>

Deploy:
    python -m modal deploy silently/recognizer/service.py

Options (environment variables read at deploy time):
    SILENTLY_APP=silently-recognizer
    SILENTLY_MODELS_VOLUME=silently-models
    SILENTLY_ANTHROPIC_SECRET=silently-anthropic
    SILENTLY_SET=n4d12 | n4 | n4all | n3 | n3lite | accurate | small
    SILENTLY_TAGS=<comma-separated model tags on the volume>
    SILENTLY_FAST=1
    SILENTLY_SEND=0.7
    SILENTLY_EDIT_DELTA=inf
    SILENTLY_JUDGE_STYLE=rich_fast_open | rich_fast_dom | rich_fast_nj | rich_fast | rich | short
    SILENTLY_JUDGE_TIMEOUT=15
    SILENTLY_FASTBEAM=1
    SILENTLY_SPEED=off | exact | all
    SILENTLY_MEMORY=0 | 1
    SILENTLY_CONTEXT=<optional setting paragraph for Claude>
    SILENTLY_WARM=0 | 1
    SILENTLY_IDLE=1200
    SILENTLY_PARTIALS=0 | 1
    SILENTLY_SPECULATE=0 | 1
"""

import os

import modal

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETS = {
    "n4d12": ("D12-v3,D12-v2,D12-ctc,D12-v3s1,D12-v2s1,D12-ctcs1,D12-v3aug,D12-v2s2", "A100-40GB"),
    "n4": ("ndR-v3,ndR-v2,ndR-ctc,ndR-v3s1,ndR-v2s1,ndR-ctcs1,ndR-v3aug,ndR-v2s2", "A100-40GB"),
    "n4all": ("D4-v3,D4-v2,D4-ctc,D4-v3s1,D4-v2s1,D4-ctcs1,D4-v3aug,D4-v2s2", "A100-40GB"),
    "n3": ("D-v3-base,D-v2-base,D-v3-ctc,D-v3-s1,D-v2-s1,D-v3-ctc-s1,D-v3aug,D-v2-s2", "A100-40GB"),
    "n3lite": ("D-v3-base,D-v2-base,D-v3-ctc,D-v3-s1,D-v2-s1,D-v3-ctc-s1", "A100-40GB"),
    "accurate": ("D-v3-base,D-v2-base,D-v3-ctc", "A100-40GB"),
    "small": ("D-turbo-s0,D-v2-base,D-v3-ctc", "A10G"),
}

SET = os.environ.get("SILENTLY_SET", "n4d12")
TAGS, GPU = SETS[SET]
TAGS = os.environ.get("SILENTLY_TAGS", TAGS)
IDLE = int(os.environ.get("SILENTLY_IDLE", 20 * 60))
MODELS_VOLUME = os.environ.get("SILENTLY_MODELS_VOLUME", "silently-models")
ANTHROPIC_SECRET = os.environ.get("SILENTLY_ANTHROPIC_SECRET", "silently-anthropic")

CONFIG = {
    "SILENTLY_SET": SET,
    "SILENTLY_TAGS": TAGS,
    "SILENTLY_FAST": os.environ.get("SILENTLY_FAST", "1" if SET.startswith(("n3", "n4")) else "0"),
    "SILENTLY_SEND": os.environ.get("SILENTLY_SEND", "0.7"),
    "SILENTLY_JUDGE_TIMEOUT": os.environ.get("SILENTLY_JUDGE_TIMEOUT", "15"),
    "SILENTLY_FASTBEAM": os.environ.get("SILENTLY_FASTBEAM", "1"),
    "SILENTLY_EDIT_DELTA": os.environ.get("SILENTLY_EDIT_DELTA", "inf"),
    "SILENTLY_SPEED": os.environ.get("SILENTLY_SPEED", "off"),
    "SILENTLY_JUDGE_STYLE": os.environ.get("SILENTLY_JUDGE_STYLE", "rich_fast_open" if SET == "n4d12" else ("rich_fast_dom" if SET.startswith("n4") else "rich_fast_nj")),
    "SILENTLY_MEMORY": os.environ.get("SILENTLY_MEMORY", "0"),
    "SILENTLY_CONTEXT": os.environ.get("SILENTLY_CONTEXT", ""),
    "SILENTLY_PARTIALS": os.environ.get("SILENTLY_PARTIALS", "0"),
    "SILENTLY_SPECULATE": os.environ.get("SILENTLY_SPECULATE", "0"),
}
STREAMING = "1" in (CONFIG["SILENTLY_PARTIALS"], CONFIG["SILENTLY_SPECULATE"])

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "transformers==4.57.1", "numpy", "scipy", "anthropic==1.14.0", "jiwer",
                 "fastapi[standard]", "huggingface_hub")
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download as s; "
        "[s(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.tiktoken']) for m in "
        "('openai/whisper-large-v3', 'openai/whisper-large-v2', 'openai/whisper-large-v3-turbo', "
        "'Qwen/Qwen3-1.7B-Base', 'nvidia/parakeet-ctc-1.1b')]\""
    )
    .env({
        **CONFIG,
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": "/root/silently",
        "SILENTLY_DATA_DIR": "/root/silently/data",
        "SCORE_CHUNK": "256" if CONFIG["SILENTLY_FASTBEAM"] == "1" else "16",
        "SILENTLY_API_LEDGER": "/tmp/api_ledger.jsonl",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(PACKAGE_DIR, "/root/silently/silently", ignore=["__pycache__/**", "**/__pycache__/**", "demo/static/**"])
)

app = modal.App(os.environ.get("SILENTLY_APP", "silently-recognizer"), image=image)
models = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=True)


@app.cls(
    gpu=GPU,
    volumes={"/root/silently/data/runs/lab": models},
    secrets=[modal.Secret.from_name(ANTHROPIC_SECRET)],
    timeout=300,
    scaledown_window=IDLE,
    min_containers=int(os.environ.get("SILENTLY_WARM", "0")),
    max_containers=1,
)
@modal.concurrent(max_inputs=8 if STREAMING else 4)
class Recognizer:
    @modal.enter()
    def load(self):
        import threading
        import time

        import numpy as np
        from silently.paths import MODELS_DIR
        from silently.recognizer.serve import Decoder, Speculations, n3_args, n4_args

        self.started = time.time()
        self.gpu = threading.Lock()
        runs = "/root/silently/data/runs/lab"
        fast = os.environ["SILENTLY_FAST"] == "1"
        timeout = float(os.environ["SILENTLY_JUDGE_TIMEOUT"]) or None
        mode = os.environ["SILENTLY_SET"]

        if mode.startswith("n4"):
            self.dec = Decoder(
                os.environ["SILENTLY_TAGS"].split(","),
                judge=True,
                send=float(os.environ["SILENTLY_SEND"]),
                judge_timeout=timeout,
                **{**n4_args(os.environ["SILENTLY_TAGS"], runs, MODELS_DIR, os.environ["SILENTLY_JUDGE_STYLE"]),
                   "edit_delta": float(os.environ["SILENTLY_EDIT_DELTA"])},
                speed={"all": True, "exact": "exact", "off": False}[os.environ["SILENTLY_SPEED"]],
            )
        elif mode in ("n3", "n3lite"):
            self.dec = Decoder(
                os.environ["SILENTLY_TAGS"].split(","),
                judge=True,
                send=float(os.environ["SILENTLY_SEND"]),
                judge_timeout=timeout,
                memory=os.environ["SILENTLY_MEMORY"] == "1",
                **{**n3_args(runs, MODELS_DIR, os.environ["SILENTLY_JUDGE_STYLE"]),
                   "edit_delta": float(os.environ["SILENTLY_EDIT_DELTA"])},
            )
        else:
            self.dec = Decoder(
                os.environ["SILENTLY_TAGS"].split(","),
                beams=16,
                prompt_beams=0 if fast else 16,
                judge=True,
                judge_effort="low",
                speeds=() if fast else (0.93, 1.07),
                confidence=os.path.join(MODELS_DIR, "confidence_carry.json"),
                send=float(os.environ["SILENTLY_SEND"]),
                judge_timeout=timeout,
                loop_guard=4,
                fast_beams=os.environ["SILENTLY_FASTBEAM"] == "1",
                fast_score=os.environ["SILENTLY_FASTBEAM"] == "1",
            )

        # Warm up CUDA graphs on container start so the first real sentence is fast
        judge, self.dec.judge = self.dec.judge, False
        try:
            self.dec(np.random.default_rng(0).normal(0, 300, 3 * 16000).astype(np.int16))
        except Exception as e:
            print(f"warm-up failed: {e}", flush=True)
        self.dec.judge = judge

        self.specs = Speculations()
        if os.environ.get("SILENTLY_PARTIALS") == "1":
            try:
                self.dec.partial(np.random.default_rng(0).normal(0, 300, 2 * 16000).astype(np.int16))
            except Exception as e:
                print(f"partial warm-up failed: {e}", flush=True)

    @modal.fastapi_endpoint(method="POST")
    def recognize(self, item: dict):
        import base64
        import io
        import json
        import time
        import wave

        import numpy as np
        from fastapi.responses import StreamingResponse
        from silently.recognizer.pipeline import PRICE

        raw = None
        if "wav" in item:
            with wave.open(io.BytesIO(base64.b64decode(item["wav"]))) as w:
                raw = np.frombuffer(w.readframes(w.getnframes()), np.int16)

        def common(out):
            out.update(gpu=GPU, up_seconds=round(time.time() - self.started, 1), idle_timeout=IDLE)
            return out

        def answers():
            with self.gpu:
                st = self.dec.hear(raw)
            if self.dec.unsure(st):
                yield common({**self.dec.first(st), "final": False})
            yield from settled(st)

        def settled(st):
            usage = []
            reply = self.dec.ask(st, usage=usage, memory=item.get("memory"))
            with self.gpu:
                out = self.dec.finish(st, reply)
            claude = sum(e["in"] * PRICE[e["model"]][0] + e["out"] * PRICE[e["model"]][1] for e in usage) / 1e6
            yield common({**out, "final": True, "claude_usd": round(claude, 5)})

        if item.get("partial"):
            if not self.gpu.acquire(blocking=False):
                return {"busy": True}
            try:
                return common(self.dec.partial(raw))
            finally:
                self.gpu.release()
        if item.get("speculate"):
            with self.gpu:
                st = self.dec.hear(raw)
                if not self.dec.unsure(st):
                    return common({**self.dec.finish(st, None), "final": True, "claude_usd": 0.0})
            return common({**self.dec.first(st), "final": False, "spec_id": self.specs.add(st)})
        if "commit" in item:
            st = self.specs.take(item["commit"])
            if st is None:
                return {"gone": True}
            return StreamingResponse((json.dumps(a) + "\n" for a in settled(st)), media_type="application/x-ndjson")
        if item.get("stream"):
            return StreamingResponse((json.dumps(a) + "\n" for a in answers()), media_type="application/x-ndjson")
        return list(answers())[-1]
