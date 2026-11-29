"""Train speaker-adapted Silently Whisper models in parallel on Modal GPUs.

    python -m modal run silently/train/modal_train.py::upload --name <speaker>
    python -m modal run silently/train/modal_train.py::runs --data <speaker> --spec silently/train/specs/round1.txt
    python -m modal run silently/train/modal_train.py::results --prefix <tag-prefix>
    python -m modal run silently/train/modal_train.py::publish --tags tag1,tag2,...

Each spec line is "<tag> <train.py args>". Runs write to silently-train:/<tag>/ (result.json, log.txt, trained.pt).
Existing models on silently-models are mounted read-only at /models so "--init /models/<tag>/trained.pt" can fine-tune
from a base speaker model.
"""

import json
import os

import modal

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_VOLUME = os.environ.get("SILENTLY_TRAIN_VOLUME", "silently-train")
MODELS_VOLUME = os.environ.get("SILENTLY_MODELS_VOLUME", "silently-models")
GPU = os.environ.get("SILENTLY_GPU", "A100-80GB")

app = modal.App(os.environ.get("SILENTLY_TRAIN_APP", "silently-train"))
work = modal.Volume.from_name(TRAIN_VOLUME, create_if_missing=True)
models = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "transformers==4.57.1", "accelerate", "numpy", "jiwer", "scipy", "peft")
    .env({
        "HF_HOME": "/m/data/runs/lab/.hf",
        "PYTHONPATH": "/m",
        "SILENTLY_DATA_DIR": "/m/data",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(PACKAGE_DIR, "/m/silently", ignore=["__pycache__/**", "**/__pycache__/**", "demo/static/**"])
)


@app.function(gpu=GPU, image=image, volumes={"/m/data/runs/lab": work, "/models": models}, timeout=6 * 3600)
def train(tag: str, args: str, data: str):
    import subprocess

    os.makedirs(f"/m/data/runs/lab/{tag}", exist_ok=True)
    env = {**os.environ, "SILENTLY_DATA": f"/m/data/runs/lab/data-{data}.npz"}
    with open(f"/m/data/runs/lab/{tag}/log.txt", "w") as log:
        p = subprocess.run(
            ["python", "-m", "silently.train.train", "--tag", tag, *args.split()],
            cwd="/m",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    work.commit()
    tail = open(f"/m/data/runs/lab/{tag}/log.txt").read()[-1500:]
    res = f"/m/data/runs/lab/{tag}/result.json"
    return {"tag": tag, "code": p.returncode, "result": json.load(open(res)) if os.path.exists(res) else None, "tail": tail}


def _line(r: dict) -> str:
    if not r["result"]:
        return f"{r['tag']}: FAILED (code {r['code']})\n{r['tail']}"
    x = r["result"]
    return (
        f"{r['tag']}: dev greedy {x.get('dev_greedy', float('nan')):.3f}, "
        f"beam+prompt {x.get('dev_beam_prompt', float('nan')):.3f}, "
        f"best epoch {x.get('best_epoch')}, {x.get('minutes', 0):.0f} min"
    )


@app.function(image=image, volumes={"/m/data/runs/lab": work, "/models": models}, timeout=3600)
def copy_runs(tags: list[str]):
    """Copy trained.pt and result.json from the training volume to the recognizer models volume."""
    import shutil

    for t in tags:
        os.makedirs(f"/models/{t}", exist_ok=True)
        for f in ("trained.pt", "result.json"):
            shutil.copy(f"/m/data/runs/lab/{t}/{f}", f"/models/{t}/{f}")
    models.commit()
    return tags


@app.local_entrypoint()
def publish(tags: str):
    print(f"copied to {MODELS_VOLUME}:", copy_runs.remote(tags.split(",")))


@app.local_entrypoint()
def upload(name: str):
    from silently.paths import RUNS_DIR

    local = os.path.join(RUNS_DIR, "lab", f"data-{name}.npz")
    with work.batch_upload(force=True) as b:
        b.put_file(local, f"/data-{name}.npz")
    print("uploaded", f"data-{name}.npz")


@app.local_entrypoint()
def runs(data: str, spec: str, prefix: str = ""):
    jobs = []
    for ln in open(spec, encoding="utf-8"):
        ln = ln.split("#")[0].strip()
        if ln:
            tag, _, args = ln.partition(" ")
            jobs.append((f"{prefix}{tag}", args.strip()))
    print(f"{len(jobs)} runs on {GPU}:", ", ".join(t for t, _ in jobs), flush=True)
    for r in train.starmap([(t, a, data) for t, a in jobs], return_exceptions=True):
        print(_line(r) if isinstance(r, dict) else f"error: {r}", flush=True)


@app.local_entrypoint()
def results(prefix: str = ""):
    for e in sorted(work.listdir("/"), key=lambda e: e.path):
        if e.path.startswith(prefix) and e.type == modal.volume.FileEntryType.DIRECTORY:
            try:
                x = json.loads(b"".join(work.read_file(f"{e.path}/result.json")))
                print(_line({"tag": e.path, "code": 0, "result": x, "tail": ""}))
            except Exception:
                print(f"{e.path}: no result yet")
