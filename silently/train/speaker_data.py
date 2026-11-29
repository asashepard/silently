"""Pack one enrolled speaker's recordings (label <name>-open) into data/runs/lab/data-<name>.npz.

    python -m silently.train.speaker_data <speaker>

Splits by sentence hash:
  dev   h < 5        picks recipes and epochs (~50 sentences)
  test  5 <= h < 10  sealed test set (~54 sentences)
  train h >= 10      training set (~900 sentences)
Other takes (<name>-voice, -whisper, -practice, -extra) are stored with split "other".
"""

import csv
import os
import sys

import numpy as np

from silently.paths import RUNS_DIR, TAKES_DIR
from silently.train.prep import bucket, read


def role(text: str) -> str:
    h = bucket(text)
    return "dev" if h < 5 else "test" if h < 10 else "train"


def main(name: str):
    manifest = os.path.join(TAKES_DIR, "manifest.tsv")
    with open(manifest, encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f, delimiter="\t")
            if r["kind"] == "take" and r["label"].startswith(name + "-") and r["label"] != f"{name}-check"
        ]
    out = {k: [] for k in ("audio", "imu", "imu_rate", "text", "label", "split", "file")}
    for r in rows:
        a, sr = read(os.path.join(TAKES_DIR, r["file"]))
        assert sr == 16000
        split = role(r["prompt"]) if r["label"] == f"{name}-open" else "other"
        for k, v in (
            ("audio", a),
            ("imu", np.zeros((0, 3), np.int16)),
            ("imu_rate", 0),
            ("text", r["prompt"]),
            ("label", r["label"]),
            ("split", split),
            ("file", r["file"]),
        ):
            out[k].append(v)
    path = os.path.join(RUNS_DIR, "lab", f"data-{name}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        audio=np.array(out["audio"], dtype=object),
        imu=np.array(out["imu"], dtype=object),
        imu_rate=np.array(out["imu_rate"]),
        text=np.array(out["text"]),
        label=np.array(out["label"]),
        split=np.array(out["split"]),
        path=np.array(out["file"]),
    )
    sp = np.array(out["split"])
    print(path, {s: int((sp == s).sum()) for s in ("train", "dev", "test", "other")})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m silently.train.speaker_data <speaker>")
    main(sys.argv[1])
