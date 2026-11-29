"""prep.py: every take from takes/manifest.tsv into runs/lab/data.npz for the lab (raw audio + accelerometer).

Splits (by a hash of the sentence, the same hash as tools/silent_train.py):
  test  h < 10       sealed: the same 109 takes silent_train.py reports on; scored only at the very end
  dev   10 <= h < 25 picks recipes, epochs and decoding (silent_train's 52 validation takes + ~100 more)
  train the rest, plus every sentence recorded more than once (the 20-sentence rounds)
Labels other than the silent ones are kept with split "other" so a run can opt into them (throat-whisper...).
"""
import csv
import hashlib
import os
import wave

import numpy as np

from silently.paths import DATA_DIR as M
SILENT = {"throat-open", "throat-band-a", "throat-sub-a", "throat-sub-b", "throat-sub-c", "throat-sub-d", "throat-sub-e"}
# never trained on, in any run (the demo's "everything" models too): sentences unlike every topic recorded, the only
# measure of how the recognizer does on new topics (takes/prompts-wild.txt, 2026-10-30; lab/NOTEBOOK.md)
HELD_OUT = {"throat-wild"}


def bucket(text):
    return int(hashlib.sha1(text.lower().encode()).hexdigest(), 16) % 100


def read(path, ch=1):
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        return a.reshape(-1, ch) if ch > 1 else a, w.getframerate()


def main():
    rows = [r for r in csv.DictReader(open(f"{M}/takes/manifest.tsv", encoding="utf-8"), delimiter="\t") if r["kind"] == "take"]
    counts = {}
    for r in rows:
        if r["label"] in SILENT:
            counts[r["prompt"]] = counts.get(r["prompt"], 0) + 1
    out = {k: [] for k in ("audio", "imu", "imu_rate", "text", "label", "split", "file")}
    for r in rows:
        a, sr = read(f"{M}/takes/{r['file']}")
        assert sr == 16000
        imu, isr = (read(f"{M}/takes/{r['imu_file']}", 3) if r["imu_file"] else (np.zeros((0, 3), np.int16), 0))
        if r["label"] not in SILENT:
            split = "other"
        elif counts[r["prompt"]] > 1:
            split = "train"
        else:
            h = bucket(r["prompt"])
            split = "test" if h < 10 else "dev" if h < 25 else "train"
        for k, v in (("audio", a), ("imu", imu), ("imu_rate", isr), ("text", r["prompt"]), ("label", r["label"]),
                     ("split", split), ("file", r["file"])):
            out[k].append(v)
    os.makedirs(f"{M}/runs/lab", exist_ok=True)
    np.savez(f"{M}/runs/lab/data.npz.tmp.npz", audio=np.array(out["audio"], dtype=object), imu=np.array(out["imu"], dtype=object),
             imu_rate=np.array(out["imu_rate"]), text=np.array(out["text"]), label=np.array(out["label"]),
             split=np.array(out["split"]), path=np.array(out["file"]))
    os.replace(f"{M}/runs/lab/data.npz.tmp.npz", f"{M}/runs/lab/data.npz")  # at once: jobs running now keep the file they opened
    sp = np.array(out["split"])
    print({s: int((sp == s).sum()) for s in ("train", "dev", "test", "other")})


if __name__ == "__main__":
    main()
