"""Pack one enrolled speaker's recordings into data/runs/lab/data-<name>.npz.

    python -m silently.train.speaker_data <speaker>

Saved strictly as flat numeric + Unicode arrays (zero Python object arrays, zero pickle)
so both local training and Silently Cloud can load datasets safely with allow_pickle=False.

Splits by sentence hash across all speaker recording packs
(<name>-open, -extra, -wild, -code, -custom):
  dev   h < 5        picks recipes and epochs (~5%)
  test  5 <= h < 10  sealed test set (~5%)
  train h >= 10      training set (~90%)
Diagnostic takes (<name>-voice, -whisper, -shape, -practice) are stored with split "other"
unless explicitly requested.
"""

import csv
import os
import sys

import numpy as np

from silently.paths import RUNS_DIR, TAKES_DIR
from silently.train.prep import bucket, read


TRAIN_SUFFIXES = ("open", "extra", "wild", "code", "custom")
DIAGNOSTIC_SUFFIXES = ("voice", "whisper", "shape", "practice")


def role(text: str) -> str:
    h = bucket(text)
    return "dev" if h < 5 else "test" if h < 10 else "train"


def split_for_label(name: str, label: str, prompt: str, include_diagnostic: bool = False) -> str:
    """Return 'train'/'dev'/'test' for training recording packs, else 'other' for diagnostic takes."""
    train_labels = {f"{name}-{s}" for s in TRAIN_SUFFIXES}
    if label in train_labels:
        return role(prompt)
    if include_diagnostic and label in {f"{name}-{s}" for s in DIAGNOSTIC_SUFFIXES}:
        return role(prompt)
    return "other"


def load_dataset(source, allow_legacy_pickle: bool = False) -> dict:
    """Load a speaker .npz dataset into a uniform dict with `audio` as a list of int16 arrays.

    Reads the pickle-free flat format (`audio_flat` + `audio_offsets`) with allow_pickle=False.
    Legacy object-array datasets are only loaded when `allow_legacy_pickle=True` (never on Cloud).
    """
    with np.load(source, allow_pickle=False) as z:
        if "audio_flat" in z and "audio_offsets" in z:
            flat = np.asarray(z["audio_flat"], dtype=np.int16)
            offs = np.asarray(z["audio_offsets"], dtype=np.int64)
            if offs.ndim != 1 or len(offs) < 1 or offs[0] != 0 or offs[-1] > len(flat) or np.any(np.diff(offs) < 0):
                raise ValueError("Malformed audio_offsets in dataset")
            audios = [flat[int(offs[i]):int(offs[i + 1])] for i in range(len(offs) - 1)]
            out = {
                "audio": audios,
                "text": [str(x) for x in z["text"]],
                "label": [str(x) for x in z["label"]],
                "split": [str(x) for x in z["split"]],
                "path": [str(x) for x in z["path"]] if "path" in z else [""] * len(audios),
                "imu_rate": np.asarray(z["imu_rate"]) if "imu_rate" in z else np.zeros(len(audios), np.int32),
            }
            if "imu_flat" in z and "imu_offsets" in z:
                iflat = np.asarray(z["imu_flat"], dtype=np.int16)
                ioffs = np.asarray(z["imu_offsets"], dtype=np.int64)
                if len(ioffs) == len(audios) + 1 and ioffs[0] == 0 and ioffs[-1] <= len(iflat) and not np.any(np.diff(ioffs) < 0):
                    out["imu"] = [iflat[int(ioffs[i]):int(ioffs[i + 1])] for i in range(len(audios))]
            if len(out["text"]) != len(audios) or len(out["split"]) != len(audios) or len(out["label"]) != len(audios):
                raise ValueError("Mismatched array lengths in dataset")
            return out
        if not allow_legacy_pickle:
            raise ValueError("Dataset must use the pickle-free flat format (re-pack with `silently train`).")

    with np.load(source, allow_pickle=True) as z:
        return dict(z)


def save_dataset(path: str, audio_list: list[np.ndarray], text_list: list[str], label_list: list[str],
                 split_list: list[str], file_list: list[str], imu_list: list[np.ndarray] | None = None,
                 imu_rate_list: list[int] | None = None):
    """Save a speaker dataset using flat int16 arrays + int64 offsets (zero pickle)."""
    audios = [np.asarray(a, dtype=np.int16).reshape(-1) for a in audio_list]
    audio_offsets = np.zeros(len(audios) + 1, dtype=np.int64)
    if audios:
        np.cumsum([len(a) for a in audios], out=audio_offsets[1:])
        audio_flat = np.concatenate(audios)
    else:
        audio_flat = np.zeros(0, dtype=np.int16)

    imus = [np.asarray(m, dtype=np.int16).reshape(-1, 3) for m in (imu_list or [np.zeros((0, 3), np.int16)] * len(audios))]
    imu_offsets = np.zeros(len(imus) + 1, dtype=np.int64)
    if imus:
        np.cumsum([len(m) for m in imus], out=imu_offsets[1:])
        non_empty = [m for m in imus if len(m)]
        imu_flat = np.concatenate(non_empty, axis=0) if non_empty else np.zeros((0, 3), dtype=np.int16)
    else:
        imu_flat = np.zeros((0, 3), dtype=np.int16)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(
        path,
        audio_flat=audio_flat,
        audio_offsets=audio_offsets,
        imu_flat=imu_flat,
        imu_offsets=imu_offsets,
        imu_rate=np.asarray(imu_rate_list or [0] * len(audios), dtype=np.int32),
        text=np.asarray(text_list, dtype=str),
        label=np.asarray(label_list, dtype=str),
        split=np.asarray(split_list, dtype=str),
        path=np.asarray(file_list, dtype=str),
    )


def main(name: str, include_diagnostic: bool = False):
    manifest = os.path.join(TAKES_DIR, "manifest.tsv")
    if not os.path.exists(manifest):
        raise FileNotFoundError(
            "No enrollment recordings found yet. Record sentences with `silently enroll <name>` "
            "(or open Voice Setup in `silently setup`) first."
        )
    with open(manifest, encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f, delimiter="\t")
            if r["kind"] == "take" and r["label"].startswith(name + "-") and r["label"] != f"{name}-check"
        ]
    if not rows:
        raise RuntimeError(f"No enrollment takes found for speaker '{name}' in {manifest}.")
    train_labels = {f"{name}-{s}" for s in TRAIN_SUFFIXES}
    if include_diagnostic:
        train_labels |= {f"{name}-{s}" for s in DIAGNOSTIC_SUFFIXES}
    n_trainable = sum(1 for r in rows if r["label"] in train_labels)
    if n_trainable == 0:
        raise ValueError("Record sentences in Voice Setup before training your model.")
    out = {k: [] for k in ("audio", "imu", "imu_rate", "text", "label", "split", "file")}
    for r in rows:
        a, sr = read(os.path.join(TAKES_DIR, r["file"]))
        assert sr == 16000
        split = split_for_label(name, r["label"], r["prompt"], include_diagnostic=include_diagnostic)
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
    save_dataset(
        path,
        audio_list=out["audio"],
        text_list=out["text"],
        label_list=out["label"],
        split_list=out["split"],
        file_list=out["file"],
        imu_list=out["imu"],
        imu_rate_list=out["imu_rate"],
    )
    sp = np.array(out["split"])
    print(path, {s: int((sp == s).sum()) for s in ("train", "dev", "test", "other")})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m silently.train.speaker_data <speaker>")
    main(sys.argv[1])
