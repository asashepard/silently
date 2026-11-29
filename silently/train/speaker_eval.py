"""Evaluate a speaker's model ensemble end-to-end through the Modal recognizer service.

    python -m silently.train.speaker_eval run --speaker <name> --name <run> --tags t1,t2,... [--split dev|test]
    python -m silently.train.speaker_eval report --speaker <name> --name <run> [--split dev|test] [--examples]
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from silently.demo.client import recognize
from silently.paths import PACKAGE_DIR, RUNS_DIR, TAKES_DIR
from silently.recognizer.pipeline import wer, wer_one
from silently.train.speaker_data import role

OUT = os.path.join(RUNS_DIR, "lab", "speaker_eval")
SERVICE = os.path.join(PACKAGE_DIR, "recognizer", "service.py")


def takes(speaker: str, split: str):
    with open(os.path.join(TAKES_DIR, "manifest.tsv"), encoding="utf-8") as f:
        return [
            r for r in csv.DictReader(f, delimiter="\t")
            if r["kind"] == "take" and r["label"] == f"{speaker}-open" and role(r["prompt"]) == split
        ]


def audio(r: dict) -> np.ndarray:
    with wave.open(os.path.join(TAKES_DIR, r["file"])) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def deploy(app_name: str, tags: str, style: str) -> str:
    env = {
        **os.environ,
        "SILENTLY_APP": app_name,
        "SILENTLY_SET": "n4d12",
        "SILENTLY_TAGS": tags,
        "SILENTLY_JUDGE_STYLE": style,
        "SILENTLY_IDLE": "300",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "COLUMNS": "400",
    }
    p = subprocess.run(
        [sys.executable, "-m", "modal", "deploy", SERVICE],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = re.sub(r"\s*\n\s*", "", p.stdout + p.stderr)
    urls = re.findall(r"https://[^\s()]+?\.modal\.run", out)
    if p.returncode or not urls:
        sys.exit(f"deploy failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return urls[0]


def cmd_run(a):
    app_name = a.app or f"silently-{a.speaker}-eval"
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.name}-{a.split}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {json.loads(line)["file"] for line in f}
    todo = [r for r in takes(a.speaker, a.split) if r["file"] not in done]
    print(f"{len(todo)} takes to decode ({len(done)} cached)", flush=True)
    if not todo:
        return
    url = a.url or deploy(app_name, a.tags, a.style)
    print("recognizer:", url, flush=True)
    try:
        def one(r):
            got = []
            ans = recognize(url, audio(r), 300, got.append)
            first = next((x.get("text", "") for x in got if "text" in x), "")
            return {
                "file": r["file"],
                "ref": r["prompt"],
                "first": first,
                "settled": (ans or {}).get("text", ""),
                "say_again": bool((ans or {}).get("say_again")),
            }

        with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.jobs) as ex:
            for i, row in enumerate(ex.map(one, todo), 1):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}", flush=True)
    finally:
        if not a.url and not a.keep:
            subprocess.run([sys.executable, "-m", "modal", "app", "stop", app_name], capture_output=True)
    cmd_report(a)


def cmd_report(a):
    with open(os.path.join(OUT, f"{a.name}-{a.split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    refs = [r["ref"] for r in rows]
    exact = sum(wer_one(r["ref"], r["settled"])[0] == 0 for r in rows)
    print(
        f"{a.name} on {a.split} ({len(rows)} takes): first answer {100 * wer(refs, [r['first'] for r in rows]):.1f}%, "
        f"settled (Claude) {100 * wer(refs, [r['settled'] for r in rows]):.1f}%, exact {exact}"
    )
    if a.examples:
        for r in rows:
            if r["ref"].lower().strip(" .?!") != r["settled"].lower().strip(" .?!"):
                print(f"  {r['ref']}\n    -> {r['settled']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("run", "report"):
        p = sub.add_parser(c)
        p.add_argument("--speaker", required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--split", default="dev", choices=("dev", "test"))
        p.add_argument("--examples", action="store_true")
        if c == "run":
            p.add_argument("--tags", required=True)
            p.add_argument("--app", default="", help="Modal app name override")
            p.add_argument("--style", default="rich_fast_open")
            p.add_argument("--url", default="")
            p.add_argument("--keep", action="store_true", help="leave the app running after eval")
            p.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
