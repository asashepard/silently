#!/usr/bin/env python3
"""One-command live Silently demo: deploys the recognizer on Modal, opens the UI, and stops the GPU on exit.

    python -m silently.demo.runner              # Bluetooth band (auto-detects USB too)
    python -m silently.demo.runner --verbose    # timings, marks, dropped sentences, cost
    python -m silently.demo.runner --link usb   # any silently.demo.web options pass through
"""

import os
import re
import subprocess
import sys

from silently.paths import PACKAGE_DIR

SERVICE = os.path.join(PACKAGE_DIR, "recognizer", "service.py")
CONTEXT_FILE = os.path.join(PACKAGE_DIR, "demo", "context.txt")
APP = os.environ.get("SILENTLY_APP", "silently-recognizer")


def modal(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "modal", *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.setdefault("SILENTLY_FAST", "1")
    env.setdefault("SILENTLY_SET", "n4d12")
    env.setdefault("SILENTLY_JUDGE_STYLE", "rich_fast_open")
    from silently import config
    cfg = config.load()
    if cfg.get("self_hosted_tags"):
        env.setdefault("SILENTLY_TAGS", cfg["self_hosted_tags"])
    if os.path.exists(CONTEXT_FILE):
        with open(CONTEXT_FILE, encoding="utf-8-sig") as f:
            ctx = " ".join(f.read().split())
        if ctx:
            env.setdefault("SILENTLY_CONTEXT", ctx)

    print("Deploying the Silently recognizer on Modal...", flush=True)
    out = modal("deploy", SERVICE, env=env)
    url = re.search(r"https://\S+?recognize\.\S+?\.modal\.run", re.sub(r"\s*\n\s*", "", out.stdout + out.stderr))
    args = ["--link", "ble"] + sys.argv[1:]
    web_proc = None
    try:
        if out.returncode or not url:
            sys.exit(f"Deploy failed:\n{out.stdout}{out.stderr}")
        print(f"  {url.group(0)}", flush=True)
        from silently.app import _worker_cmd

        popen_kwargs: dict = {"env": env}
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        web_proc = subprocess.Popen(
            _worker_cmd("silently.demo.web", "--url", url.group(0), *args),
            **popen_kwargs,
        )
        web_proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if web_proc is not None and web_proc.poll() is None:
            try:
                web_proc.terminate()
                web_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    web_proc.kill()
                    web_proc.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass
        print("Stopping the recognizer (no GPU billing after this)...", flush=True)
        stop = modal("app", "stop", APP, "-y", env=env)
        print(
            "  stopped"
            if stop.returncode == 0
            else f"  could not stop it: {stop.stderr.strip()}\n  run: python -m modal app stop {APP} -y",
            flush=True,
        )


if __name__ == "__main__":
    main()
