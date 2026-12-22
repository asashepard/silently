#!/usr/bin/env python3
"""Unified CLI for Silently.

    silently                Open the Setup Hub (or Live view if already configured)
    silently desktop        Open the Silently desktop app (tray, floating pill, global typer)
    silently setup          Open the Setup / Enroll / Train web hub
    silently mic            Use the band as a normal wireless/USB microphone (no training needed)
    silently fast           Run Fast Mode directly (streaming speech recognition, no training needed)
    silently run            Run the live Silently UI (Cloud, --fast, or Self-Hosted)
    silently enroll <name>  Run the 1,000-sentence enrollment page
    silently train <name>   Pack and train a speaker model (Cloud or Self-Hosted)
    silently typer          Type Silently speech into any window (Windows & macOS)
    silently board ...      Low-level board CLI (status, meter, clip, takes, read, reboot, dfu)
    silently launcher       Phone remote start/stop launcher over Tailscale
"""

import argparse
import os
import subprocess
import sys

from silently import config


def _has_flag(argv: list[str], name: str) -> bool:
    prefix = name + "="
    return any(a == name or a.startswith(prefix) for a in argv)


def _flag_value(argv: list[str], name: str) -> str:
    prefix = name + "="
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(prefix):
            return a[len(prefix):]
    return ""


def _build_web_args(prog: str, rest: list[str], cfg: dict, force_fast: bool = False) -> list[str]:
    cleaned = [a for a in rest if a != "--fast"]
    web_args: list[str] = [prog]
    if force_fast and not _has_flag(cleaned, "--engine"):
        web_args.extend(["--engine", "fast"])
    rec_url, tok = config.active_endpoint(cfg)
    if cfg.get("mode") == "cloud" and rec_url and tok:
        os.environ["SILENTLY_TOKEN"] = tok
        if not _has_flag(cleaned, "--url"):
            web_args.extend(["--url", rec_url])
    # Forward --ble-address and --speech-style cleanly (whether passed explicitly or in rest)
    web_args.extend(cleaned)
    return web_args


def _ensure_self_hosted_modal():
    """Ensure Modal is logged in and the silently-anthropic secret exists (auto-created from .env if needed)."""
    from silently.keys import key

    chk = subprocess.run([sys.executable, "-m", "modal", "profile", "current"], capture_output=True, text=True)
    if chk.returncode != 0:
        print("Modal is not logged in yet. Opening Modal auth...", flush=True)
        subprocess.run([sys.executable, "-m", "modal", "token", "new"], check=True)

    secret_name = os.environ.get("SILENTLY_ANTHROPIC_SECRET", "silently-anthropic")
    sec_list = subprocess.run([sys.executable, "-m", "modal", "secret", "list"], capture_output=True, text=True)
    if secret_name not in (sec_list.stdout + sec_list.stderr):
        api_key = key("ANTHROPIC_API_KEY")
        print(f"Creating Modal secret '{secret_name}' from ANTHROPIC_API_KEY...", flush=True)
        res = subprocess.run(
            [sys.executable, "-m", "modal", "secret", "create", secret_name, f"ANTHROPIC_API_KEY={api_key}"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed to create Modal secret '{secret_name}' (exit code {res.returncode})")


def cmd_train(argv: list[str]):
    from silently.demo.client import cloud_upload_enrollment
    from silently.paths import PACKAGE_DIR, RUNS_DIR
    from silently.train import speaker_data

    ap = argparse.ArgumentParser(prog="silently train", description="Pack and train a personal 8-model speech ensemble in one command.")
    ap.add_argument("speaker", help="speaker name used during enrollment (e.g. alex)")
    ap.add_argument("--consent", action="store_true",
                    help="allow Sediment Labs to keep your scripted enrollment audio to improve multi-speaker models")
    ap.add_argument("--self-hosted", action="store_true",
                    help="force training on your own Modal account even if Silently Cloud is configured")
    a = ap.parse_args(argv)

    print(f"[1/4] Packing enrollment recordings for '{a.speaker}'...", flush=True)
    speaker_data.main(a.speaker)
    npz_path = os.path.join(RUNS_DIR, "lab", f"data-{a.speaker}.npz")
    cfg = config.load()
    use_cloud = (not a.self_hosted) and cfg.get("mode") == "cloud" and cfg.get("cloud_url") and cfg.get("cloud_token")

    if use_cloud:
        consent = a.consent or bool(cfg.get("consent_enrollment"))
        if consent:
            print("[2/4] Uploading consented enrollment dataset & starting Cloud 8-model training...", flush=True)
        else:
            print("[2/4] Uploading enrollment dataset for private Cloud 8-model training (audio deleted after training)...", flush=True)
        res = cloud_upload_enrollment(cfg["cloud_url"], cfg["cloud_token"], a.speaker, npz_path, consent=consent)
        print("Training queued on Silently Cloud:", res)
        print("Check progress anytime in `silently` (Setup Hub) or https://silently.sh/dashboard. Once ready, run `silently run`.")
        return

    _ensure_self_hosted_modal()
    spec = os.path.join(PACKAGE_DIR, "train", "specs", "default_ensemble.txt")
    mt = os.path.join(PACKAGE_DIR, "train", "modal_train.py")
    prefix = f"{a.speaker}-"
    base_tags = ["v3", "v2", "ctc", "v3s1", "v2s1", "ctcs1", "v3aug", "v2s2"]
    tags = ",".join(f"{prefix}{t}" for t in base_tags)

    print("[2/4] Uploading dataset to your Modal account...", flush=True)
    subprocess.run([sys.executable, "-m", "modal", "run", f"{mt}::upload", "--name", a.speaker], check=True)
    print(f"[3/4] Training {len(base_tags)} models in parallel on Modal GPUs...", flush=True)
    subprocess.run([sys.executable, "-m", "modal", "run", f"{mt}::runs", "--data", a.speaker, "--spec", spec, "--prefix", prefix], check=True)
    print(f"[4/4] Publishing & activating your model ({tags})...", flush=True)
    subprocess.run([sys.executable, "-m", "modal", "run", f"{mt}::publish", "--tags", tags], check=True)
    config.save({"mode": "self_hosted", "speaker_name": a.speaker, "self_hosted_tags": tags})
    print("\nAll done! Run `silently run` to start using your new model.")


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    args = sys.argv[1:]
    if args and args[0] == "--worker":
        if len(args) < 2:
            sys.exit("Missing worker module after --worker")
        worker_log = os.environ.get("SILENTLY_WORKER_LOG", "").strip()
        if worker_log:
            try:
                os.makedirs(os.path.dirname(worker_log), exist_ok=True)
                log_f = open(worker_log, "a", encoding="utf-8", errors="replace", buffering=1)
                sys.stdout = log_f
                sys.stderr = log_f
            except Exception:
                pass
        mod_name, rest = args[1], args[2:]
        if mod_name == "silently.enroll.enroll":
            from silently.enroll import enroll
            sys.argv = [mod_name, *rest]
            enroll.main()
            return
        if mod_name == "silently.demo.web":
            from silently.demo import web
            sys.argv = [mod_name, *rest]
            web.main()
            return
        if mod_name == "silently.demo.runner":
            from silently.demo import runner
            sys.argv = [mod_name, *rest]
            runner.main()
            return
        if mod_name == "silently.desktop.pill":
            from silently.desktop import pill
            sys.argv = [mod_name, *rest]
            pill.main()
            return
        sys.exit(f"Unknown worker module: {mod_name}")

    if args and args[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return
    cmd = args[0] if args and not args[0].startswith("-") else ""
    rest = args[1:] if cmd else args

    if cmd in ("desktop", "app"):
        from silently.desktop.shell import main as desktop_main
        desktop_main(rest)
        return

    if cmd == "" or cmd == "setup":
        ap = argparse.ArgumentParser(prog="silently setup", description="Open the local Silently Setup Hub.")
        ap.add_argument("--port", type=int, default=8780)
        ap.add_argument("--no-browser", action="store_true")
        ap.add_argument("--fake", action="store_true", help="use simulated band for testing")
        a = ap.parse_args(rest)
        from silently.app import serve_setup
        serve_setup(port=a.port, open_browser=not a.no_browser, fake=a.fake)
        return

    if cmd == "fast":
        cfg = config.load()
        from silently.demo import web
        sys.argv = _build_web_args("silently fast", rest, cfg, force_fast=True)
        web.main()
        return

    if cmd in ("run", "demo"):
        cfg = config.load()
        want_fast = (
            "--fast" in rest
            or _flag_value(rest, "--engine").lower() == "fast"
            or (not _has_flag(rest, "--engine") and cfg.get("recognition_engine") == "fast")
        )
        rec_url, tok = config.active_endpoint(cfg)
        if want_fast:
            from silently.demo import web
            sys.argv = _build_web_args("silently run", rest, cfg, force_fast=True)
            web.main()
        elif cfg.get("mode") == "cloud" and rec_url and tok:
            from silently.demo import web
            sys.argv = _build_web_args("silently run", rest, cfg, force_fast=False)
            web.main()
        else:
            from silently.demo import runner
            sys.argv = ["silently run", *rest]
            runner.main()
        return

    if cmd == "enroll":
        from silently.enroll import enroll
        sys.argv = ["silently enroll", *rest]
        enroll.main()
        return

    if cmd == "train":
        cmd_train(rest)
        return

    if cmd == "mic":
        from silently import mic
        mic.main(rest)
        return

    if cmd == "typer":
        from silently.demo import typer
        sys.argv = ["silently typer", *rest]
        typer.main()
        return

    if cmd == "board":
        from silently import board
        sys.argv = ["silently board", *rest]
        board.main()
        return

    if cmd == "launcher":
        from silently.demo import launcher
        sys.argv = ["silently launcher", *rest]
        launcher.main()
        return

    if cmd == "game":
        from silently.enroll import signal_game
        sys.argv = ["silently game", *rest]
        signal_game.main()
        return

    sys.exit(f"Unknown command: {cmd}\n\n{__doc__.strip()}")


if __name__ == "__main__":
    main()
