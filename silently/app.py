"""Unified local Setup, Enrollment, and Training hub for Silently (`silently setup`)."""

import csv
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from silently import board, config, mic
from silently.demo.client import cloud_status, cloud_upload_enrollment
from silently.paths import PACKAGE_DIR, ROOT, RUNS_DIR, STATIC_DIR, TAKES_DIR
from silently.train import speaker_data

SETUP_HTML = os.path.join(STATIC_DIR, "setup.html")


def detect_band(scan_ble: bool = True) -> dict:
    """Detect a Silently band over Bluetooth LE first (default), falling back to USB serial."""
    ble_err = ""
    if scan_ble:
        try:
            import asyncio
            from bleak import BleakScanner

            async def _scan():
                devs = await BleakScanner.discover(timeout=2.5)
                for d in devs:
                    if (d.name or "").strip().lower() == board.BLE_NAME.lower():
                        return d
                return None

            found = asyncio.run(_scan())
            if found is not None:
                return {"found": True, "link": "ble", "detail": found.address, "label": "Band ready · Bluetooth"}
        except Exception as e:
            ble_err = str(e)

    try:
        from serial.tools import list_ports

        for p in list_ports.comports():
            if p.vid == board.SEEED_VID and p.pid == board.APP_PID:
                return {"found": True, "link": "usb", "detail": p.device, "label": f"Band plugged in · USB ({p.device})"}
            if p.vid == board.SEEED_VID and p.pid == board.BOOTLOADER_PID:
                return {"found": False, "link": "bootloader", "detail": p.device, "label": f"Band in bootloader mode ({p.device})"}
    except Exception:
        pass

    out = {"found": False, "link": "none", "detail": "", "label": "Find band"}
    if ble_err:
        out["error"] = ble_err
    return out


def count_takes(speaker: str) -> tuple[int, str]:
    manifest = os.path.join(TAKES_DIR, "manifest.tsv")
    if not os.path.exists(manifest):
        return 0, "No recordings saved yet."
    counts = {}
    with open(manifest, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("kind") == "take" and r.get("label", "").endswith("-open"):
                spk = r["label"][:-5]
                counts[spk] = counts.get(spk, 0) + 1
    if speaker and speaker in counts:
        n = counts[speaker]
        return n, f"{speaker}: {n} / 1,000 scripted sentences recorded locally."
    if counts:
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        return 0, f"Recorded speakers on this machine: {summary}"
    return 0, "No silent-speech enrollment recordings found yet."


def _write_env_key(name: str, value: str):
    clean = str(value).replace("\r", "").replace("\n", "").strip()
    env_path = os.path.join(ROOT, ".env")
    lines = open(env_path, encoding="utf-8").read().splitlines() if os.path.exists(env_path) else []
    out, found = [], False
    for line in lines:
        if line.strip().startswith(f"{name}="):
            out.append(f"{name}={clean}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"{name}={clean}")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def _wait_for_port(port: int, proc: subprocess.Popen, label: str, timeout: float = 18.0):
    """Wait until a launched local subprocess binds its TCP port or exits early."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(
                f"{label} stopped before opening (exit {code}). Check that your band is on and nearby."
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(
        f"Timed out waiting for {label} on port {port}. Check that your band is on and nearby, then try again."
    )


def _public_config(cfg: dict) -> dict:
    """Return config dict safe for local UI JSON responses (never includes plaintext cloud_token)."""
    safe = dict(cfg)
    tok = safe.pop("cloud_token", "")
    safe["has_cloud_token"] = bool(tok)
    safe["custom_cloud_url"] = (
        cfg.get("cloud_url", "")
        if cfg.get("cloud_url", "") and cfg.get("cloud_url", "") != config.DEFAULTS["cloud_url"]
        else ""
    )
    return safe


class HubState:
    def __init__(self, fake: bool = False):
        self.fake = fake
        self.train_running = False
        self.train_status = "idle"
        self.train_lines: list[str] = []
        self.lock = threading.Lock()
        self.procs: dict[str, subprocess.Popen] = {}
        self.mic_bridge: mic.MicBridge | None = None
        self.mic_device_name: str = ""

    def log(self, msg: str):
        with self.lock:
            self.train_lines.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            self.train_lines = self.train_lines[-200:]

    def start_training(self, speaker: str, consent: bool, recipe: str):
        with self.lock:
            if self.train_running:
                raise RuntimeError("A training job is already running.")
            self.train_running = True
            self.train_status = "packing"
            self.train_lines = []

        speaker = re.sub(r"[^a-z0-9]+", "", speaker.lower())
        cfg = config.load()
        if consent:
            config.save({"speaker_name": speaker, "consent_enrollment": True, "consent_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

        def run():
            try:
                self.log(f"Packing local enrollment recordings for '{speaker}'...")
                speaker_data.main(speaker)
                npz_path = os.path.join(RUNS_DIR, "lab", f"data-{speaker}.npz")
                if not os.path.exists(npz_path):
                    raise RuntimeError(f"Expected dataset not created: {npz_path}")
                size_mb = os.path.getsize(npz_path) / (1024 * 1024)
                self.log(f"Packed {npz_path} ({size_mb:.1f} MB).")

                if cfg.get("mode") == "cloud":
                    if not cfg.get("cloud_url") or not cfg.get("cloud_token"):
                        raise RuntimeError("Configure your Silently Cloud access code first.")
                    self.train_status = "uploading"
                    self.log("Uploading consented enrollment dataset to Silently Cloud..." if consent else "Uploading enrollment dataset for private training on Silently Cloud...")
                    res = cloud_upload_enrollment(cfg["cloud_url"], cfg["cloud_token"], speaker, npz_path, consent=consent, recipe=recipe)
                    self.log(f"Upload complete! Cloud training started: {json.dumps(res)}")
                    self.train_status = "training on cloud"
                    # Poll status briefly so user sees progress
                    for _ in range(180):
                        time.sleep(10)
                        st = cloud_status(cfg["cloud_url"], cfg["cloud_token"])
                        ts = st.get("training_status", "")
                        self.log(f"Cloud status: {ts} (ready={st.get('ready')})")
                        if st.get("ready") or ts in ("completed", "failed"):
                            self.train_status = "ready!" if st.get("ready") else f"cloud: {ts}"
                            break
                else:
                    spec = os.path.join(PACKAGE_DIR, "train", "specs", "fast_ensemble.txt" if recipe == "fast" else "default_ensemble.txt")
                    modal_train = os.path.join(PACKAGE_DIR, "train", "modal_train.py")
                    prefix = f"{speaker}-"
                    base_tags = ["v3", "v2", "ctc"] if recipe == "fast" else ["v3", "v2", "ctc", "v3s1", "v2s1", "ctcs1", "v3aug", "v2s2"]
                    tags = ",".join(f"{prefix}{t}" for t in base_tags)
                    self.train_status = "uploading to Modal"
                    for step_name, cmd in (
                        ("Upload dataset to Modal", [sys.executable, "-m", "modal", "run", f"{modal_train}::upload", "--name", speaker]),
                        ("Train models on Modal GPUs", [sys.executable, "-m", "modal", "run", f"{modal_train}::runs", "--data", speaker, "--spec", spec, "--prefix", prefix]),
                    ):
                        self.log(step_name + "...")
                        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                        for line in p.stdout:
                            self.log(line.rstrip())
                        if p.wait() != 0:
                            raise RuntimeError(f"{step_name} failed (exit {p.returncode})")
                    self.log(f"Publishing models ({tags}) to silently-models volume...")
                    p = subprocess.run([sys.executable, "-m", "modal", "run", f"{modal_train}::publish", "--tags", tags],
                                       capture_output=True, text=True, encoding="utf-8", errors="replace")
                    self.log((p.stdout + p.stderr).strip())
                    if p.returncode != 0:
                        raise RuntimeError("Model publish failed.")
                    config.save({"self_hosted_tags": tags})
                    self.train_status = "ready!"
                    self.log("All done! Your personal model is ready.")
            except Exception as e:
                self.train_status = f"error: {e}"
                self.log(f"ERROR: {e}")
            finally:
                with self.lock:
                    self.train_running = False

        threading.Thread(target=run, daemon=True).start()

    def launch_enroll(self, speaker: str) -> str:
        speaker = re.sub(r"[^a-z0-9]+", "", speaker.lower())
        if not speaker:
            raise RuntimeError("Enter a speaker name (or sign in with your access code) first.")
        config.save({"speaker_name": speaker})
        old = self.procs.get("enroll")
        if old and old.poll() is None:
            if getattr(self, "_enroll_speaker", "") == speaker:
                _wait_for_port(8771, old, "Voice setup", timeout=10.0)
                return "http://127.0.0.1:8771/"
            old.terminate()
            try:
                old.wait(timeout=2)
            except Exception:
                pass
        cmd = [sys.executable, "-m", "silently.enroll.enroll", speaker, "--no-browser"]
        if self.fake:
            cmd.append("--fake")
        proc = subprocess.Popen(cmd)
        self.procs["enroll"] = proc
        self._enroll_speaker = speaker
        _wait_for_port(8771, proc, "Voice setup", timeout=18.0)
        return "http://127.0.0.1:8771/"

    def launch_live(self) -> str:
        old = self.procs.get("live")
        if old and old.poll() is None:
            _wait_for_port(8790, old, "Silently live app", timeout=10.0)
            return "http://127.0.0.1:8790/"
        cfg = config.load()
        if cfg.get("mode") == "cloud":
            rec_url, tok = config.active_endpoint(cfg)
            if not rec_url or not tok:
                raise RuntimeError("Configure and verify your Silently Cloud access code first.")
            cmd = [sys.executable, "-m", "silently.demo.web", "--url", rec_url, "--token", tok, "--no-browser"]
        else:
            cmd = [sys.executable, "-m", "silently.demo.runner", "--no-browser"]
        if self.fake:
            cmd.append("--fake")
        proc = subprocess.Popen(cmd)
        self.procs["live"] = proc
        _wait_for_port(8790, proc, "Silently live app", timeout=18.0)
        return "http://127.0.0.1:8790/"

    def start_mic(self, device: str = "", monitor: bool = False, hw_gain: int = 40) -> dict:
        self.stop_mic()
        dev = mic.resolve_device(device, monitor=monitor)
        bridge = mic.MicBridge(device=dev, hw_gain=hw_gain, fake=self.fake)
        bridge.start()
        self.mic_bridge = bridge
        self.mic_device_name = dev["name"]
        return self.mic_status()

    def stop_mic(self) -> dict:
        if self.mic_bridge is not None:
            self.mic_bridge.stop()
            self.mic_bridge = None
            self.mic_device_name = ""
        return self.mic_status()

    def mic_status(self) -> dict:
        b = self.mic_bridge
        running = b is not None and not b.error
        return {
            "running": running,
            "device": self.mic_device_name if running else "",
            "rms_dbfs": round(b.rms_dbfs, 1) if b else -120.0,
            "error": b.error if b else "",
        }

    def shutdown(self):
        self.stop_mic()
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()


def serve_setup(port: int = 8780, open_browser: bool = True, fake: bool = False):
    hub = HubState(fake=fake)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost"}
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_json(self, obj: dict, code: int = 200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_local(self, require_json: bool = False) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                self.send_json({"error": "Forbidden host"}, 403)
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in allowed_origins:
                self.send_json({"error": "Forbidden origin"}, 403)
                return False
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site and sec_site not in ("same-origin", "same-site", "none"):
                self.send_json({"error": "Cross-site request blocked"}, 403)
                return False
            if require_json:
                ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ct != "application/json":
                    self.send_json({"error": "Content-Type must be application/json"}, 415)
                    return False
            return True

        def read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            if n < 0 or n > 1024 * 1024:
                raise ValueError("Invalid Content-Length")
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        def do_GET(self):
            if not self._check_local(require_json=False):
                return
            parsed = urlsplit(self.path)
            if parsed.path in ("/", "/setup"):
                body = open(SETUP_HTML, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/state":
                cfg = config.load()
                cs = None
                if cfg.get("mode") == "cloud" and cfg.get("cloud_url") and cfg.get("cloud_token"):
                    try:
                        cs = cloud_status(cfg["cloud_url"], cfg["cloud_token"], timeout=6)
                    except Exception as e:
                        cs = {"error": str(e)}
                n_takes, summary = count_takes(cfg.get("speaker_name", ""))
                self.send_json({
                    "config": _public_config(cfg),
                    "cloud_status": cs,
                    "takes_count": n_takes,
                    "takes_summary": summary,
                    "train_log": "\n".join(hub.train_lines),
                })
                return
            if parsed.path == "/api/takes":
                spk = parse_qs(parsed.query).get("speaker", [""])[0]
                n, summary = count_takes(spk)
                self.send_json({"count": n, "summary": summary})
                return
            if parsed.path == "/api/train/status":
                self.send_json({"running": hub.train_running, "status": hub.train_status, "log": "\n".join(hub.train_lines)})
                return
            if parsed.path == "/api/band/detect":
                qs = parse_qs(parsed.query)
                scan_ble = qs.get("ble", ["1"])[0] not in ("0", "false", "no")
                self.send_json(detect_band(scan_ble=scan_ble))
                return
            if parsed.path == "/api/mic/devices":
                devs = mic.list_output_devices()
                cable = mic.find_virtual_cable()
                self.send_json({
                    "devices": devs,
                    "virtual_index": cable["index"] if cable else None,
                    "platform": sys.platform,
                    "status": hub.mic_status(),
                })
                return
            self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._check_local(require_json=True):
                return
            path = urlsplit(self.path).path
            try:
                body = self.read_json()
                if path == "/api/config":
                    if not isinstance(body, dict):
                        self.send_json({"error": "Invalid JSON body"}, 400)
                        return
                    if "cloud_url" in body and body["cloud_url"]:
                        cu = str(body["cloud_url"]).strip()
                        parsed_cu = urlsplit(cu)
                        valid_cu = (
                            (parsed_cu.scheme == "https" and bool(parsed_cu.hostname))
                            or (parsed_cu.scheme == "http" and parsed_cu.hostname in ("127.0.0.1", "localhost"))
                        )
                        if not valid_cu:
                            self.send_json({"error": "Cloud URL must use https:// (or http://localhost for local dev)."}, 400)
                            return
                    if body.get("anthropic_key"):
                        _write_env_key("ANTHROPIC_API_KEY", body["anthropic_key"])
                    existing = config.load()
                    merged = dict(existing)
                    for k, v in body.items():
                        if k in config.DEFAULTS:
                            merged[k] = v.rstrip("/") if k == "cloud_url" and isinstance(v, str) else v

                    # Verify cloud credentials BEFORE persisting a new token so bad codes never overwrite good ones
                    verifying_new_token = bool(body.get("cloud_token"))
                    cs = None
                    if merged.get("mode") == "cloud" and merged.get("cloud_url") and merged.get("cloud_token"):
                        try:
                            cs = cloud_status(merged["cloud_url"], merged["cloud_token"], timeout=8)
                        except Exception as e:
                            cs = {"error": str(e)}
                    if verifying_new_token and (not cs or cs.get("error")):
                        self.send_json({"config": _public_config(existing), "cloud_status": cs})
                        return

                    updates = dict(body)
                    if cs and not cs.get("error") and cs.get("speaker_id"):
                        updates["speaker_name"] = cs["speaker_id"]
                    cfg = config.save(updates)
                    self.send_json({"config": _public_config(cfg), "cloud_status": cs})
                    return
                if path == "/api/launch/enroll":
                    url = hub.launch_enroll(body.get("speaker", ""))
                    self.send_json({"url": url})
                    return
                if path == "/api/train":
                    hub.start_training(body.get("speaker", ""), bool(body.get("consent")), body.get("recipe", "fast"))
                    self.send_json({"ok": True})
                    return
                if path == "/api/launch/live":
                    url = hub.launch_live()
                    self.send_json({"url": url})
                    return
                if path == "/api/mic/start":
                    st = hub.start_mic(
                        device=str(body.get("device", "")),
                        monitor=bool(body.get("monitor", False)),
                        hw_gain=int(body.get("hw_gain", 40)),
                    )
                    self.send_json(st)
                    return
                if path == "/api/mic/stop":
                    self.send_json(hub.stop_mic())
                    return
                self.send_json({"error": "not found"}, 404)
            except (Exception, SystemExit) as e:
                self.send_json({"error": str(e)}, 400)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}/"
    print(f"Silently Setup Hub: {url}  (Ctrl+C to quit)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.shutdown()
        srv.server_close()
