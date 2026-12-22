"""Unified local Setup, Enrollment, and Training hub for Silently (`silently setup`)."""

import csv
import ctypes
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from silently import board, config, mic
from silently.demo.client import cloud_status, cloud_upload_enrollment
from silently.desktop.typer_service import DesktopBridge
from silently.desktop.updater import UpdateManager
from silently.paths import ASSETS_DIR, IS_FROZEN, LOGS_DIR, PACKAGE_DIR, ROOT, RUNS_DIR, STATIC_DIR, TAKES_DIR, default_user_root
from silently.train import speaker_data

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

SETUP_HTML = os.path.join(STATIC_DIR, "setup.html")

_JOB_LOCK = threading.Lock()
_JOB_HANDLE = None


def _get_win32_job():
    global _JOB_HANDLE
    if sys.platform != "win32":
        return None
    with _JOB_LOCK:
        if _JOB_HANDLE is not None:
            return _JOB_HANDLE
        try:
            from ctypes import wintypes

            class _BASIC_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _EXTENDED_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BASIC_LIMIT),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            job = k32.CreateJobObjectW(None, None)
            if not job:
                return None
            info = _EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0800  # KILL_ON_JOB_CLOSE | BREAKAWAY_OK
            ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                info.BasicLimitInformation.LimitFlags = 0x2000
                ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                k32.CloseHandle(job)
                return None
            _JOB_HANDLE = job
            return _JOB_HANDLE
        except Exception:
            return None


def assign_process_to_job(proc_handle_or_popen) -> bool:
    """Attach a child process to the process-wide Win32 Job Object so it dies if the parent crashes."""
    if sys.platform != "win32" or proc_handle_or_popen is None:
        return False
    job = _get_win32_job()
    if not job:
        return False
    handle = getattr(proc_handle_or_popen, "_handle", proc_handle_or_popen)
    if not handle:
        return False
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        return bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(handle))))
    except Exception:
        return False


def _worker_cmd(module_name: str, *args: str) -> list[str]:
    frozen_exe = os.environ.get("SILENTLY_FROZEN_EXE")
    if getattr(sys, "frozen", False) or frozen_exe:
        return [frozen_exe or sys.executable, "--worker", module_name, *args]
    return [sys.executable, "-m", module_name, *args]


def _popen_worker(cmd: list[str], log_name: str, env: dict | None = None) -> subprocess.Popen:
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, f"{log_name}.log")
    log_f = open(log_path, "a", encoding="utf-8")
    worker_env = dict(env if env is not None else os.environ)
    worker_env["SILENTLY_WORKER_LOG"] = log_path
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_f,
        "stderr": subprocess.STDOUT,
        "env": worker_env,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    finally:
        log_f.close()
    assign_process_to_job(proc)
    return proc


def _safe_usb_port() -> tuple[str, str]:
    """Return (app_port, bootloader_port) without calling sys.exit."""
    app_port = ""
    boot_port = ""
    try:
        from serial.tools import list_ports

        for p in list_ports.comports():
            if p.vid == board.SEEED_VID and p.pid == board.BOOTLOADER_PID and not boot_port:
                boot_port = p.device
    except Exception:
        pass
    if not boot_port:
        try:
            app_port = board.find_port() or ""
        except (Exception, SystemExit):
            app_port = ""
    return app_port, boot_port


def detect_band(scan_ble: bool = True) -> dict:
    """Detect a Silently band over Bluetooth LE and USB serial without swallowing OS BLE errors."""
    usb_port, boot_port = _safe_usb_port()
    ble_bands: list[dict] = []
    err_code = ""
    err_msg = ""

    if scan_ble:
        try:
            ble_bands = board.scan_ble_bands(timeout=2.5)
        except Exception as e:
            err_code, err_msg = board.classify_ble_error(e)
            if not err_msg:
                err_msg = str(e)

    if ble_bands:
        cfg = config.load()
        paired_addr = str(cfg.get("ble_address") or "").strip().lower()
        chosen = ble_bands[0]
        if paired_addr:
            for item in ble_bands:
                if str(item.get("address") or "").strip().lower() == paired_addr:
                    chosen = item
                    break
        ble_addr = str(chosen.get("address") or "")
        return {
            "found": True,
            "link": "ble",
            "port": usb_port,
            "ble_address": ble_addr,
            "bands": ble_bands,
            "detail": ble_addr,
            "label": "Band ready · Bluetooth",
            "error_code": "",
            "error": "",
        }

    if usb_port:
        return {
            "found": True,
            "link": "usb",
            "port": usb_port,
            "ble_address": "",
            "bands": [],
            "detail": usb_port,
            "label": f"Band plugged in · USB ({usb_port})",
            "error_code": err_code,
            "error": err_msg,
        }

    if boot_port:
        return {
            "found": False,
            "link": "bootloader",
            "port": boot_port,
            "ble_address": "",
            "bands": [],
            "detail": boot_port,
            "label": f"Band in USB upload mode ({boot_port})",
            "error_code": err_code,
            "error": err_msg,
        }

    return {
        "found": False,
        "link": "",
        "port": "",
        "ble_address": "",
        "bands": [],
        "detail": "",
        "label": "Find band",
        "error_code": err_code,
        "error": err_msg,
    }


_ENROLL_PACK_SUFFIXES = ("-open", "-extra", "-wild", "-code", "-custom")


def _all_enroll_counts() -> dict[str, int]:
    manifest = os.path.join(TAKES_DIR, "manifest.tsv")
    if not os.path.exists(manifest):
        return {}
    by_speaker: dict[str, set[tuple[str, str]]] = {}
    fallback_rows: dict[str, int] = {}
    with open(manifest, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("kind") != "take":
                continue
            label = str(r.get("label") or "")
            for sfx in _ENROLL_PACK_SUFFIXES:
                if label.endswith(sfx):
                    spk = label[:-len(sfx)]
                    if not spk:
                        break
                    prompt = str(r.get("prompt") or "").strip()
                    if prompt:
                        by_speaker.setdefault(spk, set()).add((sfx, prompt))
                    else:
                        fallback_rows[spk] = fallback_rows.get(spk, 0) + 1
                    break
    all_speakers = set(by_speaker.keys()) | set(fallback_rows.keys())
    return {spk: len(by_speaker.get(spk, ())) + fallback_rows.get(spk, 0) for spk in all_speakers}


def _enroll_count(speaker: str) -> int:
    """Count all recorded training sentences across open/extra/wild/code/custom packs for a speaker."""
    spk = re.sub(r"[^a-z0-9]+", "", str(speaker or "").lower())
    if not spk:
        return 0
    return _all_enroll_counts().get(spk, 0)


def count_takes(speaker: str) -> tuple[int, str]:
    manifest = os.path.join(TAKES_DIR, "manifest.tsv")
    if not os.path.exists(manifest):
        return 0, "No recordings saved yet."
    counts = _all_enroll_counts()
    spk_clean = re.sub(r"[^a-z0-9]+", "", str(speaker or "").lower())
    if spk_clean and spk_clean in counts:
        n = counts[spk_clean]
        return n, f"{spk_clean}: {n} sentences recorded locally."
    if speaker and speaker in counts:
        n = counts[speaker]
        return n, f"{speaker}: {n} sentences recorded locally."
    if counts:
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        return 0, f"Recorded speakers on this machine: {summary}"
    return 0, "No voice training recordings found yet."


def _write_env_key(name: str, value: str):
    clean = str(value).replace("\r", "").replace("\n", "").strip()
    os.environ[name] = clean
    env_path = os.path.join(default_user_root() if IS_FROZEN else ROOT, ".env")
    os.makedirs(os.path.dirname(env_path), exist_ok=True)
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
    tmp = env_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    if os.name != "nt":
        os.chmod(tmp, 0o600)
    os.replace(tmp, env_path)


def _clean_headline(raw: str) -> str:
    """Strip JSON blobs, raw port numbers, and exit-code clutter from user-facing error headlines."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"\s*\{[^{}]*\}\s*", " ", s)
    s = re.sub(r"\b(?:on|at)\s+port\s+\d+\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(exit(?:\s+code)?\s*-?\d+\)", "", s, flags=re.IGNORECASE)
    s = " ".join(s.split()).strip(" :-")
    return s


def _extract_worker_error(
    log_name: str,
    label: str,
    port: int,
    code: int | None,
    timed_out: bool,
    log_offset: int = 0,
) -> str:
    lines: list[str] = []
    if log_name:
        log_path = os.path.join(LOGS_DIR, f"{log_name}.log")
        if os.path.exists(log_path):
            try:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    if log_offset > 0:
                        f.seek(0, os.SEEK_END)
                        if f.tell() >= log_offset:
                            f.seek(log_offset)
                        else:
                            f.seek(0)
                    raw_lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
                lines = raw_lines[-20:]
            except Exception:
                lines = []

    for ln in reversed(lines):
        low = ln.lower()
        if ("bluetooth" in low and any(k in low for k in ("not authorized", "unauthorized", "permission is denied"))) or "cbmanagerstateunauthorized" in low:
            return "Bluetooth permission is denied for Silently. Enable it in System Settings > Privacy & Security > Bluetooth, then try again."
        if any(k in low for k in ("bluetooth is turned off", "powered off", "powered_off", "no powered bluetooth", "not powered on")):
            if sys.platform == "darwin":
                return "Bluetooth is turned off on this Mac. Turn it on in System Settings > Bluetooth, or plug the band in over USB-C."
            if sys.platform == "win32":
                return "Bluetooth is turned off on this computer. Turn it on in Settings > Bluetooth & devices, or plug the band in over USB-C."
            return "Bluetooth is turned off. Turn Bluetooth on or plug the band in over USB-C."
        if "pdm=err" in low or "band microphone error" in low:
            return "Band microphone error detected. Try restarting your band or reconnecting over USB-C."
        if any(k in low for k in ("http 402", "402 payment", "insufficient credit", "out of credit", "payment required")):
            return "Your Silently Cloud credit balance is empty. Top up credits in Account & Credits to continue."
        if any(k in low for k in ("invalid access code", "invalid token", "http 401", "401 unauthorized", "access code was not recognized")):
            return "Your Silently Cloud access code was not recognized. Check your access code in Setup."
        if "couldn't find" in low and "bluetooth" in low:
            return "Could not find your Silently band over Bluetooth. Make sure it is charged and nearby, or plug it in over USB-C."
        if "upload mode" in low or "xiao-sense" in low:
            return "Your band is in USB firmware-upload mode. Unplug USB-C for 3 seconds and plug it back in."
        if "in use by another" in low or "access is denied" in low:
            return "Your band is already connected in another window. Close the other session and try again."
        if "board not found" in low:
            return "Band not found over USB. Plug it in with a data-capable USB-C cable or connect over Bluetooth."
        if "need --url" in low:
            return "Configure your Silently Cloud access code or self-hosted endpoint in Setup first."

    for ln in reversed(lines):
        low = ln.lower()
        if (
            "looking for the band over bluetooth" in low
            or low.startswith("traceback")
            or low.startswith("file ")
            or (ln.startswith("{") and ln.endswith("}"))
        ):
            continue
        for prefix in ("RuntimeError:", "SystemExit:", "OSError:", "ValueError:"):
            if ln.startswith(prefix):
                msg = _clean_headline(ln[len(prefix):])
                if msg:
                    return msg
        cleaned = _clean_headline(ln)
        if cleaned:
            return cleaned

    if timed_out:
        return f"Timed out starting {label}. Make sure your band is charged and nearby, then try again."
    return f"{label} could not start. Make sure your band is charged and nearby, then try again."


def _wait_for_port(
    port: int,
    proc: subprocess.Popen,
    label: str,
    timeout: float = 22.0,
    log_name: str = "",
    log_offset: int = 0,
):
    """Wait until a launched local subprocess binds its TCP port or exits early."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(_extract_worker_error(log_name, label, port, code, timed_out=False, log_offset=log_offset))
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return
        except OSError:
            time.sleep(0.2)

    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
        except Exception:
            pass
    raise RuntimeError(_extract_worker_error(log_name, label, port, proc.poll(), timed_out=True, log_offset=log_offset))


def _has_soniox_key() -> bool:
    try:
        from silently.keys import key
        return bool(key("SONIOX_API_KEY", required=False))
    except Exception:
        return False


def _public_config(cfg: dict) -> dict:
    """Return config dict safe for local UI JSON responses (never includes plaintext keys/tokens)."""
    safe = dict(cfg)
    tok = safe.pop("cloud_token", "")
    safe["has_cloud_token"] = bool(tok)
    has_fast, fast_src = config.has_fast_stt(cfg)
    safe["has_fast_stt"] = bool(has_fast)
    safe["fast_stt_source"] = fast_src if has_fast else ""
    safe["has_soniox_key"] = _has_soniox_key()
    safe["custom_cloud_url"] = (
        cfg.get("cloud_url", "")
        if cfg.get("cloud_url", "") and cfg.get("cloud_url", "") != config.DEFAULTS["cloud_url"]
        else ""
    )
    return safe


class HubState:
    def __init__(self, fake: bool = False, is_desktop: bool = False, on_show_window=None):
        self.fake = fake
        self.is_desktop = is_desktop
        self.on_show_window = on_show_window
        self.setup_port: int = 8780
        self.train_running = False
        self.train_status = "idle"
        self.train_lines: list[str] = []
        self.lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self.procs: dict[str, subprocess.Popen] = {}
        self._enroll_speaker = ""
        self._live_engine = ""
        self._live_style = ""
        self._extra_own_pid_fns: list = []
        self._quit_fns: list = []
        self._last_cloud_status: dict | None = None
        self.mic_bridge: mic.MicBridge | None = None
        self.mic_device_name: str = ""
        self.desktop_bridge = DesktopBridge(live_port=8790, own_pids_provider=self._own_pids)
        self.updater = UpdateManager(
            before_install=self.prepare_for_update,
            request_quit=self._trigger_quit,
            can_install=lambda: "Wait for model training upload to finish before restarting." if self.train_running else None,
            setup_port_fn=lambda: self.setup_port,
        )
        if self.is_desktop:
            self.desktop_bridge.start()
            if os.environ.get("SILENTLY_DISABLE_AUTO_UPDATE_CHECK") != "1":
                self.updater.start_background()

    def register_quit_fn(self, fn) -> None:
        with self.lock:
            if fn not in self._quit_fns:
                self._quit_fns.append(fn)

    def _trigger_quit(self) -> None:
        with self.lock:
            fns = list(self._quit_fns)
        for fn in fns:
            try:
                fn()
            except Exception:
                pass

    def prepare_for_update(self) -> None:
        with self._lifecycle_lock:
            self.stop_mic()
            self.stop_enroll()
            self.stop_live()
            self.desktop_bridge.stop()

    def register_own_pid_fn(self, fn) -> None:
        with self.lock:
            if fn not in self._extra_own_pid_fns:
                self._extra_own_pid_fns.append(fn)

    def _own_pids(self) -> set[int]:
        pids = {os.getpid()}
        with self.lock:
            procs = list(self.procs.values())
            extra_fns = list(self._extra_own_pid_fns)
        for p in procs:
            if p.poll() is None:
                pids.add(p.pid)
        for fn in extra_fns:
            try:
                res = fn()
                if isinstance(res, int):
                    if res > 0:
                        pids.add(res)
                elif res:
                    for item in res:
                        if item:
                            pids.add(int(item))
            except Exception:
                pass
        return pids

    def fetch_cloud_status(self, cfg: dict, timeout: float = 6.0) -> dict | None:
        if cfg.get("mode") == "cloud" and cfg.get("cloud_url") and cfg.get("cloud_token"):
            try:
                cs = cloud_status(cfg["cloud_url"], cfg["cloud_token"], timeout=timeout)
            except Exception as e:
                cs = {"error": str(e)}
            with self.lock:
                self._last_cloud_status = cs
            return cs
        with self.lock:
            self._last_cloud_status = None
        return None

    def is_live_running(self) -> bool:
        with self.lock:
            p = self.procs.get("live")
        return p is not None and p.poll() is None

    def is_enroll_running(self) -> bool:
        with self.lock:
            p = self.procs.get("enroll")
        return p is not None and p.poll() is None

    def _stop_proc(self, key: str) -> None:
        with self.lock:
            proc = self.procs.pop(key, None)
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass

    def stop_live(self) -> None:
        with self._lifecycle_lock:
            with self.lock:
                proc = self.procs.get("live")
            if proc is not None and proc.poll() is None:
                if self.desktop_bridge._is_connected():
                    self.desktop_bridge._send_ws({"type": "quit"})
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8790/__shutdown",
                        headers={"Host": "127.0.0.1:8790", "X-Silently-Shutdown": "1"},
                        method="GET",
                    )
                    with urllib.request.urlopen(req, timeout=1.5) as resp:
                        resp.read()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    pass
                except Exception:
                    pass
            self._stop_proc("live")
            with self.lock:
                self._live_engine = ""
                self._live_style = ""

    def stop_enroll(self) -> None:
        with self._lifecycle_lock:
            with self.lock:
                proc = self.procs.get("enroll")
            if proc is not None and proc.poll() is None:
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8771/shutdown",
                        data=b"{}",
                        headers={"Content-Type": "application/json", "Host": "127.0.0.1:8771"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=1.5) as resp:
                        resp.read()
                    proc.wait(timeout=8.0)
                except Exception:
                    pass
            self._stop_proc("enroll")
            self._enroll_speaker = ""

    def log(self, msg: str):
        with self.lock:
            self.train_lines.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            self.train_lines = self.train_lines[-200:]

    def start_training(self, speaker: str, consent: bool, recipe: str = "default"):
        speaker = re.sub(r"[^a-z0-9]+", "", speaker.lower())
        n_open, _ = count_takes(speaker)
        if n_open == 0:
            raise ValueError("Record sentences in Voice Training before training your personal model.")

        with self.lock:
            if self.train_running:
                raise RuntimeError("A training job is already running.")
            self.train_running = True
            self.train_status = "packing"
            self.train_lines = []

        cfg = config.load()
        if consent:
            config.save({"speaker_name": speaker, "consent_enrollment": True, "consent_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

        def run():
            try:
                self.log(f"Packing local enrollment recordings for '{speaker}'...")
                speaker_data.main(speaker)
                npz_path = os.path.join(RUNS_DIR, "lab", f"data-{speaker}.npz")
                if not os.path.exists(npz_path):
                    self.log(f"Expected dataset not created: {npz_path}")
                    raise RuntimeError("Could not prepare your recordings for training. Open the technical log below for details.")
                size_mb = os.path.getsize(npz_path) / (1024 * 1024)
                self.log(f"Packed {npz_path} ({size_mb:.1f} MB).")

                if cfg.get("mode") == "cloud":
                    if not cfg.get("cloud_url") or not cfg.get("cloud_token"):
                        raise RuntimeError("Configure your Silently Cloud access code first.")
                    self.train_status = "uploading"
                    self.log("Uploading consented enrollment dataset to Silently Cloud..." if consent else "Uploading enrollment dataset for private training on Silently Cloud...")
                    res = cloud_upload_enrollment(cfg["cloud_url"], cfg["cloud_token"], speaker, npz_path, consent=consent)
                    self.log(f"Upload complete! Cloud training started: {json.dumps(res)}")
                    self.train_status = "training on cloud"
                    # Poll status briefly so user sees progress
                    for _ in range(180):
                        time.sleep(10)
                        st = cloud_status(cfg["cloud_url"], cfg["cloud_token"])
                        ts = st.get("training_status", "")
                        self.log(f"Cloud status: {ts} (ready={st.get('ready')})")
                        if st.get("ready") or ts in ("completed", "failed"):
                            if st.get("ready"):
                                self.train_status = "ready!"
                            elif ts == "failed":
                                self.train_status = "error: Cloud training could not finish. Open the technical log below for details."
                            else:
                                self.train_status = f"cloud: {ts}"
                            break
                else:
                    spec = os.path.join(PACKAGE_DIR, "train", "specs", "default_ensemble.txt")
                    modal_train = os.path.join(PACKAGE_DIR, "train", "modal_train.py")
                    prefix = f"{speaker}-"
                    base_tags = ["v3", "v2", "ctc", "v3s1", "v2s1", "ctcs1", "v3aug", "v2s2"]
                    tags = ",".join(f"{prefix}{t}" for t in base_tags)
                    for step_name, user_stage, cmd in (
                        ("Upload dataset to Modal", "uploading", [sys.executable, "-m", "modal", "run", f"{modal_train}::upload", "--name", speaker]),
                        ("Train models on Modal GPUs", "training", [sys.executable, "-m", "modal", "run", f"{modal_train}::runs", "--data", speaker, "--spec", spec, "--prefix", prefix]),
                    ):
                        self.train_status = user_stage
                        self.log(step_name + "...")
                        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                        for line in p.stdout:
                            self.log(line.rstrip())
                        if p.wait() != 0:
                            self.log(f"{step_name} failed (exit {p.returncode})")
                            raise RuntimeError("Training could not finish. Open the technical log below for details.")
                    self.train_status = "publishing"
                    self.log(f"Publishing models ({tags}) to silently-models volume...")
                    p = subprocess.run([sys.executable, "-m", "modal", "run", f"{modal_train}::publish", "--tags", tags],
                                       capture_output=True, text=True, encoding="utf-8", errors="replace")
                    self.log((p.stdout + p.stderr).strip())
                    if p.returncode != 0:
                        self.log(f"Model publish failed (exit {p.returncode})")
                        raise RuntimeError("Could not publish your trained model. Open the technical log below for details.")
                    config.save({"self_hosted_tags": tags})
                    self.train_status = "ready!"
                    self.log("All done! Your personal model is ready.")
            except Exception as e:
                self.log(f"ERROR: {e}")
                msg = str(e).strip()
                low = msg.lower()
                if any(k in low for k in ("modal", "exit ", os.sep, "/", "\\", ".npz", "traceback", "errno")):
                    user_msg = "Training could not finish. Open the technical log below for details."
                else:
                    user_msg = msg or "Training could not finish. Open the technical log below for details."
                self.train_status = f"error: {user_msg}"
            finally:
                with self.lock:
                    self.train_running = False

        threading.Thread(target=run, daemon=True).start()

    def _mode_url(self, port: int) -> str:
        if self.is_desktop:
            return f"http://127.0.0.1:{port}/?desktop=1&setup_port={self.setup_port}"
        return f"http://127.0.0.1:{port}/"

    def _link_args(self, cfg: dict) -> list[str]:
        if self.fake:
            return []
        ble_addr = str(cfg.get("ble_address") or "").strip()
        usb_port, _ = _safe_usb_port()
        if usb_port and not ble_addr:
            return ["--link", "usb"]
        if ble_addr:
            return ["--ble-address", ble_addr]
        return []

    def _resolve_engine(self, requested: str | None, cfg: dict) -> str:
        eng = str(requested or cfg.get("recognition_engine") or "auto").strip().lower()
        if eng in ("fast", "personal"):
            return eng
        # Resolve "auto": personal if personal model is ready, else fast
        mode = cfg.get("mode", "cloud")
        if mode == "cloud":
            with self.lock:
                cs = self._last_cloud_status
            if cs is None and cfg.get("cloud_url") and cfg.get("cloud_token"):
                cs = self.fetch_cloud_status(cfg, timeout=4.0)
            if isinstance(cs, dict) and cs.get("ready"):
                return "personal"
            return "fast"
        if cfg.get("self_hosted_url") or cfg.get("self_hosted_tags"):
            return "personal"
        return "fast"

    def launch_enroll(
        self,
        speaker: str,
        speech_style: str | None = None,
        gain: int | None = None,
        target: int | None = None,
        pack: str | None = None,
    ) -> str:
        with self._lifecycle_lock:
            cfg = config.load()
            speaker = re.sub(r"[^a-z0-9]+", "", str(speaker or cfg.get("speaker_name") or "").lower())
            if not speaker:
                raise RuntimeError("Enter a speaker name (or sign in with your access code) first.")
            style = str(speech_style or cfg.get("speech_style") or "whisper").strip().lower()
            if style not in config.SPEECH_STYLES:
                style = "whisper"
            g = max(0, min(80, int(gain if gain is not None else cfg.get("hw_gain", 40))))
            config.save({"speaker_name": speaker, "speech_style": style, "hw_gain": g})
            self.stop_mic()
            self.stop_live()
            with self.lock:
                old = self.procs.get("enroll")
                same_speaker = getattr(self, "_enroll_speaker", "") == speaker
            already_running = False
            if old and old.poll() is None:
                if same_speaker:
                    _wait_for_port(8771, old, "Voice Training", timeout=10.0, log_name="enroll")
                    already_running = True
                else:
                    self.stop_enroll()
            if not already_running:
                args = [speaker, "--speech-style", style, "--gain", str(g), "--no-browser"]
                args.extend(self._link_args(cfg))
                if self.fake:
                    args.append("--fake")
                log_path = os.path.join(LOGS_DIR, "enroll.log")
                log_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
                proc = _popen_worker(_worker_cmd("silently.enroll.enroll", *args), "enroll")
                with self.lock:
                    self.procs["enroll"] = proc
                    self._enroll_speaker = speaker
                try:
                    _wait_for_port(8771, proc, "Voice Training", timeout=22.0, log_name="enroll", log_offset=log_offset)
                except Exception:
                    with self.lock:
                        if self.procs.get("enroll") is proc:
                            self.procs.pop("enroll", None)
                            self._enroll_speaker = ""
                    raise
            enroll_cfg: dict = {}
            if target is not None:
                try:
                    enroll_cfg["target"] = int(target)
                except (TypeError, ValueError):
                    pass
            if pack:
                enroll_cfg["pack"] = str(pack).strip().lower()
            if speech_style:
                enroll_cfg["speech_style"] = style
            if gain is not None:
                enroll_cfg["gain"] = g
            if enroll_cfg:
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8771/config",
                        data=json.dumps(enroll_cfg).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Host": "127.0.0.1:8771"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        resp.read()
                except Exception:
                    pass
            return self._mode_url(8771)

    def launch_live(
        self,
        engine: str | None = None,
        speech_style: str | None = None,
        gain: int | None = None,
    ) -> str:
        with self._lifecycle_lock:
            cfg = config.load()
            resolved_engine = self._resolve_engine(engine, cfg)
            style = str(speech_style or cfg.get("speech_style") or "whisper").strip().lower()
            if style not in config.SPEECH_STYLES:
                style = "whisper"
            g = max(0, min(80, int(gain if gain is not None else cfg.get("hw_gain", 40))))

            if resolved_engine == "fast":
                ok_fast, _reason = config.has_fast_stt(cfg)
                if not ok_fast:
                    raise RuntimeError(
                        "Fast Mode needs a Silently Cloud access code (enter it in Setup) or a Soniox key in Advanced settings."
                    )
            elif resolved_engine == "personal":
                if cfg.get("mode", "cloud") == "cloud":
                    rec_url, tok = config.active_endpoint(cfg)
                    if not rec_url or not tok:
                        raise RuntimeError("Configure and verify your Silently Cloud access code first.")
                elif not str(cfg.get("self_hosted_url") or "").strip() and not str(cfg.get("self_hosted_tags") or "").strip():
                    raise RuntimeError("Train your personal voice model first to use Personal Mode.")

            with self.lock:
                old = self.procs.get("live")
                cur_engine = self._live_engine
                cur_style = self._live_style
            if old and old.poll() is None:
                _wait_for_port(8790, old, "Silently live app", timeout=10.0, log_name="live")
                if self.desktop_bridge.connected:
                    cur_st = self.desktop_bridge.status()
                    if cur_st.get("engine") != resolved_engine:
                        self.desktop_bridge.send_ws({"type": "set_engine", "engine": resolved_engine})
                    if speech_style is not None and cur_st.get("speech_style") != style:
                        self.desktop_bridge.send_ws({"type": "set_speech_style", "speech_style": style})
                    if gain is not None:
                        self.desktop_bridge.send_ws({"type": "set_gain", "gain": g})
                    with self.lock:
                        self._live_engine = resolved_engine
                        if speech_style is not None:
                            self._live_style = style
                    return self._mode_url(8790)
                engine_differs = bool(cur_engine and cur_engine != resolved_engine)
                style_differs = bool(speech_style is not None and cur_style and cur_style != style)
                if not engine_differs and not style_differs:
                    return self._mode_url(8790)
                self.stop_live()

            mode = cfg.get("mode", "cloud")
            worker_env = None
            link_args = self._link_args(cfg)

            if resolved_engine == "fast":
                args = ["--engine", "fast", "--speech-style", style, "--gain", str(g), "--no-browser"]
                rec_url, tok = config.active_endpoint(cfg)
                if mode == "cloud" and rec_url and tok:
                    args.extend(["--url", rec_url])
                    worker_env = {**os.environ, "SILENTLY_TOKEN": tok}
                args.extend(link_args)
                if self.fake:
                    args.append("--fake")
                cmd = _worker_cmd("silently.demo.web", *args)
            elif mode == "cloud":
                rec_url, tok = config.active_endpoint(cfg)
                if not rec_url or not tok:
                    raise RuntimeError("Configure and verify your Silently Cloud access code first.")
                args = [
                    "--url", rec_url,
                    "--engine", "personal",
                    "--speech-style", style,
                    "--gain", str(g),
                    "--no-browser",
                ]
                args.extend(link_args)
                if self.fake:
                    args.append("--fake")
                cmd = _worker_cmd("silently.demo.web", *args)
                worker_env = {**os.environ, "SILENTLY_TOKEN": tok}
            else:
                self_url = str(cfg.get("self_hosted_url") or "").strip()
                args = [
                    "--engine", "personal",
                    "--speech-style", style,
                    "--gain", str(g),
                    "--no-browser",
                ]
                args.extend(link_args)
                if self.fake:
                    args.append("--fake")
                if self_url:
                    cmd = _worker_cmd("silently.demo.web", "--url", self_url, *args)
                else:
                    cmd = _worker_cmd("silently.demo.runner", *args)

            self.stop_mic()
            self.stop_enroll()

            log_path = os.path.join(LOGS_DIR, "live.log")
            log_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
            proc = _popen_worker(cmd, "live", env=worker_env)
            with self.lock:
                self.procs["live"] = proc
                self._live_engine = resolved_engine
                self._live_style = style
            try:
                _wait_for_port(8790, proc, "Silently live app", timeout=22.0, log_name="live", log_offset=log_offset)
            except Exception:
                with self.lock:
                    if self.procs.get("live") is proc:
                        self.procs.pop("live", None)
                        self._live_engine = ""
                        self._live_style = ""
                raise
            return self._mode_url(8790)

    def start_mic(self, device: str = "", monitor: bool = False, hw_gain: int | None = None) -> dict:
        with self._lifecycle_lock:
            cfg = config.load()
            g = max(0, min(80, int(hw_gain if hw_gain is not None else cfg.get("hw_gain", 40))))
            ble_addr = str(cfg.get("ble_address") or "").strip()
            usb_port, _ = _safe_usb_port()
            link = "usb" if (not self.fake and usb_port and not ble_addr) else "ble"
            self.stop_enroll()
            self.stop_live()
            self.stop_mic()
            dev = mic.resolve_device(device, monitor=monitor)
            bridge = mic.MicBridge(
                device=dev,
                hw_gain=g,
                link=link,
                port=usb_port if link == "usb" else None,
                fake=self.fake,
                ble_address=ble_addr,
            )
            bridge.start()
            self.mic_bridge = bridge
            self.mic_device_name = dev["name"]
            return self.mic_status()

    def stop_mic(self) -> dict:
        with self._lifecycle_lock:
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
            "hw_gain": b.hw_gain if b is not None else int(config.load().get("hw_gain", 40)),
            "rms_dbfs": round(b.rms_dbfs, 1) if b else -120.0,
            "error": b.error if b else "",
            "band": b.telemetry() if b is not None else {},
        }

    def active_band(self) -> dict:
        if self.is_live_running():
            live_band = self.desktop_bridge.status().get("band") or {}
            if live_band:
                return dict(live_band)
        b = self.mic_bridge
        if b is not None:
            return dict(b.telemetry() or {})
        return {}

    def set_band_gain(self, gain: int) -> dict:
        g = max(0, min(80, int(gain)))
        config.save({"hw_gain": g})
        applied_live = False
        if self.is_live_running() and self.desktop_bridge.connected:
            applied_live = bool(self.desktop_bridge.send_ws({"type": "set_gain", "gain": g}))
        elif self.mic_bridge is not None:
            self.mic_bridge.set_hw_gain(g)
            applied_live = True
        elif self.is_enroll_running():
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:8771/gain",
                    data=json.dumps({"gain": g}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Host": "127.0.0.1:8771"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    resp.read()
                applied_live = True
            except Exception:
                pass
        return {"ok": True, "gain": g, "applied_live": applied_live}

    def reboot_band(self) -> dict:
        with self._lifecycle_lock:
            if self.is_live_running() and self.desktop_bridge.connected:
                self.desktop_bridge.send_ws({"type": "reboot_band"})
                return {"ok": True, "message": "Restart command sent to your Silently band."}
            if self.mic_bridge is not None:
                self.mic_bridge.reboot_band()
                return {"ok": True, "message": "Restart command sent to your Silently band."}
            if self.is_enroll_running():
                self.stop_enroll()
            cfg = config.load()
            ble_addr = str(cfg.get("ble_address") or "").strip()
            usb_port, _ = _safe_usb_port()
            link = "usb" if (not self.fake and usb_port) else "ble"
            b = board.Board(
                port=usb_port if link == "usb" else None,
                fake=self.fake,
                link=link,
                address=ble_addr,
            )
            try:
                b.reboot()
                time.sleep(0.15)
            finally:
                b.close()
            return {"ok": True, "message": "Restart command sent to your Silently band."}

    def enter_band_dfu(self) -> dict:
        with self._lifecycle_lock:
            usb_port, boot_port = _safe_usb_port()
            if boot_port:
                return {
                    "ok": True,
                    "message": f"Band is already in USB firmware-upload mode ({boot_port}).",
                }
            if not usb_port and not self.fake:
                raise RuntimeError(
                    "Firmware upload mode (DFU) requires a USB-C data cable. Plug your band in over USB-C and try again."
                )
            self.stop_mic()
            self.stop_live()
            self.stop_enroll()
            b = board.Board(port=usb_port or None, fake=self.fake, link="usb")
            try:
                b.enter_dfu()
                time.sleep(0.15)
            finally:
                b.close()
            return {
                "ok": True,
                "message": "Band is rebooting into USB firmware-upload mode (the XIAO-SENSE drive will mount shortly).",
            }

    def desktop_status(self) -> dict:
        cfg = config.load()
        bridge_st = self.desktop_bridge.status()
        live_running = self.is_live_running()
        mic_st = self.mic_status()
        band = dict(bridge_st.get("band") or {}) if live_running else {}
        if not band and mic_st.get("running"):
            band = dict(mic_st.get("band") or {})
        has_fast, fast_src = config.has_fast_stt(cfg)
        engine = (
            bridge_st.get("engine")
            if (live_running and bridge_st.get("connected"))
            else cfg.get("recognition_engine", "auto")
        )
        speech_style = (
            bridge_st.get("speech_style")
            if (live_running and bridge_st.get("connected"))
            else cfg.get("speech_style", "whisper")
        )
        hw_gain = (
            int(band["gain"])
            if band.get("gain") is not None
            else (int(mic_st["hw_gain"]) if mic_st.get("running") else int(cfg.get("hw_gain", 40)))
        )
        band_id = str(band.get("id") or cfg.get("band_id") or "")
        res = {
            **bridge_st,
            "band": band,
            "engine": engine,
            "speech_style": speech_style,
            "hw_gain": hw_gain,
            "ble_address": str(band.get("ble_address") or cfg.get("ble_address") or ""),
            "band_id": band_id,
            "has_fast_stt": bool(has_fast),
            "fast_stt_source": fast_src if has_fast else "",
            "has_soniox_key": _has_soniox_key(),
            "speech_styles": config.SPEECH_STYLES,
            "live_running": live_running,
            "enroll_running": self.is_enroll_running(),
            "mic": mic_st,
            "is_frozen": IS_FROZEN,
            "setup_port": self.setup_port,
            "version": self.updater.current_version,
            "update": self.updater.status(),
        }
        if not live_running and mic_st.get("running"):
            rms = float(mic_st.get("rms_dbfs", -120.0))
            res["level"] = max(0.0, min(1.0, (rms + 55.0) / 45.0))
        return res

    def shutdown(self):
        with self._lifecycle_lock:
            self.updater.stop()
            self.desktop_bridge.stop()
            self.stop_mic()
            self.stop_live()
            self.stop_enroll()
            for key in list(self.procs.keys()):
                self._stop_proc(key)


def create_setup_server(
    port: int = 8780,
    fake: bool = False,
    is_desktop: bool = False,
    on_show_window=None,
) -> tuple[ThreadingHTTPServer, HubState]:
    hub = HubState(fake=fake, is_desktop=is_desktop, on_show_window=on_show_window)
    allowed_hosts: set[str] = set()
    allowed_origins: set[str] = set()
    silently_origins: set[str] = set()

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

        def _drain_small_body(self):
            if self.command == "POST":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if 0 < n <= 65536:
                    try:
                        self.rfile.read(n)
                    except Exception:
                        pass

        def _check_local(self, require_json: bool = False) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                self._drain_small_body()
                self.send_json({"error": "Forbidden host"}, 403)
                return False
            path = urlsplit(self.path).path
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            sec_mode = (self.headers.get("Sec-Fetch-Mode") or "").strip().lower()
            is_page_nav = self.command == "GET" and path in ("/", "/setup") and sec_mode == "navigate"

            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin:
                valid_o = (allowed_origins | silently_origins) if is_page_nav else allowed_origins
                if origin not in valid_o:
                    self._drain_small_body()
                    self.send_json({"error": "Forbidden origin"}, 403)
                    return False

            if sec_site:
                allowed_sites = ("none", "same-origin", "same-site") if is_page_nav else ("none", "same-origin")
                if sec_site not in allowed_sites:
                    self._drain_small_body()
                    self.send_json({"error": "Cross-site request blocked"}, 403)
                    return False

            if require_json:
                ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ct != "application/json":
                    self._drain_small_body()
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
            if parsed.path == "/favicon.ico":
                ico_path = os.path.join(ASSETS_DIR, "silently.ico")
                if os.path.isfile(ico_path):
                    body = open(ico_path, "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/x-icon")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(204)
                    self.end_headers()
                return
            if parsed.path == "/api/state":
                cfg = config.load()
                qs = parse_qs(parsed.query)
                fast = qs.get("fast", ["0"])[0] in ("1", "true", "yes")
                if fast:
                    has_cloud = bool(cfg.get("mode") == "cloud" and cfg.get("cloud_url") and cfg.get("cloud_token"))
                    with hub.lock:
                        cs = hub._last_cloud_status if has_cloud else None
                    cloud_loading = has_cloud
                else:
                    cs = hub.fetch_cloud_status(cfg, timeout=6.0)
                    cloud_loading = False
                n_takes, summary = count_takes(cfg.get("speaker_name", ""))
                desk = hub.desktop_status()
                self.send_json({
                    "config": _public_config(cfg),
                    "cloud_status": cs,
                    "cloud_loading": cloud_loading,
                    "takes_count": n_takes,
                    "takes_summary": summary,
                    "train_running": hub.train_running,
                    "train_status": hub.train_status,
                    "train_log": "\n".join(hub.train_lines),
                    "band": desk["band"],
                    "engine": desk["engine"],
                    "speech_style": desk["speech_style"],
                    "hw_gain": desk["hw_gain"],
                    "ble_address": desk["ble_address"],
                    "band_id": desk["band_id"],
                    "has_fast_stt": desk["has_fast_stt"],
                    "fast_stt_source": desk["fast_stt_source"],
                    "has_soniox_key": desk["has_soniox_key"],
                    "speech_styles": config.SPEECH_STYLES,
                    "is_desktop": hub.is_desktop,
                    "desktop": desk,
                    "version": hub.updater.current_version,
                    "update": hub.updater.status(),
                })
                return
            if parsed.path == "/api/update/status":
                self.send_json(hub.updater.status())
                return
            if parsed.path == "/api/cloud/status":
                cfg = config.load()
                cs = hub.fetch_cloud_status(cfg, timeout=6.0)
                self.send_json({"cloud_status": cs, "config": _public_config(cfg)})
                return
            if parsed.path == "/api/desktop/status":
                if hub.is_desktop:
                    hub.desktop_bridge.start()
                self.send_json(hub.desktop_status())
                return
            if parsed.path == "/api/takes":
                spk = parse_qs(parsed.query).get("speaker", [""])[0]
                n, summary = count_takes(spk)
                self.send_json({"count": n, "summary": summary})
                return
            if parsed.path == "/api/train/status":
                self.send_json({"running": hub.train_running, "status": hub.train_status, "log": "\n".join(hub.train_lines)})
                return
            if parsed.path in ("/api/band/detect", "/api/detect-band"):
                qs = parse_qs(parsed.query)
                scan_ble = qs.get("ble", ["1"])[0] not in ("0", "false", "no")
                self.send_json(detect_band(scan_ble=scan_ble))
                return
            if parsed.path == "/api/mic/status":
                self.send_json(hub.mic_status())
                return
            if parsed.path == "/api/mic/devices":
                devs = mic.list_clean_output_devices()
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
                    if body.get("soniox_key"):
                        _write_env_key("SONIOX_API_KEY", body["soniox_key"])
                    cleaned_body = dict(body)
                    cleaned_body.pop("anthropic_key", None)
                    cleaned_body.pop("soniox_key", None)
                    if "recognition_engine" in cleaned_body:
                        eng = str(cleaned_body["recognition_engine"] or "").strip().lower()
                        if eng not in ("auto", "fast", "personal"):
                            self.send_json({"error": "recognition_engine must be 'auto', 'fast', or 'personal'"}, 400)
                            return
                        cleaned_body["recognition_engine"] = eng
                    if "speech_style" in cleaned_body:
                        st = str(cleaned_body["speech_style"] or "").strip().lower()
                        if st not in config.SPEECH_STYLES:
                            self.send_json({"error": f"Unknown speech_style: {st!r}"}, 400)
                            return
                        cleaned_body["speech_style"] = st
                    if "hw_gain" in cleaned_body and cleaned_body["hw_gain"] is not None:
                        try:
                            cleaned_body["hw_gain"] = max(0, min(80, int(cleaned_body["hw_gain"])))
                        except (TypeError, ValueError):
                            self.send_json({"error": "hw_gain must be an integer between 0 and 80"}, 400)
                            return
                    if "ble_address" in cleaned_body and cleaned_body["ble_address"] is not None:
                        cleaned_body["ble_address"] = str(cleaned_body["ble_address"]).strip()
                    if "band_id" in cleaned_body and cleaned_body["band_id"] is not None:
                        cleaned_body["band_id"] = str(cleaned_body["band_id"]).strip()

                    existing = config.load()
                    merged = dict(existing)
                    for k, v in cleaned_body.items():
                        if k in config.DEFAULTS:
                            merged[k] = v.rstrip("/") if k == "cloud_url" and isinstance(v, str) else v

                    # Verify cloud credentials BEFORE persisting a new token so bad codes never overwrite good ones
                    verifying_new_token = bool(cleaned_body.get("cloud_token"))
                    cs = None
                    if merged.get("mode") == "cloud" and merged.get("cloud_url") and merged.get("cloud_token"):
                        try:
                            cs = cloud_status(merged["cloud_url"], merged["cloud_token"], timeout=8)
                        except Exception as e:
                            cs = {"error": str(e)}
                    if verifying_new_token and (not cs or cs.get("error")):
                        self.send_json({"config": _public_config(existing), "cloud_status": cs})
                        return

                    updates = dict(cleaned_body)
                    if cs and not cs.get("error") and cs.get("speaker_id"):
                        updates["speaker_name"] = cs["speaker_id"]
                    cfg = config.save(updates)
                    if verifying_new_token or merged.get("mode") == "cloud":
                        with hub.lock:
                            hub._last_cloud_status = cs
                    if any(
                        k in updates
                        for k in (
                            "typer_enabled",
                            "typer_plain",
                            "pill_enabled",
                            "ptt_hotkey",
                            "recognition_engine",
                            "speech_style",
                        )
                    ):
                        hub.desktop_bridge.reload_config()
                    if "hw_gain" in updates and (
                        (hub.is_live_running() and hub.desktop_bridge.connected)
                        or hub.mic_bridge is not None
                        or hub.is_enroll_running()
                    ):
                        hub.set_band_gain(updates["hw_gain"])
                    if "speech_style" in updates and hub.is_live_running() and hub.desktop_bridge.connected:
                        hub.desktop_bridge.send_ws({"type": "set_speech_style", "speech_style": updates["speech_style"]})
                    self.send_json({"config": _public_config(cfg), "cloud_status": cs})
                    return
                if path == "/api/desktop/settings":
                    if not isinstance(body, dict):
                        self.send_json({"error": "Invalid JSON body"}, 400)
                        return
                    allowed_keys = {"typer_enabled", "typer_plain", "pill_enabled", "ptt_hotkey", "handsfree"}
                    unknown = set(body.keys()) - allowed_keys
                    if unknown:
                        self.send_json({"error": f"Unknown desktop setting(s): {', '.join(sorted(unknown))}"}, 400)
                        return
                    for bkey in ("typer_enabled", "typer_plain", "pill_enabled", "handsfree"):
                        if bkey in body and body[bkey] is not None and not isinstance(body[bkey], bool):
                            self.send_json({"error": f"{bkey} must be a boolean"}, 400)
                            return
                    if "ptt_hotkey" in body and body["ptt_hotkey"] is not None:
                        if not isinstance(body["ptt_hotkey"], str) or body["ptt_hotkey"] not in ("ralt", "ctrl_space", "off"):
                            self.send_json({"error": "ptt_hotkey must be 'ralt', 'ctrl_space', or 'off'"}, 400)
                            return
                    hub.desktop_bridge.start()
                    hub.desktop_bridge.update_settings(
                        typer_enabled=body.get("typer_enabled"),
                        typer_plain=body.get("typer_plain"),
                        pill_enabled=body.get("pill_enabled"),
                        ptt_hotkey=body.get("ptt_hotkey"),
                        handsfree=body.get("handsfree"),
                    )
                    self.send_json(hub.desktop_status())
                    return
                if path == "/api/live/stop":
                    hub.stop_live()
                    self.send_json({"ok": True, "desktop": hub.desktop_status()})
                    return
                if path == "/api/enroll/stop":
                    hub.stop_enroll()
                    self.send_json({"ok": True})
                    return
                if path == "/api/window/show":
                    shown = False
                    if callable(hub.on_show_window):
                        hub.on_show_window()
                        shown = True
                    self.send_json({"ok": True, "shown": shown, "app": "silently"})
                    return
                if path == "/api/open-external":
                    if not isinstance(body, dict):
                        self.send_json({"error": "Invalid JSON body"}, 400)
                        return
                    ext_url = str(body.get("url") or "").strip()
                    parsed_ext = urlsplit(ext_url)
                    if (
                        parsed_ext.scheme != "https"
                        or not parsed_ext.netloc
                        or any(ord(c) < 32 for c in ext_url)
                    ):
                        self.send_json({"error": "Only https:// URLs are allowed."}, 400)
                        return
                    if sys.platform == "win32":
                        os.startfile(ext_url)
                    elif sys.platform == "darwin":
                        subprocess.Popen(
                            ["open", ext_url],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    else:
                        webbrowser.open(ext_url)
                    self.send_json({"ok": True})
                    return
                if path == "/api/launch/enroll":
                    qs = parse_qs(urlsplit(self.path).query)
                    target_val = body.get("target") if "target" in body else qs.get("target", [None])[0]
                    pack_val = body.get("pack") if "pack" in body else qs.get("pack", [None])[0]
                    url = hub.launch_enroll(
                        body.get("speaker", ""),
                        speech_style=body.get("speech_style"),
                        gain=body.get("gain"),
                        target=target_val,
                        pack=pack_val,
                    )
                    self.send_json({"url": url})
                    return
                if path == "/api/train":
                    hub.start_training(body.get("speaker", ""), bool(body.get("consent")), body.get("recipe", "fast"))
                    self.send_json({"ok": True})
                    return
                if path == "/api/launch/live":
                    url = hub.launch_live(
                        engine=body.get("engine"),
                        speech_style=body.get("speech_style"),
                        gain=body.get("gain"),
                    )
                    self.send_json({"url": url})
                    return
                if path == "/api/band/gain":
                    if not isinstance(body, dict) or "gain" not in body:
                        self.send_json({"error": "Missing 'gain' integer (0..80)"}, 400)
                        return
                    self.send_json(hub.set_band_gain(int(body["gain"])))
                    return
                if path == "/api/band/reboot":
                    self.send_json(hub.reboot_band())
                    return
                if path == "/api/band/dfu":
                    self.send_json(hub.enter_band_dfu())
                    return
                if path == "/api/mic/start":
                    raw_gain = body.get("hw_gain")
                    st = hub.start_mic(
                        device=str(body.get("device", "")),
                        monitor=bool(body.get("monitor", False)),
                        hw_gain=int(raw_gain) if raw_gain is not None else None,
                    )
                    self.send_json(st)
                    return
                if path == "/api/mic/stop":
                    self.send_json(hub.stop_mic())
                    return
                if path == "/api/update/check":
                    if not isinstance(body, dict):
                        self.send_json({"error": "Invalid JSON body"}, 400)
                        return
                    force = body.get("force", True)
                    if not isinstance(force, bool):
                        self.send_json({"error": "force must be a boolean"}, 400)
                        return
                    self.send_json(hub.updater.check(force=force))
                    return
                if path == "/api/update/dismiss":
                    if not isinstance(body, dict):
                        self.send_json({"error": "Invalid JSON body"}, 400)
                        return
                    ver = body.get("version", "")
                    if ver is not None and not isinstance(ver, str):
                        self.send_json({"error": "version must be a string"}, 400)
                        return
                    self.send_json(hub.updater.dismiss(str(ver or "")))
                    return
                if path == "/api/update/install":
                    self.send_json(hub.updater.start_install())
                    return
                self.send_json({"error": "not found"}, 404)
            except (Exception, SystemExit) as e:
                self.send_json({"error": str(e)}, 400)

    class _ExclusiveHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = sys.platform != "win32"

        def server_bind(self):
            if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    srv = _ExclusiveHTTPServer(("127.0.0.1", port), H)
    actual_port = srv.server_port
    hub.setup_port = actual_port
    allowed_hosts.update({f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"})
    allowed_origins.update({f"http://127.0.0.1:{actual_port}", f"http://localhost:{actual_port}"})
    silently_origins.update(
        f"http://{h}:{p}"
        for h in ("127.0.0.1", "localhost")
        for p in {actual_port, 8780, 8771, 8790}
    )
    return srv, hub


def serve_setup(port: int = 8780, open_browser: bool = True, fake: bool = False):
    srv, hub = create_setup_server(port=port, fake=fake, is_desktop=False)
    url = f"http://127.0.0.1:{srv.server_port}/"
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
