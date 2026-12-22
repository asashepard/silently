#!/usr/bin/env python3
"""Use the Silently band as a normal wireless or USB microphone for your computer.

Streams 16 kHz audio from the band (over Bluetooth LE or USB) into a virtual audio
cable (BlackHole on macOS, VB-Cable on Windows) so any app (Zoom, Discord, voice
notes, system dictation, Wispr Flow, Superwhisper, OBS, etc.) can select it as a
regular microphone with zero model training.

    silently mic                  Auto-select virtual cable (BlackHole / VB-Cable)
    silently mic --monitor        Play through your default speakers/headphones to test
    silently mic --list           List audio output devices and detected virtual cables
    silently mic --device NAME    Stream into a specific output device by name or index
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from silently import config
from silently.board import Board, RATE, levels

VIRTUAL_CABLE_KEYWORDS = (
    "cable input",       # VB-Cable (Windows)
    "vb-audio",          # VB-Cable / Voicemeeter (Windows)
    "blackhole",         # BlackHole 2ch / 16ch (macOS)
    "soundflower",       # Soundflower (macOS)
    "loopback",          # Rogue Amoeba Loopback (macOS)
    "virtual cable",
)


def is_virtual_cable(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in VIRTUAL_CABLE_KEYWORDS)


def _virtual_flags(name: str) -> tuple[bool, bool, bool]:
    low = name.lower()
    is_blackhole = "blackhole" in low
    is_vbcable = "cable input" in low or "vb-audio" in low
    is_virtual = is_blackhole or is_vbcable or any(k in low for k in VIRTUAL_CABLE_KEYWORDS)
    return is_virtual, is_blackhole, is_vbcable


def list_output_devices() -> list[dict]:
    """Return output-capable audio devices with host API names and virtual-cable flags."""
    hostapis = sd.query_hostapis()
    out = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] <= 0:
            continue
        api_name = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else ""
        clean_name = " ".join(str(dev["name"]).split())
        is_virtual, is_blackhole, is_vbcable = _virtual_flags(clean_name)
        out.append({
            "index": idx,
            "name": clean_name,
            "hostapi": api_name,
            "channels": int(dev["max_output_channels"]),
            "samplerate": int(round(dev["default_samplerate"] or 48000)),
            "virtual": is_virtual,
            "is_virtual": is_virtual,
            "is_blackhole": is_blackhole,
            "is_vbcable": is_vbcable,
        })
    return out


def _hostapi_rank(hostapi: str) -> int:
    low = hostapi.lower()
    if sys.platform == "win32":
        if "wasapi" in low:
            return 0
        if "directsound" in low or "wdm-ks" in low:
            return 1
        if "mme" in low:
            return 2
        return 3
    if sys.platform == "darwin":
        if "core audio" in low:
            return 0
        return 1
    if "pipewire" in low or "pulse" in low:
        return 0
    if "alsa" in low:
        return 1
    if "jack" in low:
        return 2
    return 3


def list_clean_output_devices() -> list[dict]:
    """Return deduplicated output devices across PortAudio host APIs, preferring native APIs."""
    devices = list_output_devices()
    devices.sort(key=lambda d: (_hostapi_rank(d["hostapi"]), -len(d["name"]), d["index"]))
    kept: list[dict] = []
    seen_norms: list[str] = []
    for dev in devices:
        norm = " ".join(dev["name"].lower().split())
        is_dup = False
        for existing in seen_norms:
            if norm == existing:
                is_dup = True
                break
            # Windows MME truncates device names at 31 chars; drop truncated duplicates of WASAPI entries.
            if len(norm) >= 20 and existing.startswith(norm):
                is_dup = True
                break
        if is_dup:
            continue
        seen_norms.append(norm)
        kept.append(dev)
    return kept


def find_virtual_cable() -> dict | None:
    """Pick the best installed virtual audio cable output device, or None."""
    cables = [d for d in list_output_devices() if d["virtual"]]
    if not cables:
        return None
    # Prefer Core Audio / WASAPI and exact BlackHole 2ch or CABLE Input matches
    def key(d):
        low = d["name"].lower()
        exact = 0 if ("cable input" in low or "blackhole 2ch" in low) else 1
        return (exact, _hostapi_rank(d["hostapi"]), d["index"])
    cables.sort(key=key)
    return cables[0]


def resolve_device(spec: str | int | None, monitor: bool = False) -> dict:
    """Resolve a user device spec, --monitor, or auto-detected virtual cable."""
    devices = list_output_devices()
    by_idx = {d["index"]: d for d in devices}

    if monitor:
        default_out = sd.default.device[1]
        if default_out is not None and int(default_out) in by_idx:
            return by_idx[int(default_out)]
        if devices:
            return devices[0]
        raise RuntimeError("No audio output devices found on this computer.")

    if spec is None or str(spec).strip() == "":
        cable = find_virtual_cable()
        if cable is not None:
            return cable
        raise RuntimeError(_missing_cable_help())

    s = str(spec).strip()
    if s.isdigit():
        idx = int(s)
        if idx in by_idx:
            return by_idx[idx]
        raise RuntimeError(f"Output device index {idx} not found. Run `silently mic --list`.")

    matches = [d for d in devices if s.lower() in d["name"].lower()]
    if not matches:
        raise RuntimeError(f"No output device matching '{s}'. Run `silently mic --list`.")
    matches.sort(key=lambda d: (_hostapi_rank(d["hostapi"]), d["index"]))
    return matches[0]


def _missing_cable_help() -> str:
    if sys.platform == "darwin":
        return (
            "No virtual audio cable detected (needed so other apps see the band as a microphone).\n"
            "  1. Install BlackHole 2ch (free):   brew install blackhole-2ch\n"
            "  2. Run:                            silently mic\n"
            "  3. In Zoom / Discord / System Settings -> Sound -> Input, pick 'BlackHole 2ch'.\n\n"
            "To test the band through your speakers/headphones right now, run:\n"
            "  silently mic --monitor"
        )
    return (
        "No virtual audio cable detected (needed so other apps see the band as a microphone).\n"
        "  1. Install VB-Cable (free):        https://vb-audio.com/Cable/  (unzip & run VBCABLE_Setup_x64.exe as Admin)\n"
        "  2. Run:                            silently mic\n"
        "  3. In Zoom / Discord / Windows Sound Input, pick 'CABLE Output (VB-Audio Virtual Cable)'.\n\n"
        "To test the band through your speakers/headphones right now, run:\n"
        "  silently mic --monitor"
    )


class _OnePoleHPF:
    """Stateful 1-pole high-pass filter to remove DC offset and low-frequency thumps."""

    def __init__(self, cutoff_hz: float, sr: float = RATE):
        self.enabled = cutoff_hz > 0
        if self.enabled:
            rc = 1.0 / (2.0 * math.pi * cutoff_hz)
            dt = 1.0 / sr
            self.alpha = rc / (rc + dt)
        else:
            self.alpha = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled or len(x) == 0:
            return x
        a = self.alpha
        px = self.prev_x
        py = self.prev_y
        out = np.empty_like(x, dtype=np.float32)
        for i in range(len(x)):
            xi = float(x[i])
            py = a * (py + xi - px)
            px = xi
            out[i] = py
        self.prev_x = px
        self.prev_y = py
        return out


class _LinearResampler:
    """Stateful streaming linear resampler (zero clicks across chunk boundaries)."""

    def __init__(self, in_rate: int, out_rate: int):
        self.in_rate = float(in_rate)
        self.out_rate = float(out_rate)
        self.step = self.in_rate / self.out_rate
        self.pos = 0.0
        self.prev = 0.0
        self.has_prev = False

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.empty(0, dtype=np.float32)
        if self.in_rate == self.out_rate:
            return x.astype(np.float32, copy=False)
        if not self.has_prev:
            self.prev = float(x[0])
            self.has_prev = True
        buf = np.empty(len(x) + 1, dtype=np.float32)
        buf[0] = self.prev
        buf[1:] = x
        # Sample positions in `buf` start at 1.0 + pos (pos is in [0, 1) relative to buf[0..1])
        # Actually map pos directly in [0, len(x)) over buf[0..len(x)]:
        n_out = int(math.floor((len(x) - self.pos) / self.step))
        while n_out > 0 and self.pos + (n_out - 1) * self.step >= len(x):
            n_out -= 1
        if n_out <= 0:
            self.pos -= len(x)
            self.prev = float(x[-1])
            return np.empty(0, dtype=np.float32)
        t = self.pos + np.arange(n_out, dtype=np.float64) * self.step
        i0 = np.clip(np.floor(t).astype(np.int64), 0, len(x) - 1)
        frac = (t - i0).astype(np.float32)
        y = buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac
        self.pos = float(t[-1] + self.step) - len(x)
        self.prev = float(x[-1])
        return y.astype(np.float32, copy=False)


class MicBridge:
    """Live low-latency audio bridge from Silently band to an OS audio output device."""

    def __init__(
        self,
        device: dict,
        hw_gain: int | None = None,
        gain_db: float = 0.0,
        hp_hz: float = 80.0,
        link: str = "ble",
        port: str | None = None,
        fake: bool = False,
        disable_imu: bool = True,
        ble_name: str = "",
        ble_address: str = "",
    ):
        self.device = device
        if hw_gain is None:
            hw_gain = config.load().get("hw_gain", 40)
        self.hw_gain = max(0, min(80, int(hw_gain)))
        self.gain_lin = float(10.0 ** (gain_db / 20.0))
        self.hp = _OnePoleHPF(hp_hz, RATE)
        self.out_rate = int(device["samplerate"])
        self.out_channels = min(2, int(device["channels"]))
        self.resampler = _LinearResampler(RATE, self.out_rate)
        self.link = link
        self.port = port
        self.fake = fake
        self.disable_imu = disable_imu
        self.ble_name = (ble_name or "").strip()
        self.ble_address = (ble_address or "").strip()

        self.board: Board | None = None
        self.stream: sd.OutputStream | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._buf = np.empty(0, dtype=np.float32)
        self._target_samples = int(0.04 * self.out_rate)   # ~40 ms target jitter buffer
        self._max_samples = int(0.14 * self.out_rate)      # clamp clock drift above 140 ms

        self.rms_dbfs = -120.0
        self.peak_dbfs = -120.0
        self.underruns = 0
        self.dropped_overflow = 0
        self.error = ""

    def _callback(self, outdata, frames, _time_info, _status):
        with self._lock:
            avail = len(self._buf)
            if avail >= frames:
                chunk = self._buf[:frames]
                self._buf = self._buf[frames:]
            elif avail > 0:
                chunk = np.zeros(frames, dtype=np.float32)
                chunk[:avail] = self._buf
                self._buf = np.empty(0, dtype=np.float32)
                self.underruns += 1
            else:
                chunk = np.zeros(frames, dtype=np.float32)
                self.underruns += 1
        if self.out_channels == 1:
            outdata[:, 0] = chunk
        else:
            outdata[:, 0] = chunk
            outdata[:, 1] = chunk

    def start(self):
        try:
            self.board = Board(
                port=self.port,
                fake=self.fake,
                link=self.link,
                name=self.ble_name,
                address=self.ble_address,
            )
            self.board.wait_for_audio()
            self.board.send(f"g{self.hw_gain}")
            if self.disable_imu:
                self.board.send("i0")
            time.sleep(0.15)

            block = max(128, int(round(0.01 * self.out_rate)))  # 10 ms callback
            self.stream = sd.OutputStream(
                device=self.device["index"],
                samplerate=self.out_rate,
                channels=self.out_channels,
                dtype="float32",
                blocksize=block,
                latency="low",
                callback=self._callback,
            )
            self.stream.start()
            self._stop.clear()
            self._thread = threading.Thread(target=self._pump, daemon=True)
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def _pump(self):
        assert self.board is not None
        cursor = self.board.now()
        step = RATE // 50  # 20 ms chunks (320 samples)
        try:
            while not self._stop.is_set():
                if self.board.error:
                    self.error = str(self.board.error)
                    return
                now = self.board.now()
                if now < cursor:
                    # Board restarted
                    cursor = now
                if now - cursor < step:
                    time.sleep(0.008)
                    continue
                # If we fell way behind (e.g. BLE reconnect), jump forward cleanly
                if now - cursor > RATE // 2:
                    cursor = now - step
                pcm, _ = self.board.audio_between(cursor, now)
                cursor = now
                if len(pcm) == 0:
                    continue
                self.rms_dbfs, self.peak_dbfs = levels(pcm)
                x = pcm.astype(np.float32) / 32768.0
                x = self.hp.process(x)
                if self.gain_lin != 1.0:
                    x = x * self.gain_lin
                # Soft limiter so voiced speech never harshly clips
                x = np.tanh(x * 1.15).astype(np.float32) / 1.05
                y = self.resampler.process(x)
                if len(y):
                    with self._lock:
                        self._buf = np.concatenate((self._buf, y)) if len(self._buf) else y
                        if len(self._buf) > self._max_samples:
                            excess = len(self._buf) - self._target_samples
                            self._buf = self._buf[excess:]
                            self.dropped_overflow += excess
        except Exception as e:
            self.error = str(e)

    def set_hw_gain(self, gain: int) -> int:
        g = max(0, min(80, int(gain)))
        self.hw_gain = g
        if self.board is not None:
            self.board.send(f"g{g}")
        return g

    def reboot_band(self) -> bool:
        if self.board is None:
            return False
        return bool(self.board.reboot())

    def telemetry(self) -> dict:
        return self.board.telemetry() if self.board is not None else {}

    def status(self) -> dict:
        return {
            "running": bool(self._thread is not None and self._thread.is_alive() and not self._stop.is_set()),
            "device": self.device,
            "hw_gain": self.hw_gain,
            "rms_dbfs": round(float(self.rms_dbfs), 1),
            "peak_dbfs": round(float(self.peak_dbfs), 1),
            "underruns": self.underruns,
            "dropped_overflow": self.dropped_overflow,
            "missing": self.board.missing if self.board is not None else 0,
            "error": self.error,
            "band": self.board.telemetry() if self.board is not None else {},
        }

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.board is not None:
            try:
                if self.disable_imu:
                    self.board.send("i1")
                    time.sleep(0.05)
            except Exception:
                pass
            try:
                self.board.close()
            except Exception:
                pass
            self.board = None


def _print_devices():
    devs = list_clean_output_devices()
    print("Available audio output devices:\n")
    found_cable = False
    for d in devs:
        tag = "  <-- virtual mic cable" if d["virtual"] else ""
        if d["virtual"]:
            found_cable = True
        print(f"  [{d['index']:>2}] {d['name']}  ({d['hostapi']}, {d['samplerate']} Hz){tag}")
    print()
    if not found_cable:
        print(_missing_cable_help())


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        prog="silently mic",
        description="Bridge the Silently band into a virtual microphone (BlackHole / VB-Cable) for any app.",
    )
    ap.add_argument("--list", action="store_true", help="list audio output devices and exit")
    ap.add_argument("--device", default="", help="output device name or index (default: auto-detect virtual cable)")
    ap.add_argument("--monitor", action="store_true", help="play through default speakers/headphones to test")
    ap.add_argument("--hw-gain", type=int, default=None, help="board PDM gain 0..80 in 0.5 dB steps (default: config hw_gain or 40)")
    ap.add_argument("--gain-db", type=float, default=0.0, help="extra digital gain in dB (default 0.0)")
    ap.add_argument("--hp", type=float, default=80.0, help="high-pass filter cutoff in Hz to cut thumps (0 to disable, default 80)")
    ap.add_argument("--link", choices=("ble", "usb", "auto"), default="ble", help="board connection type (default: ble)")
    ap.add_argument("--port", default=None, help="explicit serial port (e.g. COM14)")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--ble-address", default="", help="Bluetooth MAC/UUID address of a specific band")
    ap.add_argument("--fake", action="store_true", help="use simulated band for testing")
    a = ap.parse_args(argv)

    if a.list:
        _print_devices()
        return

    try:
        dev = resolve_device(a.device, monitor=a.monitor)
    except RuntimeError as e:
        sys.exit(str(e))

    cfg = config.load()
    hw_gain = a.hw_gain if a.hw_gain is not None else int(cfg.get("hw_gain", 40))
    ble_address = a.ble_address or str(cfg.get("ble_address", "") or "")

    print(f"Silently Mic Bridge -> [{dev['index']}] {dev['name']} ({dev['samplerate']} Hz)", flush=True)
    if dev["virtual"]:
        if "blackhole" in dev["name"].lower():
            print("In Zoom, Discord, or macOS Sound Input, pick 'BlackHole 2ch' as your microphone.", flush=True)
        elif "cable" in dev["name"].lower():
            print("In Zoom, Discord, or Windows Sound Input, pick 'CABLE Output (VB-Audio Virtual Cable)' as your microphone.", flush=True)
    print("Connecting to Silently band... (Ctrl+C to stop)\n", flush=True)

    bridge = MicBridge(
        device=dev,
        hw_gain=hw_gain,
        gain_db=a.gain_db,
        hp_hz=a.hp,
        link=a.link,
        port=a.port,
        fake=a.fake,
        ble_name=a.ble_name,
        ble_address=ble_address,
    )
    try:
        bridge.start()
        while True:
            time.sleep(0.1)
            if bridge.error:
                print(f"\nMic bridge error: {bridge.error}", file=sys.stderr)
                sys.exit(1)
            bar = "#" * int(max(0, min(36, (bridge.rms_dbfs + 80) / 2)))
            missing = bridge.board.missing if bridge.board else 0
            sys.stdout.write(
                f"\r  level {bridge.rms_dbfs:6.1f} dBFS {bar:<36}| peak {bridge.peak_dbfs:5.1f}  "
                f"dropped {missing}  underruns {bridge.underruns}  "
            )
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
