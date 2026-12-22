#!/usr/bin/env python3
"""
board.py: talk to the Silently band (XIAO nRF52840 Sense running the `silently 2` firmware)
over Bluetooth LE or USB (--link; default Bluetooth LE), inspect telemetry, and record audio.

    silently board status
        print live band telemetry (firmware, battery, charging, gain, link, drop counters)
    silently board meter
        live mic loudness, vibration, and battery/link stats
    silently board clip --label behind-ear-silence --seconds 10
        one continuous recording (silence, chewing, talking out loud...)
    silently board takes --label behind-ear
        whisper each prompt sentence; one file per sentence
    silently board gestures
        guided session for the stop gesture: teeth and tongue clicks on cue,
        plus chewing, swallowing, talking aloud and moving, to count false triggers
    silently board reboot
        soft-reboot the connected band (USB or BLE)
    silently board dfu
        enter UF2 firmware-upload mode (USB-C only)

Add --fake to any command to try it without the board.
Everything lands in data/takes/, and data/takes/manifest.tsv lists every file.
Audio is 16 kHz 16-bit mono WAV. Next to each one, *_imu.wav holds the
accelerometer (x, y, z, 0.061 mg per step) at its measured rate (nominally
833 Hz; the chip runs a few percent off); the imu_offset_ms column says how far
after the audio's start its first reading is.
"""

import argparse
import csv
import collections
import os
import sys
import threading
import time
import wave

import numpy as np

from silently.adpcm import adpcm_decode
from silently.paths import TAKES_DIR

RATE = 16000
IMU_RATE = 833       # nominal; the real rate is measured from the board's timestamps
MG_PER_LSB = 0.061
SEEED_VID = 0x2886
APP_PID = 0x8045          # the Silently firmware running
BOOTLOADER_PID = 0x0045   # double-tapped into upload mode

FRAME_AUDIO, FRAME_IMU, FRAME_TEXT, FRAME_ADPCM = 1, 2, 3, 4
BLE_NAME = "silently"
BLE_SVC = "73696c65-6e74-0001-8000-00805f9b34fb"    # primary Silently GATT service
BLE_DATA = "73696c65-6e74-0002-8000-00805f9b34fb"   # notifications: the frame stream
BLE_CMD = "73696c65-6e74-0003-8000-00805f9b34fb"    # write: one command
BLE_PROFILES = [
    ("silently", BLE_DATA, BLE_CMD),
]
_BATTERY_CURVE = [
    (3300, 0),
    (3600, 10),
    (3700, 30),
    (3800, 55),
    (3900, 70),
    (4000, 82),
    (4100, 92),
    (4200, 100),
]
MANIFEST_COLUMNS = ["kind", "file", "imu_file", "imu_offset_ms", "label", "prompt", "seconds",
                    "rms_dbfs", "peak_dbfs", "missing_samples", "gain", "recorded_at"]

# Travel sentences: short, varied sounds, close to what you'd really say.
DEFAULT_PROMPTS = """\
Where is the nearest train station?
How much does this cost?
Could you write that down for me?
I would like a table for two, please.
Does this train stop at Kyoto?
I'm allergic to shellfish.
Can I pay with a credit card?
What time does the museum close?
Sorry, could you say that again more slowly?
Is there a pharmacy near here?
I'm looking for this hotel.
Two tickets to Osaka, please.
Which platform does the express leave from?
Is this seat taken?
I lost my wallet on the bus this morning.
Could you recommend something that isn't too spicy?
The air conditioning in my room isn't working.
How long does it take to walk there?
We'd like to check out late tomorrow.
Thank you, that was delicious.
Excuse me, where is the restroom?
Can you take a picture of us?
I need to change my reservation to Friday.
Is it possible to get this without onions?
What's the best way to get to the airport?
My phone battery is almost dead.
Do you have this in a larger size?
The bill, please.
I think I'm on the wrong bus.
Could you call a taxi for me?
How far is the castle from here?
Is breakfast included with the room?
I'd like to send this package to the United States.
What do you recommend for dinner tonight?
It's my first time visiting Japan.
Please wake me up at six thirty.
Where can I buy a SIM card?
Is there an English menu?
Can I leave my luggage here until three?
Have a nice day, and thanks for your help.
"""


def dbfs(amplitude):
    return 20 * np.log10(max(float(amplitude), 1e-3) / 32768)


def levels(x):
    """(rms dBFS, peak dBFS) of int16 audio, ignoring DC offset."""
    if len(x) == 0:
        return -120.0, -120.0
    x = x.astype(np.float64)
    x -= x.mean()
    return dbfs(np.sqrt(np.mean(x ** 2))), dbfs(np.abs(x).max())


# read --coach: is a take silent speech the recognizer can use? Judged on 300-3000 Hz (the band's low hum is
# dropped), 20 ms frames, from the first speaker's takes (lab/FRIENDS-11-01.md): the loudest frames (95th percentile)
# over the quietest (10th) are ~2 dB in silence, 10-20 dB in silent speech, ~47 dB out loud; out loud the loudest
# frames are also ~30 dB higher (-29 vs -59 dBFS).
COACH_INTRO = [  # the practice page's first screen
    "Keep your lips closed the whole time, and your voice off.",
    "Behind closed lips, whisper each sentence so faintly that someone right next to you couldn't hear it.",
    "Your tongue and throat still move as if you were saying it, at your normal pace.",
    "Press Next as soon as you finish. Stumbled? Say again (before Next) or Back one (after).",
    "After each sentence, this page tells you whether the band heard it right.",
]
COACH = {
    "good": "Good, that's it.",
    "faint": "Heard you, but only just: whisper a touch more firmly, lips still closed.",
    "loud": "Heard you, a bit strong: go fainter, so no one next to you could hear it.",
    "aloud": "That was out loud: the band heard your voice. Voice off: a faint whisper behind closed lips.",
    "nothing": "The band barely heard that. Check it sits snug in the same spot, and whisper a touch more firmly.",
}


def coach(x):
    """'good', 'faint', 'loud', 'aloud' or 'nothing' for one take (int16 audio): see COACH."""
    x = x.astype(np.float64)
    n = RATE // 50
    if len(x) < 10 * n:
        return "nothing"
    spec = np.fft.rfft(x - x.mean())
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    spec[(f < 300) | (f > 3000)] = 0
    y = np.fft.irfft(spec, len(x)) / 32768
    db = 10 * np.log10((y[: len(y) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)
    quiet, top = np.percentile(db, 10), np.percentile(db, 95)
    speech = (db > quiet + 8).sum() * n / RATE  # seconds clearly above the quiet frames
    if top > -42:
        return "aloud"
    if top - quiet < 7 or speech < 0.25:
        return "nothing"
    if top > -50:
        return "loud"
    return "faint" if top - quiet < 9 else "good"


def vibration_mg(imu):
    """RMS of the accelerometer's movement around its average, in mg."""
    if len(imu) < 4:
        return 0.0
    a = imu.astype(np.float64)
    a -= a.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(a ** 2, axis=1)))) * MG_PER_LSB


def write_wav(path, data, rate, channels):
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.ascontiguousarray(data, dtype="<i2").tobytes())

# ------------------------------------------------------------------ board --

def battery_percent(mv: int) -> int:
    """Convert LiPo millivolts to percentage (0..100) via piecewise discharge curve."""
    mv = int(mv)
    if mv <= _BATTERY_CURVE[0][0]:
        return 0
    for (v0, p0), (v1, p1) in zip(_BATTERY_CURVE, _BATTERY_CURVE[1:]):
        if mv <= v1:
            pct = round(p0 + (p1 - p0) * (mv - v0) / (v1 - v0))
            return max(0, min(100, int(pct)))
    return 100


def parse_status(line: str) -> dict:
    """Parse a `silently 2` (or legacy `silently 1` / `fake`) status line into a typed dict."""
    raw = (line or "").strip()
    fw_parts = []
    kv = {}
    for tok in raw.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            kv[k.strip()] = v.strip()
        elif not kv:
            fw_parts.append(tok)

    def _int(key: str, default=None):
        val = kv.get(key)
        if val is None or val == "":
            return default
        try:
            return int(val)
        except ValueError:
            return default

    batt_mv = _int("batt_mv", None)
    vbus = kv.get("vbus", "") in ("1", "true", "on")
    chg = kv.get("chg", "") in ("1", "true", "on")
    power_state = "charging" if (vbus and chg) else ("usb_full" if vbus else "battery")
    pdm = kv.get("pdm") or "ok"
    imu_overflows = _int("imu_overflows", None)
    if imu_overflows is None:
        imu_overflows = _int("imu_missed", 0)

    return {
        "fw": " ".join(fw_parts),
        "name": kv.get("name", ""),
        "link": kv.get("link", ""),
        "gain": _int("gain", None),
        "imu": kv.get("imu", ""),
        "codec": kv.get("codec", ""),
        "batt_mv": batt_mv,
        "battery": battery_percent(batt_mv) if batt_mv is not None else None,
        "vbus": vbus,
        "chg": chg,
        "power_state": power_state,
        "low_battery": bool((not vbus) and batt_mv is not None and batt_mv < 3600),
        "id": kv.get("id", ""),
        "pdm": pdm,
        "pdm_ok": pdm != "err",
        "imu_hz": _int("imu_hz", None),
        "imu_g": _int("imu_g", 2),
        "overruns": _int("overruns", 0),
        "imu_overflows": imu_overflows,
        "i2c_errors": _int("i2c_errors", 0),
        "ble_drops": _int("ble_drops", 0),
        "pdm_restarts": _int("pdm_restarts", 0),
        "mtu": _int("mtu", 0),
        "interval_ms": _int("interval_ms", 0),
        "data_len": _int("data_len", 0),
        "phy": _int("phy", 0),
        "rst": kv.get("rst", ""),
        "raw": raw,
    }


def match_ble_device(dev, adv, wanted_name: str = "", wanted_address: str = "") -> bool:
    """Return True if a scanned Bleak device + advertisement matches a Silently band."""
    wanted_address = (wanted_address or "").strip()
    if wanted_address:
        addr = (getattr(dev, "address", None) or "").strip()
        return addr.lower() == wanted_address.lower()
    local_name = (getattr(adv, "local_name", None) or getattr(dev, "name", None) or "").strip()
    uuids = {str(u).lower() for u in (getattr(adv, "service_uuids", None) or ())}
    wanted_name = (wanted_name or "").strip()
    if wanted_name:
        return local_name.lower() == wanted_name.lower()
    return BLE_SVC in uuids or local_name.lower() == BLE_NAME.lower()


def classify_ble_error(exc: Exception) -> tuple[str, str]:
    """Classify a Bleak / OS Bluetooth exception into (code, user_friendly_message)."""
    msg = str(exc)
    low = msg.lower()
    if any(k in low for k in ("not authorized", "unauthorized", "cbmanagerstateunauthorized")):
        return (
            "unauthorized",
            "Bluetooth permission is denied for Silently. Enable it in System Settings > Privacy & Security > Bluetooth, then try again.",
        )
    if any(k in low for k in ("not powered on", "powered_off", "powered off", "turned off", "notready", "no powered bluetooth")):
        if sys.platform == "darwin":
            return (
                "radio_off",
                "Bluetooth is turned off on this Mac. Turn it on in System Settings > Bluetooth, or plug the band in over USB-C.",
            )
        if sys.platform == "win32":
            return (
                "radio_off",
                "Bluetooth is turned off on this computer. Turn it on in Settings > Bluetooth & devices, or plug the band in over USB-C.",
            )
        return (
            "radio_off",
            "Bluetooth is turned off or BlueZ has no powered adapter. Turn Bluetooth on (e.g. `bluetoothctl power on`) or plug the band in over USB-C.",
        )
    if any(k in low for k in ("no bluetooth adapter", "unsupported")):
        return (
            "no_adapter",
            "No Bluetooth adapter available on this computer; plug the band in via USB-C.",
        )
    return ("", msg)


def scan_ble_bands(timeout: float = 2.5, name: str = "") -> list[dict]:
    """Discover nearby Silently bands over Bluetooth LE, sorted by strongest RSSI first."""
    import asyncio
    from bleak import BleakScanner

    async def _discover():
        try:
            found = await BleakScanner.discover(timeout=timeout, return_adv=True)
            bands = []
            for dev, adv in found.values():
                if not match_ble_device(dev, adv, wanted_name=name):
                    continue
                local_name = (getattr(adv, "local_name", None) or getattr(dev, "name", None) or "").strip()
                uuids = {str(u).lower() for u in (getattr(adv, "service_uuids", None) or ())}
                rssi = getattr(adv, "rssi", None)
                if rssi is None:
                    rssi = getattr(dev, "rssi", None)
                bands.append({
                    "address": str(getattr(dev, "address", "")),
                    "name": local_name or BLE_NAME,
                    "rssi": rssi,
                    "has_service_uuid": BLE_SVC in uuids,
                })
            bands.sort(key=lambda b: b["rssi"] if b["rssi"] is not None else -999, reverse=True)
            return bands
        finally:
            await asyncio.sleep(0.05)

    def _run_fresh_loop():
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_discover())
        finally:
            loop.close()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run_fresh_loop()

    # Already inside a running event loop: execute in a dedicated worker thread.
    result = {}

    def _worker():
        try:
            result["value"] = _run_fresh_loop()
        except BaseException as exc:
            result["error"] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join()
    if "error" in result:
        raise result["error"]
    return result.get("value", [])


def find_port():
    """The board's USB serial port, or None if it isn't plugged in (with data)."""
    from serial.tools import list_ports

    ports = [p for p in list_ports.comports() if p.vid == SEEED_VID]
    running = [p for p in ports if p.pid == APP_PID]
    if running:
        return running[0].device
    if any(p.pid == BOOTLOADER_PID for p in ports):
        sys.exit("The band is in USB firmware-upload mode (XIAO-SENSE). "
                 "Unplug the USB-C cable, wait 3 seconds, and plug it back in (or finish uploading firmware).")
    return None


def open_serial(port):
    import serial

    port = port or find_port()
    if not port:
        sys.exit("Board not found. Check it's plugged straight into the laptop with a "
                 "USB-C cable that carries data, and that the Silently firmware was uploaded.")
    try:
        ser = serial.Serial(port, 115200, timeout=0.05)
    except serial.SerialException as e:
        if "Access is denied" in str(e) or "PermissionError(13, 'Access" in str(e):
            sys.exit(f"{port} is in use by another program (another silently-board window?). Close it and try again.")
        sys.exit(f"The board isn't answering on {port}. Unplug the cable at the board end, wait "
                 "3 seconds, plug it back in, and try again. (Cause: usually the cable glitching "
                 "when it's pulled; give it slack.)")
    ser.dtr = True  # the board only streams while the port is open with DTR set
    return ser


class BleLink:
    """The board over Bluetooth LE, looking like a serial port to Board: read() returns the
    byte stream from its notifications, write() sends a command. Finds the board by service UUID,
    name, or address and reconnects by itself if the link drops."""

    def __init__(self, name="", timeout=15.0, address=""):
        import asyncio
        self.name = (name or "").strip()
        self.address = (address or "").strip()
        self.connected_address = ""
        self.cmd_uuid = BLE_CMD
        self.buf = bytearray()
        self.cond = threading.Condition()
        self.client = None
        self.fast = None
        self.conn_gen = 0
        self.connected = threading.Event()
        self.running = True
        self.radio_off = False
        self.ble_error_code = ""
        self.ble_error_msg = ""
        self._run_future = None
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()
        self._run_future = asyncio.run_coroutine_threadsafe(self._run(), self.loop)
        print("Looking for the band over Bluetooth...", flush=True)
        if not self.connected.wait(timeout):
            err_code = self.ble_error_code
            err_msg = self.ble_error_msg
            radio_off = self.radio_off
            self.close()
            if err_code in ("unauthorized", "radio_off", "no_adapter") and err_msg:
                sys.exit(err_msg)
            if radio_off:
                _, msg = classify_ble_error(RuntimeError("powered_off"))
                sys.exit(msg)
            target = self.address or self.name or BLE_NAME
            sys.exit(f"Couldn't find '{target}' over Bluetooth. Check it's on (charged battery, or "
                     "plugged in for power), within a few metres, and running the Silently firmware.")

    async def _run(self):
        import asyncio
        from bleak import BleakClient, BleakScanner

        profiles = {n: (d, c) for n, d, c in BLE_PROFILES}

        while self.running:
            try:
                dev = None
                adv = None
                if self.address:
                    dev = await BleakScanner.find_device_by_address(self.address, timeout=4.0)
                else:
                    found = await BleakScanner.discover(timeout=4.0, return_adv=True)
                    matches = [
                        (d, a) for d, a in found.values()
                        if match_ble_device(d, a, wanted_name=self.name, wanted_address=self.address)
                    ]
                    if matches:
                        matches.sort(
                            key=lambda pair: (
                                pair[1].rssi if getattr(pair[1], "rssi", None) is not None
                                else (getattr(pair[0], "rssi", None) if getattr(pair[0], "rssi", None) is not None else -999)
                            ),
                            reverse=True,
                        )
                        dev, adv = matches[0]

                self.radio_off = False
                self.ble_error_code = ""
                self.ble_error_msg = ""

                if dev is None:
                    continue

                dev_name = (getattr(adv, "local_name", None) or getattr(dev, "name", None) or self.name or BLE_NAME).strip()
                data_uuid, cmd_uuid = profiles.get(dev_name, (BLE_DATA, BLE_CMD))
                self.cmd_uuid = cmd_uuid
                lost = asyncio.Event()
                async with BleakClient(dev, disconnected_callback=lambda _: lost.set()) as client:
                    with self.cond:
                        self.buf.clear()
                        self.conn_gen += 1
                        self.cond.notify_all()
                    await client.start_notify(data_uuid, self._on_data)
                    self.fast = self._fast_link(client)
                    self.client = client
                    self.connected_address = getattr(dev, "address", "") or self.address
                    self.radio_off = False
                    self.ble_error_code = ""
                    self.ble_error_msg = ""
                    print(f"  (band '{dev_name}' [{self.connected_address}] connected over Bluetooth, MTU {client.mtu_size})", flush=True)
                    self.connected.set()
                    await lost.wait()
            except asyncio.CancelledError:
                break
            except Exception as e:
                code, msg = classify_ble_error(e)
                if code:
                    prev_code = self.ble_error_code
                    self.ble_error_code = code
                    self.ble_error_msg = msg
                    if code == "radio_off":
                        self.radio_off = True
                    if prev_code != code:
                        print(f"  (Bluetooth: {msg})", flush=True)
                    await asyncio.sleep(2.0)
                elif self.running:
                    self.ble_error_code = ""
                    self.ble_error_msg = msg
                    print(f"  (Bluetooth: {e or type(e).__name__}; retrying)", flush=True)
                    await asyncio.sleep(1.0)
            finally:
                if self.fast is not None:
                    try:
                        self.fast.close()
                    except Exception:
                        pass
                    finally:
                        self.fast = None
                self.client = None
            if self.running and self.connected.is_set():
                print("  (lost the board's Bluetooth link; reconnecting...)", flush=True)

    @staticmethod
    def _fast_link(client):
        """Ask Windows 11 for a 15 ms connection interval (ThroughputOptimized). No-op on macOS/Linux."""
        if sys.platform != "win32":
            return None
        try:
            from winrt.windows.devices.bluetooth import BluetoothLEPreferredConnectionParameters as P
            return client._backend._requester.request_preferred_connection_parameters(P.throughput_optimized)
        except Exception as e:  # not Windows 11, or bleak's internals moved
            print(f"  (couldn't ask for a fast Bluetooth link: {e or type(e).__name__})", flush=True)
            return None

    def _on_data(self, _char, data):
        with self.cond:
            self.buf += data
            self.cond.notify()

    @property
    def in_waiting(self):
        return len(self.buf)

    def read(self, n):
        with self.cond:
            if not self.buf:
                self.cond.wait(0.05)
            data = bytes(self.buf[:n])
            del self.buf[:n]
            return data

    def write(self, data) -> bool:
        import asyncio
        client = self.client
        if client is None or not self.running or self.loop.is_closed():
            return False
        text = data.decode(errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)
        ok = True
        for raw_line in text.splitlines():
            cmd = raw_line.strip()
            if not cmd:
                continue
            payload = cmd.encode()
            try:
                asyncio.run_coroutine_threadsafe(
                    client.write_gatt_char(self.cmd_uuid, payload, response=True), self.loop
                ).result(2)
            except Exception:
                try:
                    asyncio.run_coroutine_threadsafe(
                        client.write_gatt_char(self.cmd_uuid, payload, response=False), self.loop
                    ).result(2)
                except Exception:
                    ok = False
        return ok

    def close(self):
        import asyncio
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self._run_future is not None and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self._run_future.cancel)
            except Exception:
                pass
            try:
                self._run_future.result(2)
            except Exception:
                pass
        client = self.client
        if client is not None and not self.loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(client.disconnect(), self.loop).result(2)
            except Exception:
                pass
        if not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self.loop.stop)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if not self.loop.is_closed():
            try:
                self.loop.close()
            except Exception:
                pass


class FakeBoard:
    """Stands in for the board: a noise floor, a whisper-like burst for 1.2 s of
    every 3 s, an accelerometer reading 1 g plus noise, and `silently 2` status frames."""

    def __init__(self):
        self.t0 = time.monotonic()
        self.audio_idx = 0
        self.imu_n = 0
        self.gain = 40
        self.imu_on = True
        self.codec = "adpcm"
        self.imu_hz = 833
        self.imu_g = 2
        self.last_status_t = 0.0
        self.out = bytearray()
        self.rng = np.random.default_rng(0)
        self._emit_status()

    def _frame(self, kind, payload):
        self.out += bytes([0xA5, 0x5A, kind, len(payload) & 0xFF, len(payload) >> 8]) + payload

    def _emit_status(self):
        line = (
            f"silently 2 name={BLE_NAME} link=usb gain={self.gain} "
            f"imu={'on' if self.imu_on else 'off'} codec={self.codec} "
            f"batt_mv=3980 overruns=0 imu_overflows=0 i2c_errors=0 ble_drops=0 "
            f"imu_hz={self.imu_hz} pdm_restarts=0 mtu=247 interval_ms=15 "
            f"data_len=251 phy=2 id=fake0001 vbus=0 chg=0 rst=0 imu_g={self.imu_g} pdm=ok"
        )
        self._frame(FRAME_TEXT, line.encode())

    def _fill(self):
        now = time.monotonic() - self.t0
        scale = 10 ** ((self.gain - 40) / 40)
        while self.audio_idx + 160 <= int(now * RATE):
            x = self.rng.normal(0, 30, 160)
            if (self.audio_idx / RATE) % 3 < 1.2:
                x += self.rng.normal(0, 600, 160)
            x = np.clip(x * scale, -32768, 32767)
            self._frame(FRAME_AUDIO, self.audio_idx.to_bytes(4, "little") + x.astype("<i2").tobytes())
            self.audio_idx += 160
        if self.imu_on:
            while self.imu_n + 16 <= int(now * IMU_RATE):
                first = int(self.imu_n * RATE / IMU_RATE)
                r = self.rng.normal(0, 20, (16, 3))
                r[:, 2] += 1000 / MG_PER_LSB
                self._frame(FRAME_IMU, first.to_bytes(4, "little") + r.astype("<i2").tobytes())
                self.imu_n += 16
        else:
            self.imu_n = int(now * IMU_RATE)
        if now - self.last_status_t >= 1.0:
            self.last_status_t = now
            self._emit_status()

    @property
    def in_waiting(self):
        self._fill()
        return len(self.out)

    def read(self, n):
        self._fill()
        if not self.out:
            time.sleep(0.005)
            return b""
        data = bytes(self.out[:n])
        del self.out[:n]
        return data

    def write(self, data):
        text = data.decode(errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line == "REBOOT!":
                self.t0 = time.monotonic()
                self.audio_idx = 0
                self.imu_n = 0
                self.last_status_t = 0.0
            elif line.startswith("g") and line[1:].isdigit():
                g = int(line[1:])
                if 0 <= g <= 80:
                    self.gain = g
            elif line in ("i0", "i1"):
                self.imu_on = line == "i1"
            elif line in ("c0", "c1"):
                self.codec = "raw" if line == "c0" else "adpcm"
            elif line in ("f0", "f1"):
                self.imu_hz = 3330 if line == "f1" else 833
            elif line in ("a2", "a4", "a8"):
                self.imu_g = int(line[1:])
            elif line == "?":
                pass
        self._emit_status()
        return True

    def close(self):
        pass


class Board:
    """Reads frames from the board in a background thread and keeps the last
    couple of minutes of audio and accelerometer data.

    link: "usb", "ble", or "auto" (USB if the board is plugged in with data, else Bluetooth)."""

    KEEP_SAMPLES = RATE * 180
    JUMP_SAMPLES = RATE * 60      # an audio frame this far from the stream needs the next frame to agree (_handle)
    RESTART_SAMPLES = RATE * 10   # ...unless it's near zero: the board restarted

    def __init__(self, port=None, fake=False, ser=None, link="ble", name="", address=""):
        if ser is None and not fake:
            if port and link == "ble":
                link = "usb"
            elif link == "auto":
                link = "usb" if port or find_port() else "ble"
        # wireless: gaps mean the link is catching up (Bluetooth, or a phone relaying it): wait, don't quit
        self.wireless = (ser is None and not fake and link == "ble") or getattr(ser, "wireless", False)
        self.ser = ser or (FakeBoard() if fake else BleLink(name, address=address) if self.wireless else open_serial(port))
        self.lock = threading.Lock()
        self._sticky_lock = threading.Lock()
        self._sticky_cmds: dict[str, str] = {}
        self.audio = collections.deque()   # (first sample index, int16 samples)
        self.imu = collections.deque()     # (audio index of first reading, int16 (n, 3))
        self.status = ""
        self.status_at = 0.0
        self.missing = 0                   # samples the board dropped, total
        self.next_idx = None               # index just past the newest sample
        self._jump = None                  # where a far-off frame said the stream goes on, until the next one agrees
        self.glitches = 0                  # far-off frames dropped (garbled)
        self.last_audio = time.monotonic() # when the newest audio frame arrived
        self.error = None
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
        self.ser.close()

    def send(self, line):
        cmd = (line or "").strip()
        if cmd and cmd not in ("?", "REBOOT!", "DFU!UF2") and cmd[0] in ("g", "i", "c", "f", "a"):
            with self._sticky_lock:
                self._sticky_cmds[cmd[0]] = cmd
        return self.ser.write((cmd + "\n").encode())

    def _replay_sticky_async(self):
        with self._sticky_lock:
            cmds = list(self._sticky_cmds.values())
        cmds.append("?")

        def _worker():
            time.sleep(0.05)
            for cmd in cmds:
                if not self.running:
                    return
                try:
                    self.ser.write((cmd + "\n").encode())
                except Exception:
                    return

        threading.Thread(target=_worker, daemon=True).start()

    def telemetry(self) -> dict:
        """Return parsed `silently 2` telemetry augmented with host connection state."""
        info = parse_status(self.status)
        if self.error or not self.running:
            connected = False
        elif isinstance(self.ser, BleLink):
            connected = self.ser.client is not None
        else:
            connected = True
        info.update({
            "connected": connected,
            "wireless": bool(self.wireless),
            "ble_address": getattr(self.ser, "connected_address", "") or getattr(self.ser, "address", ""),
            "status_age_s": round(time.monotonic() - self.status_at, 1) if self.status_at else None,
        })
        return info

    def reboot(self) -> bool:
        """Send a soft-reboot command (`REBOOT!`) to the connected band."""
        self.send("REBOOT!")
        return True

    def enter_dfu(self) -> bool:
        """Reboot a USB-connected band into UF2 bootloader mode (`DFU!UF2`). Refuses over BLE."""
        if self.wireless or self.telemetry().get("link") == "ble":
            raise RuntimeError("DFU!UF2 is USB-only; plug the band in over USB-C.")
        self.send("DFU!UF2")
        return True

    def _reader(self):
        buf = bytearray()
        last_gen = getattr(self.ser, "conn_gen", 0)
        try:
            while self.running:
                gen = getattr(self.ser, "conn_gen", 0)
                if gen != last_gen:
                    buf.clear()
                    with self.lock:
                        self._jump = None
                    last_gen = gen
                    self._replay_sticky_async()
                chunk = self.ser.read(max(1, self.ser.in_waiting))
                gen = getattr(self.ser, "conn_gen", 0)
                if gen != last_gen:
                    buf.clear()
                    with self.lock:
                        self._jump = None
                    last_gen = gen
                    self._replay_sticky_async()
                if not chunk:
                    continue
                buf += chunk
                self._parse(buf)
        except Exception as e:  # unplugged, usually
            self.error = str(e)

    def _parse(self, buf):
        while True:
            start = buf.find(b"\xA5\x5A")
            if start < 0:
                del buf[:-1]
                return
            del buf[:start]
            if len(buf) < 5:
                return
            kind, length = buf[2], buf[3] | (buf[4] << 8)
            if kind not in (FRAME_AUDIO, FRAME_IMU, FRAME_TEXT, FRAME_ADPCM) or length > 4096:
                del buf[:1]
                continue
            if len(buf) < 5 + length:
                return
            payload = bytes(buf[5:5 + length])
            del buf[:5 + length]
            self._handle(kind, payload)

    def _handle(self, kind, payload):
        if kind == FRAME_TEXT:
            self.status = payload.decode(errors="replace")
            self.status_at = time.monotonic()
            return
        if len(payload) < 4:
            return
        idx = int.from_bytes(payload[:4], "little")
        if kind == FRAME_ADPCM:  # 4-bit IMA-ADPCM; the frame carries the codec state at its start
            if len(payload) < 8 or payload[6] > 88:
                return
            state = (int.from_bytes(payload[4:6], "little", signed=True), payload[6])
            data = np.frombuffer(adpcm_decode(payload[8:], state), "<i2")
            kind = FRAME_AUDIO
        else:
            data = np.frombuffer(payload[4:], "<i2")
        with self.lock:
            if kind == FRAME_AUDIO:
                # A frame far from where the stream is (over Bluetooth a garbled frame can carry any index: on
                # 2026-11-27 one said 11 hours ahead, and the session's mic.wav got 11 hours of zeros, then the next
                # good frame looked like a board restart) counts only once the frame after it carries on from it.
                # A real restart starts again near zero.
                if (self.next_idx is not None and abs(idx - self.next_idx) > self.JUMP_SAMPLES
                        and not idx < self.RESTART_SAMPLES and self._jump != idx):
                    self._jump = idx + len(data)
                    self.glitches += 1
                    return
                self._jump = None
                if self.next_idx is not None and idx > self.next_idx:
                    self.missing += idx - self.next_idx
                if self.next_idx is not None and idx < self.next_idx:
                    # The board restarted: its sample count began again at zero.
                    self.audio.clear()
                    self.imu.clear()
                self.next_idx = idx + len(data)
                self.last_audio = time.monotonic()
                self.audio.append((idx, data))
                while self.audio and self.audio[0][0] < self.next_idx - self.KEEP_SAMPLES:
                    self.audio.popleft()
            else:
                self.imu.append((idx, data.reshape(-1, 3)))
                while self.imu and self.imu[0][0] < idx - self.KEEP_SAMPLES:
                    self.imu.popleft()

    def wait_for_audio(self, timeout=5.0):
        end = time.monotonic() + timeout
        while self.next_idx is None:
            if self.error:
                sys.exit(f"Lost the board: {self.error}")
            if self.status and not parse_status(self.status).get("pdm_ok", True):
                sys.exit("The band's microphone reported an error (pdm=err). Try restarting the band.")
            if time.monotonic() > end:
                sys.exit("Connected, but no audio is arriving. Unplug and replug the USB-C cable "
                         "(or restart the band in the app), and try again.")
            time.sleep(0.05)
        time.sleep(0.3)  # let the mic settle after the port opens

    def now(self):
        if self.error:
            sys.exit(f"\nLost the board: {self.error}")
        # Over Bluetooth a gap means the link is reconnecting by itself: the index just waits.
        if not self.wireless and time.monotonic() - self.last_audio > 1.0:
            sys.exit("\nThe band stopped sending audio, so this recording wasn't saved. Unplug and replug "
                     "the USB-C cable (or restart the band in the app) and run the command again.")
        with self.lock:
            return self.next_idx

    def audio_between(self, a, b):
        """int16 samples [a, b), zeros where the board dropped data, and how many were missing."""
        out = np.zeros(max(0, b - a), np.int16)
        have = np.zeros(len(out), bool)
        with self.lock:
            frames = list(self.audio)
        for idx, s in frames:
            lo, hi = max(a, idx), min(b, idx + len(s))
            if lo < hi:
                out[lo - a:hi - a] = s[lo - idx:hi - idx]
                have[lo - a:hi - a] = True
        return out, int((~have).sum())

    def imu_between(self, a, b):
        """Accelerometer readings taken during [a, b), the audio index of the first
        one, and the measured reading rate (Hz)."""
        with self.lock:
            frames = list(self.imu)
        # Each frame is stamped with the time of its first reading; space the
        # readings evenly up to the next frame's stamp.
        steps = [(nxt[0] - cur[0]) / len(cur[1]) for cur, nxt in zip(frames, frames[1:]) if len(cur[1])]
        typical = float(np.median(steps)) if steps else RATE / IMU_RATE
        rows, first, last = [], None, None
        for i, (idx, readings) in enumerate(frames):
            if idx + 2 * typical * len(readings) < a or idx >= b:  # nowhere near [a, b): skip (live callers)
                continue
            step = steps[i] if i < len(steps) else typical
            if not 0.5 * typical < step < 2 * typical:  # a gap or a reset: fall back
                step = typical
            for k, r in enumerate(readings):
                t = idx + k * step
                if a <= t < b:
                    if first is None:
                        first = t
                    last = t
                    rows.append(r)
        rate = (len(rows) - 1) / ((last - first) / RATE) if len(rows) > 1 and last > first else RATE / typical
        return np.array(rows, np.int16).reshape(-1, 3), first, rate

    def gain(self):
        for part in self.status.split():
            if part.startswith("gain="):
                return part[5:]
        return ""

# --------------------------------------------------------------- recording --

class Manifest:
    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.out = out
        self.path = os.path.join(out, "manifest.tsv")
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                f.write("\t".join(MANIFEST_COLUMNS) + "\n")

    def add(self, row):
        for key in ("file", "imu_file"):  # relative to the manifest, so the folder can move
            if row.get(key):
                row[key] = os.path.relpath(row[key], self.out).replace(os.sep, "/")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("\t".join(str(row.get(c, "")) for c in MANIFEST_COLUMNS) + "\n")

    def remove(self, file):
        """Drop the row for this file (relative to the manifest, as add() wrote it)."""
        with open(self.path, encoding="utf-8") as f:
            lines = f.readlines()
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(line for line in lines if line.split("\t")[1:2] != [file])
        os.replace(tmp, self.path)


def save_recording(board, a, b, folder, name):
    """Write audio (and accelerometer) for [a, b). Returns the manifest fields."""
    os.makedirs(folder, exist_ok=True)
    audio, missing = board.audio_between(a, b)
    wav = os.path.join(folder, name + ".wav")
    write_wav(wav, audio, RATE, 1)
    imu, first, imu_rate = board.imu_between(a, b)
    imu_wav, offset = "", ""
    if len(imu):
        imu_wav = os.path.join(folder, name + "_imu.wav")
        write_wav(imu_wav, imu, int(round(imu_rate)), 3)
        offset = f"{(first - a) / RATE * 1000:.1f}"
    rms, peak = levels(audio)
    return audio, {
        "file": wav, "imu_file": imu_wav, "imu_offset_ms": offset,
        "seconds": f"{len(audio) / RATE:.2f}", "rms_dbfs": f"{rms:.1f}", "peak_dbfs": f"{peak:.1f}",
        "missing_samples": missing, "gain": board.gain(),
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def level_warning(audio):
    rms, peak = levels(audio)
    note = f"loudness {rms:.0f} dBFS, peak {peak:.0f} dBFS"
    if peak > -1:
        note += "  << CLIPPED: too loud, lower the gain (--gain)"
    return note


def connect(args):
    board = Board(
        port=args.port,
        fake=args.fake,
        link=args.link,
        name=getattr(args, "ble_name", ""),
        address=getattr(args, "ble_address", ""),
    )
    board.wait_for_audio()
    board.send(f"g{args.gain}")
    time.sleep(0.2)
    return board


def cmd_status(args):
    import json

    board = Board(
        port=args.port,
        fake=args.fake,
        link=args.link,
        name=getattr(args, "ble_name", ""),
        address=getattr(args, "ble_address", ""),
    )
    try:
        board.send("?")
        deadline = time.monotonic() + 2.5
        while not board.status and time.monotonic() < deadline:
            if board.error:
                sys.exit(f"Lost the board: {board.error}")
            time.sleep(0.05)
        info = board.telemetry()
        if getattr(args, "json", False):
            print(json.dumps(info, indent=2))
            return
        pwr = {"charging": "charging", "usb_full": "usb", "battery": "battery"}.get(info["power_state"], info["power_state"])
        batt = f"{info['battery']}% ({info['batt_mv']} mV, {pwr})" if info["battery"] is not None else "unknown"
        print(f"Firmware:    {info['fw'] or '(unknown)'}")
        print(f"Band ID:     {info['id'] or '(unknown)'}")
        print(f"Link:        {info['link'] or ('ble' if info['wireless'] else 'usb')}"
              + (f" [{info['ble_address']}]" if info["ble_address"] else ""))
        print(f"Battery:     {batt}" + ("  [LOW BATTERY]" if info["low_battery"] else ""))
        print(f"Microphone:  pdm={info['pdm']}  gain={info['gain']}  pdm_restarts={info['pdm_restarts']}")
        print(f"IMU:         {info['imu'] or '(unknown)'}  hz={info['imu_hz']}  range=+/-{info['imu_g']}g")
        print(f"BLE / Drops: codec={info['codec']}  mtu={info['mtu']}  phy={info['phy']}M  interval={info['interval_ms']}ms  "
              f"ble_drops={info['ble_drops']}  overruns={info['overruns']}  i2c_errors={info['i2c_errors']}")
    finally:
        board.close()


def cmd_reboot(args):
    board = Board(
        port=args.port,
        fake=args.fake,
        link=args.link,
        name=getattr(args, "ble_name", ""),
        address=getattr(args, "ble_address", ""),
    )
    try:
        board.reboot()
        time.sleep(0.2)
        print("Sent REBOOT! to the Silently band.")
    finally:
        board.close()


def cmd_dfu(args):
    board = Board(
        port=args.port,
        fake=args.fake,
        link=args.link,
        name=getattr(args, "ble_name", ""),
        address=getattr(args, "ble_address", ""),
    )
    try:
        try:
            board.enter_dfu()
        except RuntimeError as e:
            sys.exit(str(e))
        time.sleep(0.2)
        print("Sent DFU!UF2 over USB. The XIAO-SENSE bootloader drive should mount shortly.")
    finally:
        board.close()


def cmd_meter(args):
    board = connect(args)
    print("Live levels. Press Ctrl+C to stop.")
    print("  mic  = loudness at the microphone in dBFS (0 is the loudest it can record)")
    print("  hold = loudest moment in the last 2 seconds")
    print("  vib  = vibration the board's motion sensor feels, in mg\n")
    history = collections.deque(maxlen=20)
    try:
        while True:
            time.sleep(0.1)
            end = board.now()
            audio, _ = board.audio_between(end - RATE // 10, end)
            rms, peak = levels(audio)
            history.append(rms)
            imu, _, _ = board.imu_between(end - RATE // 5, end)
            bar = "#" * int(max(0, min(32, (rms + 90) / 2.5)))
            tel = board.telemetry()
            pwr_tag = {"charging": "chg", "usb_full": "usb", "battery": "bat"}.get(tel["power_state"], "bat")
            batt_str = f"{tel['battery']:>3d}%({pwr_tag})" if tel["battery"] is not None else " --%(---)"
            id_str = tel["id"] or "--------"
            sys.stdout.write(
                f"\r  mic {rms:6.1f} {bar:<32}| hold {max(history):6.1f}  peak {peak:6.1f}"
                f"  vib {vibration_mg(imu):5.1f}mg  bat {batt_str}  id={id_str}  pdm={tel['pdm']}"
                f"  drops={tel['ble_drops']}  miss={board.missing}  "
            )
            sys.stdout.flush()
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        board.close()


def cmd_clip(args):
    manifest = Manifest(args.out)
    board = connect(args)
    try:
        input(f"Recording '{args.label}' for {args.seconds} s. Get in position, then press Enter.")
        for n in (3, 2, 1):
            print(f"  {n}...")
            time.sleep(1)
        print("  recording")
        a = board.now()
        time.sleep(args.seconds)
        b = board.now()
        folder = os.path.join(args.out, "clips")
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.label}"
        audio, row = save_recording(board, a, b, folder, name)
        manifest.add({**row, "kind": "clip", "label": args.label, "prompt": args.note or ""})
        print(f"  saved {row['file']}  ({level_warning(audio)})")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        board.close()


def cmd_takes(args):
    text = open(args.prompts, encoding="utf-8").read() if args.prompts else DEFAULT_PROMPTS
    prompts = [line.strip() for line in text.splitlines() if line.strip()]
    manifest = Manifest(args.out)
    board = connect(args)
    folder = os.path.join(args.out, f"{time.strftime('%Y%m%d-%H%M%S')}_{args.label}")
    pre, post = int(args.pre * RATE), args.post
    print(f"Label '{args.label}', {len(prompts)} sentences. Files go to {folder}\n"
          "For each one: press Enter, say it, press Enter.\n")
    try:
        i = 0
        while i < len(prompts):
            cmd = input(f"[{i + 1}/{len(prompts)}] {prompts[i]}\n  Enter = start (s = skip, q = quit): ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                i += 1
                continue
            a = board.now() - pre
            input("  * recording... say it, then press Enter: ")
            time.sleep(post)  # catch the end of the last word
            b = board.now()
            audio, row = save_recording(board, a, b, folder, f"{i + 1:03d}")
            dropped = f", {row['missing_samples']} samples dropped" if row["missing_samples"] else ""
            print(f"  saved ({row['seconds']} s, {level_warning(audio)}{dropped})")
            again = input("  Enter = keep and go on, r = redo: ").strip().lower()
            if again == "r":
                for f in (row["file"], row["imu_file"]):
                    if f:
                        os.remove(f)
                continue
            manifest.add({**row, "kind": "take", "label": args.label, "prompt": prompts[i]})
            i += 1
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        board.close()
    print(f"\nDone. Listed in {manifest.path}")


AIR_PAD = 0.5  # s of air-mic audio kept on each side of the board's take: the clocks differ, align them afterwards


class AirMics:
    """read --air: the laptop's own microphones recording beside the board, for voiced/silent pairs (label
    throat-voiced, lab/pick_voiced.py). Each mic runs on its own clock, so takes are cut by wall-clock time with
    AIR_PAD to spare on each side; line them up with the board's audio afterwards (cross-correlation)."""

    def __init__(self, names):
        import sounddevice as sd
        self.mics = []
        devices, apis = sd.query_devices(), sd.query_hostapis()
        for name in names:
            found = [(i, d) for i, d in enumerate(devices) if d["max_input_channels"] > 0
                     and name.lower() in d["name"].lower()]
            # WASAPI first: one device per mic and its own rate; MME and DirectSound list the same mics again
            found.sort(key=lambda x: "WASAPI" not in apis[x[1]["hostapi"]]["name"])
            if not found:
                sys.exit(f"--air: no input device has '{name}' in its name. Inputs: "
                         + "; ".join(sorted({d['name'] for d in devices if d['max_input_channels'] > 0})))
            i, d = found[0]
            mic = {"name": name, "device": d["name"], "rate": int(d["default_samplerate"]),
                   "blocks": collections.deque(maxlen=4000), "lock": threading.Lock()}

            def callback(data, frames, t, status, mic=mic):
                with mic["lock"]:  # (the block's first sample, on the laptop's clock)
                    mic["blocks"].append((time.monotonic() - frames / mic["rate"], data[:, 0].copy()))
            mic["stream"] = sd.InputStream(device=i, channels=1, samplerate=mic["rate"], dtype="int16",
                                           callback=callback)
            mic["stream"].start()
            self.mics.append(mic)
            print(f"  air mic '{name}': {d['name']} ({apis[d['hostapi']]['name']}, {mic['rate']} Hz)")

    def save(self, t0, t1, path_stem):
        """Each mic's audio from t0 to t1 (time.monotonic) at 16 kHz: <path_stem>_air-<name>.wav. Returns the paths."""
        from scipy.signal import resample_poly
        paths = []
        for mic in self.mics:
            with mic["lock"]:
                blocks = [(t, b) for t, b in mic["blocks"] if t + len(b) / mic["rate"] > t0 and t < t1]
            if not blocks:
                continue
            start, audio = blocks[0][0], np.concatenate([b for _, b in blocks])
            audio = audio[max(0, int((t0 - start) * mic["rate"])):int((t1 - start) * mic["rate"])]
            g = np.gcd(RATE, mic["rate"])
            audio = np.clip(resample_poly(audio.astype(np.float32), RATE // g, mic["rate"] // g), -32768, 32767)
            path = f"{path_stem}_air-{mic['name']}.wav"
            write_wav(path, audio.astype(np.int16), RATE, 1)
            paths.append(path)
        return paths

    def close(self):
        for mic in self.mics:
            mic["stream"].stop()
            mic["stream"].close()


class Reader:
    """A read session: which sentence is up, and where its recording starts. The mic records all the
    time; next() closes this sentence's recording and moves on, redo() restarts it, undo() throws the
    last saved sentence away and goes back to it. Sentences the label already has are skipped."""

    def __init__(self, args):
        self.args = args
        self.prompts = [line.strip() for line in open(args.prompts, encoding="utf-8") if line.strip()]
        self.manifest = Manifest(args.out)
        with open(self.manifest.path, encoding="utf-8") as f:
            done = {r["prompt"] for r in csv.DictReader(f, delimiter="\t") if r["label"] == args.label}
        self.todo = [p for p in self.prompts if p not in done]
        if not self.todo:
            sys.exit(f"All {len(self.prompts)} sentences already recorded for '{args.label}'.")
        self.board = connect(args)
        self.folder = os.path.join(args.out, f"{time.strftime('%Y%m%d-%H%M%S')}_{args.label}")
        self.n, self.i = len(done), 0
        self.saved = []  # this session's rows, for undo
        self.kind, self.streak = "", 0  # --coach: the last take's verdict, and good takes in a row
        self.lock = threading.Lock()
        self.a = self.board.now()
        self.air = AirMics(args.air.split(",")) if args.air else None
        self.air_saving = None
        if self.air:
            import json
            os.makedirs(self.folder, exist_ok=True)
            json.dump({"mics": [{k: m[k] for k in ("name", "device", "rate")} for m in self.air.mics],
                       "pad_seconds": AIR_PAD, "note": "each NNNN_air-<mic>.wav runs from AIR_PAD s before the take "
                       "to AIR_PAD s after it, by the laptop's clock: align with the board's audio by cross-correlation"},
                      open(os.path.join(self.folder, "air.json"), "w"), indent=1)

    def sentence(self):
        return self.todo[self.i] if self.i < len(self.todo) else None

    def next(self):
        with self.lock:
            if self.sentence() is None:
                return ""
            time.sleep(self.args.post)  # the end of the last word
            b, tb = self.board.now(), time.monotonic()
            a = max(self.a, b - int(self.args.max * RATE))
            audio, row = save_recording(self.board, a, b, self.folder, f"{self.n + 1:04d}")
            row = {**row, "kind": "take", "label": self.args.label, "prompt": self.todo[self.i]}
            if self.air:  # (once AIR_PAD more seconds of air audio exist; the next sentence records meanwhile)
                stem, t0 = os.path.join(self.folder, f"{self.n + 1:04d}"), tb - (b - a) / RATE - AIR_PAD
                self.air_saving = threading.Timer(AIR_PAD + 0.1, self.air.save, (t0, tb + AIR_PAD, stem))
                self.air_saving.start()
            self.manifest.add(row)
            self.saved.append(row)
            self.n, self.i, self.a = self.n + 1, self.i + 1, b - int(self.args.post * RATE)
            notes = [f"{row['missing_samples']} samples dropped"] if row["missing_samples"] else []
            if float(row["peak_dbfs"]) > -1:
                notes.append("the band clipped: lower --gain")
            if self.args.coach:
                self.kind = coach(audio)
                self.streak = self.streak + 1 if self.kind == "good" else 0
                if self.args.coach == "practice":  # every take, and when they're ready
                    notes.append(COACH[self.kind] + (" Back one to try it again." if self.kind != "good" else
                                 " Three in a row: you're ready." if self.streak == 3 else ""))
                elif self.kind != "good":  # the session: only what needs fixing
                    notes.append(COACH[self.kind])
            return " ".join(notes)

    def redo(self):
        with self.lock:
            self.a, self.kind = self.board.now(), ""

    def undo(self):
        with self.lock:
            if not self.saved:
                return False
            row = self.saved.pop()
            if self.air_saving:
                self.air_saving.join()
                import glob
                for path in glob.glob(row["file"][:-4] + "_air-*.wav"):
                    os.remove(path)
            self.manifest.remove(row["file"])
            for key in ("file", "imu_file"):
                if row[key]:
                    os.remove(os.path.join(self.args.out, row[key]))
            self.n, self.i, self.a, self.kind = self.n - 1, self.i - 1, self.board.now(), ""
            return True

    def status(self):
        return {"label": self.args.label, "n": self.n, "total": len(self.prompts), "sentence": self.sentence(),
                "can_undo": bool(self.saved), "dropped": self.board.missing, "kind": self.kind, "streak": self.streak,
                "intro": COACH_INTRO if self.args.coach == "practice" else ""}

    def close(self):
        if self.air:
            if self.air_saving:
                self.air_saving.join()
            self.air.close()
        self.board.close()
        print(f"\n{self.n} of {len(self.prompts)} recorded for '{self.args.label}'. Listed in {self.manifest.path}")


READ_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Silently recorder</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; height: 100vh; display: flex; flex-direction: column; background: #16181c; color: #e8e8e8;
         font: 18px system-ui, sans-serif; user-select: none; }
  #top { padding: 16px 24px; color: #9aa0a6; display: flex; justify-content: space-between; }
  #sentence { flex: 1; display: flex; align-items: center; justify-content: center; padding: 0 8vw;
              font-size: clamp(28px, 4.5vw, 56px); line-height: 1.3; text-align: center; }
  #bar { height: 6px; background: #2a2d33; } #fill { height: 100%; background: #4c8bf5; width: 0; }
  #buttons { display: flex; gap: 16px; padding: 24px; }
  button { font: inherit; border: 0; border-radius: 14px; cursor: pointer; color: #e8e8e8; background: #2a2d33; }
  button:disabled { opacity: .35; cursor: default; }
  #next { flex: 1; height: 38vh; font-size: 40px; background: #2f6fd6; }
  #next:active { background: #4c8bf5; }
  #side { display: flex; flex-direction: column; gap: 16px; width: 200px; }
  #side button { flex: 1; }
  #msg { color: #f2b84b; min-height: 1.2em; padding: 0 24px; font-size: 24px; text-align: center; }
  #msg.good { color: #5fd38d; } #msg.bad { color: #ff6b6b; }
  #intro { position: fixed; inset: 0; background: #16181c; display: none; flex-direction: column; align-items: center;
           justify-content: center; gap: 28px; padding: 0 10vw; }
  #intro ol { font-size: clamp(20px, 2.6vw, 30px); line-height: 1.5; margin: 0; }
  #intro button { font-size: 32px; padding: 18px 64px; background: #2f6fd6; }
</style></head><body>
<div id="intro"><h1>How to do it</h1><ol id="steps"></ol><button id="start">Start</button></div>
<div id="top"><span id="label"></span><span id="count"></span></div>
<div id="bar"><div id="fill"></div></div>
<div id="sentence">connecting...</div>
<div id="msg"></div>
<div id="buttons">
  <button id="next">Next &rarr;</button>
  <div id="side">
    <button id="redo">Say again</button>
    <button id="undo">Back one</button>
    <button id="stop">Stop</button>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
let busy = false;
function show(s, note) {
  $("label").textContent = s.label;
  $("count").textContent = `${s.n} of ${s.total} recorded` + (s.dropped ? ` · ${s.dropped} samples dropped` : "");
  $("fill").style.width = (100 * s.n / s.total) + "%";
  $("sentence").textContent = s.sentence === null ? "All done. Thank you!" : s.sentence;
  $("next").disabled = s.sentence === null;
  $("undo").disabled = !s.can_undo;
  $("msg").textContent = note || "";
  $("msg").className = !note || !s.kind ? "" : s.kind === "good" ? "good" : ["aloud", "nothing"].includes(s.kind) ? "bad" : "";
  if (s.intro && !introShown) {  // --coach practice: the instructions first
    introShown = true;
    $("steps").innerHTML = s.intro.map((x) => `<li>${x}</li>`).join("");
    $("intro").style.display = "flex";
  }
  if (s.intro && s.streak >= 3 && !leaving) {  // practice done: on to the session (friend_session.py starts it)
    $("msg").textContent = (note || "") + " The session starts in a moment…";
    setTimeout(() => leave("Starting the session…"), 2500);
  }
}
let introShown = false, leaving = false;
// Stop this recorder, then reload once a recorder is back on this port (friend_session.py starts the next one;
// run alone, nothing comes back and the page just says it stopped).
async function leave(text) {
  leaving = true;
  for (const b of document.querySelectorAll("button")) b.disabled = true;
  $("sentence").textContent = text;
  await fetch("/stop", {method: "POST"}).catch(() => {});
  await new Promise((ok) => setTimeout(ok, 2000));
  for (;;) {
    try { await fetch("/status"); location.reload(); return; } catch (e) {}
    await new Promise((ok) => setTimeout(ok, 1000));
  }
}
$("start").onclick = () => { $("intro").style.display = "none"; };
async function act(what, note) {
  if (busy) return;
  busy = true;
  try {
    const r = await fetch("/" + what, {method: what === "status" ? "GET" : "POST"});
    const s = await r.json();
    show(s, s.note || note);
  } catch (e) { $("msg").textContent = "lost the recorder (is silently-board still running?)"; }
  busy = false;
}
$("next").onclick = () => act("next");
// Space or Enter = Next, whichever button has focus (a focused button would otherwise take the key)
document.addEventListener("keydown", (e) => {
  if (e.key !== " " && e.key !== "Enter") return;
  e.preventDefault();
  if (e.repeat) return;
  if ($("intro").style.display === "flex") $("start").click();
  else if (!$("next").disabled) act("next");
});
$("redo").onclick = () => act("redo", "Recording again from now: say it.");
$("undo").onclick = () => act("undo", "Back one: that recording is deleted, say it again.");
$("stop").onclick = () => leave("Stopped. Run the same command to resume.");
act("status");
</script></body></html>
"""


def read_web(reader, port):
    """The read session as a local page: big Next button, plus Say again, Back one and Stop."""
    import json
    import webbrowser
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json"):
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(READ_PAGE, "text/html")
            else:
                self.reply(json.dumps(reader.status()))

        def do_POST(self):
            note = ""
            if self.path == "/next":
                note = reader.next()
                print(f"  [{reader.n}/{len(reader.prompts)}] saved" + (f" ({note})" if note else ""))
            elif self.path == "/redo":
                reader.redo()
            elif self.path == "/undo":
                reader.undo()
            elif self.path == "/stop":
                threading.Thread(target=server.shutdown, daemon=True).start()
            self.reply(json.dumps({**reader.status(), "note": note}))

    server = HTTPServer(("127.0.0.1", port), Handler)  # one request at a time: clicks are handled in order
    url = f"http://127.0.0.1:{port}/"
    print(f"Recording page: {url}  (Stop on the page, or Ctrl+C here, to finish)")
    if not reader.args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_read(args):
    """Fast recording for training data: one keypress (or, with --web, one click) per sentence.
    Resumes: sentences this label already has are skipped, so you can stop and come back."""
    reader = Reader(args)
    print(f"'{args.label}': {reader.n} of {len(reader.prompts)} done, {len(reader.todo)} to go. "
          f"Files go to {reader.folder}\n"
          "Read each sentence, say it (the same way every time), then go to the next.")
    try:
        if args.web:
            read_web(reader, args.web_port)
            return
        print("  Enter = next    r + Enter = say this one again    b + Enter = back one    q + Enter = stop\n")
        while reader.sentence() is not None:
            cmd = input(f"[{reader.n + 1}/{len(reader.prompts)}]  {reader.sentence()}\n  ").strip().lower()
            if cmd == "q":
                break
            if cmd == "r":
                reader.redo()
            elif cmd == "b":
                print("  deleted the last one" if reader.undo() else "  nothing to go back to")
            else:
                note = reader.next()
                if note:
                    print(f"  ({note})")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        reader.close()


# Blocks for the gesture session: (label, instructions, cue text or None, cues, seconds between cues).
# Cued blocks print the cue at known times (saved as cues=... in the prompt column, seconds
# from the clip's start); free blocks (cue None) just record for cues x seconds.
GESTURE_BLOCKS = [
    ("still", "Sit still, mouth closed, breathe normally. Don't touch anything.", None, 1, 30),
    ("teeth-2x", "When you see NOW, tap your back teeth together twice, quickly (tick-tick).",
     "NOW: teeth twice", 15, 4),
    ("tongue-2x", "When you see NOW, click your tongue twice (tsk-tsk), as quietly as you can.",
     "NOW: tongue twice", 15, 4),
    ("whisper-click", "Whisper the sentence, then tap your teeth twice right after it.", "sentence", 10, 8),
    ("chew", "Chew gum or a snack normally, mouth closed, for the whole recording.", None, 1, 45),
    ("swallow", "When you see NOW, swallow once.", "NOW: swallow", 8, 5),
    ("aloud", "Read anything out loud in a normal voice (this README, a news page).", None, 1, 30),
    ("move", "Turn your head left and right, nod, shrug, shift in your chair. Keep the board on.", None, 1, 30),
]


def cmd_gestures(args):
    import random
    blocks = [b for b in GESTURE_BLOCKS if not args.blocks or b[0] in args.blocks]
    sentences = [s for s in DEFAULT_PROMPTS.splitlines() if s.strip()]
    manifest = Manifest(args.out)
    board = connect(args)
    folder = os.path.join(args.out, f"{time.strftime('%Y%m%d-%H%M%S')}_{args.label}-gestures")
    print(f"{len(blocks)} blocks, about {sum(n * gap for _, _, _, n, gap in blocks) // 60 + 1} minutes of "
          f"recording. Keep the board pressed in the same spot the whole time.\n")
    try:
        for name, instructions, cue, count, gap in blocks:
            label = f"{args.label}-{name}"
            input(f"--- {label} ---\n{instructions}\nPress Enter when ready.")
            for n in (3, 2, 1):
                print(f"  {n}...")
                time.sleep(1)
            a = board.now()
            cues = []
            if cue is None:
                print(f"  recording {count * gap} s...")
                time.sleep(count * gap)
            else:
                time.sleep(1.5)
                for i in range(count):
                    text = random.choice(sentences) if cue == "sentence" else cue
                    cues.append((board.now() - a) / RATE)
                    print(f"  [{i + 1}/{count}]  >>> {text}")
                    time.sleep(gap + random.uniform(-0.7, 0.7))
            b = board.now()
            audio, row = save_recording(board, a, b, folder, name)
            note = "cues=" + ",".join(f"{t:.2f}" for t in cues) if cues else ""
            manifest.add({**row, "kind": "clip", "label": label, "prompt": note})
            dropped = f", {row['missing_samples']} samples dropped" if row["missing_samples"] else ""
            print(f"  saved {name} ({row['seconds']} s, {level_warning(audio)}{dropped})\n")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        board.close()
    print(f"Done. Listed in {manifest.path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", help="serial port, e.g. COM5 (found automatically)")
    common.add_argument("--fake", action="store_true", help="use a simulated board")
    common.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    common.add_argument("--ble-address", default="", help="Bluetooth MAC/UUID address of a specific band")
    common.add_argument("--link", choices=("ble", "usb", "auto"), default="ble",
                        help="ble (default): Bluetooth LE; usb: USB serial; auto: USB if plugged in, else BLE")
    common.add_argument("--gain", type=int, default=40, help="mic gain 0-80, 40 = 0 dB (default 40)")
    common.add_argument("--out", default=TAKES_DIR, help="output folder (default data/takes)")

    p = sub.add_parser("status", parents=[common], help="print live silently 2 band telemetry")
    p.add_argument("--json", action="store_true", help="output telemetry as JSON")
    sub.add_parser("reboot", parents=[common], help="soft-reboot the connected band (USB or BLE)")
    sub.add_parser("dfu", parents=[common], help="enter UF2 bootloader mode (USB-C only)")
    sub.add_parser("meter", parents=[common], help="live levels")
    p = sub.add_parser("clip", parents=[common], help="one continuous recording")
    p.add_argument("--label", required=True)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--note", help="free text saved in the manifest's prompt column")
    p = sub.add_parser("takes", parents=[common], help="one recording per prompt sentence")
    p.add_argument("--label", required=True, help="placement, e.g. behind-ear, mouth, throat")
    p.add_argument("--prompts", help="text file, one sentence per line")
    p.add_argument("--pre", type=float, default=0.3, help="seconds kept before Enter (default 0.3)")
    p.add_argument("--post", type=float, default=0.5, help="seconds kept after Enter (default 0.5)")

    p = sub.add_parser("read", parents=[common], help="fast recording for training: one Enter per sentence")
    p.add_argument("--label", required=True)
    p.add_argument("--prompts", required=True, help="text file, one sentence per line")
    p.add_argument("--post", type=float, default=0.25, help="seconds kept after Enter (default 0.25)")
    p.add_argument("--max", type=float, default=12.0, help="longest recording kept per sentence, seconds")
    p.add_argument("--web", action="store_true", help="click through on a local page instead of pressing Enter")
    p.add_argument("--web-port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true", help="--web: don't open the page (one already open reloads)")
    p.add_argument("--coach", choices=("practice", "check"),
                   help="practice: instructions first, then a verdict on every take (good, too faint, out loud...); "
                        "check: say only when a take needs fixing (lab/FRIENDS-11-01.md)")
    p.add_argument("--air", help="also record these laptop mics (comma-separated parts of their device names, e.g. "
                   "fifine,array,camera) beside the board: voiced/silent pairs (lab/pick_voiced.py)")

    p = sub.add_parser("gestures", parents=[common], help="guided session: clicks, chewing, swallowing, talking")
    p.add_argument("--label", default="behind-ear", help="placement prefix (default behind-ear)")
    p.add_argument("--blocks", nargs="*", choices=[b[0] for b in GESTURE_BLOCKS],
                   help="only these blocks (default all), e.g. to redo one")

    args = ap.parse_args()
    if not 0 <= args.gain <= 80:
        ap.error("--gain must be 0-80")
    {"status": cmd_status, "reboot": cmd_reboot, "dfu": cmd_dfu, "meter": cmd_meter,
     "clip": cmd_clip, "takes": cmd_takes, "read": cmd_read,
     "gestures": cmd_gestures}[args.command](args)


if __name__ == "__main__":
    main()
