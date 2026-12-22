<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg">
  <img alt="Silently" src="assets/wordmark-light.svg" width="380">
</picture>

### Type silently, softly, or with a whisper.

A throat-worn wearable and speech recognizer for **Mac and Windows** — built for soft whispers, quiet or strained voices (dysphonia / dysarthria), closed-mouth silent speech, and wireless throat-mic calls in Microsoft Teams, Zoom, and Discord. Build the band from off-the-shelf parts with no 3D printer, then use it locally as a wireless mic, instantly in **Fast Mode**, or with a speaker-adapted **Personal Voice** model (self-hosted or on optional Silently Cloud).

<p>
  <a href="#build-the-band"><img src="https://img.shields.io/badge/build%20guide-off--the--shelf%20DIY-2563eb?style=flat-square" alt="Build guide: off-the-shelf DIY"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS-111111?style=flat-square" alt="Windows & macOS">
  <img src="https://img.shields.io/badge/hardware-XIAO%20nRF52840-00a86b?style=flat-square" alt="Seeed XIAO nRF52840 Sense">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0-6b7280?style=flat-square" alt="PolyForm Noncommercial 1.0"></a>
</p>

<p>
  <a href="https://silently.sh/#demo" target="_blank" rel="noopener noreferrer"><strong>Watch the 0:27 Demo</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#build-the-band"><strong>Build the Band</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a>
  &nbsp;&middot;&nbsp;
  <a href="#use-as-a-normal-microphone">Normal Mic Mode</a>
  &nbsp;&middot;&nbsp;
  <a href="#fast-mode-zero-training--personal-voice">Fast Mode &amp; Personal Voice</a>
  &nbsp;&middot;&nbsp;
  <a href="https://silently.sh" target="_blank" rel="noopener noreferrer">silently.sh</a>
</p>

<br>

<a href="https://silently.sh/#demo" target="_blank" rel="noopener noreferrer">
  <img src="assets/demo-poster.jpg" alt="Silently real typing test: 128 words a minute, 98% accuracy, 10 of 11 sentences exact, 0.8 s pause to text" width="820">
</a>

<br>
<sub>Click above to watch the real 0:27 live typing-test demo on <a href="https://silently.sh/#demo" target="_blank" rel="noopener noreferrer">silently.sh</a> (builder's trained prototype on an unseen passage)</sub>

</div>

---

## How it works

<table>
<tr>
<td width="38%" valign="top">
  <img src="assets/prototype.jpg" alt="Early Silently prototype on the workbench: Seeed XIAO nRF52840 Sense with sealed throat mic, 100 mAh LiPo battery, and black neckband" width="100%">
  <br>
  <sub>Actual early prototype on the workbench (XIAO nRF52840 Sense, sealed mic tip, 100 mAh LiPo, neckband).</sub>
</td>
<td width="62%" valign="top">

You wear a small sealed acoustic microphone on your throat (a **Seeed XIAO nRF52840 Sense** + 100 mAh LiPo on a soft neckband, not EMG) that picks up faint vocal-tract vibrations from soft whispers, quiet/hoarse voices (dysphonia or dysarthria), or closed-mouth silent speech. Works best in a quiet space (the current single-mic design still hears loud room noise).

1. **Stream over BLE or USB:** 16 kHz audio (IMA-ADPCM over 2 Mbps Bluetooth LE) + 833 Hz accelerometer, with automatic idle power-down (~7–14 weeks standby on a 100–150 mAh LiPo).
2. **Three ways to use it immediately:**
   - **Wireless Microphone (`silently mic`):** Use the band as a normal wireless throat mic in **Microsoft Teams, Zoom, Discord, OBS**, or OS dictation — zero cloud account or training.
   - **Fast Mode (`silently fast` / `silently run --fast`):** Instant Day-1 streaming dictation for soft whispers and quiet voices with zero model training required (via Silently Cloud or your own `SONIOX_API_KEY`).
   - **Personal Voice (`silently enroll` + `silently train` + `silently run`):** A speaker-adapted Whisper + Parakeet + LLM ensemble on Modal for near-silent closed-mouth speech and your exact voice style (typically 0.8 to 2 s after you pause).
3. **Hands-free or push-to-talk:** Local VAD + speech-style presets (`whisper`, `dysphonic`, `silent`, `custom`) adapt gain and pause timing to how you speak.
4. **Type anywhere:** Words appear in the local Live UI, Typing Test, Listen earbud mode, or directly into any desktop app (Slack, Cursor, Notion, Monkeytype).

**Zero lock-in:** You can [build the band yourself](#build-the-band) and run everything 100% locally (wireless mic mode), with your own `SONIOX_API_KEY` (Fast Mode), or self-hosted on your own Modal and Anthropic accounts with nothing touching our servers or Silently Cloud.

</td>
</tr>
</table>

```text
  Throat Band (XIAO nRF52840)          Your Mac / Windows Laptop                 GPU Recognizer (Modal)
 ┌───────────────────────────┐   BLE  ┌──────────────────────────┐    HTTPS    ┌────────────────────────┐
 │ PDM Mic (16 kHz ADPCM)    │───────▶│ Local VAD + Web UI       │────────────▶│ Fine-tuned Whisper     │
 │ + IMU (833 Hz)            │ or USB │ Live / Typing / Listen   │◀────────────│ + Parakeet + Qwen      │
 └───────────────────────────┘        │ + OS Keystroke Typer     │  NDJSON     │ + Claude settling      │
                                      └──────────────────────────┘             └────────────────────────┘
```

---

## Quick start

### Option A: Desktop App (Silently Cloud, zero Python setup)

No terminal, virtual environment, or Python install required. Works for wireless mic mode right away, or with Silently Cloud. (Need hardware first? See [Build the band](#build-the-band).)

<p>
  <a href="https://github.com/asashepard/silently/releases/latest/download/Silently-macOS.dmg"><strong>Download for Mac (.dmg)</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://github.com/asashepard/silently/releases/latest/download/Silently-Setup.exe"><strong>Download for Windows (.exe)</strong></a>
</p>

1. **Install & launch:** Open the `.dmg` on macOS (drag **Silently** to Applications) or run `Silently-Setup.exe` on Windows (no admin prompt required). Silently runs in your **menu bar / system tray**.
2. **Everything built in:** Includes the desktop window, **Wireless Microphone** for Microsoft Teams / Zoom / Discord, **Fast Mode** instant dictation (zero training), guided **Personal Voice** setup, a **floating dictation pill**, and **built-in keystroke typing** into any active app (Slack, Cursor, Notion, Monkeytype).
3. **Connect & start:** Turn on your band over Bluetooth or plug it in via USB. Use **Wireless Microphone** immediately with zero account, or enter your 6-character access code (claim one at <a href="https://silently.sh/dashboard" target="_blank" rel="noopener noreferrer">silently.sh/dashboard</a>) to start **Fast Mode** right away — and optionally record sentences in **Voice Setup** whenever you want a custom **Personal Voice** model for near-silent closed-mouth speech.

---

### Option B: Run 100% Yourself from Source (Zero Cloud Dependency)

Everything you need to run Silently completely on your own (local normal mic mode, or self-hosted closed-mouth speech on your own Modal and Anthropic accounts with nothing on our servers).

#### 1. Install (Python 3.10+, Windows or macOS)

```bash
git clone https://github.com/asashepard/silently.git
cd silently
python -m venv .venv

# Windows
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps

# macOS
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps
```

#### 2. Open the Setup Hub

```bash
silently
```

This opens **`http://127.0.0.1:8780`** to guide you through connecting your band, choosing **Silently Cloud** or **Self-Hosted**, recording your voice, and training your model, with no manual config files required.

#### 3. Daily use

```bash
silently mic                 # Wireless throat mic for Microsoft Teams, Zoom, Discord, OBS (zero training)
silently fast                # Fast Mode: instant streaming dictation on day 1 (Silently Cloud or SONIOX_API_KEY)
silently run                 # Live UI, Typing Test, and Listen tabs (add --fast for Fast Mode, or Personal Voice)
silently typer --all         # Types what you say into any active app (Windows & macOS)
silently launcher            # Start/stop the live stage view from your phone over Tailscale
silently board status        # Live firmware, battery, charging, gain, link, and sensor health (pdm/imu)
silently board meter         # Live mic, IMU, and battery levels over BLE or USB
silently board reboot        # Soft-reboot the band over USB or Bluetooth LE (REBOOT!)
silently board dfu           # Enter UF2 firmware-upload mode over USB-C (DFU!UF2)
```

---

## Use as a normal microphone

You do **not** have to train a speech model or speak with your mouth closed to use the band. `silently mic` bridges the band's 16 kHz audio (over Bluetooth LE or USB) straight into a virtual microphone on your computer so any app (**Microsoft Teams, Zoom, Discord, OBS**, voice notes, or built-in Mac/Windows dictation) can use it as a regular wireless throat mic with zero cloud account or training — great for soft whispers, quiet/hoarse voices (dysphonia or dysarthria), and noisy rooms.

1. **Install a free virtual audio cable once:**
   - **macOS:** `brew install blackhole-2ch` (from <a href="https://existential.audio/blackhole/" target="_blank" rel="noopener noreferrer">BlackHole</a>)
   - **Windows:** Download and install <a href="https://vb-audio.com/Cable/" target="_blank" rel="noopener noreferrer">VB-Cable</a> (run `VBCABLE_Setup_x64.exe` as Administrator)
2. **Start the bridge** (or click **Wireless Microphone** in the app / `silently` Setup Hub):
   ```bash
   silently mic                 # Auto-detects BlackHole (macOS) or VB-Cable (Windows)
   silently mic --monitor       # Optional: listen through your own speakers/headphones to test
   silently mic --list          # List all output devices
   ```
3. **Select the virtual mic in your app or OS sound settings:**
   - **macOS:** Pick **`BlackHole 2ch`** as your microphone input in Teams, Zoom, Discord, or System Settings.
   - **Windows:** Pick **`CABLE Output (VB-Audio Virtual Cable)`** as your microphone input in Teams, Zoom, Discord, or Windows Sound Settings.

Useful flags: `--hw-gain 40` (hardware mic gain 0 to 80, where 40 is 0 dB for normal speech and 52 to 80 boosts soft whispers or quiet/dysphonic voices), `--gain-db 6` (extra digital boost), `--hp 80` (high-pass filter in Hz to cut clothing/neck thumps; `0` disables).

---

## Fast Mode (zero training) & Personal Voice

- **Fast Mode (`silently fast` or `silently run --fast`):** Start dictating on day 1 with no enrollment recordings. Works great for soft whispers and quiet/hoarse voices using Silently Cloud or your own `SONIOX_API_KEY` in `.env`. Pass `--speech-style whisper|dysphonic|silent|custom` to match how you speak.
- **Personal Voice (`silently enroll` + `silently train`):** Every person's throat acoustics are slightly different — especially for near-silent closed-mouth speech or dysphonic/dysarthric voices. Record a one-time set of sentences (starting at 100 or 250 sentences, up to 1,000+, resumable anytime) and train your own personal 8-model ensemble:

```bash
silently enroll alex          # 1. Guided browser session (choose speech style & sentence target; resumable)
silently train alex           # 2. One command: packs audio, uploads, trains on GPU, publishes & activates
silently run                  # 3. Start dictating with your personal voice model
```

- **One proven 8-model ensemble:** `silently train alex` trains the full 8-model ensemble on your scripted recordings.
- **Two ways to run:**

| | **Silently Cloud** *(Optional Hosted)* | **Self-Hosted** *(100% DIY / BYO Modal)* |
|---|---|---|
| **Setup** | Claim a free 6-character access code at <a href="https://silently.sh/dashboard" target="_blank" rel="noopener noreferrer">silently.sh/dashboard</a> | Log into your own <a href="https://modal.com" target="_blank" rel="noopener noreferrer">Modal</a> + Anthropic accounts (zero Silently servers involved) |
| **Cost** | Pay-as-you-go prepaid compute top-ups ($10 or $50) on <a href="https://silently.sh/dashboard" target="_blank" rel="noopener noreferrer">silently.sh/dashboard</a> | Modal includes **$30/mo free GPU credits** |
| **Enrollment audio** | Optional opt-in checkbox to help improve multi-speaker models, or leave unchecked for private training (audio deleted right after training) | Stays 100% inside your own Modal account |
| **Live speech** | Processed in memory, never stored on our servers | Processed on your own Modal GPU |

*(In Self-Hosted mode, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY=...` first if running directly from the CLI; `silently train` automatically opens Modal login and creates your `silently-anthropic` secret from `.env` if needed.)*

---

## Build the band

Build a working Silently throat band on a workbench in about 30 to 45 minutes with basic soldering skills and **no 3D printer** (matching the workbench prototype in [assets/prototype.jpg](assets/prototype.jpg)).

### Parts & tools (Bill of Materials)

| Item | Exact specification & notes |
|---|---|
| **Microcontroller + Mic + IMU** | <a href="https://www.seeedstudio.com/Seeed-XIAO-BLE-Sense-nRF52840-p-5253.html" target="_blank" rel="noopener noreferrer"><strong>Seeed Studio XIAO nRF52840 Sense</strong></a> (**must** be the **Sense** variant, SKU `102010469`, which includes the onboard PDM digital microphone and `LSM6DS3TR-C` 6-axis IMU; the standard non-Sense XIAO nRF52840 lacks both) |
| **Battery** | **3.7 V 100 to 150 mAh single-cell LiPo** with built-in protection circuit (PCM), ~20 to 26 mm long (such as a `401230` 100 mAh or Adafruit `1317` 150 mAh cell). Optional: miniature inline slide switch or 2-pin JST-PH / micro connector on `BAT+` for a hard travel disconnect |
| **Acoustic throat seal** | **Small or medium silicone in-ear earbud tip** (standard 4 to 5 mm bore IEM replacement tip, trimmed/seated flush around the PDM mic port to form a closed air cavity against the skin) |
| **Attachment / adhesive** | Thin double-sided acrylic/VHB ring tape (e.g., 3M 300LSE or thin electronics mounting tape) or neutral-cure silicone adhesive around the outer skirt of the earbud tip (**never** let tape or glue cover or enter the PDM mic hole) |
| **Neck strap & insulation** | Soft 15 to 25 mm wide hook-and-loop (Velcro), elastic, or fabric neck strap (~38 to 45 cm adjustable to your neck), Kapton polyimide tape + thin heat-shrink tubing for insulation and strain relief, and 28 to 30 AWG flexible silicone wire (if extending leads) |
| **Tools** | Temperature-controlled soldering iron, rosin-core solder, flush cutters, tweezers, multimeter, and a **data-capable USB-C cable** (charge-only cables cannot flash firmware or stream USB audio) |

### Step 1: Flash the firmware first (before soldering the battery)

Always flash and verify the XIAO over USB-C **before** soldering a live LiPo battery to the bottom pads.

#### Option 1: Arduino CLI (reproducible 3-command setup)

1. Install `arduino-cli`, add Seeed's board index URL, and install the `Seeeduino:nrf52` core (`1.1.13`):
   ```bash
   arduino-cli config init
   arduino-cli config add board_manager.additional_urls https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json
   arduino-cli core update-index && arduino-cli core install Seeeduino:nrf52@1.1.13
   ```
2. If the board does not enumerate or upload fails, put it in bootloader mode by double-tapping the tiny hardware `RST` button next to the USB-C port (the LED pulses and a `XIAO-SENSE` USB drive mounts).
3. Compile and upload [`firmware/silently/silently.ino`](firmware/silently/silently.ino) (replace `<PORT>` with `COMx` on Windows or `/dev/cu.usbmodem*` on macOS):
   ```bash
   arduino-cli compile --fqbn Seeeduino:nrf52:xiaonRF52840Sense --output-dir firmware/silently/build firmware/silently
   arduino-cli upload  --fqbn Seeeduino:nrf52:xiaonRF52840Sense --input-dir firmware/silently/build -p <PORT>
   ```

#### Option 2: Arduino IDE 2.x

1. Open **Settings -> Additional boards manager URLs** and add `https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json`.
2. Open **Boards Manager**, search `Seeed nRF52`, and install **Seeed nRF52 Boards (`1.1.13`)**. Do **not** install *Seeed nRF52 mbed-enabled Boards*: the firmware uses `Adafruit_TinyUSB.h`, `PDM.h`, and `bluefruit.h` from the non-mbed `Seeeduino:nrf52` package.
3. Select **Tools -> Board -> Seeed nRF52 Boards -> Seeed XIAO nRF52840 Sense**, pick your USB serial port, open [`firmware/silently/silently.ino`](firmware/silently/silently.ino), and click **Upload**.

#### Quick bench check over USB

Run `silently board status --link usb` or `silently board meter --link usb` (do not use a plain text serial monitor, since the firmware streams binary `0xA5 0x5A` audio/IMU frames alongside `silently 2` status packets and prioritizes USB while the port is open).

Status & LED behavior in **`silently 2`** ([`firmware/silently/silently.ino`](firmware/silently/silently.ino)):

- **Green blinking every 500 ms:** Streaming over USB Serial (`115200` baud framing; USB takes priority whenever a host program has the serial port open).
- **Green short 20 ms flash every 5 seconds:** Connected and streaming over 2 Mbps Bluetooth LE (`silently`, service `73696c65-6e74-0001-8000-00805f9b34fb`).
- **Off (when unplugged and idle):** Low-power Bluetooth LE standby (`500 ms` advertising with the PDM mic and accelerometer powered down automatically, giving roughly **7–14 weeks of standby** on a 100–150 mAh LiPo; `Bluefruit.autoConnLed` is disabled to save power).
- **Non-halting sensor health (`pdm=err` / `imu=missing`):** Unlike older firmware, `silently 2` never halts on a red LED in a sealed enclosure (a 10 s hardware watchdog also guards against hangs). Instead, microphone or accelerometer faults are reported live in the status line (`pdm=err`, `imu=missing`), automatically retried for PDM stalls, and surfaced in `silently board status` and the desktop app.
- **Maintenance commands (no enclosure teardown):** `silently board reboot` sends `REBOOT!` over USB or BLE for a clean soft reset; `silently board dfu` sends `DFU!UF2` over **USB-C only** to mount the `XIAO-SENSE` UF2 upload drive without pressing the hardware `RST` button.

### Step 2: Solder & insulate the LiPo battery

Locate the `BAT+` and `BAT-` solder pads on the underside (back) of the XIAO nRF52840 Sense:

```text
Underside of Seeed XIAO nRF52840 Sense (USB-C at top, looking at back pads)

        ┌────[ USB-C Port ]────┐
        │ 5V               D0  │
        │ GND              D1  │
        │ 3V3       [-]    D2  │
        │           [BAT-]     │  <- Black wire (negative) to BAT-
        │ D10       [BAT+] D3  │  <- Red wire (positive) to BAT+
        │ D9        [+]    D4  │     ("BAT" silkscreen sits just below +)
        │ D8     (SWD)     D5  │
        │ D7 [NFC]         D6  │
        └──────────────────────┘
  (Note: BAT- and BAT+ sit slightly right of center toward D2/D3;
   always verify the white - / + / BAT silkscreen marks on your PCB)
```

1. Mask the surrounding underside pads and components with **Kapton polyimide tape**, leaving only `BAT+` and `BAT-` exposed.
2. Pre-tin both `BAT+` and `BAT-` pads with a small dome of solder.
3. If your LiPo has a JST plug, snip **one wire at a time** (never cut both leads together with metal cutters, or you will dead-short the battery). Strip ~1.5 mm of insulation and pre-tin each tip. (If adding an inline power switch or 2-pin micro connector, splice it in series on the red `BAT+` lead.)
4. Verify polarity with a multimeter, then solder **Red -> `BAT+`** and **Black -> `BAT-`** one wire at a time. Reverse polarity will destroy the onboard charger IC.
5. Check for stray strands or solder bridges, then cover the joints with a strip of Kapton tape for insulation and mechanical strain relief.

> **Charging & `P0.14` safety note:** Plugging into standard 5 V USB-C charges the LiPo automatically through the XIAO's onboard charger at the safe **50 mA** default (ideal for 100 to 150 mAh cells; do **not** short the high-current `CHG` solder pad on a small cell). Per Seeed's hardware advisory, [`silently.ino`](firmware/silently/silently.ino) drives `VBAT_ENABLE` (`P0.14`) `LOW` on the very first line of `setup()`, safely enabling the `1M/510k` voltage divider so `PIN_VBAT` (`P0.31`) reads battery voltage (`batt_mv`, ~`4200 mV` full down to ~`3300` to `3500 mV` low) without exposing `P0.31` to full battery voltage during charging.

### Step 3: Build the acoustic throat seal (most important for signal quality)

On the XIAO nRF52840 Sense, the tiny PDM microphone port sits on the component side near the end opposite the USB-C port. In open air it picks up room noise rather than faint closed-mouth vocal-tract vibrations. Seating a soft silicone earbud tip around that port creates a **sealed acoustic coupling chamber** against your neck skin, boosting closed-mouth speech signal while rejecting ambient air noise.

```text
Acoustic cross-section (side view, worn against the neck)

  Neck skin    ============================================
                    \                              /
  Silicone tip       \     Sealed air pocket      /   <- Airtight rim on skin
  (4-5 mm bore)       \____     (cavity)     ____/
                           |                |
  Adhesive ring    ========'                '======== <- Perimeter seal ONLY
  XIAO Sense PCB   -----[PDM Mic Port]---------------    (NO glue in mic hole!)
  Kapton + LiPo    -----[  Battery   ]---------------
  Soft neckband    ==================================
```

1. Find the tiny PDM microphone hole on the top (component) face of the XIAO Sense (opposite the USB-C connector).
2. Take a small or medium silicone in-ear earbud tip (4 to 5 mm center bore) and trim the rear stem flat if needed so the soft outer skirt sits flush against the PCB, with the center bore aligned straight over the PDM mic hole.
3. Bond **only the outer perimeter** of the silicone skirt to the PCB using a thin ring of double-sided acrylic tape (such as 3M 300LSE) or a tiny toothpick bead of neutral-cure silicone adhesive (avoid cyanoacrylate/superglue near the mic).
4. **Do:** Keep the center bore and PDM mic hole 100% open and clean, and check that the entire base perimeter is sealed airtight (even a tiny air leak around the flange drops low-frequency throat signal by 15 to 20 dB).
5. **Do not:** Never let tape, silicone, or hot glue touch or plug the PDM mic hole.

### Step 4: Mount on the soft neckband & fit placement

1. Wrap or sleeve the Kapton-insulated LiPo behind or beside the XIAO onto your soft 15 to 25 mm neck strap (using Kapton tape, thin heat-shrink wrap, or stitched/Velcro fabric), keeping:
   - The silicone earbud tip facing **inward** toward your skin.
   - The **USB-C port clear** on one edge for charging and wired USB mode.
   - The RGB status LED visible from the side.
2. **Where to wear it:** Position the silicone rim slightly off-center to one side of your larynx / thyroid cartilage (above the collarbone, never pressing straight against the front of your windpipe). Adjust the strap so it sits snug enough to hold a continuous light skin seal without feeling tight.
3. **Stay consistent:** Wearing the band in the same spot between enrollment and daily dictation makes a large difference in closed-mouth recognition accuracy.

### Step 5: Bench test & troubleshooting

1. **Unplug USB-C** so the band advertises over Bluetooth LE as **`silently`**.
2. Put the band on your neck and run a live check:
   - `silently board meter` connects over Bluetooth LE by default and prints live levels (`mic` in dBFS, `hold`, `peak`, `vib` in mg, `dropped`).
   - `silently mic --monitor` lets you hear what the band hears in real time through your headphones.
   - Running `silently run` (or the **Setup Hub** / `silently enroll` band check) reads the board's status line and battery voltage.
3. Sit quietly for 2 seconds, then hum or mouth a closed-mouth sentence:
   - Watch `mic` rise cleanly from the quiet floor (around `-65` to `-55 dBFS`) up into roughly `-35` to `-15 dBFS` (or higher while humming) with `dropped 0`.
   - In the firmware status line printed by `silently run` or `silently enroll`, verify `link=ble`, `imu=on`, `codec=adpcm`, `batt_mv` around `3600` to `4200`, `ble_drops=0`, and `overruns=0`.

| Symptom | Cause & fix |
|---|---|
| **Band not found over Bluetooth (`silently`)** | Close Arduino Serial Monitor or any program holding the USB COM port (`silently.ino` prioritizes USB whenever a serial port is open). Confirm the LiPo is charged (`batt_mv >= 3500`), Bluetooth is turned on, and (on macOS) Silently has Bluetooth permission in **System Settings > Privacy & Security > Bluetooth**. |
| **Weak or muffled throat signal** | Check for an air gap around the silicone tip skirt (on either the PCB or neck skin), make sure no adhesive blocked the mic port, slide the tip slightly closer to the side of the larynx, and test higher hardware gain (`silently board meter --gain 60` or `silently mic --monitor --hw-gain 60`). |
| **Compile error on `bluefruit.h` or `Adafruit_TinyUSB.h`** | Wrong board package installed. Remove *Seeed nRF52 mbed-enabled Boards* and install **Seeed nRF52 Boards (`Seeeduino:nrf52` `1.1.13`)**. |
| **Upload fails or no COM port appears** | Use a data-capable USB-C cable (not charge-only). If the band is already running `silently 2`, run `silently board dfu` (USB-C only) to enter upload mode automatically, or double-tap the tiny `RST` button next to USB-C until `XIAO-SENSE` mounts. |
| **Status reports `pdm=err` (Band Mic Error)** | `PDM.begin(1, 16000)` failed or stalled. Try `silently board reboot` (or **Restart Band** in the tray menu), confirm your board is the **Sense** model (`102010469`), and verify it was compiled for `Seeeduino:nrf52:xiaonRF52840Sense`. |
| **Status reports `imu=missing`** | The `LSM6DS3TR-C` accelerometer (`0x6A`) did not respond on I2C (audio still works). Try `silently board reboot` or re-flash `xiaonRF52840Sense`. |
| **Audio clipping (`peak` near `0 dBFS`)** | Lower hardware mic gain (`--gain 30` or `--hw-gain 30`; default `40` is `0 dB`). |

---

## Reference

<details>
<summary><strong>Repository layout</strong></summary>

```text
silently/
├── firmware/silently/    # XIAO nRF52840 Sense firmware (BLE "silently" + USB, IMA-ADPCM + IMU)
├── silently/
│   ├── cli.py            # Unified `silently` CLI
│   ├── app.py            # Local Setup / Mic Bridge / Enroll / Train web hub
│   ├── mic.py            # Virtual microphone bridge (`silently mic`, BlackHole / VB-Cable)
│   ├── board.py          # USB / Bluetooth LE board link & recorder
│   ├── adpcm.py          # Pure-Python IMA-ADPCM decoder (works on Python 3.10+)
│   ├── detector.py       # Hands-free speech detector (VAD + IMU)
│   ├── audio_out.py      # Earbud TTS playback for the Listen tab
│   ├── config.py         # Local user settings (data/config.json, gitignored)
│   ├── desktop/          # Native Mac/Windows desktop shell, tray, floating pill, typer & auto-updater
│   ├── demo/             # Live UI (Live, Typing Test, Listen, stage view), OS typer, phone launcher
│   ├── enroll/           # Guided speaker enrollment & Signal Game
│   ├── recognizer/       # Modal GPU service + Whisper/Parakeet/Qwen/Claude ensemble
│   └── train/            # Dataset prep, parallel Modal GPU training, and end-to-end eval
├── packaging/            # Windows (.exe) and macOS (.dmg) standalone installer builders
├── prompts/              # Scripted sentence lists for enrollment and practice
├── assets/               # README visuals
└── data/                 # Local-only recordings, sessions, and run outputs (gitignored)
```

</details>

<details>
<summary><strong>Advanced configuration (environment variables)</strong></summary>

| Variable | Default | Description |
|---|---|---|
| `SILENTLY_APP` | `silently-recognizer` | Modal app name for self-hosted recognizer |
| `SILENTLY_MODELS_VOLUME` | `silently-models` | Modal volume holding trained speaker models |
| `SILENTLY_TRAIN_VOLUME` | `silently-train` | Modal volume for training runs |
| `SILENTLY_ANTHROPIC_SECRET` | `silently-anthropic` | Modal secret containing `ANTHROPIC_API_KEY` |
| `SILENTLY_SET` | `n4d12` | Preset ensemble (`n4d12`, `n4`, `n3`, `accurate`, `small`) |
| `SILENTLY_TAGS` | *(from config / `SILENTLY_SET`)* | Comma-separated model tags to serve |
| `SILENTLY_JUDGE_STYLE` | `rich_fast_open` | Claude settling prompt style |
| `SILENTLY_URL` | *(from config)* | Recognizer endpoint URL |
| `SILENTLY_TOKEN` | *(from config)* | Silently Cloud Bearer token |
| `SILENTLY_DATA_DIR` | `./data` | Override local `takes/`, `sessions/`, `runs/` root |

</details>

---

## License & commercial use

The source code and firmware are source-available under **[PolyForm Noncommercial 1.0.0](LICENSE)** for personal, educational, and non-commercial research use. Users with an active, funded Silently Cloud compute account also have permission to use Silently for personal and workplace dictation.

**Patent pending (Sediment Labs, Inc.).** Manufacturing, selling, or deploying Silently as a commercial product or hosted service requires a commercial license. Email Asa directly at **[asa.shepard@gmail.com](mailto:asa.shepard@gmail.com)**.
