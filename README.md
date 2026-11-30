<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg">
  <img alt="Silently" src="assets/wordmark-light.svg" width="380">
</picture>

### Type by talking with your mouth closed.

A throat-worn wearable and speech recognizer that turns near-silent, closed-mouth speech into text on **Mac and Windows**. Build the band and self-host 100% on your own accounts with nothing on our servers, or order an early hand-assembled band.

<p>
  <a href="https://silently.sh" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/early%20band-%2449%20at%20silently.sh-2563eb?style=flat-square" alt="Early Band $49"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS-111111?style=flat-square" alt="Windows & macOS">
  <img src="https://img.shields.io/badge/hardware-XIAO%20nRF52840-00a86b?style=flat-square" alt="Seeed XIAO nRF52840 Sense">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0-6b7280?style=flat-square" alt="PolyForm Noncommercial 1.0"></a>
</p>

<p>
  <a href="https://silently.sh/#demo" target="_blank" rel="noopener noreferrer"><strong>Watch the 0:27 Demo</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://silently.sh" target="_blank" rel="noopener noreferrer"><strong>Get the $49 Band</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a>
  &nbsp;&middot;&nbsp;
  <a href="#use-as-a-normal-microphone">Normal Mic Mode</a>
  &nbsp;&middot;&nbsp;
  <a href="#enroll--train-your-voice">Enroll &amp; Train</a>
  &nbsp;&middot;&nbsp;
  <a href="#hardware--firmware">Hardware</a>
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
  <img src="assets/prototype.jpg" alt="Early Silently prototype on the workbench: Seeed XIAO nRF52840 Sense with sealed throat mic, 100 mAh LiPo battery, and black elastic neckband" width="100%">
  <br>
  <sub>Actual early prototype on the workbench (XIAO nRF52840 Sense, sealed mic tip, 100 mAh LiPo, elastic neckband).</sub>
</td>
<td width="62%" valign="top">

You wear a small sealed acoustic microphone on your throat (a **Seeed XIAO nRF52840 Sense** + 100 mAh LiPo on a soft elastic neckband, not EMG) that picks up the faint internal sound of closed-mouth speech. Works best in a quiet space (the current single-mic design still hears loud room noise).

1. **Stream over BLE or USB:** 16 kHz audio (IMA-ADPCM over 2 Mbps Bluetooth LE) + 833 Hz accelerometer.
2. **Hands-free or push-to-talk:** Local VAD detects when a closed-mouth sentence starts and ends, ignoring voiced speech and bumps.
3. **Speaker-adapted recognition:** A fast multi-model Whisper + Parakeet + LLM ensemble on Modal turns your speech into text in about 1 second after you pause (0.8 s in the demo, typically 1 to 2 s in daily use).
4. **Type anywhere:** Words appear in the local Live UI, Typing Test, Listen earbud mode, or directly into any desktop app (Slack, Cursor, Notion, Monkeytype).

**Zero lock-in:** You can build the band yourself and run everything 100% locally (wireless mic mode) or self-hosted on your own Modal and Anthropic accounts with nothing touching our servers or Silently Cloud.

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

Best for band owners and anyone using Silently Cloud. No terminal, virtual environment, or Python install required.

<p>
  <a href="https://github.com/asashepard/silently/releases/latest/download/Silently-macOS.dmg"><strong>Download for Mac (.dmg)</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://github.com/asashepard/silently/releases/latest/download/Silently-Setup.exe"><strong>Download for Windows (.exe)</strong></a>
</p>

1. **Install & launch:** Open the `.dmg` on macOS (drag **Silently** to Applications) or run `Silently-Setup.exe` on Windows (no admin prompt required). Silently runs in your **menu bar / system tray**.
2. **Everything built in:** Includes the desktop window, **Use band as microphone** (virtual mic bridge), guided voice setup, a **floating dictation pill**, and **built-in keystroke typing** into any active app (Slack, Cursor, Notion, Monkeytype).
3. **Connect & start:** Turn on your band over Bluetooth or plug it in via USB. Use **Use band as microphone** immediately with zero training, or enter your 6-character access code (claim one at <a href="https://silently.sh/dashboard" target="_blank" rel="noopener noreferrer">silently.sh/dashboard</a>), click **Open voice setup** to record sentences, click **Train my model**, and click **Start Dictating**.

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
silently mic                 # Use the band as a normal wireless/USB mic in any app (no training needed)
silently run                 # Opens Live, Typing Test, and Listen tabs (closed-mouth speech)
silently typer --all         # Types what you say into any active app (Windows & macOS)
silently launcher            # Start/stop the live stage view from your phone over Tailscale
silently board meter         # Check live mic, IMU, and battery levels over BLE or USB
```

---

## Use as a normal microphone

You do **not** have to use Silently only for closed-mouth speech or train a speech model to use the band. `silently mic` bridges the band's 16 kHz audio (over Bluetooth LE or USB) straight into a virtual microphone on your computer so any app (Zoom, Discord, OBS, voice notes, or built-in Mac/Windows dictation) can use it as a regular wireless throat mic with zero cloud account or training.

1. **Install a free virtual audio cable once:**
   - **macOS:** `brew install blackhole-2ch` (from <a href="https://existential.audio/blackhole/" target="_blank" rel="noopener noreferrer">BlackHole</a>)
   - **Windows:** Download and install <a href="https://vb-audio.com/Cable/" target="_blank" rel="noopener noreferrer">VB-Cable</a> (run `VBCABLE_Setup_x64.exe` as Administrator)
2. **Start the bridge** (or click **Use band as microphone** in the app / `silently` Setup Hub):
   ```bash
   silently mic                 # Auto-detects BlackHole (macOS) or VB-Cable (Windows)
   silently mic --monitor       # Optional: listen through your own speakers/headphones to test
   silently mic --list          # List all output devices
   ```
3. **Select the virtual mic in your app or OS sound settings:**
   - **macOS:** Pick **`BlackHole 2ch`** as your microphone input.
   - **Windows:** Pick **`CABLE Output (VB-Audio Virtual Cable)`** as your microphone input.

Useful flags: `--hw-gain 40` (hardware mic gain 0 to 80, where 40 is 0 dB for normal speech and 60 to 80 boosts soft whispers), `--gain-db 6` (extra digital boost), `--hp 80` (high-pass filter in Hz to cut clothing/neck thumps; `0` disables).

---

## Enroll & train your voice

Every person's throat acoustics are slightly different, so you record a one-time set of scripted sentences and train your own personal model. **Three commands total** (or click the buttons in `silently`):

```bash
silently enroll alex          # 1. Guided browser session (band check, practice, scripted sentences; resumable)
silently train alex           # 2. One command: packs audio, uploads, trains on GPU, publishes & activates
silently run                  # 3. Start typing with your mouth closed
```

- **Quick first taste vs. best accuracy:** `silently train alex` defaults to `--recipe fast` (3 models, fast to train). Pass `--recipe default` for the full 8-model ensemble once you've recorded all 1,000 sentences.
- **Two ways to run:**

| | **Silently Cloud** *(Optional Hosted)* | **Self-Hosted** *(100% DIY / BYO Modal)* |
|---|---|---|
| **Setup** | Enter the 6-character access code shown after checkout (or claim one at <a href="https://silently.sh/dashboard" target="_blank" rel="noopener noreferrer">silently.sh/dashboard</a>) | Log into your own <a href="https://modal.com" target="_blank" rel="noopener noreferrer">Modal</a> + Anthropic accounts (zero Silently servers involved) |
| **Cost** | $5 starter credit included with band ($3 fast 3-model training, $7 full 8-model training; live dictation at Modal GPU + Claude cost + 25%, roughly $2 to $3/hr active); optional $5 to $200 top-ups | Modal includes **$30/mo free GPU credits** |
| **Enrollment audio** | Optional opt-in: share scripted audio to earn **+$5 credit (500 verified sentences) or +$10 total (1,000 verified sentences)** after training completes, or leave unchecked to train privately and delete audio after training | Stays 100% inside your own Modal account |
| **Live speech** | Processed in memory, never stored on our servers | Processed on your own Modal GPU |

*(In Self-Hosted mode, `silently train` automatically opens Modal login and creates your `silently-anthropic` secret from `.env` if needed.)*

---

## Hardware & firmware

- **Board:** <a href="https://www.seeedstudio.com/Seeed-XIAO-BLE-Sense-nRF52840-p-5253.html" target="_blank" rel="noopener noreferrer">Seeed XIAO nRF52840 Sense</a> (onboard PDM microphone + LSM6DS3TR-C accelerometer)
- **Battery:** 100 mAh LiPo soldered to `BAT+`/`BAT-` (the firmware drives `P0.14` LOW immediately on boot per Seeed's divider safety note and keeps charging at the safe 50 mA default)
- **Acoustic seal:** Small silicone earbud tip sealed over the PDM mic port, mounted on a soft elastic neckband
- **Bluetooth LE:** Advertises as **`silently`** (service `73696c65-6e74-0001-8000-00805f9b34fb`)

<details>
<summary><strong>Compile &amp; flash firmware (arduino-cli)</strong></summary>

Requires `arduino-cli` with the `Seeeduino:nrf52` (1.1.13) board package installed:

```powershell
arduino-cli compile --fqbn Seeeduino:nrf52:xiaonRF52840Sense --output-dir firmware\silently\build firmware\silently
arduino-cli upload  --fqbn Seeeduino:nrf52:xiaonRF52840Sense --input-dir firmware\silently\build -p COMx
```

</details>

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
│   ├── demo/             # Live UI (Live, Typing Test, Listen, stage view), OS typer, phone launcher
│   ├── enroll/           # Guided speaker enrollment & Signal Game
│   ├── recognizer/       # Modal GPU service + Whisper/Parakeet/Qwen/Claude ensemble
│   └── train/            # Dataset prep, parallel Modal GPU training, and end-to-end eval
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

The source code and firmware are source-available under **[PolyForm Noncommercial 1.0.0](LICENSE)** for personal, educational, and non-commercial research use. Buying an official Silently band or using Silently Cloud includes permission to use Silently for personal and workplace dictation.

**Patent pending (Sediment Labs, Inc.).** Manufacturing, selling, or deploying Silently as a commercial product or hosted service requires a commercial license. Email Asa directly at **[asa.shepard@gmail.com](mailto:asa.shepard@gmail.com)**.
