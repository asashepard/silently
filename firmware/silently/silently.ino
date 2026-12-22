// silently: streams the Seeed XIAO nRF52840 Sense's onboard PDM mic (16 kHz, 16-bit mono)
// and its LSM6DS3TR-C accelerometer (~833 Hz, x/y/z) to the computer, over USB serial when
// a program has the port open, otherwise over Bluetooth LE (so it runs on its own battery).
//
// Board package: Seeeduino:nrf52 ("Seeed nRF52 Boards" 1.1.13), board "Seeed XIAO nRF52840 Sense".
// Uploads through the board's existing bootloader; nothing else on the board changes.
//
// Every frame is: A5 5A | type (1 byte) | payload length (u16 LE) | payload
//   type 1, audio: u32 index of the first sample, then int16 samples          (USB)
//   type 4, audio: u32 index of the first sample, int16 predictor, u8 step     (Bluetooth)
//                  index, u8 0, then IMA-ADPCM, 4 bits per sample, first sample in
//                  the high nibble (Python's audioop.adpcm2lin with that state decodes it).
//                  Each frame carries the codec state, so a lost packet costs only itself.
//   type 2, imu:   u32 audio-sample index at the first reading, then int16 x,y,z triples
//                  (the accelerometer's FIFO holds readings, so none are skipped)
//   type 3, text:  ASCII status line
// A gap in audio indices means samples were dropped. Over Bluetooth the frames are one
// byte stream, cut into notifications of up to MTU - 3 bytes.
//
// Bluetooth: name "silently" (overrideable with -DBLE_NAME=\"...\"); service SILENTLY_SVC;
// the stream notifies on SILENTLY_DATA; commands are written to SILENTLY_CMD.
//
// Commands from the computer, one per line (or one per Bluetooth write):
//   g<0..80>  mic gain in 0.5 dB steps, 40 = 0 dB (nRF52840 PDM GAINL/GAINR)
//   i0 / i1   accelerometer off (power-down) / on
//   c0 / c1   Bluetooth audio raw (type 1) / ADPCM (type 4, the default)
//   f0 / f1   accelerometer at 833 Hz (default) / 3.33 kHz
//   a2/a4/a8  accelerometer full-scale range: +/-2g (default), +/-4g, +/-8g
//   ?         send a status line now
//   REBOOT!   clean soft reset (USB or BLE)
//   DFU!UF2   enter UF2 + serial bootloader (USB ONLY, SoftDevice-safe; mounts XIAO-SENSE)
//
// Battery: P0.14 is driven LOW at once and kept LOW. The board package's startup code drives
// it HIGH, which leaves P0.31 exposed to the full battery voltage while charging (Seeed's
// warning); LOW connects the 1M/510k divider, which is also how the voltage is read.
// P0.13 (HICHG) stays INPUT (50 mA safe charge current for 100-150 mAh cells).
// P0.17 (~CHG, Arduino D23) stays plain INPUT (no pull-up) and is sampled only when VBUS=1.

#include <Adafruit_TinyUSB.h>
#include <PDM.h>
#include <bluefruit.h>
#include <string.h>

#define FW_NAME "silently 2"

#ifndef BLE_NAME
#define BLE_NAME "silently"
#endif

#define RATE 16000
#define AUDIO_CHUNK 160                 // 10 ms per audio frame
#define RING_SIZE 16384                 // 1 s of audio, power of two
#define RING_MASK (RING_SIZE - 1)

#define IMU_ADDR 0x6A
#define IMU_POLL_USB_MS 8               // drain accelerometer FIFO over USB
#define IMU_POLL_BLE_MS 16              // halve BLE framing overhead while staying well inside FIFO
#define IMU_MAX_BATCH_USB 96            // readings per IMU frame over USB
#define IMU_MAX_BATCH_BLE 24            // 5+4+144 = 153 B, fits in a single MTU>=185 notification
#define PDM_STALL_MS 150                // no mic block for this long: PDM stalled; restart it
#define PDM_WARMUP_BLOCKS 3             // discard ~48 ms of turn-on DC pop after PDM start
#define IMU_SDA 7                       // P0.07
#define IMU_SCL 27                      // P0.27
#define PIN_CHG 23                      // P0.17 (~CHG open-drain from BQ25100, active LOW when VBUS=1)

#define BLE_FLUSH_MS 15                 // send a part-full notification after this long
#define BLE_MAX_PAYLOAD 244             // SoftDevice S140 max ATT MTU 247 - 3
#define BLE_ZOMBIE_MS 15000             // evict connected BLE peer that never subscribes to notifications
#define USB_TX_TIMEOUT_MS 15            // bound USB CDC write so a paused host cannot deadlock loop()
#define WDT_TIMEOUT_S 10                // hardware watchdog timeout (bootloader feeds RR[0])

#define LED_ON LOW                      // XIAO LEDs are active-low

enum { T_AUDIO = 1, T_IMU = 2, T_TEXT = 3, T_ADPCM = 4 };
enum Link { NONE, USB, BLE };

// Fault handlers: never halt permanently in a sealed enclosure with no accessible RST button.
#if !CFG_DEBUG
extern "C" void HardFault_Handler(void) { NVIC_SystemReset(); }
#endif
extern "C" void MemoryManagement_Handler(void) { NVIC_SystemReset(); }
extern "C" void BusFault_Handler(void) { NVIC_SystemReset(); }
extern "C" void UsageFault_Handler(void) { NVIC_SystemReset(); }

// 128-bit UUIDs, little-endian: 73696c65-6e74-0001/2/3-8000-00805f9b34fb ("silent")
static const uint8_t SILENTLY_SVC[16]  = {0xfb, 0x34, 0x9b, 0x5f, 0x80, 0x00, 0x00, 0x80,
                                          0x01, 0x00, 0x74, 0x6e, 0x65, 0x6c, 0x69, 0x73};
static const uint8_t SILENTLY_DATA[16] = {0xfb, 0x34, 0x9b, 0x5f, 0x80, 0x00, 0x00, 0x80,
                                          0x02, 0x00, 0x74, 0x6e, 0x65, 0x6c, 0x69, 0x73};
static const uint8_t SILENTLY_CMD[16]  = {0xfb, 0x34, 0x9b, 0x5f, 0x80, 0x00, 0x00, 0x80,
                                          0x03, 0x00, 0x74, 0x6e, 0x65, 0x6c, 0x69, 0x73};
static BLEService svc(SILENTLY_SVC);
static BLECharacteristic dataChr(SILENTLY_DATA);
static BLECharacteristic cmdChr(SILENTLY_CMD);

// Audio ring: the PDM interrupt writes, loop() reads. Indices count samples since boot.
static int16_t ring[RING_SIZE];
static volatile uint32_t ringWr = 0;
static uint32_t ringRd = 0;
static volatile uint32_t lastBlockTick = 0;
static volatile uint8_t pdmDiscardBlocks = 0;
static volatile bool pdmHasWritten = false;
static int16_t pdmBuf[256];
static uint32_t overruns = 0;
static bool pdmActive = false;
static bool pdmOk = false;
static uint32_t pdmRetryMs = 0;

static int gain = 40;
static bool bleAdpcm = true;

static bool imuOk = false;
static bool imuOn = true;
static uint8_t imuRangeG = 2;           // 2, 4, or 8 (+/-g); default 2 for v0.1.0 parity
static uint8_t imuFsBits = 0x00;        // LSM6DS3TR-C CTRL1_XL FS_XL: 0x00=2g, 0x08=4g, 0x0C=8g
static uint8_t imuPayload[4 + IMU_MAX_BATCH_USB * 6];
static uint32_t imuOverflows = 0;
static uint32_t i2cErrors = 0;
static uint32_t lastImuPollMs = 0;
static uint16_t imuHz = 833;
static bool imuFast = false;
static uint32_t pdmRestarts = 0;

static Link link = NONE;
static uint8_t txBuf[1024];
static uint16_t txLen = 0;
static uint32_t lastFlushMs = 0;
static uint32_t bleDrops = 0;

// BLE link upgrade state machine (paced after link == BLE to avoid LL collisions on macOS/Win/Linux)
static uint8_t bleUpgradeStep = 0;
static uint32_t bleUpgradeAtMs = 0;
static bool bleUpgradeRetried = false;
static uint32_t bleNoSubSinceMs = 0;

// Serial command parser + 8-slot critical-section BLE command ring buffer
static char cmd[16];
static int cmdLen = 0;
#define BLE_CMD_Q_SIZE 8
static char bleCmdQ[BLE_CMD_Q_SIZE][16];
static volatile uint8_t bleCmdHead = 0;
static volatile uint8_t bleCmdTail = 0;

static uint32_t lastStatusMs = 0;
static uint32_t lastBlinkMs = 0;
static uint32_t bootResetReason = 0;

// ------------------------------------------------------------------ helpers

struct BleInfo {
  uint16_t hdl;
  uint16_t mtu;
  uint16_t interval;
  uint16_t dataLen;
  uint8_t phy;
  bool ok;
};

static struct BleInfo getBleInfo() {
  BleInfo r = {BLE_CONN_HANDLE_INVALID, 23, 0, 27, 1, false};
  taskENTER_CRITICAL();
  uint16_t h = Bluefruit.connHandle();
  BLEConnection *c = Bluefruit.Connection(h);
  if (c && c->connected()) {
    r.hdl = h;
    r.mtu = c->getMtu();
    r.interval = c->getConnectionInterval();
    r.dataLen = c->getDataLength();
    r.phy = c->getPHY();
    r.ok = true;
  }
  taskEXIT_CRITICAL();
  return r;
}

static bool bleNotifyEnabled(uint16_t hdl) {
  if (hdl == BLE_CONN_HANDLE_INVALID) return false;
  uint16_t cccd = 0;
  ble_gatts_value_t val = {sizeof cccd, 0, (uint8_t *)&cccd};
  uint32_t err = sd_ble_gatts_value_get(hdl, dataChr.handles().cccd_handle, &val);
  return err == NRF_SUCCESS && (cccd & BLE_GATT_HVX_NOTIFICATION) != 0;
}

static bool usbVbusPresent() {
  uint32_t usbreg = 0;
  sd_power_usbregstatus_get(&usbreg);
  return (usbreg & POWER_USBREGSTATUS_VBUSDETECT_Msk) != 0;
}

static void wdtInit() {
  NRF_WDT->CONFIG = (WDT_CONFIG_SLEEP_Run << WDT_CONFIG_SLEEP_Pos)
                  | (WDT_CONFIG_HALT_Pause << WDT_CONFIG_HALT_Pos);
  NRF_WDT->CRV = (uint32_t)WDT_TIMEOUT_S * 32768UL - 1UL;
  NRF_WDT->RREN = WDT_RREN_RR0_Msk;
  NRF_WDT->TASKS_START = 1;
}

static inline void wdtFeed() {
  NRF_WDT->RR[0] = WDT_RR_RR_Reload;
}

static void ensureHfclk() {
  uint32_t running = 0;
  sd_clock_hfclk_is_running(&running);
  if (!running) sd_clock_hfclk_request();
}

// ------------------------------------------------------------------ IMA-ADPCM (as audioop)

static const int8_t ADPCM_INDEX[16] = {-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8};
static const int16_t ADPCM_STEP[89] = {
  7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73,
  80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494,
  544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499,
  2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487,
  12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};
static int32_t adpcmPred = 0;
static int adpcmIndex = 0;

static uint8_t adpcmNibble(int32_t val) {
  int step = ADPCM_STEP[adpcmIndex];
  int32_t diff = val - adpcmPred;
  uint8_t sign = diff < 0 ? 8 : 0;
  if (sign) diff = -diff;
  uint8_t delta = 0;
  int32_t vpdiff = step >> 3;
  if (diff >= step) { delta = 4; diff -= step; vpdiff += step; }
  step >>= 1;
  if (diff >= step) { delta |= 2; diff -= step; vpdiff += step; }
  step >>= 1;
  if (diff >= step) { delta |= 1; vpdiff += step; }
  adpcmPred += sign ? -vpdiff : vpdiff;
  if (adpcmPred > 32767) adpcmPred = 32767;
  else if (adpcmPred < -32768) adpcmPred = -32768;
  delta |= sign;
  adpcmIndex += ADPCM_INDEX[delta];
  if (adpcmIndex < 0) adpcmIndex = 0;
  if (adpcmIndex > 88) adpcmIndex = 88;
  return delta;
}

// ------------------------------------------------------------------ PDM microphone

static void onPdm() {
  // Runs in PDM_IRQHandler. Read immediately or the library stops the mic.
  int n = PDM.available();
  if (n <= 0) return;
  if (n > (int)sizeof pdmBuf) n = (int)sizeof pdmBuf;
  PDM.read(pdmBuf, n);
  n /= 2;
  lastBlockTick = xTaskGetTickCountFromISR();
  if (pdmDiscardBlocks > 0) {
    pdmDiscardBlocks--;
    return;
  }
  uint32_t wr = ringWr;
  for (int i = 0; i < n; i++) ring[(wr + i) & RING_MASK] = pdmBuf[i];
  __DMB();
  ringWr = wr + n;
  pdmHasWritten = true;
}

static void pdmStop() {
  if (pdmActive) {
    NVIC_DisableIRQ(PDM_IRQn);
    NRF_PDM->EVENTS_STOPPED = 0;
    NRF_PDM->TASKS_STOP = 1;
    uint32_t start = xTaskGetTickCount();
    while (!NRF_PDM->EVENTS_STOPPED && (uint32_t)(xTaskGetTickCount() - start) < ms2tick(5)) {
    }
    PDM.end();
    pdmActive = false;
  }
  // Hold all mic pins LOW while powered down to prevent floating-input leakage.
  pinMode(PIN_PDM_PWR, OUTPUT);
  digitalWrite(PIN_PDM_PWR, LOW);
  pinMode(PIN_PDM_CLK, OUTPUT);
  digitalWrite(PIN_PDM_CLK, LOW);
  pinMode(PIN_PDM_DIN, OUTPUT);
  digitalWrite(PIN_PDM_DIN, LOW);
  // Release 32 MHz HFXO when unplugged so idle current stays ~60-120 uA.
  if (!usbVbusPresent()) {
    uint32_t running = 0;
    sd_clock_hfclk_is_running(&running);
    if (running) sd_clock_hfclk_release();
  }
}

static bool pdmStart() {
  if (pdmActive) return true;
  for (int attempt = 0; attempt < 3; attempt++) {
    pdmDiscardBlocks = PDM_WARMUP_BLOCKS;
    lastBlockTick = xTaskGetTickCount();
    if (PDM.begin(1, RATE)) {
      PDM.setGain(gain);
      pdmActive = true;
      pdmOk = true;
      return true;
    }
    pdmStop();
    delay(20);
  }
  pdmOk = false;
  pdmRetryMs = millis();
  return false;
}

// ------------------------------------------------------------------ output

static void bleFlush(bool all) {
  if (txLen == 0) return;
  BleInfo bi = getBleInfo();
  if (!bi.ok) return;
  uint16_t mtu = bi.mtu > 247 ? 247 : bi.mtu;
  uint16_t chunk = mtu > 3 ? (mtu - 3) : 20;
  if (chunk > BLE_MAX_PAYLOAD) chunk = BLE_MAX_PAYLOAD;

  uint16_t valueHandle = dataChr.handles().value_handle;
  uint16_t sent = 0;
  while (txLen - sent >= chunk || (all && txLen > sent)) {
    uint16_t n = (txLen - sent < chunk) ? (txLen - sent) : chunk;
    ble_gatts_hvx_params_t hvx = {};
    hvx.handle = valueHandle;
    hvx.type = BLE_GATT_HVX_NOTIFICATION;
    hvx.offset = 0;
    hvx.p_len = &n;
    hvx.p_data = txBuf + sent;
    // Non-blocking SoftDevice notify: avoids Bluefruit52Lib _hvn_sem blocking UAF on disconnect.
    uint32_t err = sd_ble_gatts_hvx(bi.hdl, &hvx);
    if (err != NRF_SUCCESS || n == 0) {
      // Retain unsent bytes in txBuf so frames are never truncated mid-stream.
      break;
    }
    sent += n;
  }
  if (sent > 0) {
    memmove(txBuf, txBuf + sent, txLen - sent);
    txLen -= sent;
    lastFlushMs = millis();
  }
}

static bool bleWriteFrame(const uint8_t head[5], const uint8_t *payload, uint16_t len) {
  uint16_t total = (uint16_t)(5 + len);
  if (total > sizeof txBuf) return false;
  if (sizeof txBuf - txLen < total) {
    bleFlush(true);
    if (sizeof txBuf - txLen < total) {
      // Whole-frame drop: preserves exact frame alignment in txBuf.
      bleDrops++;
      return false;
    }
  }
  memcpy(txBuf + txLen, head, 5);
  txLen += 5;
  memcpy(txBuf + txLen, payload, len);
  txLen += len;
  BleInfo bi = getBleInfo();
  uint16_t mtu = (bi.ok && bi.mtu <= 247) ? bi.mtu : 247;
  uint16_t chunk = mtu > 3 ? (mtu - 3) : 20;
  if (chunk > BLE_MAX_PAYLOAD) chunk = BLE_MAX_PAYLOAD;
  if (txLen >= chunk) bleFlush(false);
  return true;
}

static bool sendFrame(uint8_t type, const void *payload, uint16_t len) {
  uint8_t head[5] = {0xA5, 0x5A, type, (uint8_t)len, (uint8_t)(len >> 8)};
  if (link == USB) {
    // Bounded non-blocking USB CDC write: TinyUSB TX FIFO is 256 B (< 329 B audio frame),
    // so write in available-sized chunks with a hard deadline to avoid deadlocking loop().
    uint32_t start = millis();
    while (Serial.availableForWrite() < 64) {
      if (!Serial || (uint32_t)(millis() - start) >= USB_TX_TIMEOUT_MS) {
        overruns++;
        return false;
      }
      delay(1);
    }
    const uint8_t *parts[2] = {head, (const uint8_t *)payload};
    uint16_t lens[2] = {5, len};
    for (int p = 0; p < 2; p++) {
      uint16_t off = 0;
      while (off < lens[p]) {
        if (!Serial) return false;
        int avail = Serial.availableForWrite();
        if (avail > 0) {
          uint16_t want = (uint16_t)(lens[p] - off);
          uint16_t n = (uint16_t)avail < want ? (uint16_t)avail : want;
          size_t wrote = Serial.write(parts[p] + off, n);
          if (wrote == 0) {
            if ((uint32_t)(millis() - start) >= USB_TX_TIMEOUT_MS) {
              overruns++;
              return false;
            }
            delay(1);
          } else {
            off += (uint16_t)wrote;
          }
        } else {
          if ((uint32_t)(millis() - start) >= USB_TX_TIMEOUT_MS) {
            overruns++;
            return false;
          }
          delay(1);
        }
      }
    }
    return true;
  } else if (link == BLE) {
    return bleWriteFrame(head, (const uint8_t *)payload, len);
  }
  return false;
}

static int batteryMv() {
  uint32_t sum = 0;
  for (int i = 0; i < 4; i++) sum += (uint32_t)analogRead(PIN_VBAT);
  // 12-bit 3.6 V full scale through 1M/510k divider (4-sample rounded average)
  return (int)((sum * 3600ULL * 1510ULL + (4ULL * 4096ULL * 510ULL) / 2ULL) / (4ULL * 4096ULL * 510ULL));
}

static void sendStatus() {
  BleInfo bi = (link == BLE) ? getBleInfo() : BleInfo{BLE_CONN_HANDLE_INVALID, 0, 0, 0, 0, false};
  bool vbus = usbVbusPresent();
  int chg = (vbus && digitalRead(PIN_CHG) == LOW) ? 1 : 0;
  char s[384];
  int n = snprintf(
      s, sizeof s,
      "%s name=" BLE_NAME " link=%s gain=%d imu=%s codec=%s batt_mv=%d overruns=%lu imu_overflows=%lu "
      "i2c_errors=%lu ble_drops=%lu imu_hz=%u pdm_restarts=%lu mtu=%u interval_ms=%u data_len=%u phy=%u "
      "id=%08lx vbus=%d chg=%d rst=%lx imu_g=%u pdm=%s",
      FW_NAME, link == USB ? "usb" : "ble", gain, imuOk ? (imuOn ? "on" : "off") : "missing",
      link == BLE && bleAdpcm ? "adpcm" : "raw", batteryMv(), (unsigned long)overruns,
      (unsigned long)imuOverflows, (unsigned long)i2cErrors, (unsigned long)bleDrops, imuHz,
      (unsigned long)pdmRestarts, bi.ok ? bi.mtu : 0, bi.ok ? (bi.interval * 5 / 4) : 0,
      bi.ok ? bi.dataLen : 0, bi.ok ? bi.phy : 0, (unsigned long)NRF_FICR->DEVICEID[0],
      vbus ? 1 : 0, chg, (unsigned long)bootResetReason, (unsigned)imuRangeG, pdmOk ? "ok" : "err");
  if (n <= 0) return;
  if (n >= (int)sizeof s) n = (int)sizeof s - 1;
  sendFrame(T_TEXT, s, (uint16_t)n);
}

static uint32_t audioIndexNow() {
  NVIC_DisableIRQ(PDM_IRQn);
  uint32_t wr = ringWr;
  uint32_t t = lastBlockTick;
  NVIC_EnableIRQ(PDM_IRQn);
  uint32_t dt = (uint32_t)(xTaskGetTickCount() - t);
  if (dt > 512) dt = 0;  // clamp stale tick across idle/startup boundary
  return wr + (uint32_t)((uint64_t)dt * RATE / configTICK_RATE_HZ);
}

// ------------------------------------------------------------------ accelerometer

// The accelerometer's I2C bus is driven directly (TWIM1). The Wire library waits
// forever if a transfer stalls; these give up after a bounded tick timeout and recover.
static void twimPinDisconnect(uint32_t pin) {
  NRF_P0->PIN_CNF[pin] = (GPIO_PIN_CNF_DIR_Input << GPIO_PIN_CNF_DIR_Pos)
                       | (GPIO_PIN_CNF_INPUT_Disconnect << GPIO_PIN_CNF_INPUT_Pos)
                       | (GPIO_PIN_CNF_PULL_Disabled << GPIO_PIN_CNF_PULL_Pos);
}

static void twimPin(uint32_t pin) {
  NRF_P0->PIN_CNF[pin] = (GPIO_PIN_CNF_DIR_Input << GPIO_PIN_CNF_DIR_Pos)
                       | (GPIO_PIN_CNF_INPUT_Connect << GPIO_PIN_CNF_INPUT_Pos)
                       | (GPIO_PIN_CNF_PULL_Pullup << GPIO_PIN_CNF_PULL_Pos)
                       | (GPIO_PIN_CNF_DRIVE_S0D1 << GPIO_PIN_CNF_DRIVE_Pos);
}

static void twimPinOdOut(uint32_t pin) {
  NRF_P0->OUTSET = (1UL << pin);
  NRF_P0->PIN_CNF[pin] = (GPIO_PIN_CNF_DIR_Output << GPIO_PIN_CNF_DIR_Pos)
                       | (GPIO_PIN_CNF_INPUT_Connect << GPIO_PIN_CNF_INPUT_Pos)
                       | (GPIO_PIN_CNF_PULL_Pullup << GPIO_PIN_CNF_PULL_Pos)
                       | (GPIO_PIN_CNF_DRIVE_S0D1 << GPIO_PIN_CNF_DRIVE_Pos);
}

static void twimRecoverBus() {
  // If SDA is held LOW by a wedged slave (e.g. reset mid-transfer), clock SCL 9x and issue STOP.
  twimPin(IMU_SDA);
  twimPin(IMU_SCL);
  delayMicroseconds(5);
  if ((NRF_P0->IN & (1UL << IMU_SDA)) != 0) return;

  twimPinOdOut(IMU_SCL);
  twimPinOdOut(IMU_SDA);
  for (int i = 0; i < 9; i++) {
    NRF_P0->OUTCLR = (1UL << IMU_SCL);
    delayMicroseconds(5);
    NRF_P0->OUTSET = (1UL << IMU_SCL);
    delayMicroseconds(5);
    if ((NRF_P0->IN & (1UL << IMU_SDA)) != 0) break;
  }
  // STOP condition: SDA low -> SCL high -> SDA high
  NRF_P0->OUTCLR = (1UL << IMU_SDA);
  delayMicroseconds(5);
  NRF_P0->OUTSET = (1UL << IMU_SCL);
  delayMicroseconds(5);
  NRF_P0->OUTSET = (1UL << IMU_SDA);
  delayMicroseconds(5);
}

static void twimDisable() {
  NRF_TWIM1->ENABLE = TWIM_ENABLE_ENABLE_Disabled;
  // nRF52840 Errata 89: power-cycle TWIM1 (base 0x40004000) to eliminate idle EasyDMA current.
  *(volatile uint32_t *)0x40004FFC = 0;
  (void)*(volatile uint32_t *)0x40004FFC;
  *(volatile uint32_t *)0x40004FFC = 1;
  twimPinDisconnect(IMU_SDA);
  twimPinDisconnect(IMU_SCL);
}

static void twimInit() {
  NRF_TWIM1->ENABLE = TWIM_ENABLE_ENABLE_Disabled;
  twimRecoverBus();
  twimPin(IMU_SDA);
  twimPin(IMU_SCL);
  NRF_TWIM1->PSEL.SCL = IMU_SCL;
  NRF_TWIM1->PSEL.SDA = IMU_SDA;
  NRF_TWIM1->FREQUENCY = TWIM_FREQUENCY_FREQUENCY_K400;
  NRF_TWIM1->ADDRESS = IMU_ADDR;
  NRF_TWIM1->ENABLE = TWIM_ENABLE_ENABLE_Enabled;
}

static bool twimTransfer(const uint8_t *tx, uint8_t txLen, uint8_t *rx, uint16_t rxLen) {
  if (NRF_TWIM1->ENABLE != TWIM_ENABLE_ENABLE_Enabled) twimInit();
  NRF_TWIM_Type *t = NRF_TWIM1;
  t->EVENTS_STOPPED = 0;
  t->EVENTS_ERROR = 0;
  t->ERRORSRC = t->ERRORSRC;
  t->TXD.PTR = (uint32_t)tx;
  t->TXD.MAXCNT = txLen;
  t->RXD.PTR = (uint32_t)rx;
  t->RXD.MAXCNT = rxLen;
  t->SHORTS = rxLen ? (TWIM_SHORTS_LASTTX_STARTRX_Msk | TWIM_SHORTS_LASTRX_STOP_Msk)
                    : TWIM_SHORTS_LASTTX_STOP_Msk;
  t->TASKS_STARTTX = 1;

  bool ok = true;
  uint32_t start = xTaskGetTickCount();
  uint32_t limit = ms2tick(8) + (uint32_t)(txLen + rxLen) / 25U + 2U;
  while (!t->EVENTS_STOPPED) {
    if (t->EVENTS_ERROR || (uint32_t)(xTaskGetTickCount() - start) > limit) {
      ok = false;
      t->EVENTS_ERROR = 0;
      t->TASKS_STOP = 1;
      uint32_t stopAt = xTaskGetTickCount();
      while (!t->EVENTS_STOPPED && (uint32_t)(xTaskGetTickCount() - stopAt) < ms2tick(3)) {
      }
      if (!t->EVENTS_STOPPED) twimInit();
      break;
    }
  }
  t->EVENTS_STOPPED = 0;
  t->SHORTS = 0;
  if (ok && (t->TXD.AMOUNT != txLen || (rxLen && t->RXD.AMOUNT != rxLen))) ok = false;
  if (!ok) i2cErrors++;
  return ok;
}

static bool imuWrite(uint8_t reg, uint8_t value) {
  uint8_t tx[2] = {reg, value};
  return twimTransfer(tx, 2, NULL, 0);
}

static bool imuRead(uint8_t reg, uint8_t *buf, uint16_t len) {
  uint8_t tx[1] = {reg};
  return twimTransfer(tx, 1, buf, len);
}

static void imuResetFifo() {
  imuWrite(0x0A, 0x00);
  imuWrite(0x0A, imuHz > 1000 ? 0x4E : 0x3E);
}

static void imuSleep() {
  if (!imuOk) return;
  imuWrite(0x10, 0x00);  // CTRL1_XL: power-down (~3 uA)
  imuWrite(0x0A, 0x00);  // FIFO_CTRL5: bypass/off
  twimDisable();
}

static void imuSetRate(bool fast) {
  imuHz = fast ? 3330 : 833;
  uint8_t odr = fast ? 0x90 : 0x70;
  imuWrite(0x10, (uint8_t)(odr | imuFsBits));  // CTRL1_XL: 3.33 kHz / 833 Hz, +/-2/4/8 g
  imuResetFifo();
}

static bool imuBegin() {
  // Power-cycle the IMU cleanly on warm resets (with I2C lines disconnected so ESD diodes don't back-power).
  NRF_TWIM1->ENABLE = TWIM_ENABLE_ENABLE_Disabled;
  twimPinDisconnect(IMU_SDA);
  twimPinDisconnect(IMU_SCL);

  pinMode(PIN_LSM6DS3TR_C_POWER, OUTPUT);
  NRF_P1->PIN_CNF[8] = ((uint32_t)NRF_GPIO_PIN_DIR_OUTPUT << GPIO_PIN_CNF_DIR_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_INPUT_DISCONNECT << GPIO_PIN_CNF_INPUT_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_NOPULL << GPIO_PIN_CNF_PULL_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_H0H1 << GPIO_PIN_CNF_DRIVE_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_NOSENSE << GPIO_PIN_CNF_SENSE_Pos);
  digitalWrite(PIN_LSM6DS3TR_C_POWER, LOW);
  delay(15);
  digitalWrite(PIN_LSM6DS3TR_C_POWER, HIGH);
  delay(20);

  twimInit();

  uint8_t who = 0;
  if (!imuRead(0x0F, &who, 1) || who != 0x6A) {
    twimDisable();
    digitalWrite(PIN_LSM6DS3TR_C_POWER, LOW);
    return false;
  }
  imuWrite(0x12, 0x01);   // CTRL3_C: software reset
  delay(10);
  imuWrite(0x12, 0x44);   // CTRL3_C: block data update, register auto-increment
  imuWrite(0x11, 0x00);   // CTRL2_G: gyro off
  imuWrite(0x08, 0x01);   // FIFO_CTRL3: accelerometer into FIFO, no decimation
  // Start in low-power sleep until a host connects.
  imuWrite(0x10, 0x00);
  imuWrite(0x0A, 0x00);
  twimDisable();
  return true;
}

static void pollImu() {
  if (!imuOk || !imuOn) return;
  uint32_t ms = millis();
  uint32_t pollMs = (link == BLE) ? IMU_POLL_BLE_MS : IMU_POLL_USB_MS;
  if ((uint32_t)(ms - lastImuPollMs) < pollMs) return;
  lastImuPollMs = ms;

  uint8_t st[4];
  if (!imuRead(0x3A, st, 4)) return;
  uint32_t idxNow = audioIndexNow();
  int words = st[0] | ((st[1] & 0x07) << 8);
  if (st[1] & 0x40) {
    imuOverflows++;
    imuResetFifo();
    return;
  }
  int pattern = st[2] | ((st[3] & 0x03) << 8);
  while (pattern != 0 && words > 0) {
    uint8_t skip[2];
    if (!imuRead(0x3E, skip, 2)) return;
    words--;
    pattern = (pattern + 1) % 3;
  }
  int queued = words / 3;
  int maxBatch = (link == BLE) ? IMU_MAX_BATCH_BLE : IMU_MAX_BATCH_USB;
  int n = queued < maxBatch ? queued : maxBatch;
  if (n == 0) return;

  uint32_t span = (uint32_t)((uint64_t)(queued - 1) * RATE / imuHz);
  uint32_t first = (!pdmHasWritten && idxNow < span) ? 0 : (idxNow - span);
  memcpy(imuPayload, &first, 4);
  if (!imuRead(0x3E, imuPayload + 4, (uint16_t)(n * 6))) return;
  sendFrame(T_IMU, imuPayload, (uint16_t)(4 + n * 6));
}

// ------------------------------------------------------------------ audio

static void sendAudio() {
  static uint8_t payload[4 + AUDIO_CHUNK * 2];
  uint32_t wr = ringWr;
  __DMB();
  if ((uint32_t)(wr - ringRd) > RING_SIZE - 1024) {
    ringRd = wr - RING_SIZE / 2;
    overruns++;
  }
  // Cap iterations per loop() and bail immediately on TX stall so wdtFeed() and commands never starve.
  for (int chunks = 0; chunks < 4 && (uint32_t)(wr - ringRd) >= AUDIO_CHUNK; chunks++) {
    memcpy(payload, &ringRd, 4);
    bool ok;
    if (link == BLE && bleAdpcm) {
      int16_t pred = (int16_t)adpcmPred;
      payload[4] = (uint8_t)pred;
      payload[5] = (uint8_t)(pred >> 8);
      payload[6] = (uint8_t)adpcmIndex;
      payload[7] = 0;
      for (int i = 0; i < AUDIO_CHUNK; i += 2) {
        uint8_t hi = adpcmNibble(ring[(ringRd + i) & RING_MASK]);
        uint8_t lo = adpcmNibble(ring[(ringRd + i + 1) & RING_MASK]);
        payload[8 + i / 2] = (uint8_t)((hi << 4) | lo);
      }
      ok = sendFrame(T_ADPCM, payload, 8 + AUDIO_CHUNK / 2);
    } else {
      for (int i = 0; i < AUDIO_CHUNK; i++) {
        int16_t s = ring[(ringRd + i) & RING_MASK];
        memcpy(payload + 4 + i * 2, &s, 2);
      }
      ok = sendFrame(T_AUDIO, payload, sizeof payload);
    }
    ringRd += AUDIO_CHUNK;
    if (!ok || (link == USB && !Serial)) break;
    pollImu();
    wr = ringWr;
    __DMB();
  }
}

// ------------------------------------------------------------------ commands

static void runCommand(const char *c, Link src) {
  if (strcmp(c, "REBOOT!") == 0) {
    delay(20);
    NVIC_SystemReset();
    return;
  }
  if (strcmp(c, "DFU!UF2") == 0) {
    // Strictly USB-only: never let an unauthenticated BLE write strand a sealed unit in bootloader.
    if (src == USB) {
      pdmStop();
      imuSleep();
      delay(20);
      sd_power_gpregret_clr(0, 0xFF);
      sd_power_gpregret_set(0, 0x57);  // DFU_MAGIC_UF2_RESET: mounts XIAO-SENSE + serial DFU
      NVIC_SystemReset();
    }
    return;
  }
  if (c[0] == 'g' && c[1] >= '0' && c[1] <= '9') {
    int g = atoi(c + 1);
    if (g >= 0 && g <= 80) {
      gain = g;
      if (pdmActive) PDM.setGain(gain);
    }
  } else if (c[0] == 'i' && (c[1] == '0' || c[1] == '1')) {
    imuOn = (c[1] == '1');
    if (imuOk) {
      if (imuOn && link != NONE) imuSetRate(imuFast);
      else imuSleep();
    }
  } else if (c[0] == 'c' && (c[1] == '0' || c[1] == '1')) {
    bleAdpcm = (c[1] != '0');
  } else if (c[0] == 'f' && (c[1] == '0' || c[1] == '1')) {
    imuFast = (c[1] != '0');
    if (imuOk && imuOn && link != NONE) imuSetRate(imuFast);
  } else if (c[0] == 'a' && (c[1] == '2' || c[1] == '4' || c[1] == '8') && c[2] == 0) {
    if (c[1] == '2') { imuRangeG = 2; imuFsBits = 0x00; }
    else if (c[1] == '4') { imuRangeG = 4; imuFsBits = 0x08; }
    else { imuRangeG = 8; imuFsBits = 0x0C; }
    if (imuOk && imuOn && link != NONE) imuSetRate(imuFast);
  }
  sendStatus();
}

static void readCommands() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      cmd[cmdLen] = 0;
      if (cmdLen) runCommand(cmd, USB);
      cmdLen = 0;
    } else if (cmdLen < (int)sizeof cmd - 1) {
      cmd[cmdLen++] = c;
    }
  }
  while (true) {
    char c[16];
    bool have = false;
    taskENTER_CRITICAL();
    if (bleCmdTail != bleCmdHead) {
      memcpy(c, bleCmdQ[bleCmdTail], sizeof c);
      bleCmdTail = (uint8_t)((bleCmdTail + 1) % BLE_CMD_Q_SIZE);
      have = true;
    }
    taskEXIT_CRITICAL();
    if (!have) break;
    runCommand(c, BLE);
  }
}

static void onBleCommand(uint16_t conn, BLECharacteristic *chr, uint8_t *data, uint16_t len) {
  (void)conn;
  (void)chr;
  char tmp[16];
  uint16_t n = 0;
  while (n < len && n < sizeof tmp - 1 && data[n] != '\n' && data[n] != '\r') {
    tmp[n] = (char)data[n];
    n++;
  }
  tmp[n] = 0;
  if (!n) return;
  taskENTER_CRITICAL();
  uint8_t next = (uint8_t)((bleCmdHead + 1) % BLE_CMD_Q_SIZE);
  if (next != bleCmdTail) {
    memcpy(bleCmdQ[bleCmdHead], tmp, sizeof tmp);
    bleCmdHead = next;
  }
  taskEXIT_CRITICAL();
}

static void paceBleUpgrades() {
  if (link != BLE || bleUpgradeStep == 0) return;
  uint32_t ms = millis();
  if ((int32_t)(ms - bleUpgradeAtMs) < 0) return;

  BleInfo bi = getBleInfo();
  if (!bi.ok) {
    bleUpgradeStep = 0;
    return;
  }

  uint32_t err = NRF_SUCCESS;
  if (bleUpgradeStep == 1) {
    err = sd_ble_gap_data_length_update(bi.hdl, NULL, NULL);
    if (err == NRF_ERROR_BUSY && !bleUpgradeRetried) {
      bleUpgradeRetried = true;
      bleUpgradeAtMs = ms + 300;
      return;
    }
    bleUpgradeRetried = false;
    bleUpgradeStep = 2;
    bleUpgradeAtMs = ms + 300;
  } else if (bleUpgradeStep == 2) {
    if (bi.phy != BLE_GAP_PHY_2MBPS) {
      ble_gap_phys_t phys = {BLE_GAP_PHY_2MBPS, BLE_GAP_PHY_2MBPS};
      err = sd_ble_gap_phy_update(bi.hdl, &phys);
      if (err == NRF_ERROR_BUSY && !bleUpgradeRetried) {
        bleUpgradeRetried = true;
        bleUpgradeAtMs = ms + 300;
        return;
      }
    }
    bleUpgradeRetried = false;
    bleUpgradeStep = 3;
    bleUpgradeAtMs = ms + 400;
  } else if (bleUpgradeStep == 3) {
    if (bi.interval > 12) {
      // Request 15 ms (Apple Section 41.6 compliant min=15 ms)
      ble_gap_conn_params_t cp = {12, 12, 0, 400};
      err = sd_ble_gap_conn_param_update(bi.hdl, &cp);
      if (err == NRF_ERROR_BUSY && !bleUpgradeRetried) {
        bleUpgradeRetried = true;
        bleUpgradeAtMs = ms + 300;
        return;
      }
      bleUpgradeRetried = false;
      bleUpgradeStep = 4;
      bleUpgradeAtMs = ms + 1500;
    } else {
      bleUpgradeStep = 0;
    }
  } else if (bleUpgradeStep == 4) {
    if (bi.interval > 24) {
      // Fallback if central rejected min==max: request 15-30 ms
      ble_gap_conn_params_t cp = {12, 24, 0, 400};
      sd_ble_gap_conn_param_update(bi.hdl, &cp);
    }
    bleUpgradeStep = 0;
  }
}

static void bleBegin() {
  Bluefruit.autoConnLed(false);
  // 8 HVN slots (~1.3 KB extra SoftDevice RAM): sustains ADPCM+IMU across Win10/macOS/Linux intervals.
  Bluefruit.configPrphConn(247, 100, 8, BLE_GATTC_WRITE_CMD_TX_QUEUE_SIZE_DEFAULT);
  if (!Bluefruit.begin()) {
    uint8_t sd_en = 0;
    sd_softdevice_is_enabled(&sd_en);
    if (sd_en) sd_softdevice_disable();
    Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);
    Bluefruit.begin();
  }
  sd_power_dcdc_mode_set(NRF_POWER_DCDC_ENABLE);
  Bluefruit.setTxPower(4);
  Bluefruit.setName(BLE_NAME);
  Bluefruit.Periph.setConnInterval(12, 24);         // 15-30 ms (Apple BLE Guidelines compliant)
  Bluefruit.Periph.setConnSupervisionTimeout(400);  // 4000 ms (tolerates body shadowing)

  svc.begin();
  dataChr.setProperties(CHR_PROPS_NOTIFY);
  dataChr.setPermission(SECMODE_OPEN, SECMODE_NO_ACCESS);
  dataChr.setMaxLen(BLE_MAX_PAYLOAD);
  dataChr.begin();
  cmdChr.setProperties(CHR_PROPS_WRITE | CHR_PROPS_WRITE_WO_RESP);
  cmdChr.setPermission(SECMODE_NO_ACCESS, SECMODE_OPEN);
  cmdChr.setMaxLen(sizeof cmd);
  cmdChr.setWriteCallback(onBleCommand);
  cmdChr.begin();

  // Primary ADV_IND: Flags (3) + 128-bit UUID (18) + Complete Name "silently" (10) = 31 B exact fit.
  // Eliminates macOS cached-name / dropped-scan-response discovery issues.
  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addService(svc);
  Bluefruit.Advertising.addName();
  Bluefruit.ScanResponse.addName();
  Bluefruit.ScanResponse.addTxPower();
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.setInterval(32, 800);  // 20 ms fast for 30 s, then 500 ms low-power idle
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.start(0);
}

// ------------------------------------------------------------------ main

void setup() {
  if (NRF_WDT->RUNSTATUS) wdtFeed();
  pinMode(VBAT_ENABLE, OUTPUT);    // first: see "Battery" at the top
  digitalWrite(VBAT_ENABLE, LOW);
  pinMode(PIN_CHG, INPUT);         // plain INPUT (no pull-up): avoids phantom current when unplugged

  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_BLUE, OUTPUT);
  digitalWrite(LED_GREEN, !LED_ON);
  digitalWrite(LED_RED, !LED_ON);
  digitalWrite(LED_BLUE, !LED_ON);

  bootResetReason = readResetReason();

  analogReadResolution(12);
  analogSampleTime(40);            // 40 us acquisition required for 338 kOhm VBAT divider
  analogCalibrateOffset();

  Serial.begin(115200);
  PDM.onReceive(onPdm);

  imuOk = imuBegin();
  bleBegin();
  pdmStop();                       // SoftDevice is now active; hold PDM pins LOW & release HFXO if unplugged
  wdtInit();                       // 10 s hardware watchdog for sealed enclosure resilience
}

void loop() {
  wdtFeed();

  BleInfo bi = getBleInfo();
  bool bleSub = bi.ok && bleNotifyEnabled(bi.hdl);

  // Evict zombie BLE connections that never subscribe to notifications (e.g. OS Bluetooth Settings click).
  if (bi.ok && !bleSub) {
    uint32_t ms = millis();
    if (bleNoSubSinceMs == 0) {
      bleNoSubSinceMs = ms ? ms : 1;
    } else if ((uint32_t)(ms - bleNoSubSinceMs) >= BLE_ZOMBIE_MS) {
      sd_ble_gap_disconnect(bi.hdl, BLE_HCI_REMOTE_USER_TERMINATED_CONNECTION);
      bleNoSubSinceMs = 0;
    }
  } else {
    bleNoSubSinceMs = 0;
  }

  // USB wins while a program on the computer has the port open; otherwise Bluetooth.
  Link now = Serial ? USB : (bleSub ? BLE : NONE);
  if (now != link) {
    Link prev = link;
    link = now;
    adpcmPred = 0;
    adpcmIndex = 0;
    txLen = 0;
    digitalWrite(LED_GREEN, !LED_ON);
    digitalWrite(LED_RED, !LED_ON);

    if (link == NONE) {
      bleUpgradeStep = 0;
      pdmStop();
      if (imuOk) imuSleep();
    } else {
      if (prev == NONE) {
        pdmStart();
      } else {
        ensureHfclk();  // guard against TinyUSB releasing HFXO on USB->BLE handoff
      }
      NVIC_DisableIRQ(PDM_IRQn);
      ringRd = ringWr;
      NVIC_EnableIRQ(PDM_IRQn);
      if (imuOk) {
        if (imuOn) imuSetRate(imuFast);
        else imuSleep();
      }
      if (link == BLE) {
        bleUpgradeStep = 1;
        bleUpgradeRetried = false;
        bleUpgradeAtMs = millis() + 300;
      } else {
        bleUpgradeStep = 0;
      }
      lastStatusMs = millis();
      sendStatus();
    }
  }

  if (link == NONE) {
    delay(150);
    return;
  }

  paceBleUpgrades();
  readCommands();
  pollImu();
  sendAudio();

  // Keep 32 MHz HFXO active if USB is unplugged while streaming over BLE.
  if (link == BLE && pdmActive) ensureHfclk();

  // Recover from PDM stalls or initial PDM failure without hanging the board.
  if (pdmActive) {
    NVIC_DisableIRQ(PDM_IRQn);
    uint32_t lastTick = lastBlockTick;
    NVIC_EnableIRQ(PDM_IRQn);
    if ((uint32_t)(xTaskGetTickCount() - lastTick) > ms2tick(PDM_STALL_MS)) {
      pdmStop();
      delay(20);
      pdmStart();
      pdmRestarts++;
    }
  } else if ((uint32_t)(millis() - pdmRetryMs) >= 2000) {
    pdmStart();
  }

  uint32_t ms = millis();
  if ((uint32_t)(ms - lastStatusMs) >= 1000) {
    lastStatusMs = ms;
    sendStatus();
  }
  if (link == USB) {
    if ((uint32_t)(ms - lastBlinkMs) >= 500) {
      lastBlinkMs = ms;
      digitalWrite(LED_GREEN, digitalRead(LED_GREEN) == LED_ON ? !LED_ON : LED_ON);
    }
  } else {
    if ((uint32_t)(ms - lastFlushMs) >= BLE_FLUSH_MS) bleFlush(true);
    digitalWrite(LED_GREEN, (ms % 5000) < 20 ? LED_ON : !LED_ON);
    delay(2);
  }
}
