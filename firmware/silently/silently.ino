// silently: streams the Seeed XIAO nRF52840 Sense's onboard PDM mic (16 kHz, 16-bit mono)
// and its LSM6DS3TR-C accelerometer (~833 Hz, x/y/z) to the computer, over USB serial when
// a program has the port open, otherwise over Bluetooth LE (so it runs on its own battery).
//
// Board package: Seeeduino:nrf52 ("Seeed nRF52 Boards"), board "Seeed XIAO nRF52840 Sense".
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
//   i0 / i1   accelerometer off / on
//   c0 / c1   Bluetooth audio raw (type 1) / ADPCM (type 4, the default)
//   f0 / f1   accelerometer at 833 Hz (default) / 3.33 kHz
//   ?         send a status line now
//
// Battery: P0.14 is driven LOW at once and kept LOW. The board package's startup code drives
// it HIGH, which leaves P0.31 exposed to the full battery voltage while charging (Seeed's
// warning); LOW connects the 1M/510k divider, which is also how the voltage is read.

#include <Adafruit_TinyUSB.h>
#include <PDM.h>
#include <bluefruit.h>

#define FW_NAME "silently 1"

#ifndef BLE_NAME
#define BLE_NAME "silently"
#endif

#define RATE 16000
#define AUDIO_CHUNK 160                 // 10 ms per audio frame
#define RING_SIZE 16384                 // 1 s of audio, power of two
#define RING_MASK (RING_SIZE - 1)

#define IMU_ADDR 0x6A
#define IMU_POLL_MS 8                   // drain the accelerometer FIFO this often
#define IMU_MAX_BATCH 96                // readings per imu frame
#define PDM_STALL_US 100000             // no mic block for this long: PDM stalled; restart it
#define IMU_SDA 7                       // P0.07
#define IMU_SCL 27                      // P0.27
#define I2C_TIMEOUT_US 5000

#define BLE_FLUSH_MS 15                 // send a part-full notification after this long
#define BLE_MAX_PAYLOAD 244             // MTU 247 - 3

#define LED_ON LOW                      // XIAO LEDs are active-low

enum { T_AUDIO = 1, T_IMU = 2, T_TEXT = 3, T_ADPCM = 4 };
enum Link { NONE, USB, BLE };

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
static volatile uint32_t lastBlockUs = 0;
static int16_t pdmBuf[256];
static uint32_t overruns = 0;

static int gain = 40;
static bool bleAdpcm = true;

static bool imuOk = false;
static bool imuOn = true;
static uint8_t imuPayload[4 + IMU_MAX_BATCH * 6];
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

static char cmd[16];
static int cmdLen = 0;
static char bleCmd[16];
static volatile bool bleCmdReady = false;
static uint32_t lastStatusMs = 0;
static uint32_t lastBlinkMs = 0;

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

// ------------------------------------------------------------------ output

static void onPdm() {
  // Runs in the PDM interrupt. The library stops the mic for good if a block
  // isn't read before the next one, so copy it out right away.
  int n = PDM.available();
  PDM.read(pdmBuf, n);
  n /= 2;
  uint32_t wr = ringWr;
  for (int i = 0; i < n; i++) ring[(wr + i) & RING_MASK] = pdmBuf[i];
  ringWr = wr + n;
  lastBlockUs = micros();
}

static void bleFlush(bool all) {
  uint16_t mtu = Bluefruit.Connection(Bluefruit.connHandle())->getMtu();
  uint16_t chunk = mtu > 3 ? mtu - 3 : 20;
  if (chunk > BLE_MAX_PAYLOAD) chunk = BLE_MAX_PAYLOAD;
  uint16_t sent = 0;
  while (txLen - sent >= chunk || (all && txLen > sent)) {
    uint16_t n = txLen - sent < chunk ? txLen - sent : chunk;
    if (!dataChr.notify(txBuf + sent, n)) {
      bleDrops++;
      sent = txLen;
      break;
    }
    sent += n;
  }
  memmove(txBuf, txBuf + sent, txLen - sent);
  txLen -= sent;
  lastFlushMs = millis();
}

static void bleWrite(const uint8_t *p, uint16_t len) {
  while (len) {
    if (txLen == sizeof txBuf) bleFlush(false);
    uint16_t n = sizeof txBuf - txLen < len ? sizeof txBuf - txLen : len;
    memcpy(txBuf + txLen, p, n);
    txLen += n;
    p += n;
    len -= n;
  }
}

static void sendFrame(uint8_t type, const void *payload, uint16_t len) {
  uint8_t head[5] = {0xA5, 0x5A, type, (uint8_t)len, (uint8_t)(len >> 8)};
  if (link == USB) {
    Serial.write(head, 5);
    Serial.write((const uint8_t *)payload, len);
  } else if (link == BLE) {
    bleWrite(head, 5);
    bleWrite((const uint8_t *)payload, len);
  }
}

static int batteryMv() {
  analogReadResolution(12);
  uint32_t raw = analogRead(PIN_VBAT);  // 3.6 V full scale, through the 1M/510k divider
  return (int)(raw * 3600UL / 4096 * 1510 / 510);
}

static void sendStatus() {
  char s[280];
  int n = snprintf(s, sizeof s,
                   "%s name=" BLE_NAME " link=%s gain=%d imu=%s codec=%s batt_mv=%d overruns=%lu imu_overflows=%lu "
                   "i2c_errors=%lu ble_drops=%lu imu_hz=%u pdm_restarts=%lu mtu=%u interval_ms=%u data_len=%u phy=%u",
                   FW_NAME, link == USB ? "usb" : "ble", gain, imuOk ? (imuOn ? "on" : "off") : "missing",
                   link == BLE && bleAdpcm ? "adpcm" : "raw", batteryMv(), (unsigned long)overruns,
                   (unsigned long)imuOverflows, (unsigned long)i2cErrors, (unsigned long)bleDrops, imuHz,
                   (unsigned long)pdmRestarts,
                   link == BLE ? Bluefruit.Connection(Bluefruit.connHandle())->getMtu() : 0,
                   link == BLE ? Bluefruit.Connection(Bluefruit.connHandle())->getConnectionInterval() * 5 / 4 : 0,
                   link == BLE ? Bluefruit.Connection(Bluefruit.connHandle())->getDataLength() : 0,
                   link == BLE ? Bluefruit.Connection(Bluefruit.connHandle())->getPHY() : 0);
  sendFrame(T_TEXT, s, n);
}

static uint32_t audioIndexNow() {
  noInterrupts();
  uint32_t wr = ringWr, t = lastBlockUs;
  interrupts();
  return wr + (uint32_t)((uint64_t)(micros() - t) * RATE / 1000000);
}

// ------------------------------------------------------------------ accelerometer

// The accelerometer's I2C bus is driven directly (TWIM1). The Wire library waits
// forever if a transfer stalls; these give up after 5 ms and recover.
static void twimPin(uint32_t pin) {
  NRF_P0->PIN_CNF[pin] = (GPIO_PIN_CNF_DIR_Input << GPIO_PIN_CNF_DIR_Pos)
                       | (GPIO_PIN_CNF_INPUT_Connect << GPIO_PIN_CNF_INPUT_Pos)
                       | (GPIO_PIN_CNF_PULL_Pullup << GPIO_PIN_CNF_PULL_Pos)
                       | (GPIO_PIN_CNF_DRIVE_S0D1 << GPIO_PIN_CNF_DRIVE_Pos);
}

static void twimInit() {
  NRF_TWIM1->ENABLE = TWIM_ENABLE_ENABLE_Disabled;
  twimPin(IMU_SDA);
  twimPin(IMU_SCL);
  NRF_TWIM1->PSEL.SCL = IMU_SCL;
  NRF_TWIM1->PSEL.SDA = IMU_SDA;
  NRF_TWIM1->FREQUENCY = TWIM_FREQUENCY_FREQUENCY_K400;
  NRF_TWIM1->ADDRESS = IMU_ADDR;
  NRF_TWIM1->ENABLE = TWIM_ENABLE_ENABLE_Enabled;
}

static bool twimTransfer(const uint8_t *tx, uint8_t txLen, uint8_t *rx, uint16_t rxLen) {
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
  uint32_t start = micros();
  uint32_t limit = I2C_TIMEOUT_US + (txLen + rxLen) * 25;
  while (!t->EVENTS_STOPPED) {
    if (t->EVENTS_ERROR || micros() - start > limit) {
      ok = false;
      t->EVENTS_ERROR = 0;
      t->TASKS_STOP = 1;
      uint32_t stopAt = micros();
      while (!t->EVENTS_STOPPED && micros() - stopAt < 1000) {
      }
      if (!t->EVENTS_STOPPED) twimInit();
      break;
    }
  }
  t->EVENTS_STOPPED = 0;
  t->SHORTS = 0;
  if (ok && t->RXD.AMOUNT != rxLen) ok = false;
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

static void imuSetRate(bool fast) {
  imuHz = fast ? 3330 : 833;
  imuWrite(0x10, fast ? 0x90 : 0x70);  // CTRL1_XL: 3.33 kHz / 833 Hz, +/-2 g
  imuResetFifo();
}

static bool imuBegin() {
  pinMode(PIN_LSM6DS3TR_C_POWER, OUTPUT);
  NRF_P1->PIN_CNF[8] = ((uint32_t)NRF_GPIO_PIN_DIR_OUTPUT << GPIO_PIN_CNF_DIR_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_INPUT_DISCONNECT << GPIO_PIN_CNF_INPUT_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_NOPULL << GPIO_PIN_CNF_PULL_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_H0H1 << GPIO_PIN_CNF_DRIVE_Pos)
                     | ((uint32_t)NRF_GPIO_PIN_NOSENSE << GPIO_PIN_CNF_SENSE_Pos);
  digitalWrite(PIN_LSM6DS3TR_C_POWER, HIGH);
  delay(20);

  twimInit();

  uint8_t who = 0;
  if (!imuRead(0x0F, &who, 1) || who != 0x6A) return false;
  imuWrite(0x12, 0x01);   // CTRL3_C: software reset
  delay(10);
  imuWrite(0x12, 0x44);   // CTRL3_C: block data update, register auto-increment
  imuWrite(0x11, 0x00);   // CTRL2_G: gyro off
  imuWrite(0x10, 0x70);   // CTRL1_XL: 833 Hz, +/-2 g
  imuWrite(0x08, 0x01);   // FIFO_CTRL3: accelerometer into FIFO, no decimation
  imuResetFifo();
  return true;
}

static void pollImu() {
  if (!imuOk || !imuOn) return;
  uint32_t ms = millis();
  if (ms - lastImuPollMs < IMU_POLL_MS) return;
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
  int n = queued < IMU_MAX_BATCH ? queued : IMU_MAX_BATCH;
  if (n == 0) return;

  uint32_t first = idxNow - (uint32_t)((uint64_t)(queued - 1) * RATE / imuHz);
  memcpy(imuPayload, &first, 4);
  if (!imuRead(0x3E, imuPayload + 4, n * 6)) return;
  sendFrame(T_IMU, imuPayload, 4 + n * 6);
}

// ------------------------------------------------------------------ audio

static void sendAudio() {
  static uint8_t payload[4 + AUDIO_CHUNK * 2];
  uint32_t wr = ringWr;
  if (wr - ringRd > RING_SIZE - 1024) {
    ringRd = wr - RING_SIZE / 2;
    overruns++;
  }
  while (wr - ringRd >= AUDIO_CHUNK) {
    memcpy(payload, &ringRd, 4);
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
      sendFrame(T_ADPCM, payload, 8 + AUDIO_CHUNK / 2);
    } else {
      for (int i = 0; i < AUDIO_CHUNK; i++) {
        int16_t s = ring[(ringRd + i) & RING_MASK];
        memcpy(payload + 4 + i * 2, &s, 2);
      }
      sendFrame(T_AUDIO, payload, sizeof payload);
    }
    ringRd += AUDIO_CHUNK;
    pollImu();
    wr = ringWr;
  }
}

// ------------------------------------------------------------------ commands

static void runCommand(const char *c) {
  if (c[0] == 'g') {
    int g = atoi(c + 1);
    if (g >= 0 && g <= 80) {
      gain = g;
      PDM.setGain(gain);
    }
  } else if (c[0] == 'i') {
    imuOn = c[1] == '1';
  } else if (c[0] == 'c') {
    bleAdpcm = c[1] != '0';
  } else if (c[0] == 'f') {
    imuFast = c[1] != '0';
    if (imuOk) imuSetRate(imuFast);
  }
  sendStatus();
}

static void readCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      cmd[cmdLen] = 0;
      if (cmdLen) runCommand(cmd);
      cmdLen = 0;
    } else if (cmdLen < (int)sizeof cmd - 1) {
      cmd[cmdLen++] = c;
    }
  }
  if (bleCmdReady) {
    char c[sizeof bleCmd];
    memcpy(c, bleCmd, sizeof c);
    bleCmdReady = false;
    runCommand(c);
  }
}

static void onBleCommand(uint16_t conn, BLECharacteristic *chr, uint8_t *data, uint16_t len) {
  (void)conn;
  (void)chr;
  if (bleCmdReady) return;
  uint16_t n = 0;
  while (n < len && n < sizeof bleCmd - 1 && data[n] != '\n' && data[n] != '\r') {
    bleCmd[n] = (char)data[n];
    n++;
  }
  bleCmd[n] = 0;
  if (n) bleCmdReady = true;
}

static void onConnect(uint16_t conn) {
  BLEConnection *c = Bluefruit.Connection(conn);
  c->requestPHY();
  c->requestDataLengthUpdate();
  c->requestMtuExchange(247);
}

static void bleBegin() {
  Bluefruit.autoConnLed(false);
  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);
  Bluefruit.begin();
  Bluefruit.setTxPower(4);
  Bluefruit.setName(BLE_NAME);
  Bluefruit.Periph.setConnInterval(6, 12);  // 7.5-15 ms
  Bluefruit.Periph.setConnectCallback(onConnect);

  svc.begin();
  dataChr.setProperties(CHR_PROPS_NOTIFY);
  dataChr.setPermission(SECMODE_OPEN, SECMODE_NO_ACCESS);
  dataChr.setMaxLen(BLE_MAX_PAYLOAD);
  dataChr.begin();
  cmdChr.setProperties(CHR_PROPS_WRITE | CHR_PROPS_WRITE_WO_RESP);
  cmdChr.setPermission(SECMODE_NO_ACCESS, SECMODE_OPEN);
  cmdChr.setMaxLen(sizeof bleCmd);
  cmdChr.setWriteCallback(onBleCommand);
  cmdChr.begin();

  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addTxPower();
  Bluefruit.Advertising.addService(svc);
  Bluefruit.ScanResponse.addName();
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.setInterval(32, 244);  // 20 ms, then 152.5 ms
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.start(0);
}

// ------------------------------------------------------------------ main

void setup() {
  pinMode(VBAT_ENABLE, OUTPUT);    // first: see "Battery" at the top
  digitalWrite(VBAT_ENABLE, LOW);

  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_BLUE, OUTPUT);
  digitalWrite(LED_GREEN, !LED_ON);
  digitalWrite(LED_RED, !LED_ON);
  digitalWrite(LED_BLUE, !LED_ON);

  Serial.begin(115200);
  imuOk = imuBegin();
  bleBegin();

  PDM.onReceive(onPdm);
  if (!PDM.begin(1, RATE)) {
    while (true) {
      digitalWrite(LED_RED, LED_ON);
      delay(100);
      digitalWrite(LED_RED, !LED_ON);
      delay(100);
    }
  }
  PDM.setGain(gain);
  if (!imuOk) digitalWrite(LED_RED, LED_ON);
}

void loop() {
  // USB wins while a program on the computer has the port open; otherwise Bluetooth.
  Link now = Serial ? USB : (Bluefruit.connected() && dataChr.notifyEnabled() ? BLE : NONE);
  if (now != link) {
    link = now;
    ringRd = ringWr;
    adpcmPred = 0;
    adpcmIndex = 0;
    txLen = 0;
    if (imuOk) imuSetRate(imuFast);
    if (link == BLE) {
      BLEConnection *c = Bluefruit.Connection(Bluefruit.connHandle());
      c->requestDataLengthUpdate();
      c->requestPHY(BLE_GAP_PHY_2MBPS);
    }
    digitalWrite(LED_GREEN, !LED_ON);
    if (link != NONE) sendStatus();
  }
  if (link == NONE) {
    delay(20);
    return;
  }

  readCommands();
  pollImu();
  sendAudio();

  noInterrupts();
  uint32_t lastBlock = lastBlockUs;
  interrupts();
  if (lastBlock != 0 && micros() - lastBlock > PDM_STALL_US) {
    PDM.end();
    if (PDM.begin(1, RATE)) PDM.setGain(gain);
    pdmRestarts++;
    noInterrupts();
    lastBlockUs = micros();
    interrupts();
  }

  uint32_t ms = millis();
  if (ms - lastStatusMs >= 1000) {
    lastStatusMs = ms;
    sendStatus();
  }
  if (link == USB) {
    if (ms - lastBlinkMs >= 500) {
      lastBlinkMs = ms;
      digitalWrite(LED_GREEN, digitalRead(LED_GREEN) == LED_ON ? !LED_ON : LED_ON);
    }
  } else {
    if (ms - lastFlushMs >= BLE_FLUSH_MS) bleFlush(true);
    digitalWrite(LED_GREEN, (ms % 5000) < 20 ? LED_ON : !LED_ON);
    delay(2);
  }
}
