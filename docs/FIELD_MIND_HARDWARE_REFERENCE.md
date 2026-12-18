# FIELD-MIND: Complete Hardware Reference

Underground mine safety monitoring system. This file lists every board, module, sensor, wire, setting and part in the project, with extra detail on the hardware.

*Written 17 December 2026 from the project's firmware, wiring notes, logs and design files.*

---

## Contents

1. [The system at a glance](#1-the-system-at-a-glance)
2. [Master hardware list](#2-master-hardware-list)
3. [Main gas sensor node](#3-main-gas-sensor-node)
4. [LoRa gateway](#4-lora-gateway)
5. [Raspberry Pi](#5-raspberry-pi)
6. [Portable vibration tag (mini seismic module)](#6-portable-vibration-tag-mini-seismic-module)
7. [Jetson (AI computer)](#7-jetson-ai-computer)
8. [Thermal camera and Wi-Fi signal monitor](#8-thermal-camera-and-wi-fi-signal-monitor)
9. [How the devices talk: links and data formats](#9-how-the-devices-talk-links-and-data-formats)
10. [Custom PCB](#10-custom-pcb)
11. [Enclosure (CAD and 3D printing)](#11-enclosure-cad-and-3d-printing)
12. [Earlier hardware and test builds](#12-earlier-hardware-and-test-builds)
13. [Software, AI layer and results](#13-software-ai-layer-and-results)
14. [Costs and planned upgrades](#14-costs-and-planned-upgrades)
15. [Problems solved](#15-problems-solved)
16. [Known limits](#16-known-limits)
17. [Details to confirm](#17-details-to-confirm)

### Status labels

| Label | Meaning |
|---|---|
| **IN USE** | Part of the working system today |
| **BUILT, TEST PENDING** | Hardware built, no test result recorded yet |
| **USED EARLIER** | Used in a test or an older version, since replaced |
| **IN PROGRESS** | Being designed or made now |
| **DESIGNED** | Design files exist; whether it was made needs confirming |
| **PLANNED** | Budgeted or proposed, not part of the system yet |
| **CONFIRM** | The project files disagree or don't record it; see [section 17](#17-details-to-confirm) |

---

## 1. The system at a glance

FIELD-MIND watches the air, dust, heat and vibration in a mine, sends the readings by long-range radio to a Raspberry Pi, and shows them live. It needs no internet. A Jetson computer is meant to run the AI layer on top.

```
 MAIN GAS SENSOR NODE                 PORTABLE VIBRATION TAG
 Heltec V3 + 10 sensors               XIAO ESP32-C3 + Ra-02 + SW-420
 18650 battery shield                 500 mAh LiPo
          |                                     |
          |      LoRa radio, 433 MHz, SF9       |
          +------------------+------------------+
                             v
                    LoRa GATEWAY
                    second Heltec V3, no sensors
                             |
                             |  USB cable (serial, 115200 baud)
                             v
                    RASPBERRY PI
                    logger -> SQLite database -> live dashboard
                             |
                             |  Ethernet / LAN (planned link)
                             v
                    NVIDIA JETSON
                    AI layer: anomaly checks, rule search, local LLM
```

| Part of the system | Main hardware | Status |
|---|---|---|
| Main gas sensor node | Heltec V3, 2x ADS1115, 10 sensors, 18650 shield, on perfboard | **IN USE** |
| LoRa gateway | Second Heltec V3 | **IN USE** |
| Raspberry Pi | Raspberry Pi, microSD, screen or SSH | **IN USE** |
| Portable vibration tag | XIAO ESP32-C3, Ra-02, SW-420, LiPo | **BUILT, TEST PENDING** |
| Jetson | NVIDIA Jetson (exact model to confirm) | **CONFIRM**; not linked to the live sensors yet |
| Thermal camera | AMG8833 | **CONFIRM**; no code in the project folder |
| Wi-Fi signal monitor | ESP32 | **CONFIRM**; no code in the project folder |
| Custom PCB | EasyEDA design | **IN PROGRESS** |
| Enclosure | Two OpenSCAD models | **DESIGNED**; print status to confirm |

---

## 2. Master hardware list

### 2.1 Boards and computers

| Qty | Item | Key facts | Used for | Status |
|---|---|---|---|---|
| 2 | **Heltec WiFi LoRa 32 V3** | ESP32-S3 + SX1262 radio + 0.96" OLED, 433 MHz version | One gas node, one gateway | **IN USE** |
| 1 | **Raspberry Pi** | Runs Linux; log says Pi 3, with a Pi 5 (8 GB) planned | Logger, database, dashboard | **IN USE**, model to confirm |
| 1 | **Seeed Studio XIAO ESP32-C3** | 21 x 18 mm, USB-C, built-in LiPo charger | Brain of the vibration tag | **BUILT, TEST PENDING** |
| 1 | **NVIDIA Jetson** | Orin or Nano, see [section 7](#7-jetson-ai-computer) | AI computer | **CONFIRM** |
| 1 | **Arduino Uno** | 10-bit analog inputs | Read the first gas sensors | **USED EARLIER** |
| 1 | **Raspberry Pi Pico** | RP2040 microcontroller | Wokwi simulation only | **USED EARLIER** (simulated) |

### 2.2 Radio parts

| Qty | Item | Key facts | Used for | Status |
|---|---|---|---|---|
| 2 | SX1262 LoRa chip | Built into each Heltec V3 | Gas node and gateway radio | **IN USE** |
| 2 | 433 MHz antenna for the Heltecs | Must be attached before power-on | Gas node and gateway | **IN USE** |
| 1 | **Ai-Thinker Ra-02** | SX1278 LoRa chip, 433 MHz, IPEX socket, **3.3 V only** | Vibration tag radio | **BUILT, TEST PENDING** |
| 1 | 433 MHz spring antenna, IPEX | Small enough to fit in the box | Vibration tag antenna | **BUILT, TEST PENDING** |

### 2.3 Sensors

| Qty | Sensor | Detects | Used on | Status |
|---|---|---|---|---|
| 1 | **MQ-2** | LPG, smoke, flammable gas | Gas node | **IN USE** |
| 1 | **MQ-3** | Alcohol and other volatile vapours | Gas node | **IN USE** |
| 1 | **MQ-4** | Methane | Gas node | **IN USE** |
| 1 | **MQ-7** | Carbon monoxide | Gas node | **IN USE** |
| 1 | **MQ-135** | Ammonia, NOx, benzene | Gas node | **IN USE** |
| 1 | **MQ-136** | Hydrogen sulfide | Gas node | **IN USE** |
| 1 | **MG811** | Carbon dioxide | Gas node | **IN USE** |
| 1 | **GP2Y1010AU0F** | Dust | Gas node | **IN USE** |
| 1 | **DHT22** (3-pin module) | Temperature and humidity | Gas node | **IN USE** |
| 2 | **SW-420** (module with LM393) | Vibration | One on the gas node, one on the tag | **IN USE** / **BUILT, TEST PENDING** |
| 1 | **AMG8833** | Heat image, 8 x 8 points | Thermal camera module | **CONFIRM** |

A second MQ-2 was also used in the early two-sensor Arduino test.

### 2.4 Converters and small parts

| Qty | Item | Used for | Status |
|---|---|---|---|
| 3 | **ADS1115** 16-bit ADC module | 2 on the gas node, 1 spare | **IN USE** (2) |
| 14 | 10 kΩ resistor | 7 voltage dividers on the gas node | **IN USE** |
| 1 | 150 Ω resistor | Dust sensor LED drive | **IN USE** |
| 1 | 220 µF electrolytic capacitor | Dust sensor LED drive | **IN USE** |
| 2 | 220 kΩ resistor | Battery voltage sensing on the tag | **BUILT, TEST PENDING** |
| 1 | 100 µF capacitor (optional) | Steadies the Ra-02 supply | Optional |
| 1 | SS12D00 slide switch | Tag power switch | **BUILT, TEST PENDING** |
| 1 | Perfboard, wire, headers | Gas node build | **IN USE** |

### 2.5 Power

| Qty | Item | Used for | Status |
|---|---|---|---|
| 1 | **18650 Battery Shield V8** | 5 V and 3.3 V outputs for the gas node | **IN USE** |
| 2 | 18650 lithium cells | Gas node battery | **IN USE**, brand to confirm |
| 1 | **3.7 V 500 mAh LiPo** with protection circuit | Vibration tag battery | **BUILT, TEST PENDING** |
| 1 | Raspberry Pi USB power supply | Pi and, through USB, the gateway | **IN USE** |
| 1 | External 5 V 2 A supply | Gas heaters in the early builds | **USED EARLIER** |

### 2.6 Mechanical and other

| Item | Used for | Status |
|---|---|---|
| ABS box, about 70 x 45 x 25 mm | Vibration tag housing | **BUILT, TEST PENDING** |
| 3D-printed enclosure, PETG | Gas node housing | **DESIGNED**, print status to confirm |
| USB data cable | Gateway to Pi | **IN USE** |
| microSD card | Pi storage | **IN USE** |
| HDMI monitor | Pi dashboard screen (SSH also works) | **IN USE** |
| 5 V 4010 fan (40 x 40 x 10 mm, XH2.54 plug) | Considered for cooling the Pi | Not confirmed as fitted |
| Touch TFT display, Xiaomi Power Bank 5i | On the Phase-1 parts sheet; purpose not recorded | **CONFIRM** |

---

## 3. Main gas sensor node

**Status: IN USE.** Built on perfboard and working end to end: sensors, radio, gateway, Pi, dashboard.

### 3.1 Main board: Heltec WiFi LoRa 32 V3

| Feature | Detail |
|---|---|
| Processor | ESP32-S3, dual core, up to 240 MHz, with Wi-Fi and Bluetooth |
| Radio | Semtech SX1262 LoRa, 433 MHz version |
| Display | 0.96" OLED, 128 x 64, SSD1306 |
| USB | USB-C through a CP2102 USB-to-serial chip |
| Battery | Built-in lithium battery connector and charger (not used; the node runs from the 18650 shield) |
| Approx. price | ₹2,200 |

**Why this board:** processor, long-range radio and screen are already on one board, so there is less to wire and less to fail.

### 3.2 The 10 sensors

| Sensor | Measures | Approx. range | Warning | Danger | Price |
|---|---|---|---|---|---|
| MQ-2 | LPG, smoke, flammable gas | 300 to 10,000 ppm | 1,000 ppm | 1,800 ppm | ₹100 |
| MQ-3 | Alcohol, volatile vapour | up to about 2,100 ppm | 500 ppm | 1,000 ppm | ₹150 |
| MQ-4 | Methane (CH₄) | 200 to 10,000 ppm | 5,000 ppm | 10,000 ppm | ₹100 |
| MQ-7 | Carbon monoxide (CO) | 20 to 2,000 ppm | 35 ppm | 100 ppm | ₹150 |
| MQ-135 | Ammonia, NOx, benzene | 10 to 300 ppm | 25 ppm | 50 ppm | ₹150 |
| MQ-136 | Hydrogen sulfide (H₂S) | 1 to 200 ppm | 5 ppm | 10 ppm | ₹1,000 |
| MG811 | Carbon dioxide (CO₂) | 350 to 10,000 ppm | 1,000 ppm | 5,000 ppm | ₹2,500 |
| GP2Y1010AU0F | Dust | up to about 500 µg/m³ | 60 µg/m³ | 150 µg/m³ | ₹500 |
| DHT22 | Temperature, humidity | −40 to 80 °C, 0 to 100 %RH | 35 °C | 45 °C | ₹150 |
| SW-420 | Vibration pulses | on/off plus a count | none set | none set | ₹200 |

Prices are from the project proposal. The limits are starting values in [fieldmind_calib.py](fieldmind_calib.py) and should be set to the site's own rules.

**How each one works, and what to know about it**

- **MQ sensors (six of them):** a heated tin-dioxide layer changes resistance when gas touches it. The module turns that into a voltage on its AO pin. Each heater draws about 150 mA at 5 V. New sensors need a 24 to 48 hour burn-in.
- **MQ-4:** stops at 1% methane, which is below the 1.5% evacuation level used in the project.
- **MQ-7:** its datasheet wants the heater switched between 5 V (60 s) and 1.4 V (90 s). Ours runs at a steady 5 V, so treat the CO reading as a trend.
- **MG811:** a heated electrochemical cell. Its voltage **falls** as CO₂ rises. The bare sensor's datasheet asks for a 6 V heater, and ours is on the 5 V rail, so check what your module version expects.
- **GP2Y1010AU0F:** an infrared LED lights the dust in an air hole and a detector measures the scattered light. It reports total dust, not true PM2.5.
- **DHT22:** digital, one reading every 2 s, ±0.5 °C and ±2 to 5 %RH. A failed read is sent as −1 and shown as "NO DATA".
- **SW-420:** a spring-contact vibration switch with an LM393 comparator and a sensitivity knob. It gives pulses, not strength or a waveform.

### 3.3 ADC modules: 2x ADS1115

The ESP32's own analog inputs are noisy, so the seven gas signals go through two external 16-bit converters.

| | ADS1115 #1 | ADS1115 #2 |
|---|---|---|
| I²C address | **0x48** (ADDR to GND) | **0x49** (ADDR to 3.3 V) |
| A0 | MQ-2 | MQ-135 |
| A1 | MQ-3 | MQ-136 |
| A2 | MQ-4 | MG811 |
| A3 | unused | MQ-7 |

- Gain: ±4.096 V, which is 0.125 mV per step. Bus speed: 100 kHz.
- Powered from **3.3 V**, never 5 V.
- The 10 kΩ I²C pull-up resistors are already on the modules, so none were added.
- ALERT/RDY pins are not connected.

### 3.4 Voltage dividers

The gas modules can output 5 V, but the ADS1115 runs at 3.3 V. Each of the seven signals is halved first:

```
Gas module AO ---[ 10k ]---+---> ADS1115 channel
                           |
                        [ 10k ]
                           |
                          GND
```

The Pi undoes the halving: `sensor volts = raw x 4.096 / 32768 x 2`

### 3.5 Complete wiring

**Heltec pins**

| Heltec pin | Connects to |
|---|---|
| 5V | +5 V rail |
| 3V3 | +3.3 V rail (the Heltec's own regulator supplies it) |
| GND | Common ground |
| GPIO41 | SDA of both ADS1115 modules |
| GPIO42 | SCL of both ADS1115 modules |
| GPIO47 | DHT22 data |
| GPIO48 | SW-420 digital output (interrupt) |
| GPIO26 | Dust sensor pin 3, LED trigger (active low) |
| GPIO7 | Dust sensor pin 5, analog output (direct, no divider) |

**Used inside the Heltec, no wiring needed**

| Function | Pins |
|---|---|
| OLED | SDA 17, SCL 18, RST 21, power enable (VEXT) 36, active low |
| LoRa SX1262 | NSS 8, SCK 9, MOSI 10, MISO 11, RST 12, BUSY 13, DIO1 14 |

**Power rails**

| Rail | Feeds |
|---|---|
| +5 V (from the battery shield) | Heltec 5V pin, all 7 gas modules, dust sensor pin 6, 150 Ω resistor |
| +3.3 V (from the Heltec) | Both ADS1115, ADDR of ADS1115 #2, DHT22, SW-420 |
| GND | Every module, ADDR of ADS1115 #1, all lower divider resistors, dust sensor pins 2 and 4, 220 µF negative |

**Dust sensor (GP2Y1010AU0F)**

| Pin | Name | Goes to |
|---|---|---|
| 1 | V-LED | +5 V through 150 Ω, with 220 µF from this pin to GND |
| 2 | LED-GND | GND |
| 3 | LED | GPIO26 |
| 4 | S-GND | GND |
| 5 | Vo | GPIO7 |
| 6 | Vcc | +5 V |

Reading sequence: LED on, wait 280 µs, read, wait 40 µs, LED off, wait 9,680 µs.

**Small parts on the whole board:** 14x 10 kΩ, 1x 150 Ω, 1x 220 µF. There is no fuse, MOSFET, filter capacitor or extra regulator.

### 3.6 Power

| Load on the 5 V rail | Approx. current |
|---|---|
| 6 MQ heaters, 150 mA each | 900 mA |
| MG811 heater | 250 mA |
| Heltec V3 and small loads | 150 to 200 mA |
| **Total** | **about 1.35 A (6.8 W)** |

- Source: 18650 Battery Shield V8 with two 18650 cells.
- Runtime: about 3 to 4 hours, **estimated, not measured**.
- The heaters use most of the power. A permanent installation needs mine power with battery backup, or heaters that switch on only at intervals.

### 3.7 Firmware

File: [arduino_node_tx.ino](arduino_node_tx/arduino_node_tx.ino). Arduino C++ with RadioLib, Adafruit ADS1X15, U8g2 and the DHT library.

Each cycle it reads 7 gas channels, reads the DHT22, takes and resets the vibration count, pulses and reads the dust sensor, sends one LoRa packet and updates the OLED. It then waits 3 seconds.

---

## 4. LoRa gateway

**Status: IN USE.**

| Item | Detail |
|---|---|
| Board | Second Heltec WiFi LoRa 32 V3 |
| Sensors | None |
| Antenna | 433 MHz, always attached |
| Power and data | One USB cable to the Raspberry Pi |
| Pi port | `/dev/ttyUSB0`, 115200 baud |
| OLED shows | Packet count, last signal strength, start of the last packet |
| Firmware | [arduino_gateway_rx.ino](arduino_gateway_rx/arduino_gateway_rx.ino) |

It receives a LoRa packet, adds the signal strength (RSSI) and prints one line over USB. Lines starting with `#` are status messages, which the Pi ignores. It accepts packets from the gas node and from the vibration tags with no change.

---

## 5. Raspberry Pi

**Status: IN USE.**

| Item | Detail |
|---|---|
| Board | Raspberry Pi; the log says Pi 3, with an upgrade to a Pi 5 (8 GB) planned |
| Storage | microSD card |
| Screen | HDMI monitor, or remote access over SSH |
| Connected hardware | Gateway Heltec over USB |
| Known issue | A low-voltage warning was seen once; use a strong power supply |

**Programs on the Pi**

| Program | Job |
|---|---|
| [pi_gateway_logger.py](pi_gateway_logger.py) | Reads the gateway, checks each line, saves it to the database |
| [fieldmind_dashboard.py](fieldmind_dashboard.py) | Full-screen live dashboard in the terminal |
| [fieldmind_calib.py](fieldmind_calib.py) | Turns volts into ppm, µg/m³ and °C; holds the alarm limits |

**Files it creates:** `~/fieldmind/sensors.db` (readings) and `~/fieldmind/calibration.json` (clean-air baseline).

**Database tables**

| Table | Contents |
|---|---|
| `lora_readings` | Time, node ID, raw count and volts for all 7 gases, temperature, humidity, dust mV, vibration count, RSSI |
| `vib_tag_events` | Time, tag ID, sequence number, kind, pulses, battery mV, RSSI |

**Dashboard:** current value, limits and status for each sensor, a 20-minute graph, system panel and event log. It refreshes every second, shows STALE after 12 s without data and OFFLINE after 30 s. It needs a terminal of at least 100 x 30 characters. Vibration tag events are stored but not shown on it yet.

**Volts to ppm:** `Rs/RL = (5 − V) / V`, divided by the clean-air value, then the datasheet curve `ppm = a x (Rs/R0)^b`. CO₂ uses `420 x 10^((V_clean − V) / 0.25)`. Dust uses 5 mV per µg/m³ above clean air. Press **C** then **Y** on the dashboard in clean air to calibrate.

---

## 6. Portable vibration tag (mini seismic module)

**Status: BUILT, TEST PENDING.** The firmware has not been compiled or tested on the board yet as far as the project records show.

A small, rechargeable, battery-powered device that can be fixed to a machine or a rock wall. It sleeps until something shakes it, then radios an alert to the same gateway.

### 6.1 Parts

| Qty | Part | Why it was chosen |
|---|---|---|
| 1 | **Seeed Studio XIAO ESP32-C3** | Tiny (21 x 18 mm), USB-C, charges the LiPo itself, about 44 µA in deep sleep |
| 1 | **Ai-Thinker Ra-02** (SX1278, 433 MHz) | Low-cost LoRa radio that can talk to the Heltec gateway |
| 1 | **SW-420 vibration module** (LM393, sensitivity knob) | Simple digital output that can wake the chip |
| 1 | **3.7 V 500 mAh LiPo**, single cell, with protection circuit | Small and rechargeable |
| 1 | **433 MHz spring antenna, IPEX** | Fits inside the box |
| 1 | SS12D00 slide switch | On/off |
| 2 | 220 kΩ resistors | Measure battery voltage with very little drain |
| 1 | 100 µF capacitor, optional | Steadies the radio's supply while transmitting |
| 1 | ABS box, about 70 x 45 x 25 mm | Housing |

Approx. cost: ₹1,100 to ₹1,500, not counting the Ra-02.

### 6.2 Wiring

**Ra-02 radio to XIAO**

| Ra-02 pad | Signal | XIAO pin | ESP32-C3 GPIO |
|---|---|---|---|
| 3 | 3.3V | 3V3 | – |
| 2 | GND | GND | – |
| 12 | SCK | D8 | 8 |
| 13 | MISO | D9 | 9 |
| 14 | MOSI | D10 | 10 |
| 15 | NSS | D7 | 20 |
| 4 | RESET | D3 | 5 |
| 5 | DIO0 | D2 | 4 |

The other Ra-02 pads (DIO1 to DIO5) stay unconnected. Pads 1, 9 and 16 are extra grounds.

**SW-420 to XIAO**

| SW-420 | XIAO |
|---|---|
| VCC | 3V3 |
| GND | GND |
| DO | D1 (GPIO3) |

DO must be on D0 to D3, because only those pins can wake the chip from deep sleep.

**Battery**

```
LiPo (+) ---[ slide switch ]---+--- XIAO BAT+ pad
                               |
                            [ 220k ]
                               +------- XIAO D0 (battery voltage / 2)
                            [ 220k ]
                               |
LiPo (-) ----------------------+------- XIAO BAT- pad and GND
```

### 6.3 Build warnings

- The Ra-02 is **3.3 V only**. 5 V or direct battery voltage will damage it.
- Plug the spring antenna into the **Ra-02's** IPEX socket. The XIAO has a similar socket, which is for its own Wi-Fi.
- Attach the antenna before powering on. Transmitting without one can damage the radio.
- Check LiPo polarity before soldering to the battery pads.
- Remove the SW-420 module's always-on power LED, or it will shorten battery life a lot.
- Charge with the slide switch **on**, since the switch sits between the battery and the charger.

### 6.4 How it behaves

| Event | What it does |
|---|---|
| Power on | Sends `BOOT` twice |
| Vibration | Wakes, counts pulses for 2 s, sends `EVT` 3 times, then ignores vibration for 30 s |
| Nothing for 5 minutes | Sends `HB` (heartbeat) twice with the battery level |
| Test mode | Stays awake and sends `TEST` every 5 s |

- Repeat copies are sent because a packet can collide with the gas node's transmission (roughly 1 in 5 for a single copy, calculated). The Pi drops the repeats.
- Transmit power: 10 dBm, about 40 mA while sending.
- Battery life: about 1 to 2 weeks, **estimated, not measured**. Recharge below about 3,500 mV.
- The resting level of the SW-420 is learned automatically, since modules differ.

### 6.5 Firmware and first test

File: [arduino_vib_tag.ino](arduino_vib_tag/arduino_vib_tag.ino)

1. In the Arduino IDE choose board **XIAO_ESP32C3**, set **USB CDC On Boot: Enabled**, and install **RadioLib**.
2. Upload with `TEST_MODE 1` (the file is currently set this way).
3. In the Serial Monitor at 115200, look for `LoRa OK`, pulses that rise when you tap the sensor, and a sensible battery voltage.
4. Check that the Pi logger prints `tag V1 TEST ...`.
5. Set `TEST_MODE 0` and upload again for real use.
6. To upload later, when it is asleep: hold **B**, tap **R**, release **B**, then upload.

The Pi side was tested with simulated packets on 15 December 2026: all valid packets were stored once and bad ones were ignored.

### 6.6 What it can and can't claim

The SW-420 is a **vibration switch**. The tag detects that shaking happened and counts pulses. It does **not** measure strength (mm/s) or record a seismic waveform. "Vibration event detector" is the accurate description.

For true seismic measurement, the upgrade path is:

| Upgrade | Gives |
|---|---|
| MPU6050 accelerometer (about ₹150) | Basic strength and waveform |
| ADXL355 accelerometer | Low-noise, higher-quality waveform |
| SM-24 geophone + ADS1256 24-bit ADC | Real ground velocity in mm/s |

---

## 7. Jetson (AI computer)

**Status: CONFIRM.** The Jetson is the planned AI computer. It is not connected to the live LoRa system yet.

### 7.1 Which Jetson

The project files disagree on the model and on whether the team has it:

| Source | What it says |
|---|---|
| Project proposal | Jetson **Nano 4 GB**, ₹20,000 |
| Session notes, August 2026 | The team **already owns a Jetson Orin** |
| Project log, September 2026 | Jetson **not yet purchased**; parts sheet lists an **Orin Nano Super Developer Kit** |

| Spec | Jetson Nano 4 GB | Jetson Orin Nano Super Dev Kit |
|---|---|---|
| CPU | 4-core Arm Cortex-A57 | 6-core Arm Cortex-A78AE |
| GPU | 128-core Maxwell | 1,024-core Ampere, 32 Tensor cores |
| Memory | 4 GB LPDDR4 | 8 GB LPDDR5 |
| AI performance | about 0.5 TFLOPS | up to 67 TOPS |
| Power | 5 to 10 W | 7 to 25 W |

### 7.2 Its job

- Run the neural network encoders, the mine knowledge graph, the safety-rule search and a local language model, all offline.
- Stay asleep most of the time. The Raspberry Pi does the cheap, always-on checks and wakes the Jetson only when needed.

### 7.3 Hardware planned around it

| Item | Purpose | Budget |
|---|---|---|
| 1 TB M.2 NVMe SSD | Language model files, rule database, logs | ₹7,500 |
| 15.6" Full HD IPS touchscreen | Operator screen | ₹15,000 |
| Case with active cooling (shared kit with Pi 5) | Heat and dust protection | ₹3,200 |
| Power supplies (shared kit with Pi 5) | 27 W USB-C for the Pi, DC supply for the Jetson | ₹3,500 |
| Zebronics EnergiPOD 27R3 power bank | 27,000 mAh, 100 W; estimated 6 to 8 h for Jetson and Pi 5 | – |

Check the Jetson's power input before relying on the power bank. The Orin Nano developer kit takes power through a DC barrel jack, so it would need a USB-C PD to barrel cable.

### 7.4 Pi to Jetson link and its JSON data

An early version of the link exists:

| | Sender | Receiver |
|---|---|---|
| File | [pi_streamer.py](pi_streamer.py) | [jetson_receiver.py](jetson_receiver.py) |
| Runs on | Raspberry Pi | Jetson |
| Method | JSON over UDP, port **5005**, once per second | Listens on all network interfaces |

```json
{
  "timestamp": 1754630000.0,
  "mq4":   {"voltage": 1.234, "raw": 4936},
  "mq2":   {"voltage": 1.102, "raw": 4408},
  "mq7":   {"voltage": 0.950, "raw": 3800},
  "mq135": {"voltage": 1.480, "raw": 5920},
  "mq136": {"voltage": 0.720, "raw": 2880}
}
```

*(Example values.)*

This version reads sensors wired **directly to the Pi** through two ADS1115s, not the LoRa node:

| ADS1115 | A0 | A1 | A2 | A3 |
|---|---|---|---|---|
| 0x48 | MQ-4 | MQ-2 | MQ-7 | MQ-135 |
| 0x49 | MQ-136 | – | – | – |

The Jetson's IP address in the code is still a placeholder (`192.168.1.XX`). To use live data, the sender has to read from the Pi's database instead. The long-term plan is MQTT over wired Ethernet.

---

## 8. Thermal camera and Wi-Fi signal monitor

Both are reported by the team as built. There is no code or wiring for either in the project folder, so the build details below are blank.

### 8.1 Thermal camera

| Item | Detail |
|---|---|
| Sensor | Panasonic Grid-EYE **AMG8833** |
| Resolution | 8 x 8, 64 temperature points |
| Range | 0 to 80 °C |
| Field of view | About 60° |
| Speed | Up to 10 frames per second |
| Interface | I²C, address 0x69 or 0x68 |
| Controller board, display, power | **CONFIRM** |

**Purpose:** find hot spots that one temperature sensor would miss, such as overheating motors, conveyor bearings, electrical faults and self-heating coal. It works in complete darkness.

### 8.2 Real-time Wi-Fi signal monitor

| Item | Detail |
|---|---|
| Controller | ESP32 (exact board: **CONFIRM**) |
| Measures | Wi-Fi signal strength (RSSI) in dBm |
| Good | Above −67 dBm |
| Weak | −67 to −80 dBm |
| Poor | Below −80 dBm |
| Display, power | **CONFIRM** |

**Purpose:** find weak or dead Wi-Fi zones before they cause communication problems.

---

## 9. How the devices talk: links and data formats

### 9.1 All links

| From | To | Link | Status |
|---|---|---|---|
| ADS1115 x2 | Heltec node | I²C, 100 kHz, 3.3 V | **IN USE** |
| DHT22 | Heltec node | Single-wire digital | **IN USE** |
| SW-420 | Heltec node | Digital pulse, interrupt | **IN USE** |
| GP2Y1010AU0F | Heltec node | Pulsed LED + analog | **IN USE** |
| Gas node | Gateway | LoRa 433 MHz | **IN USE** |
| Gateway | Raspberry Pi | USB serial (UART over USB, CP2102), 115200 8N1, one way | **IN USE** |
| Ra-02 | XIAO ESP32-C3 | SPI | **BUILT, TEST PENDING** |
| Vibration tag | Gateway | LoRa 433 MHz | **BUILT, TEST PENDING** |
| Raspberry Pi | Jetson | JSON over UDP now, MQTT planned | Early code only |

### 9.2 LoRa settings (must match on every device)

| Setting | Value |
|---|---|
| Frequency | 433.0 MHz |
| Spreading factor | SF9 |
| Bandwidth | 125 kHz |
| Coding rate | 4/7 |
| Sync word | 0x12 |
| CRC | On |
| Transmit power | 10 dBm (10 mW) |
| Time on air | About 0.5 s for a gas node packet, 0.23 s for a tag packet (calculated) |

The Heltec's SX1262 and the Ra-02's SX1278 are different chips. They can talk to each other because all these settings match.

### 9.3 Packet formats

**Gas node to gateway**

```
node_id,mq2,mq3,mq4,mq135,mq136,mg811,mq7,temp,hum,vib,pm25mv
1,12045,8300,15200,9100,4200,11200,8300,26.4,48.1,12,600
```

Gas values are raw ADC counts, `vib` is pulses since the last packet, and `pm25mv` is the dust sensor voltage in mV.

**Vibration tag to gateway**

```
V,tag_id,seq,kind,pulses,batt_mV
V,1,12,EVT,37,3912
```

`kind` is `BOOT`, `EVT`, `HB` or `TEST`.

**Gateway to Pi:** the same line with the signal strength added, for example `V,1,12,EVT,37,3912|-71`

### 9.4 JSON used in the project

| Where | Format |
|---|---|
| Pi to Jetson | See [section 7.4](#74-pi-to-jetson-link-and-its-json-data) |
| Calibration file on the Pi | `calibration.json`: calibrated flag, time stamp, and a clean-air value for each gas and dust sensor |
| Arduino Uno to Pi (earlier) | `{"mq2":231,"mq3":140,"mq4":198,"mq7":210,"mq135":305,"mq136":180}` |
| Pico to Pi (proposed early on) | `{"ts_ms":41234,"gas_raw":21000,"gas_v":1.058,"temp_c":25.3,"hum_pct":48.1}` |
| Simulation wiring | [diagram.json](diagram.json): Pico, MQ-2 and DHT22 for Wokwi |

---

## 10. Custom PCB

**Status: IN PROGRESS**, designed by the team in EasyEDA. Schematic image: [WhatsApp Image 2026-07-11](WhatsApp%20Image%202026-07-11%20at%201.27.15%20AM.jpeg).

**On the board:** sockets for the Heltec V3, 2x ADS1115 modules, 14x 10 kΩ divider resistors, the dust sensor driver (150 Ω + 220 µF), connectors for all 10 sensors, and the battery input.

**Recommended trace widths**

| Net | Width |
|---|---|
| 5 V main trunk | 2.5 mm, or a copper pour |
| 5 V sensor bus | 2.0 mm |
| 5 V branch to each sensor | 0.5 mm |
| 5 V to Heltec | 0.8 mm |
| 3.3 V | 0.4 mm |
| Signals | 0.25 mm |
| Ground | Full pour on the bottom layer |
| Power vias | 0.3 mm hole, 0.6 mm pad, 3 to 4 in parallel |

The heaters need 5.0 V ± 0.1 V, so voltage drop sets these widths.

**Check before ordering**

1. Join the two separate ground nets into one.
2. The last netlist uses a different ADC channel order from the firmware, so the firmware must be changed to match:

| ADS1115 | Channel | Current firmware | PCB netlist |
|---|---|---|---|
| 0x48 | A0 | MQ-2 | MQ-7 |
| 0x48 | A1 | MQ-3 | MQ-4 |
| 0x48 | A2 | MQ-4 | MQ-3 |
| 0x48 | A3 | unused | MQ-2 |
| 0x49 | A0 | MQ-135 | MG811 |
| 0x49 | A1 | MQ-136 | MQ-136 |
| 0x49 | A2 | MG811 | MQ-135 |
| 0x49 | A3 | MQ-7 | unused |

3. If the battery shield supplies 3.3 V to the board, don't also connect the Heltec's 3V3 pin.
4. Keep analog lines away from the 5 V heater rail and the antenna.

A separate, more protected board design (fuse, reverse-polarity MOSFET, filter capacitors, bare ADS1115 chips) was proposed but not adopted: [schematic](pcb/SCHEMATIC_FIELDMIND_NODE_V1.md), [parts list](pcb/BOM_FIELDMIND_NODE_V1.csv). The wiring of the working board is in [PERFBOARD_AS_BUILT.md](pcb/PERFBOARD_AS_BUILT.md).

---

## 11. Enclosure (CAD and 3D printing)

**Status: DESIGNED.** Two parametric OpenSCAD models exist. The September log says printing was paused; confirm what has been printed since.

| | Design A: Chimney Tower | Design B: Hex-Sphere Dome |
|---|---|---|
| File | [fieldmind_node_chassis.scad](chassis/fieldmind_node_chassis.scad) | [fieldmind_hexsphere.scad](chassis/fieldmind_hexsphere.scad) |
| Shape | Vertical box with three bays: battery, sensors, electronics | 32-sided ball, split at the middle |
| Outer size | About 81 x 47 x 157 mm in the model; about 90 x 70 x 160 mm in the plan | About 136 mm across |
| Wall | 2.4 mm | 2.8 mm |
| Air path | Slatted vents at 45° with 3 mm gaps | Low intake holes, gaps around the top sensors |
| Sensor openings | Gas sensors face the vents, 11 mm dust sensor port | Seven 21 mm gas ports, 11 mm dust sensor port |
| Antenna | 6.6 mm hole for an SMA antenna on top | 6.6 mm hole at the top |
| Mounting | Wall bracket, 20 to 30 mm off the rock | M8 boss at the bottom, 6x M3 screws join the halves |

**How the airflow works:** the gas sensor heaters warm the air (about 5 W). Warm air rises out of the top and pulls fresh air in at the bottom, so no fan is needed.

**Planned print settings:** PETG, 3 walls, 25 to 40% infill, 0.2 mm layers, fine mesh behind the vents, 2 mm drain holes at the bottom. Run the node in its case for 24 hours, then calibrate again.

**Placement in the mine:** upper third of the wall (about 1.8 to 2.2 m) because methane rises, with the antenna vertical and a node at each junction. Low spots that may collect CO₂ or H₂S need their own low node.

---

## 12. Earlier hardware and test builds

### 12.1 How the hardware evolved

| Stage | Hardware | Why it changed |
|---|---|---|
| 1. Simulation | Wokwi: Raspberry Pi Pico, MQ-2 (GP26), DHT22 (GP15) | Proved the idea before buying parts |
| 2. Arduino Uno | First 2x MQ-2 (A0, A1), then 6 MQ sensors (A0 to A5), JSON over USB at 9600 baud | Only 10-bit, wired to the Pi |
| 3. ADS1115 on the Pi | Up to 3x ADS1115 (0x48, 0x49, 0x4A) on Pi pins 3 and 5, DHT22 on GPIO4, external 5 V supply | Sensors had to sit next to the Pi |
| 4. Heltec V2 design | SX1276 radio, 4 gas sensors, PMS5003 dust sensor | Actual boards were V3 |
| 5. Heltec V3 breadboard | MQ-4, one ADS1115, two Heltecs | Proved the full wireless chain |
| 6. Heltec V3 perfboard | All 10 sensors, battery shield | **Current working node** |
| 7. Portable tag | XIAO ESP32-C3, Ra-02, SW-420 | Adds battery-powered vibration alerts |

### 12.2 Test and diagnostic sketches

| Sketch | What it tests |
|---|---|
| `arduino_lora_test_tx` / `_rx` | Radio link only |
| `arduino_stage1_test` | I²C scan, DHT22, SW-420, OLED |
| `arduino_dht_sw420_test` | DHT22 and SW-420 with LoRa |
| `arduino_mini_proto_tx` / `_rx` | MQ-4 to ADS1115 to LoRa to receiver |
| `arduino_mq136_tx` | MQ-136 over LoRa |
| `arduino_oled_mq2`, `arduino_oled_mq4` | One gas sensor shown on the OLED |
| `arduino_test_ads_mq4`, `test_mq4_clean`, `arduino_mq4_full_test` | MQ-4 and ADS1115 checks |
| `arduino_full_gas_array_test` | All 10 sensors, no radio |
| `one_ads_minimal`, `detect_two_ads`, `mq_array_read` | Finding and reading 1, 2 or 3 ADS1115 boards |
| `i2c_bus_doctor` | Finds I²C wiring faults |
| `wiring_doctor` | Turns a Heltec into a continuity and voltage tester (3.3 V maximum) |

`arduino_mq136_rx` no longer matches its name: it was overwritten with an MQ-4 test.

---

## 13. Software, AI layer and results

### 13.1 AI layer

**Status:** working Python code, tested on datasets. It does not receive live sensor data yet.

1. **Encoders** turn each data type (gas, vibration, machine data, images) into a comparable set of 4,096 numbers.
2. **Screeners** flag problems in one data type.
3. **CMCR check** (Cross-Modal Coherence Residual) looks for data types that stop agreeing with each other, even when each reading looks normal.
4. **VoI gate** (Value of Information) wakes the language model only if its answer could change the decision. Legal limits always trigger an alarm.
5. **Reasoner** searches mine safety rules, simulates options and recommends one of five actions: monitor, boost fan, shore up, evacuate section, evacuate mine.
6. **A person approves, changes or rejects** every recommendation.

Language models: Qwen2.5-0.5B in the prototype, Llama-3.2-3B (4-bit) as the target. Images were dropped from the sensor node because they don't fit over LoRa.

### 13.2 Results

- **Hardware:** the gas node, gateway, Pi, database and dashboard work end to end, with a packet about every 3 to 4 seconds.
- **AI on real public data** (seismic-bumps dataset, 2,584 shifts from Polish coal mines, 51 hazardous shifts in the test set):

| Method | Hazards caught | False alarms | F1 score |
|---|---|---|---|
| Expert rating rule | 0 of 51 | 0% | 0.000 |
| Energy threshold | 15 of 51 | 6.9% | 0.259 |
| **FIELD-MIND model** | **14 of 51** | **4.1%** | **0.295** |

Higher accuracy figures in older project documents are left out here because no saved results file reproduces them.

More detail on the AI, datasets and presentation text is in [FIELD_MIND_POSTER_BRIEF.md](FIELD_MIND_POSTER_BRIEF.md). Where the two files differ on the vibration tag, this one is newer.

---

## 14. Costs and planned upgrades

### 14.1 Known costs

| Item | Approx. cost |
|---|---|
| All 10 sensors on the gas node | ₹5,000 |
| Heltec V3, each | ₹2,200 |
| Vibration tag, without the Ra-02 | ₹1,100 to ₹1,500 |

### 14.2 Planned upgrade budget: ₹1,00,000

| Item | Budget |
|---|---|
| Raspberry Pi 5 (8 GB) | ₹8,800 |
| Power supplies for Pi 5 and Jetson | ₹3,500 |
| Cases with cooling for Pi 5 and Jetson | ₹3,200 |
| RAK5146 / RAK2287 8-channel LoRa concentrator and 5.8 dBi antenna | ₹15,000 |
| RAK Pi HAT adapter board | ₹2,500 |
| 15.6" touchscreen monitor | ₹15,000 |
| 1 TB NVMe SSD | ₹7,500 |
| Industrial gas sensors: Winsen MH-440D (methane), MH-Z19C (CO₂), electrochemical H₂S and CO | ₹15,700 |
| SM-24 geophone, ADS1256 24-bit ADC, ADXL355 accelerometer | ₹10,500 |
| BME280 (pressure) and airflow sensor | ₹5,000 |
| 4-layer PCB and IP67 housings | ₹11,000 |
| LiFePO4 battery and backup power | ₹2,300 |
| **Total** | **₹1,00,000** |

### 14.3 In the original proposal, not in the built system

Intel RealSense D435i depth camera (₹40,000), Raspberry Pi Camera 3 NoIR (₹3,000), ultrasonic sensors, and a 10.1" touch LCD (₹10,200).

---

## 15. Problems solved

| Problem | Cause | Fix |
|---|---|---|
| ADS1115 not detected | Solder whisker between 5 V and GND, and a broken 5 V rail | Continuity checks, repaired the rail, wrote test sketches |
| Board kept restarting | Gas heaters drew too much from laptop USB | Added sensors one at a time, moved to the battery shield |
| OLED and sensors clashed | Shared I²C bus | Gave the OLED its own software I²C bus |
| Radio library failed | V3 uses the SX1262, not the SX1276 | Switched to RadioLib |
| 5 V sensor outputs, 3.3 V ADC | Different voltages | 10k/10k divider on each gas sensor |
| Logger crashed on the Pi | Old database table with other columns | New table, `lora_readings` |
| Dashboard said "offline" with the node on | The logger wasn't running | Clearer message and a step-by-step check |
| Tag packets could collide | Gas node transmits about every 3.5 s | Tag repeats each packet, Pi removes duplicates |

---

## 16. Known limits

- Gas values are **estimates** for trends and early warning, not certified measurements.
- MQ sensors react to several gases, so one sensor can't prove which gas is present.
- Methane readings stop at 1%. The CO reading is a trend only.
- Both SW-420 sensors count vibration; neither measures strength or a waveform.
- LoRa range in a tunnel, node runtime and tag battery life have not been measured.
- Gas node packets have no sequence number, so lost packets aren't counted.
- The prototype is **not certified for explosive atmospheres**. Use in a gassy mine would need intrinsically safe or flameproof approval.

---

## 17. Details to confirm

| # | Question | Why it is open |
|---|---|---|
| 1 | Which Jetson is it, and does the team have it? | Project files disagree |
| 2 | Raspberry Pi 3 or Pi 5 in use now? | Log says Pi 3, later plans say Pi 5 |
| 3 | Is the vibration tag fully assembled, and did the test mode work? | No result recorded |
| 4 | Which 18650 cells? | Schematic says Samsung, log mentions LG MJ1 3400 mAh |
| 5 | Which enclosure was 3D printed, and in what material? | Log says printing was paused |
| 6 | Thermal camera: which controller, display and power source? | No files in the project |
| 7 | Wi-Fi monitor: which ESP32 board, display and power source? | No files in the project |
| 8 | What are the touch display and Xiaomi power bank for? | Listed on the parts sheet with no purpose |
