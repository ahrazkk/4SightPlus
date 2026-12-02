# Hardware plan (researched 2026-12-01; nothing bought yet)

This is the "can I actually build it?" document. It replaces parts of design-doc
section 7 where research found a problem. **Ask before buying anything.**

Labels: **[V]** = read on the linked page on 2026-12-01. **[U]** = unverified or an
estimate. Prices change; Canadian prices are from PiShop.ca and Digi-Key Canada.

---

## 1. What changed from the design doc, and why

| Design doc said | Change | Why |
|---|---|---|
| VL53L5CX is the primary ToF | Keep it for the **desk** prototype; plan the **VL53L8CX** for anything outdoors | **Corrected 2026-12-02:** in the 8×8 / 15 Hz mode we use, the L5CX reaches 3.5 m (white) / 1.3 m (17 % grey) in the dark and only **1.1 m / 0.8 m at 5 klux**; the L8CX 4.0 m / 2.45 m dark and **1.55 m / 1.15 m at 5 klux** [V: [DS13754](https://cdn.sparkfun.com/assets/6/e/3/0/6/vl53l5cx-datasheet.pdf), [DS14161](https://www.st.com/resource/en/datasheet/vl53l8cx.pdf)]. The earlier ~1.7 m / ~2.8 m figures were for 4×4 at 30 Hz on white. ST's 5 klux is roughly overcast daylight; direct sun (~100 klux) has no published figure [V: [Pololu 3419](https://www.pololu.com/product/3419); [ST news](https://community.st.com/t5/developer-news/next-generation-multizone-time-of-flight-sensor-boosts-ranging/ba-p/690979)]. Full sun is much brighter than 5 klux, so outdoors could be far worse [U]. A user reported ~30 cm outdoors with the L5CX [V: [ST Community](https://community.st.com/t5/imaging-sensors/vl53l5cx-outdoor-performance-or-a-suggested-alternative/td-p/832409)]. |
| BNO085 IMU | **LSM6DSOX** (accelerometer + gyro) with a complementary filter (`firmware/src/tilt.c`) | BNO08x "non-standard clock stretching" is unreliable on RP2xxx I2C. One user had it working only at 100 kHz [V: [SparkFun forum](https://community.sparkfun.com/t/bno086-and-rp2040-dont-work-faster-than-100-khz/67222); [driver README](https://github.com/bradcar/bno08x_i2c_spi_MicroPython)]. We only need pitch. |
| Discrete MOSFET + flyback diode per motor | **Adafruit MOSFET Driver #5648** per motor | It has the MOSFET (AO3406) and the 1N4007 diode on board, takes 3–20 V logic, and costs CA$6.25 [V: [Adafruit](https://www.adafruit.com/product/5648), [Digi-Key CA](https://www.digikey.ca/en/products/detail/adafruit-industries-llc/5648/17282414)]. No hand-wired power electronics. |
| INT pin drives the ToF read | **Poll data-ready over I2C** by default (`TOF_USE_INT 0` in `board.h`) | INT and LPn are not on the Qwiic cable; they need soldered headers [U, from the SparkFun guide via search]. Polling costs one short I2C read per loop. |
| "RP2350 GPIO are 3.3 V" | Still treat as 3.3 V. Buttons use **pull-ups**, not pull-downs | The datasheet says GPIO are 5 V-tolerant *only while IOVDD is powered*, and the ADC pins are not [V: [RP2350 datasheet](https://pip-assets.raspberrypi.com/categories/1214-rp2350/documents/RP-008373-DS-4-rp2350-datasheet.pdf)]. Erratum E9 on chip revision A2 stops internal pull-downs working [V: same]. |
| Pi 5 on a 10,000 mAh bank | OK, but expect the **600 mA USB limit** and ~3 h | Without a 5 V/5 A USB-PD supply, the Pi 5 caps total USB current at 600 mA [V: [RPi white paper](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009856-WP-1-USB%20Power%20delivery%20on%20Raspberry%20Pi%205.pdf)]. No mainstream power bank offers 5 V/5 A [V: [RPi forum](https://forums.raspberrypi.com/viewtopic.php?t=364311)]. |
| YOLO on the Pi CPU | Export to **NCNN** (or OpenVINO) first | YOLO26n at 640 px on a Pi 5 takes **299 ms** in PyTorch, **126 ms** in ONNX and **67 ms** in NCNN [V: [Ultralytics Pi guide](https://docs.ultralytics.com/guides/raspberry-pi)]. The code needs no change: `--set detector.weights=yolo26n_ncnn_model`. |
| AI Camera as a v2.1 option | Pi-only (CSI ribbon); YOLOv8n/YOLO11n only, INT8 | It can't be used in the laptop phase [V: [Ultralytics IMX500](https://docs.ultralytics.com/integrations/sony-imx500/)]. |

---

## 2. Desk prototype: lowest-risk parts list (about CA$175 with debug tools [U])

Everything here plugs together **without soldering**, except the optional INT/LPn wires.

| # | Part | Exact product | Price seen | Solder? |
|---|---|---|---|---|
| 1 | MCU | Raspberry Pi **Pico 2 with Header** | CA$8.95 [V: [PiShop](https://www.pishop.ca/product/raspberry-pi-pico-2-with-header/)] | No |
| 2 | ToF | **SparkFun Qwiic ToF Imager SEN-18642** (VL53L5CX) | CA$48.26, 3 in stock [V: [Digi-Key CA](https://www.digikey.ca/en/products/detail/sparkfun-electronics/18642/15775141)] | No (Yes for INT/LPn) |
| 3 | IMU | **Adafruit LSM6DSOX STEMMA QT** | CA$18.95 [V: [PiShop](https://www.pishop.ca/product/adafruit-lsm6dsox-6-dof-accelerometer-and-gyroscope-stemma-qt-qwiic/)] | No |
| 4 | Qwiic→breadboard | STEMMA QT to male header cable, 150 mm | CA$1.95 [V: [PiShop](https://www.pishop.ca/product/stemma-qt-qwiic-jst-sh-4-pin-to-premium-male-headers-cable-150mm-long/)] | No |
| 5 | Qwiic chain | STEMMA QT cable 100 mm | CA$1.95 [V: [PiShop](https://www.pishop.ca/product/stemma-qt-qwiic-jst-sh-4-pin-cable-100mm-long/)] | No |
| 6 | Motor driver ×2 | **Adafruit MOSFET Driver #5648** | CA$6.25 each [V] | No |
| 7 | Driver cable ×2 | JST-PH 3-pin to male header | US$1.25 each [V: Adafruit add-on] | No |
| 8 | Motor ×2 | Adafruit vibrating mini motor disc #1201 (2–5 V, 60 mA at 3 V) | US$1.95 each [V: [Adafruit](https://www.adafruit.com/product/1201)] | No (screw terminals) |
| 9 | Buttons, breadboard, jumpers | generic | ~CA$10 [U] | No |
| 10 | Logic analyzer | **SparkFun TOL-18627** (24 MHz, 8 ch, sigrok) | CA$40.62 [V: [Digi-Key CA](https://www.digikey.ca/en/products/detail/sparkfun-electronics/TOL-18627/15842546)] | No |
| 11 | Debugger (optional) | Raspberry Pi Debug Probe | CA$16.95 [V: [PiShop](https://www.pishop.ca/product/raspberry-pi-debug-probe/)] | Maybe [U] |
| 12 | Outdoor ToF (later) | **Pololu #3419 VL53L8CX** | US$24.95 [V] | Yes (one header strip) |

Notes:
- Pololu carriers level-shift their I/O to VIN, so **power them from 3.3 V, never 5 V** [V: Pololu].
- The logic analyzer's pin labelled "GND" next to input 6 may not be ground: check before clipping on [V: SparkFun].
- On Windows the analyzer needs the WinUSB driver installed with Zadig, sometimes twice [V: [sigrok](https://sigrok.org/wiki/Windows)].

## 3. Wearable additions (about CA$350 more [U])

| Part | Product | Price seen |
|---|---|---|
| Host | Raspberry Pi 5 **4 GB** (2 GB may do for an NCNN nano model [U]) | CA$156.85 (2 GB CA$110.50) [V: [PiShop](https://www.pishop.ca/product/raspberry-pi-5-4gb/)] |
| Cooling | Raspberry Pi Active Cooler | CA$7.15 [V] |
| Bench supply | 27 W USB-C PD (has the 5.1 V/5 A profile) | CA$14.95 [V] |
| Camera | Arducam **B0385** OV9782 global-shutter UVC, 70° HFOV (works on laptop **and** Pi) | ~US$60 [U] |
| | or Arducam **B0196** IMX219 UVC, 62.2° HFOV, 200 mA max | [V: datasheet] |
| Audio | USB audio adapter (the Pi 5 has no analogue output) | CA$6.95 [V: [PiShop](https://www.pishop.ca/product/usb-audio-adapter-works-with-raspberry-pi/)] |
| Headphones | wired bone-conduction (mostly no-name listings) | [U] |
| Battery | USB-C PD bank ≥ 20 W, or a Pi UPS like SunFounder PiPower 5 | [U] |

A global-shutter camera is worth it on a head: rolling shutter skews the whole
image every time the head turns [U].

---

## 4. Wiring (desk prototype)

```
 Laptop USB ──── Pico 2 (USB CDC)          3V3(OUT) pin 36 ──┬── Qwiic red  (3.3 V)
                                           GND             ──┼── Qwiic black
  GP4 (pin 6) = I2C0 SDA ── Qwiic blue ────────────────────────┤
  GP5 (pin 7) = I2C0 SCL ── Qwiic yellow ──────────────────────┘
        └── Qwiic chain:  Pico ⇄ SparkFun VL53L5CX ⇄ Adafruit LSM6DSOX

  GP14 (pin 19) ── #5648 driver "signal" ── motor L     driver V+ ← VBUS (5 V, pin 40)
  GP15 (pin 20) ── #5648 driver "signal" ── motor R     driver GND ← GND
  GP16 (pin 21) ── button A ── GND      (internal pull-up, active low)
  GP17 (pin 22) ── button B ── GND
  optional, soldered: GP6 ← ToF INT,  GP7 → ToF LPn
```

- Motors run from **VBUS (5 V)** through the driver boards, not from the 3.3 V rail:
  motor current spikes on the logic rail are how MCUs brown out and reset [U].
- Use a common ground between the Pico, drivers and sensors.
- The Qwiic boards carry their own I2C pull-ups. With two boards on the bus the pull-ups
  are in parallel; check the combined value (design doc 7.7 gives the rise-time maths).

## 5. Bring-up order (one thing at a time)

1. **Blink + USB.** Flash the Pico, confirm it enumerates as a COM port.
2. **I2C scan.** Expect 0x29 (ToF, 7-bit) and 0x6A (LSM6DSOX). If missing: wiring, power, pull-ups.
3. **Logic analyzer on SDA/SCL.** See the ACKs. Measure the ToF firmware upload time (~84 kB).
4. **ToF frames to the host.** `foursight run --set mcu.kind=serial --set mcu.port=COM?`.
   Wave a hand left/right and **set `TOF_FLIP_X/Y` in `board.h`** until the overlay grid
   matches reality.
5. **IMU.** Nod and check the pitch sign; fix the axis mapping in `imu.c` if needed.
6. **Motors.** Check PWM frequency/duty on the analyzer. Confirm no resets when both run.
7. **Watchdog test.** Send CONFIG `DEBUG_HANG`; the Pico must reboot within 500 ms and the
   host must say "sensor restart".
8. **Tape-measure table** at 0.5 / 1 / 2 / 3 m, indoors and by a sunny window → `MEASUREMENTS.md`.

## 5b. LiDAR vs ultrasonic vs radar (researched 2026-12-02)

**Neither LiDAR nor ultrasonic is "better" than multizone ToF on its own. Each fails at a
different part of the job, so the answer is sensor fusion.**

| Channel | Part | Why | Weak at | Price seen |
|---|---|---|---|---|
| Direction (primary) | **VL53L8CX** 8×8 ToF | The only MCU-friendly sensor that says *where* in a 45° cone; 215 mW vs 313 mW for the L5CX | Daylight (1.55 m at 5 klux in 8×8), clear glass | [U] |
| Daylight range, straight ahead | **Benewake TFmini-S** single-point LiDAR | 0.1–12 m, **7 m on 10 % targets, rated to 70 klux**, 5 g, 3.3 V logic [V: [SparkFun](https://www.sparkfun.com/tfmini-s-micro-lidar-module.html)] | 2° beam ≈ 10 cm wide at 3 m: probes straight ahead only. Needs a regulated **5 V ±0.1 V** rail | USD 72.95; budget: TF-Luna CAD 28.57 (but only 2.5 m on dark targets) [V: [RobotShop CA](https://ca.robotshop.com/products/benewake-tf-luna-8m-lidar-distance-sensor)] |
| Glass doors | **MaxBotix MB1240** ultrasonic | Sound reflects off glass; light mostly passes through. Native 3.3 V, 2.1 mA, 0.2–7.65 m, 10 Hz [V: [Pololu](https://www.pololu.com/product/1654/specs)] | Steep angles, foliage and fabric; slow; temperature (≈7 % error at −20 °C uncompensated) | USD 34.95 |
| Phase 2 | Acconeer **XM125** 60 GHz radar (Qwiic) | Immune to light and weather, 3.3 V I2C [V: [DigiKey CA](https://www.digikey.ca/en/products/detail/sparkfun-electronics/24540/22606868), CAD 79.08] | 65°×53° beam with **no angle output**: walls and floor fall inside it, so it can't tell a branch from a wall without a lens | |

Not recommended for the glasses: HC-SR04 (5 V echo pin), JSN-SR04T (wide beam, 20 cm blind
zone), LIDAR-Lite v4 (14.6 g, no sunlight rating), depth cameras (61–72 g, 3.5–5 W, USB/MIPI),
24 GHz HLK-LD24xx (built for moving people, not static obstacles) [U].

**Camera depth (software, no extra part)** was added on 2026-12-02: a small neural depth
model on the existing camera (`src/foursight/perception/depth.py`). It covers the camera's
whole view, but it is an **estimate**, not a measurement:
- on 16:9 simulator renders it ran about +12 % far, within ±12 % from 2 m, but up to
  +95 % far at 1 m;
- a person ~0.5 m from the webcam read 2.3 m: it cannot judge close range, which is
  exactly where the ToF is strongest;
- given a blank picture, it invents a wall 1–2 m away;
- on the laptop CPU it costs ~0.24 s per frame at 252×448 [MEASUREMENTS.md].

It adds range where the ToF cone cannot see. It does not replace any sensor above, and it
never drives the haptics. On a Pi 5 it has not been measured: plan for the AI Kit NPU or
treat it as a laptop-only feature [U].

Suggested set: VL53L8CX + TFmini-S + MB1240 ≈ USD 108 in add-ons and ~11 g. Fuse them with
"any channel below its threshold alerts", fire ultrasonic sensors one at a time, and add an
air-temperature sensor for sound-speed compensation.

## 6. Risks, highest first

1. **Daylight ToF range.** This is physics, not a wiring problem. Test outdoors in week one [V].
2. **Power on the wearable.** The 600 mA USB cap, about 3 h of runtime, and the Pi throttling in a pocket without the cooler [V/U].
3. **VL53L5CX driver bring-up.** The firmware upload breaks if a write is split into two I2C messages. The Pico SDK puts a repeated START between messages, and the sensor needs one unbroken transaction [V: [pico-vl53l5cx notes](https://github.com/akionu/pico-vl53l5cx)]. `platform_vl53.c` sends register and data in a single write for this reason.
4. **Motor noise or brownouts.** Avoided by using driver boards and the 5 V rail [U].
5. **Soldering** for the INT/LPn pins and the Pololu boards [V].

## 7. Licences of hardware-side software

- **ST VL53L5CX ULD:** dual-licensed; the user chooses either ST proprietary (SLA0081) or **BSD-3-Clause** [V: [ST-mirror source header](https://raw.githubusercontent.com/ST-mirror/VL53L5CX_ULD_driver/en/VL53L5CX_ULD_API/src/vl53l5cx_api.c)]. It is not vendored in this repo. Download it into `firmware/third_party/vl53l5cx_uld/`.
- **akionu/pico-vl53l5cx:** BSD-3 [V]. **Pico SDK:** BSD-3.
- **TinyUSB:** MIT. **VL53L8CX ULD** via stm32duino: BSD-3 [V]. ST's own package licence is unread [U].
