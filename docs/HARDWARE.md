# Hardware plan (researched 2026-12-01; nothing bought yet)

This is the "can I actually build it?" document. It replaces parts of design-doc
section 7 where research found a problem. **Ask before buying anything.**

Labels: **[V]** = read on the linked page on 2026-12-01. **[U]** = unverified or an
estimate. Prices change; Canadian prices are from PiShop.ca and Digi-Key Canada.

---

## 1. What changed from the design doc, and why

| Design doc said | Change | Why |
|---|---|---|
| VL53L5CX is the primary ToF | Keep it for the **desk** prototype; plan the **VL53L8CX** for anything outdoors | At 5 klux the L5CX reaches ~1.7 m, the L8CX ~2.8 m [V: [Pololu 3419](https://www.pololu.com/product/3419); [ST news](https://community.st.com/t5/developer-news/next-generation-multizone-time-of-flight-sensor-boosts-ranging/ba-p/690979)]. Full sun is much brighter than 5 klux, so outdoors could be far worse [U]. A user reported ~30 cm outdoors with the L5CX [V: [ST Community](https://community.st.com/t5/imaging-sensors/vl53l5cx-outdoor-performance-or-a-suggested-alternative/td-p/832409)]. |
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
