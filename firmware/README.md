# 4Sight v2 safety-MCU firmware (RP2350 / Pico 2)

## What is verified and what is not

| Part | Files | Status |
|---|---|---|
| Protocol: COBS, CRC-16, frames | `proto.c/h` | **Host-tested** (C unit tests; same vectors as Python) |
| Safety logic: floor filter, sectors, hysteresis, Theil–Sen TTC, hard floor | `safety.c/h` | **Host-tested**: identical to the Python model on 190 shared frames |
| Haptic pattern player | `haptics.c/h` | **Host-tested** |
| Button debounce, short/long/double | `buttons.c/h` | **Host-tested** |
| IMU complementary filter | `tilt.c/h` | **Host-tested** |
| Pico SDK main loop, PWM, watchdog | `main.c`, `board.h` | Written, **not compiled** (no SDK installed yet) |
| VL53L5CX ULD platform glue | `platform_vl53.c`, `tof.c` | Written, **not compiled**, needs ST's ULD sources |
| LSM6DSOX driver | `imu.c` | Written, **not compiled**; register values to check against the datasheet |
| USB CDC (TinyUSB, non-blocking) | `link.c`, `usb_descriptors.c`, `tusb_config.h` | Written, **not compiled** |

**Only the host-tested modules may be described as tested.**

## Run the host tests (works today, in WSL)

From the repo root, in a WSL Ubuntu terminal:

```bash
cmake -S firmware/test -B build/fwtest
cmake --build build/fwtest
./build/fwtest/fw_tests
```

The build uses `-Wall -Wextra -Werror -Wconversion` with AddressSanitizer and UBSan.
After changing `src/foursight/safety.py`, regenerate the shared vectors first:

```powershell
uv run python tools/gen_vectors.py
```

## Build for the board (when parts arrive)

1. **Toolchain** (WSL):
   ```bash
   sudo apt install cmake gcc-arm-none-eabi libnewlib-arm-none-eabi build-essential
   git clone --depth 1 -b master https://github.com/raspberrypi/pico-sdk ~/pico-sdk
   cd ~/pico-sdk && git submodule update --init   # pulls TinyUSB
   echo 'export PICO_SDK_PATH=~/pico-sdk' >> ~/.bashrc
   ```
2. **ST ULD**: get the VL53L5CX ULD (STSW-IMG023 from st.com, or the ST-mirror GitHub copy).
   Copy `vl53l5cx_api.c/.h`, `vl53l5cx_buffers.h` and the template `platform.h` into
   `firmware/third_party/vl53l5cx_uld/`. Check that its `platform.h` has
   `uint8_t address;` in `VL53L5CX_Platform`. Choose the BSD-3 licence option.
3. **Build**:
   ```bash
   cmake -S firmware -B build/fw -DPICO_BOARD=pico2 && cmake --build build/fw -j
   ```
4. **Flash**: hold BOOTSEL, plug the Pico in, and copy `build/fw/foursight_fw.uf2` onto the
   `RP2350` drive that appears.
5. **Talk to it**: check Device Manager for the COM port, then
   ```powershell
   uv run foursight run --set mcu.kind=serial --set mcu.port=COM7
   ```

Then follow the bring-up order in `docs/HARDWARE.md` section 5.

## Loop structure

```
boot: watchdog(5 s) → USB → I2C → ToF init (84 kB upload) → IMU → watchdog(500 ms)
loop: link_task (USB)
      ToF data ready?  → read → safety_update → haptics threat → RANGE + SAFETY frames
      every 10 ms      → IMU + complementary filter, buttons (IMU frame every 30 ms)
      every loop       → fault/mode bookkeeping, motor PWM from the pattern clock
      every 100 ms     → HEARTBEAT
      USB RX           → HOST_HB / HAPTIC_CMD / CONFIG   (no key can change the hard floor)
      watchdog_update()
```
