# 4Sight v2 safety MCU firmware for the Raspberry Pi Pico 2 (RP2350).
#
# STATUS: not yet built. Needs (see firmware/README.md):
#   - Pico SDK 2.x  (PICO_SDK_PATH),  arm-none-eabi-gcc
#   - ST VL53L5CX ULD sources in third_party/vl53l5cx_uld/ (BSD-3 option; not vendored here)
#
#   cmake -S firmware -B build/fw -DPICO_BOARD=pico2 && cmake --build build/fw
#   -> build/fw/foursight_fw.uf2 : hold BOOTSEL, plug in, copy the .uf2 onto the drive
cmake_minimum_required(VERSION 3.13)
set(PICO_BOARD pico2 CACHE STRING "Board type")
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)
project(foursight_fw C CXX ASM)
set(CMAKE_C_STANDARD 11)
pico_sdk_init()

set(ULD ${CMAKE_CURRENT_LIST_DIR}/third_party/vl53l5cx_uld)

add_executable(foursight_fw
    src/main.c
    src/proto.c
    src/safety.c
    src/haptics.c
    src/buttons.c
    src/tilt.c
    src/imu.c
    src/tof.c
    src/platform_vl53.c
    src/link.c
    src/usb_descriptors.c
    ${ULD}/vl53l5cx_api.c)

target_include_directories(foursight_fw PRIVATE src ${ULD})
target_compile_options(foursight_fw PRIVATE -Wall -Wextra)
target_link_libraries(foursight_fw PRIVATE
    pico_stdlib hardware_i2c hardware_pwm hardware_watchdog hardware_clocks
    tinyusb_device tinyusb_board)
# Own TinyUSB CDC (not stdio_usb): writes must be non-blocking, see src/link.c
pico_enable_stdio_usb(foursight_fw 0)
pico_enable_stdio_uart(foursight_fw 0)
pico_add_extra_outputs(foursight_fw)
