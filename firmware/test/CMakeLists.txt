# Host build of the hardware-free firmware modules + their unit tests.
#   cmake -S firmware/test -B build/fwtest && cmake --build build/fwtest && ./build/fwtest/fw_tests
cmake_minimum_required(VERSION 3.16)
project(foursight_fw_tests C)
set(CMAKE_C_STANDARD 11)
set(SRC ${CMAKE_CURRENT_LIST_DIR}/../src)
add_executable(fw_tests
    test_main.c
    ${SRC}/proto.c
    ${SRC}/safety.c
    ${SRC}/haptics.c
    ${SRC}/buttons.c
    ${SRC}/tilt.c)
target_include_directories(fw_tests PRIVATE ${SRC} ${CMAKE_CURRENT_LIST_DIR})
target_compile_options(fw_tests PRIVATE -Wall -Wextra -Werror -Wconversion -Wno-sign-conversion
                       -fsanitize=address,undefined)
target_link_options(fw_tests PRIVATE -fsanitize=address,undefined)
target_link_libraries(fw_tests PRIVATE m)
