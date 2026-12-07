# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 15.0 CACHE STRING "Minimum macOS version")
endif()

project(baremetal VERSION 0.1.0 LANGUAGES C OBJC)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

enable_testing()

set(BAREMETAL_WARNINGS -Wall -Wextra -Werror)

# One line per library source file.
set(BAREMETAL_SOURCES
  src/device.m
  src/device_json.c
  src/status.c
)

# One line per tool source file. Each subcommand adds its own cmd_<name>.c.
set(BM_SOURCES
  tools/bm/main.c
)

add_library(baremetal SHARED ${BAREMETAL_SOURCES})
target_include_directories(baremetal PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_options(baremetal PRIVATE
  ${BAREMETAL_WARNINGS}
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(baremetal PRIVATE
  "-framework Foundation"
  "-framework Metal"
  "-framework IOKit")

add_executable(bm ${BM_SOURCES})
target_compile_options(bm PRIVATE ${BAREMETAL_WARNINGS})
target_link_libraries(bm PRIVATE baremetal)

add_subdirectory(tests)
