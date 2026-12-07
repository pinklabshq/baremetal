# SPDX-License-Identifier: Apache-2.0
function(bm_add_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LABELS" ${ARGN})
  add_executable(${name} ${ARG_SOURCES})
  target_compile_options(${name} PRIVATE ${BAREMETAL_WARNINGS})
  target_link_libraries(${name} PRIVATE baremetal)
  add_test(NAME ${name} COMMAND ${name})
  if(ARG_LABELS)
    set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}")
  endif()
endfunction()

bm_add_test(test_device SOURCES test_device.c LABELS hw)
bm_add_test(test_cli SOURCES test_cli.c LABELS hw)

target_compile_definitions(test_cli PRIVATE BM_BINARY="$<TARGET_FILE:bm>")
add_dependencies(test_cli bm)
