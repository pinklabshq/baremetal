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

target_compile_definitions(test_cli PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/scale.metal")
add_dependencies(test_cli bm)

bm_add_test(test_archive SOURCES test_archive.c LABELS hw)
target_compile_definitions(test_archive PRIVATE
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/scale.metal")

# The sweep runs the parser over hand-made layouts and over every truncation of
# one, and the writer over a temporary file, so it needs no hardware and is not
# labelled.
add_test(NAME archive_bad COMMAND test_archive sweep)

bm_add_test(test_results_json SOURCES test_results_json.c)
# The decimal-comma check needs de_DE.UTF-8, which a minimal system may lack.
add_test(NAME test_results_json_locale COMMAND test_results_json --locale)
set_tests_properties(test_results_json_locale PROPERTIES SKIP_RETURN_CODE 77)
bm_add_test(test_summary SOURCES test_summary.c)

# It fills a document with samples whose answer is known, so the writing can be
# timed and the numbers compared elsewhere. It asserts nothing itself, so it is
# not a test.
add_executable(perf_results perf_results.c)
target_compile_options(perf_results PRIVATE ${BAREMETAL_WARNINGS})
target_link_libraries(perf_results PRIVATE baremetal)
