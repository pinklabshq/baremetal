# SPDX-License-Identifier: Apache-2.0
# A test labelled hw times the hardware or keeps the GPU busy, so it must have
# the machine to itself. RUN_SERIAL makes `ctest -j` run each of them alone,
# after the others have run in parallel. The call is deferred to the end of
# this file, so it also covers tests added below it.
function(bm_serialize_hw_tests)
  get_property(tests DIRECTORY PROPERTY TESTS)
  foreach(test IN LISTS tests)
    get_test_property(${test} LABELS labels)
    if("hw" IN_LIST labels)
      set_tests_properties(${test} PROPERTIES RUN_SERIAL TRUE)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER CALL bm_serialize_hw_tests)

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

# An Objective-C file that imports a different framework set than its
# target's precompiled header has to be checked before it builds against it.
string(REPLACE ";" "|" pch_lib "${BAREMETAL_SOURCES}")
string(REPLACE ";" "|" pch_bm "${BM_SOURCES}")
string(REPLACE ";" "|" pch_skip "${BM_PCH_SKIP}")
add_test(NAME pch_imports COMMAND ${CMAKE_COMMAND}
  -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
  "-DLIB_SOURCES=${pch_lib}" "-DBM_SOURCES=${pch_bm}" "-DBM_PCH_SKIP=${pch_skip}"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/check_pch_imports.cmake)

bm_add_test(test_results_json SOURCES test_results_json.c)
# The decimal-comma check needs de_DE.UTF-8, which a minimal system may lack.
add_test(NAME test_results_json_locale COMMAND test_results_json --locale)
set_tests_properties(test_results_json_locale PROPERTIES SKIP_RETURN_CODE 77)
bm_add_test(test_summary SOURCES test_summary.c)

bm_add_test(test_timer SOURCES test_timer.c)

# The GPU half of the timer needs Metal, so it is its own binary and carries the
# label that keeps a run without a GPU from taking it.
bm_add_test(test_timer_gpu SOURCES test_timer_gpu.m LABELS hw)
target_compile_options(test_timer_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_compile_definitions(test_timer_gpu PRIVATE
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/empty.metal")
target_link_libraries(test_timer_gpu PRIVATE
  "-framework Metal"
  "-framework Foundation")

# No timing can see a missing barrier before a counter read, so this reads the
# built library's instructions instead. It needs otool, not the hardware.
add_test(NAME test_timer_isb
  COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/check_isb.sh $<TARGET_FILE:baremetal>)
set_tests_properties(test_timer_isb PROPERTIES SKIP_RETURN_CODE 77)

# It fills a document with samples whose answer is known, so the writing can be
# timed and the numbers compared elsewhere. It asserts nothing itself, so it is
# not a test.
add_executable(perf_results perf_results.c)
target_compile_options(perf_results PRIVATE ${BAREMETAL_WARNINGS})
target_link_libraries(perf_results PRIVATE baremetal)

bm_add_test(test_corpus SOURCES test_corpus.c)
target_compile_definitions(test_corpus PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_CORPUS_DIR="${CMAKE_SOURCE_DIR}/tests/corpus")
add_dependencies(test_corpus bm)

# The hardware tests compile and run the matrix on the device, so they carry
# the label a machine without a GPU skips.
add_test(NAME corpus_check COMMAND bm gpu corpus --check --dir
  ${CMAKE_SOURCE_DIR}/tests/corpus)
add_test(NAME corpus_extract_roundtrip COMMAND test_corpus roundtrip)
add_test(NAME corpus_regenerate COMMAND test_corpus regenerate)
add_test(NAME corpus_check_fail COMMAND test_corpus check-fail)
add_test(NAME corpus_run COMMAND test_corpus run)
add_test(NAME corpus_all COMMAND bm gpu run-corpus --all)
add_test(NAME corpus_cross COMMAND bm gpu run-corpus --cross)
add_test(NAME corpus_cross_flags COMMAND test_corpus cross)
set_tests_properties(corpus_check corpus_extract_roundtrip corpus_regenerate
  corpus_check_fail corpus_run corpus_all corpus_cross corpus_cross_flags
  PROPERTIES LABELS hw)
set_tests_properties(corpus_check PROPERTIES TIMEOUT 60)

bm_add_test(test_patch_test SOURCES test_patch_test.c)
target_include_directories(test_patch_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME patch_test_hw COMMAND test_patch_test hw)
set_tests_properties(patch_test_hw PROPERTIES LABELS hw)
target_compile_definitions(test_patch_test PRIVATE
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/scale.metal")

# The rebuild sweep edits a committed archive, so it needs no hardware. The
# identity check over every kernel compiles each one, and the run check runs
# transplanted archives on the GPU, so both are labelled hw. One source builds
# all three; BM_REBUILD_MODE picks what each binary checks.
bm_add_test(test_archive_rebuild SOURCES test_archive_rebuild.c)
bm_add_test(archive_identity_kernels SOURCES test_archive_rebuild.c LABELS hw)
bm_add_test(archive_run_kernels SOURCES test_archive_rebuild.c LABELS hw)
foreach(target_mode test_archive_rebuild:fixture archive_identity_kernels:kernels
                    archive_run_kernels:run)
  string(REPLACE ":" ";" pair ${target_mode})
  list(GET pair 0 target)
  list(GET pair 1 mode)
  target_compile_definitions(${target} PRIVATE
    BM_BINARY="$<TARGET_FILE:bm>"
    BM_FIXTURE_PATH="${CMAKE_SOURCE_DIR}/tests/fixtures/grow_host.archive"
    BM_KERNELS_DIR="${CMAKE_SOURCE_DIR}/tests/kernels"
    BM_REBUILD_MODE="${mode}")
  add_dependencies(${target} bm)
endforeach()

# The parser, the mean and the writer run on fixed inputs; the snapshot reads
# this machine's IOReport counters, so it carries the hardware label.
bm_add_test(test_clocks SOURCES test_clocks.c)
target_compile_definitions(test_clocks PRIVATE
  BM_FIXTURE_PATH="${CMAKE_SOURCE_DIR}/tests/fixtures/powermetrics-cpu.plist")
add_test(NAME clocks_hw COMMAND test_clocks hw)
set_tests_properties(clocks_hw PROPERTIES LABELS hw)
add_test(NAME clocks_pinned_hw COMMAND test_clocks pinned)
set_tests_properties(clocks_pinned_hw PROPERTIES LABELS hw)
add_test(NAME clocks_span_hw COMMAND test_clocks span)
set_tests_properties(clocks_span_hw PROPERTIES LABELS hw)

# bm timer's results carry clocks; it runs bm timer, which times the GPU.
target_compile_definitions(test_clocks PRIVATE BM_BINARY="$<TARGET_FILE:bm>")
add_dependencies(test_clocks bm)
add_test(NAME clocks_timer_document COMMAND test_clocks timer)
set_tests_properties(clocks_timer_document PROPERTIES LABELS hw)

# A sudo refusal, with a stand-in for sudo loaded into bm, since this machine's
# sudo rules may let powermetrics run. bm exits before it reads any counter.
add_library(fake_sudo SHARED fake_sudo.c)
target_compile_options(fake_sudo PRIVATE ${BAREMETAL_WARNINGS})
target_compile_definitions(test_clocks PRIVATE
  BM_FAKE_SUDO_PATH="$<TARGET_FILE:fake_sudo>")
add_dependencies(test_clocks fake_sudo)
add_test(NAME clocks_sudo_refused COMMAND test_clocks sudo)

bm_add_test(test_gpu_dispatch SOURCES test_gpu_dispatch.c)
add_test(NAME gpu_dispatch_hw COMMAND test_gpu_dispatch hw)
set_tests_properties(gpu_dispatch_hw PROPERTIES LABELS hw)
target_compile_definitions(test_gpu_dispatch PRIVATE
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/dispatch.metal")

bm_add_test(isa_length SOURCES test_isa_length.c)
target_compile_definitions(isa_length PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_CORPUS_DIR="${CMAKE_SOURCE_DIR}/tests/corpus"
  BM_DOC_PATH="${CMAKE_SOURCE_DIR}/docs/isa/g16.md")
add_dependencies(isa_length bm)
add_test(NAME isa_consistency COMMAND isa_length consistency)

target_compile_definitions(isa_length PRIVATE
  BM_PROBE_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/probe_two_stores.metal")
add_test(NAME isa_coverage COMMAND isa_length coverage)
# The held-out kernels are compiled on the device, and the walks run patched
# kernels on it, one of them until the watchdog kills it.
add_test(NAME isa_held_out COMMAND isa_length held-out)
add_test(NAME isa_walk COMMAND isa_length walk)
set_tests_properties(isa_held_out isa_walk PROPERTIES LABELS hw)
set_tests_properties(isa_walk PROPERTIES TIMEOUT 120)
add_test(NAME isa_lengths COMMAND isa_length lengths)
set_tests_properties(isa_lengths PROPERTIES LABELS hw TIMEOUT 300)

add_test(NAME isa_doc COMMAND isa_length doc)

# The byte counts, the GB/s conversion, the closed form and the cluster summary
# need no hardware; one run of every operation at 8 MiB on the CPU and the GPU
# does, and so does the command, which reads the GPU's working set and runs a
# small sweep.
bm_add_test(test_bandwidth SOURCES test_bandwidth.c)
target_compile_definitions(test_bandwidth PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/stream.metal")
add_dependencies(test_bandwidth bm)
add_test(NAME bandwidth_hw COMMAND test_bandwidth hw)
add_test(NAME bandwidth_cli COMMAND test_bandwidth cli)
set_tests_properties(bandwidth_hw bandwidth_cli PROPERTIES LABELS hw)

bm_add_test(disasm SOURCES test_disasm.c)
target_compile_definitions(disasm PRIVATE
  BM_CORPUS_DIR="${CMAKE_SOURCE_DIR}/tests/corpus"
  BM_ISA_DIR="${CMAKE_SOURCE_DIR}/tests/isa"
  BM_DOC_PATH="${CMAKE_SOURCE_DIR}/docs/isa/g16.md")

bm_add_test(test_asm SOURCES test_asm.c)
target_compile_definitions(test_asm PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_CORPUS_DIR="${CMAKE_SOURCE_DIR}/tests/corpus"
  BM_ASM_ERRORS_DIR="${CMAKE_SOURCE_DIR}/tests/isa/asm-errors"
  BM_ISA_DIR="${CMAKE_SOURCE_DIR}/tests/isa")
add_dependencies(test_asm bm)
add_test(NAME asm_roundtrip COMMAND test_asm roundtrip)
add_test(NAME asm_fuzz COMMAND test_asm fuzz)
add_test(NAME asm_error_files COMMAND test_asm errors)
add_test(NAME asm_confirm_length COMMAND test_asm confirm)
bm_add_test(test_gpu_chase SOURCES test_gpu_chase.c)
add_test(NAME gpu_chase_hw COMMAND test_gpu_chase hw)
set_tests_properties(gpu_chase_hw PROPERTIES LABELS hw)
target_compile_definitions(test_gpu_chase PRIVATE
  BM_KERNEL_PATH="${CMAKE_SOURCE_DIR}/tests/kernels/chase.metal")

# Assembling, listing and splicing edit a committed archive, so they need no
# hardware; saxpy_hw runs the hand-written kernel on the GPU.
bm_add_test(test_saxpy SOURCES test_saxpy.c)
target_include_directories(test_saxpy PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(test_saxpy PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_dependencies(test_saxpy bm)
add_test(NAME saxpy_hw COMMAND test_saxpy hw)
set_tests_properties(saxpy_hw PROPERTIES LABELS hw)

# The output checks and the ceiling arithmetic bm apple judges results with
# need no hardware.
bm_add_test(test_apple SOURCES test_apple.c)
target_include_directories(test_apple PRIVATE ${CMAKE_SOURCE_DIR}/src)
# apple_hw runs every case of bm apple once at a small size, on the GPU and the
# CPU, and checks each output and rate.
target_compile_definitions(test_apple PRIVATE BM_BINARY="$<TARGET_FILE:bm>")
add_dependencies(test_apple bm)
add_test(NAME apple_hw COMMAND test_apple hw)
set_tests_properties(apple_hw PROPERTIES LABELS hw TIMEOUT 300)
bm_add_test(test_cpu_chase SOURCES test_cpu_chase.c)
add_test(NAME cpu_chase_hw COMMAND test_cpu_chase hw)
set_tests_properties(cpu_chase_hw PROPERTIES LABELS hw)

# The tile arithmetic and block coverage of the GEMM kernel need no hardware;
# gemm_hw runs both kernels at small and odd shapes on the GPU.
bm_add_test(test_gemm SOURCES test_gemm.c)
target_include_directories(test_gemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(test_gemm PRIVATE BM_BINARY="$<TARGET_FILE:bm>")
add_dependencies(test_gemm bm)
add_test(NAME gemm_hw COMMAND test_gemm hw)
set_tests_properties(gemm_hw PROPERTIES LABELS hw TIMEOUT 300)

# The CPU routines against scalar references at awkward sizes, the split and
# threshold arithmetic, the pool under several callers at once, and the pool
# going idle after a burst of calls.
bm_add_test(test_linalg SOURCES test_linalg.c)
target_include_directories(test_linalg PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME linalg_threads COMMAND test_linalg threads)
# bm vs's block runner against a pair with fixed times, and vs_hw, every case
# of bm vs once at a small size against Accelerate.
bm_add_test(test_vs SOURCES test_vs.c ${CMAKE_SOURCE_DIR}/tools/bm/vs_run.c)
target_include_directories(test_vs PRIVATE ${CMAKE_SOURCE_DIR}/tools/bm)
target_compile_definitions(test_vs PRIVATE BM_BINARY="$<TARGET_FILE:bm>")
add_dependencies(test_vs bm)
add_test(NAME vs_hw COMMAND test_vs hw)
set_tests_properties(vs_hw PROPERTIES LABELS hw TIMEOUT 1200)
# The registry, the run object and the document around it need no hardware.
# validate_fixtures runs tools/validate_results.py over a valid document and
# one broken copy per check, and suite_hw runs one short benchmark through
# bm run and validates what it wrote, so both need Python with jsonschema
# (tools/requirements.txt) and skip without it.
# results_table_stable checks that docs/results.md starts with the table the
# script prints for the committed results file.
find_program(BM_PYTHON3 python3 REQUIRED)
bm_add_test(test_suite SOURCES test_suite.c)
target_include_directories(test_suite PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(test_suite PRIVATE
  BM_BINARY="$<TARGET_FILE:bm>"
  BM_PYTHON="${BM_PYTHON3}"
  BM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  BM_RESULTS_FILE="results/m4pro/Mac16,7.json")
add_dependencies(test_suite bm)
add_test(NAME validate_fixtures COMMAND test_suite fixtures)
set_tests_properties(validate_fixtures PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME suite_hw COMMAND test_suite hw)
set_tests_properties(suite_hw PROPERTIES LABELS hw SKIP_RETURN_CODE 77)
add_test(NAME results_table_stable COMMAND test_suite table
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Built with -mcpu=apple-m4, the flag the streaming sources use: it allows SME2
# only inside streaming functions, so if it let SVE into normal code anywhere
# in the test or the library, the run would fault here on the CPU that has no
# normal-mode SVE. check_streaming reads the instructions for the same thing.
# The pool is built into the test beside the library's own copy, since it is
# not exported and its join is what one of the checks is about.
bm_add_test(test_sme SOURCES test_sme.c ${CMAKE_SOURCE_DIR}/src/sme_pool.c)
target_compile_options(test_sme PRIVATE -mcpu=apple-m4)
target_include_directories(test_sme PRIVATE ${CMAKE_SOURCE_DIR}/src)
set_tests_properties(test_sme PROPERTIES SKIP_RETURN_CODE 77)
# An instrumented build wraps every call the sanitizer inserts in smstop and
# smstart, so reading instructions in order no longer says which mode one runs
# in; test_sme, which runs in that build too, is what holds streaming mode
# there.
if(NOT CMAKE_C_FLAGS MATCHES "-fsanitize" AND NOT BM_SANITIZE)
  add_test(NAME sme_streaming_only
    COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/check_streaming.sh
            $<TARGET_FILE:baremetal> $<TARGET_FILE:bm> $<TARGET_FILE:test_sme>
            $<TARGET_FILE:test_hgemm> $<TARGET_FILE:test_bfgemm>
            $<TARGET_FILE:test_igemm> $<TARGET_FILE:test_dgemm>
            $<TARGET_FILE:test_qgemm> $<TARGET_FILE:test_mlops>
            $<TARGET_FILE:test_bgemm> $<TARGET_FILE:test_bitnet>
            $<TARGET_FILE:test_llm> $<TARGET_FILE:test_transformer_bitnet>
            $<TARGET_FILE:test_llm_bitnet> $<TARGET_FILE:test_i16gemm>
            $<TARGET_FILE:test_i16gemm_hetero> $<TARGET_FILE:test_moe>
            $<TARGET_FILE:test_llm_moe> $<TARGET_FILE:test_spec_decode>
            $<TARGET_FILE:test_fft> $<TARGET_FILE:test_conv2d>
            $<TARGET_FILE:test_sort> $<TARGET_FILE:test_lapack>
            $<TARGET_FILE:test_sparse> $<TARGET_FILE:test_vmath>
            $<TARGET_FILE:test_qr> $<TARGET_FILE:test_knn>
            $<TARGET_FILE:test_eigen> $<TARGET_FILE:test_ssm>
            $<TARGET_FILE:test_img> $<TARGET_FILE:test_dsp>
            $<TARGET_FILE:test_train> $<TARGET_FILE:test_solver>
            $<TARGET_FILE:test_rand> $<TARGET_FILE:test_grid3d>
            $<TARGET_FILE:test_graph> $<TARGET_FILE:test_nbody>
            $<TARGET_FILE:test_cluster> $<TARGET_FILE:test_geom>
            $<TARGET_FILE:test_opt> $<TARGET_FILE:test_codec>
            $<TARGET_FILE:test_olap> $<TARGET_FILE:test_tensor>
            $<TARGET_FILE:test_bio> $<TARGET_FILE:test_crypto>
            $<TARGET_FILE:test_splat> $<TARGET_FILE:test_cfd>
            $<TARGET_FILE:test_zk> $<TARGET_FILE:test_gbdt>
            $<TARGET_FILE:test_ot> $<TARGET_FILE:test_seq>
            $<TARGET_FILE:test_fem> $<TARGET_FILE:test_tomo>
            $<TARGET_FILE:test_mcmc> $<TARGET_FILE:test_em>
            $<TARGET_FILE:test_qsim> $<TARGET_FILE:test_fin>
            $<TARGET_FILE:test_robotics> $<TARGET_FILE:test_slam>
            $<TARGET_FILE:test_wavelet> $<TARGET_FILE:test_ode>
            $<TARGET_FILE:test_rf> $<TARGET_FILE:test_gp>
            $<TARGET_FILE:test_mesh> $<TARGET_FILE:test_gnn>
            $<TARGET_FILE:test_vision> $<TARGET_FILE:test_comm>
            $<TARGET_FILE:test_spectral> $<TARGET_FILE:test_sph>
            $<TARGET_FILE:test_mpm> $<TARGET_FILE:test_astro>
            $<TARGET_FILE:test_chem> $<TARGET_FILE:test_geo>
            $<TARGET_FILE:test_plasma> $<TARGET_FILE:test_lp>
            $<TARGET_FILE:test_transport> $<TARGET_FILE:test_mhd>
            $<TARGET_FILE:test_sar> $<TARGET_FILE:test_optics>
            $<TARGET_FILE:test_dg> $<TARGET_FILE:test_bem>
            $<TARGET_FILE:test_gfd> $<TARGET_FILE:test_circuit>
            $<TARGET_FILE:test_lattice> $<TARGET_FILE:test_voronoi>
            $<TARGET_FILE:test_tns> $<TARGET_FILE:test_bigint>
            $<TARGET_FILE:test_coding> $<TARGET_FILE:test_dss>
            $<TARGET_FILE:test_hom> $<TARGET_FILE:test_pbr>
            $<TARGET_FILE:test_comb> $<TARGET_FILE:test_dem>
            $<TARGET_FILE:test_poly> $<TARGET_FILE:test_cad>
            $<TARGET_FILE:test_mol> $<TARGET_FILE:test_nufft>
            $<TARGET_FILE:test_eda> $<TARGET_FILE:test_tda>
            $<TARGET_FILE:test_phylo> $<TARGET_FILE:test_terrain>
            $<TARGET_FILE:test_power> $<TARGET_FILE:test_ts>
            $<TARGET_FILE:test_ctrl> $<TARGET_FILE:test_neuro>
            $<TARGET_FILE:test_thermo> $<TARGET_FILE:test_stat>
            $<TARGET_FILE:test_mat> $<TARGET_FILE:test_gnss>
            $<TARGET_FILE:test_pgm> $<TARGET_FILE:test_porous>
            $<TARGET_FILE:test_semi> $<TARGET_FILE:test_acoustics>
            $<TARGET_FILE:test_nuclear> $<TARGET_FILE:test_aero>
            $<TARGET_FILE:test_gr> $<TARGET_FILE:test_battery>
            $<TARGET_FILE:test_econ> $<TARGET_FILE:test_biomed>
            $<TARGET_FILE:test_geodyn> $<TARGET_FILE:test_mech>
            $<TARGET_FILE:test_mag> $<TARGET_FILE:test_hydro>
            $<TARGET_FILE:test_photonics> $<TARGET_FILE:test_condmat>
            $<TARGET_FILE:test_combust> $<TARGET_FILE:test_fracture>
            $<TARGET_FILE:test_cosmo> $<TARGET_FILE:test_game>
            $<TARGET_FILE:test_xray> $<TARGET_FILE:test_polymer>
            $<TARGET_FILE:test_ultrasound> $<TARGET_FILE:test_lidar>)
  set_tests_properties(sme_streaming_only PROPERTIES SKIP_RETURN_CODE 77)
endif()
# The listings under tests/sme say the check itself works: it must reject SVE
# under an smstart za alone and after the smstop, and accept it between them.
add_test(NAME sme_streaming_controls
  COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/check_streaming_controls.sh
          ${CMAKE_CURRENT_SOURCE_DIR}/check_streaming.sh)
set_tests_properties(sme_streaming_controls PROPERTIES SKIP_RETURN_CODE 77)
# The chain's reference is plain arithmetic; the GPU part runs both ways of the
# chain under both ways of waiting and must reproduce it bit for bit.
bm_add_test(test_gpu_chain SOURCES test_gpu_chain.m)
target_include_directories(test_gpu_chain PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_gpu_chain PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gpu_chain PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gpu_chain_hw COMMAND test_gpu_chain hw)
set_tests_properties(gpu_chain_hw PROPERTIES LABELS hw)

# The split product runs the tile kernel and a CPU routine on one set of
# buffers at once, so it needs the GPU.
bm_add_test(test_hetero SOURCES test_hetero.m LABELS hw)
target_include_directories(test_hetero PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_hetero PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_hetero PRIVATE
  "-framework Metal"
  "-framework Foundation")

# Binary16 SME2 CPU checks need no GPU; hgemm_hw exercises the split binary16
# GPU + CPU engine over shared Metal buffers.
bm_add_test(test_hgemm SOURCES test_hgemm.m)
target_include_directories(test_hgemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_hgemm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_hgemm PRIVATE
  "-framework Metal"
  "-framework Foundation")
set_tests_properties(test_hgemm PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME hgemm_hw COMMAND test_hgemm hw)
set_tests_properties(hgemm_hw PROPERTIES LABELS hw)

# BFloat16 SME2 CPU checks need no GPU; bfgemm_hw exercises standalone Metal
# bfloat16 kernels and the split bfloat16 GPU + CPU engine over shared buffers.
bm_add_test(test_bfgemm SOURCES test_bfgemm.m)
target_include_directories(test_bfgemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_bfgemm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_bfgemm PRIVATE
  "-framework Metal"
  "-framework Foundation")
set_tests_properties(test_bfgemm PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME bfgemm_hw COMMAND test_bfgemm hw)
set_tests_properties(bfgemm_hw PROPERTIES LABELS hw)

# Int8 SME2 CPU checks need no GPU; igemm_hw cross-checks bm_sme_igemm_f32
# bit for bit against MPSMatrixMultiplication (int8 -> float32).
bm_add_test(test_igemm SOURCES test_igemm.m)
target_include_directories(test_igemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_igemm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_igemm PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework Foundation")
set_tests_properties(test_igemm PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME igemm_hw COMMAND test_igemm hw)
set_tests_properties(igemm_hw PROPERTIES LABELS hw)

# Double-precision SME2 CPU checks cover exact and non-exact FP64 accumulation,
# non-multiple boundaries, multi-pass k, busy-pool fallback, and concurrency.
bm_add_test(test_dgemm SOURCES test_dgemm.c)
set_tests_properties(test_dgemm PROPERTIES SKIP_RETURN_CODE 77)

# Int8 Metal GPU and whole-machine GPU + SME2 planner checks need no GPU;
# igemm_hetero_hw runs standalone Metal int8, chunk-flush, split-K, hetero,
# and MPS parity checks on hardware.
bm_add_test(test_igemm_hetero SOURCES test_igemm_hetero.m)
target_include_directories(test_igemm_hetero PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_igemm_hetero PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_igemm_hetero PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework Foundation")
add_test(NAME igemm_hetero_hw COMMAND test_igemm_hetero hw)
set_tests_properties(igemm_hetero_hw PROPERTIES LABELS hw)

# W4A16 quantized GEMM/GEMV checks cover CPU NEON/SME2 argument validation,
# group sizes 32/64/128, symmetric and affine modes, multi-pass K, and 6-thread
# TSan stress; qgemm_hw covers GPU, whole-machine hetero, private-buffer
# rejection, and MPSGraph dequantization and matmul parity.
bm_add_test(test_qgemm SOURCES test_qgemm.m)
target_include_directories(test_qgemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_qgemm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_qgemm PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
set_tests_properties(test_qgemm PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME qgemm_hw COMMAND test_qgemm hw)
set_tests_properties(qgemm_hw PROPERTIES LABELS hw)

# Descriptor validation and split-KV planner invariants need no GPU; sdpa_hw
# verifies FP32, FP16, BF16, causal, GQA, decode, stress, and MPSGraph parity.
bm_add_test(test_sdpa SOURCES test_sdpa.m)
target_compile_options(test_sdpa PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_sdpa PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME sdpa_hw COMMAND test_sdpa hw)
set_tests_properties(sdpa_hw PROPERTIES LABELS hw TIMEOUT 300)

# Transformer elementwise and reduction ops: CPU NEON checks cover FP32, FP16,
# and BF16 across ragged dimensions, edge cases, aliasing, canaries, argument
# validation, and 6-thread concurrency; mlops_hw covers Metal GPU ops,
# single-command-buffer chaining, buffer bounds, and MPSGraph/Accelerate parity.
bm_add_test(test_mlops SOURCES test_mlops.m)
target_compile_options(test_mlops PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mlops PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME mlops_hw COMMAND test_mlops hw)
set_tests_properties(mlops_hw PROPERTIES LABELS hw)

# 1-bit binary SME2 BMOPA/BMOPS CPU checks cover hardware tile semantics,
# ragged dimensions, dirty unused tail bits, multi-pass k, extremes, guard
# canaries, argument validation, and 6-thread concurrency; bgemm_hw checks
# bit-for-bit parity against Accelerate cblas_sgemm and MPS (FP16 and Int8).
bm_add_test(test_bgemm SOURCES test_bgemm.m)
target_include_directories(test_bgemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_bgemm PRIVATE
  -mcpu=apple-m4
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_bgemm PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework Accelerate"
  "-framework Foundation")
set_tests_properties(test_bgemm PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME bgemm_hw COMMAND test_bgemm hw)
set_tests_properties(bgemm_hw PROPERTIES LABELS hw)

# End-to-end quantized W4A16 Transformer layer checks cover descriptor
# validation and bit-exact host weight concatenation (non-hw), plus
# double-precision reference, multi-step autoregressive KV-cache equivalence,
# GPU vs whole-machine hetero parity, 2-layer single-command-buffer chaining,
# MPSGraph parity, and private/undersized buffer rejection (hw).
bm_add_test(test_transformer SOURCES test_transformer.m)
target_compile_options(test_transformer PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_transformer PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME transformer_hw COMMAND test_transformer hw)
set_tests_properties(transformer_hw PROPERTIES LABELS hw TIMEOUT 300)

# BitNet b1.58 ternary W1.58A8 and 4-tile BMOPA W1.58A4 CPU checks cover
# hardware tile algebra, dirty unused tail bits, ragged shapes, multi-pass k,
# extremes, guard canaries, validation, and 6-thread concurrency; bitnet_hw
# covers Metal GPU, K > 131072 chunk-flush, whole-machine hetero, private
# buffer rejection, and Accelerate/MPS/MPSGraph parity.
bm_add_test(test_bitnet SOURCES test_bitnet.m)
target_include_directories(test_bitnet PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_bitnet PRIVATE
  -mcpu=apple-m4
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_bitnet PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
set_tests_properties(test_bitnet PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME bitnet_hw COMMAND test_bitnet hw)
set_tests_properties(bitnet_hw PROPERTIES LABELS hw)

# Complete multi-layer W4A16 LLM engine checks cover descriptor validation and
# strict float32 greedy/top-k/top-p sampling (non-hw), plus multi-layer
# double-precision reference, 1-CB vs L-CB bit-exact equivalence, autoregressive
# prompt+decode generation, GPU-vs-Hetero parity, 3-layer MPSGraph parity, and
# out-of-range-token / undersized / private-buffer rejection (hw).
bm_add_test(test_llm SOURCES test_llm.m)
# The sampler order checks compare the shared radix sort in src/sample_sort.h
# against qsort element by element.
target_include_directories(test_llm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(test_llm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_llm PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME llm_hw COMMAND test_llm hw)
set_tests_properties(llm_hw PROPERTIES LABELS hw TIMEOUT 300)

# End-to-end BitNet b1.58 ternary Transformer layer checks cover descriptor
# validation and bit-plane weight concatenation (non-hw), plus double-precision
# reference, tie-free/zero-row quantization, autoregressive KV equivalence, GPU
# vs whole-machine hetero parity, 2-layer stacked single-CB encode, MPSGraph
# parity, strict private/undersized buffer rejection, and 6-caller TSan stress.
bm_add_test(test_transformer_bitnet SOURCES test_transformer_bitnet.m)
target_compile_options(test_transformer_bitnet PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_transformer_bitnet PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME transformer_bitnet_hw COMMAND test_transformer_bitnet hw)
set_tests_properties(transformer_bitnet_hw PROPERTIES LABELS hw TIMEOUT 300)

# Complete multi-layer BitNet b1.58 ternary LLM engine checks cover descriptor
# validation (non-hw), plus multi-layer double-precision reference (W1.58A8 and
# W1.58A4), 1-CB vs L-CB bit-exact stacking, autoregressive prompt+decode and
# generate parity, GPU-vs-Hetero parity, 3-layer MPSGraph parity, out-of-range
# token / undersized / private-buffer rejection, and 6-caller TSan stress (hw).
bm_add_test(test_llm_bitnet SOURCES test_llm_bitnet.m)
target_compile_options(test_llm_bitnet PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_llm_bitnet PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME llm_bitnet_hw COMMAND test_llm_bitnet hw)
set_tests_properties(llm_bitnet_hw PROPERTIES LABELS hw TIMEOUT 300)

# Int16 SME2 CPU checks cover exact int32 and int64 accumulation, signed
# extremes and modular wrap, ragged boundaries, multi-pass k, guard canaries,
# argument validation, busy-pool fallback, and 6-thread concurrency; i16gemm_hw
# cross-checks against Accelerate cblas_dgemm/cblas_sgemm, MPS, and MPSGraph.
bm_add_test(test_i16gemm SOURCES test_i16gemm.m)
target_compile_options(test_i16gemm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_i16gemm PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
set_tests_properties(test_i16gemm PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME i16gemm_hw COMMAND test_i16gemm hw)
set_tests_properties(i16gemm_hw PROPERTIES LABELS hw)

# Int16 Metal GPU and whole-machine GPU + SME2 checks cover Karatsuba algebra
# and NULL validation (non-hw), plus exact bounded tiers, full-range extremes,
# sparse single-outlier traps, odd/prime/1-wide shapes, non-zero offsets with
# guard canaries, MTLStorageModePrivate handling, 2048^3 3-split invariance,
# Apple MPSGraph/cblas_dgemm parity, and 6-caller TSan concurrency stress (hw).
bm_add_test(test_i16gemm_hetero SOURCES test_i16gemm_hetero.m)
target_compile_options(test_i16gemm_hetero PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_i16gemm_hetero PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME i16gemm_hetero_hw COMMAND test_i16gemm_hetero hw)
set_tests_properties(i16gemm_hetero_hw PROPERTIES LABELS hw)

# Quantized W4A16 Mixture-of-Experts FFN checks cover descriptor validation,
# byte-size/overflow invariants, and NULL handling (non-hw), plus double
# reference across both router modes and equal-logit ties, group sizes
# 32/64/128, symmetric and affine modes, all decode/prefill token regimes,
# skewed 0%/100% routing, strict float32 accumulation, GPU/HETERO/AUTO parity,
# composable 2-block single-CB encode, private/undersized buffer checks,
# MPSGraph parity, and 4-caller TSan concurrency stress (hw).
bm_add_test(test_moe SOURCES test_moe.m)
target_compile_options(test_moe PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_moe PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME moe_hw COMMAND test_moe hw)
set_tests_properties(moe_hw PROPERTIES LABELS hw TIMEOUT 300)

# End-to-end quantized W4A16 sparse MoE LLM checks cover Qwen3/Mixtral
# descriptor and paged KV validation, overflow checks, and NULL guards
# (non-hw), plus double-precision reference parity across decoupled q_dim != H
# with QK-RMSNorm (Qwen3) and equal-dim without QK-RMSNorm (Mixtral), single-
# and multi-layer prefill/decode/generate, GPU vs HETERO vs AUTO, tied/untied
# W4A16 & FP16 embeddings and LM head, GPU argmax-only path, paged NATIVE/I8/Q4
# (including atomic ng == 1 nibble preservation and NaN-poisoned unreferenced
# slots), private/undersized/out-of-range rejection, MPSGraph parity, and
# 4-caller TSan concurrency stress (hw).
bm_add_test(test_llm_moe SOURCES test_llm_moe.m)
target_compile_options(test_llm_moe PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_llm_moe PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME llm_moe_hw COMMAND test_llm_moe hw)
set_tests_properties(llm_moe_hw PROPERTIES LABELS hw TIMEOUT 300)

# Speculative decoding checks cover descriptor validation, greedy and lossless
# strict float32 rejection sampling (including statistical TV/chi-square
# equivalence) without hardware, plus bit-exact greedy equivalence vs standalone
# target across identical/perturbed/orthogonal/heterogeneous models, paged
# NATIVE/I8/Q4 zero-copy rollback with NaN-poisoned spare pages, stochastic
# end-to-end generation, 1-CB vs multi-CB and double-precision logit parity,
# and 4-caller shared-handle TSan concurrency stress (hw).
bm_add_test(test_spec_decode SOURCES test_spec_decode.m)
target_compile_options(test_spec_decode PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_spec_decode PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME spec_decode_hw COMMAND test_spec_decode hw)
set_tests_properties(spec_decode_hw PROPERTIES LABELS hw TIMEOUT 300)

# Single-precision 1D and 2D FFT checks cover descriptor/overflow validation,
# pure-double naive DFT exactness, double-precision vDSP parity up to 1M,
# Parseval energy conservation, forward+inverse invertibility, in-place and
# multi-thread parity, range slicing, and 4-thread CPU TSan stress (non-hw);
# fft_hw covers all Metal GPU 1D/R2C/C2R/2D kernel tiers up to 4M and 4096^2,
# non-zero byte offsets with guard canaries, Apple MPSGraph parity, whole-
# machine hetero/auto parity, strict private/undersized buffer checks, and
# 4-caller shared-handle TSan concurrency stress.
bm_add_test(test_fft SOURCES test_fft.m)
target_compile_options(test_fft PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_fft PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME fft_hw COMMAND test_fft hw)
set_tests_properties(fft_hw PROPERTIES LABELS hw TIMEOUT 120)

# 2D and depthwise convolution checks cover descriptor validation, strict
# float32 accumulation traps, CPU SME2/NEON parity across 1x1/3x3/5x5/7x7,
# Winograd F(2x2)/F(4x4), strided/dilated/grouped/depthwise, odd row slicing,
# and 4-thread CPU concurrency without hardware, plus Metal GPU parity across
# all algorithms, non-zero byte offsets with guard canaries, Apple MPSGraph
# parity, whole-machine GPU+CPU hetero parity, MTLStorageModePrivate handling,
# and 4-caller shared-handle TSan concurrency stress (hw).
bm_add_test(test_conv2d SOURCES test_conv2d.m)
target_compile_options(test_conv2d PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_conv2d PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME conv2d_hw COMMAND test_conv2d hw)
set_tests_properties(conv2d_hw PROPERTIES LABELS hw TIMEOUT 300)

# Parallel radix sort, Top-K, and prefix scan checks cover descriptor and
# overflow validation, exact key bijections, stability and lowest-index
# tie-breaking across U32/I32/F32, adversarial duplicates and extreme floats,
# in-place parity, partial batch slicing with guard canaries, and 4-thread CPU
# TSan stress (non-hw); sort_hw covers single-TG and multi-block GPU kernels up
# to 16M and 32x128256 Top-K, non-zero byte offsets with guard canaries, Apple
# MPSGraph parity, whole-machine hetero/auto parity, strict private/undersized
# buffer checks, and 4-caller shared-handle TSan concurrency stress.
bm_add_test(test_sort SOURCES test_sort.m)
target_compile_options(test_sort PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_sort PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME sort_hw COMMAND test_sort hw)
set_tests_properties(sort_hw PROPERTIES LABELS hw TIMEOUT 180)

# Dense linear algebra solver checks cover argument/bounds/offset validation,
# backward-residual stability across all 16 TRSM modes, POTRF/POTRS and
# GETRF/GETRS in FP32 and FP64, non-SPD and singular detection with exact
# 1-based info, rectangular M!=N LU, NaN guard columns for lda>n, untouched
# opposite triangle preservation, odd/prime sizes up to 1025, Accelerate
# $NEWLAPACK parity, and 4-thread CPU concurrency (non-hw), plus pure Metal
# GPU and whole-machine hetero/auto parity up to 2048, non-zero byte offsets
# with guard canaries, MTLStorageModePrivate handling, Apple MPS parity, and
# 4-caller shared-handle TSan concurrency stress (hw).
bm_add_test(test_lapack SOURCES test_lapack.m)
target_compile_options(test_lapack PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_lapack PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME lapack_hw COMMAND test_lapack hw)
set_tests_properties(lapack_hw PROPERTIES LABELS hw TIMEOUT 300)

# Sparse linear algebra (CSR SpMV/SpMM and 8x8/16x16/32x32 BSR block-sparse
# SpMM) checks cover descriptor/structure validation, strict float32/float64
# accumulation traps, empty/odd/duplicate/unsorted and power-law hub-row
# matrices, partial-row guard canaries, Accelerate Sparse BLAS parity, and
# 4-thread CPU TSan stress (non-hw); sparse_hw covers Metal GPU kernels,
# non-zero 4/16/64 B offset canaries, FP64 GPU rejection, MTLStorageModePrivate
# checks, NNZ-balanced hetero parity, Accelerate/MPSGraph parity, and 4-caller
# shared-handle TSan stress.
bm_add_test(test_sparse SOURCES test_sparse.m)
target_compile_options(test_sparse PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_sparse PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME sparse_hw COMMAND test_sparse hw)
set_tests_properties(sparse_hw PROPERTIES LABELS hw TIMEOUT 180)

# Vector transcendental math checks cover capability and argument validation,
# 1M stratified ULP and IEEE-754 special-value verification across all 11 ops
# in FP32 and FP64, odd/tail sizes, in-place aliasing, Accelerate vForce
# parity, and 4-thread CPU TSan stress (non-hw), plus Metal GPU and whole-
# machine hetero/auto parity, non-zero byte offsets with guard canaries,
# single-CB composable encode chaining, strict MTLStorageModePrivate handling,
# Apple MPSGraph parity, 4-caller shared-handle TSan stress, and 8-caller
# shared-engine unary/sincos/pow stress checked element by element against the
# serial result on the same engine (hw).
bm_add_test(test_vmath SOURCES test_vmath.m)
target_compile_options(test_vmath PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_vmath PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME vmath_hw COMMAND test_vmath hw)
set_tests_properties(vmath_hw PROPERTIES LABELS hw TIMEOUT 180)

# Orthogonal factorizations and linear least squares (GEQRF, ORMQR, GELS, TSQR)
# cover argument/overflow/singularity validation, backward-stable reconstruction
# and orthogonality across square/tall/wide/odd/padded/adversarial matrices,
# ill-conditioned GELS and normal-equation orthogonality, Accelerate $NEWLAPACK
# parity, and 4-thread CPU TSan stress (non-hw); qr_hw covers Metal GPU and
# whole-machine lookahead hetero/auto parity up to 1024^2 (including odd lda),
# 3-tier GPU TSQR, MTLStorageModePrivate handling, and 4-caller shared-handle
# TSan concurrency stress.
bm_add_test(test_qr SOURCES test_qr.m)
target_compile_options(test_qr PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_qr PRIVATE
  "-framework Metal"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME qr_hw COMMAND test_qr hw)
set_tests_properties(qr_hw PROPERTIES LABELS hw TIMEOUT 300)

# Fused dense vector similarity search (KNN) checks cover descriptor and API
# validation, exactness against pure-double references across IP/Cosine/L2 in
# FP32 and FP16, tie-breaking, zero-norm Cosine, duplicate L2, canceling-sum
# strict float32 accumulation, guard canaries, Accelerate parity, and 4-thread
# CPU concurrency (non-hw), plus Metal GPU and whole-machine hetero/auto parity,
# non-zero byte offsets with single-CB chaining, MTLStorageModePrivate checks,
# MPS/MPSGraph parity, and 4-caller shared-handle TSan stress (hw).
bm_add_test(test_knn SOURCES test_knn.m)
target_compile_options(test_knn PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_knn PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME knn_hw COMMAND test_knn hw)
set_tests_properties(knn_hw PROPERTIES LABELS hw TIMEOUT 300)

# Symmetric eigendecomposition, exact SVD, and randomized SVD (SYEVD, GESVD,
# RSVD) cover capability/argument/overflow validation, pure-double backward
# stability across square/tall/wide/odd/padded/adversarial/clustered/extreme-
# scale/ill-conditioned matrices with NaN-poisoned unread opposite triangles,
# Accelerate $NEWLAPACK parity, and 4-thread CPU TSan stress (non-hw);
# eigen_hw covers Metal GPU and whole-machine hetero/auto/CPU parity up to
# 1024^2 (including odd lda), strict MTLStorageModePrivate handling across
# every active buffer slot, and 4-caller shared-handle TSan concurrency stress.
bm_add_test(test_eigen SOURCES test_eigen.m)
target_compile_options(test_eigen PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_eigen PRIVATE
  "-framework Metal"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME eigen_hw COMMAND test_eigen hw)
set_tests_properties(eigen_hw PROPERTIES LABELS hw TIMEOUT 300)

# Mamba-2 / Structured State-Space Duality (SSM) checks cover descriptor and
# aliasing validation, 100%-element pure-double sequential recurrence parity
# across FP32/FP16 and odd/prime lengths, exact state-chaining (prefill ->
# prefill -> decode step), FP16 canceling-sum and large-negative/zero decay
# traps, causal Conv1d + SiLU streaming equivalence, and 4-thread CPU TSan
# stress (non-hw); ssm_hw covers Metal GPU, whole-machine hetero/auto parity,
# single-CB composable encode chaining with 4/16/64-byte 0xA5 guard canaries,
# strict MTLStorageModePrivate checks across every buffer slot, MPSGraph
# parity, and 4-caller shared-handle TSan concurrency stress.
bm_add_test(test_ssm SOURCES test_ssm.m)
target_compile_options(test_ssm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_ssm PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME ssm_hw COMMAND test_ssm hw)
set_tests_properties(ssm_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine image and vision processing checks cover descriptor and API
# validation, 100%-element pure-double reference parity across U8/F16/F32,
# 1/4 channels, CLAMP/ZERO borders, odd/prime dimensions, padded strides with
# 0xA5 row-tail canaries, F16 strict float32 cancellation traps, alpha
# preservation, Accelerate vImage parity, and 4-thread CPU concurrency (non-hw);
# img_hw covers Metal GPU single-pass and 2-pass kernels, whole-machine hetero
# row-band execution, single-command-buffer chaining at non-zero byte offsets
# with guard bands, strict MTLStorageModePrivate handling, Apple MPSImage
# parity, and 4-caller shared-handle TSan concurrency stress.
bm_add_test(test_img SOURCES test_img.m)
target_compile_options(test_img PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_img PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME img_hw COMMAND test_img hw)
set_tests_properties(img_hw PROPERTIES LABELS hw TIMEOUT 300)

# Audio and digital signal processing (FIR, overlap-save FFT convolution,
# parallel affine prefix-scan cascaded biquad IIR, fused STFT/ISTFT/Log-Mel,
# and cross-/auto-correlation) checks cover descriptor/overflow/aliasing
# validation, 100%-element pure-double parity across odd/prime lengths and
# FP32/FP16 (with FP16 canceling-sum trap), resonant Q=10 r=0.995 biquads and
# streaming state-chaining, exact COLA invertibility, vDSP parity, and 4-thread
# CPU TSan stress (non-hw); dsp_hw covers Metal GPU across all kernel tiers,
# non-zero offsets with 0xA5 guard canaries, single-CB composable encode
# chaining, strict MTLStorageModePrivate handling across every active buffer
# slot, whole-machine hetero parity, MPSGraph parity, and 4-caller shared-
# handle GPU TSan concurrency stress.
bm_add_test(test_dsp SOURCES test_dsp.m)
target_compile_options(test_dsp PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_dsp PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME dsp_hw COMMAND test_dsp hw)
set_tests_properties(dsp_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine fused ML training and optimization checks cover descriptor and
# aliasing validation, pure-double analytic and finite-difference gradient
# checks across Cross-Entropy, FlashAttention-2 forward-with-LSE and backward,
# RMSNorm backward, SwiGLU backward, decoupled AdamW and global L2 grad-norm,
# ignore_index and label_smoothing, in-place aliasing, FP16 large-cancellation
# traps, 0xA5 guard canaries, and 4-thread CPU concurrency (non-hw); train_hw
# covers Metal GPU, whole-machine hetero/auto execution, single-CB composable
# chaining at non-zero 4-byte-aligned offsets, strict MTLStorageModePrivate
# checks across every active slot, Apple MPSGraph autograd parity, and 4-caller
# shared-handle TSan concurrency stress.
bm_add_test(test_train SOURCES test_train.m)
target_compile_options(test_train PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_train PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Foundation")
add_test(NAME train_hw COMMAND test_train hw)
set_tests_properties(train_hw PROPERTIES LABELS hw TIMEOUT 300)

# Iterative sparse linear solver (PCG, BiCGSTAB, restarted GMRES(m)) checks
# cover descriptor/CSR/parameter validation, edge cases (nnz==0, n==1, diagonal,
# zero-RHS, already-converged x0, max_iters stop, singular-diag, duplicates,
# symmetric storage), pure-double true residual parity across 2D/3D SPD,
# non-symmetric advection-diffusion, and power-law graphs, Accelerate
# SparseSolve parity, and 4-thread CPU TSan stress (non-hw); solver_hw covers
# single-CB batched Metal GPU kernels (1T/sub8/long-row), mixed-precision FP64
# iterative refinement to 1e-12 true residual, ill-conditioned kappa=1e8 CPU
# fallback, non-zero offsets with 0xA5 guard canaries, strict
# MTLStorageModePrivate checks, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_solver SOURCES test_solver.m)
target_compile_options(test_solver PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_solver PRIVATE
  "-framework Metal"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME solver_hw COMMAND test_solver hw)
set_tests_properties(solver_hw PROPERTIES LABELS hw TIMEOUT 300)

# Counter-based PRNG (Philox-4x32-10), Box-Muller / Truncated Normal, Joe-Kuo
# Sobol QMC, Gumbel-Max Categorical sampling, and zero-materialization GBM
# Monte Carlo checks cover Salmon SC11 KAT vectors, validation, 1T/10T and
# odd-offset skip-ahead determinism, 64D Sobol stratification, 1M-sample
# statistical moments/chi-squared, Black-Scholes & antithetic variance checks,
# and 4-thread CPU TSan stress (non-hw); rand_hw covers bit-for-bit CPU == GPU
# == HETERO determinism, non-zero offset 0xA5 guard canaries, single-CB
# composable encode chaining, every-slot MTLStorageModePrivate checks, Apple
# MPSMatrixRandom/MPSGraph parity, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_rand SOURCES test_rand.m)
target_compile_options(test_rand PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_rand PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME rand_hw COMMAND test_rand hw)
set_tests_properties(rand_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine 3D volumetric compute checks cover descriptor/overflow/overlap
# validation, pure-double 3D DFT exactness and Parseval energy conservation,
# R2C/C2R invertibility, 7/27-point stencils (FP32 and FP64) across all three
# boundary conditions, analytical heat decay and discrete acoustic wave energy
# conservation (orders 2/4/8, damping/PML), separable and depthwise 3D conv,
# and 4-thread CPU TSan stress (non-hw); grid3d_hw covers Metal GPU across all
# FFT/stencil/TB=4 PDE/conv tiers, non-zero byte offsets with 0xA5 canaries,
# single-CB composable encode chaining, strict MTLStorageModePrivate handling
# on every active slot, Apple MPSGraph parity, and 4-caller shared-handle TSan
# concurrency stress.
bm_add_test(test_grid3d SOURCES test_grid3d.m)
target_compile_options(test_grid3d PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_grid3d PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME grid3d_hw COMMAND test_grid3d hw)
set_tests_properties(grid3d_hw PROPERTIES LABELS hw TIMEOUT 300)

# Parallel graph analytics and shortest-path checks cover descriptor, CSR, and
# weight validation, empty/single/disconnected/self-loop/multi-edge/chain/
# clique/directed-dangling/RMAT/3D-grid exact parity across Push-Pull BFS (with
# parent tree verification), double-precision Dijkstra SSSP, pure-double and
# Accelerate Sparse BLAS PageRank (mass conservation), canonical min-ID CC,
# exact 64-bit Triangle Counting, and 4-thread CPU TSan stress (non-hw);
# graph_hw covers Metal GPU, whole-machine hetero/auto parity, single-CB
# composable encode chaining with 0xA5 guard canaries, every-slot
# MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_graph SOURCES test_graph.m)
target_compile_options(test_graph PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_graph PRIVATE
  "-framework Metal"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME graph_hw COMMAND test_graph hw)
set_tests_properties(graph_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine classical particle physics, N-Body, and molecular dynamics
# checks cover descriptor/bounds/aliasing validation, exact pure-double force
# and potential parity across N=1, 7, 63, 257, 2048 in FP32 and FP64, Newton's
# 3rd law momentum conservation, 100-step Kepler and Plummer Velocity-Verlet
# energy conservation and time-reversibility, periodic minimum-image LJ 12-6
# parity vs O(N^2) pure-double reference (forces, virial, potential, skin
# rebuild), 3D KDE/SPH parity, and 4-thread CPU TSan stress (non-hw); nbody_hw
# covers Metal GPU tiers, extreme pinned-split 128B cache-line disjoint HETERO,
# 0xA5 offset guard canaries, single-CB composable encode chaining, every-slot
# MTLStorageModePrivate matrix, MPSGraph parity, and 4-caller shared-handle
# GPU/HETERO TSan stress.
bm_add_test(test_nbody SOURCES test_nbody.m)
target_compile_options(test_nbody PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_nbody PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME nbody_hw COMMAND test_nbody hw)
set_tests_properties(nbody_hw PROPERTIES LABELS hw TIMEOUT 300)

# Clustering and statistical ML checks cover parameter/overlap validation,
# pure-double exact verification across odd shapes for K-Means (assign, fit,
# tie-breaking, large-offset cancellation, empty-cluster recovery, K-Means++
# monotonicity), diagonal GMM EM (monotonic log-likelihood, shifted and direct
# paths, reg_covar floor), L2 Logistic Regression (finite-difference gradient
# check, extreme-logit softplus, L-BFGS convergence), 0xA5 guard canaries, and
# 4-thread CPU TSan stress (non-hw); cluster_hw covers Metal GPU, adaptive and
# extreme pinned-split hetero parity, single-CB composable encode chaining with
# offset canaries, every-slot MTLStorageModePrivate matrix, Apple MPSGraph and
# Accelerate parity, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_cluster SOURCES test_cluster.m)
target_compile_options(test_cluster PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_cluster PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME cluster_hw COMMAND test_cluster hw)
set_tests_properties(cluster_hw PROPERTIES LABELS hw TIMEOUT 300)

# 3D computational geometry, Karras LBVH ray-tracing, point-cloud search, and
# rigid ICP checks cover descriptor/bounds/overlap validation, exact brute-force
# pure-double raycast/anyhit parity on degenerate, coplanar, axis-aligned,
# parallel, and zero-dir rays, duplicate-Morton tie-breaks, known rigid ICP
# recovery with det(R) == +1, and 4-thread CPU TSan stress (non-hw); geom_hw
# covers Metal GPU LBVH build/rebuild/refit, extreme 0.01/0.99 hetero splits on
# odd query counts, 0xA5 offset guard canaries with single-CB encode chaining,
# every-slot MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_geom SOURCES test_geom.m)
target_compile_options(test_geom PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_geom PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME geom_hw COMMAND test_geom hw)
set_tests_properties(geom_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine numerical optimization, Kalman filtering, and convex quadratic
# programming checks cover descriptor/bounds/aliasing validation, exact KKT
# primal/dual/complementarity checks on QP ADMM and multi-RHS NNLS across
# active/inactive/degenerate bounds in FP32 and FP64, exact pure-double Joseph-
# form Kalman filter and RTS smoother parity with PSD covariance and log-
# likelihood checks, box-constrained L-BFGS-B checks across all 6 objectives,
# and 4-thread CPU TSan stress (non-hw); opt_hw covers all Metal GPU tiers,
# extreme pinned-split odd-batch 128B cache-line disjoint HETERO with 8-call
# steady-state spin-wait checks, 0xA5 offset guard canaries, single-CB encode
# chaining, every-slot MTLStorageModePrivate matrix, Accelerate/MPSGraph parity,
# and 4-caller shared-handle GPU/HETERO TSan concurrency stress.
bm_add_test(test_opt SOURCES test_opt.m)
target_compile_options(test_opt PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_opt PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME opt_hw COMMAND test_opt hw)
set_tests_properties(opt_hw PROPERTIES LABELS hw TIMEOUT 300)

# Columnar compression, bit-packing, Delta-FOR, Parquet BYTE_STREAM_SPLIT,
# hardware Castagnoli CRC32C, and parallel BLAKE3-256 checks cover official RFC
# 3720 CRC32C and BLAKE3-256 KAT vectors, Apple COMPRESSION_LZ4_RAW
# bidirectional interop, hostile LZ4 fuzz bounds checks, 1..32-bit bitpack /
# Delta-FOR / BSS exact parity on odd sizes, and 4-thread CPU TSan stress
# (non-hw); codec_hw covers Metal GPU and extreme 0.01/0.99 hetero parity,
# 0xA5 offset guard canaries with single-CB encode chaining, every-slot
# MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_codec SOURCES test_codec.m)
target_compile_options(test_codec PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_codec PRIVATE
  "-framework Metal"
  "-framework Foundation"
  compression)
add_test(NAME codec_hw COMMAND test_codec hw)
set_tests_properties(codec_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine columnar relational analytics and OLAP query engine checks
# cover descriptor/bounds/overlap validation, 100%-row exact parity across
# 0%/1%/50%/100% selectivities and NaN/extreme comparisons, heavy-hitter
# Zipfian skew, 0x00000000 and 0xFFFFFFFF sentinel keys, exact int64 and
# canceling-sum double accumulation, sorted-merge verified INNER/SEMI/ANTI
# unique and duplicate hash joins, and 4-thread CPU TSan stress (non-hw);
# olap_hw covers Metal GPU and whole-machine hetero/auto parity across extreme
# 0.01/0.99 splits on odd row counts, L2-hot partitioned join and duplicate
# fallback, single-CB composable encode chaining with 0xA5 guard canaries,
# every-slot MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_olap SOURCES test_olap.m)
target_compile_options(test_olap PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_olap PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME olap_hw COMMAND test_olap hw)
set_tests_properties(olap_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine N-D tensor algebra checks cover 1D..8D permute bijections and
# stride collapse, batched and broadcast strided GEMM (FP32/FP16/FP64 with
# strict FP32 accumulation traps), multi-index einsum contractions, mode-n TTM
# and 3D MTTKRP across all modes, and 4-thread CPU TSan stress (non-hw);
# tensor_hw covers Metal GPU kernels, single-CB 0xA5 offset guard canaries,
# extreme 0.01/0.99 odd-ragged hetero splits, every-slot MTLStorageModePrivate
# matrix, Apple MPS/MPSGraph/Accelerate parity, and 4-caller GPU/HETERO TSan.
bm_add_test(test_tensor SOURCES test_tensor.m)
target_compile_options(test_tensor PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_tensor PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME tensor_hw COMMAND test_tensor hw)
set_tests_properties(tensor_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine computational genomics and sequence alignment checks cover
# descriptor/bounds/overlap validation, 100%-exact scalar int64 Gotoh SW/NW
# parity on DNA and BLOSUM62 protein (including zero-score, all-mismatch,
# long-gap, variable-length, asymmetric, and int16-overflow boundary cases),
# 100%-exact Wagner-Fischer parity on 1..577-bp multi-word Myers global and
# semi-global edit distance, exact canonical k-mer (k=1..31) and (w, k)-
# minimizer parity with N-skipping, exact brute-force FM-Index backward-search
# parity, and 4-thread CPU TSan stress (non-hw); bio_hw covers Metal GPU and
# extreme 0.01/0.99 hetero splits on odd batch counts, single-CB encode
# chaining with 0xA5 offset guard canaries, every-slot MTLStorageModePrivate
# matrix, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_bio SOURCES test_bio.m)
target_compile_options(test_bio PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_bio PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME bio_hw COMMAND test_bio hw)
set_tests_properties(bio_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine cryptography, authenticated encryption, and post-quantum NTT
# checks cover official NIST SP 800-38A/38D AES-256-CTR/GCM KATs, RFC 8439
# ChaCha20-Poly1305 KATs, FIPS 180-4 SHA-256 and Merkle tree KATs, tampered-tag
# rejection without plaintext leakage, exact schoolbook polynomial parity for
# FIPS 203 ML-KEM Kyber and 32-bit FHE NTTs (n=256..4096), odd lengths, and
# 4-thread CPU TSan stress (non-hw); crypto_hw covers GPU/HETERO/AUTO parity,
# extreme 0.01/0.99 splits, shape-key reuse, single-CB 0xA5 offset canaries,
# every-slot MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_crypto SOURCES test_crypto.m)
target_compile_options(test_crypto PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_crypto PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME crypto_hw COMMAND test_crypto hw)
set_tests_properties(crypto_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine 3D Gaussian Splatting and differentiable tile rasterizer checks
# cover descriptor/bounds/overlap validation, pure-double EWA covariance and
# degree-0..3 spherical harmonics parity with frustum/near-plane/opacity
# culling, exact 64-bit tile-depth radix sort stability and BM_ERR_RANGE
# capacity rejection, front-to-back alpha-blending and early-T termination
# parity, analytical backward verified against both pure-double backward and
# central finite differences across rgb/opacity/mean2d/conic, and 4-thread CPU
# TSan stress (non-hw); splat_hw covers Metal GPU kernels, extreme 0.01/0.99
# odd-shape hetero splits with shape-key recalibration, single-CB composable
# _encode chaining with 0xA5 offset guard canaries, every-slot
# MTLStorageModePrivate matrix, and 4-caller shared-handle GPU/HETERO TSan.
bm_add_test(test_splat SOURCES test_splat.m)
target_compile_options(test_splat PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_splat PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME splat_hw COMMAND test_splat hw)
set_tests_properties(splat_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine 3D CFD (D3Q19 Lattice-Boltzmann, Semi-Lagrangian/MacCormack
# advection, Geometric Multigrid Poisson, and Chorin Navier-Stokes projection)
# checks cover descriptor/overlap validation, exact mass conservation, half-way
# bounce-back obstacle reflection, Poiseuille parabolic velocity profile,
# MacCormack boundedness, analytical 3D sinusoidal eigenmode convergence with
# O(1) V-cycle contraction, discrete incompressibility projection, odd grids,
# and 4-thread CPU TSan stress (non-hw); cfd_hw covers GPU/HETERO/AUTO parity,
# extreme 0.01/0.99 splits, single-CB 0xA5 offset guard canaries across all 8
# encoders, every-slot MTLStorageModePrivate matrix, and 4-caller TSan stress.
bm_add_test(test_cfd SOURCES test_cfd.m)
target_compile_options(test_cfd PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_cfd PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME cfd_hw COMMAND test_cfd hw)
set_tests_properties(cfd_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine 256-bit BN254 prime-field Montgomery arithmetic, cyclic NTT,
# G1 signed-window Pippenger MSM, and Poseidon2 Merkle checks cover Fq/Fr
# field axioms and carry boundaries, Fermat a^(r-2) vs batch inversion parity,
# exact schoolbook Fr[X]/(X^N - 1) polynomial multiplication parity, G1 curve
# equation y^2 == x^3 + 3 and r*G == O plus double-and-add MSM parity across
# zero/duplicate/infinity/cancellation cases, Poseidon2 Grain-LFSR S-box and
# Merkle heap parity, and 4-thread CPU TSan stress (non-hw); zk_hw covers Metal
# GPU kernels, extreme 0.01/0.99 hetero splits and 4-subtree Merkle guard gap,
# single-CB composable _encode chaining with 0xA5 offset guard canaries,
# every-slot MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_zk SOURCES test_zk.m)
target_compile_options(test_zk PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_zk PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME zk_hw COMMAND test_zk hw)
set_tests_properties(zk_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine histogram GBDT training and batched forest inference checks
# cover descriptor/model validation, pure-double quantile binning with NaNs,
# 256-bin histogram construction and exact sibling subtraction, L1/L2/missing
# split-gain parity and deterministic tie-breaking, order-preserving 2-way
# partitioning, L2/logistic multi-tree trainer parity and monotonic loss, flat
# and general forest inference, and 4-thread CPU TSan stress (non-hw); gbdt_hw
# covers Metal GPU and extreme 0.01/0.99 odd-shape hetero splits, shape-key
# reuse, single-CB 0xA5 offset guard canaries across all 6 encoders, every-slot
# MTLStorageModePrivate matrix, and 4-caller GPU/HETERO TSan stress.
bm_add_test(test_gbdt SOURCES test_gbdt.m)
target_compile_options(test_gbdt PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gbdt PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gbdt_hw COMMAND test_gbdt hw)
set_tests_properties(gbdt_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine Optimal Transport (Flash-Sinkhorn, Dense Sinkhorn, Barycentric
# Map, Exact 1D & Sliced Wasserstein-p, and Parallel Bertsekas Auction LSAP)
# checks cover parameter/overlap/non-finite validation, pure-double Sinkhorn
# marginal conservation and primal-dual optimality parity (balanced, unbalanced
# KL, geometric annealing, L2^2/L2/Cosine, Feydy debiased divergence), Dirac
# barycentric identity, exact 1D/multi-D/Gaussian Sliced Wasserstein-p, exact
# O(N^3) Kuhn-Munkres Hungarian parity, and 4-thread CPU TSan stress (non-hw);
# ot_hw covers Metal GPU/HETERO/AUTO parity, extreme 0.01/0.99 splits and
# shape-key recalibration, single-CB composable _encode chaining with 0xA5
# offset guard canaries, every-slot MTLStorageModePrivate matrix including n=1,
# and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_ot SOURCES test_ot.m)
target_compile_options(test_ot PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_ot PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME ot_hw COMMAND test_ot hw)
set_tests_properties(ot_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine sequence DP (log-domain CTC loss+grad, anti-diagonal Soft-DTW
# and hard DTW, linear-chain CRF/HMM forward-backward and Viterbi decoding, and
# CTC prefix beam search) checks cover descriptor/bounds/overlap validation,
# pure-double and central finite-difference gradient proofs, repeated-label,
# zero-length, impossible-length, tie-breaking, and brute-force V^T beam
# parity, plus 4-thread CPU TSan stress (non-hw); seq_hw covers all Metal GPU
# tiers, extreme 0.01/0.99 odd-batch hetero splits, single-CB 0xA5 offset guard
# canaries across all 5 encoders, every-slot MTLStorageModePrivate matrix at
# B=1/T=1/N=1, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_seq SOURCES test_seq.m)
target_compile_options(test_seq PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_seq PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME seq_hw COMMAND test_seq hw)
set_tests_properties(seq_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine 3D matrix-free tetrahedral FEM and hyperelastic solid mechanics
# checks cover parameter/overlap/degenerate/OOB validation, pure-double
# rest-pose Dm_inv and mass conservation, Stable Neo-Hookean zero-rest,
# Newton 3rd law, torque-free, rigid-rotation invariance, inverted-tet J < 0
# safety, central finite-difference gradient checks, linear-elasticity symmetry,
# 6-DOF rigid nullspace, Neo-Hookean Jacobian parity, 3x3 block-Jacobi inverse,
# PCG convergence with Dirichlet BCs, multi-step explicit Verlet momentum and
# energy conservation, and 4-thread CPU TSan stress (non-hw); fem_hw covers
# Metal GPU/AUTO/HETERO parity including N_t == 1, full-slot private-buffer
# matrix, extreme 0.01/0.99 odd-mesh hetero splits with shape-key recalibration,
# single-CB 6-encoder chaining with 0xA5 guard canaries, and 4-caller TSan.
bm_add_test(test_fem SOURCES test_fem.m)
target_compile_options(test_fem PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_fem PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME fem_hw COMMAND test_fem hw)
set_tests_properties(fem_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal Computed Tomography and Inverse Radon checks cover
# descriptor/overflow/overlap validation, pure-double parity across 2D Radon,
# analytical Shepp-Logan ellipse integrals, exact <R x, y> == <x, R^T y>
# adjoint consistency, baremetal radix-2/4 real FFT ramp filtering across all
# 6 windows, SIRT/OS-SART monotonic residual decay, 3D cone-beam FDK and
# analytical 3D sphere reconstruction, 2D/3D Chambolle-Pock TV constant
# preservation and primal-dual duality gap convergence, plus 4-thread CPU TSan
# stress (non-hw); tomo_hw covers Metal GPU single-TG (up to 8192) and global
# Stockham FFT tiers, extreme 0.01/0.99 odd-shape hetero splits and shape-key
# recalibration, single-CB composable _encode chaining with 0xA5 offset guard
# canaries, every-slot MTLStorageModePrivate matrix at 1x1 and n_angles == 1,
# and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_tomo SOURCES test_tomo.m)
target_compile_options(test_tomo PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_tomo PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME tomo_hw COMMAND test_tomo hw)
set_tests_properties(tomo_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine Bayesian inference, HMC/NUTS, SVGD, PT-MALA, and multi-chain
# convergence diagnostics checks cover descriptor/bounds/overlap validation,
# exact symplectic time-reversibility and O(dt^2) Hamiltonian energy scaling,
# pure-double HMC/NUTS/SVGD/PT-MALA/diagnostics parity, analytical MVN and
# Neal's Funnel moment recovery, zero-drift SVGD symmetry, bimodal GMM mode
# mixing, white-noise Split-R_hat/Geyer-IPS ESS, and 4-thread CPU TSan stress
# (non-hw); mcmc_hw covers all Metal GPU tiers (including 4K/8K-R2C/global FFT),
# full-slot MTLStorageModePrivate matrix at C=1/M=1/D=1/R=1/S=4, extreme
# 0.01/0.99 odd-size hetero splits with shape-key recalibration, single-CB
# 5-encoder chaining with 0xA5 guard canaries at off=4u, and 4-caller TSan.
bm_add_test(test_mcmc SOURCES test_mcmc.m)
target_compile_options(test_mcmc PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mcmc PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mcmc_hw COMMAND test_mcmc hw)
set_tests_properties(mcmc_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal 3D Yee Maxwell FDTD, Uniaxial CPML, Drude-Lorentz
# ADE dispersion, and running DFT / Poynting flux checks cover descriptor,
# overflow, and overlap validation, pure-double parity across PEC/periodic/
# CPML/Drude/Lorentz/soft+hard sources, exact 3D PEC cavity eigenmode and
# div(B) == 0 proofs, CFL stability, < -55 dB CPML absorption, analytical
# Fresnel slab reflection/transmission, Parseval and Huygens Poynting energy
# conservation, and 4-thread CPU TSan stress (non-hw); em_hw covers Metal GPU
# parity across all modes, minimal-grid and full-slot MTLStorageModePrivate
# matrices, extreme 0.01/0.99 odd-Z hetero splits with shape-key recalibration,
# single-CB 5-encoder chaining with 0xA5 guard canaries (including off=4u),
# and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_em SOURCES test_em.m)
target_compile_options(test_em PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_em PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME em_hw COMMAND test_em hw)
set_tests_properties(em_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine quantum circuit statevector simulator, fused multi-qubit gate
# block executor, multi-term Pauli Hamiltonian expectation, Born-rule Philox
# shot sampler, and exact adjoint-state differentiation checks cover parameter
# and overlap validation, Bell/GHZ/Toffoli/QFT closed-form analytical proofs,
# unitarity conservation, exact 2-shift and 4-shift Quantum Parameter-Shift
# Rule and central finite-difference gradient proofs, Ising/Heisenberg
# eigenvalues, Born chi-squared and determinism, and 4-thread CPU TSan stress
# (non-hw); qsim_hw covers Metal GPU parity across all 5 pillars, multi-chunk
# Born scan, minimal n_qubits = 1..2 and full-slot MTLStorageModePrivate
# matrix across GPU/AUTO/CPU/HETERO, extreme 0.01/0.99 hetero splits with
# shape-key recalibration, single-CB 7-encoder chaining with 0xA5 guard
# canaries at off=8u, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_qsim SOURCES test_qsim.m)
target_compile_options(test_qsim PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_qsim PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME qsim_hw COMMAND test_qsim hw)
set_tests_properties(qsim_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal quantitative finance, PDE pricing (Crank-Nicolson /
# Heston ADI), Longstaff-Schwartz American Monte Carlo, and Portfolio VaR/CVaR
# checks cover descriptor/contract/overflow/overlap/extreme-ratio validation,
# pure-double parity across all 5 pillars, put-call parity and central FD
# Greeks, extreme moneyness and IV status parity, analytical BSM/barrier
# formulas, CRR binomial American convergence, Albrecher semi-analytic Heston
# Fourier integral proof, analytical Gaussian VaR/CVaR and CVaR >= VaR
# coherence, and 4-thread CPU TSan stress (non-hw); fin_hw covers all Metal GPU
# tiers, minimal N=1/B=1 and full-slot MTLStorageModePrivate matrices, extreme
# 0.01/0.99 odd-size hetero splits with shape-key recalibration, single-CB
# 6-encoder chaining with 0xA5 guard canaries (including off=8u), and 4-caller
# shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_fin SOURCES test_fin.m)
target_compile_options(test_fin PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_fin PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME fin_hw COMMAND test_fin hw)
set_tests_properties(fin_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine articulated rigid-body dynamics (FK, geometric Jacobian, RNEA,
# CRBA, O(N) ABA), multi-step PGS Coulomb friction-cone contact LCP rollout,
# and batched finite-horizon iLQR trajectory optimization checks cover model
# and parameter validation, extreme mass/inertia/float-ratio guards, pure-
# double parity, central finite-difference Jacobian proof, exact RNEA(ABA)==tau
# and M*ABA+bias==tau identities, Signorini/Coulomb contact invariants, zero-
# gravity free-floating conservation, discrete Riccati LQR optimality, box-
# constrained nonlinear iLQR convergence, and 4-thread CPU TSan stress (non-hw);
# robotics_hw covers Metal GPU parity across all kernel tiers (including B=1
# and >32-DOF/10-sphere fallbacks), distinct non-finite vs range summary codes,
# full-slot MTLStorageModePrivate matrix at B=1 and B=33, extreme 0.01/0.99
# hetero splits with shape-key recalibration, single-CB 6-encoder chaining with
# 0xA5 guard canaries at off=4u and off=16u, and 4-caller shared-handle TSan.
bm_add_test(test_robotics SOURCES test_robotics.m)
target_compile_options(test_robotics PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_robotics PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME robotics_hw COMMAND test_robotics hw)
set_tests_properties(robotics_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine visual-inertial odometry, matrix-free Schur-complement sparse
# bundle adjustment, and SE(3) pose-graph SLAM checks cover descriptor/overlap/
# range/non-finite validation, SO(3)/SE(3) Lie-group and Taylor proofs, Forster
# IMU preintegration analytical/FD/PSD proofs, Brown-Conrady IRLS FD Jacobians,
# dense-vs-matrix-free Schur equivalence, synthetic BA recovery (<1e-3 px RMSE),
# noiseless and noisy 3D PGO anchor-invariance proofs, and 4-thread CPU TSan
# stress (non-hw); slam_hw covers Metal GPU and HETERO parity across all 4
# pillars, breakdown status codes, minimal 1-element and full-slot private
# buffer matrices, extreme 0.01/0.99 hetero splits, single-CB 4-pillar chaining
# with 0xA5 canaries at off=4u, and 4-caller shared-handle TSan stress.
bm_add_test(test_slam SOURCES test_slam.m)
target_compile_options(test_slam PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_slam PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME slam_hw COMMAND test_slam hw)
set_tests_properties(slam_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine multi-level 1D/2D/3D lifting-scheme DWT/IDWT (Haar, CDF 5/3,
# CDF 9/7, DB4), single-CB 2D wavelet denoising (MAD + Fixed/Visu/Bayes/Sure
# x Soft/Hard/Garrote), and FISTA compressive-sensing MRI reconstruction checks
# cover descriptor/range/non-finite/overflow validation, pure-double parity,
# exact perfect reconstruction, Parseval energy and vanishing-moment proofs,
# in-place and odd/prime length handling, PSNR gain and KKT optimality proofs,
# and 4-thread CPU TSan stress (non-hw); wavelet_hw covers Metal GPU and HETERO
# parity across all kernel tiers, distinct non-finite vs range summary codes,
# minimal 1-item and full-slot MTLStorageModePrivate matrices, extreme 0.01/0.99
# hetero splits, single-CB 8-API encode chaining with 0xA5 canaries at off=4u,
# and 4-caller shared-handle TSan stress.
bm_add_test(test_wavelet SOURCES test_wavelet.m)
target_compile_options(test_wavelet PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_wavelet PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME wavelet_hw COMMAND test_wavelet hw)
set_tests_properties(wavelet_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine stiff and non-stiff batched ODE, continuous adjoint Neural-ODE,
# and antithetic SDE engine checks cover descriptor and overflow validation,
# extreme float-ratio guards, in-place parity, pure-double parity across all
# 4 pillars, exact analytical harmonic/Kepler/diagonal/dense stiff-chain/GBM/OU
# solutions, central finite-difference Neural-ODE gradients, exact Milstein
# O(dt) vs Euler-Maruyama O(sqrt(dt)) strong convergence order, NEON +Inf pivot
# guard, explicit-vs-implicit stability, and 4-thread CPU TSan stress (non-hw);
# ode_hw covers all Metal GPU kernel tiers, distinct non-finite vs range summary
# codes, df_from_u32 counts past 2^24, full-slot MTLStorageModePrivate matrix at
# B=1 and B=33, extreme 0.01/0.99 hetero splits with shape-key recalibration,
# single-CB 4-pillar chaining with 0xA5 guard canaries at off=4u, and 4-caller
# shared-handle GPU/HETERO/_encode TSan concurrency stress.
bm_add_test(test_ode SOURCES test_ode.m)
target_compile_options(test_ode PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_ode PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME ode_hw COMMAND test_ode hw)
set_tests_properties(ode_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine phased-array radar and sonar engine checks cover descriptor and
# extreme float-ratio validation, pure-double parity across all 6 operations
# (LFM pulse compression, Range-Doppler, 2D CA/OS/GO/SO CFAR, 3D DAS, frequency
# beamforming, MVDR/MUSIC DoA), synthetic target localization and coherent SNR
# gain, analytical Rayleigh false-alarm rate, 3D scatterer focus and array gain,
# MVDR distortionless constraint and >40 dB jammer nulling, MUSIC super-
# resolution separation inside the Rayleigh beamwidth, and 4-thread CPU TSan
# stress (non-hw); rf_hw covers all Metal GPU kernel tiers, distinct non-finite
# vs range summary codes, full-slot MTLStorageModePrivate matrix including 1-
# item shapes, extreme 0.01/0.99 hetero splits with 66-call periodic
# recalibration, single-CB 6-operation encode chaining with 0xA5 guard canaries
# at off=4u, and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_rf SOURCES test_rf.m)
target_compile_options(test_rf PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_rf PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME rf_hw COMMAND test_rf hw)
set_tests_properties(rf_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine Gaussian Process Regression, stationary RBF/Matern/RQ kernel
# matrices, zero-materialization kernel-vector products, exact Cholesky LML
# and analytic hyperparameter gradients, inducing-point VFE/FITC SGPR, single-
# CB indirect-dispatch pivoted-Cholesky PCG, and Bayesian optimization
# acquisition checks cover descriptor/range/non-finite/overlap validation,
# pure-double parity, bit-exact symmetry and Mercer SPD proofs, exact central
# finite-difference LML gradients, exact Z==X SGPR equivalence, noiseless
# interpolation and variance bounds, Krylov breakdown detection, deep-tail
# LogEI stability at z=-25, q=1 qEI convergence, and 4-thread CPU TSan stress
# (non-hw); gp_hw covers Metal GPU and HETERO parity across all 8 APIs,
# distinct non-finite vs range summary codes, minimal 1-item and full-slot
# MTLStorageModePrivate matrices, extreme 0.01/0.99 hetero splits, single-CB
# 8-API encode chaining with 0xA5 guard canaries at off=4u, and 4-caller
# shared-handle TSan stress.
bm_add_test(test_gp SOURCES test_gp.m)
target_compile_options(test_gp PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gp PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gp_hw COMMAND test_gp hw)
set_tests_properties(gp_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine discrete differential geometry and 3D triangle surface mesh
# processing checks cover CSR/ring topology and parameter validation, pure-
# double parity across all 6 operations (cotangent Laplacian, curvature,
# Laplacian SpMV, Taubin and implicit smoothing, Crane Geodesics-in-Heat,
# Sorkine-Alexa ARAP), exact analytical sphere curvatures and Gauss-Bonnet on
# genus-0 sphere and genus-1 torus, symmetric zero-row-sum Laplacian, exact
# spherical great-circle and planar Euclidean geodesic distance, ARAP SO(3)
# orthogonality/det=+1, rigid-motion invariance E==0, monotonic energy decrease,
# non-manifold/obtuse/minimal V=3 F=1 handling, and 4-thread CPU TSan stress
# (non-hw); mesh_hw covers Metal GPU and HETERO parity, distinct non-finite vs
# range summary codes, minimal and full-slot MTLStorageModePrivate matrices,
# extreme 0.01/0.99 hetero splits with 66-call periodic recalibration, single-CB
# 6-op encode chaining with 0xA5 guard canaries at off4=4u, and 4-caller
# shared-handle GPU/HETERO/_encode TSan concurrency stress.
bm_add_test(test_mesh SOURCES test_mesh.m)
target_compile_options(test_mesh PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mesh PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mesh_hw COMMAND test_mesh hw)
set_tests_properties(mesh_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine graph neural network checks cover parameter and CSR validation,
# overlap and private-buffer guards, non-finite vs range input codes and
# overflow detection, pure-double parity for SpMM (SUM/MEAN/GCN_SYM/MAX,
# weighted), scatter-reduce with exact arg indices, GraphSAGE, GATv2 forward
# and backward, edge softmax, SDDMM, and the multi-layer pipeline on
# Erdos-Renyi, hub, bipartite, molecular, isolated and N=1 graphs, central
# finite-difference GATv2 gradients, exact permutation equivariance, thread
# count determinism, and 4-thread CPU TSan stress (non-hw); gnn_hw covers every
# Metal kernel tier including hub segmentation, summary codes, the
# MTLStorageModePrivate matrix at N=1/E=1, extreme 0.01/0.99 hetero splits with
# 66-call adaptive recalibration, single-CB chaining of all eight encoders
# with 0xA5 guard canaries, and 4-caller shared-engine TSan stress.
bm_add_test(test_gnn SOURCES test_gnn.m)
target_compile_options(test_gnn PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gnn PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gnn_hw COMMAND test_gnn hw)
set_tests_properties(gnn_hw PROPERTIES LABELS hw TIMEOUT 600)

# Whole-machine baremetal computer vision geometry, pyramidal Lucas-Kanade
# sparse feature tracking, coarse-to-fine dense TV-L1 optical flow, Census +
# 4/8-path Semi-Global Stereo Matching, and Philox-4x32-10 Homography &
# Fundamental Matrix RANSAC + exact LM checks cover descriptor/range/non-finite
# /overlap validation, pure-double parity across all 4 pillars, exact subpixel
# translation and 6-DOF affine LK recovery, OOB and flat-patch rejection, exact
# TV-L1 zero-flow fixed point and rigid/rotational/sheared EPE accuracy, exact
# 8-path SGM integer parity and slanted-plane/stepped-depth accuracy, exact
# projective Homography and rank-2 Fundamental recovery under 50% outliers, and
# 4-thread CPU TSan stress (non-hw); vision_hw covers all Metal GPU kernel
# tiers, minimal and full-slot MTLStorageModePrivate matrices, extreme
# 0.01/0.99 hetero splits with 66-call adaptive recalibration, single-CB 5-op
# encode chaining with 0xA5 guard canaries at off=4u, distinct summary error
# codes, and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_vision SOURCES test_vision.m)
target_compile_options(test_vision PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_vision PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME vision_hw COMMAND test_vision hw)
set_tests_properties(vision_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal wireless baseband and channel coding checks cover
# parameter/bounds/graph validation, pure-double parity across all 5 pillars
# (5G NR OFDM RX, Gray QAM Log-MAP/Max-Log-MAP, MIMO MMSE/QR-SIC, QC-LDPC
# Min-Sum BP, Polar SC/SCL with CRC-11/24C), OFDM Parseval and noiseless EVM,
# brute-force 2^M QAM 2D parity, MIMO normal-equations and noiseless Hx -> x,
# QC-LDPC zero-syndrome convergence and corruption detection, Polar u*G_N
# loopback and CRC-aided list rescue, and 4-thread CPU TSan stress (non-hw);
# comm_hw covers all Metal GPU kernel tiers, distinct non-finite vs range
# summary codes, minimal 1-item and full-slot MTLStorageModePrivate matrices,
# extreme 0.01/0.99 hetero splits with 66-call periodic recalibration, single-CB
# 5-pillar encode chaining with 0xA5 guard canaries at off4=4u, and 4-caller
# shared-handle GPU/HETERO/_encode TSan concurrency stress.
bm_add_test(test_comm SOURCES test_comm.m)
target_compile_options(test_comm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_comm PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME comm_hw COMMAND test_comm hw)
set_tests_properties(comm_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal pseudospectral PDE & Chebyshev/Fourier fluid/wave
# solver checks cover descriptor/range/non-finite/overlap validation, pure-
# double parity across all 4 pillars (Chebyshev-Gauss-Lobatto DCT-I spectral
# differentiation, 2D periodic & Chebyshev-Fourier Helmholtz/Poisson, 2D
# Navier-Stokes vorticity-streamfunction IFRK4 + 2/3 Orszag dealiasing, 2D
# Strang split-step NLS/Gross-Pitaevskii, and 1D Kuramoto-Sivashinsky ETDRK4),
# exact polynomial differentiation, exponential convergence on smooth analytic
# and Runge functions, exact Dirichlet eigenfunctions, exact Taylor-Green
# vortex decay and divergence-free monotonic dissipation, exact NLS L2 mass
# conservation and bright soliton propagation, exact KS linear growth-rate
# spectrum and mass conservation, and 4-thread CPU TSan stress (non-hw);
# spectral_hw covers all Metal GPU kernel tiers up to M=4096, minimal and
# full-slot MTLStorageModePrivate matrices, extreme 0.01/0.99 hetero splits
# with 66-call adaptive recalibration (including CPU-fallback probe), single-CB
# 5-op encode chaining with 0xA5 guard canaries at off4=4u, non-finite summary
# codes, and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_spectral SOURCES test_spectral.m)
target_compile_options(test_spectral PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_spectral PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME spectral_hw COMMAND test_spectral hw)
set_tests_properties(spectral_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal Smoothed Particle Hydrodynamics (WCSPH and DFSPH)
# fluid engine checks cover Morton 3D and parameter/range/overlap validation,
# kernel partition-of-unity and derivative checks, 100% exact neighbor recall
# and precision against pure-double O(N^2), exact pairwise Newton 3rd-law
# momentum conservation and viscous dissipation, hydrostatic pressure profiles,
# multi-substep WCSPH and monotonic DFSPH incompressibility convergence,
# Shepard constant-field and XSPH momentum conservation, and 4-thread CPU TSan
# stress (non-hw); sph_hw covers Metal GPU and HETERO parity across N=1/odd/4097
# and all kernels/query modes, distinct non-finite vs range summary codes,
# minimal N=1 and full-slot MTLStorageModePrivate matrices, extreme 0.01/0.99
# hetero splits with 66-call adaptive recalibration and CPU-fallback recovery,
# single-CB 6-op encode chaining with 0xA5 guard canaries at off4=4u, and
# 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_sph SOURCES test_sph.m)
target_compile_options(test_sph PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_sph PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME sph_hw COMMAND test_sph hw)
set_tests_properties(sph_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_mpm checks the MLS-MPM engine against pure-double references: the 3x3
# polar SVD (rotations with det +1, ordering, reconstruction), the four
# constitutive models with rotation invariance and the snow clamp and
# Drucker-Prager cone after return mapping, P2G with exact mass, momentum and
# APIC angular momentum, the grid update with walls and colliders, G2P with
# exact linear-field reproduction, full steps per model, ballistic free fall,
# elastic oscillation, argument guards, and 4-thread CPU TSan stress (non-hw);
# mpm_hw covers every Metal kernel, summary codes, the MTLStorageModePrivate
# matrix at N=1, extreme 0.01/0.99 hetero splits with 130-call adaptive
# recalibration, single-CB chaining of all five encoders with 0xA5 guard
# canaries at 4-byte offsets, and 4-caller shared-engine TSan stress.
bm_add_test(test_mpm SOURCES test_mpm.m)
target_compile_options(test_mpm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mpm PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mpm_hw COMMAND test_mpm hw)
set_tests_properties(mpm_hw PROPERTIES LABELS hw TIMEOUT 600)

# Whole-machine satellite astrodynamics checks cover descriptor/range/
# non-finite/overlap validation, universal-variable Kepler against classical
# elliptic/hyperbolic anomaly propagation in double (energy, angular momentum,
# eccentricity vector, time reversal, Lagrange identity, the analytic state
# transition matrix against central differences with determinant one),
# J2/J3/J4, c22/s22 and drag propagation against a double integrator of the
# same scheme (Jacobi energy and h_z conservation, J2 secular node and perigee
# rates), Izzo Lambert solutions checked by propagation for zero and multiple
# revolutions on both branches, retrograde transfers, the exact Hohmann burn
# and infeasible times of flight, conjunction screening against brute force
# over every pair and interval (recall, precision, ordering, overflow), a
# crossing-orbit closest approach and collision probability against Chan's
# series, noiseless batch orbit determination with monotonic cost and
# covariance against a finite-difference Jacobian, and 4-thread CPU TSan stress
# (non-hw); astro_hw covers GPU parity for all five operations, minimal and
# full-slot MTLStorageModePrivate matrices, extreme 0.01/0.99 hetero splits
# with 66-call adaptive recalibration, single-CB 5-op encode chaining with 0xA5
# guard canaries at off4=4u, non-finite and range summary codes, and 4-caller
# shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_astro SOURCES test_astro.m)
target_compile_options(test_astro PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_astro PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME astro_hw COMMAND test_astro hw)
set_tests_properties(astro_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine baremetal quantum chemistry checks cover Boys function (< 2 ULP
# across T in [0, inf)), descriptor/range/non-finite/overlap validation with
# NONFINITE > RANGE priority, pure-double parity across contracted s/p/d
# 1-electron S/T/V integrals (symmetry, SPD, diagonal ones), 4-center ERI
# (8-fold symmetry, closed-form (ss|ss), self-repulsion positivity), direct J/K
# Fock parity vs dense O(N^4), exact STO-3G RHF-SCF+DIIS energies for H2, HeH+,
# H2O, and H2O+d (idempotency PSP=2P, Tr(PS)=Ne, commutator ||FPS-SPF||),
# Becke-grid LDA/PBE DFT XC density normalization and central-FD dE_xc/dP ==
# V^xc parity, and 4-thread CPU TSan stress (non-hw); chem_hw covers Metal GPU
# and HETERO parity across all 5 pillars, distinct non-finite vs range summary
# codes, full MTLStorageModePrivate matrix, single-CB 5-pillar _encode chaining
# with off4=4u and 0xA5 guard canaries, extreme 0.01/0.99 hetero splits with
# 66-call adaptive recalibration, and 4-caller shared-handle TSan stress.
bm_add_test(test_chem SOURCES test_chem.m)
target_compile_options(test_chem PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_chem PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME chem_hw COMMAND test_chem hw)
set_tests_properties(chem_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine computational seismology checks cover descriptor/range/
# subnormal-inverse/non-finite/overlap validation, pure-double parity across
# all five engines (8th-order 3D acoustic FDTD with CFS-CPML, 4th-order 3D
# Virieux staggered-grid elastic velocity-stress FDTD, boundary-reconstructed
# Reverse-Time Migration and FWI adjoint imaging, 3D upwind Godunov Eikonal,
# and 3D Kirchhoff Pre-Stack Depth Migration), analytical 3D homogeneous Green's
# function 1/(4*pi*r) decay and arrival time, >50 dB CPML absorption, exact P/S
# elastic wave separation and mu == 0 acoustic limit, exact discrete RTM adjoint
# dot-product identity and 2-layer reflector-depth recovery, homogeneous and
# linear-v(z) arccosh Eikonal travel times, 3D point-diffractor Kirchhoff
# focusing, and 4-thread CPU TSan stress (non-hw); geo_hw covers Metal GPU
# parity across all five engines, overflow-proof scaled summary reductions,
# strict MTLStorageModePrivate matrices at 1x1x1, extreme 0.01/0.99 hetero
# splits with 66-call adaptive recalibration, single-CB 5-op encode chaining
# with 0xA5 guard canaries at off4=4u, and 4-caller shared-handle TSan stress.
bm_add_test(test_geo SOURCES test_geo.m)
target_compile_options(test_geo PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_geo PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME geo_hw COMMAND test_geo hw)
set_tests_properties(geo_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_plasma checks the particle-in-cell engine against pure-double
# references: CIC/TSC Yee gathers with partition of unity and exact constant
# and linear field reproduction, Boris and Vay pushes (classical and
# relativistic, fused and pre-gathered) with |u| held under pure B over 1000
# steps, the Larmor radius, the cyclotron frequency and the relativistic E x B
# drift, CIC/TSC charge and Esirkepov current deposits with exact total charge
# and discrete continuity, electromagnetic steps holding Gauss's law and
# div B = 0, Langmuir oscillations in 1D and 3D, electrostatic steps with
# neutrality, cold-plasma oscillation and a bounded two-stream instability,
# Takizuka-Abe collisions with per-cell momentum and energy conservation and
# bi-Maxwellian relaxation, argument guards, and 4-thread CPU TSan stress
# (non-hw); plasma_hw covers every Metal kernel, summary codes, the
# MTLStorageModePrivate matrix, extreme hetero splits with 66-call adaptive
# recalibration, single-CB chaining of every encoder with 0xA5 guard canaries
# at 4-byte offsets, and 4-caller shared-engine TSan stress.
bm_add_test(test_plasma SOURCES test_plasma.m)
target_compile_options(test_plasma PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_plasma PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME plasma_hw COMMAND test_plasma hw)
set_tests_properties(plasma_hw PROPERTIES LABELS hw TIMEOUT 600)

# Whole-machine sparse linear, quadratic, and second-order cone optimization
# checks cover descriptor/range/non-finite/overlap validation with
# NONFINITE > RANGE priority, CSR transpose, pure-double parity across Ruiz
# plus Pock-Chambolle equilibration, restarted adaptive PDLP with Farkas
# infeasibility certificates, matrix-free ADMM-QP with Jacobi-PCG, product-cone
# projections (ZERO, NONNEG, BOX, SOC, RSOC, FREE) with Moreau decomposition
# and non-expansiveness, sparse SOCP strong duality, and 4-thread CPU TSan
# stress (non-hw); lp_hw covers Metal GPU and HETERO parity across all five
# pillars, strict MTLStorageModePrivate matrices at 1x1, single-CB 5-op encode
# chaining with off4=4u and 0xA5 guard canaries, extreme 0.01/0.99 hetero
# splits with 68-call adaptive recalibration, and 4-caller shared-handle stress.
bm_add_test(test_lp SOURCES test_lp.m)
target_compile_options(test_lp PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_lp PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME lp_hw COMMAND test_lp hw)
set_tests_properties(lp_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_transport checks the transport engine against pure-double references:
# DDA optical depth, Beer-Lambert attenuation in homogeneous and layered
# media and unbiased Woodcock and ratio tracking; photon transport on the
# engines' Philox streams with Henyey-Greenstein moments, the point-source
# escape probability, the exact point-detector estimate, slab transmission
# and the beam flux; exact one- and two-group k-infinity, the first
# generation on the same streams, bare-cube buckling and resampled sites;
# S_N sweeps, diamond-difference manufactured solutions, discrete balance
# and octant symmetry; flux-limited diffusion against a dense solve, energy
# conservation, exact Gaussian variance growth and the |F| <= c E bound;
# error precedence; and 4-thread CPU TSan stress (non-hw). transport_hw
# covers every Metal kernel, statuses and summary codes, the
# MTLStorageModePrivate matrix, extreme hetero splits with 66-call adaptive
# recalibration, single-CB chaining of every encoder with 0xA5 guard
# canaries at 4-byte offsets, the synchronous diffusion iteration budget
# with its full rerun and the max_iters cap, and 4-caller shared-engine TSan
# stress.
bm_add_test(test_transport SOURCES test_transport.m)
target_compile_options(test_transport PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_transport PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME transport_hw COMMAND test_transport hw)
set_tests_properties(transport_hw PROPERTIES LABELS hw TIMEOUT 600)

# Whole-machine 3D compressible Euler and ideal MHD finite-volume checks cover
# HLLC / HLLD Riemann fluxes against an independent double reference
# (consistency, mirror symmetry, Rankine-Hugoniot shocks and contacts, HLLD
# contact / tangential discontinuities, HLLD -> HLLC at B = 0), WENO5-Z and
# MUSCL reconstruction (double reference, constants, ramps, overshoot, fifth
# order), SSPRK3 Euler and constrained-transport MHD steppers (double
# reference, conservation, Sod along x / y / z against the exact solution,
# acoustic and Alfven phase speeds, Sedov positivity, Orszag-Tang and
# magnetized-blast divergence, Brio-Wu), NONFINITE > RANGE priority, in-place
# stepping and 4-thread CPU stress (non-hw); mhd_hw repeats the physics on the
# GPU and HETERO paths and covers the private-buffer matrix, single-CB encode
# chaining with off4 = 4u and 0xA5 canaries, fixed and 66-call adaptive
# HETERO splits, and 4-caller shared-handle stress.
bm_add_test(test_mhd SOURCES test_mhd.m)
target_compile_options(test_mhd PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mhd PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mhd_hw COMMAND test_mhd hw)
set_tests_properties(mhd_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine Synthetic Aperture Radar (SAR) and InSAR checks cover parameter
# validation, LFM matched-filter and dechirp double parity with 0-bin peak
# localization, PSLR (-13.26 dB rect, <= -35 dB Hamming/Taylor), and Parseval
# energy preservation; 3D arbitrary-trajectory TDBP X-band double parity, <0.05
# pixel IPR localization, coherent gain Na, and linear superposition; Omega-K
# unitary RFM energy conservation and near/mid/far TDBP cross-validation; PGA
# synthetic quad+cubic+sin phase-error recovery (<0.05 rad) with peak restore
# and entropy drop; InSAR coherence bounds and >6*pi topographic 2D DCT-WLS
# phase unwrapping (<1e-4 rad RMSE); and 4-thread CPU TSan stress (non-hw);
# sar_hw covers Metal GPU and HETERO parity across all five engines, overflow-
# proof 1e20f summaries, strict MTLStorageModePrivate matrices, single-CB 5-op
# encode chaining with off4=4u and 0xA5 guard canaries, extreme 0.01/0.99
# hetero splits with 66-call recalibration, and 4-caller shared-handle stress.
bm_add_test(test_sar SOURCES test_sar.m)
target_compile_options(test_sar PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_sar PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME sar_hw COMMAND test_sar hw)
set_tests_properties(sar_hw PROPERTIES LABELS hw TIMEOUT 300)
# Whole-machine computational diffractive optics, phase retrieval, ptychography,
# aspheric ray-tracing, and Zernike wavefront checks cover pure-double reference
# parity, analytical Gaussian beam propagation (w(z), R(z), Gouy phase, Parseval
# conservation, forward/backward invertibility), monotonic Gerchberg-Saxton error
# reduction and HIO/Wirtinger/Fresnel phase recovery, ePIE object-probe recovery,
# parabolic mirror zero-aberration focus, Gullstrand thick-lens BFL, vector Snell
# invariant, all 66 Noll Zernike modes against factorials, Airy disk and Marechal
# Strehl, NONFINITE > RANGE priority, and 4-thread CPU stress (non-hw); optics_hw
# verifies Metal GPU, AUTO, CPU, and HETERO parity across all five pillars
# (including the 1024x1024 transpose tier), NONFINITE > RANGE with poisoned
# outputs, the strict MTLStorageModePrivate matrix at 1-item shapes, single-CB
# multi-op encode chaining with off4 = 4u and 0xA5 guard canaries, extreme 0.01 /
# 0.99 HETERO splits with 66-call adaptive recalibration, and 4-caller shared-
# handle TSan concurrency stress.
bm_add_test(test_optics SOURCES test_optics.m)
target_compile_options(test_optics PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_optics PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME optics_hw COMMAND test_optics hw)
set_tests_properties(optics_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_dg checks the DG-SEM engine against double references: GLL
# quadrature, differentiation and the Legendre transform; affine metric
# terms and free-stream preservation on warped meshes; the volume operator
# against a double evaluation and exact on polynomials; SIPG symmetry,
# positivity, a dense Cholesky solve and p-convergence on a manufactured
# solution; acoustic energy conservation and dissipation and plane-wave
# convergence; Euler conservation for both split forms and surface fluxes,
# density-wave convergence and a positive Sod tube under artificial
# viscosity; filter mode scaling, Parseval and the smoothness indicator;
# error precedence; and 4-caller CPU TSan stress (non-hw). dg_hw covers
# every Metal kernel at every order against the CPU, statuses and summary
# codes across CPU, GPU and HETERO, the MTLStorageModePrivate matrix,
# extreme hetero splits with 66-call adaptive recalibration, single-CB
# chaining of every encoder with 0xA5 guard canaries at 4-byte offsets, and
# 4-caller shared-engine TSan stress.
bm_add_test(test_dg SOURCES test_dg.m)
target_compile_options(test_dg PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_dg PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME dg_hw COMMAND test_dg hw)
set_tests_properties(dg_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_bem checks the BEM engine against a pure-double reference of the same
# panel rule, Green and solid-angle identities, capacitance, Mie series, and
# Coulomb decay; bem_hw adds GPU and HETERO parity, private-buffer rules,
# single-CB encoders at off4 with 0xA5 guards, status priority, extreme and
# adaptive splits, and 4 concurrent callers on one handle.
bm_add_test(test_bem SOURCES test_bem.m)
target_compile_options(test_bem PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_bem PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME bem_hw COMMAND test_bem hw)
set_tests_properties(bem_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine Atmospheric & Ocean Geophysical Fluid Dynamics checks cover
# Gauss-Legendre quadrature, Gaspari-Cohn localization, exact SHT orthogonality,
# Parseval energy, Laplacian eigenvalues, and zero-underflow L=1023 transforms,
# Williamson Case 2 steady geostrophic flow and Rossby-Haurwitz wavenumber-4
# westward phase propagation with mass/energy conservation, Williamson Case 1
# CFL=3.5 semi-Lagrangian cosine-bell rotation with quasi-monotone positivity,
# exact C-grid geostrophic balance and baroclinic tracer conservation, exact
# Kalman posterior mean and covariance equivalence in LETKF, NONFINITE > RANGE
# priority, and 4-thread CPU stress (non-hw); gfd_hw verifies Metal GPU, AUTO,
# CPU, and HETERO parity across all five pillars, overflow-proof 1e20f summaries,
# normal-range 1e-35f parity, strict MTLStorageModePrivate matrices at minimal
# shapes, single-CB 6-op encode chaining with off4=4u and 0xA5 guard canaries,
# extreme 0.01/0.99 HETERO splits with 66-call recalibration, and 4-caller
# shared-handle TSan stress.
bm_add_test(test_gfd SOURCES test_gfd.m)
target_compile_options(test_gfd PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gfd PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gfd_hw COMMAND test_gfd hw)
set_tests_properties(gfd_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_circuit checks the analog SPICE circuit engine against pure-double
# references and analytical circuit theorems (central-FD device Jacobians, C1
# continuity, passive reciprocity, KCL/diode-bridge/CMOS/diff-pair DC
# equilibria, RC/RLC damped waveforms, TR-BDF2 O(h^2) convergence, charge/flux
# conservation, RLC resonance, 4th-order Butterworth ladder, Tellegen complex
# power, PDN KCL/maximum principle/global power balance, NONFINITE > RANGE, and
# 4-thread CPU TSan); circuit_hw verifies Metal GPU and HETERO parity across
# all MNA tiers, full-range summaries, strict MTLStorageModePrivate rules,
# single-CB 5-op encode at off4=4u with 0xA5 canaries, extreme hetero splits
# with 66-call recalibration, and 4-caller shared-handle TSan stress.
bm_add_test(test_circuit SOURCES test_circuit.m)
target_compile_options(test_circuit PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_circuit PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME circuit_hw COMMAND test_circuit hw)
set_tests_properties(circuit_hw PROPERTIES LABELS hw TIMEOUT 300)

# Whole-machine statistical mechanics and lattice gauge theory checks cover
# Philox-4x32-10 known answers, descriptor validation, exact 4x4 Ising and q=3
# Potts enumeration (energy, |m|, m^2, heat capacity), Onsager energy below and
# above T_c with the Yang magnetization, T->0 and T->inf limits, bitwise
# thread-count invariance and chain continuation, Fisher O(3) and Bessel O(2)
# energies, microcanonical overrelaxation, SU(2) and SU(3) strong-coupling
# plaquettes, unitarity, gauge invariance of plaquettes, Wilson loops and
# stout-smeared plaquettes, double-precision observable references, NONFINITE >
# RANGE priority, and 4-thread CPU stress (non-hw); lattice_hw verifies Metal
# GPU, CPU, AUTO, and HETERO parity across all five operations (discrete spins
# bitwise), fixed 0.01/0.5/0.99 HETERO splits, device-side unitarity,
# overrelaxation and gauge invariance, overflow-proof 1e38 and normal-range
# 1e-35 summaries, strict MTLStorageModePrivate matrices at minimal shapes,
# single-CB 5-op encode chaining with off4=4u and 0xA5 guard canaries, 66-call
# recalibration, whole-job placement of replica sets with no
# cache-line-disjoint split, and 4-caller shared-handle TSan stress.
bm_add_test(test_lattice SOURCES test_lattice.m)
target_compile_options(test_lattice PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_lattice PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME lattice_hw COMMAND test_lattice hw)
set_tests_properties(lattice_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_voronoi checks the Voronoi engine against a double-precision
# polyhedron clipper: volumes, centroids, areas, moments and face areas of
# Voronoi and power cells, bounded and periodic; exact SC, BCC and FCC cells
# with their counts; partition, Euler, reciprocity and info totals; coincident
# sites, empty power cells and cells at the plane capacity; shift invariance
# and the volume Hessian against finite differences; Lloyd steps and energy
# descent; Newton SDOT against a dense double solve; the distance transform
# bit for bit against brute force, anisotropic, empty, full and tied; the
# parameter, argument and NONFINITE-over-RANGE checks; multi-threaded runs at
# the largest sizes bit-identical to one thread; and 4-caller CPU TSan stress
# (non-hw). voronoi_hw covers every Metal path against the CPU in GPU,
# HETERO and AUTO modes, statuses and summary codes on every path, the
# MTLStorageModePrivate matrix, fixed 0.01/0.99 shares with 66-call adaptive
# recalibration and solo side probes, single-CB chaining of every encoder
# with 0xA5 canaries at 4-byte offsets, and 4-caller shared-engine TSan
# stress.
bm_add_test(test_voronoi SOURCES test_voronoi.m)
target_compile_options(test_voronoi PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_voronoi PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME voronoi_hw COMMAND test_voronoi hw)
set_tests_properties(voronoi_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_tns checks the tensor network engine (MPS/MPO contraction, canonicalize
# and TT-SVD, MPO-MPS zip-up, real/imaginary-time TEBD, two-site DMRG H_eff
# matvec, and variational DMRG sweeps) against exact full-Hilbert-space d^L
# dense pure-double references, isometry and Oseledets Frobenius bounds, Bell
# and GHZ entanglement entropy, unitary norm/energy conservation, exact ED
# ground states (Heisenberg AFM and critical TFIM), Bethe-ansatz bulk energy,
# NONFINITE > RANGE priority, extreme [1e-35, 1e35] summaries, and 4-thread
# CPU TSan stress (non-hw); tns_hw verifies Metal GPU, AUTO, CPU, and HETERO
# parity across all six operations, the strict MTLStorageModePrivate matrix at
# B=1, pure-GPU info finiteness parity, single-CB 6-op composable _encode
# chaining at off4=4u with 0xA5 guard canaries, extreme 0.01/0.99 and odd
# 128B-disjoint HETERO splits with 66-call adaptive recalibration, and
# 4-caller shared-handle TSan stress.
bm_add_test(test_tns SOURCES test_tns.m)
target_compile_options(test_tns PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_tns PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME tns_hw COMMAND test_tns hw)
set_tests_properties(tns_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_bigint verifies the arbitrary-precision unsigned integer algebra engine:
# 3-prime CRT NTT multiplication and squaring (both local and four-step paths,
# carry-chain stress, algebraic identities), Newton-Raphson Euclidean division
# and remainder, division-free Newton integer square root, 512/1024/2048/4096b
# batched Montgomery modular exponentiation, 128..1024b binary-matrix GCD and
# odd/even modular inverse, 64..1024b trial-division/Miller-Rabin/Baillie-PSW
# primality screening (pi(10^6) = 78498, Carmichael numbers, Mersenne primes),
# argument/range/overlap validation, and 4-thread CPU TSan stress (non-hw).
# bigint_hw verifies bit-exact CPU/GPU/HETERO/AUTO parity across all six ops,
# strict MTLStorageModePrivate matrices at minimal shapes, extreme 0.01/0.5/0.99
# HETERO splits and 66-call adaptive recalibration, single-CB chaining of all
# six _encode APIs at off4=4u with 0xA5 guard canaries, and 4-caller
# shared-handle TSan stress.
bm_add_test(test_bigint SOURCES test_bigint.m)
target_compile_options(test_bigint PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_bigint PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME bigint_hw COMMAND test_bigint hw)
set_tests_properties(bigint_hw PROPERTIES LABELS hw TIMEOUT 600)

# Erasure and error-correction checks compare against arithmetic built from
# first principles: shift-and-add GF(2^8) and GF(2^16) products, Cauchy
# parity, every k-row subset of [I; C] invertible, exhaustive erasure patterns,
# encoder linearity, the Cantor-basis recurrence, the additive FFT against
# direct novel-basis evaluation, FFT-code parity against Lagrange
# interpolation and codeword membership, recovery of 4096 + 1024 and
# 61440 + 4096 shard stripes, RS(255,223) and RS(255,239) errors-and-erasures
# decoding at the 2e + f = n - k boundary with uncorrectable and
# too-many-erasure detection, RLNC ranks against an independent elimination
# for every k from 1 to 64 including permuted, duplicate, zero-row and
# zero-column systems, status priority, and 4-thread CPU stress (non-hw);
# coding_hw verifies Metal GPU, CPU, AUTO, and HETERO bit-exact
# parity across all six operations, fixed 0.01/0.5/0.99 HETERO splits on
# 128-byte granules, strict MTLStorageModePrivate matrices, single-CB 6-op
# encode chaining with off4=4u and 0xA5 guard canaries, 12 command buffers in
# flight on the encode pool, 66-call recalibration, whole-job placement of
# stripes with no cache-line-disjoint split, and 4-caller shared-handle TSan
# stress.
bm_add_test(test_coding SOURCES test_coding.m)
target_compile_options(test_coding PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_coding PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME coding_hw COMMAND test_coding hw)
set_tests_properties(coding_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_dss checks the direct sparse solvers: argument and pattern validation,
# orderings against a dense symbolic elimination (exact L pattern, column
# counts, supernode tree), Cholesky, Bunch-Kaufman LDL^T and threshold LU
# against dense LU determinants and the closed-form Helmholtz spectrum and
# KKT inertia, backward errors with and without compensated refinement,
# triangular solves composing to the full solve, multi-column solves that
# match their one-column solves (the forward sweep bit for bit) at any thread
# count, float-extreme scaling,
# NONFINITE > RANGE priority, singular LDL^T inertia and 4-thread CPU TSan
# stress (non-hw); dss_hw verifies Metal GPU, AUTO, CPU and HETERO parity of
# factors, pivots, determinants, inertia, solves and every triangular solve,
# the strict MTLStorageModePrivate matrix, status priority on every path and
# encoder, single-CB factor/solve/trsv chaining at off4=4u inside 0xA5 guard
# canaries, extreme 0.01/0.99 batch, subtree and right-hand-side splits with
# 66-call recalibration, and 4-caller shared-handle TSan stress.
bm_add_test(test_dss SOURCES test_dss.m)
target_compile_options(test_dss PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_dss PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME dss_hw COMMAND test_dss hw)
set_tests_properties(dss_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_hom verifies the RNS-CKKS/BFV/BGV homomorphic encryption engine: exact
# 64-bit Harvey negacyclic NTT/INTT against independent 128-bit schoolbook
# convolution (N = 64..65536), exact 128-bit HPS FastBConv (unreduced, exact
# [0, Q), centered (-Q/2, Q/2] with Garner boundary tie-breaking) against
# arbitrary-precision CRT, exact CKKS rescaling, genuine RLWE secret-key
# encrypt/mul_relin/rotate/conjugation/decrypt, canonical embedding against
# naive pure-double DFT (< 1e-11), encrypted Paterson-Stockmeyer Chebyshev
# evaluation (degrees 0..31), hoisted Halevi-Shoup BSGS encrypted matvec,
# argument/range/NONFINITE>RANGE validation, and 4-thread CPU TSan stress
# (non-hw). hom_hw verifies bit-exact CPU/GPU/HETERO/AUTO parity across all
# nine operations (1-pass & 2-pass NTT and 72-bit triple-float CKKS GPU FFT),
# strict MTLStorageModePrivate matrices across all four modes, extreme
# 0.01/0.5/0.99 HETERO splits and 66-call adaptive recalibration, single-CB
# chaining of all nine _encode APIs at off4=4u with 0xA5 guard canaries, and
# 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_hom SOURCES test_hom.m)
target_compile_options(test_hom PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_hom PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME hom_hw COMMAND test_hom hw)
set_tests_properties(hom_hw PROPERTIES LABELS hw TIMEOUT 600)

# Physically-based Monte Carlo rendering checks cover Philox-4x32-10, GGX
# directional albedo tables, Walker alias sampling, binned-SAH BVH2 structural
# validity and brute-force O(N_tri) Moller-Trumbore hit parity, White Furnace
# energy conservation across roughness and grazing angles, exact analytical
# rectangle Nusselt irradiance with O(1/sqrt(N)) convergence and Veach MIS
# variance reduction, unbiased 4096-light ReSTIR DI with >5x MSE drop, closed-
# form White Furnace and parallel-plane radiosity path-tracing series plus
# exact mirror and Cornell-box symmetry, 5-level a-trous SVGF constant
# preservation, zero-bleeding edges and >4x MSE reduction, status priority,
# and 4-thread CPU TSan stress (non-hw); pbr_hw verifies single-CB Metal LBVH
# structural and ray-hit parity, CPU/GPU/AUTO/HETERO parity across all six
# operations, strict MTLStorageModePrivate matrices, extreme 0.01/0.5/0.99
# 128B-disjoint HETERO splits and 66-call info==NULL recalibration, single-CB
# 6-op composable _encode chaining at off4=4u with 0xA5 guard canaries plus
# 10 in-flight command buffers and error atomicity, and 4-caller shared-handle
# GPU/HETERO TSan stress.
bm_add_test(test_pbr SOURCES test_pbr.m)
target_compile_options(test_pbr PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_pbr PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME pbr_hw COMMAND test_pbr hw)
set_tests_properties(pbr_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_comb checks combinatorial optimization solvers: argument validation,
# NONFINITE > RANGE status priority, brute-force Ising ground states and
# exact double-precision energy identities for Simulated Bifurcation, exact
# 2^N Boltzmann partition functions and zero-drift sweeps for Parallel
# Tempering, brute-force and regular-polygon optimal tours plus 2-opt local
# optimality for TSP, primal-dual feasibility and strong duality for LAP,
# bit-exact clause audits on planted 3-SAT, duplicates, tautologies, and
# unsatisfiable pigeonhole formulas for ProbSAT/WalkSAT, exact Max-Flow ==
# Min-Cut and flow conservation against Edmonds-Karp for Push-Relabel,
# 1e-35f/1e35f extreme scaling, and 4-thread CPU TSan stress (non-hw);
# comb_hw verifies Metal GPU, AUTO, CPU, and HETERO parity across all six
# operations and kernel tiers, strict MTLStorageModePrivate matrices,
# extreme-scale GPU summaries, single-CB 6-op encode chaining at off4=4u
# between 0xA5 guard canaries, 12 concurrent CBs in flight, 0.01/0.5/0.99
# splits with cache-line-disjoint whole-job fallback, 66-call steady
# info == NULL recalibration, and 4-caller shared-handle TSan stress.
bm_add_test(test_comb SOURCES test_comb.m)
target_compile_options(test_comb PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_comb PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME comb_hw COMMAND test_comb hw)
set_tests_properties(comb_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_dem verifies the whole-machine Discrete Element Method (DEM) granular
# physics engine: validation & NONFINITE > RANGE status priority, exact O(N^2)
# brute-force 4:1 polydisperse periodic & bounded broad-phase parity (1T==10T),
# Newton 3rd law & angular momentum conservation (< 1e-6), Landau-Lifshitz
# analytical Hertz impact (delta_max & tc) and energy conservation, damped
# restitution & inclined-plane sliding friction threshold, free-fall / elastic
# bounce / rotating-drum stability, Dzhanibekov asymmetric-top 1000-step clump
# quaternion/energy/|L| conservation & Newton-Euler equivalence, Love-Weber
# stress & fabric trace diagnostics, extreme 1e-35f/1e35f scales, and 4-thread
# CPU TSan & pthread_key_t TLS destructor cleanup (non-hw). dem_hw verifies
# CPU/GPU/HETERO/AUTO parity across all five operations, extreme 1e-35f/1e35f
# GPU/HETERO scaled summaries, strict MTLStorageModePrivate matrices across all
# four modes, single-CB chaining of all five _encode APIs at off4=4u with 0xA5
# guard canaries, extreme 0.01/0.5/0.99 HETERO splits & true 66-call steady
# info==NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_dem SOURCES test_dem.m)
target_compile_options(test_dem PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_dem PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME dem_hw COMMAND test_dem hw)
set_tests_properties(dem_hw PROPERTIES LABELS hw TIMEOUT 600)

# Computer algebra and fast polynomial engine checks verify 64-bit Harvey/
# Montgomery NTT multiplication and squaring against independent 128-bit
# schoolbook convolution across 30- and 60-bit primes, exact Newton power-
# series inversion (A * A^-1 == 1 mod x^n), Euclidean division and remainder
# against schoolbook long division and A == Q*B + R with trailing-zero trimming,
# subproduct-tree multipoint evaluation against exact Horner, fast O(N log^2 N)
# Lagrange interpolation with uniqueness and duplicate-node rejection, extended
# Euclid and Half-GCD with exact divisibility, Bezout identity, coprimality,
# and modular inverse, reciprocal-Horner Aberth-Ehrlich complex root-finding
# (roots of unity, Chebyshev, factored real/complex, extreme radius, mult-2/3,
# 1e-30..1e30 scaling, Vieta identities, NONFINITE > RANGE priority), and
# 4-thread CPU TSan stress (non-hw); poly_hw verifies CPU/GPU/AUTO/HETERO
# bit-exact parity across all 7 ops (including 3-pass NTT and all 3 GPU GCD
# tiers) and Accelerate $NEWLAPACK cgeev_ root cross-checks, the strict
# MTLStorageModePrivate matrix, extreme 0.01/0.50/0.99 128B-disjoint HETERO
# splits and true 66-call info==NULL recalibration, single-CB chaining of all
# 7 _encode APIs at off4=4u with 0xA5 guard canaries plus 12 in-flight command
# buffers and pre-encoder error atomicity, and 4-caller shared-handle GPU/
# HETERO TSan stress.
bm_add_test(test_poly SOURCES test_poly.m)
target_compile_options(test_poly PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_poly PRIVATE
  "-framework Metal"
  "-framework Accelerate"
  "-framework Foundation")
add_test(NAME poly_hw COMMAND test_poly hw)
set_tests_properties(poly_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_cad checks NURBS/B-spline CAD geometry and CSG solid modeling:
# Cox-de Boor partition of unity and pure-double curve/surface derivative and
# curvature parity across degrees 1..7, Boehm knot-insertion invariance, exact
# rational circle/helix/sphere/torus differential geometry and Gauss-Bonnet
# integrals, chordal-error adaptive tessellation with watertightness and exact
# area/volume convergence, KKT-orthogonal and globally optimal Newton closest-
# point projection, analytical Ray-Sphere and quartic Ray-Torus intersection
# with -Inf-safe slab culling, CSG SDF and watertight Marching Cubes closed-
# manifold Euler characteristic and O(h^2) volume convergence, 1e-18f/1e18f
# dynamic range, NONFINITE > RANGE status priority, and 4-thread CPU TSan
# stress (non-hw); cad_hw verifies Metal GPU, AUTO, CPU, and HETERO parity
# across all six operations, strict MTLStorageModePrivate matrices, extreme
# 0.01/0.5/0.99 HETERO splits and 66-call steady info==NULL recalibration,
# single-CB 6-op composable _encode chaining at off4=4u between 0xA5 guard
# canaries plus 10 in-flight CBs and pre-encoder error atomicity, and 4-caller
# shared-handle GPU/HETERO TSan stress.
bm_add_test(test_cad SOURCES test_cad.m)
target_compile_options(test_cad PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_cad PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME cad_hw COMMAND test_cad hw)
set_tests_properties(cad_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_mol verifies the whole-machine biomolecular electrostatics, solvation,
# docking, and trajectory engine: validation & NONFINITE > RANGE status
# priority, Shrake-Rupley SASA isolated sphere & two-sphere lens analytical
# convergence plus 0-mismatch pure-double parity, OBC-II GBSA Born-ion exact
# limit & central finite-difference verification of exact Born-radius chain-
# rule forces plus Newton 3rd law and torque balance, 3D LPBE/NPBE Multigrid
# Kirkwood/Debye-Huckel potential & monotonic residual convergence plus
# overflow-safe sinh(phi) guard, 3D FFT rigid-body docking exact O(N^6)
# spatial correlation & exact translated-copy peak recovery, Horn quaternion
# Kabsch SO(3) exact recovery + mirror reflection rejection + 1e-18f/1e18f
# extreme scales, batched contact map symmetry & exact RDF pair conservation,
# and 4-thread CPU TSan & pthread_key_t TLS cleanup (non-hw). mol_hw verifies
# CPU/GPU/AUTO/HETERO parity across all six operations, strict
# MTLStorageModePrivate matrices across all four modes, single-CB chaining of
# all six _encode APIs at off4=4u between 0xA5 guard canaries plus pre-encoder
# atomicity and 10 in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits & true
# 66-call steady info==NULL recalibration, and 4-caller shared-handle TSan
# stress.
bm_add_test(test_mol SOURCES test_mol.m)
target_compile_options(test_mol PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mol PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mol_hw COMMAND test_mol hw)
set_tests_properties(mol_hw PROPERTIES LABELS hw TIMEOUT 600)

# Non-Uniform FFT (Type 1/2/3 in 1D/2D/3D), batched Chirp-Z / Bluestein zoom
# FFT, and Pipe-Menon + Toeplitz CG-NUFFT 2D inverse reconstruction checks
# verify parameter validation and NONFINITE > RANGE status priority, pure-double
# direct O(MN) Type-1/2 parity across kernel widths {4, 6, 8, 10, 12}, exact
# adjointness <T1(c), F> == <c, T2(F)>, uniform-grid DFT collapse, wrapped and
# clustered trajectories, 1e-18..1e18 scaling invariance, pure-double direct
# O(MK) Type-3 1D/2D parity, prime-length & spiral Chirp-Z parity, exact dense
# O(N^2 M) Gram & Cholesky parity plus golden-angle radial and Archimedean
# spiral phantom recovery, 1T == 10T cross-thread parity, and 4-thread CPU TSan
# stress (non-hw); nufft_hw verifies CPU/GPU/AUTO/HETERO parity across all 10
# operations (including Bailey >4096 FFT and bin-sorted >8 MiB 3D paths), the
# strict MTLStorageModePrivate matrix across all 4 modes, single-CB chaining of
# all 10 _encode APIs at off4=4u with 0xA5 guard canaries plus 12 in-flight
# command buffers, pre-encoder atomicity, and on-device summary[2] status
# priority, extreme 0.01/0.50/0.99 128B-disjoint HETERO splits (including B==1
# Type-2 M-splits) and true 66-call steady info==NULL recalibration, and
# 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_nufft SOURCES test_nufft.m)
target_compile_options(test_nufft PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_nufft PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME nufft_hw COMMAND test_nufft hw)
set_tests_properties(nufft_hw PROPERTIES LABELS hw TIMEOUT 300)

# test_eda checks VLSI physical design & EDA engine: exact HPWL and max-shifted
# WA/LSE wirelength gradients (giant clock nets, central finite differences,
# gamma->0 limit, 1e-30..1e30 dynamic range), exact C^1 area-conserving density
# and 2D DCT-II Neumann Poisson / spectral electric field (eigenmodes, 5-point
# discrete Laplacian residual, zero-mean gauge, uniform-density zero force, and
# variational central finite-difference cell force), multi-step Nesterov ePlace
# global placement (die containment and density overflow reduction), exact
# quadratic-displacement Abacus row legalization (KKT optimality, zero overlap,
# 100%-packed rows, site-grid snapping, capacity-overflow BM_ERR_RANGE),
# multi-corner levelized DAG STA (pure-double parity, global single-clock timing
# duality, cycle and invalid-level rejection), congestion-aware L/Z/C-detour
# global routing (exact Manhattan lower bound, path connectivity, usage
# conservation, multi-phase RRR overflow reduction, bit-exact 1T==10T),
# NONFINITE > RANGE status priority, and 4-thread CPU TSan stress (non-hw);
# eda_hw verifies Metal GPU, AUTO, CPU, and HETERO parity across all six
# operations, strict MTLStorageModePrivate matrices (including private STA
# level_ptr), extreme 0.01/0.50/0.99 HETERO splits and 66-call steady info==NULL
# recalibration, single-CB 6-op composable _encode chaining at off4=4u between
# 0xA5 guard canaries plus 12 in-flight CBs and pre-encoder error atomicity,
# and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_eda SOURCES test_eda.m)
target_compile_options(test_eda PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_eda PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME eda_hw COMMAND test_eda hw)
set_tests_properties(eda_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_tda verifies the whole-machine Topological Data Analysis and persistent
# homology engine: descriptor and data validation with NONFINITE > RANGE
# priority, pure-double Kruskal MST H0 parity + K-cluster & stability bounds,
# Vietoris-Rips clique complex d_1 o d_2 = 0 (mod 2) and Macaulay order,
# Ripser apparent-pair + clearing F2 homology proofs on S^1, S^2, T^2, disjoint
# unions, and solid 3-ball with exact Euler-Poincare identities, 2D/3D
# Robins-Wood-Sheppard cubical discrete Morse homology and sublevel Euler +
# stability checks, Persistence Images/Landscapes/Betti curves, exact Bottleneck
# and p-Wasserstein metric axioms + Hungarian parity, and 4-thread CPU TSan
# stress (non-hw). tda_hw verifies CPU/GPU/AUTO/HETERO parity across all six
# operations, strict MTLStorageModePrivate matrices with exact mirrored info
# counts, single-CB chaining of all six _encode APIs at off = 4 between 0xA5
# guard canaries plus pre-encoder atomicity and 10 in-flight CBs, extreme HETERO
# splits and 66-call steady info == NULL recalibration, and 4-caller
# shared-handle TSan stress.
bm_add_test(test_tda SOURCES test_tda.m)
target_compile_options(test_tda PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_tda PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME tda_hw COMMAND test_tda hw)
set_tests_properties(tda_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_phylo verifies the whole-machine computational phylogenetics and
# evolutionary inference engine: parameter and data validation with strict
# NONFINITE > RANGE priority, JC69 and HKY85 closed-form transition matrices,
# Chapman-Kolmogorov semigroup and detailed-balance identities, non-reversible
# Pade [6/6] fallback, BEAGLE-class Felsenstein pruning pure-double parity on
# deep 512-taxa trees and exact Pulley root-invariance theorem, central finite-
# difference branch derivatives, full-tree NNI topology parity and monotonic
# Newton-Raphson ascent, bit-packed planar and 4-bit pairwise DNA distance
# exactness, Atteson/Saitou-Nei additive NJ and ultrametric UPGMA tree recovery,
# Kimura fixation probability and neutral heterozygosity decay theorems plus
# Kingman coalescent expectations and 4-thread CPU TSan stress (non-hw);
# phylo_hw verifies CPU/GPU/AUTO/HETERO parity across all six operations
# (including bitwise Wright-Fisher parity and AA simdgroup MMA), strict
# MTLStorageModePrivate matrices, single-CB chaining of all six _encode APIs
# at off=4 between 0xA5 guard canaries plus pre-encoder atomicity and 10
# in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits and 66-call steady
# info==NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_phylo SOURCES test_phylo.m)
target_compile_options(test_phylo PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_phylo PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME phylo_hw COMMAND test_phylo hw)
set_tests_properties(phylo_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_terrain verifies the whole-machine geospatial terrain and DEM hydrology
# engine: descriptor and data validation with NONFINITE > RANGE priority,
# exact WGS84 meridian/equator/antipodal/Karney geodesic proofs and symmetry,
# analytical plane/paraboloid/saddle Horn and Zevenbergen-Thorne morphometry,
# exact Barnes Priority-Flood sink-filling and zero-sink monotonicity proofs,
# exact D8 and Tarboton D-Infinity outlet mass conservation (sum == H * W),
# opaque wall ridge-shadow and Earth-curvature horizon viewshed proofs, exact
# winding-number concave/hole PIP and Jordan cyclic-rotation invariance, and
# 4-thread CPU TSan stress (non-hw). terrain_hw verifies CPU/GPU/AUTO/HETERO
# parity across all six operations, extreme 1e-20/1e20 scale immunity, strict
# MTLStorageModePrivate matrices with NONFINITE > RANGE priority and mirrored
# info counts, single-CB chaining of all six _encode APIs at off = 4 between
# 0xA5 guard canaries plus pre-encoder atomicity and 10 in-flight CBs,
# extreme HETERO splits and 66-call steady info == NULL recalibration across
# all four HETERO operations, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_terrain SOURCES test_terrain.m)
target_compile_options(test_terrain PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_terrain PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME terrain_hw COMMAND test_terrain hw)
set_tests_properties(terrain_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_power checks the bulk electric power systems and transmission grid
# simulation engine: descriptor/buffer validation with NONFINITE > RANGE
# priority, lossless 2-bus power-angle and off-nominal phase-shifting
# transformer Kirchhoff proofs, IEEE 5/14/30/57/118/300-bus NR and Stott-Alsac
# FDLF (XB/BX) AC power flow with quadratic NR convergence and PV-to-PQ Q-limit
# switching, exact refactorized N-1 contingency parity and bridge-line
# islanding detection, DC-OPF KKT optimality + equal-marginal-cost merit order
# + congested 3-bus analytical LMP proof, SMIB equal-area criterion and
# undamped multi-machine Hamiltonian energy conservation, bolted 3-phase and
# SLG Fortescue short-circuit parity, extreme 1e-12..1e12 scaling, 1T == 10T
# parity, and 4-thread CPU TSan stress (non-hw); power_hw covers CPU, GPU,
# AUTO, and HETERO parity across all six pillars (including MMA and general
# paths), strict MTLStorageModePrivate matrices across all four modes,
# single-CB six-pillar composable _encode chaining at off4=4u between 0xA5
# guard canaries plus 12 in-flight CBs and pre-encoder atomicity, extreme
# 0.01/0.50/0.99 128B-disjoint HETERO splits with 66-call steady info==NULL
# recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_power SOURCES test_power.m)
target_compile_options(test_power PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_power PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME power_hw COMMAND test_power hw)
set_tests_properties(power_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_ts verifies the whole-machine time-series analytics and forecasting
# engine: strict parameter and data validation with NONFINITE > RANGE priority,
# exact pure-double O(N^2 m) Matrix Profile brute-force parity (self-join,
# AB-join, affine motif invariance, smallest-index tie-breaking, discord peak,
# flat-segment zero-NaN, and extreme-scale immunity), exact delayed-prune PELT
# bit-identical parity against unpruned Optimal Partitioning across L2,
# Gaussian, and Poisson models, Lomb-Scargle weighted least-squares identity
# (direct & Press-Rybicki FFT, super-Nyquist recovery, shift/scale invariance,
# Baluev FAP), exact DMD and Hankel SSA damped-oscillator eigenvalue and
# multi-step Koopman forecast recovery, Hyndman ETS state-space parity and
# forecast-variance monotonicity, ACF/PACF Yule-Walker + AR(p) + CCF lag
# recovery + STL polynomial reproduction and robust outlier rejection, and
# 4-thread CPU TSan stress (non-hw); ts_hw verifies CPU/GPU/AUTO/HETERO parity
# across all six operations, strict MTLStorageModePrivate matrices and
# NONFINITE > RANGE on private buffers, single-CB chaining of all six _encode
# APIs at off = 4 between 0xA5 guard canaries plus pre-encoder atomicity and
# 10 in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits and 66-call steady
# info == NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_ts SOURCES test_ts.m)
target_compile_options(test_ts PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_ts PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME ts_hw COMMAND test_ts hw)
set_tests_properties(ts_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_ctrl verifies the whole-machine baremetal control theory engine:
# parameter and data validation with NONFINITE > RANGE > ARG priority,
# exact pure-double DARE/CARE Riccati residuals + PSD + closed-loop stability
# proofs, discrete/continuous Lyapunov doubling and Bartels-Stewart Sylvester
# residuals, unconstrained Riccati DP and box-constrained KKT optimality proofs
# for stage-wise Riccati-ADMM MPC, exact balanced Gramian identities and the
# Enns-Glover H-infinity error bound theorem, exact Girard zonotope vertex
# containment proofs, analytical LQR convergence and obstacle-cost descent for
# Philox4x32-10 MPPI, and 4-thread CPU TSan stress (non-hw). ctrl_hw verifies
# 1T/10T/GPU/AUTO/HETERO parity (including literal bitwise memcmp == 0 MPPI),
# extreme 1e-12/1e12 scale immunity, strict MTLStorageModePrivate matrices with
# NONFINITE > RANGE priority, single-CB chaining of all six _encode APIs at
# off = 4 between 0xA5 guard canaries plus pre-encoder atomicity and 10
# in-flight CBs, extreme HETERO splits + unaligned fallback + 66-call steady
# info == NULL recalibration across all six operations, and 4-caller shared-
# handle GPU/HETERO TSan stress.
bm_add_test(test_ctrl SOURCES test_ctrl.m)
target_compile_options(test_ctrl PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_ctrl PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME ctrl_hw COMMAND test_ctrl hw)
set_tests_properties(ctrl_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_neuro verifies the whole-machine computational neuroscience engine:
# descriptor and data validation with strict NONFINITE > RANGE priority,
# Hodgkin-Huxley L'Hopital rate limits, resting equilibrium invariance,
# pure-double Rush-Larsen parity, CSR synaptic conductance conservation,
# AdEx spiking and adaptation, exact branched-tree Hines dense-system residual
# and Rall uniform cable steady-state attenuation + Kirchhoff conservation,
# exact closed-form exponential STDP window and Tsodyks-Markram steady-state
# depression, pure-double 2D spike template cross-correlation and 100% synthetic
# spike recovery, exact sLORETA zero dipole-localization bias across every
# dipole and LCMV unity-gain constraint, Kuramoto symmetric mean-phase
# conservation and supercritical synchronization, Wilson-Cowan Balloon-
# Windkessel BOLD dynamics, 1T == 10T parity, and 4-thread CPU TSan stress
# (non-hw); neuro_hw covers CPU/GPU/AUTO/HETERO parity across all six pillars,
# strict MTLStorageModePrivate matrices across all four modes, single-CB
# chaining of all six _encode APIs at off4=4u between 0xA5 guard canaries plus
# pre-encoder atomicity and 10 concurrent in-flight CBs, extreme HETERO splits
# and 66-call steady info == NULL recalibration, and 4-caller shared-handle
# GPU/HETERO TSan stress.
bm_add_test(test_neuro SOURCES test_neuro.m)
target_compile_options(test_neuro PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_neuro PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME neuro_hw COMMAND test_neuro hw)
set_tests_properties(neuro_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_thermo checks the whole-machine baremetal computational thermodynamics
# engine: strict parameter/data validation with NONFINITE > RANGE priority,
# exact PR76/SRK72 VLE flash iso-fugacity + cubic root + mole-balance proofs,
# exact NASA-7 derivative + microscopic reversibility + elemental mass balance
# chemical rates, stiff 0D implicit Rosenbrock-2 reactor First-Law enthalpy /
# internal-energy & elemental conservation, Chapman-Enskog Wilke/Mathur/
# Wassiljewa transport symmetry + pure-species + zero-sum flux proofs, NASA CEA
# analytical dissociation + KKT + adiabatic flame Gibbs equilibrium, gray
# diffuse radiosity two-plate Stefan-Boltzmann + enclosure conservation +
# nonlinear convection proofs, and 4-thread CPU TSan stress (non-hw);
# thermo_hw covers CPU/GPU/AUTO/HETERO parity across all six pillars (including
# C<=16/32, K<=16/32, N<=64 SRAM & N>64 simdgroup-MMA blocked LU), strict
# MTLStorageModePrivate matrices across all four modes, single-CB chaining of
# all six _encode APIs at off=4 between 0xA5 guard canaries plus pre-encoder
# atomicity and 10 in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits with
# 66-call steady info==NULL recalibration, and 4-caller shared-handle GPU /
# HETERO TSan concurrency stress.
bm_add_test(test_thermo SOURCES test_thermo.m)
target_compile_options(test_thermo PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_thermo PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME thermo_hw COMMAND test_thermo hw)
set_tests_properties(thermo_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_stat verifies the whole-machine baremetal high-dimensional statistics
# engine: parameter and data validation with NONFINITE > RANGE > ARG priority,
# exact pure-double IRLS GLM score vanishing and Fisher covariance SE proofs
# across Gaussian/Logistic/Poisson/Gamma + extreme scale immunity, full-feature
# subgradient KKT optimality and orthogonal soft-thresholding proofs for
# strong-rule Elastic-Net paths, O(N^2) pure-double Breslow/Efron Cox partial
# likelihood + strictly increasing time-scale invariance + Harrell's C-index,
# 5-model Ordinary/Universal Kriging against exact saddle-point systems with
# zero-nugget interpolation and linear-drift reproduction, dense N x N Cholesky
# REML/ML and Henderson MME BLUP proofs for batched spectral LMM, bit-identical
# 1T==10T Philox4x32-10 Wild Bootstrap with White HC0 sandwich convergence and
# Westfall-Young max-T p-values, and 4-thread CPU TSan stress (non-hw). stat_hw
# verifies 1T/10T/GPU/HETERO/AUTO parity (including literal bitwise memcmp == 0
# Wild Bootstrap across all 3 multiplier distributions), strict
# MTLStorageModePrivate matrices with NONFINITE > RANGE priority, single-CB
# chaining of all six _encode APIs at off = 4 between 0xA5 guard canaries plus
# pre-encoder atomicity and 10 concurrent in-flight CBs, extreme 0.01/0.50/0.99
# HETERO splits + unaligned fallback + 66-call steady info == NULL recalibration,
# and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_stat SOURCES test_stat.m)
target_compile_options(test_stat PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_stat PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME stat_hw COMMAND test_stat hw)
set_tests_properties(stat_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_mat verifies the whole-machine computational materials science engine:
# descriptor and data validation with strict NONFINITE > RANGE priority,
# Cahn-Hilliard mass conservation + Lyapunov free-energy descent + 2D/3D
# spinodal growth parity, Allen-Cahn curvature-driven circular grain shrinkage
# and interface energy minimization, FFT Lippmann-Schwinger homogenization
# Voigt/Reuss/laminate analytical stress bounds + CG/basic residual decay,
# FCC/BCC crystal plasticity Schmid law + pure-double parity + tr(Dp) == 0 +
# SO(3) orthogonality, EAM many-body O(N^2) double parity + Newton 3rd law +
# central finite-difference forces + virial dilation theorem, Debye XRD
# multi-species double parity + exact I(0) limit + FCC Cu Bragg peaks, 1T ==
# 10T parity, and 4-thread CPU TSan stress (non-hw); mat_hw covers CPU, GPU,
# AUTO, and HETERO parity across all six pillars (including 2D transposed FFT,
# 3D, temporal-blocked Allen-Cahn, SRAM and global XRD histograms), strict
# MTLStorageModePrivate matrices with NONFINITE > RANGE priority, single-CB
# chaining of all six _encode APIs at off4=4u between 0xA5 guard canaries plus
# pre-encoder atomicity and 10 concurrent in-flight CBs, extreme 0.01/0.50/0.99
# HETERO splits + unaligned fallbacks + 66-call steady info == NULL
# recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_mat SOURCES test_mat.m)
target_compile_options(test_mat PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mat PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mat_hw COMMAND test_mat hw)
set_tests_properties(mat_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_gnss checks the whole-machine baremetal GNSS navigation engine: strict
# parameter/data validation with NONFINITE > RANGE priority, IS-GPS-200N Table
# 3-Ia 32-PRN Gold-code octal KATs + exact 3-valued cross-correlation + PCPS
# FFT direct-correlation parity and sub-chip/Doppler recovery, multi-channel
# EPL correlator/discriminator parity and closed-loop Costas/DLL lock, broadcast
# ephemeris Kepler/Sagnac/Klobuchar/Saastamoinen monotonicity & circular-orbit
# invariance, weighted Gauss-Newton + Huber/Tukey IRLS 500 m outlier rejection
# + exact DOP identities + WGS84 pole/equator conversions, exact LAMBDA
# unimodularity + exhaustive brute-force integer-lattice proof (0 mismatches),
# multi-epoch double-difference RTK cm-level fixing + 100% single-fault RAIM
# w-test identification, and 4-thread CPU TSan stress (non-hw); gnss_hw covers
# CPU/GPU/AUTO/HETERO parity across all six pillars (including 2k/4k/8k/Bluestein
# acquire tiers, n<=16 & n>16 LAMBDA, and m<=16 & m>16 RTK/RAIM), strict
# MTLStorageModePrivate matrices across all four modes, single-CB chaining of
# all six _encode APIs at off4=4u between 0xA5 guard canaries plus pre-encoder
# atomicity and 10 in-flight CBs, extreme HETERO splits with 66-call steady
# info==NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_gnss SOURCES test_gnss.m)
target_compile_options(test_gnss PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gnss PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gnss_hw COMMAND test_gnss hw)
set_tests_properties(gnss_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_pgm verifies the whole-machine baremetal probabilistic graphical models
# engine: strict NONFINITE > RANGE > ARG validation, exact K^N brute-force
# enumeration & root-choice / potential-shift invariance for exact tree sum-
# and max-product, exact tree collapse & Bethe free-energy identity plus pure-
# double loopy Potts parity for damped LBP, weak duality + monotonic dual
# descent + zero-gap exact recovery on trees and attractive binary Ising grids
# for TRW-S/MPLP MAP, exact KKT stationarity + SPD + W*Theta=I + 2x2/diagonal
# closed-form limits for Graphical Lasso, pure-double digamma/lgamma parity +
# monotonic ELBO ascent + K=1/uniform-beta limits for LDA CAVI, information-
# theoretic identities + 100% synthetic tree edge recovery for Chow-Liu MST,
# and 4-thread CPU TSan stress (non-hw). pgm_hw verifies 1T/10T/GPU/HETERO/AUTO
# parity across all six pillars, strict MTLStorageModePrivate matrices with
# NONFINITE > RANGE priority, single-CB chaining of all six _encode APIs at
# off=4 between 0xA5 guard canaries plus pre-encoder atomicity and 10 in-flight
# CBs, extreme 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call
# steady info == NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan
# stress.
bm_add_test(test_pgm SOURCES test_pgm.m)
target_compile_options(test_pgm PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_pgm PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME pgm_hw COMMAND test_pgm hw)
set_tests_properties(pgm_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_porous verifies the whole-machine subsurface reservoir simulation engine:
# descriptor and data validation with strict NONFINITE > RANGE > ARG priority,
# 3D TPFA Darcy linear patch + layered harmonic K_eff + SI K=1e-15 + Peaceman
# radial drawdown proofs, Buckley-Leverett Welge shock + saturation bounds +
# water volume conservation proofs, Biot Skempton B undrained jump + exact 1D
# Terzaghi consolidation Fourier series proofs, Warren-Root exponential
# exchange + mass conservation + zero-transfer + two-slope drawdown proofs,
# Ogata-Banks analytical solute breakthrough + zero TVD overshoot + Langmuir
# closed-box mass conservation proofs, exact Linear-Gaussian Posterior Theorem
# mean/covariance + Peaceman anisotropic r0 + monotonic misfit reduction proofs,
# 1T == 10T parity, and 4-thread CPU TSan stress (non-hw); porous_hw covers
# CPU/GPU/HETERO/AUTO parity across all six pillars (including 2D/3D, dual-
# permeability, nx>1024 fallback, heterogeneous velocity, simdgroup MMA, and
# Nd>64 Cholesky), strict 4-mode MTLStorageModePrivate matrices with
# NONFINITE > RANGE priority, single-CB chaining of all six _encode APIs at
# off4=4u between 0xA5 guard canaries plus pre-encoder atomicity and 10
# concurrent in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits + unaligned
# fallbacks + 66-call steady info==NULL recalibration, and 4-caller shared-
# handle GPU/HETERO TSan stress.
bm_add_test(test_porous SOURCES test_porous.m)
target_compile_options(test_porous PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_porous PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME porous_hw COMMAND test_porous hw)
set_tests_properties(porous_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_semi verifies the whole-machine semiconductor TCAD, quantum transport,
# and computational lithography engine: strict parameter and data validation with
# NONFINITE > RANGE priority, 2D Scharfetter-Gummel drift-diffusion thermal
# equilibrium / depletion width / Shockley p-n I-V proofs, 1D Schrodinger-
# Poisson infinite-well / Airy-well / orthonormality / self-consistent Poisson
# proofs, NEGF RGF pure-double transfer-matrix / unitarity / time-reversal /
# double-barrier RTD Fabry-Perot proofs, 2D/3D dopant diffusion Gaussian / erfc
# / LSS implant / exact dose-conservation proofs, bit-identical Philox4x32-10
# EMC Maxwell-Boltzmann equipartition / Einstein relation / velocity saturation
# proofs, Hopkins SOCS direct 2D DFT / Parseval / central finite-difference
# adjoint OPC gradient / monotonic descent proofs, and 4-thread CPU TSan stress
# (non-hw); semi_hw covers CPU/GPU/AUTO/HETERO parity (literal memcmp == 0 for
# EMC), strict MTLStorageModePrivate handling with NONFINITE > RANGE priority,
# single-CB chaining of all six _encode APIs at off4=4u between 0xA5 guard
# canaries plus pre-encoder atomicity and 8 in-flight CBs, extreme HETERO
# splits with 66-call info==NULL recalibration, and shared-handle GPU TSan.
bm_add_test(test_semi SOURCES test_semi.m)
target_compile_options(test_semi PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_semi PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME semi_hw COMMAND test_semi hw)
set_tests_properties(semi_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_acoustics verifies the whole-machine baremetal computational acoustics
# engine: strict NONFINITE > RANGE > ARG validation, exact zero-dispersion
# k-space plane-wave propagation independent of CFL + 3D 1/r spreading +
# Fubini second-harmonic growth + power-law absorption for k-Wave, pure-double
# PSF + 0-pixel scatterer localization + exact CF=1 vs uncorrelated CF<1/M for
# ultrasound beamforming, exact Allen-Berkley direct/1st-order reflections +
# non-increasing Schroeder EDC + monotone Sabine/Eyring RT60 + bit-identical
# Philox late tail for room RIR, spherical-harmonic addition theorem + Wigner-D
# orthogonality + SO(3) equivariance + Parseval energy preservation up to order
# 7 for HOA, lossless energy conservation + analytical Lloyd-Mirror + SOFAR
# trapping for underwater PE, exact circular-arc trajectories + Snell invariant
# + spherical-spreading TL for acoustic ray tracing, and 4-thread CPU TSan
# stress (non-hw). acoustics_hw verifies 1T/10T/GPU/HETERO/AUTO parity across
# all six pillars, strict MTLStorageModePrivate matrices with NONFINITE > RANGE
# priority, single-CB chaining of all six _encode APIs at off=4 between 0xA5
# guard canaries plus pre-encoder atomicity and 10 in-flight CBs, extreme
# 0.01/0.50/0.99 HETERO splits + unaligned fallbacks + 66-call info==NULL
# recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_acoustics SOURCES test_acoustics.m)
target_compile_options(test_acoustics PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_acoustics PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME acoustics_hw COMMAND test_acoustics hw)
set_tests_properties(acoustics_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_nuclear verifies the whole-machine nuclear reactor physics engine:
# strict parameter and data validation with NONFINITE > RANGE > ARG priority,
# 3D multi-group diffusion geometric buckling + exact 2-group analytical k_eff
# + neutron balance + symmetry proofs, CRAM-16 Bateman exponential decay /
# 3-nuclide analytical chain / atom conservation / stiff 16-nuclide Xe-135 &
# Sm-149 equilibrium proofs, 6-group point kinetics steady-state / prompt-jump
# / Nordheim Inhour period / adiabatic Fuchs-Hansen pulse energy proofs, 3D
# two-group NEM coarse-mesh buckling / balance / quarter-core symmetry / ADF
# proofs, subchannel first-law enthalpy conservation / analytical parabolic
# fuel conduction / void-bounds proofs, 3D adjoint eigenvalue equality /
# adjoint operator identity / first-order perturbation worth vs direct finite-
# difference re-solve proofs, 1T == 10T parity, and 4-thread CPU TSan stress
# (non-hw); nuclear_hw covers CPU/GPU/HETERO/AUTO parity across all six pillars
# (including M=16/32/48/64 CRAM-16, 4-group diff3d, tabulated kinetics, ADF
# NEM, Kirchhoff-log subchannel, and 4-channel adjoint perturbations), strict
# 4-mode MTLStorageModePrivate handling with NONFINITE > RANGE priority,
# single-CB chaining of all six _encode APIs at off4=4u between 0xA5 guard
# canaries plus pre-encoder atomicity and 8 concurrent in-flight CBs, extreme
# 0.01/0.50/0.99 HETERO splits + unaligned fallbacks + 66-call steady
# info==NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_nuclear SOURCES test_nuclear.m)
target_compile_options(test_nuclear PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_nuclear PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME nuclear_hw COMMAND test_nuclear hw)
set_tests_properties(nuclear_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_aero verifies the whole-machine baremetal computational aerodynamics
# engine across all six pillars: strict NONFINITE > RANGE > ARG and overlap
# validation; high-AR thin-airfoil lift-slope, Prandtl elliptic-wing minimum
# induced drag, and exact symmetry for 3D VLM; symmetric/cambered NACA
# XFOIL-parity, exact Kutta, SHARED_GEOM, and Prandtl-Glauert/Karman-Tsien
# scaling for 2D Vortex-Panel; exact Blasius laminar, turbulent Schlichting,
# forced transition, and monotonic APG separation shift for Integral BL; exact
# Glauert elliptic closed form, nonlinear stall roll-off, and tabulated polar
# for Lifting-Line; Betz limit, ideal hover Figure of Merit, and propulsive
# forward flight for BEMT; exact Theodorsen Hankel limits, vacuum frequency
# recovery, and 2-DOF typical-section flutter boundary for p-k Flutter; plus
# 1T == 10T and 4-thread CPU TSan stress (non-hw). aero_hw verifies 1T/10T/
# GPU/HETERO/AUTO parity across all six pillars and kernel tiers, strict
# 4-mode MTLStorageModePrivate matrices with NONFINITE > RANGE priority,
# single-CB chaining of all six _encode APIs at off=4 between 0xA5 guard
# canaries plus pre-encoder atomicity and 10 in-flight CBs, extreme 0.01/0.50/
# 0.99 HETERO splits + unaligned fallback + 66-call steady info == NULL
# recalibration, and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_aero SOURCES test_aero.m)
target_compile_options(test_aero PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_aero PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME aero_hw COMMAND test_aero hw)
set_tests_properties(aero_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_gr verifies the whole-machine baremetal numerical relativity engine:
# strict NONFINITE > RANGE > ARG validation, exact Kerr ISCO + Schwarzschild
# photon-sphere critical impact parameter + Einstein deflection + conserved
# invariants (H, L_z, Q) + Novikov-Thorne disk imaging, exact flat Minkowski +
# det/tr invariance + linearized c=1 TT GW propagation + O(dx^4) Apples-with-
# Apples gauge-wave constraint convergence for 3+1 BSSNOK, exact Peters-Mathews
# 0PN quadrupole chirp + chirp-mass scaling + energy balance + 3.5PN spinning
# TaylorT4 waveforms, Parseval normalization + exact optimal SNR/sample +
# Allen chi^2 signal vs glitch discrimination for matched filtering, exact
# Schwarzschild interior + Buchdahl bound + polytropic n=1 radius & tidal Love
# k_2 for TOV, exact W=50 C2P invertibility + baryon mass conservation +
# relativistic Sod shock tube for Valencia GRHD, and 4-thread CPU TSan stress
# (non-hw). gr_hw covers CPU/GPU/HETERO/AUTO parity across all six engines and
# all three matched-filter FFT tiers, 4-mode MTLStorageModePrivate with
# NONFINITE > RANGE priority, single-CB chaining of all six _encode APIs at
# off=4 between 0xA5 guard canaries plus pre-encoder atomicity and 10 in-flight
# CBs, extreme 0.01/0.50/0.99 HETERO splits + 66-call info==NULL recalibration,
# and 4-caller shared-handle GPU/HETERO TSan stress.
bm_add_test(test_gr SOURCES test_gr.m)
target_compile_options(test_gr PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_gr PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME gr_hw COMMAND test_gr hw)
set_tests_properties(gr_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_battery verifies the whole-machine baremetal electrochemical energy
# storage and lithium-ion battery physics engine across all six pillars:
# strict NONFINITE > RANGE > ARG and overlap validation; conservative spherical
# Li mass and salt conservation, OCV equilibrium, and Carslaw-Jaeger diffusion
# for SPMe; exact anode/cathode charge neutrality, salt conservation, and
# low-C SPMe convergence for DFN P2D; exact HF/LF limits, Randles semicircle
# peak, complex Warburg tanh identity, and Kramers-Kronig causality for EIS;
# exact parabolic sqrt(t) SEI law, monotonic fade/resistance, zero-plating
# threshold, and Arrhenius scaling for Aging; exact adiabatic 4-stage runaway
# enthalpy balance, 1D steady-state parabola, and zero-source equilibration for
# Thermal3D; exact RC exponential relaxation, symmetric PSD covariance, pure
# Coulomb counting limit, SoC convergence, NIS fault detection, and tabulated
# OCV for BMS EKF; plus pure-double parity, 1T == 10T, and 4-thread CPU TSan
# stress (non-hw). battery_hw verifies 1T/10T/GPU/HETERO/AUTO parity across all
# six pillars and kernel tiers, strict 4-mode MTLStorageModePrivate matrices
# with NONFINITE > RANGE priority (info == NULL), single-CB chaining of all six
# _encode APIs at off4=4u between 0xA5 guard canaries plus pre-encoder atomicity
# and 8 concurrent in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits +
# unaligned fallback + 66-call steady info == NULL recalibration, and 4-caller
# shared-handle GPU/HETERO/_encode/set_split TSan stress.
bm_add_test(test_battery SOURCES test_battery.m)
target_compile_options(test_battery PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_battery PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME battery_hw COMMAND test_battery hw)
set_tests_properties(battery_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_econ verifies the whole-machine computational macroeconomics engine:
# strict NONFINITE > RANGE > ARG validation, Brock-Mirman closed-form VFI +
# contraction-mapping monotonicity + exact Bellman residual, Carroll EGM exact
# permanent-income flat consumption + unconstrained Euler residual + borrowing
# constraint, Aiyagari probability conservation + complete-markets limit +
# precautionary savings theorem + Young lottery fixed point, DSGE Klein QZ
# New Keynesian Taylor-Principle boundary + complex 2x2 Schur block reordering
# + rational-expectations & discrete Lyapunov residuals, Achdou-Moll MFG exact
# discrete adjoint conservation + M-matrix monotonicity/concavity, Walrasian
# Walras's Law + degree-0 homogeneity + analytical Cobb-Douglas Perron-
# Frobenius closed form, 1T == 10T parity, and 4-thread CPU TSan stress
# (non-hw); econ_hw covers 1T/10T/GPU/HETERO/AUTO parity across both SRAM and
# general paths for all six pillars, strict check_range before CPU dispatch,
# 4-mode MTLStorageModePrivate matrices with NONFINITE > RANGE priority and
# single-thread NaN checks, single-CB chaining of all six _encode APIs at
# off4=4u between 0xA5 guard canaries plus pre-encoder atomicity and 8
# concurrent in-flight CBs, extreme 0.01/0.50/0.99 HETERO splits + 66-call
# steady info==NULL recalibration, and 4-caller shared-handle GPU/HETERO TSan.
bm_add_test(test_econ SOURCES test_econ.m)
target_compile_options(test_econ PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_econ PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME econ_hw COMMAND test_econ hw)
set_tests_properties(econ_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_biomed verifies the whole-machine baremetal computational biomechanics,
# cardiac electrophysiology, hemodynamics, HGO soft tissue, PBPK/PD,
# musculoskeletal, and Pennes bio-heat engine: strict NONFINITE > RANGE > ARG
# validation, exact cardiac resting equilibrium + anisotropic conduction ratio
# + monotone activation / APD90, exact quiescent hemodynamics + Moens-Korteweg
# pulse-wave velocity + steady Windkessel pressure + blood volume balance,
# exact HGO stress-free reference + SO(3) objectivity + tension-only switch +
# central finite-difference PK1 & 6x6 tangent verification, exact Bateman oral
# & IV bolus + Rowland steady-state + mass conservation + non-negativity for
# PBPK/PD, exact Hill isometric / concentric / eccentric asymptotes + KKT &
# analytic minimum-norm QP for musculoskeletal dynamics, exact homogeneous
# steady-state + 3D perfusion-damped Green's function + Arrhenius & CEM43 for
# bio-heat, and 4-thread CPU TSan stress (non-hw). biomed_hw covers 1T/10T/GPU/
# HETERO/AUTO parity across all six pillars and optional NULL info parity,
# 4-mode MTLStorageModePrivate with NONFINITE > RANGE priority and single-thread
# NaN zero-deadlock, single-CB chaining of all six _encode APIs at off=4
# between 0xA5 guard canaries plus pre-encoder atomicity and 10 in-flight CBs,
# extreme 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call
# recalibration, and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_biomed SOURCES test_biomed.m)
target_compile_options(test_biomed PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_biomed PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME biomed_hw COMMAND test_biomed hw)
set_tests_properties(biomed_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_geodyn verifies the whole-machine baremetal computational geodynamics,
# tectonics, and planetary mantle physics engine across all six pillars:
# strict NONFINITE > RANGE > ARG and overlap validation; exact analytical SolCx
# (100x discontinuous jump, O(h^2) convergence) and SolKz (100x exponential
# viscosity), discrete incompressibility, rest state, 3D Stokes, and thermal
# buoyancy/advection-diffusion for Stokes; exact Mogi point-source limit, 2D
# screw dislocation, free-surface traction-free BCs across SS/DS/TN and dips
# through 89.99/90 deg, central-FD gradient consistency, and dCFS for Okada;
# exact 1D line-load and 2D Kelvin kei_0 point-load closed forms, local Airy
# limit, global buoyancy balance, variable-D clamped PCG, moments, and fiber
# stress for Flexure; exact half-space erf cooling, 1D Peclet boundary layer,
# Batchelor corner-flow BCs and incompressibility, and adiabatic energy balance
# for Subduction; exact Maxwell relaxation, Burgers creep compliance and Prony
# relaxation, steady-state R&S aging and slip friction, elastic limit, and
# coupled spring-slider SDIRK2 for Viscoelastic; exact single-mode exponential
# relaxation, eustatic water-mass conservation, fluid equilibrium limit, and
# 2-mode SLE with horizontal displacements for GIA; plus extreme scales,
# 1T == 10T, and 4-thread CPU TSan stress (non-hw). geodyn_hw verifies
# 1T/10T/GPU/HETERO/AUTO parity across all six pillars, strict 4-mode
# MTLStorageModePrivate matrices with NONFINITE > RANGE priority (info==NULL),
# single-CB chaining of all six _encode APIs at off4=4u between 0xA5 guard
# canaries plus pre-encoder atomicity and 8 concurrent in-flight CBs, extreme
# 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call steady info==NULL
# recalibration, and 4-caller shared-handle GPU/HETERO/_encode/set_split TSan
# stress.
bm_add_test(test_geodyn SOURCES test_geodyn.m)
target_compile_options(test_geodyn PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_geodyn PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME geodyn_hw COMMAND test_geodyn hw)
set_tests_properties(geodyn_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_mech verifies the whole-machine computational structural mechanics
# engine across all six pillars: strict NONFINITE > RANGE > ARG and overlap
# validation; exact 3D Timoshenko cantilever/shear-correction/portal-frame and
# equilibrium/energy checks; Mindlin-Reissner MITC4 Navier thick/thin
# convergence, shear-locking freedom, and clamped/free BCs; HHT-alpha/Newmark
# + Bouc-Wen energy conservation, harmonic amplification, ultimate yield limit,
# and exact energy balance; Euler column buckling across all four BCs plus
# Kg-orthonormality, Rayleigh quotients, and free-vibration modal modes; SIMP
# exact central-FD sensitivity gradients, volume conservation, and monotonic
# compliance reduction in 2D Q4 and 3D H8; Nigam-Jennings rigid PGA and
# long-period PGD limits plus Der Kiureghian CQC PSD/SRSS/coherent limits;
# 1T == 10T parity and 4-thread CPU TSan stress (non-hw); mech_hw covers
# 1T/10T/CPU/GPU/HETERO/AUTO parity across all kernel tiers, check_range before
# CPU dispatch, 4-mode MTLStorageModePrivate matrices with NONFINITE > RANGE
# (info == NULL), single-CB chaining of all six _encode APIs at off4=4u between
# 0xA5 guard canaries plus pre-encoder atomicity and 10 concurrent in-flight
# CBs, extreme 0.01/0.50/0.99 HETERO splits + 66-call steady info == NULL
# recalibration, and 4-caller shared-handle GPU/HETERO/_encode/set_split TSan.
bm_add_test(test_mech SOURCES test_mech.m)
target_compile_options(test_mech PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mech PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mech_hw COMMAND test_mech hw)
set_tests_properties(mech_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_mag verifies the whole-machine baremetal computational micromagnetics
# and spintronics engine: strict NONFINITE > RANGE > ARG validation with
# derived-product overflow and zero-coeff safety, exact Larmor precession +
# Gilbert switching law + Slonczewski anti-damping threshold, exact cube &
# thin-film Newell-Williams-Dunlop demagnetization + reciprocity + direct
# O(N^2) parity, exact Berg-Luscher quantized winding Q + monotonic energy
# descent under periodic & open BCs + chiral helix wavevector + Skyrmion Hall
# deflection sign inversion, exact Stoner-Wohlfarth astroid & reversible/square
# loops & branch symmetry, exact CI-GNEB uniaxial barrier & gradient & manifold
# orthogonality, exact Langevin equilibrium & zero-field thermal equipartition,
# and 4-thread CPU TSan stress (non-hw). mag_hw covers 1T/10T/GPU/HETERO/AUTO
# parity across all six pillars (including 2D/3D demag and SG32/TG64 GNEB),
# 4-mode MTLStorageModePrivate with NONFINITE > RANGE & single-thread NaN
# zero-deadlock, single-CB chaining of all six _encode APIs at off=4 between
# 0xA5 guard canaries + pre-encoder atomicity + 8 in-flight CBs, extreme
# 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call recalibration,
# and 4-caller shared-handle GPU/HETERO/_encode TSan stress.
bm_add_test(test_mag SOURCES test_mag.m)
target_compile_options(test_mag PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_mag PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME mag_hw COMMAND test_mag hw)
set_tests_properties(mag_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_hydro SOURCES test_hydro.m)
target_compile_options(test_hydro PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_hydro PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME hydro_hw COMMAND test_hydro hw)
set_tests_properties(hydro_hw PROPERTIES LABELS hw TIMEOUT 600)
# test_photonics verifies the whole-machine integrated photonics engine across
# all six pillars: strict NONFINITE > RANGE > ARG and overlap validation; exact
# Fresnel/Brewster/TIR/Fabry-Perot/Quarter-Wave DBR/Redheffer overflow-free TMM
# with analytical group delay; TE/TM slab transcendental characteristic roots,
# cutoff, Rayleigh quotients, and orthonormality for FDFD eigenmodes; exact
# Gaussian beam diffraction waist, 1D Gouy phase, power conservation, and
# tilted-beam Pade(1,1) vs paraxial accuracy for BPM; bright soliton sech
# preservation, dispersion broadening, SPM phase, Parseval energy, and RK4/Raman
# GNLSE; empty-lattice dispersion, 1D quarter-wave bandgap, Bloch periodicity,
# dielectric scaling, and complex Hermitian orthonormality for PWE; microring
# Lorentzian/critical-coupling-null/FSR/Finesse, Clements MZI exact unitarity,
# and Kerr optical bistability steady-state hysteresis for TCMT circuits; plus
# 1T == 10T parity and 4-thread CPU TSan stress (non-hw). photonics_hw covers
# 1T/10T/CPU/GPU/HETERO/AUTO parity across all kernel tiers, check_range before
# CPU dispatch, 4-mode MTLStorageModePrivate matrices with NONFINITE > RANGE
# (info == NULL), single-CB chaining of all six _encode APIs at off4=4u between
# 0xA5 guard canaries plus pre-encoder atomicity and 10 concurrent in-flight
# CBs, extreme 0.01/0.50/0.99 HETERO splits + B=1 fallback + 66-call steady
# info == NULL recalibration, and 4-caller shared-handle GPU/HETERO/_encode/
# set_split TSan stress.
bm_add_test(test_photonics SOURCES test_photonics.m)
target_compile_options(test_photonics PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_photonics PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME photonics_hw COMMAND test_photonics hw)
set_tests_properties(photonics_hw PROPERTIES LABELS hw TIMEOUT 600)

# test_condmat verifies the whole-machine baremetal computational condensed
# matter physics engine across all six pillars: strict NONFINITE > RANGE > ARG
# validation with subnormal FTZ and overflow guards, exact honeycomb graphene
# Dirac dispersion + Fermi velocity + 3D simple-cubic dispersion + Hermitian
# orthonormality + Hellmann-Feynman vs FD parity, exact QWZ and Haldane
# topological Chern phase diagrams + U(1) gauge invariance + non-Abelian U(2)
# + zero band sum, exact 1D Van Hove & 2D elliptic KPM DOS + normalization +
# ED parity + Kubo-Greenwood conductivity, exact NEGF quantized ballistic
# plateaus + Breit-Wigner unity resonance + T+R=N_ch unitarity + Onsager
# reciprocity, exact 1D diatomic phonon dispersion + Goldstone zero mode +
# Dulong-Petit + Debye T^3 + S=-dF/dT, exact BdG BCS ratio 2*Delta_0/(k_B Tc)
# = 3.528 + Nambu particle-hole symmetry + coherence normalization + normal
# state, and 4-thread CPU TSan stress (non-hw). condmat_hw covers 1T/10T/GPU/
# HETERO/AUTO parity across all kernel tiers, check_range before CPU dispatch,
# 4-mode MTLStorageModePrivate with NONFINITE > RANGE & single-thread NaN
# zero-deadlock, single-CB composition of all six _encode APIs at off4=4u
# between 0xA5 guard canaries + pre-encoder atomicity + 8 concurrent CBs,
# extreme 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call
# recalibration (info == NULL), and 4-caller shared-handle GPU/HETERO TSan.
bm_add_test(test_condmat SOURCES test_condmat.m)
target_compile_options(test_condmat PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_condmat PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME condmat_hw COMMAND test_condmat hw)
set_tests_properties(condmat_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_combust SOURCES test_combust.m)
target_compile_options(test_combust PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_combust PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME combust_hw COMMAND test_combust hw)
set_tests_properties(combust_hw PROPERTIES LABELS hw TIMEOUT 600)
bm_add_test(test_fracture SOURCES test_fracture.m)
target_compile_options(test_fracture PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_fracture PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME fracture_hw COMMAND test_fracture hw)
set_tests_properties(fracture_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_cosmo SOURCES test_cosmo.m)
target_compile_options(test_cosmo PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_cosmo PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME cosmo_hw COMMAND test_cosmo hw)
set_tests_properties(cosmo_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_game SOURCES test_game.m)
target_compile_options(test_game PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_game PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME game_hw COMMAND test_game hw)
set_tests_properties(game_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_xray SOURCES test_xray.m)
target_compile_options(test_xray PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_xray PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME xray_hw COMMAND test_xray hw)
set_tests_properties(xray_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_polymer SOURCES test_polymer.m)
target_compile_options(test_polymer PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_polymer PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME polymer_hw COMMAND test_polymer hw)
set_tests_properties(polymer_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_ultrasound SOURCES test_ultrasound.m)
target_compile_options(test_ultrasound PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_ultrasound PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME ultrasound_hw COMMAND test_ultrasound hw)
set_tests_properties(ultrasound_hw PROPERTIES LABELS hw TIMEOUT 600)

bm_add_test(test_lidar SOURCES test_lidar.m)
target_compile_options(test_lidar PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(test_lidar PRIVATE
  "-framework Metal"
  "-framework Foundation")
add_test(NAME lidar_hw COMMAND test_lidar hw)
set_tests_properties(lidar_hw PROPERTIES LABELS hw TIMEOUT 600)
