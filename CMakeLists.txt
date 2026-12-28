# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 15.0 CACHE STRING "Minimum macOS version")
endif()

project(baremetal VERSION 0.1.0 LANGUAGES C OBJC)

include(GNUInstallDirs)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

enable_testing()

set(BAREMETAL_WARNINGS -Wall -Wextra -Werror)

# A sanitizer build proves that parsing hostile bytes reads nothing it did not
# check. Pass -DBM_SANITIZE=address to build every target with it.
set(BM_SANITIZE "" CACHE STRING
  "Sanitizer to build everything with, such as address, or empty for none")
if(BM_SANITIZE)
  set(BM_SANITIZE_FLAGS -fsanitize=${BM_SANITIZE} -fno-omit-frame-pointer)
  add_compile_options(${BM_SANITIZE_FLAGS})
  add_link_options(${BM_SANITIZE_FLAGS})
endif()

set(CMAKE_LINK_DEPENDS_NO_SHARED ON CACHE BOOL
  "Do not relink executables when only the shared library they link changed")

# One line per library source file.
set(BAREMETAL_SOURCES
  src/device.m
  src/device_json.c
  src/status.c
  src/archive.c
  src/archive_compile.m
  src/results_json.c
  src/samples.c
  src/corpus.m
  src/patch_test.m
  src/timer_cpu.c
  src/timer_gpu.m
  src/run_policy.c
  src/archive_run.m
  src/clocks.m
  src/powermetrics.c
  src/gpu_dispatch.m
  src/isa/g16.c
  src/isa/segment.c
  src/mem_bandwidth.c
  src/gpu_bandwidth.m
  src/isa/encode.c
  src/isa/disasm.c
  src/gpu_confirm.m
  src/isa/asm.c
  src/gpu_chase.m
  src/gpu_saxpy.m
  src/apple_gap.c
  src/cpu_chase.c
  src/gemm_plan.c
  src/gpu_gemm.m
  src/gpu_submit.m
  src/gpu_chain.m
  src/linalg.c
  src/linalg_pool.c
  src/sgemm_skinny.c
  src/suite.c
  src/sme.c
  src/sme_gemm.c
  src/sme_pool.c
  src/sgemm_hetero.m
  src/sme_hgemm.c
  src/sme_bfgemm.c
  src/sme_igemm.c
  src/sme_dgemm.c
  src/sme_qgemm.c
  src/gpu_qgemm.m
  src/qgemm_hetero.m
  src/gpu_sdpa.m
  src/cpu_mlops.c
  src/gpu_mlops.m
  src/sme_bgemm.c
  src/transformer_w4a16.m
  src/sme_bitnet.c
  src/gpu_bitnet.m
  src/bitnet_hetero.m
  src/llm_w4a16.m
  src/transformer_bitnet.m
  src/llm_bitnet.m
  src/sme_i16gemm.c
  src/gpu_i16gemm.m
  src/i16gemm_hetero.m
  src/moe_w4a16.m
  src/llm_moe_w4a16.m
  src/spec_decode.m
  src/cpu_fft.c
  src/gpu_fft.m
  src/cpu_conv2d.c
  src/gpu_conv2d.m
  src/cpu_sort.c
  src/gpu_sort.m
  src/cpu_lapack.c
  src/gpu_lapack.m
  src/cpu_sparse.c
  src/gpu_sparse.m
  src/cpu_vmath.c
  src/gpu_vmath.m
  src/cpu_qr.c
  src/gpu_qr.m
  src/cpu_knn.c
  src/gpu_knn.m
  src/cpu_eigen.c
  src/gpu_eigen.m
  src/cpu_ssm.c
  src/gpu_ssm.m
  src/cpu_img.c
  src/gpu_img.m
  src/cpu_dsp.c
  src/gpu_dsp.m
  src/cpu_train.c
  src/gpu_train.m
  src/cpu_solver.c
  src/gpu_solver.m
  src/cpu_rand.c
  src/gpu_rand.m
  src/cpu_grid3d.c
  src/gpu_grid3d.m
  src/cpu_graph.c
  src/gpu_graph.m
  src/cpu_nbody.c
  src/gpu_nbody.m
  src/cpu_cluster.c
  src/gpu_cluster.m
  src/cpu_geom.c
  src/gpu_geom.m
  src/cpu_opt.c
  src/gpu_opt.m
  src/cpu_codec.c
  src/gpu_codec.m
  src/cpu_olap.c
  src/gpu_olap.m
  src/cpu_tensor.c
  src/gpu_tensor.m
  src/cpu_bio.c
  src/gpu_bio.m
  src/cpu_crypto.c
  src/gpu_crypto.m
  src/cpu_splat.c
  src/gpu_splat.m
  src/cpu_cfd.c
  src/gpu_cfd.m
  src/cpu_zk.c
  src/gpu_zk.m
  src/cpu_gbdt.c
  src/gpu_gbdt.m
  src/cpu_ot.c
  src/gpu_ot.m
  src/cpu_seq.c
  src/gpu_seq.m
  src/cpu_fem.c
  src/gpu_fem.m
  src/cpu_tomo.c
  src/gpu_tomo.m
  src/cpu_mcmc.c
  src/gpu_mcmc.m
  src/cpu_em.c
  src/gpu_em.m
  src/cpu_qsim.c
  src/gpu_qsim.m
  src/cpu_fin.c
  src/gpu_fin.m
  src/cpu_robotics.c
  src/gpu_robotics.m
  src/cpu_slam.c
  src/gpu_slam.m
  src/cpu_wavelet.c
  src/gpu_wavelet.m
  src/cpu_ode.c
  src/gpu_ode.m
  src/cpu_rf.c
  src/gpu_rf.m
  src/cpu_gp.c
  src/gpu_gp.m
  src/cpu_mesh.c
  src/gpu_mesh.m
  src/cpu_gnn.c
  src/gpu_gnn.m
  src/cpu_vision.c
  src/gpu_vision.m
  src/cpu_comm.c
  src/gpu_comm.m
  src/cpu_spectral.c
  src/gpu_spectral.m
  src/cpu_sph.c
  src/gpu_sph.m
  src/cpu_mpm.c
  src/gpu_mpm.m
  src/cpu_astro.c
  src/gpu_astro.m
  src/cpu_chem.c
  src/gpu_chem.m
  src/cpu_geo.c
  src/gpu_geo.m
  src/cpu_plasma.c
  src/gpu_plasma.m
  src/cpu_lp.c
  src/gpu_lp.m
  src/cpu_transport.c
  src/gpu_transport.m
  src/cpu_mhd.c
  src/gpu_mhd.m
  src/cpu_sar.c
  src/gpu_sar.m
  src/cpu_optics.c
  src/gpu_optics.m
  src/cpu_dg.c
  src/gpu_dg.m
  src/cpu_bem.c
  src/gpu_bem.m
  src/cpu_gfd.c
  src/gpu_gfd.m
  src/cpu_circuit.c
  src/gpu_circuit.m
  src/cpu_lattice.c
  src/gpu_lattice.m
  src/cpu_voronoi.c
  src/gpu_voronoi.m
  src/cpu_tns.c
  src/gpu_tns.m
  src/cpu_bigint.c
  src/gpu_bigint.m
  src/cpu_coding.c
  src/gpu_coding.m
  src/cpu_dss.c
  src/gpu_dss.m
  src/cpu_hom.c
  src/gpu_hom.m
  src/cpu_pbr.c
  src/gpu_pbr.m
  src/cpu_comb.c
  src/gpu_comb.m
  src/cpu_dem.c
  src/gpu_dem.m
  src/cpu_poly.c
  src/gpu_poly.m
  src/cpu_cad.c
  src/gpu_cad.m
  src/cpu_mol.c
  src/gpu_mol.m
  src/cpu_nufft.c
  src/gpu_nufft.m
  src/cpu_eda.c
  src/gpu_eda.m
  src/cpu_tda.c
  src/gpu_tda.m
  src/cpu_phylo.c
  src/gpu_phylo.m
  src/cpu_terrain.c
  src/gpu_terrain.m
  src/cpu_power.c
  src/gpu_power.m
  src/cpu_ts.c
  src/gpu_ts.m
  src/cpu_ctrl.c
  src/gpu_ctrl.m
  src/cpu_neuro.c
  src/gpu_neuro.m
  src/cpu_thermo.c
  src/gpu_thermo.m
  src/cpu_stat.c
  src/gpu_stat.m
  src/cpu_mat.c
  src/gpu_mat.m
  src/cpu_gnss.c
  src/gpu_gnss.m
  src/cpu_pgm.c
  src/gpu_pgm.m
  src/cpu_porous.c
  src/gpu_porous.m
  src/cpu_semi.c
  src/gpu_semi.m
  src/cpu_acoustics.c
  src/gpu_acoustics.m
  src/cpu_nuclear.c
  src/gpu_nuclear.m
  src/cpu_aero.c
  src/gpu_aero.m
  src/cpu_gr.c
  src/gpu_gr.m
  src/cpu_battery.c
  src/gpu_battery.m
  src/cpu_econ.c
  src/gpu_econ.m
  src/cpu_biomed.c
  src/gpu_biomed.m
  src/cpu_geodyn.c
  src/gpu_geodyn.m
  src/cpu_mech.c
  src/gpu_mech.m
  src/cpu_mag.c
  src/gpu_mag.m
  src/cpu_hydro.c
  src/gpu_hydro.m
  src/cpu_photonics.c
  src/gpu_photonics.m
  src/cpu_condmat.c
  src/gpu_condmat.m
  src/cpu_combust.c
  src/gpu_combust.m
  src/cpu_fracture.c
  src/gpu_fracture.m
  src/cpu_cosmo.c
  src/gpu_cosmo.m
  src/cpu_game.c
  src/gpu_game.m
  src/cpu_xray.c
  src/gpu_xray.m
  src/cpu_polymer.c
  src/gpu_polymer.m
  src/cpu_ultrasound.c
  src/gpu_ultrasound.m
  src/cpu_lidar.c
  src/gpu_lidar.m
)

# One line per tool source file. Each subcommand adds its own cmd_<name>.c.
set(BM_SOURCES
  tools/bm/main.c
  tools/bm/cmd_archive.c
  tools/bm/cmd_gpu.c
  tools/bm/cmd_gpu_patch.c
  tools/bm/cmd_timer.c
  tools/bm/cmd_clocks.c
  tools/bm/cmd_gpu_dispatch.c
  tools/bm/cmd_gpu_isa.c
  tools/bm/cmd_mem.c
  tools/bm/cmd_gpu_disasm.c
  tools/bm/cmd_gpu_asm.c
  tools/bm/cmd_gpu_cache.c
  tools/bm/cmd_gpu_saxpy.c
  tools/bm/cmd_apple.c
  tools/bm/apple_gpu.m
  tools/bm/apple_cpu.c
  tools/bm/cmd_cpu.c
  tools/bm/sme_peak.c
  tools/bm/apple_ours.m
  tools/bm/cmd_vs.c
  tools/bm/vs_cpu.c
  tools/bm/vs_run.c
  tools/bm/cmd_run.c
  tools/bm/vs_gpu.m
  tools/bm/cmd_hetero.m
  tools/bm/cmd_gpu_doorbell.m
  tools/bm/vs_igemm.m
  tools/bm/vs_qgemm.m
  tools/bm/vs_sdpa.m
  tools/bm/vs_mlops.m
  tools/bm/vs_bgemm.m
  tools/bm/vs_transformer.m
  tools/bm/vs_bitnet.m
  tools/bm/vs_llm.m
  tools/bm/vs_transformer_bitnet.m
  tools/bm/vs_llm_bitnet.m
  tools/bm/vs_i16gemm.m
  tools/bm/vs_moe.m
  tools/bm/vs_llm_moe.m
  tools/bm/vs_spec_decode.m
  tools/bm/vs_fft.m
  tools/bm/vs_conv2d.m
  tools/bm/vs_sort.m
  tools/bm/vs_lapack.m
  tools/bm/vs_sparse.m
  tools/bm/vs_vmath.m
  tools/bm/vs_qr.m
  tools/bm/vs_knn.m
  tools/bm/vs_eigen.m
  tools/bm/vs_ssm.m
  tools/bm/vs_img.m
  tools/bm/vs_dsp.m
  tools/bm/vs_train.m
  tools/bm/vs_solver.m
  tools/bm/vs_rand.m
  tools/bm/vs_grid3d.m
  tools/bm/vs_graph.m
  tools/bm/vs_nbody.m
  tools/bm/vs_cluster.m
  tools/bm/vs_geom.m
  tools/bm/vs_opt.m
  tools/bm/vs_codec.m
  tools/bm/vs_olap.m
  tools/bm/vs_tensor.m
  tools/bm/vs_bio.m
  tools/bm/vs_crypto.m
  tools/bm/vs_splat.m
  tools/bm/vs_cfd.m
  tools/bm/vs_zk.m
  tools/bm/vs_gbdt.m
  tools/bm/vs_ot.m
  tools/bm/vs_seq.m
  tools/bm/vs_fem.m
  tools/bm/vs_tomo.m
  tools/bm/vs_mcmc.m
  tools/bm/vs_em.m
  tools/bm/vs_qsim.m
  tools/bm/vs_fin.m
  tools/bm/vs_robotics.m
  tools/bm/vs_slam.m
  tools/bm/vs_wavelet.m
  tools/bm/vs_ode.m
  tools/bm/vs_rf.m
  tools/bm/vs_gp.m
  tools/bm/vs_mesh.m
  tools/bm/vs_gnn.m
  tools/bm/vs_vision.m
  tools/bm/vs_comm.m
  tools/bm/vs_spectral.m
  tools/bm/vs_sph.m
  tools/bm/vs_mpm.m
  tools/bm/vs_astro.m
  tools/bm/vs_chem.m
  tools/bm/vs_geo.m
  tools/bm/vs_plasma.m
  tools/bm/vs_lp.m
  tools/bm/vs_transport.m
  tools/bm/vs_mhd.m
  tools/bm/vs_sar.m
  tools/bm/vs_optics.m
  tools/bm/vs_dg.m
  tools/bm/vs_bem.m
  tools/bm/vs_gfd.m
  tools/bm/vs_circuit.m
  tools/bm/vs_lattice.m
  tools/bm/vs_voronoi.m
  tools/bm/vs_tns.m
  tools/bm/vs_bigint.m
  tools/bm/vs_coding.m
  tools/bm/vs_dss.m
  tools/bm/vs_hom.m
  tools/bm/vs_pbr.m
  tools/bm/vs_comb.m
  tools/bm/vs_dem.m
  tools/bm/vs_poly.m
  tools/bm/vs_cad.m
  tools/bm/vs_mol.m
  tools/bm/vs_nufft.m
  tools/bm/vs_eda.m
  tools/bm/vs_tda.m
  tools/bm/vs_phylo.m
  tools/bm/vs_terrain.m
  tools/bm/vs_power.m
  tools/bm/vs_ts.m
  tools/bm/vs_ctrl.m
  tools/bm/vs_neuro.m
  tools/bm/vs_thermo.m
  tools/bm/vs_stat.m
  tools/bm/vs_mat.m
  tools/bm/vs_gnss.m
  tools/bm/vs_pgm.m
  tools/bm/vs_porous.m
  tools/bm/vs_semi.m
  tools/bm/vs_acoustics.m
  tools/bm/vs_nuclear.m
  tools/bm/vs_aero.m
  tools/bm/vs_gr.m
  tools/bm/vs_battery.m
  tools/bm/vs_econ.m
  tools/bm/vs_biomed.m
  tools/bm/vs_geodyn.m
  tools/bm/vs_mech.m
  tools/bm/vs_mag.m
  tools/bm/vs_hydro.m
  tools/bm/vs_photonics.m
  tools/bm/vs_condmat.m
  tools/bm/vs_combust.m
  tools/bm/vs_fracture.m
  tools/bm/vs_cosmo.m
  tools/bm/vs_game.m
  tools/bm/vs_xray.m
  tools/bm/vs_polymer.m
  tools/bm/vs_ultrasound.m
  tools/bm/vs_lidar.m
)

# Streaming-mode code needs the M4's SME2. -mcpu=apple-m4 enables it only
# inside streaming functions; an -march with +sme2 would also emit SVE in
# normal mode, which this CPU does not run.
set_source_files_properties(src/sme.c src/sme_gemm.c src/sme_hgemm.c
  src/sme_bfgemm.c src/sme_igemm.c src/sme_dgemm.c src/sme_qgemm.c
  src/sme_bgemm.c src/sme_bitnet.c src/sme_i16gemm.c src/cpu_conv2d.c
  src/cpu_lapack.c src/cpu_sparse.c src/cpu_qr.c src/cpu_knn.c
  src/cpu_eigen.c src/cpu_ssm.c src/cpu_cluster.c src/cpu_opt.c
  src/cpu_tensor.c src/cpu_crypto.c src/cpu_ot.c
  tools/bm/sme_peak.c
  PROPERTIES COMPILE_OPTIONS -mcpu=apple-m4)

add_library(baremetal SHARED ${BAREMETAL_SOURCES})
set_target_properties(baremetal PROPERTIES
  VERSION 0.1.0
  SOVERSION 0)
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
# Every Objective-C file of the library starts with these two imports, and
# parsing them is about half of each file's compile. C files get no precompiled
# header, so the streaming-mode sources keep their own flags untouched.
target_precompile_headers(baremetal PRIVATE
  "$<$<COMPILE_LANGUAGE:OBJC>:<Foundation/Foundation.h$<ANGLE-R>>"
  "$<$<COMPILE_LANGUAGE:OBJC>:<Metal/Metal.h$<ANGLE-R>>")

add_executable(bm ${BM_SOURCES})
# A command whose logic is one source file of the library rather than of the
# tool reads that file's header, which stays out of the installed tree.
target_include_directories(bm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(bm PRIVATE ${BAREMETAL_WARNINGS})
target_link_libraries(bm PRIVATE baremetal)
# Apple's own libraries are what bm apple measures, so only the tool links
# them, never the library.
target_compile_options(bm PRIVATE $<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>)
target_link_libraries(bm PRIVATE
  "-framework Foundation"
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalPerformanceShadersGraph"
  "-framework Accelerate"
  compression)
# A file that imports less than the prefix still sees all of it. These three
# would compile differently on the Apple side that bm vs times, so they parse
# their own imports: the extra framework declarations change the code of the
# first two, and the third calls the cblas_sgemm that Accelerate declares
# without ACCELERATE_NEW_LAPACK. tests/check_pch_imports.cmake holds the rule
# for files added later.
set(BM_PCH_SKIP
  tools/bm/vs_comb.m
  tools/bm/vs_solver.m
  tools/bm/vs_voronoi.m)
target_precompile_headers(bm PRIVATE
  "$<$<COMPILE_LANGUAGE:OBJC>:${CMAKE_CURRENT_SOURCE_DIR}/tools/bm/prefix.h>")
set_source_files_properties(${BM_PCH_SKIP} PROPERTIES
  SKIP_PRECOMPILE_HEADERS ON)
set_target_properties(bm PROPERTIES
  INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")

# bm run records git describe of the build it ran. The header is rewritten at
# build time, and only when the description changed, so a commit made after
# configuring still shows and an unchanged tree rebuilds nothing.
set(BM_DESCRIBE_DIR ${CMAKE_CURRENT_BINARY_DIR}/describe)
file(WRITE ${BM_DESCRIBE_DIR}/describe.cmake [=[
execute_process(COMMAND git -C "${SOURCE_DIR}" describe --always --dirty
  OUTPUT_VARIABLE describe OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE failed ERROR_QUIET)
if(failed OR describe STREQUAL "")
  set(describe "unknown")
endif()
set(text "#define BM_GIT_DESCRIBE \"${describe}\"\n")
set(old "")
if(EXISTS "${OUT}")
  file(READ "${OUT}" old)
endif()
if(NOT "${old}" STREQUAL "${text}")
  file(WRITE "${OUT}" "${text}")
endif()
]=])
add_custom_target(bm_describe
  COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
    -DOUT=${BM_DESCRIBE_DIR}/bm_describe.h -P ${BM_DESCRIBE_DIR}/describe.cmake
  BYPRODUCTS ${BM_DESCRIBE_DIR}/bm_describe.h
  VERBATIM)
add_dependencies(bm bm_describe)
target_include_directories(bm PRIVATE ${BM_DESCRIBE_DIR})

add_subdirectory(tests)

include(CMakePackageConfigHelpers)

install(TARGETS baremetal bm
  EXPORT baremetalTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/baremetal DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT baremetalTargets
  NAMESPACE baremetal::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/baremetal)

configure_package_config_file(cmake/baremetalConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/baremetalConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/baremetal)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/baremetalConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/baremetalConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/baremetalConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/baremetal)
