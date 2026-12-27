# SPDX-License-Identifier: Apache-2.0
#
# Every Objective-C file of the library and of bm is compiled after a
# precompiled header, so it sees every framework in that header even if it
# imports fewer. That is harmless when the file imports the same set, and was
# checked object for object for the files listed below. A file outside both
# groups fails here until someone compares its object built with and without
# the precompiled header (configure a second tree with
# -DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON and cmp the .o files), then lists it
# below if they match or in BM_PCH_SKIP in CMakeLists.txt if they do not.
#
# Inputs: SOURCE_DIR, and LIB_SOURCES, BM_SOURCES and BM_PCH_SKIP with "|"
# in place of ";".

set(checked
  tools/bm/apple_gpu.m
  tools/bm/apple_ours.m
  tools/bm/cmd_gpu_doorbell.m
  tools/bm/cmd_hetero.m
  tools/bm/vs_astro.m
  tools/bm/vs_bigint.m
  tools/bm/vs_bio.m
  tools/bm/vs_cad.m
  tools/bm/vs_cfd.m
  tools/bm/vs_codec.m
  tools/bm/vs_coding.m
  tools/bm/vs_crypto.m
  tools/bm/vs_dem.m
  tools/bm/vs_eda.m
  tools/bm/vs_eigen.m
  tools/bm/vs_fracture.m
  tools/bm/vs_gbdt.m
  tools/bm/vs_geo.m
  tools/bm/vs_hom.m
  tools/bm/vs_igemm.m
  tools/bm/vs_img.m
  tools/bm/vs_lapack.m
  tools/bm/vs_lattice.m
  tools/bm/vs_lp.m
  tools/bm/vs_nbody.m
  tools/bm/vs_olap.m
  tools/bm/vs_pbr.m
  tools/bm/vs_plasma.m
  tools/bm/vs_poly.m
  tools/bm/vs_qr.m
  tools/bm/vs_rand.m
  tools/bm/vs_sar.m
  tools/bm/vs_sdpa.m
  tools/bm/vs_sph.m
  tools/bm/vs_splat.m
  tools/bm/vs_transport.m
  tools/bm/vs_ultrasound.m
  tools/bm/vs_vmath.m
  tools/bm/vs_wavelet.m
  tools/bm/vs_zk.m
)

foreach(var LIB_SOURCES BM_SOURCES BM_PCH_SKIP)
  string(REPLACE "|" ";" ${var} "${${var}}")
endforeach()

set(failed 0)

foreach(src IN LISTS LIB_SOURCES)
  if(NOT src MATCHES "\\.m$")
    continue()
  endif()
  file(STRINGS "${SOURCE_DIR}/${src}" lines
    REGEX "^#import <(Foundation/Foundation|Metal/Metal)\\.h>")
  list(REMOVE_DUPLICATES lines)
  list(LENGTH lines n)
  if(NOT n EQUAL 2)
    message(SEND_ERROR "${src} does not import both Foundation and Metal, "
      "which the library's precompiled header gives it")
    set(failed 1)
  endif()
endforeach()

file(STRINGS "${SOURCE_DIR}/tools/bm/prefix.h" prefix
  REGEX "^#(define|import) ")
foreach(src IN LISTS BM_SOURCES)
  if(NOT src MATCHES "\\.m$" OR src IN_LIST BM_PCH_SKIP OR src IN_LIST checked)
    continue()
  endif()
  file(STRINGS "${SOURCE_DIR}/${src}" lines REGEX "^#(define|import) ")
  set(seen "")
  foreach(line IN LISTS lines)
    if(line IN_LIST prefix)
      list(APPEND seen "${line}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES seen)
  if(NOT seen STREQUAL prefix)
    list(JOIN seen ", " seen_text)
    message(SEND_ERROR "${src} has only \"${seen_text}\" of "
      "tools/bm/prefix.h; see tests/check_pch_imports.cmake")
    set(failed 1)
  endif()
endforeach()

if(failed)
  message(FATAL_ERROR "precompiled header import check failed")
endif()
