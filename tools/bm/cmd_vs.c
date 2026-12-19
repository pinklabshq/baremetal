// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "json_write.h"
#include "vs.h"

#include <baremetal/bandwidth.h>
#include <baremetal/device.h>
#include <baremetal/linalg.h>
#include <baremetal/results.h>
#include <baremetal/timing.h>

const char cmd_vs_summary[] =
    "time Apple's library and ours head to head on the same inputs";

typedef struct vs_case {
    const char *name;
    const char *base;
    const char *ours;
    const char *sizes;
    const char *quick;
    vs_prepare prepare;
} vs_case;

#define STREAM_SIZES "16 1024 65536 1048576 16777216 67108864"
#define SPLIT_SIZES                                                            \
    "16384 32768 65536 131072 262144 524288 1048576 2097152 4194304"
#define HETERO_SIZES                                                          \
    "2048x2048x2048 4096x4096x4096 4097x4097x4097 8192x8192x8192"
#define SKINNY_SIZES                                                           \
    "4096x3x4096 8x4096x4096 4096x4096x17 4096x1x4096 4096x4096x1 "            \
    "16x1024x1024"
#define CHAIN_SIZES "1024 65536 1048576"
// jobs x values a job: the batches a caller with many small problems has.
#define BATCH_SIZES "2x4096 8x4096 64x4096 1024x4096 64x65536"
#define SQUARE_SIZES                                                           \
    "256x256x256 1000x1000x1000 1024x1024x1024 2048x2048x2048 4096x4096x4096 "  \
    "4097x4097x4097 8192x8192x8192"
#define IGEMM_SIZES                                                            \
    "256x256x256 512x512x512 1024x1024x1024 2048x2048x2048 4096x4096x4096 "    \
    "4097x4097x4097 8192x8192x8192"
#define DGEMM_SIZES                                                            \
    "256x256x256 512x512x512 1000x1000x1000 1024x1024x1024 1500x1500x1500 "    \
    "2048x2048x2048 3072x3072x3072 4096x4096x4096 4097x4097x4097"
#define QGEMM_SIZES                                                            \
    "1x4096x4096 1x14336x4096 8x4096x4096 128x4096x4096 512x4096x4096 "        \
    "2048x4096x4096 4096x4096x4096"
#define QGEMM_HETERO_SIZES                                                     \
    "1x4096x4096 8x4096x4096 512x4096x4096 2048x4096x4096 4096x4096x4096 "     \
    "2048x14336x4096"
#define SDPA_PREFILL_SIZES                                                     \
    "16x512x64 32x1024x128 32x2048x128 32x4096x128 32x2049x128"
#define SDPA_GQA_SIZES "32x1024x128 32x2048x128 32x4096x128"
#define SDPA_DECODE_SIZES "32x1024x128 32x4096x128 32x8192x128 32x16384x128"
#define SDPA_PAGED_SIZES                                                       \
    "32x4096x128 32x16384x128 32x32768x128 32x65536x128 32x131072x128"
#define SDPA_PAGED_BATCH_SIZES "8x4096x128 16x4096x128 8x8192x128"
#define MLOPS_RMS_GPU_SIZES                                                    \
    "1x4096 32x4096 512x4096 2048x4096 4096x4096 4096x8192"
#define MLOPS_SOFTMAX_GPU_SIZES                                                \
    "1x32000 1x128256 32x4096 1024x4096 4096x4096 64x32000"
#define MLOPS_ROPE_GPU_SIZES                                                   \
    "32x1x128 32x512x128 32x2048x128 32x4096x128"
#define MLOPS_SWIGLU_GPU_SIZES                                                 \
    "1x14336 32x14336 512x14336 2048x14336 4096x14336"
#define MLOPS_RMS_CPU_SIZES                                                    \
    "1x4096 32x4096 512x4096 2048x4096 4096x4096"
#define MLOPS_SOFTMAX_CPU_SIZES                                                \
    "1x32000 1x128256 32x4096 1024x4096 4096x4096"
#define BGEMM_SIZES                                                            \
    "256x256x1024 1024x1024x1024 2048x2048x2048 4096x4096x4096 "               \
    "4097x4097x4096 4096x4096x16384 16x65536x1024 1024x65536x1024"
#define HAMMING_SIZES                                                          \
    "256x256x1024 1024x1024x1024 2048x2048x2048 4096x4096x4096 "               \
    "4096x4096x16384 16x65536x1024 1024x65536x1024"
#define TRANSFORMER_DECODE_SIZES "1x1024 1x4096 1x8192 8x1024 8x4096"
#define TRANSFORMER_PREFILL_SIZES "128x128 512x512 1024x1024 2048x2048"
#define BITNET_GPU_SIZES                                                       \
    "1x4096x4096 1x14336x4096 1x4096x14336 8x4096x4096 128x4096x4096 "         \
    "512x4096x4096 2048x4096x4096 4096x4096x4096 4097x4097x4096"
#define BITNET_SME_SIZES                                                       \
    "1x4096x4096 1x14336x4096 128x4096x4096 512x4096x4096 2048x4096x4096 "     \
    "4096x4096x4096 4097x4097x4096"
#define BITNET_SME_A4_SIZES                                                    \
    "1x4096x4096 1x14336x4096 128x4096x4096 512x4096x4096 2048x4096x4096 "     \
    "4096x4096x4096 4097x4097x4096 4096x4096x16384"
#define BITNET_HETERO_SIZES                                                    \
    "1x4096x4096 1x14336x4096 8x4096x4096 128x4096x4096 512x4096x4096 "        \
    "2048x2048x2048 2048x4096x4096 4096x4096x4096 2048x14336x4096 "            \
    "4096x14336x4096"
#define LLM_DECODE_SIZES "1x512 1x1024 1x4096 8x1024"
#define LLM_PREFILL_SIZES "128x128 512x512 1024x1024"
#define LLM_PAGED_DECODE_SIZES "1x1024 1x4096 1x16384 1x32768"
#define LLM_BATCH_DECODE_SIZES "4x4096 8x4096 16x4096 8x8192"
#define I16GEMM_SIZES                                                          \
    "256x256x256 512x512x512 1024x1024x1024 2048x2048x2048 4096x4096x4096 "    \
    "4097x4097x4097"
#define I16GEMM_HETERO_SIZES                                                   \
    "256x256x256 512x512x512 1024x1024x1024 2048x2048x2048 4096x4096x4096 "    \
    "4097x4097x4097 8192x8192x8192"
#define MOE_QWEN3_DECODE_SIZES "1 4 8 16"
#define MOE_QWEN3_PREFILL_SIZES "64 256 512 1024"
#define MOE_MIXTRAL_DECODE_SIZES "1 4 8"
#define MOE_MIXTRAL_PREFILL_SIZES "64 256 512"
#define TRANSFORMER_MOE_DECODE_SIZES "1x1024 1x4096 8x1024"
#define LLM_MOE_QWEN3_DECODE_SIZES "1x512 1x1024 1x4096 8x1024"
#define LLM_MOE_QWEN3_PREFILL_SIZES "64x64 256x256 512x512"
#define LLM_SPEC_DECODE_SIZES "4x1024 4x4096 6x1024 6x4096"
#define LLM_SPEC_PAGED_SIZES "4x1024 4x4096 6x4096"
#define FFT_CPU_1D_SIZES                                                       \
    "1x4096 1x65536 1x1048576 64x4096 256x4096 64x16384"
#define FFT_GPU_1D_SIZES                                                       \
    "1x65536 1x1048576 1x4194304 64x4096 256x4096 1024x4096 256x16384"
#define FFT_GPU_R2C_SIZES                                                      \
    "1x131072 1x2097152 256x4096 1024x4096 256x16384"
#define FFT_GPU_2D_SIZES                                                       \
    "256x256 512x512 1024x1024 2048x2048 4096x4096"
#define FFT_HETERO_SIZES                                                       \
    "1024x4096 2048x4096 512x16384 16x512x512 8x1024x1024"
#define CONV2D_GPU_F16_SIZES                                                   \
    "1x56x64 1x28x128 1x14x256 1x64x320 1x32x640 8x56x64 8x28x128 4x64x320"
#define CONV2D_GPU_F32_SIZES                                                   \
    "1x56x64 1x28x128 1x14x256 1x64x320 8x56x64 4x64x320"
#define CONV2D_DW_F16_SIZES                                                    \
    "1x56x96 1x28x192 1x14x384 1x7x768 8x56x96 8x28x192"
#define CONV2D_CPU_F32_SIZES                                                   \
    "1x56x64 1x28x128 1x14x256 1x64x320 4x56x64 4x28x128"
#define CONV2D_HETERO_F16_SIZES                                                \
    "4x64x320 8x56x64 8x28x128 8x14x256 4x32x640 16x28x256"
#define SORT_CPU_SIZES "65536 1048576 4194304 16777216 33554432"
#define SORT_GPU_SIZES "1048576 4194304 16777216 33554432 67108864"
#define SORT_ARGSORT_SIZES "1048576 4194304 16777216 33554432"
#define SORT_SCAN_SIZES "1048576 4194304 16777216 33554432 67108864"
#define SORT_TOPK_SIZES                                                        \
    "1x128256x64 8x128256x64 32x128256x64 64x65536x32 1x16777216x64 "          \
    "16x131072x128"
#define SORT_HETERO_SIZES                                                      \
    "16777216 33554432 64x1048576 32x128256x64 64x131072x64"
#define LAPACK_CPU_POTRF_F64_SIZES "256 512 1024 2048 4096"
#define LAPACK_CPU_GETRF_F64_SIZES "256 512 1024 2048 4096"
#define LAPACK_CPU_TRSM_F64_SIZES                                              \
    "512x512 1024x1024 2048x2048 4096x4096 2048x512 512x2048"
#define LAPACK_GPU_TRSM_F32_SIZES                                              \
    "512x512 1024x1024 2048x2048 4096x4096 2048x512"
#define LAPACK_HETERO_POTRF_F32_SIZES "512 1024 2048 4096 6144"
#define LAPACK_HETERO_GETRF_F32_SIZES "512 1024 2048 4096 6144"
#define SPARSE_CPU_SPMV_F64_SIZES                                              \
    "4096x4096x16 16384x16384x32 65536x65536x32 131072x131072x32 "             \
    "32768x32768x64 65536x65536x64"
#define SPARSE_GPU_SPMV_F32_SIZES                                              \
    "16384x16384x32 65536x65536x32 131072x131072x64 262144x262144x32 "         \
    "65536x65536x64"
#define SPARSE_GPU_CSR_F32_SIZES                                               \
    "4096x128x4096 4096x256x4096 8192x128x8192 16384x64x16384 16384x128x16384"
#define SPARSE_GPU_BSR_F16_SIZES                                               \
    "2048x2048x2048 4096x4096x4096 4096x1024x4096 4096x256x4096 8192x512x8192"
#define SPARSE_CPU_BSR_F32_SIZES                                               \
    "1024x1024x1024 2048x2048x2048 4096x4096x4096 4096x1024x4096 4096x256x4096"
#define SPARSE_HETERO_BSR_F16_SIZES                                            \
    "2048x2048x2048 4096x4096x4096 4096x2048x4096 8192x2048x8192 8192x4096x8192"
#define VMATH_CPU_F64_SIZES "65536 262144 1048576 4194304 16777216"
#define VMATH_GPU_EXP_F32_SIZES "262144 1048576 4194304 16777216 67108864"
#define VMATH_GPU_SINCOS_F32_SIZES "262144 1048576 4194304 16777216 33554432"
#define VMATH_GPU_ERF_F32_SIZES "262144 1048576 4194304 16777216 67108864"
#define VMATH_HETERO_POW_F32_SIZES "1048576 4194304 16777216 33554432 67108864"
#define QR_CPU_GEQRF_F64_SIZES                                                 \
    "512x512 1024x1024 2048x2048 3072x3072 4096x4096 4096x1024"
#define QR_CPU_TSQR_F64_SIZES                                                  \
    "65536x64 131072x64 131072x128 262144x64 524288x32"
#define QR_CPU_GELS_F64_SIZES                                                  \
    "1024x512x64 2048x1024x128 4096x2048x128 4096x1024x256 65536x64x32"
#define QR_GPU_GEQRF_F32_SIZES                                                 \
    "1024x1024 2048x2048 3072x3072 4096x4096 6144x6144"
#define QR_GPU_TSQR_F32_SIZES                                                  \
    "65536x64 131072x64 131072x128 262144x64 524288x64"
#define QR_HETERO_F32_SIZES                                                    \
    "2048x2048 3072x3072 4096x4096 6144x6144 8192x4096"
#define KNN_CPU_L2_F32_SIZES                                                   \
    "1x65536x768x16 16x65536x768x16 64x131072x768x16 256x131072x768x16 "       \
    "1x262144x1536x16"
#define KNN_GPU_F16_SIZES                                                      \
    "1x262144x1536x16 16x262144x1536x16 64x262144x1024x32 256x262144x768x16 "  \
    "512x262144x768x16"
#define KNN_GPU_L2_F32_SIZES                                                   \
    "1x131072x768x16 16x131072x768x16 64x131072x768x32 256x131072x768x16 "     \
    "256x262144x384x16"
#define KNN_HETERO_F16_SIZES                                                   \
    "64x262144x1536x16 256x262144x1024x16 512x262144x1024x32 "                 \
    "256x524288x768x16 512x524288x768x16"
#define EIGEN_CPU_SYEVD_F64_SIZES "512 1024 1536 2048 3072"
#define EIGEN_CPU_GESVD_F64_SIZES                                              \
    "512x512 1024x1024 2048x2048 4096x1024 8192x512"
#define EIGEN_GPU_SYEVD_F32_SIZES "1024 2048 3072 4096"
#define EIGEN_HETERO_SYEVD_F32_SIZES "1024 2048 3072 4096 5120"
#define EIGEN_HETERO_GESVD_F32_SIZES                                           \
    "1024x1024 2048x2048 3072x3072 4096x1024 8192x1024"
#define EIGEN_HETERO_RSVD_F32_SIZES                                            \
    "2048x2048x64 4096x4096x64 4096x4096x128 8192x4096x64 8192x8192x128"
#define SSM_STEP_F16_SIZES                                                     \
    "1x80x64x128 4x80x64x128 16x80x64x128 32x64x64x128 1x128x64x128"
#define SSM_GPU_SSD_F16_SIZES                                                  \
    "1x512x64x64 1x2048x64x64 1x4096x64x64 2x2048x80x64 1x4096x64x128"
#define SSM_GPU_SSD_F32_SIZES                                                  \
    "1x512x64x64 1x2048x64x64 1x4096x64x64 2x2048x64x64"
#define SSM_CPU_SSD_F32_SIZES                                                  \
    "1x512x32x64 1x2048x64x64 1x4096x64x64 2x2048x64x64"
#define SSM_CONV1D_F16_SIZES                                                   \
    "1x2048x5120x4 1x4096x5120x4 4x2048x4096x4 1x4096x8192x4"
#define SSM_HETERO_SSD_F16_SIZES                                               \
    "1x2048x64x64 1x4096x64x64 2x4096x64x64 2x2048x80x64 1x4096x64x128"
#define IMG_GPU_GAUSS_U8_SIZES                                                 \
    "1080x1920x5 2160x3840x5 2160x3840x11 4320x7680x5"
#define IMG_GPU_BILAT_U8_SIZES                                                 \
    "1080x1920x4 2160x3840x4 2160x3840x7 4320x7680x4"
#define IMG_GPU_RESIZE_F32_SIZES                                               \
    "2160x3840x1080x1920 1080x1920x2160x3840 4320x7680x2160x3840 "             \
    "2160x3840x1440x2560"
#define IMG_CPU_GAUSS_F32_SIZES                                                \
    "512x512x5 1080x1920x5 2160x3840x5 2160x3840x11"
#define IMG_HETERO_HIST_U8_SIZES "1080x1920 2160x3840 4320x7680 6000x8000"
#define IMG_HETERO_GAUSS_F32_SIZES                                             \
    "2160x3840x5 2160x3840x11 4320x7680x5 4320x7680x11"
#define TRAIN_GPU_XENT_F16_SIZES                                               \
    "64x128256 256x128256 512x128256 1024x32000"
#define TRAIN_GPU_ADAMW_F32_SIZES "1048576 8388608 33554432 67108864"
#define TRAIN_HETERO_ADAMW_F32_SIZES "8388608 16777216 33554432 67108864"
#define TRAIN_GPU_SDPA_BWD_F16_SIZES                                           \
    "8x512x128 8x1024x128 8x2048x128 4x4096x64"
#define TRAIN_GPU_RMSNORM_BWD_F16_SIZES                                        \
    "1024x4096 4096x4096 4096x8192 8192x4096"
#define TRAIN_GPU_SWIGLU_BWD_F16_SIZES                                         \
    "1024x14336 2048x14336 4096x14336 4096x8192"
#define GRID3D_GPU_FFT3D_F32_SIZES                                             \
    "64x64x64 128x128x128 64x128x256 256x256x256"
#define GRID3D_GPU_STENCIL7_F32_SIZES                                          \
    "128x128x128 256x256x256 128x256x512 384x384x384"
#define GRID3D_HETERO_STENCIL7_F32_SIZES                                       \
    "256x256x256 128x256x512 384x384x384 512x512x256"
#define GRID3D_GPU_STENCIL27_F32_SIZES                                         \
    "128x128x128 256x256x256 128x256x512 384x384x384"
#define GRID3D_GPU_WAVE3D_F32_SIZES                                            \
    "128x128x128x8 256x256x256x8 256x256x256x16 384x384x384x4"
#define GRID3D_GPU_DWCONV3D_F32_SIZES                                          \
    "16x64x64x64 32x64x64x64 16x128x128x128 8x128x256x256"
#define NBODY_GPU_DIRECT_F32_SIZES "4096 8192 16384 32768"
#define NBODY_HETERO_DIRECT_F32_SIZES "8192 16384 32768 65536"
#define NBODY_CPU_DIRECT_F64_SIZES "1024 2048 4096 8192"
#define NBODY_GPU_VERLET_F32_SIZES "4096x10 8192x10 16384x4 16384x8"
#define NBODY_GPU_LJ_F32_SIZES "16384 65536 131072 262144"
#define NBODY_HETERO_LJ_F32_SIZES "65536 131072 262144 524288"
#define OPT_GPU_KALMAN_F32_SIZES                                               \
    "256x16x8x128 1024x16x8x128 2048x16x8x256 1024x32x16x128"
#define OPT_HETERO_KALMAN_F32_SIZES                                            \
    "1024x16x8x256 4096x16x8x256 2048x32x16x128 4096x32x16x128"
#define OPT_GPU_QP_F32_SIZES "256x32x64 1024x32x64 1024x64x128 2048x64x128"
#define OPT_HETERO_QP_F32_SIZES                                                \
    "1024x64x128 2048x64x128 4096x64x128 1024x128x256"
#define OPT_CPU_NNLS_F64_SIZES "512x128x16 1024x256x32 2048x512x32 4096x512x16"
#define OPT_GPU_LBFGSB_F32_SIZES "16384x128 65536x128 65536x256 131072x256"
#define OLAP_GPU_FILTER_F32_SIZES "4194304 16777216 33554432 67108864"
#define OLAP_GPU_GROUP_AGG_F32_SIZES                                           \
    "4194304x256 16777216x1024 33554432x4096 16777216x65536"
#define OLAP_HETERO_GROUP_AGG_F32_SIZES                                        \
    "16777216x1024 33554432x4096 67108864x4096 33554432x65536"
#define OLAP_GPU_HASH_JOIN_U32_SIZES                                           \
    "1048576x4194304 2097152x16777216 4194304x33554432 1048576x33554432"
#define OLAP_HETERO_HASH_JOIN_U32_SIZES                                        \
    "2097152x16777216 4194304x33554432 4194304x67108864 8388608x33554432"
#define OLAP_HETERO_FILTER_AGG_F32_SIZES "8388608 16777216 33554432 67108864"
#define TENSOR_GPU_PERMUTE_F32_SIZES                                           \
    "64x32x64x128 32x16x128x128 16x64x128x64 64x16x256x64"
#define TENSOR_GPU_BMM_F32_SIZES                                               \
    "64x256x256x256 128x128x128x128 32x512x512x512 256x64x64x64"
#define TENSOR_HETERO_BMM_F32_SIZES                                            \
    "64x512x512x512 128x256x256x256 256x256x256x256 32x1024x1024x1024"
#define TENSOR_CPU_BMM_F64_SIZES                                               \
    "32x256x256x256 64x128x128x128 16x512x512x512 128x128x128x128"
#define TENSOR_GPU_MTTKRP_F32_SIZES                                            \
    "128x128x128x64 256x128x128x64 256x256x128x64 256x256x256x32"
#define TENSOR_HETERO_TTM_F32_SIZES                                            \
    "64x128x128x64 128x128x128x64 128x256x128x64 64x256x256x64"
#define BIO_GPU_SW_DNA_SIZES                                                   \
    "4096x150x150 16384x150x150 32768x256x256 16384x512x512"
#define BIO_HETERO_SW_DNA_SIZES                                                \
    "16384x256x256 32768x256x256 65536x256x256 32768x512x512"
#define BIO_GPU_MYERS_ED_SIZES                                                 \
    "16384x128x128 65536x128x128 65536x256x256 131072x256x256"
#define BIO_HETERO_MYERS_ED_SIZES                                              \
    "65536x256x256 131072x256x256 262144x256x256 131072x512x512"
#define BIO_HETERO_MINIMIZERS_SIZES                                            \
    "16777216x15x21 33554432x15x21 67108864x15x21 67108864x11x31"
#define BIO_HETERO_FM_SEARCH_SIZES                                             \
    "1048576x1000000x32 4194304x1000000x32 4194304x4000000x64 "                \
    "8388608x4000000x32"
#define CRYPTO_CPU_AES_GCM_SIZES "1048576 16777216 67108864 268435456"
#define CRYPTO_HETERO_CHACHA_SIZES "4194304 16777216 67108864 268435456"
#define CRYPTO_GPU_SHA_BATCH_SIZES                                             \
    "65536x64 262144x256 524288x256 1048576x128"
#define CRYPTO_HETERO_MERKLE_SIZES                                             \
    "65536x256 262144x256 1048576x64 1048576x256"
#define CRYPTO_HETERO_NTT_KYBER_SIZES "16384 65536 262144 1048576"
#define CRYPTO_HETERO_NTT_U32_SIZES                                            \
    "4096x1024 16384x1024 16384x4096 65536x2048"
#define SPLAT_PROJECT_SIZES "262144 524288 1048576 2097152"
#define SPLAT_BIN_SORT_SIZES "262144 524288 1048576 2097152"
#define SPLAT_RASTER_SIZES                                                     \
    "100000x1280x720 250000x1280x720 500000x1920x1080 1000000x1920x1080"
#define CFD_LBM_SIZES "64x64x64 128x128x64 128x128x128 256x128x128"
#define CFD_ADVECT_SIZES "64x64x64 128x128x64 128x128x128 256x128x128"
#define CFD_POISSON_MG_SIZES "64x64x64 128x128x64 128x128x128 256x128x128"
#define CFD_DIV_PROJ_SIZES "64x64x64 128x128x128 256x128x128 256x256x128"
#define CFD_NS_STEP_SIZES "64x64x64 128x128x64 128x128x128 256x128x128"
#define ZK_FR_MUL_SIZES "262144 1048576 4194304 8388608"
#define ZK_FR_INV_SIZES "65536 262144 1048576 4194304"
#define ZK_NTT_SIZES "16384 65536 262144 1048576"
#define ZK_MSM_SIZES "16384 65536 262144 1048576"
#define ZK_MERKLE_SIZES "16384 65536 262144 1048576"
#define GBDT_HIST_SIZES "262144x64 524288x64 1048576x64 1048576x128"
#define GBDT_QUANTIZE_SIZES "262144x64 524288x64 1048576x64 1048576x128"
#define GBDT_TRAIN_SIZES                                                       \
    "131072x32x6x20 262144x64x6x20 524288x64x6x20 1048576x64x6x10"
#define GBDT_PREDICT_SIZES                                                     \
    "262144x64x6x100 524288x64x6x100 1048576x64x6x100 1048576x64x8x100"
#define OT_GPU_SINKHORN_SIZES                                                  \
    "2048x2048x64 4096x4096x64 8192x8192x64 16384x16384x64"
#define OT_HETERO_SINKHORN_SIZES                                               \
    "4096x4096x64 8192x8192x64 8192x8192x128 16384x16384x64"
#define OT_GPU_BARYCENTRIC_SIZES                                               \
    "4096x4096x64 8192x8192x64 8192x8192x128 16384x16384x64"
#define OT_GPU_DENSE_SIZES "1024x1024 2048x2048 4096x4096 8192x8192"
#define OT_HETERO_SW2_SIZES                                                    \
    "16384x64x128 65536x64x128 131072x64x128 262144x64x128"
#define OT_GPU_AUCTION_SIZES "256x256 512x512 1024x1024 2048x2048"
#define SEQ_GPU_CTC_SIZES                                                      \
    "32x256x64x64 64x512x128x128 32x512x256x1024 64x256x64x4096"
#define SEQ_HETERO_CTC_SIZES                                                   \
    "64x512x128x128 128x512x128x256 64x512x128x1024 64x256x64x4096"
#define SEQ_GPU_SDTW_SIZES                                                     \
    "64x256x256x16 128x256x256x32 64x512x512x32 32x1024x1024x16"
#define SEQ_HETERO_SDTW_SIZES                                                  \
    "128x256x256x32 64x512x512x32 128x512x512x16 32x1024x1024x32"
#define SEQ_GPU_CRF_VIT_SIZES                                                  \
    "64x512x32 128x512x64 64x1024x64 64x512x128"
#define SEQ_HETERO_BEAM_SIZES                                                  \
    "64x256x1024x8 128x256x2048x8 64x512x4096x8 64x256x8192x16"
#define FEM_GPU_NH_SIZES "32x32x32 48x48x48 64x64x64 80x80x80"
#define FEM_HETERO_NH_SIZES "48x48x48 64x64x64 80x80x80 96x96x96"
#define FEM_GPU_STIFF_SIZES "32x32x32 48x48x48 64x64x64 80x80x80"
#define FEM_HETERO_STIFF_SIZES "48x48x48 64x64x64 80x80x80 96x96x96"
#define FEM_GPU_PCG_SIZES "24x24x24 32x32x32 48x48x48 64x64x64"
#define FEM_GPU_EXPLICIT_SIZES                                                 \
    "32x32x32x16 48x48x48x16 64x64x64x16 80x80x80x8"
#define TOMO_GPU_RADON2D_SIZES                                                 \
    "512x512x360 1024x1024x720 1024x1024x1024 2048x2048x1024"
#define TOMO_GPU_FBP2D_SIZES                                                   \
    "512x512x360 1024x1024x720 1024x1024x1024 2048x2048x1024"
#define TOMO_GPU_SIRT2D_SIZES                                                  \
    "256x256x180x20 512x512x360x20 1024x1024x512x10 1024x1024x720x10"
#define TOMO_GPU_FDK3D_SIZES                                                   \
    "128x128x128x180 256x256x256x360 384x384x384x360 512x512x256x360"
#define TOMO_HETERO_FDK3D_SIZES                                                \
    "256x256x256x360 384x384x384x360 512x512x256x360 512x512x512x360"
#define TOMO_GPU_TV3D_SIZES                                                    \
    "128x128x128x20 192x192x192x20 256x256x256x20 384x384x256x15"
#define MCMC_GPU_HMC_MVN_SIZES                                                 \
    "2048x64x32x16 4096x64x32x16 4096x128x32x16 8192x128x32x16"
#define MCMC_HETERO_LOGREG_SIZES                                               \
    "512x64x4096x10 1024x64x4096x10 1024x128x4096x10 2048x128x4096x10"
#define MCMC_HETERO_NUTS_SIZES                                                 \
    "1024x32x16x6 2048x64x16x6 4096x64x16x6 4096x128x16x6"
#define MCMC_GPU_SVGD_SIZES                                                    \
    "2048x64x20 4096x64x20 8192x64x15 8192x128x15"
#define MCMC_GPU_PT_MALA_SIZES                                                 \
    "256x16x64x64 512x16x64x64 512x32x64x64 1024x16x128x64"
#define MCMC_HETERO_DIAG_SIZES                                                 \
    "64x4096x64 64x4096x256 128x4096x256 128x8192x256"
#define EM_GPU_YEE_SIZES                                                       \
    "64x64x64x16 128x128x128x16 192x192x128x8 256x192x128x8"
#define EM_HETERO_YEE_SIZES                                                    \
    "96x96x96x1 128x128x128x1 192x192x128x1 256x192x128x1"
#define EM_GPU_CPML_SIZES                                                      \
    "64x64x64x16 128x128x128x16 192x192x128x8 256x192x128x8"
#define EM_GPU_ADE_SIZES                                                       \
    "64x64x64x16 128x128x128x16 192x192x128x8 256x192x128x8"
#define EM_GPU_DFT_SIZES                                                       \
    "128x128x64x16 256x256x32x16 256x256x64x8 512x256x32x8"
#define EM_HETERO_POYNTING_SIZES                                               \
    "128x128x64 256x256x32 256x256x64 512x256x64"
#define QSIM_GPU_GATE2Q_SIZES "20 22 24 25"
#define QSIM_GPU_CIRCUIT_SIZES "18x12 20x12 22x12 24x8"
#define QSIM_HETERO_CIRCUIT_SIZES "20x12 22x12 24x8 25x6"
#define QSIM_GPU_QFT_SIZES "18 20 22 24"
#define QSIM_HETERO_PAULI_SIZES "18x64 20x64 22x64 24x32"
#define QSIM_GPU_ADJOINT_SIZES "16x8 18x8 20x8 22x6"
#define FIN_HETERO_BSM_SIZES "1048576 4194304 8388608 16777216"
#define FIN_GPU_IV_SIZES "524288 2097152 4194304 8388608"
#define FIN_GPU_PDE1D_SIZES "256x256x200 512x256x200 1024x256x200 1024x512x200"
#define FIN_GPU_HESTON_SIZES                                                   \
    "16x128x64x100 32x128x64x100 64x128x64x100 64x256x64x100"
#define FIN_GPU_LSM_SIZES "65536x50 131072x50 262144x50 524288x50"
#define FIN_HETERO_VAR_SIZES "262144x64 524288x64 1048576x64 1048576x128"
#define ROBOTICS_HETERO_RNEA_SIZES "4096x12 16384x18 32768x18 32768x28"
#define ROBOTICS_GPU_CRBA_SIZES "2048x12 8192x18 16384x18 16384x28"
#define ROBOTICS_GPU_ABA_SIZES "4096x12 16384x18 32768x18 32768x28"
#define ROBOTICS_HETERO_ABA_SIZES "8192x18 16384x18 32768x18 32768x28"
#define ROBOTICS_GPU_CONTACT_SIZES                                             \
    "1024x12x20 4096x12x20 8192x18x16 16384x18x16"
#define ROBOTICS_GPU_ILQR_SIZES                                                \
    "256x12x4x40 512x16x6x50 1024x16x6x50 2048x24x8x40"
#define SLAM_HETERO_IMU_SIZES "4096x50 8192x100 16384x100 32768x100"
#define SLAM_GPU_REPROJ_SIZES "262144 1048576 2097152 4194304"
#define SLAM_HETERO_REPROJ_SIZES "524288 1048576 2097152 4194304"
#define SLAM_GPU_BA_SIZES                                                      \
    "128x8192x131072 256x16384x262144 512x32768x524288 1024x65536x1048576"
#define SLAM_HETERO_BA_SIZES                                                   \
    "256x16384x262144 512x32768x524288 1024x65536x1048576 2048x131072x2097152"
#define SLAM_GPU_PGO_SIZES "2048x8192 8192x32768 16384x65536 32768x131072"
#define WAVELET_HETERO_1D_SIZES "4096x4096 8192x4096 16384x4096 4096x16384"
#define WAVELET_GPU_2D_SIZES "1024x1024 2048x2048 4096x4096 8192x4096"
#define WAVELET_HETERO_2D_BATCH_SIZES                                          \
    "16x1024x1024 32x1024x1024 64x1024x1024 16x2048x2048"
#define WAVELET_HETERO_3D_SIZES "128x128x128 256x256x128 256x256x256 512x256x256"
#define WAVELET_GPU_DENOISE_SIZES "1024x1024 2048x2048 4096x4096 8192x4096"
#define WAVELET_GPU_CSMRI_SIZES "256x256x40 512x512x40 1024x1024x30 16x256x256x30"
#define ODE_GPU_KEPLER_SIZES "16384 65536 131072 262144"
#define ODE_HETERO_LORENZ_SIZES "32768 65536 131072 262144"
#define ODE_GPU_ROBERTSON_SIZES "4096 16384 65536 131072"
#define ODE_GPU_STIFF_CHAIN_SIZES "4096x16 8192x16 16384x16 8192x32"
#define ODE_GPU_ADJOINT_SIZES "1024x64x32 2048x64x32 4096x64x32 2048x128x32"
#define ODE_HETERO_SDE_SIZES "65536x100 131072x100 262144x100 524288x100"
#define RF_HETERO_PC_SIZES "1024x1024 4096x1024 4096x4096 8192x4096"
#define RF_GPU_RD_SIZES "16x256x1024 32x256x1024 16x512x2048 32x512x2048"
#define RF_GPU_CFAR_SIZES "16x512x1024 32x512x2048 64x512x2048 32x1024x2048"
#define RF_HETERO_DAS_SIZES "64x65536 128x65536 128x262144 256x262144"
#define RF_GPU_MVDR_SIZES "256x16x360 512x32x360 1024x32x720 512x64x720"
#define RF_GPU_MUSIC_SIZES "256x16x360 512x16x720 512x32x360 1024x32x720"
#define GP_HETERO_KERNEL_SIZES                                                 \
    "2048x2048x32 4096x4096x32 8192x8192x32 8192x8192x64"
#define GP_HETERO_MVM_SIZES                                                    \
    "16384x32x16 32768x32x16 65536x32x16 32768x64x32"
#define GP_GPU_FIT_SIZES "1024x16 2048x32 4096x32 6144x32"
#define GP_HETERO_SGPR_SIZES                                                   \
    "65536x256x16 131072x256x32 262144x256x32 262144x512x16"
#define GP_GPU_CG_SIZES "8192x32x8 16384x32x8 32768x32x8 32768x64x4"
#define GP_HETERO_ACQ_SIZES "524288x1 2097152x1 65536x8 262144x8"
#define MESH_HETERO_CURV_SIZES "65536 163842 655362 1048576"
#define MESH_HETERO_SPMV_SIZES "65536 163842 655362 1048576"
#define MESH_GPU_TAUBIN_SIZES "65536x20 163842x20 655362x20 655362x40"
#define MESH_GPU_IMPLICIT_SIZES "40962x50 163842x50 163842x100 655362x50"
#define MESH_GPU_GEODESIC_SIZES "10242 40962 163842 655362"
#define MESH_GPU_ARAP_SIZES "10242x10 40962x10 163842x10 163842x20"
#define GNN_HETERO_SPMM_SIZES                                                  \
    "65536x1048576x64 65536x1048576x128 131072x2097152x64 131072x2097152x128"
#define GNN_GPU_SAGE_SIZES                                                     \
    "32768x524288x128 65536x1048576x128 65536x1048576x256 131072x2097152x128"
#define GNN_GPU_GATV2_FWD_SIZES                                                \
    "16384x262144x8x32 32768x524288x8x32 65536x1048576x4x64 "                  \
    "65536x1048576x8x32"
#define GNN_GPU_GATV2_BWD_SIZES                                                \
    "8192x131072x8x32 16384x262144x8x32 32768x524288x4x64 32768x524288x8x32"
#define GNN_HETERO_SDDMM_SIZES                                                 \
    "32768x1048576x8x32 65536x2097152x8x32 65536x2097152x8x64 "                \
    "131072x4194304x8x32"
#define GNN_GPU_EDGE_SOFTMAX_SIZES                                             \
    "32768x1048576x8 65536x2097152x8 131072x4194304x8 131072x4194304x16"
#define VISION_HETERO_LK_SIZES                                                 \
    "1024x1024x4096 1920x1080x8192 1920x1080x32768 3840x2160x65536"
#define VISION_GPU_TVL1_SIZES "640x480 1280x720 1920x1080 2560x1440"
#define VISION_GPU_SGM_SIZES                                                   \
    "640x480x64 1280x720x64 1280x720x128 1920x1080x128"
#define VISION_HETERO_SGM_SIZES                                                \
    "4x640x480x64 8x640x480x64 4x1280x720x64 4x1280x720x128"
#define VISION_HETERO_RANSAC_H_SIZES                                           \
    "4096x4096 8192x8192 16384x16384 32768x16384"
#define VISION_HETERO_RANSAC_F_SIZES                                           \
    "4096x4096 8192x8192 16384x16384 32768x16384"
#define COMM_HETERO_OFDM_SIZES "256x1024 512x2048 1024x4096 2048x4096"
#define COMM_HETERO_QAM_SIZES "1048576x6 4194304x6 1048576x8 4194304x8"
#define COMM_GPU_MIMO_SIZES "32768x4x4 16384x8x8 65536x8x8 16384x16x16"
#define COMM_HETERO_MIMO_SIZES "65536x4x4 32768x8x8 131072x8x8 32768x16x16"
#define COMM_HETERO_LDPC_SIZES "256x64x15 512x128x15 1024x128x20 1024x256x20"
#define COMM_HETERO_POLAR_SIZES "1024x256x4 4096x256x4 2048x512x4 4096x1024x8"
#define SPECTRAL_HETERO_CHEB1D_SIZES                                           \
    "2048x1024 4096x1024 4096x2048 8192x2048"
#define SPECTRAL_HETERO_POISSON2D_SIZES "32x256 16x512 64x512 16x1024"
#define SPECTRAL_GPU_NS2D_SIZES "256x20 512x20 1024x10 2048x4"
#define SPECTRAL_GPU_NLS2D_SIZES "256x20 512x20 1024x10 2048x4"
#define SPECTRAL_HETERO_KS1D_SIZES                                             \
    "512x512x50 1024x1024x50 2048x1024x50 2048x2048x25"
#define SPECTRAL_GPU_CHEB_POISSON2D_SIZES "256 512 1024 2048"
#define SPH_GPU_GRID_SIZES "65536 262144 524288 1048576"
#define SPH_HETERO_DENSITY_SIZES "65536 262144 524288 1048576"
#define SPH_HETERO_FORCES_SIZES "65536 262144 524288 1048576"
#define SPH_GPU_WCSPH_SIZES "32768x4 65536x4 131072x4 262144x2"
#define SPH_GPU_DFSPH_SIZES "32768x1 65536x1 131072x1 262144x1"
#define SPH_HETERO_QUERY_SIZES "65536x64 131072x64 262144x64 524288x64"
#define MPM_HETERO_CONS_SIZES "262144 1048576 2097152 4194304"
#define MPM_GPU_P2G_SIZES "262144x64 1048576x64 2097152x128 4194304x128"
#define MPM_HETERO_G2P_SIZES "262144x64 1048576x64 2097152x128 4194304x128"
#define MPM_HETERO_GRID_SIZES "64 96 128 192"
#define MPM_GPU_STEP_SIZES                                                     \
    "262144x64x8 524288x64x8 1048576x128x8 2097152x128x8"
#define ASTRO_HETERO_KEPLER_SIZES "65536 262144 524288 1048576"
#define ASTRO_HETERO_PROPAGATE_SIZES "4096x256 16384x256 32768x256 65536x128"
#define ASTRO_GPU_PROPAGATE_SIZES "4096x512 16384x512 32768x512 65536x256"
#define ASTRO_HETERO_LAMBERT_SIZES "65536 262144 524288 1048576"
#define ASTRO_GPU_CONJUNCTION_SIZES "256x16384 512x32768 1024x32768 2048x65536"
#define ASTRO_GPU_BATCH_OD_SIZES "256x64 1024x64 4096x64 8192x64"
#define CHEM_HETERO_1E_SIZES "64 128 256 512"
#define CHEM_HETERO_ERI_SIZES "262144 1048576 4194304 8388608"
#define CHEM_HETERO_FOCK_SIZES "64 128 256 384"
#define CHEM_GPU_FOCK_SIZES "64 128 256 384"
#define CHEM_GPU_SCF_SIZES "32x15 64x15 128x15 192x15"
#define CHEM_HETERO_DFT_SIZES "32768x64 65536x128 131072x128 262144x128"
#define GEO_GPU_ACOUSTIC_SIZES                                                 \
    "64x64x64x16 96x96x96x16 128x128x128x16 160x160x160x12"
#define GEO_GPU_ELASTIC_SIZES                                                  \
    "48x48x48x16 64x64x64x16 96x96x96x12 128x128x128x8"
#define GEO_GPU_RTM_SIZES "48x48x48x16 64x64x64x16 80x80x80x16 96x96x96x12"
#define GEO_GPU_EIKONAL_SIZES "48x48x48 64x64x64 96x96x96 128x128x128"
#define GEO_HETERO_KIRCHHOFF_SIZES                                             \
    "32x32x64x256 48x48x64x512 64x64x64x1024 64x64x96x2048"
#define GEO_HETERO_ACOUSTIC_SHOTS_SIZES                                        \
    "4x64x64x64x8 8x64x64x64x8 4x96x96x96x8 8x96x96x96x8"
#define PLASMA_PARTICLE_SIZES "262144 1048576 4194304 8388608"
#define PLASMA_STEP_SIZES "262144x4 1048576x4 4194304x4 8388608x2"
#define LP_HETERO_CONE_SIZES "262144 1048576 4194304 8388608"
#define LP_GPU_EQUIL_SIZES "16384x16 65536x16 131072x16 262144x16"
#define LP_GPU_PDLP_SIZES "4096x256 16384x256 65536x256 131072x128"
#define LP_GPU_QP_SIZES "4096x128 16384x128 65536x128 131072x64"
#define LP_GPU_SOCP_SIZES "4096x128 16384x128 32768x128 65536x128"
#define LP_HETERO_BATCH_PDLP_SIZES                                             \
    "32x1024x128 64x1024x128 128x1024x128 64x2048x128"
#define TRANSPORT_RAY_SIZES "262144x64 1048576x64 2097152x64 4194304x64"
#define TRANSPORT_MC_SIZES "131072x64 524288x64 1048576x64 2097152x64"
#define TRANSPORT_KEFF_SIZES "65536x8 131072x8 262144x8 524288x4"
#define TRANSPORT_SN_SIZES                                                     \
    "32x32x32x24 48x48x48x24 64x64x64x24 64x64x64x80"
#define TRANSPORT_FLD_SIZES "32x32x32x8 48x48x48x8 64x64x64x8 96x96x96x4"
#define MHD_HETERO_HLLC_SIZES "262144 1048576 4194304 8388608"
#define MHD_HETERO_HLLD_SIZES "262144 1048576 4194304 8388608"
#define MHD_HETERO_RECON_SIZES "32x32x32 48x48x48 64x64x64 96x96x96"
#define MHD_GPU_EULER_SIZES "32x32x32x8 48x48x48x8 64x64x64x8 96x96x96x4"
#define MHD_GPU_MHD_SIZES "32x32x32x8 48x48x48x8 64x64x64x6 80x80x80x4"
#define MHD_HETERO_ENSEMBLE_SIZES                                              \
    "4x32x32x32x4 8x32x32x32x4 4x48x48x48x4 8x48x48x48x4"
#define SAR_HETERO_RC_SIZES "1024x1024 2048x1024 2048x2048 4096x2048"
#define SAR_BP_SIZES "256x256x256 512x512x256 512x512x512 1024x1024x256"
#define SAR_GPU_OK_SIZES "512x512 1024x1024 2048x1024 2048x2048"
#define SAR_GPU_PGA_SIZES "512x512x6 1024x1024x6 2048x1024x6 2048x2048x6"
#define SAR_HETERO_INSAR_SIZES "512x512 1024x1024 2048x1024 2048x2048"
#define OPTICS_PROP_SIZES "8x256x256 16x256x256 8x512x512 16x512x512"
#define OPTICS_PR_SIZES "4x256x256x32 8x256x256x32 4x512x512x32 8x512x512x32"
#define OPTICS_EPIE_SIZES                                                      \
    "64x128x128x16 128x128x128x16 64x256x256x16 128x256x256x16"
#define OPTICS_RT_SIZES "262144x8 1048576x8 2097152x12 4194304x12"
#define OPTICS_ZERN_SIZES                                                      \
    "8x256x256x36 16x256x256x36 8x512x512x36 16x512x512x36"
#define DG_ELEM_P_SIZES "4096x4 8192x4 16384x4 8192x6"
#define DG_SIPG_SIZES "512x3x32 1024x3x32 2048x3x32 1024x4x32"
#define DG_ACOUSTIC_SIZES "1024x3x16 2048x3x16 4096x3x16 1024x5x16"
#define DG_EULER_SIZES "512x3x16 1024x3x16 2048x3x16 1024x4x16"
#define BEM_ASM_SIZES "2048 4096 6144 8192"
#define BEM_MV_SIZES "8192 16384 32768 65536"
#define BEM_FMM_SIZES "16384 32768 65536 131072"
#define BEM_SOLVE_SIZES "2048x30 4096x30 8192x30 16384x30"
#define BEM_EVAL_SIZES "16384x8192 32768x16384 65536x16384 65536x32768"
#define GFD_SHT_SIZES "256x16 512x16 512x32 1024x8"
#define GFD_SWE_SIZES "128x8 256x8 256x16 512x4"
#define GFD_SEMILAG_SIZES                                                      \
    "64x128x128x4 64x256x256x4 128x256x256x2 128x256x256x4"
#define GFD_BAROCLINIC_SIZES                                                   \
    "32x128x128x8 32x256x256x8 64x256x256x4 64x256x256x8"
#define GFD_LETKF_SIZES "8192x32x64 16384x32x64 32768x32x64 16384x64x64"
#define CIRCUIT_DEV_EVAL_SIZES "262144 1048576 4194304 8388608"
#define CIRCUIT_DC_SOLVE_SIZES "4096x16 8192x24 16384x16 8192x32"
#define CIRCUIT_TRANSIENT_SIZES "2048x16x32 4096x16x32 4096x24x24 2048x32x24"
#define CIRCUIT_AC_SWEEP_SIZES "256x128x16 512x128x24 256x256x24 256x128x32"
#define CIRCUIT_PDN_SOLVE_SIZES                                                \
    "256x256x120 512x512x120 768x768x120 1024x1024x120"
#define LATTICE_ISING_SIZES                                                    \
    "64x64x64x16 64x64x64x32 128x128x64x16 128x128x128x8"
#define LATTICE_HEIS_SIZES "32x32x32x16 64x64x64x8 64x64x64x16 64x64x64x32"
#define LATTICE_SU2_SIZES                                                      \
    "16x16x16x16x4 16x16x16x32x4 24x24x24x24x4 32x32x32x32x2"
#define LATTICE_SU3_SIZES                                                      \
    "12x12x12x12x2 16x16x16x16x2 16x16x16x32x2 24x24x24x24x2"
#define LATTICE_SU2B_SIZES                                                     \
    "12x12x12x12x16 12x12x12x12x32 16x16x16x16x8 16x16x16x16x16"
#define LATTICE_WILSON_SIZES "16x16x16x16 16x16x16x32 24x24x24x24 32x32x32x32"

// One line per case. A case on another device brings its own prepare.
static const vs_case cases[] = {
    {"vadd", "vDSP_vadd or vDSP_vsma", "bm_vadd", STREAM_SIZES, "1024",
     vs_cpu_prepare},
    {"sdot", "cblas_sdot or vDSP_dotpr", "bm_sdot", STREAM_SIZES, "1024",
     vs_cpu_prepare},
    {"saxpy", "cblas_saxpy or catlas_saxpby", "bm_saxpy", STREAM_SIZES, "1024",
     vs_cpu_prepare},
    {"sgemm.skinny",
     "cblas_sgemm, vDSP_mmul, or for N, M or K of 1 cblas_sgemv or "
     "cblas_sger",
     "bm_sgemm_skinny", SKINNY_SIZES, "64x3x64", vs_cpu_prepare},
    // The NEON loops against the pool, which is the one case the dispatcher
    // would otherwise hide: both of its sides stay on bm_neon_*.
    {"split.vadd", "bm_neon_vadd 1 thread", "bm_neon_vadd split", SPLIT_SIZES,
     "65536", vs_cpu_prepare},
    {"split.sdot", "bm_neon_sdot 1 thread", "bm_neon_sdot split", SPLIT_SIZES,
     "65536", vs_cpu_prepare},
    {"split.saxpy", "bm_neon_saxpy 1 thread", "bm_neon_saxpy split", SPLIT_SIZES,
     "65536", vs_cpu_prepare},
    // The same jobs again on the streaming-mode kernels, at the same sizes. A
    // run of `vadd neon.vadd sme.vadd` puts the dispatched routine, both of its
    // engines and Accelerate in one table.
    {"sme.vadd", "vDSP_vadd or vDSP_vsma", "bm_sme_vadd", STREAM_SIZES, "1024",
     vs_cpu_prepare},
    {"sme.sdot", "cblas_sdot or vDSP_dotpr", "bm_sme_sdot", STREAM_SIZES,
     "1024", vs_cpu_prepare},
    {"sme.saxpy", "cblas_saxpy or catlas_saxpby", "bm_sme_saxpy", STREAM_SIZES,
     "1024", vs_cpu_prepare},
    {"sme.sgemm.skinny",
     "cblas_sgemm, vDSP_mmul, or for N, M or K of 1 cblas_sgemv or "
     "cblas_sger",
     "bm_sme_sgemm", SKINNY_SIZES, "64x3x64", vs_cpu_prepare},
    // Whole products, square and near square, where neither operand is small
    // enough to be skinny: the shape Accelerate's own GEMM is built for.
    {"sme.sgemm",
     "cblas_sgemm or vDSP_mmul", "bm_sme_sgemm", SQUARE_SIZES,
     "256x256x256", vs_cpu_prepare},
    // The same jobs on the NEON loops alone, with no dispatch, so a run of
    // `vadd neon.vadd sme.vadd` has all three in one table.
    {"neon.vadd", "vDSP_vadd or vDSP_vsma", "bm_neon_vadd", STREAM_SIZES,
     "1024", vs_cpu_prepare},
    {"neon.sdot", "cblas_sdot or vDSP_dotpr", "bm_neon_sdot", STREAM_SIZES,
     "1024", vs_cpu_prepare},
    {"neon.saxpy", "cblas_saxpy or catlas_saxpby", "bm_neon_saxpy", STREAM_SIZES,
     "1024", vs_cpu_prepare},
    {"neon.sgemm.skinny",
     "cblas_sgemm, vDSP_mmul, or for N, M or K of 1 cblas_sgemv or "
     "cblas_sger",
     "bm_neon_sgemm_skinny", SKINNY_SIZES, "64x3x64", vs_cpu_prepare},
    // GPU cases. A sample is one call, timed from the clock before it to the
    // return of its wait, so the launch a caller pays for is in it.
    {"gpu.tiny", "MPSGraph add or MPSMatrixSum", "one own kernel", "1", "1",
     vs_gpu_prepare},
    {"gpu.chain.16", "MPSGraph", "own fused kernel", CHAIN_SIZES, "65536",
     vs_gpu_prepare},
    {"gpu.chain.16.encode", "own kernel per op", "own fused kernel",
     CHAIN_SIZES, "65536", vs_gpu_prepare},
    // The same chain over many jobs at once: ours one dispatch for the whole
    // batch, Apple's its graph on one batched tensor or run once a job.
    {"gpu.chain.batch",
     "the fastest of MPSGraph on a batched tensor at its default level and at "
     "Level0, MPSGraph run once a job, and our kernel with one dispatch an op",
     "one batched kernel", BATCH_SIZES, "64x4096", vs_gpu_prepare},
    // One whole product, cut by rows across the GPU and the CPU at once.
    {"gemm.hetero.f32",
     "the fastest of MPSMatrixMultiplication, MPSGraph at Level1 and at Level0, "
     "and cblas_sgemm",
     "bm_sgemm_hetero", HETERO_SIZES, "512x512x512", vs_gpu_prepare},
    {"gemm.hetero.f16",
     "the fastest of MPSMatrixMultiplication, MPSGraph at Level1 and at Level0",
     "bm_hgemm_hetero", HETERO_SIZES, "512x512x512", vs_gpu_prepare},
    {"gemm.hetero.bf16",
     "the fastest of MPSGraph at Level1 and at Level0, and Accelerate "
     "BNNSMatMul",
     "bm_bfgemm_hetero", HETERO_SIZES, "512x512x512", vs_gpu_prepare},
    // CPU SME2 int8 GEMM (SMOPA int8 x int8 -> int32 -> float32) against GPU
    // MPSMatrixMultiplication (int8 -> float32).
    {"sme.igemm",
     "MPSMatrixMultiplication (int8 -> float32)",
     "bm_sme_igemm_f32", IGEMM_SIZES, "256x256x256", vs_igemm_prepare},
    {"sme.dgemm",
     "cblas_dgemm, vDSP_mmulD, or for N, M or K of 1 cblas_dgemv or cblas_dger",
     "bm_sme_dgemm", DGEMM_SIZES, "256x256x256", vs_cpu_prepare},
    // Standalone custom Metal GPU int8 GEMM against GPU MPSMatrixMultiplication.
    {"gpu.igemm",
     "MPSMatrixMultiplication (int8 -> float32)",
     "bm_gemm_i8_f32", IGEMM_SIZES, "256x256x256", vs_gpu_igemm_prepare},
    // Whole-machine int8 GEMM (Metal GPU int8 + CPU SME2 SMOPA) against GPU
    // MPSMatrixMultiplication.
    {"gemm.hetero.i8",
     "MPSMatrixMultiplication (int8 -> float32)",
     "bm_igemm_f32_hetero", HETERO_SIZES, "512x512x512",
     vs_hetero_igemm_prepare},
    // Blockwise 4-bit quantized W4A16 GEMM/GEMV against Apple's fastest
    // MPSGraph dequantizeTensor(UInt4) + matmul.
    {"gpu.w4a16",
     "fastest of MPSGraph dequantizeTensor(UInt4) + matmul (Level1/Level0)",
     "bm_gpu_qgemm", QGEMM_SIZES, "64x128x128", vs_qgemm_prepare},
    {"sme.w4a16",
     "fastest of MPSGraph dequantizeTensor(UInt4) + matmul (Level1/Level0)",
     "bm_sme_qgemm_w4a16", QGEMM_SIZES, "64x128x128", vs_qgemm_prepare},
    {"gemm.hetero.w4a16",
     "fastest of MPSGraph dequantizeTensor(UInt4) + matmul (Level1/Level0)",
     "bm_qgemm_hetero", QGEMM_HETERO_SIZES, "64x128x128", vs_qgemm_prepare},
    // Fused Metal GPU scaled dot-product attention (FlashAttention and
    // split-KV FlashDecoding) against Apple's fastest MPSGraph SDPA path.
    {"gpu.sdpa.f16",
     "the fastest of MPSGraph SDPA at Level1, Level0, and compiled executable",
     "bm_sdpa", SDPA_PREFILL_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.causal.f16",
     "the fastest of MPSGraph causal SDPA (descriptor or mask) at Level1, "
     "Level0, and compiled executable",
     "bm_sdpa", SDPA_PREFILL_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.gqa.f16",
     "the fastest of MPSGraph GQA causal SDPA (4D, 5D, broadcast, executable) "
     "at Level1 and Level0",
     "bm_sdpa", SDPA_GQA_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.decode.f16",
     "the fastest of MPSGraph GQA decode SDPA (4D, 5D, broadcast, executable) "
     "at Level1 and Level0",
     "bm_sdpa", SDPA_DECODE_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.paged.f16",
     "the fastest of MPSGraph paged gather + SDPA (g2d/gnd at L1, L0, exec)",
     "bm_sdpa_paged", SDPA_PAGED_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.kv8.f16",
     "the fastest of MPSGraph Int8 dequantizeTensor + gather + SDPA "
     "(dq+gather/gather+dq at L1, L0, exec)",
     "bm_sdpa_paged (kv8)", SDPA_PAGED_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.kv4.f16",
     "the fastest of MPSGraph UInt4 dequantizeTensor + gather + SDPA "
     "(g2d/gnd at L1, L0, exec)",
     "bm_sdpa_paged (kv4)", SDPA_PAGED_SIZES, "4x64x64", vs_sdpa_prepare},
    {"gpu.sdpa.paged.batch.f16",
     "the fastest of MPSGraph batched heterogeneous paged gather + masked SDPA "
     "(g2d/gnd at L1, L0, exec)",
     "bm_sdpa_paged (batch)", SDPA_PAGED_BATCH_SIZES, "2x64x64",
     vs_sdpa_prepare},
    // Fused Transformer elementwise and reduction ops on Metal GPU (FP16) and
    // multi-threaded CPU NEON (FP32) against MPSGraph, MPS, and Accelerate.
    {"gpu.rmsnorm.f16",
     "fastest of MPSGraph RMSNorm and normalizationWithTensor (Level1/Level0)",
     "bm_gpu_rmsnorm", MLOPS_RMS_GPU_SIZES, "16x256", vs_mlops_prepare},
    {"gpu.res_rmsnorm.f16",
     "fastest of MPSGraph Residual+RMSNorm (Level1/Level0)",
     "bm_gpu_res_rmsnorm", MLOPS_RMS_GPU_SIZES, "16x256", vs_mlops_prepare},
    {"gpu.softmax.f16",
     "fastest of MPSGraph softMaxWithTensor (Level1/Level0) and "
     "MPSMatrixSoftMax",
     "bm_gpu_softmax", MLOPS_SOFTMAX_GPU_SIZES, "16x256", vs_mlops_prepare},
    {"gpu.rope.f16",
     "fastest of MPSGraph half-split RoPE (Level1/Level0)",
     "bm_gpu_rope", MLOPS_ROPE_GPU_SIZES, "4x32x64", vs_mlops_prepare},
    {"gpu.swiglu.f16",
     "fastest of MPSGraph SiLU(gate)*up (Level1/Level0)",
     "bm_gpu_swiglu", MLOPS_SWIGLU_GPU_SIZES, "16x256", vs_mlops_prepare},
    {"cpu.rmsnorm.f32",
     "fastest of vDSP_svesq+vDSP and cblas_sdot+vDSP",
     "bm_cpu_rmsnorm", MLOPS_RMS_CPU_SIZES, "16x256", vs_mlops_prepare},
    {"cpu.softmax.f32",
     "fastest of BNNS Softmax and vDSP+vvexpf",
     "bm_cpu_softmax", MLOPS_SOFTMAX_CPU_SIZES, "16x256", vs_mlops_prepare},
    // CPU SME2 1-bit binary GEMM (BMOPA) against Apple's fastest exact bipolar
    // matrix multiply, and binary Hamming distance (BMOPS) against 10-core
    // tiled NEON vcnt popcount on the same packed bit-matrices.
    {"sme.bgemm",
     "the fastest of Accelerate cblas_sgemm, MPSMatrixMultiplication FP16, "
     "and MPSMatrixMultiplication Int8",
     "bm_sme_bgemm_f32", BGEMM_SIZES, "128x128x256", vs_bgemm_prepare},
    {"sme.hamming",
     "10-core multi-threaded tiled NEON vcntq_u8 popcount",
     "bm_sme_hamming", HAMMING_SIZES, "128x128x256", vs_bgemm_prepare},
    // End-to-end quantized W4A16 Llama-3 8B Transformer layer (decode and
    // prefill) against Apple's fastest single-graph MPSGraph quantized layer.
    {"transformer.w4a16.decode",
     "fastest of MPSGraph quantized Llama-3 layer (sep/fused L1/L0/exec)",
     "bm_transformer_w4a16", TRANSFORMER_DECODE_SIZES, "1x128",
     vs_transformer_prepare},
    {"transformer.w4a16.prefill",
     "fastest of MPSGraph quantized Llama-3 layer (sep/fused L1/L0/exec)",
     "bm_transformer_w4a16", TRANSFORMER_PREFILL_SIZES, "16x16",
     vs_transformer_prepare},
    // BitNet b1.58 2-bit ternary GEMM/GEMV (W1.58A8 and W1.58A4) on Metal GPU,
    // CPU SME2, and whole-machine (GPU + CPU SME2) against Apple's fastest
    // exact matmul.
    {"gpu.bitnet",
     "the fastest exact Apple matmul (Accelerate cblas_sgemm, MPS FP16/Int8, "
     "and MPSGraph UInt4)",
     "bm_gpu_bitnet", BITNET_GPU_SIZES, "64x128x128", vs_bitnet_prepare},
    {"sme.bitnet",
     "the fastest exact Apple matmul (Accelerate cblas_sgemm, MPS FP16/Int8, "
     "and MPSGraph UInt4)",
     "bm_sme_bitnet_w158a8_f32", BITNET_SME_SIZES, "64x128x128",
     vs_bitnet_prepare},
    {"sme.bitnet.a4",
     "the fastest exact Apple matmul (Accelerate cblas_sgemm, MPS FP16/Int8, "
     "and MPSGraph UInt4)",
     "bm_sme_bitnet_w158a4_f32", BITNET_SME_A4_SIZES, "64x128x128",
     vs_bitnet_prepare},
    {"gemm.hetero.bitnet",
     "the fastest exact Apple matmul (Accelerate cblas_sgemm, MPS FP16/Int8, "
     "and MPSGraph UInt4)",
     "bm_bitnet_hetero (W1.58A8)", BITNET_HETERO_SIZES, "64x128x128",
     vs_bitnet_prepare},
    {"gemm.hetero.bitnet.a4",
     "the fastest exact Apple matmul (Accelerate cblas_sgemm, MPS FP16/Int8, "
     "and MPSGraph UInt4)",
     "bm_bitnet_hetero (W1.58A4)", BITNET_HETERO_SIZES, "64x128x128",
     vs_bitnet_prepare},
    // Complete 16-layer quantized W4A16 Llama-3.2 1B model (tokens -> 16 layers
    // -> final RMSNorm -> 128k LM head -> logits + argmax) against Apple's
    // fastest 16-layer MPSGraph model.
    {"llm.w4a16.decode",
     "fastest of 16-layer MPSGraph Llama-3.2 1B (full/stacked L1/L0/exec)",
     "bm_llm_w4a16", LLM_DECODE_SIZES, "1x64", vs_llm_prepare},
    {"llm.w4a16.prefill",
     "fastest of 16-layer MPSGraph Llama-3.2 1B (full/stacked L1/L0/exec)",
     "bm_llm_w4a16", LLM_PREFILL_SIZES, "16x16", vs_llm_prepare},
    // Complete 16-layer W4A16 Llama-3.2 1B with paged FP16/Int8/Q4 KV cache
    // and heterogeneous continuous-batching decode against Apple's fastest
    // 16-layer MPSGraph paged/dequant formulations.
    {"llm.w4a16.paged.decode",
     "fastest of 16-layer MPSGraph Llama-3.2 1B paged FP16 (full/stk L1/L0/exec)",
     "bm_llm_w4a16 (paged)", LLM_PAGED_DECODE_SIZES, "1x64", vs_llm_prepare},
    {"llm.w4a16.kv8.decode",
     "fastest of 16-layer MPSGraph Llama-3.2 1B paged Int8 (full/stk L1/L0/exec)",
     "bm_llm_w4a16 (kv8)", LLM_PAGED_DECODE_SIZES, "1x64", vs_llm_prepare},
    {"llm.w4a16.kv4.decode",
     "fastest of 16-layer MPSGraph Llama-3.2 1B paged Q4 (full/stk L1/L0/exec)",
     "bm_llm_w4a16 (kv4)", LLM_PAGED_DECODE_SIZES, "1x64", vs_llm_prepare},
    {"llm.w4a16.batch.decode",
     "fastest of 16-layer MPSGraph Llama-3.2 1B batched Q4 (full/stk L1/L0/exec)",
     "bm_llm_w4a16 (batch)", LLM_BATCH_DECODE_SIZES, "2x64", vs_llm_prepare},
    // End-to-end BitNet b1.58 ternary Llama-3 8B Transformer layer (W1.58A8
    // and W1.58A4, decode and prefill) against Apple's fastest single-graph
    // MPSGraph BitNet b1.58 layer (FP16 and UInt4, L1/L0/exec).
    {"transformer.bitnet.decode",
     "fastest of MPSGraph BitNet b1.58 W1.58A8 layer (f16/u4 L1/L0/exec)",
     "bm_transformer_bitnet (W1.58A8)", TRANSFORMER_DECODE_SIZES, "1x128",
     vs_transformer_bitnet_prepare},
    {"transformer.bitnet.prefill",
     "fastest of MPSGraph BitNet b1.58 W1.58A8 layer (f16/u4 L1/L0/exec)",
     "bm_transformer_bitnet (W1.58A8)", TRANSFORMER_PREFILL_SIZES, "16x16",
     vs_transformer_bitnet_prepare},
    {"transformer.bitnet.a4.decode",
     "fastest of MPSGraph BitNet b1.58 W1.58A4 layer (f16/u4 L1/L0/exec)",
     "bm_transformer_bitnet (W1.58A4)", TRANSFORMER_DECODE_SIZES, "1x128",
     vs_transformer_bitnet_prepare},
    {"transformer.bitnet.a4.prefill",
     "fastest of MPSGraph BitNet b1.58 W1.58A4 layer (f16/u4 L1/L0/exec)",
     "bm_transformer_bitnet (W1.58A4)", TRANSFORMER_PREFILL_SIZES, "16x16",
     vs_transformer_bitnet_prepare},
    // Complete 16-layer BitNet b1.58 ternary Llama-3.2 1B model (W1.58A8 and
    // W1.58A4, decode and prefill: tokens -> 16 SubLN layers -> final RMSNorm
    // -> 128k W4A16 LM head -> logits + argmax) against Apple's fastest
    // 16-layer MPSGraph BitNet model.
    {"llm.bitnet.decode",
     "fastest of 16-layer MPSGraph BitNet W1.58A8 1B (full/stacked L1/L0/exec)",
     "bm_llm_bitnet (W1.58A8)", LLM_DECODE_SIZES, "1x64",
     vs_llm_bitnet_prepare},
    {"llm.bitnet.a4.decode",
     "fastest of 16-layer MPSGraph BitNet W1.58A4 1B (full/stacked L1/L0/exec)",
     "bm_llm_bitnet (W1.58A4)", LLM_DECODE_SIZES, "1x64",
     vs_llm_bitnet_prepare},
    {"llm.bitnet.prefill",
     "fastest of 16-layer MPSGraph BitNet W1.58A8 1B (full/stacked L1/L0/exec)",
     "bm_llm_bitnet (W1.58A8)", LLM_PREFILL_SIZES, "16x16",
     vs_llm_bitnet_prepare},
    {"llm.bitnet.a4.prefill",
     "fastest of 16-layer MPSGraph BitNet W1.58A4 1B (full/stacked L1/L0/exec)",
     "bm_llm_bitnet (W1.58A4)", LLM_PREFILL_SIZES, "16x16",
     vs_llm_bitnet_prepare},
    // Complete 16-layer BitNet b1.58 W1.58A4 Llama-3.2 1B with paged
    // FP16/Int8/Q4 KV cache and heterogeneous continuous-batching decode
    // against Apple's fastest 16-layer MPSGraph BitNet paged/dequant models.
    {"llm.bitnet.paged.decode",
     "fastest of 16-layer MPSGraph BitNet W1.58A4 1B paged FP16 "
     "(full/stk L1/L0/exec)",
     "bm_llm_bitnet (paged)", LLM_PAGED_DECODE_SIZES, "1x64",
     vs_llm_bitnet_prepare},
    {"llm.bitnet.kv8.decode",
     "fastest of 16-layer MPSGraph BitNet W1.58A4 1B paged Int8 "
     "(full/stk L1/L0/exec)",
     "bm_llm_bitnet (kv8)", LLM_PAGED_DECODE_SIZES, "1x64",
     vs_llm_bitnet_prepare},
    {"llm.bitnet.kv4.decode",
     "fastest of 16-layer MPSGraph BitNet W1.58A4 1B paged Q4 "
     "(full/stk L1/L0/exec)",
     "bm_llm_bitnet (kv4)", LLM_PAGED_DECODE_SIZES, "1x64",
     vs_llm_bitnet_prepare},
    {"llm.bitnet.batch.decode",
     "fastest of 16-layer MPSGraph BitNet W1.58A4 1B batched Q4 "
     "(full/stk L1/L0/exec)",
     "bm_llm_bitnet (batch)", LLM_BATCH_DECODE_SIZES, "2x64",
     vs_llm_bitnet_prepare},
    // Exact int16 GEMM on CPU SME2, standalone Metal GPU, and whole-machine
    // (Metal GPU + CPU SME2) against every working exact Apple baseline plus
    // 10-core NEON in trials.
    {"sme.i16gemm.i32",
     "fastest exact Apple baseline (Accelerate cblas_sgemm e2e/pure, "
     "MPSMatrixMultiplication Int16->Float32, and MPSGraph cast->f32->i32)",
     "bm_sme_i16gemm_i32", I16GEMM_SIZES, "256x256x256", vs_i16gemm_prepare},
    {"sme.i16gemm.i64",
     "fastest exact Apple baseline (Accelerate cblas_dgemm e2e/pure and "
     "1-wide BLAS-2)",
     "bm_sme_i16gemm_i64", I16GEMM_SIZES, "256x256x256", vs_i16gemm_prepare},
    {"gpu.i16gemm.i32",
     "fastest exact Apple baseline (Accelerate cblas_sgemm e2e/pure, "
     "MPSMatrixMultiplication Int16->Float32, and MPSGraph cast->f32->i32)",
     "bm_gpu_i16gemm (i32)", I16GEMM_SIZES, "256x256x256", vs_i16gemm_prepare},
    {"gemm.hetero.i16.i32",
     "fastest exact Apple baseline (Accelerate cblas_sgemm e2e/pure, "
     "MPSMatrixMultiplication Int16->Float32, and MPSGraph cast->f32->i32)",
     "bm_i16gemm_hetero (i32)", I16GEMM_HETERO_SIZES, "256x256x256",
     vs_i16gemm_prepare},
    {"gpu.i16gemm.i64",
     "fastest exact Apple baseline (Accelerate cblas_dgemm e2e/pure and "
     "1-wide BLAS-2)",
     "bm_gpu_i16gemm (i64)", I16GEMM_SIZES, "256x256x256", vs_i16gemm_prepare},
    {"gemm.hetero.i16.i64",
     "fastest exact Apple baseline (Accelerate cblas_dgemm e2e/pure and "
     "1-wide BLAS-2)",
     "bm_i16gemm_hetero (i64)", I16GEMM_HETERO_SIZES, "256x256x256",
     vs_i16gemm_prepare},
    // Fused zero-materialization SME2 1-bit binary Top-K retrieval (topk=16).
    {"sme.hamming.topk",
     "10-core multi-threaded tiled NEON vcntq_u8 + fused Top-K",
     "bm_sme_hamming_topk",
     "1x65536x1024 16x65536x1024 64x262144x1024 256x262144x1024 "
     "1024x262144x1024 256x1048576x1024 1024x1048576x1024 256x262144x3072",
     "64x1024x256", vs_bgemm_prepare},
    {"sme.bgemm.topk",
     "fastest exact chunked Apple bipolar matmul + Top-K (MPSGraph L1/L0, "
     "MPS FP16/Int8, Accelerate cblas_sgemm)",
     "bm_sme_bgemm_topk",
     "1x65536x1024 16x65536x1024 64x262144x1024 256x262144x1024 "
     "1024x262144x1024 256x1048576x1024 1024x1048576x1024 256x262144x3072",
     "64x1024x256", vs_bgemm_prepare},
    // Quantized W4A16 Mixture-of-Experts FFN layers (Qwen3-30B-A3B and
    // Mixtral-8x7B, decode and prefill) against Apple's fastest passing exact
    // MPSGraph formulation.
    {"moe.w4a16.qwen3.decode",
     "fastest of MPSGraph active-expert UInt4 MoE (L1/L0/exec)",
     "bm_moe_w4a16 (Qwen3-30B-A3B)", MOE_QWEN3_DECODE_SIZES, "1",
     vs_moe_prepare},
    {"moe.w4a16.qwen3.prefill",
     "fastest of MPSGraph active-expert UInt4 MoE (L1/L0/exec)",
     "bm_moe_w4a16 (Qwen3-30B-A3B)", MOE_QWEN3_PREFILL_SIZES, "32",
     vs_moe_prepare},
    {"moe.w4a16.mixtral.decode",
     "fastest of MPSGraph active-expert and full-E UInt4 MoE (L1/L0/exec)",
     "bm_moe_w4a16 (Mixtral-8x7B)", MOE_MIXTRAL_DECODE_SIZES, "1",
     vs_moe_prepare},
    {"moe.w4a16.mixtral.prefill",
     "fastest of MPSGraph active-expert and full-E UInt4 MoE (L1/L0/exec)",
     "bm_moe_w4a16 (Mixtral-8x7B)", MOE_MIXTRAL_PREFILL_SIZES, "32",
     vs_moe_prepare},
    // End-to-end quantized W4A16 sparse MoE Transformer layers (Qwen3-30B-A3B
    // and Mixtral-8x7B) and multi-layer Qwen3-30B-A3B MoE LLM (L=8 distinct
    // layers + 151,936-vocab W4A16 LM head + GPU argmax) against Apple's
    // fastest passing exact MPSGraph formulations.
    {"transformer.moe.qwen3.decode",
     "fastest of MPSGraph Qwen3 attention + active-expert UInt4 MoE "
     "(L1/L0/exec)",
     "bm_moe_layer_w4a16 (Qwen3-30B-A3B)", TRANSFORMER_MOE_DECODE_SIZES, "1x64",
     vs_llm_moe_prepare},
    {"transformer.moe.mixtral.decode",
     "fastest of MPSGraph Mixtral attention + active-expert or full-E UInt4 "
     "MoE (L1/L0/exec)",
     "bm_moe_layer_w4a16 (Mixtral-8x7B)", TRANSFORMER_MOE_DECODE_SIZES, "1x64",
     vs_llm_moe_prepare},
    {"llm.moe.qwen3.decode",
     "fastest of 8-layer MPSGraph Qwen3-30B-A3B MoE LLM + 152k W4A16 LM head "
     "(L1/L0/exec)",
     "bm_llm_moe_w4a16 (Qwen3-30B-A3B 8L)", LLM_MOE_QWEN3_DECODE_SIZES, "1x64",
     vs_llm_moe_prepare},
    {"llm.moe.qwen3.prefill",
     "fastest of 8-layer MPSGraph Qwen3-30B-A3B MoE LLM + 152k W4A16 LM head "
     "(L1/L0/exec)",
     "bm_llm_moe_w4a16 (Qwen3-30B-A3B 8L)", LLM_MOE_QWEN3_PREFILL_SIZES,
     "16x16", vs_llm_moe_prepare},
    // Baremetal speculative decoding (4L Llama-3.2 1B draft + 8L Llama-3.1 8B
    // target, tied W4A16 embed/LM head, 1-CB GPU-chained) against Apple's
    // fastest exact MPSGraph speculative step (strided FP16 and paged Q4 KV).
    {"llm.spec.w4a16.decode",
     "fastest of MPSGraph speculative decode (mps.spec.l1/l0/ex)",
     "bm_spec_decode_w4a16", LLM_SPEC_DECODE_SIZES, "2x64",
     vs_spec_decode_prepare},
    {"llm.spec.w4a16.paged",
     "fastest of MPSGraph paged Q4 speculative decode (mps.spec.q4.l1/l0/ex)",
     "bm_spec_decode_w4a16 (paged Q4)", LLM_SPEC_PAGED_SIZES, "2x64",
     vs_spec_decode_prepare},
    // Single-precision 1D C2C, 1D R2C, 2D C2C, and whole-machine (Metal GPU +
    // 10-core NEON CPU) FFTs against Apple's fastest pure split-complex
    // Accelerate vDSP and MPSGraph (+ shared-event spin-wait) formulations.
    {"cpu.fft.1d.f32",
     "fastest pure split-complex Accelerate vDSP (zop/zip/fftm/DFT)",
     "bm_cpu_fft", FFT_CPU_1D_SIZES, "4x256", vs_fft_prepare},
    {"gpu.fft.1d.f32",
     "fastest of MPSGraph 1D C2C FFT (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_fft (1D)", FFT_GPU_1D_SIZES, "4x256", vs_fft_prepare},
    {"gpu.fft.r2c.f32",
     "fastest of MPSGraph 1D R2C FFT (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_fft (R2C)", FFT_GPU_R2C_SIZES, "4x256", vs_fft_prepare},
    {"gpu.fft.2d.f32",
     "fastest of MPSGraph 2D C2C FFT (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_fft (2D)", FFT_GPU_2D_SIZES, "32x32", vs_fft_prepare},
    {"fft.hetero.f32",
     "fastest single-device Apple FFT (MPSGraph L1/L0/exL1/exL0 + .ev, vDSP)",
     "bm_gpu_fft (hetero)", FFT_HETERO_SIZES, "8x256", vs_fft_prepare},
    // Baremetal 2D and depthwise NHWC convolutions (strict float32 accumulation)
    // across standalone Metal GPU, CPU SME2/NEON, and whole-machine GPU + CPU
    // hetero against Apple's fastest passing MPSGraph, MPSCNNConvolution, and
    // Accelerate BNNS / cblas_sgemm baselines.
    {"gpu.conv2d.f16",
     "fastest passing of MPSGraph (OIHW/HWIO L1/L0/exec) and MPSCNNConvolution",
     "bm_gpu_conv2d (FP16)", CONV2D_GPU_F16_SIZES, "1x16x32",
     vs_conv2d_prepare},
    {"gpu.conv2d.f32",
     "fastest passing of MPSGraph (OIHW/HWIO L1/L0/exec) and MPSCNNConvolution",
     "bm_gpu_conv2d (FP32)", CONV2D_GPU_F32_SIZES, "1x16x32",
     vs_conv2d_prepare},
    {"gpu.dwconv2d.f16",
     "fastest passing of MPSGraph depthwise/grouped (L1/L0/exec) and "
     "MPSCNNConvolution",
     "bm_gpu_conv2d (DW 7x7 FP16)", CONV2D_DW_F16_SIZES, "1x16x32",
     vs_conv2d_prepare},
    {"cpu.conv2d.f32",
     "fastest of Accelerate BNNS convolution (pure/e2e NCHW) and "
     "im2col+cblas_sgemm",
     "bm_cpu_conv2d (SME2+NEON FP32)", CONV2D_CPU_F32_SIZES, "1x16x32",
     vs_conv2d_prepare},
    {"conv2d.hetero.f16",
     "fastest passing of MPSGraph (OIHW/HWIO L1/L0/exec) and MPSCNNConvolution",
     "bm_gpu_conv2d (GPU+CPU HETERO FP16)", CONV2D_HETERO_F16_SIZES, "2x16x32",
     vs_conv2d_prepare},
    // Single-precision parallel radix sort, ArgSort, inclusive prefix scan,
    // batched Top-K, and whole-machine (Metal GPU + 10-core NEON CPU) against
    // Apple Accelerate vDSP / qsort and MPSGraph (+ shared-event spin-wait).
    {"cpu.sort.f32",
     "fastest of Accelerate vDSP_vsort and stdlib qsort",
     "bm_cpu_sort", SORT_CPU_SIZES, "4096", vs_sort_prepare},
    {"gpu.sort.f32",
     "fastest of MPSGraph sortWithTensor (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_sort (keys)", SORT_GPU_SIZES, "4096", vs_sort_prepare},
    {"gpu.argsort.f32",
     "fastest of MPSGraph argSortWithTensor (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_sort (argsort)", SORT_ARGSORT_SIZES, "4096", vs_sort_prepare},
    {"gpu.scan.f32",
     "fastest of MPSGraph cumulativeSumWithTensor (L1/L0/exL1/exL0 + .ev) and "
     "vDSP_vrsum",
     "bm_gpu_sort (scan)", SORT_SCAN_SIZES, "4096", vs_sort_prepare},
    {"gpu.topk.f32",
     "fastest passing MPSGraph topKWithSourceTensor (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_sort (topk)", SORT_TOPK_SIZES, "4x1024x16", vs_sort_prepare},
    {"sort.hetero.f32",
     "fastest single-device Apple baseline (MPSGraph L1/L0/exL1/exL0 + .ev, "
     "vDSP)",
     "bm_gpu_sort (hetero)", SORT_HETERO_SIZES, "4x4096", vs_sort_prepare},
    // Dense linear algebra solvers: CPU FP64 SME2+NEON POTRF/GETRF/TRSM,
    // pure Metal GPU FP32 TRSM, and whole-machine GPU+CPU FP32 POTRF/GETRF
    // against Apple's fastest Accelerate $NEWLAPACK, legacy LAPACK, CBLAS, and
    // MPSMatrixDecomposition / MPSMatrixSolveTriangular baselines.
    {"cpu.potrf.f64",
     "fastest of Accelerate $NEWLAPACK dpotrf_ and legacy dpotrf_ "
     "(zero-transpose symmetric trick)",
     "bm_cpu_dpotrf", LAPACK_CPU_POTRF_F64_SIZES, "128", vs_lapack_prepare},
    {"cpu.getrf.f64",
     "fastest of Accelerate $NEWLAPACK dgetrf_ and legacy dgetrf_ "
     "(pure column-major)",
     "bm_cpu_dgetrf", LAPACK_CPU_GETRF_F64_SIZES, "128", vs_lapack_prepare},
    {"cpu.trsm.f64",
     "Accelerate cblas_dtrsm (CblasRowMajor)",
     "bm_cpu_dtrsm", LAPACK_CPU_TRSM_F64_SIZES, "128x128", vs_lapack_prepare},
    {"gpu.trsm.f32",
     "fastest of MPSMatrixSolveTriangular (wait/.ev) and Accelerate "
     "cblas_strsm",
     "bm_gpu_lapack_strsm (GPU)", LAPACK_GPU_TRSM_F32_SIZES, "128x128",
     vs_lapack_prepare},
    {"lapack.hetero.potrf.f32",
     "fastest of Accelerate $NEWLAPACK/legacy spotrf_ and "
     "MPSMatrixDecompositionCholesky (wait/.ev)",
     "bm_gpu_lapack_spotrf (HETERO)", LAPACK_HETERO_POTRF_F32_SIZES, "128",
     vs_lapack_prepare},
    {"lapack.hetero.getrf.f32",
     "fastest of Accelerate $NEWLAPACK/legacy sgetrf_ and "
     "MPSMatrixDecompositionLU (wait/.ev)",
     "bm_gpu_lapack_sgetrf (HETERO)", LAPACK_HETERO_GETRF_F32_SIZES, "128",
     vs_lapack_prepare},
    // Whole-machine baremetal sparse linear algebra (CSR SpMV/SpMM and 32x32
    // BSR block-sparse SpMM) raced head to head against Apple Accelerate
    // Sparse BLAS, cblas_sgemm, and dense MPS / MPSGraph (+ .ev spin-wait).
    {"cpu.spmv.f64",
     "fastest of Accelerate Sparse BLAS (BLAS.h and Solve.h SparseMultiply)",
     "bm_cpu_sparse (CSR SpMV FP64)", SPARSE_CPU_SPMV_F64_SIZES, "512x512x16",
     vs_sparse_prepare},
    {"gpu.spmv.f32",
     "fastest of Accelerate Sparse BLAS (BLAS.h and Solve.h SparseMultiply)",
     "bm_gpu_sparse (CSR SpMV FP32)", SPARSE_GPU_SPMV_F32_SIZES, "512x512x16",
     vs_sparse_prepare},
    {"gpu.spmm.csr.f32",
     "fastest of Accelerate Sparse BLAS and dense MPS/MPSGraph (+ .ev)",
     "bm_gpu_sparse (CSR SpMM FP32)", SPARSE_GPU_CSR_F32_SIZES, "256x64x256",
     vs_sparse_prepare},
    {"gpu.spmm.bsr.f16",
     "fastest passing of Accelerate BSR Sparse BLAS and dense MPS/MPSGraph "
     "FP16 (+ .ev)",
     "bm_gpu_sparse (BSR 32x32 FP16)", SPARSE_GPU_BSR_F16_SIZES, "256x128x256",
     vs_sparse_prepare},
    {"cpu.spmm.bsr.f32",
     "fastest of Accelerate native 32x32 BSR Sparse BLAS and cblas_sgemm",
     "bm_cpu_sparse (SME2 BSR 32x32 FP32)", SPARSE_CPU_BSR_F32_SIZES,
     "256x128x256", vs_sparse_prepare},
    {"sparse.hetero.bsr.f16",
     "fastest single-device Apple baseline (MPS/MPSGraph FP16 + .ev and "
     "Accelerate BSR Sparse BLAS)",
     "bm_gpu_sparse (HETERO BSR 32x32 FP16)", SPARSE_HETERO_BSR_F16_SIZES,
     "256x128x256", vs_sparse_prepare},
    // Vector transcendental math: 10-core CPU NEON FP64 exp/sincos, Metal GPU
    // FP32 exp/sincos/erf, and whole-machine GPU+CPU FP32 pow against Apple
    // Accelerate vForce, libm, and MPSGraph (L1/L0/exec with wait/.ev).
    {"cpu.vmath.exp.f64",
     "Accelerate vForce vvexp",
     "bm_cpu_vmath_unary_f64 (exp)", VMATH_CPU_F64_SIZES, "4096",
     vs_vmath_prepare},
    {"cpu.vmath.sincos.f64",
     "Accelerate vForce vvsincos",
     "bm_cpu_vmath_sincos_f64", VMATH_CPU_F64_SIZES, "4096",
     vs_vmath_prepare},
    {"gpu.vmath.exp.f32",
     "fastest of MPSGraph exponent (L1/L0/exL1/exL0 + .ev) and vForce vvexpf",
     "bm_gpu_vmath_unary (exp)", VMATH_GPU_EXP_F32_SIZES, "4096",
     vs_vmath_prepare},
    {"gpu.vmath.sincos.f32",
     "fastest of MPSGraph sin+cos (L1/L0/exL1/exL0 + .ev) and vForce vvsincosf",
     "bm_gpu_vmath_sincos", VMATH_GPU_SINCOS_F32_SIZES, "4096",
     vs_vmath_prepare},
    {"gpu.vmath.erf.f32",
     "fastest of MPSGraph erf (L1/L0/exL1/exL0 + .ev) and libm erff",
     "bm_gpu_vmath_unary (erf)", VMATH_GPU_ERF_F32_SIZES, "4096",
     vs_vmath_prepare},
    {"vmath.hetero.pow.f32",
     "fastest of MPSGraph power (L1/L0/exL1/exL0 + .ev) and vForce vvpowf",
     "bm_gpu_vmath_pow (HETERO)", VMATH_HETERO_POW_F32_SIZES, "4096",
     vs_vmath_prepare},
    // Whole-machine orthogonal factorizations and linear least squares:
    // CPU FP64 SME2+NEON GEQRF/TSQR/GELS, pure Metal GPU FP32 GEQRF/TSQR,
    // and zero-copy lookahead GPU+CPU FP32 GEQRF raced against Apple's
    // fastest passing Accelerate $NEWLAPACK and legacy LAPACK routines.
    {"cpu.geqrf.f64",
     "fastest of Accelerate $NEWLAPACK (dgeqrf_, dgeqrt_) and legacy "
     "dgeqrf_ (pure column-major)",
     "bm_cpu_qr_dgeqrf", QR_CPU_GEQRF_F64_SIZES, "128x128", vs_qr_prepare},
    {"cpu.tsqr.f64",
     "fastest of Accelerate $NEWLAPACK (dgeqrf_, dgeqrt_, dlatsqr_) "
     "and legacy dgeqrf_ (pure column-major)",
     "bm_cpu_qr_tsqr_f64", QR_CPU_TSQR_F64_SIZES, "4096x32", vs_qr_prepare},
    {"cpu.gels.f64",
     "fastest of Accelerate $NEWLAPACK dgels_ and legacy dgels_ "
     "(pure column-major)",
     "bm_cpu_qr_dgels", QR_CPU_GELS_F64_SIZES, "256x128x16", vs_qr_prepare},
    {"gpu.geqrf.f32",
     "fastest of Accelerate $NEWLAPACK (sgeqrf_, sgeqrt_) and legacy "
     "sgeqrf_ (pure column-major)",
     "bm_gpu_qr_sgeqrf (GPU)", QR_GPU_GEQRF_F32_SIZES, "256x256",
     vs_qr_prepare},
    {"gpu.tsqr.f32",
     "fastest of Accelerate $NEWLAPACK (sgeqrf_, sgeqrt_, slatsqr_) "
     "and legacy sgeqrf_ (pure column-major)",
     "bm_gpu_qr_tsqr_f32 (GPU)", QR_GPU_TSQR_F32_SIZES, "4096x32",
     vs_qr_prepare},
    {"qr.hetero.f32",
     "fastest single-device Accelerate $NEWLAPACK (sgeqrf_, sgeqrt_) "
     "and legacy sgeqrf_ (pure column-major)",
     "bm_gpu_qr_sgeqrf (HETERO)", QR_HETERO_F32_SIZES, "512x512",
     vs_qr_prepare},
    // Fused zero-materialization dense vector similarity search (KNN): CPU
    // NEON + dual-SME2 FP32 L2, Metal GPU FP16 IP/Cosine/L2 and FP32 L2, and
    // whole-machine GPU + dual-SME2 FP16 against Accelerate, MPS, and MPSGraph.
    {"cpu.knn.l2.f32",
     "Accelerate cblas_sgemm/sgemv + 10-core NEON L2 Top-K",
     "bm_cpu_knn (NEON + dual-SME2 L2 FP32)", KNN_CPU_L2_F32_SIZES,
     "8x256x64x8", vs_knn_prepare},
    {"gpu.knn.ip.f16",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and "
     "MPSMatrixMultiplication + 10-core NEON Top-K",
     "bm_gpu_knn (IP FP16)", KNN_GPU_F16_SIZES, "8x256x64x8", vs_knn_prepare},
    {"gpu.knn.cosine.f16",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and "
     "MPSMatrixMultiplication + 10-core NEON Top-K",
     "bm_gpu_knn (Cosine FP16)", KNN_GPU_F16_SIZES, "8x256x64x8",
     vs_knn_prepare},
    {"gpu.knn.l2.f16",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and "
     "MPSMatrixMultiplication + 10-core NEON Top-K",
     "bm_gpu_knn (L2 FP16)", KNN_GPU_F16_SIZES, "8x256x64x8", vs_knn_prepare},
    {"gpu.knn.l2.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev), "
     "MPSMatrixMultiplication, and Accelerate cblas + NEON Top-K",
     "bm_gpu_knn (L2 FP32)", KNN_GPU_L2_F32_SIZES, "8x256x64x8",
     vs_knn_prepare},
    {"knn.hetero.f16",
     "fastest passing single-device Apple baseline (MPSGraph L1/L0/exec and "
     "MPSMatrixMultiplication + .ev)",
     "bm_gpu_knn (HETERO L2 FP16)", KNN_HETERO_F16_SIZES, "8x256x64x8",
     vs_knn_prepare},
    // Whole-machine symmetric eigensolvers, exact SVD, and randomized SVD:
    // CPU FP64 Dual-SME2 2-stage SYEVD/GESVD, pure Metal GPU FP32 SYEVD, and
    // whole-machine GPU+SME2 FP32 SYEVD/GESVD/RSVD raced against Apple's
    // fastest passing Accelerate $NEWLAPACK, legacy LAPACK, and MPS+LAPACK
    // HMT RSVD baselines with zero layout tax.
    {"cpu.syevd.f64",
     "fastest of Accelerate $NEWLAPACK (dsyevd_, dsyevr_, dsyev_, "
     "dsyevd_2stage_) and legacy dsyevd_",
     "bm_cpu_eigen_dsyevd", EIGEN_CPU_SYEVD_F64_SIZES, "128",
     vs_eigen_prepare},
    {"cpu.gesvd.f64",
     "fastest of Accelerate $NEWLAPACK (dgesdd_, dgesvd_, dgesvdq_) and "
     "legacy dgesdd_ (pure column-major)",
     "bm_cpu_eigen_dgesvd", EIGEN_CPU_GESVD_F64_SIZES, "128x128",
     vs_eigen_prepare},
    {"gpu.syevd.f32",
     "fastest of Accelerate $NEWLAPACK (ssyevd_, ssyevr_, ssyev_, "
     "ssyevd_2stage_) and legacy ssyevd_",
     "bm_gpu_eigen_ssyevd (GPU)", EIGEN_GPU_SYEVD_F32_SIZES, "128",
     vs_eigen_prepare},
    {"eigen.hetero.syevd.f32",
     "fastest single-device Accelerate $NEWLAPACK (ssyevd_, ssyevr_, ssyev_, "
     "ssyevd_2stage_) and legacy ssyevd_",
     "bm_gpu_eigen_ssyevd (HETERO)", EIGEN_HETERO_SYEVD_F32_SIZES, "128",
     vs_eigen_prepare},
    {"eigen.hetero.gesvd.f32",
     "fastest single-device Accelerate $NEWLAPACK (sgesdd_, sgesvd_, "
     "sgesvdq_) and legacy sgesdd_ (pure column-major)",
     "bm_gpu_eigen_sgesvd (HETERO)", EIGEN_HETERO_GESVD_F32_SIZES, "128x128",
     vs_eigen_prepare},
    {"eigen.hetero.rsvd.f32",
     "exact same HMT RSVD (p=16, q=2, identical Omega) on fastest of "
     "MPSMatrixMultiplication (wait/.ev) and cblas_sgemm + $NEWLAPACK",
     "bm_gpu_eigen_srsvd (HETERO)", EIGEN_HETERO_RSVD_F32_SIZES, "256x256x16",
     vs_eigen_prepare},
    // Mamba-2 / Structured State-Space Duality (SSM): Metal GPU FP16 decode
    // step, Metal GPU FP16/FP32 chunked SSD, CPU Dual-SME2 + NEON FP32 chunked
    // SSD, Metal GPU FP16 causal Conv1d + SiLU, and whole-machine GPU + CPU
    // Dual-SME2 FP16 chunked SSD against Apple MPSGraph and Accelerate.
    {"gpu.ssm.step.f16",
     "fastest passing of MPSGraph fused step (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_ssm_step (FP16)", SSM_STEP_F16_SIZES, "1x8x64x128",
     vs_ssm_prepare},
    {"gpu.ssm.ssd.f16",
     "fastest passing of MPSGraph chunked SSD (Q=64/128 L1/L0/exec + .ev)",
     "bm_gpu_ssm_ssd (FP16)", SSM_GPU_SSD_F16_SIZES, "1x64x8x64",
     vs_ssm_prepare},
    {"gpu.ssm.ssd.f32",
     "fastest passing of MPSGraph chunked SSD (Q=64/128 L1/L0/exec + .ev)",
     "bm_gpu_ssm_ssd (FP32)", SSM_GPU_SSD_F32_SIZES, "1x64x8x64",
     vs_ssm_prepare},
    {"cpu.ssm.ssd.f32",
     "fastest of Accelerate cblas_sgemm + 10-core NEON chunked SSD (Q=64/128)",
     "bm_cpu_ssm_ssd (Dual-SME2 + NEON FP32)", SSM_CPU_SSD_F32_SIZES,
     "1x64x8x64", vs_ssm_prepare},
    {"gpu.ssm.conv1d.f16",
     "fastest passing of MPSGraph causal depthwise Conv1d + SiLU "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_ssm_conv1d (FP16)", SSM_CONV1D_F16_SIZES, "1x64x64x4",
     vs_ssm_prepare},
    {"ssm.hetero.ssd.f16",
     "fastest passing single-device Apple baseline (MPSGraph Q=64/128 "
     "L1/L0/exec + .ev)",
     "bm_gpu_ssm_ssd (HETERO FP16)", SSM_HETERO_SSD_F16_SIZES, "1x64x8x64",
     vs_ssm_prepare},
    // Whole-machine baremetal image and vision processing: single-pass
    // threadgroup-halo GPU Gaussian blur, bilateral filter, and AA Lanczos-3
    // resize; 10-core NEON L1-strip-fused CPU Gaussian blur; and zero-copy
    // row-band GPU+CPU whole-machine histogram and Gaussian blur raced against
    // Apple Accelerate vImage, MPSImage (+ .ev), and MPSGraph (+ .ev).
    {"gpu.img.gaussian.u8",
     "fastest passing of MPSImageGaussianBlur (lin/priv + .ev), separable "
     "MPSImageConvolution, and vImageConvolve_ARGB8888",
     "bm_gpu_img_gaussian (GPU U8)", IMG_GPU_GAUSS_U8_SIZES, "64x64x3",
     vs_img_prepare},
    {"gpu.img.bilateral.u8",
     "fastest passing of MPSGraph bilateral (L1/L0/exL1/exL0 + .ev) and "
     "10-core NEON CPU bilateral",
     "bm_gpu_img_bilateral (GPU U8)", IMG_GPU_BILAT_U8_SIZES, "64x64x2",
     vs_img_prepare},
    {"gpu.img.resize.f32",
     "fastest passing of MPSImageLanczosScale (lin/priv + .ev) and "
     "vImageScale_ARGBFFFF",
     "bm_gpu_img_resize (GPU Lanczos-3 F32)", IMG_GPU_RESIZE_F32_SIZES,
     "64x64x32x32", vs_img_prepare},
    {"cpu.img.gaussian.f32",
     "fastest of separable and 2D Accelerate vImageConvolve_ARGBFFFF",
     "bm_cpu_img_gaussian (10-core NEON F32)", IMG_CPU_GAUSS_F32_SIZES,
     "64x64x3", vs_img_prepare},
    {"img.hetero.histogram.u8",
     "fastest single-device Apple baseline (MPSImageHistogram lin/priv + .ev "
     "and vImageHistogramCalculation_ARGB8888)",
     "bm_gpu_img_histogram (HETERO U8)", IMG_HETERO_HIST_U8_SIZES, "64x64",
     vs_img_prepare},
    {"img.hetero.gaussian.f32",
     "fastest single-device Apple baseline (MPSImageGaussianBlur lin/priv + "
     ".ev, separable MPSImageConvolution, and vImageConvolve_ARGBFFFF)",
     "bm_gpu_img_gaussian (HETERO F32)", IMG_HETERO_GAUSS_F32_SIZES, "64x64x3",
     vs_img_prepare},
    // Whole-machine audio and digital signal processing (FIR / overlap-save
    // convolution, parallel affine prefix-scan cascaded biquad IIR, fused
    // zero-materialization STFT and Whisper-scale Log-Mel spectrogram) against
    // Apple Accelerate vDSP (1T & GCD, + cblas_sgemm/vvlogf) and MPSGraph.
    {"cpu.dsp.biquad.f32",
     "fastest of vDSP_biquad, vDSP_biquadm, and GCD-parallel vDSP_biquad",
     "bm_cpu_dsp_biquad (10-core NEON affine scan)",
     "1x1048576x4 2x1048576x8 8x262144x4 16x262144x8", "2x4096x4",
     vs_dsp_prepare},
    {"gpu.dsp.biquad.f32",
     "fastest of vDSP_biquad, vDSP_biquadm, and GCD-parallel vDSP_biquad",
     "bm_gpu_dsp_biquad (2-level affine scan)",
     "1x1048576x4 2x1048576x8 8x262144x8 32x262144x4", "2x4096x4",
     vs_dsp_prepare},
    {"gpu.dsp.fir.f32",
     "fastest passing of vDSP_conv (1T/GCD), vDSP OLS FFT (GCD), and "
     "MPSGraph conv2d (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_dsp_fir (direct + fused OLS)",
     "1x1048576x64 8x262144x64 1x1048576x1024 8x262144x1024", "2x4096x64",
     vs_dsp_prepare},
    {"gpu.dsp.stft.f32",
     "fastest passing of GCD vDSP_fft_zrip STFT and MPSGraph "
     "realToHermiteanFFT (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_dsp_stft (fused TG Stockham)",
     "1x480000x512x160 16x480000x512x160 8x480000x2048x512 32x480000x512x160",
     "2x4096x256x128", vs_dsp_prepare},
    {"gpu.dsp.logmel.f32",
     "fastest passing of GCD vDSP+cblas_sgemm+vvlogf and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_dsp_logmel (fused STFT + Mel GEMM + log)",
     "1x480000x512x128 16x480000x512x128 32x480000x512x128 64x480000x512x80",
     "2x4096x256x32", vs_dsp_prepare},
    {"dsp.hetero.logmel.f32",
     "fastest passing single-device Apple baseline (GCD vDSP+sgemm+vvlogf and "
     "MPSGraph L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_dsp_logmel (HETERO GPU + 10-core CPU)",
     "16x480000x512x128 32x480000x512x128 64x480000x512x128 "
     "16x1440000x1024x128",
     "2x4096x256x32", vs_dsp_prepare},
    // Whole-machine fused ML training and optimization ops: online FP16
    // cross-entropy loss+dLogits, GPU and whole-machine GPU+CPU FP32 decoupled
    // AdamW, atomic-free FlashAttention-2 backward, persistent RMSNorm
    // backward, and fused SwiGLU backward raced against Apple's fastest passing
    // MPSGraph (autograd & manual L1/L0/exL1/exL0 + .ev) and 10-core vDSP.
    {"gpu.train.xent.f16",
     "fastest passing of MPSGraph autograd and manual cross-entropy "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_train_xent (online FP16)", TRAIN_GPU_XENT_F16_SIZES, "16x256",
     vs_train_prepare},
    {"gpu.train.adamw.f32",
     "fastest passing of MPSGraph AdamW (L1/L0/exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP",
     "bm_gpu_train_adamw (GPU FP32)", TRAIN_GPU_ADAMW_F32_SIZES, "4096",
     vs_train_prepare},
    {"train.hetero.adamw.f32",
     "fastest passing single-device Apple baseline (MPSGraph AdamW + .ev and "
     "10-core Accelerate vDSP)",
     "bm_gpu_train_adamw (HETERO FP32)", TRAIN_HETERO_ADAMW_F32_SIZES, "65536",
     vs_train_prepare},
    {"gpu.train.sdpa_bwd.f16",
     "fastest passing of MPSGraph SDPA autograd and manual backward "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_train_sdpa_bwd (atomic-free Flash-2 FP16)",
     TRAIN_GPU_SDPA_BWD_F16_SIZES, "2x64x64", vs_train_prepare},
    {"gpu.train.rmsnorm_bwd.f16",
     "fastest passing of MPSGraph autograd and manual RMSNorm backward "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_train_rmsnorm_bwd (persistent FP16)",
     TRAIN_GPU_RMSNORM_BWD_F16_SIZES, "32x256", vs_train_prepare},
    {"gpu.train.swiglu_bwd.f16",
     "fastest passing of MPSGraph autograd and manual SwiGLU backward "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_train_swiglu_bwd (fused FP16)", TRAIN_GPU_SWIGLU_BWD_F16_SIZES,
     "32x256", vs_train_prepare},
    // Whole-machine iterative sparse linear solvers (10-core NEON single-epoch
    // fused CPU PCG/BiCGSTAB, single-CB batched Metal GPU PCG/BiCGSTAB/GMRES,
    // and whole-machine mixed-precision FP64 iterative-refinement PCG) raced
    // against Apple Accelerate SparseSolve with pre-built diagonal preconditioner.
    {"cpu.solver.pcg.f64",
     "fastest of Accelerate SparseConjugateGradient (Ordinary/Symmetric) + "
     "SparsePreconditionerDiagonal",
     "bm_cpu_solver_pcg (10-core NEON fused FP64)",
     "32x32x32 48x48x48 64x64x64 80x80x80", "16x16x16", vs_solver_prepare},
    {"gpu.solver.pcg.f32",
     "fastest of Accelerate SparseConjugateGradient (Ordinary/Symmetric) + "
     "SparsePreconditionerDiagonal",
     "bm_gpu_solver_pcg (single-CB batched GPU FP32)",
     "48x48x48 64x64x64 80x80x80 100x100x100", "16x16x16", vs_solver_prepare},
    {"solver.hetero.pcg.f64",
     "fastest of Accelerate SparseConjugateGradient (Ordinary/Symmetric) + "
     "SparsePreconditionerDiagonal",
     "bm_gpu_solver_pcg (HETERO mixed-precision FP64)",
     "48x48x48 64x64x64 80x80x80 100x100x100", "16x16x16", vs_solver_prepare},
    {"gpu.solver.bicgstab.f32",
     "fastest of Accelerate SparseGMRES (GMRES/DQGMRES) + "
     "SparsePreconditionerDiagonal",
     "bm_gpu_solver_bicgstab (single-CB batched GPU FP32)",
     "48x48x48 64x64x64 80x80x80 96x96x96", "16x16x16", vs_solver_prepare},
    {"gpu.solver.gmres.f32",
     "fastest of Accelerate SparseGMRES (GMRES/DQGMRES, nvec=30) + "
     "SparsePreconditionerDiagonal",
     "bm_gpu_solver_gmres (single-CB GMRES(30) FP32)",
     "32x32x32 48x48x48 64x64x64 80x80x80", "16x16x16", vs_solver_prepare},
    {"cpu.solver.bicgstab.f64",
     "fastest of Accelerate SparseGMRES (GMRES/DQGMRES) + "
     "SparsePreconditionerDiagonal",
     "bm_cpu_solver_bicgstab (10-core NEON fused FP64)",
     "32x32x32 48x48x48 64x64x64 80x80x80", "16x16x16", vs_solver_prepare},
    // Whole-machine counter-based PRNG (Philox-4x32-10 Uniform and fused
    // Box-Muller Normal), single-pass Gumbel-Max Categorical sampling, and
    // zero-materialization GBM Monte Carlo option pricing raced against Apple
    // MPSMatrixRandom, MPSGraph (L1/L0/exec + .ev), and Accelerate BNNS/vForce.
    {"cpu.rand.normal.f32",
     "fastest of BNNSRandomFillNormalFloat (1T/GCD) and vForce Box-Muller GCD",
     "bm_cpu_rand_normal (10-core NEON Philox+BM)",
     "1048576 4194304 16777216 67108864", "4096", vs_rand_prepare},
    {"gpu.rand.uniform.f32",
     "fastest of MPSMatrixRandom (Philox/MTGP32) and MPSGraph Uniform "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_rand_uniform (Philox-4x32-10)",
     "4194304 16777216 67108864 134217728", "4096", vs_rand_prepare},
    {"gpu.rand.normal.f32",
     "fastest of MPSMatrixRandom (Philox/MTGP32) and MPSGraph Normal "
     "(BM/InvCDF L1/L0/exec + .ev)",
     "bm_gpu_rand_normal (fused Philox+BM)",
     "4194304 16777216 67108864 134217728", "4096", vs_rand_prepare},
    {"rand.hetero.normal.f32",
     "fastest single-device Apple baseline (MPSMatrixRandom, MPSGraph + .ev, "
     "and BNNSRandom GCD)",
     "bm_gpu_rand_normal (HETERO GPU + 10-core CPU)",
     "16777216 67108864 134217728 268435456", "16384", vs_rand_prepare},
    {"gpu.rand.categorical.f32",
     "fastest of MPSGraph Gumbel-Max (L1/L0/exL1/exL0 + .ev), "
     "BNNSRandomFillCategorical GCD, and vDSP+vForce GCD",
     "bm_gpu_rand_categorical (1-pass Gumbel-Max)",
     "64x32000 256x32000 64x128256 256x128256", "16x1024", vs_rand_prepare},
    {"gpu.rand.mc_gbm.f32",
     "fastest of MPSGraph GBM Monte Carlo (L1/L0/exL1/exL0 + .ev) and "
     "10-core CPU NEON",
     "bm_gpu_rand_mc_gbm (zero-mat fused GBM)",
     "16x65536x64 16x262144x64 32x262144x128 16x524288x252", "4x1024x16",
     vs_rand_prepare},
    // Whole-machine baremetal 3D volumetric compute: 3D C2C FFT, 2.5D
    // Z-streaming 7-pt and 27-pt 3D stencils, whole-machine GPU + 10-core NEON
    // 7-pt stencil, multi-step temporal-blocked 3D Acoustic Wave FDTD, and
    // 3x3x3 depthwise 3D convolution raced against Apple MPSGraph and vDSP.
    {"gpu.grid3d.fft3d.f32",
     "fastest passing of MPSGraph 3D FFT (L1/L0/exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP 3D FFT",
     "bm_gpu_grid3d_fft_c2c (GPU FP32)", GRID3D_GPU_FFT3D_F32_SIZES,
     "16x16x16", vs_grid3d_prepare},
    {"gpu.grid3d.stencil7.f32",
     "fastest passing of MPSGraph conv3d & slice-shift (L1/L0/exL1/exL0 + .ev) "
     "and 10-core Accelerate vDSP",
     "bm_gpu_grid3d_stencil7 (2.5D Z-stream FP32)",
     GRID3D_GPU_STENCIL7_F32_SIZES, "16x16x16", vs_grid3d_prepare},
    {"grid3d.hetero.stencil7.f32",
     "fastest passing single-device Apple baseline (MPSGraph conv3d & "
     "slice-shift + .ev, 10-core vDSP)",
     "bm_gpu_grid3d_stencil7 (HETERO GPU + 10-core NEON)",
     GRID3D_HETERO_STENCIL7_F32_SIZES, "16x16x16", vs_grid3d_prepare},
    {"gpu.grid3d.stencil27.f32",
     "fastest passing of MPSGraph conv3d (L1/L0/exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP",
     "bm_gpu_grid3d_stencil27 (4-slot ring FP32)",
     GRID3D_GPU_STENCIL27_F32_SIZES, "16x16x16", vs_grid3d_prepare},
    {"gpu.grid3d.wave3d.f32",
     "fastest passing of unrolled multi-step MPSGraph conv3d & slice-shift "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_grid3d_wave_steps (TB4 FDTD FP32)", GRID3D_GPU_WAVE3D_F32_SIZES,
     "16x16x16x4", vs_grid3d_prepare},
    {"gpu.grid3d.dwconv3d.f32",
     "fastest passing of MPSGraph grouped conv3d + bias + ReLU "
     "(L1/L0/exL1/exL0 + .ev) and 10-core vDSP",
     "bm_gpu_grid3d_dw_conv3d (2.5D Z-stream FP32)",
     GRID3D_GPU_DWCONV3D_F32_SIZES, "4x16x16x16", vs_grid3d_prepare},
    // Whole-machine parallel graph analytics and shortest-path engine: GPU and
    // whole-machine GPU+CPU PageRank, 10-core CPU Beamer push-pull BFS, GPU
    // batched-frontier SSSP, GPU Afforest/SV connected components, and
    // whole-machine GPU+CPU degree-ordered DAG triangle counting raced against
    // Apple Accelerate Sparse BLAS, vDSP, MPSGraph (+ .ev), and 10-core GCD.
    {"gpu.graph.pagerank.f32",
     "fastest of Accelerate Sparse BLAS (Solve/BLAS + vDSP) and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_graph_pagerank (GPU 3-bucket 1-CB)",
     "65536x16 262144x16 524288x16 64x64x64", "1024x8", vs_graph_prepare},
    {"graph.hetero.pagerank.f32",
     "fastest single-device Apple baseline (Accelerate Sparse BLAS + vDSP and "
     "MPSGraph + .ev)",
     "bm_gpu_graph_pagerank (HETERO GPU + 10-core CPU)",
     "262144x16 524288x16 1048576x16 80x80x80", "1024x8", vs_graph_prepare},
    {"cpu.graph.bfs",
     "fastest of Accelerate SparseMultiply BFS, 10-core GCD push BFS, and "
     "1-thread queue BFS",
     "bm_cpu_graph_bfs (10-core Beamer push-pull)",
     "262144x16 524288x16 1048576x16 80x80x80", "1024x8", vs_graph_prepare},
    {"gpu.graph.sssp.f32",
     "fastest of MPSGraph min-plus scatter (L1/L0/exec + .ev), 10-core GCD "
     "frontier Bellman-Ford, and 1-thread 4-ary heap Dijkstra",
     "bm_gpu_graph_sssp (GPU batched frontier)",
     "131072x16 262144x16 64x64x64 80x80x80", "1024x8", vs_graph_prepare},
    {"gpu.graph.cc",
     "fastest of MPSGraph min-label + pointer-jump (L1/L0/exec + .ev), "
     "10-core GCD union-find, and 1-thread union-find",
     "bm_gpu_graph_cc (GPU Afforest/SV 1-CB)",
     "262144x16 524288x16 1048576x16 80x80x80", "1024x8", vs_graph_prepare},
    {"graph.hetero.triangles",
     "fastest of 10-core GCD DAG merge-path, 10-core GCD DAG binary-search, "
     "and 1-thread DAG merge-path",
     "bm_gpu_graph_triangles (HETERO GPU + 10-core NEON)",
     "65536x16 131072x16 262144x16 64x64x64", "1024x8", vs_graph_prepare},
    // Whole-machine baremetal classical particle physics, N-Body & molecular
    // dynamics: tiled register-blocked all-pairs Plummer N-Body (GPU FP32,
    // whole-machine GPU + 10-core NEON FP32, and 10-core NEON FP64), single-CB
    // multi-step Velocity-Verlet, and O(N) periodic 3D cell-list Lennard-Jones
    // 12-6 MD forces (GPU and whole-machine GPU + 10-core NEON).
    {"gpu.nbody.direct.f32",
     "fastest passing of MPSGraph pairwise/matmul (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate vForce",
     "bm_gpu_nbody_direct (tiled GPU FP32)", NBODY_GPU_DIRECT_F32_SIZES, "512",
     vs_nbody_prepare},
    {"nbody.hetero.direct.f32",
     "fastest passing single-device Apple baseline (MPSGraph L1/L0/exL1/exL0 "
     "+ .ev and 10-core vForce)",
     "bm_gpu_nbody_direct (HETERO GPU + 10-core NEON)",
     NBODY_HETERO_DIRECT_F32_SIZES, "512", vs_nbody_prepare},
    {"cpu.nbody.direct.f64",
     "fastest of 10-core Accelerate vForce vvrsqrt + vDSP (B=256/512/1024)",
     "bm_cpu_nbody_direct_f64 (10-core NEON FP64)", NBODY_CPU_DIRECT_F64_SIZES,
     "256", vs_nbody_prepare},
    {"gpu.nbody.verlet.f32",
     "fastest passing of MPSGraph multi-step Velocity-Verlet "
     "(L1/L0/exL1/exL0 + .ev) and 10-core vForce",
     "bm_gpu_nbody_verlet_steps (single-CB GPU FP32)",
     NBODY_GPU_VERLET_F32_SIZES, "256x4", vs_nbody_prepare},
    {"gpu.nbody.lj.f32",
     "fastest passing of 10-core Accelerate cell-list LJ and MPSGraph "
     "cell-list LJ (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_nbody_lj_forces (9-strip GPU FP32)", NBODY_GPU_LJ_F32_SIZES,
     "1024", vs_nbody_prepare},
    {"nbody.hetero.lj.f32",
     "fastest passing single-device Apple baseline (10-core Accelerate "
     "cell-list LJ and MPSGraph cell-list LJ + .ev)",
     "bm_gpu_nbody_lj_forces (HETERO GPU + 10-core NEON)",
     NBODY_HETERO_LJ_F32_SIZES, "1024", vs_nbody_prepare},
    // Whole-machine baremetal clustering and statistical ML engine: GPU and
    // whole-machine GPU+CPU K-Means assignment & 10-step Lloyd's, Dual-SME2
    // FP64 K-Means assignment, GPU and whole-machine GPU+CPU diagonal GMM EM,
    // and fused L2 logistic regression raced against MPSGraph (+ .ev) and
    // 10-core Accelerate.
    {"gpu.cluster.kmeans_assign.f32",
     "fastest of MPSGraph (L1/L0/exL1/exL0 + .ev) and Accelerate cblas_sgemm "
     "+ vDSP",
     "bm_gpu_cluster_kmeans_assign (simdgroup 8x8)",
     "65536x256x128 131072x256x128 262144x512x128 131072x1024x128",
     "256x16x32", vs_cluster_prepare},
    {"cluster.hetero.kmeans_fit.f32",
     "fastest single-device Apple baseline (unrolled 10-iter MPSGraph + .ev "
     "and Accelerate cblas_sgemm + vDSP)",
     "bm_gpu_cluster_kmeans_fit (HETERO 10-iter Lloyd)",
     "65536x256x128 131072x256x128 262144x256x128 131072x512x128",
     "256x16x32", vs_cluster_prepare},
    {"cpu.cluster.kmeans_assign.f64",
     "fastest of Accelerate cblas_dgemm + vDSP (chunked and full)",
     "bm_cpu_cluster_kmeans_assign (Dual-SME2 FP64)",
     "16384x128x64 32768x256x64 65536x256x64 32768x256x128",
     "256x16x32", vs_cluster_prepare},
    {"gpu.cluster.gmm_em.f32",
     "fastest of MPSGraph (L1/L0/exL1/exL0 + .ev) and Accelerate cblas_sgemm "
     "+ vForce",
     "bm_gpu_cluster_gmm_em (zero-mat fused GPU)",
     "65536x64x64 131072x64x64 131072x128x64 262144x64x64",
     "256x8x16", vs_cluster_prepare},
    {"cluster.hetero.gmm_em.f32",
     "fastest single-device Apple baseline (MPSGraph + .ev and Accelerate "
     "cblas_sgemm + vForce)",
     "bm_gpu_cluster_gmm_em (HETERO GPU + SME2/NEON)",
     "131072x64x64 262144x64x64 262144x128x64 524288x64x64",
     "256x8x16", vs_cluster_prepare},
    {"gpu.cluster.logreg.f32",
     "fastest of MPSGraph (L1/L0/exL1/exL0 + .ev) and Accelerate cblas_sgemv "
     "+ vForce (1T and 10-core GCD)",
     "bm_gpu_cluster_logreg_grad (1-pass fused GPU)",
     "65536x256 131072x256 262144x256 131072x512",
     "256x32", vs_cluster_prepare},
    // Whole-machine baremetal 3D computational geometry, Karras LBVH
    // construction, watertight ray-triangle tracing, exact 3D point-cloud
    // 1-NN and ball-radius search, and rigid 3D Kabsch ICP registration raced
    // against Metal MTLAccelerationStructure / raytracing::intersector,
    // MPSGraph, Accelerate, and 10-core GCD LBVH.
    {"gpu.geom.bvh_build.f32",
     "fastest of Metal MTLAccelerationStructure (fast/def + .ev) and 10-core "
     "GCD LBVH",
     "bm_gpu_geom_bvh_rebuild (Karras LBVH)",
     "65536 262144 524288 1048576", "1024", vs_geom_prepare},
    {"gpu.geom.raycast.f32",
     "fastest of Metal raytracing::intersector (fi/def/fast + .ev) and "
     "10-core GCD LBVH",
     "bm_gpu_geom_raycast (GPU Karras LBVH)",
     "131072x262144 262144x524288 524288x1048576 262144x2097152",
     "1024x1024", vs_geom_prepare},
    {"geom.hetero.raycast.f32",
     "fastest single-device baseline (Metal raytracing::intersector + .ev and "
     "10-core GCD LBVH)",
     "bm_gpu_geom_raycast (HETERO GPU + 10-core NEON)",
     "262144x524288 524288x1048576 524288x2097152 1048576x2097152",
     "1024x1024", vs_geom_prepare},
    {"gpu.geom.point_nn.f32",
     "fastest of 10-core GCD LBVH and MPSGraph brute-force 1-NN",
     "bm_gpu_geom_point_nn (GPU Karras LBVH)",
     "131072x131072 262144x262144 524288x524288 1048576x262144",
     "1024x1024", vs_geom_prepare},
    {"geom.hetero.radius.f32",
     "fastest single-device baseline (10-core GCD LBVH and MPSGraph)",
     "bm_gpu_geom_radius_count (HETERO GPU + 10-core NEON)",
     "262144x262144 524288x524288 1048576x524288 1048576x1048576",
     "1024x1024", vs_geom_prepare},
    {"geom.hetero.icp.f32",
     "fastest of 10-core GCD LBVH + Accelerate dgesvd_ ICP (10-iter)",
     "bm_gpu_geom_icp_fit (HETERO 10-iter Kabsch)",
     "65536x65536 131072x131072 262144x262144 524288x524288",
     "1024x1024", vs_geom_prepare},
    // Whole-machine baremetal numerical optimization, Kalman filtering &
    // quadratic programming: threadgroup-resident batched Joseph-form Kalman
    // filter (GPU and whole-machine GPU + 10-core NEON), single-CB batched
    // convex ADMM QP (GPU and whole-machine), 10-core Dual-SME2 FP64
    // multi-RHS NNLS, and fused GPU box-constrained L-BFGS-B.
    {"gpu.opt.kalman.f32",
     "fastest passing of 10-core Accelerate cblas/$NEWLAPACK/vDSP and "
     "MPSGraph (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_opt_kalman_filter (TG-resident GPU FP32)",
     OPT_GPU_KALMAN_F32_SIZES, "16x8x4x16", vs_opt_prepare},
    {"opt.hetero.kalman.f32",
     "fastest passing single-device Apple baseline (10-core Accelerate "
     "cblas/$NEWLAPACK/vDSP and MPSGraph + .ev)",
     "bm_gpu_opt_kalman_filter (HETERO GPU + 10-core NEON)",
     OPT_HETERO_KALMAN_F32_SIZES, "32x8x4x16", vs_opt_prepare},
    {"gpu.opt.qp.f32",
     "fastest passing of 10-core Accelerate cblas/$NEWLAPACK ADMM and "
     "MPSGraph (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_opt_qp_admm (single-CB GPU FP32)", OPT_GPU_QP_F32_SIZES,
     "16x16x32", vs_opt_prepare},
    {"opt.hetero.qp.f32",
     "fastest passing single-device Apple baseline (10-core Accelerate "
     "cblas/$NEWLAPACK ADMM and MPSGraph + .ev)",
     "bm_gpu_opt_qp_admm (HETERO GPU + 10-core NEON)", OPT_HETERO_QP_F32_SIZES,
     "32x16x32", vs_opt_prepare},
    {"cpu.opt.nnls.f64",
     "fastest passing of 10-core Accelerate cblas_dsyrk/dgemm + $NEWLAPACK "
     "BPP (dpotrf_/dposv_) and Lawson-Hanson",
     "bm_cpu_opt_nnls_f64 (Dual-SME2 + 10-core BPP)", OPT_CPU_NNLS_F64_SIZES,
     "64x32x4", vs_opt_prepare},
    {"gpu.opt.lbfgsb.f32",
     "fastest passing of MPSGraph manual/autograd L-BFGS-B (L1/L0/exL1/exL0 "
     "+ .ev) and Accelerate cblas+vForce (1T and 10-core GCD)",
     "bm_gpu_opt_lbfgsb (fused 1-pass GPU FP32)", OPT_GPU_LBFGSB_F32_SIZES,
     "1024x32", vs_opt_prepare},
    // Whole-machine baremetal columnar compression, SIMD vertical bit-packing,
    // Parquet BYTE_STREAM_SPLIT, hardware Castagnoli CRC32C, and parallel
    // BLAKE3-256 hashing raced against Apple Compression.framework,
    // CommonCrypto, Accelerate (vImage / vDSP), and 10-core GCD baselines.
    {"codec.hetero.blake3",
     "fastest of 10-core GCD CommonCrypto CC_SHA256 Merkle and 1T CC_SHA256",
     "bm_gpu_codec_blake3 (HETERO GPU + 10-core NEON)",
     "16777216 67108864 134217728 268435456", "524288", vs_codec_prepare},
    {"cpu.codec.crc32c",
     "fastest of 10-core GCD Castagnoli slice-by-8/4 and 1T slice-by-8",
     "bm_cpu_codec_crc32c (10-core ARMv8.1 __crc32cd + GF2)",
     "16777216 67108864 134217728 268435456", "262144", vs_codec_prepare},
    {"codec.hetero.lz4_enc",
     "fastest of 10-core GCD and 1T Apple Compression.framework LZ4_RAW",
     "bm_gpu_codec_lz4_compress (HETERO GPU + 10-core CPU)",
     "16777216 67108864 134217728 268435456", "262144", vs_codec_prepare},
    {"codec.hetero.lz4_dec",
     "fastest of 10-core GCD and 1T Apple Compression.framework LZ4_RAW",
     "bm_gpu_codec_lz4_decompress (HETERO GPU + 10-core NEON)",
     "16777216 67108864 134217728 268435456", "262144", vs_codec_prepare},
    {"codec.hetero.bitpack.u32",
     "fastest of 10-core GCD and 1T scalar bit-pack + unpack",
     "bm_gpu_codec_bitpack (HETERO GPU + 10-core NEON)",
     "16777216x12 33554432x10 67108864x12 67108864x16", "65536x12",
     vs_codec_prepare},
    {"codec.hetero.bss.f32",
     "fastest of Accelerate vImage (10c/auto), vDSP_mtrans, and 10-core GCD",
     "bm_gpu_codec_bss (HETERO GPU + 10-core NEON)",
     "16777216 33554432 67108864 134217728", "65536", vs_codec_prepare},
    // Whole-machine baremetal columnar relational analytics and OLAP query
    // engine: GPU predicate filter & order-preserving index compaction, GPU
    // and whole-machine GPU + 10-core CPU GROUP BY SUM/MIN/MAX/COUNT, GPU and
    // whole-machine L2-hot partitioned PK-FK inner equi-join, and single-pass
    // zero-materialization whole-machine filtered aggregation.
    {"gpu.olap.filter.f32",
     "fastest passing of MPSGraph nonZero/cumsum+scatter (L1/L0/exL1/exL0 + "
     ".ev), Accelerate vDSP+GCD, and 10-core GCD compaction",
     "bm_gpu_olap_filter_f32 (1-bit ballot GPU)", OLAP_GPU_FILTER_F32_SIZES,
     "65536", vs_olap_prepare},
    {"gpu.olap.group_agg.f32",
     "fastest passing of MPSGraph scatterAlongAxis (L1/L0/exL1/exL0 + .ev) "
     "and 10-core GCD privatized/partitioned GROUP BY",
     "bm_gpu_olap_group_agg (TG/part GPU F32)", OLAP_GPU_GROUP_AGG_F32_SIZES,
     "65536x64", vs_olap_prepare},
    {"olap.hetero.group_agg.f32",
     "fastest passing single-device baseline (MPSGraph scatterAlongAxis + .ev "
     "and 10-core GCD GROUP BY)",
     "bm_gpu_olap_group_agg (HETERO GPU + 10-core NEON)",
     OLAP_HETERO_GROUP_AGG_F32_SIZES, "65536x64", vs_olap_prepare},
    {"gpu.olap.hash_join.u32",
     "fastest passing of 10-core GCD flat/64-part radix hash join and "
     "MPSGraph scatter+gather+nonZero (+ .ev)",
     "bm_gpu_olap_hash_join (L2-hot radix GPU)", OLAP_GPU_HASH_JOIN_U32_SIZES,
     "4096x16384", vs_olap_prepare},
    {"olap.hetero.hash_join.u32",
     "fastest passing single-device baseline (10-core GCD flat/64-part radix "
     "hash join and MPSGraph + .ev)",
     "bm_gpu_olap_hash_join (HETERO GPU + 10-core NEON)",
     OLAP_HETERO_HASH_JOIN_U32_SIZES, "4096x16384", vs_olap_prepare},
    {"olap.hetero.filter_agg.f32",
     "fastest passing single-device baseline (MPSGraph masked reduction + "
     ".ev, Accelerate vDSP 1T/GCD, and 10-core GCD)",
     "bm_gpu_olap_filter_agg (HETERO 1-pass F32)",
     OLAP_HETERO_FILTER_AGG_F32_SIZES, "65536", vs_olap_prepare},
    // Whole-machine baremetal N-D tensor algebra, zero-copy permute, batched
    // strided GEMM, fused mode-n TTM, and single-pass 3D MTTKRP raced against
    // MPSMatrixMultiplication, MPSGraph (L1/L0/exL1/exL0 + .ev), and
    // Accelerate (1T and 10-core GCD cblas / vDSP).
    {"gpu.tensor.permute.f32",
     "fastest passing of MPSGraph transposeTensor (L1/L0/exL1/exL0 + .ev) "
     "and 1T/10-core GCD tiled copy",
     "bm_gpu_tensor_permute_f32 (GPU bank-free 4D permute)",
     TENSOR_GPU_PERMUTE_F32_SIZES, "4x8x16x16", vs_tensor_prepare},
    {"gpu.tensor.bmm.f32",
     "fastest passing of batched MPSMatrixMultiplication, MPSGraph matmul "
     "(L1/L0/exL1/exL0 + .ev), and 1T/10-core Accelerate cblas_sgemm",
     "bm_gpu_tensor_bmm_f32 (single-dispatch simdgroup BMM)",
     TENSOR_GPU_BMM_F32_SIZES, "4x32x32x32", vs_tensor_prepare},
    {"tensor.hetero.bmm.f32",
     "fastest passing single-device Apple baseline (batched "
     "MPSMatrixMultiplication, MPSGraph + .ev, 1T/10-core cblas_sgemm)",
     "bm_gpu_tensor_bmm_f32 (HETERO GPU + Dual-SME2)",
     TENSOR_HETERO_BMM_F32_SIZES, "8x64x64x64", vs_tensor_prepare},
    {"cpu.tensor.bmm.f64",
     "fastest passing of 1T, 10-core GCD, and B-way GCD Accelerate "
     "cblas_dgemm and vDSP_mmulD",
     "bm_cpu_tensor_bmm_f64 (Dual-SME2 FP64 BMM)",
     TENSOR_CPU_BMM_F64_SIZES, "4x32x32x32", vs_tensor_prepare},
    {"gpu.tensor.mttkrp.f32",
     "fastest passing of MPSGraph factored & Khatri-Rao MTTKRP "
     "(L1/L0/exL1/exL0 + .ev) and 1T/10-core Accelerate cblas+vDSP",
     "bm_gpu_tensor_mttkrp_f32 (single-pass fused 3D MTTKRP)",
     TENSOR_GPU_MTTKRP_F32_SIZES, "16x16x16x16", vs_tensor_prepare},
    {"tensor.hetero.ttm.f32",
     "fastest passing single-device Apple baseline (MPSGraph broadcast "
     "matmul + .ev, MPSMatrixMultiplication, 1T/10-core cblas_sgemm)",
     "bm_gpu_tensor_ttm_f32 (HETERO GPU + Dual-SME2 TTM)",
     TENSOR_HETERO_TTM_F32_SIZES, "8x16x16x8", vs_tensor_prepare},
    // Whole-machine baremetal computational genomics and sequence alignment
    // engine: GPU and whole-machine affine-gap DNA Smith-Waterman, GPU and
    // whole-machine multi-word bit-parallel Myers edit distance, whole-machine
    // canonical (w, k)-minimizer extraction, and whole-machine checkpointed
    // DNA FM-Index backward search.
    {"gpu.bio.sw.dna",
     "fastest of 10-core GCD Gotoh affine-gap DP (int32/int16)",
     "bm_gpu_bio_sw_score (simdgroup GPU DNA)", BIO_GPU_SW_DNA_SIZES,
     "64x64x64", vs_bio_prepare},
    {"bio.hetero.sw.dna",
     "fastest of 10-core GCD Gotoh affine-gap DP (int32/int16)",
     "bm_gpu_bio_sw_score (HETERO GPU + 10-core NEON)", BIO_HETERO_SW_DNA_SIZES,
     "64x64x64", vs_bio_prepare},
    {"gpu.bio.myers.ed",
     "fastest of 10-core GCD Wagner-Fischer DP (uint32/uint16)",
     "bm_gpu_bio_myers_ed (multi-word bit-parallel GPU)", BIO_GPU_MYERS_ED_SIZES,
     "64x64x64", vs_bio_prepare},
    {"bio.hetero.myers.ed",
     "fastest of 10-core GCD Wagner-Fischer DP (uint32/uint16)",
     "bm_gpu_bio_myers_ed (HETERO GPU + 10-core NEON+GPR)",
     BIO_HETERO_MYERS_ED_SIZES, "64x64x64", vs_bio_prepare},
    {"bio.hetero.minimizers",
     "fastest of 10-core GCD sliding-window monotonic deque and scan",
     "bm_gpu_bio_minimizers (HETERO GPU + 10-core CPU)",
     BIO_HETERO_MINIMIZERS_SIZES, "4096x7x11", vs_bio_prepare},
    {"bio.hetero.fm_search",
     "fastest of 10-core GCD FM-Index backward search (std/same-block)",
     "bm_gpu_bio_fm_count (HETERO shared-index GPU + 10-core CPU)",
     BIO_HETERO_FM_SEARCH_SIZES, "1024x4096x16", vs_bio_prepare},
    // Whole-machine baremetal cryptography, authenticated encryption, and
    // post-quantum NTT engine: 10-core ARMv8 Crypto AES-256-GCM, whole-machine
    // ChaCha20-Poly1305 AEAD, Metal GPU batched SHA-256, whole-machine binary
    // SHA-256 Merkle tree, and whole-machine FIPS 203 ML-KEM Kyber & 32-bit
    // FHE negacyclic NTT raced against Apple CommonCrypto and 10-core GCD.
    {"cpu.crypto.aes256_gcm",
     "fastest of 10-core GCD and 1T Apple CommonCrypto AES-256-CTR + exact "
     "GHASH",
     "bm_cpu_crypto_aes256_gcm_enc (10-core vaeseq+vmull_p64)",
     CRYPTO_CPU_AES_GCM_SIZES, "65536", vs_crypto_prepare},
    {"crypto.hetero.chacha20",
     "fastest of 10-core GCD and 1T RFC 8439 ChaCha20-Poly1305 AEAD",
     "bm_gpu_crypto_chacha20_poly1305_enc (HETERO GPU + 10-core NEON)",
     CRYPTO_HETERO_CHACHA_SIZES, "65536", vs_crypto_prepare},
    {"gpu.crypto.sha256.batch",
     "fastest of 10-core GCD and 1T Apple CommonCrypto CC_SHA256 batch",
     "bm_gpu_crypto_sha256_batch (GPU coalesced TG-staged)",
     CRYPTO_GPU_SHA_BATCH_SIZES, "1024x64", vs_crypto_prepare},
    {"crypto.hetero.merkle",
     "fastest of 10-core GCD and 1T Apple CommonCrypto CC_SHA256 Merkle tree",
     "bm_gpu_crypto_merkle_sha256 (HETERO GPU + 10-core vsha256)",
     CRYPTO_HETERO_MERKLE_SIZES, "1024x64", vs_crypto_prepare},
    {"crypto.hetero.ntt.kyber",
     "fastest of 10-core GCD and 1T FIPS 203 ML-KEM NTT + INTT",
     "bm_gpu_crypto_ntt_kyber (HETERO GPU + 10-core NEON)",
     CRYPTO_HETERO_NTT_KYBER_SIZES, "1024", vs_crypto_prepare},
    {"crypto.hetero.ntt.u32",
     "fastest of 10-core GCD and 1T 32-bit negacyclic NTT (q=998244353)",
     "bm_gpu_crypto_ntt_u32 (HETERO GPU + 10-core Shoup NEON)",
     CRYPTO_HETERO_NTT_U32_SIZES, "64x256", vs_crypto_prepare},
    // Whole-machine baremetal 3D Gaussian Splatting and differentiable tiled
    // rasterizer: whole-machine degree-3 SH EWA projection, GPU 64-bit
    // tile-depth radix sort and range extraction, GPU and whole-machine 16x16
    // forward alpha-blending rasterizer, differentiable back-to-front backward
    // rasterizer, and single-command-buffer end-to-end render pipeline.
    {"splat.hetero.project.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and 1T/10-core "
     "Accelerate vForce",
     "bm_gpu_splat_project_f32 (HETERO GPU + 10-core NEON)",
     SPLAT_PROJECT_SIZES, "4096", vs_splat_prepare},
    {"gpu.splat.bin_sort",
     "fastest passing of 1T/10-core GCD radix sort and MPSGraph argSort "
     "(L1/L0/exec + .ev)",
     "bm_gpu_splat_bin_sort (8-bank 64-bit GPU radix)", SPLAT_BIN_SORT_SIZES,
     "4096", vs_splat_prepare},
    {"gpu.splat.raster_fwd.f32",
     "fastest of 10-core GCD tiled alpha-blending rasterizer (scalar/vForce)",
     "bm_gpu_splat_raster_fwd_f32 (16x16 TG-staged GPU)", SPLAT_RASTER_SIZES,
     "2048x128x128", vs_splat_prepare},
    {"splat.hetero.raster_fwd.f32",
     "fastest of 10-core GCD tiled alpha-blending rasterizer (scalar/vForce)",
     "bm_gpu_splat_raster_fwd_f32 (HETERO GPU + 10-core NEON)",
     SPLAT_RASTER_SIZES, "2048x128x128", vs_splat_prepare},
    {"gpu.splat.raster_bwd.f32",
     "fastest of 10-core GCD back-to-front tiled backward rasterizer "
     "(scalar/vForce)",
     "bm_gpu_splat_raster_bwd_f32 (simdgroup-reduced GPU)", SPLAT_RASTER_SIZES,
     "2048x128x128", vs_splat_prepare},
    {"gpu.splat.render_e2e.f32",
     "10-core GCD end-to-end project + radix bin_sort + tiled raster_fwd",
     "bm_gpu_splat_render_f32 (single-CB GPU pipeline)", SPLAT_RASTER_SIZES,
     "2048x128x128", vs_splat_prepare},
    // Whole-machine baremetal 3D Computational Fluid Dynamics engine:
    // GPU 4-step and whole-machine single-step D3Q19 Lattice-Boltzmann BGK,
    // whole-machine 3D MacCormack advection, GPU 2-V-cycle 3D Geometric
    // Multigrid Poisson, whole-machine 3D divergence + pressure-gradient
    // projection, and single-CB 3D Navier-Stokes Chorin step raced against
    // Apple MPSGraph (L1/L0/exL1/exL0 + .ev) and 1T/10-core GCD baselines.
    {"gpu.cfd.lbm.d3q19.f32",
     "fastest of 10-core GCD and 1T 4-step D3Q19 LBM BGK",
     "bm_gpu_cfd_lbm_d3q19_step_f32 (GPU 4-step SoA)", CFD_LBM_SIZES,
     "16x16x16", vs_cfd_prepare},
    {"cfd.hetero.lbm.d3q19.f32",
     "fastest of 10-core GCD and 1T single-step D3Q19 LBM BGK",
     "bm_gpu_cfd_lbm_d3q19_step_f32 (HETERO GPU + 10-core NEON)",
     CFD_LBM_SIZES, "16x16x16", vs_cfd_prepare},
    {"cfd.hetero.advect.f32",
     "fastest of 10-core GCD and 1T 3D MacCormack velocity advection",
     "bm_gpu_cfd_advect_f32 (HETERO GPU + 10-core CPU)", CFD_ADVECT_SIZES,
     "16x16x16", vs_cfd_prepare},
    {"gpu.cfd.poisson_mg.f32",
     "fastest passing of 10-core GCD / 1T 2-V-cycle Geometric Multigrid and "
     "MPSGraph RBGS V-cycle (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_cfd_poisson_mg_f32 (GPU 2-V-cycle MG)", CFD_POISSON_MG_SIZES,
     "16x16x16", vs_cfd_prepare},
    {"cfd.hetero.divergence.f32",
     "fastest passing of MPSGraph div+project (L1/L0/exL1/exL0 + .ev), "
     "10-core GCD, and 1T",
     "bm_gpu_cfd_divergence+project (HETERO GPU + 10-core NEON)",
     CFD_DIV_PROJ_SIZES, "16x16x16", vs_cfd_prepare},
    {"gpu.cfd.ns_step.f32",
     "fastest of 10-core GCD and 1T 3D Navier-Stokes Chorin step",
     "bm_gpu_cfd_ns_step_f32 (single-CB GPU Chorin step)", CFD_NS_STEP_SIZES,
     "16x16x16", vs_cfd_prepare},
    // Whole-machine baremetal 256-bit BN254 Montgomery prime-field arithmetic,
    // large single-polynomial BN254 Fr NTT, GPU and whole-machine BN254 G1
    // signed-window Pippenger MSM, and whole-machine Poseidon2 binary ZK
    // Merkle tree.
    {"zk.hetero.fr_mul",
     "fastest of 10-core GCD and 1T portable 256-bit BN254 Fr CIOS mul",
     "bm_gpu_zk_fr_mul (HETERO GPU + 10-core ARM64 CIOS)", ZK_FR_MUL_SIZES,
     "65536", vs_zk_prepare},
    {"zk.hetero.fr_inv",
     "fastest of 10-core GCD and 1T portable BN254 Fr Montgomery batch inv",
     "bm_gpu_zk_fr_inv_batch (HETERO GPU + 10-core L1-tiled inv)",
     ZK_FR_INV_SIZES, "16384", vs_zk_prepare},
    {"zk.hetero.ntt.bn254",
     "fastest of 10-core GCD and 1T portable BN254 Fr Cooley-Tukey NTT",
     "bm_gpu_zk_fr_ntt (HETERO Two-CB Four-Step GPU + 10-core)", ZK_NTT_SIZES,
     "16384", vs_zk_prepare},
    {"gpu.zk.msm.bn254",
     "fastest of 10-core GCD and 1T signed-window Pippenger BN254 G1 MSM",
     "bm_gpu_zk_bn254_msm (GPU radix-sorted Pippenger)", ZK_MSM_SIZES, "4096",
     vs_zk_prepare},
    {"zk.hetero.msm.bn254",
     "fastest of 10-core GCD and 1T signed-window Pippenger BN254 G1 MSM",
     "bm_gpu_zk_bn254_msm (HETERO GPU + 10-core Batch-Affine Pippenger)",
     ZK_MSM_SIZES, "4096", vs_zk_prepare},
    {"zk.hetero.poseidon2.merkle",
     "fastest of 10-core GCD and 1T portable BN254 Fr Poseidon2 Merkle tree",
     "bm_gpu_zk_poseidon2_merkle (HETERO GPU + 10-core Poseidon2)",
     ZK_MERKLE_SIZES, "4096", vs_zk_prepare},
    // Whole-machine baremetal histogram GBDT and forest inference engine:
    // GPU and whole-machine 256-bin histogram build, whole-machine quantile
    // binning, single-CB GPU multi-tree training, and GPU & whole-machine
    // batched forest inference raced against MPSGraph, Accelerate, and GCD.
    {"gpu.gbdt.hist.f32",
     "fastest passing of MPSGraph scatterAlongAxis (L1/L0/exL1/exL0 + .ev) "
     "and 10-core GCD / 1T histogram build",
     "bm_gpu_gbdt_hist_f32 (4-bank GPU histogram)", GBDT_HIST_SIZES,
     "4096x16", vs_gbdt_prepare},
    {"gbdt.hetero.hist.f32",
     "fastest passing single-device baseline (MPSGraph scatterAlongAxis + .ev "
     "and 10-core GCD / 1T histogram build)",
     "bm_gpu_gbdt_hist_f32 (HETERO GPU + 10-core NEON)", GBDT_HIST_SIZES,
     "4096x16", vs_gbdt_prepare},
    {"gbdt.hetero.quantize.f32",
     "fastest passing of MPSGraph binary-search (L1/L0/exL1/exL0 + .ev), "
     "Accelerate vDSP_mtrans + GCD, and 10-core GCD / 1T quantize",
     "bm_gpu_gbdt_quantize_f32 (HETERO GPU + 10-core NEON)",
     GBDT_QUANTIZE_SIZES, "4096x16", vs_gbdt_prepare},
    {"gpu.gbdt.train.f32",
     "fastest of 10-core GCD and 1T histogram GBDT trainer (exact sibling sub)",
     "bm_gpu_gbdt_train_f32 (single-CB GPU multi-tree trainer)",
     GBDT_TRAIN_SIZES, "2048x16x4x4", vs_gbdt_prepare},
    {"gpu.gbdt.predict.f32",
     "fastest passing of MPSGraph tree-ensemble gather (L1/L0/exL1/exL0 + .ev) "
     "and 10-core GCD / 1T forest inference",
     "bm_gpu_gbdt_predict_packed_f32 (TG-staged GPU forest)",
     GBDT_PREDICT_SIZES, "4096x16x4x16", vs_gbdt_prepare},
    {"gbdt.hetero.predict.f32",
     "fastest passing single-device baseline (MPSGraph tree-ensemble gather + "
     ".ev and 10-core GCD / 1T forest inference)",
     "bm_gpu_gbdt_predict_packed_f32 (HETERO GPU + 10-core NEON)",
     GBDT_PREDICT_SIZES, "4096x16x4x16", vs_gbdt_prepare},
    // Whole-machine Optimal Transport: zero-materialization Flash-Sinkhorn,
    // Flash barycentric transport map, explicit dense-cost Sinkhorn, Sliced
    // Wasserstein-2, and parallel Bertsekas Auction linear assignment.
    {"gpu.ot.sinkhorn.f32",
     "fastest of MPSGraph explicit-cost Sinkhorn and Accelerate sgemm+GCD",
     "bm_gpu_ot_sinkhorn_f32 (GPU 64x64 Flash-Sinkhorn)", OT_GPU_SINKHORN_SIZES,
     "2048x2048x64", vs_ot_prepare},
    {"ot.hetero.sinkhorn.f32",
     "fastest of MPSGraph explicit-cost Sinkhorn and Accelerate sgemm+GCD",
     "bm_gpu_ot_sinkhorn_f32 (HETERO GPU + Dual-SME2 Flash-Sinkhorn)",
     OT_HETERO_SINKHORN_SIZES, "4096x4096x64", vs_ot_prepare},
    {"gpu.ot.barycentric.f32",
     "fastest of MPSGraph softmax*V and Accelerate tiled sgemm+GCD",
     "bm_gpu_ot_barycentric_map_f32 (GPU Flash Barycentric Map)",
     OT_GPU_BARYCENTRIC_SIZES, "4096x4096x64", vs_ot_prepare},
    {"gpu.ot.sinkhorn_dense.f32",
     "fastest of MPSGraph logsumexp and Accelerate vForce+GCD",
     "bm_gpu_ot_sinkhorn_dense_f32 (GPU single-CB coalesced Sinkhorn)",
     OT_GPU_DENSE_SIZES, "1024x1024", vs_ot_prepare},
    {"ot.hetero.sliced_w2.f32",
     "fastest of MPSGraph matmul+sort and Accelerate sgemm+vDSP_vsort",
     "bm_gpu_ot_sliced_wasserstein_f32 (HETERO GPU 2D-Radix + Dual-SME2)",
     OT_HETERO_SW2_SIZES, "16384x64x128", vs_ot_prepare},
    {"gpu.ot.auction.f32",
     "fastest of 10-core GCD Auction and 1T exact Kuhn-Munkres Hungarian",
     "bm_gpu_ot_auction_f32 (GPU indirect-queue Bertsekas Auction)",
     OT_GPU_AUCTION_SIZES, "256x256", vs_ot_prepare},
    // Whole-machine baremetal sequence DP and structured prediction engine:
    // GPU and whole-machine log-domain CTC loss+grad, GPU and whole-machine
    // anti-diagonal Soft-DTW forward+backward, single-CB GPU CRF marginals +
    // Viterbi decoding, and whole-machine CTC prefix beam search raced against
    // Apple MPSGraph (L1/L0/exL1/exL0 + .ev) and 10-core Accelerate/GCD.
    {"gpu.seq.ctc.f32",
     "fastest passing of MPSGraph CTC (L1/L0/exL1/exL0 + .ev) and 10-core "
     "Accelerate/GCD CTC loss+grad",
     "bm_gpu_seq_ctc_loss_grad_f32 (fused GPU CTC)", SEQ_GPU_CTC_SIZES,
     "4x16x4x16", vs_seq_prepare},
    {"seq.hetero.ctc.f32",
     "fastest passing single-device baseline (MPSGraph CTC + .ev and 10-core "
     "Accelerate/GCD CTC loss+grad)",
     "bm_gpu_seq_ctc_loss_grad_f32 (HETERO GPU + 10-core NEON)",
     SEQ_HETERO_CTC_SIZES, "8x16x4x16", vs_seq_prepare},
    {"gpu.seq.soft_dtw.f32",
     "fastest passing of 10-core Accelerate/GCD Soft-DTW and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_seq_soft_dtw_f32 (wavefront GPU Soft-DTW)", SEQ_GPU_SDTW_SIZES,
     "4x16x16x8", vs_seq_prepare},
    {"seq.hetero.soft_dtw.f32",
     "fastest passing single-device baseline (10-core Accelerate/GCD Soft-DTW "
     "and MPSGraph + .ev)",
     "bm_gpu_seq_soft_dtw_f32 (HETERO GPU + 10-core NEON)",
     SEQ_HETERO_SDTW_SIZES, "8x16x16x8", vs_seq_prepare},
    {"gpu.seq.crf_viterbi.f32",
     "fastest passing of MPSGraph CRF+Viterbi (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate/GCD CRF+Viterbi",
     "bm_gpu_seq_crf+viterbi_encode (single-CB GPU)", SEQ_GPU_CRF_VIT_SIZES,
     "4x16x8", vs_seq_prepare},
    {"seq.hetero.ctc_beam.f32",
     "fastest of 10-core Accelerate/GCD and 1T CTC prefix beam search",
     "bm_gpu_seq_ctc_beam_search_f32 (HETERO GPU + 10-core NEON)",
     SEQ_HETERO_BEAM_SIZES, "8x16x64x4", vs_seq_prepare},
    // Whole-machine 3D Matrix-Free Tetrahedral FEM & Hyperelastic Solid
    // Mechanics: Stable Neo-Hookean forces + energy, linear elasticity K * u,
    // single-CB 3x3 Block-Jacobi PCG, and single-CB explicit Verlet dynamics.
    {"gpu.fem.neohookean.f32",
     "fastest of MPSGraph (L1/L0/exL1/exL0 + .ev) and 10-core GCD Neo-Hookean",
     "bm_gpu_fem_tet_neohookean_f32 (GPU Stable Neo-Hookean)",
     FEM_GPU_NH_SIZES, "16x16x16", vs_fem_prepare},
    {"fem.hetero.neohookean.f32",
     "fastest single-device baseline (MPSGraph + .ev and 10-core GCD)",
     "bm_gpu_fem_tet_neohookean_f32 (HETERO GPU + 10-core NEON)",
     FEM_HETERO_NH_SIZES, "16x16x16", vs_fem_prepare},
    {"gpu.fem.stiffness.f32",
     "fastest of Apple Accelerate Sparse BLAS (sym/ord) and 10-core GCD K * u",
     "bm_gpu_fem_tet_stiffness_f32 (GPU matrix-free K * u)",
     FEM_GPU_STIFF_SIZES, "16x16x16", vs_fem_prepare},
    {"fem.hetero.stiffness.f32",
     "fastest single-device baseline (Accelerate Sparse BLAS and 10-core GCD)",
     "bm_gpu_fem_tet_stiffness_f32 (HETERO GPU + 10-core NEON K * u)",
     FEM_HETERO_STIFF_SIZES, "16x16x16", vs_fem_prepare},
    {"gpu.fem.pcg.f32",
     "fastest of Apple Accelerate SparseSolve CG (sym/ord) and 10-core GCD PCG",
     "bm_gpu_fem_tet_pcg_solve_f32 (single-CB GPU Block-Jacobi PCG)",
     FEM_GPU_PCG_SIZES, "12x12x12", vs_fem_prepare},
    {"gpu.fem.explicit.f32",
     "fastest of 10-core GCD and 1T multi-step Velocity-Verlet hyperelasticity",
     "bm_gpu_fem_tet_explicit_steps_f32 (single-CB GPU Verlet)",
     FEM_GPU_EXPLICIT_SIZES, "16x16x16x4", vs_fem_prepare},
    // Whole-machine baremetal computed tomography and inverse Radon engine:
    // 2D parallel-beam Radon forward projection, single-CB 2D FBP with
    // baremetal FFT ramp filter, single-CB iterative SIRT, GPU & whole-machine
    // 3D circular cone-beam FDK, and single-CB 3D Chambolle-Pock TV denoising
    // raced against Apple Accelerate vDSP, MPSGraph (L1/L0/exL1/exL0 + .ev),
    // and zero-malloc 10-core GCD baselines.
    {"gpu.tomo.radon2d.f32",
     "fastest passing of MPSGraph sampleGrid (L1/L0/exL1/exL0 + .ev) and "
     "10-core GCD Radon2D",
     "bm_gpu_tomo_radon2d_f32 (GPU ray-driven bilinear)",
     TOMO_GPU_RADON2D_SIZES, "64x64x32", vs_tomo_prepare},
    {"gpu.tomo.fbp2d.f32",
     "fastest passing of MPSGraph FFT+sampleGrid (L1/L0/exL1/exL0 + .ev) and "
     "vDSP_fft + 10-core GCD FBP2D",
     "bm_gpu_tomo_fbp2d_f32 (single-CB GPU FFT+BP)", TOMO_GPU_FBP2D_SIZES,
     "64x64x32", vs_tomo_prepare},
    {"gpu.tomo.sirt2d.f32",
     "10-core zero-malloc GCD exact-adjoint SIRT2D",
     "bm_gpu_tomo_sirt2d_f32 (single-CB GPU SIRT)", TOMO_GPU_SIRT2D_SIZES,
     "32x32x24x4", vs_tomo_prepare},
    {"gpu.tomo.fdk3d.f32",
     "Accelerate vDSP_fft + 10-core Z-amortized GCD 3D FDK",
     "bm_gpu_tomo_fdk3d_f32 (single-CB GPU 8Z FDK)", TOMO_GPU_FDK3D_SIZES,
     "32x32x32x24", vs_tomo_prepare},
    {"tomo.hetero.fdk3d.f32",
     "Accelerate vDSP_fft + 10-core Z-amortized GCD 3D FDK",
     "bm_gpu_tomo_fdk3d_f32 (HETERO GPU + 10-core NEON 3D FDK)",
     TOMO_HETERO_FDK3D_SIZES, "32x32x32x24", vs_tomo_prepare},
    {"gpu.tomo.tv3d.f32",
     "fastest passing of MPSGraph TV3D (L1/L0/exL1/exL0 + .ev) and 10-core "
     "GCD Chambolle-Pock TV3D",
     "bm_gpu_tomo_tv_denoise_f32 (single-CB 2.5D GPU TV3D)",
     TOMO_GPU_TV3D_SIZES, "16x16x16x8", vs_tomo_prepare},
    // Whole-machine baremetal Bayesian inference, HMC/NUTS, SVGD, PT-MALA, and
    // multi-chain convergence diagnostics raced against Apple Accelerate
    // (cblas_sgemm, vDSP_fft, vForce), MPSGraph (L1/L0/exL1/exL0 + .ev), and
    // zero-malloc 10-core GCD baselines.
    {"gpu.mcmc.hmc_mvn.f32",
     "fastest of Accelerate cblas_sgemm, 10-core GCD, and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_mcmc_hmc_f32 (single-CB GPU MVN HMC)", MCMC_GPU_HMC_MVN_SIZES,
     "128x32x4x4", vs_mcmc_prepare},
    {"mcmc.hetero.hmc_logreg.f32",
     "fastest single-device baseline (Accelerate cblas_sgemm + vForce and "
     "MPSGraph + .ev)",
     "bm_gpu_mcmc_hmc_f32 (HETERO GPU + Dual-SME2 LogReg HMC)",
     MCMC_HETERO_LOGREG_SIZES, "64x32x256x4", vs_mcmc_prepare},
    {"mcmc.hetero.nuts.f32",
     "fastest of 10-core GCD NUTS, Accelerate cblas_sgemm NUTS, and 1T NUTS",
     "bm_gpu_mcmc_nuts_f32 (HETERO GPU + 10-core NEON NUTS)",
     MCMC_HETERO_NUTS_SIZES, "64x32x4x4", vs_mcmc_prepare},
    {"gpu.mcmc.svgd.f32",
     "fastest of Accelerate cblas_sgemm + vForce and MPSGraph O(M^2) "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_mcmc_svgd_f32 (zero-mat tiled GPU SVGD)", MCMC_GPU_SVGD_SIZES,
     "64x32x4", vs_mcmc_prepare},
    {"gpu.mcmc.pt_mala.f32",
     "fastest of 10-core GCD PT-MALA and MPSGraph (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_mcmc_pt_mala_f32 (single-CB GPU PT-MALA)", MCMC_GPU_PT_MALA_SIZES,
     "16x4x16x8", vs_mcmc_prepare},
    {"mcmc.hetero.diagnostics.f32",
     "fastest of Accelerate vDSP_fft (10-core/1T) and MPSGraph FFT "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_mcmc_diagnostics_f32 (HETERO GPU + 10-core NEON FFT)",
     MCMC_HETERO_DIAG_SIZES, "4x64x16", vs_mcmc_prepare},
    // Whole-machine baremetal 3D Yee Maxwell FDTD electromagnetics, uniaxial
    // CPML absorbing boundaries, Drude-Lorentz ADE dispersion, and running
    // DFT / Poynting flux engine raced against Apple MPSGraph
    // (L1/L0/exL1/exL0 + .ev), Accelerate (cblas_sgemm / vDSP), and
    // zero-malloc 10-core GCD baselines.
    {"gpu.em.yee.f32",
     "fastest passing of MPSGraph slice-shift (L1/L0/exL1/exL0 + .ev), "
     "10-core vDSP/GCD, and 10-core GCD 3D Yee",
     "bm_gpu_em_fdtd_step_f32 (single-CB 2.5D GPU Yee)", EM_GPU_YEE_SIZES,
     "16x16x16x4", vs_em_prepare},
    {"em.hetero.yee.f32",
     "fastest passing single-device baseline (MPSGraph + .ev, 10-core "
     "vDSP/GCD, and 10-core GCD 3D Yee)",
     "bm_gpu_em_fdtd_step_f32 (HETERO Z-slab GPU + 10-core NEON)",
     EM_HETERO_YEE_SIZES, "16x16x16x1", vs_em_prepare},
    {"gpu.em.cpml.f32",
     "fastest passing of MPSGraph compact-psi CPML (L1/L0/exL1/exL0 + .ev) "
     "and 10-core GCD / 1T CPML",
     "bm_gpu_em_cpml_step_f32 (single-CB 2.5D GPU CPML)", EM_GPU_CPML_SIZES,
     "16x16x16x2", vs_em_prepare},
    {"gpu.em.ade.f32",
     "fastest passing of MPSGraph 2-pole Drude-Lorentz (L1/L0/exL1/exL0 + "
     ".ev) and 10-core GCD / 1T ADE",
     "bm_gpu_em_ade_step_f32 (single-CB 2.5D GPU ADE)", EM_GPU_ADE_SIZES,
     "16x16x16x2", vs_em_prepare},
    {"gpu.em.dft.f32",
     "fastest passing of Accelerate cblas_sgemm, 10-core vDSP/GCD, and "
     "MPSGraph matmul+add (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_em_dft_accum_f32 (4-freq TG-staged GPU DFT)", EM_GPU_DFT_SIZES,
     "16x16x8x4", vs_em_prepare},
    {"em.hetero.poynting.f32",
     "fastest passing single-device baseline (MPSGraph + .ev, 10-core "
     "vDSP/GCD, and 10-core GCD Poynting)",
     "bm_gpu_em_poynting_f32 (HETERO F-slab GPU + 10-core NEON)",
     EM_HETERO_POYNTING_SIZES, "16x16x8", vs_em_prepare},
    // Whole-machine baremetal quantum circuit statevector simulator, fused
    // multi-qubit gate-block executor, Pauli Hamiltonian expectation, and
    // O(2)-statevector adjoint-state differentiation raced against Apple
    // MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (cblas_cgemm, vDSP), and
    // zero-malloc 10-core GCD baselines.
    {"gpu.qsim.gate2q.f32",
     "fastest of MPSGraph matmul (L1/L0/exL1/exL0 + .ev), Accelerate "
     "cblas_cgemm, and 10-core GCD",
     "bm_gpu_qsim_apply_2q_f32 (GPU U(4) gate)", QSIM_GPU_GATE2Q_SIZES, "14",
     vs_qsim_prepare},
    {"gpu.qsim.circuit.f32",
     "fastest of MPSGraph circuit (L1/L0/exL1/exL0 + .ev) and 10-core GCD",
     "bm_gpu_qsim_run_circuit_f32 (GPU k<=6 fused)", QSIM_GPU_CIRCUIT_SIZES,
     "12x4", vs_qsim_prepare},
    {"qsim.hetero.circuit.f32",
     "fastest single-device baseline (MPSGraph + .ev and 10-core GCD)",
     "bm_gpu_qsim_run_circuit_f32 (HETERO GPU + 10-core NEON)",
     QSIM_HETERO_CIRCUIT_SIZES, "14x4", vs_qsim_prepare},
    {"gpu.qsim.qft.f32",
     "fastest of MPSGraph QFT (L1/L0/exL1/exL0 + .ev) and 10-core GCD",
     "bm_gpu_qsim_run_circuit_f32 (GPU fused QFT)", QSIM_GPU_QFT_SIZES, "12",
     vs_qsim_prepare},
    {"qsim.hetero.pauli.f32",
     "fastest single-device baseline (MPSGraph + .ev, Accelerate vDSP, and "
     "10-core GCD)",
     "bm_gpu_qsim_pauli_expect_f32 (HETERO 1-pass F32)",
     QSIM_HETERO_PAULI_SIZES, "14x16", vs_qsim_prepare},
    {"gpu.qsim.adjoint.f32",
     "fastest of MPSGraph autodiff adjoint (L1/L0/exL1/exL0 + .ev) and "
     "10-core GCD",
     "bm_gpu_qsim_adjoint_grad_f32 (single-CB GPU adjoint)",
     QSIM_GPU_ADJOINT_SIZES, "10x3", vs_qsim_prepare},
    // Whole-machine baremetal quantitative finance, PDE pricing (1D
    // Crank-Nicolson / Rannacher American PDE, 2D Heston Craig-Sneyd ADI),
    // Longstaff-Schwartz American Monte Carlo, and Portfolio VaR/CVaR engine
    // raced against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
    // (vForce, cblas_sgemm, vDSP_vsort), and zero-malloc 10-core GCD.
    {"fin.hetero.bsm_greeks.f32",
     "fastest passing single-device baseline (MPSGraph + .ev, 10-core "
     "Accelerate vForce, and 10-core GCD)",
     "bm_gpu_fin_bsm_greeks_f32 (HETERO GPU + 10-core NEON)",
     FIN_HETERO_BSM_SIZES, "4096", vs_fin_prepare},
    {"gpu.fin.implied_vol.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate vForce/GCD, and 10-core GCD Halley IV",
     "bm_gpu_fin_implied_vol_f32 (GPU Halley/log-price IV)", FIN_GPU_IV_SIZES,
     "2048", vs_fin_prepare},
    {"gpu.fin.pde1d_american.f32",
     "fastest passing of 10-core zero-malloc GCD Brennan-Schwartz and "
     "MPSGraph (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_fin_pde_1d_f32 (GPU simdgroup Howard LCP)", FIN_GPU_PDE1D_SIZES,
     "8x32x16", vs_fin_prepare},
    {"gpu.fin.heston_adi.f32",
     "fastest passing of 10-core zero-malloc GCD Craig-Sneyd ADI and "
     "MPSGraph (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_fin_heston_adi_f32 (single-CB GPU Craig-Sneyd ADI)",
     FIN_GPU_HESTON_SIZES, "2x32x16x8", vs_fin_prepare},
    {"gpu.fin.lsm_american.f32",
     "fastest passing of 10-core Accelerate/GCD LSM and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_fin_lsm_american_f32 (single-CB GPU Laguerre LSM)",
     FIN_GPU_LSM_SIZES, "1024x8", vs_fin_prepare},
    {"fin.hetero.portfolio_var.f32",
     "fastest passing single-device baseline (Accelerate tiled/full "
     "cblas_sgemm+vForce+vDSP_vsort and MPSGraph + .ev)",
     "bm_gpu_fin_portfolio_var_f32 (HETERO MMA + 10-core NEON VaR)",
     FIN_HETERO_VAR_SIZES, "4096x16", vs_fin_prepare},
    // Whole-machine baremetal articulated rigid-body dynamics (RNEA, CRBA,
    // O(N) ABA), single-CB multi-step PGS Coulomb contact LCP rollout, and
    // batched finite-horizon Riccati iLQR trajectory optimization raced against
    // Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate ($NEWLAPACK/cblas),
    // and zero-malloc 10-core GCD baselines.
    {"robotics.hetero.rnea.f32",
     "fastest passing of MPSGraph RNEA (L1/L0/exL1/exL0 + .ev) and 10-core "
     "GCD / 1T",
     "bm_gpu_robotics_rnea_f32 (HETERO GPU + 10-core NEON)",
     ROBOTICS_HETERO_RNEA_SIZES, "128x12", vs_robotics_prepare},
    {"gpu.robotics.crba.f32",
     "fastest passing of MPSGraph CRBA (L1/L0/exL1/exL0 + .ev) and 10-core "
     "GCD / 1T",
     "bm_gpu_robotics_crba_f32 (GPU parallel-column CRBA)",
     ROBOTICS_GPU_CRBA_SIZES, "64x12", vs_robotics_prepare},
    {"gpu.robotics.aba.f32",
     "fastest of 10-core GCD Featherstone ABA, Accelerate $NEWLAPACK "
     "CRBA+Cholesky, and 1T",
     "bm_gpu_robotics_aba_f32 (GPU O(N) ABA)", ROBOTICS_GPU_ABA_SIZES,
     "128x12", vs_robotics_prepare},
    {"robotics.hetero.aba.f32",
     "fastest single-device baseline (10-core GCD ABA, Accelerate $NEWLAPACK "
     "CRBA+Cholesky, and 1T)",
     "bm_gpu_robotics_aba_f32 (HETERO GPU + 10-core NEON O(N) ABA)",
     ROBOTICS_HETERO_ABA_SIZES, "128x18", vs_robotics_prepare},
    {"gpu.robotics.contact_rollout.f32",
     "fastest of 10-core GCD, Accelerate $NEWLAPACK, and 1T multi-step "
     "PGS-LCP rollout",
     "bm_gpu_robotics_step_contact_f32 (single-CB GPU PGS-LCP)",
     ROBOTICS_GPU_CONTACT_SIZES, "32x12x4", vs_robotics_prepare},
    {"gpu.robotics.ilqr.f32",
     "fastest passing of 10-core Accelerate/GCD and MPSGraph iLQR "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_robotics_ilqr_f32 (single-CB TG-resident GPU iLQR)",
     ROBOTICS_GPU_ILQR_SIZES, "16x8x4x10", vs_robotics_prepare},
    // Whole-machine Visual-Inertial Odometry, Matrix-Free Schur-Complement
    // Sparse Bundle Adjustment, and SE(3) Pose-Graph SLAM cases against Apple
    // MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate ($NEWLAPACK dense Schur &
    // SparseSolve), and 10-core zero-malloc GCD baselines.
    {"slam.hetero.imu_preint.f32",
     "fastest passing of 10-core zero-malloc GCD and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_slam_imu_preint_f32 (HETERO Metal + 10-core NEON Forster IMU)",
     SLAM_HETERO_IMU_SIZES, "512x25", vs_slam_prepare},
    {"gpu.slam.reproj_jac.f32",
     "fastest passing of 10-core zero-malloc GCD and MPSGraph "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_slam_reproj_jac_f32 (Metal Brown-Conrady IRLS + Jacobians)",
     SLAM_GPU_REPROJ_SIZES, "65536", vs_slam_prepare},
    {"slam.hetero.reproj_jac.f32",
     "fastest passing single-device baseline (10-core zero-malloc GCD and "
     "MPSGraph L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_slam_reproj_jac_f32 (HETERO Metal + 10-core NEON reprojection)",
     SLAM_HETERO_REPROJ_SIZES, "65536", vs_slam_prepare},
    {"gpu.slam.ba_schur_lm.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK dense Schur and "
     "10-core zero-malloc GCD matrix-free PCG",
     "bm_gpu_slam_ba_lm_f32 (single-CB GPU matrix-free Schur-complement LM)",
     SLAM_GPU_BA_SIZES, "32x1024x8192", vs_slam_prepare},
    {"slam.hetero.ba_schur_lm.f32",
     "fastest passing single-device baseline (10-core Accelerate $NEWLAPACK "
     "dense Schur and 10-core zero-malloc GCD matrix-free PCG)",
     "bm_gpu_slam_ba_lm_f32 (HETERO additive-Schur Metal + 10-core NEON LM)",
     SLAM_HETERO_BA_SIZES, "32x1024x8192", vs_slam_prepare},
    {"gpu.slam.pgo_se3.f32",
     "fastest passing of 10-core Accelerate SparseSolve and 10-core "
     "zero-malloc GCD SE(3) PGO",
     "bm_gpu_slam_pgo_lm_f32 (single-CB GPU SE(3) Pose-Graph LM + BJ-PCG)",
     SLAM_GPU_PGO_SIZES, "512x2048", vs_slam_prepare},
    // Whole-machine baremetal multi-level 1D/2D/3D lifting-scheme DWT/IDWT,
    // single-CB 2D wavelet denoising, and single-CB FISTA CS-MRI reconstruction
    // cases against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate vDSP,
    // and 10-core zero-malloc GCD baselines.
    {"wavelet.hetero.dwt1d_cdf97.f32",
     "fastest passing of MPSGraph 4-level CDF-9/7 (L1/L0/exL1/exL0 + .ev) "
     "and 10-core vDSP/GCD",
     "bm_gpu_wavelet_dwt_1d_f32 (HETERO Metal + 10-core NEON CDF-9/7)",
     WAVELET_HETERO_1D_SIZES, "256x1024", vs_wavelet_prepare},
    {"gpu.wavelet.dwt2d_cdf97.f32",
     "fastest passing of MPSGraph 4-level 2D CDF-9/7 (L1/L0/exL1/exL0 + .ev) "
     "and 10-core vDSP/GCD",
     "bm_gpu_wavelet_dwt_2d_f32 (fused 32x64 tile Metal CDF-9/7)",
     WAVELET_GPU_2D_SIZES, "256x256", vs_wavelet_prepare},
    {"wavelet.hetero.dwt2d_batch.f32",
     "fastest passing single-device baseline (MPSGraph L1/L0/exL1/exL0 + .ev "
     "and 10-core vDSP/GCD)",
     "bm_gpu_wavelet_dwt_2d_f32 (HETERO Metal + 10-core NEON batched 2D)",
     WAVELET_HETERO_2D_BATCH_SIZES, "4x256x256", vs_wavelet_prepare},
    {"wavelet.hetero.dwt3d_cdf53.f32",
     "fastest passing of MPSGraph 3-level 3D CDF-5/3 (L1/L0/exL1/exL0 + .ev) "
     "and 10-core vDSP/GCD",
     "bm_gpu_wavelet_dwt_3d_f32 (HETERO Z/Y-slab Metal + 10-core NEON 3D)",
     WAVELET_HETERO_3D_SIZES, "32x32x32", vs_wavelet_prepare},
    {"gpu.wavelet.denoise2d.f32",
     "fastest passing of MPSGraph MAD+VisuShrink denoise (L1/L0/exL1/exL0 + "
     ".ev) and 10-core vDSP/GCD",
     "bm_gpu_wavelet_denoise_2d_f32 (single-CB Metal radix-MAD denoiser)",
     WAVELET_GPU_DENOISE_SIZES, "256x256", vs_wavelet_prepare},
    {"gpu.wavelet.cs_mri.f32",
     "fastest passing of MPSGraph FFT+FISTA (L1/L0/exL1/exL0 + .ev) and "
     "10-core vDSP_fft/GCD",
     "bm_gpu_wavelet_cs_mri_f32 (single-CB Metal FISTA CS-MRI)",
     WAVELET_GPU_CSMRI_SIZES, "64x64x20", vs_wavelet_prepare},
    // Whole-machine baremetal stiff and non-stiff batched ODE (DOPRI5/Tsit5,
    // L-stable ROS4/SDIRK34), O(1)-memory continuous-depth Neural-ODE adjoint,
    // and antithetic coupled Milstein SDE engine raced against Apple MPSGraph
    // (L1/L0/exL1/exL0 + .ev, including autodiff), Accelerate ($NEWLAPACK,
    // cblas_sgemm, vForce), and zero-malloc 10-core GCD baselines.
    {"gpu.ode.rk45_kepler.f32",
     "fastest passing of MPSGraph RK4 (L1/L0/exL1/exL0 + .ev) and zero-malloc "
     "10-core GCD / 1T DOPRI5",
     "bm_gpu_ode_rk45_f32 (GPU Kepler4 DOPRI5)", ODE_GPU_KEPLER_SIZES, "1024",
     vs_ode_prepare},
    {"ode.hetero.rk45_lorenz.f32",
     "fastest passing single-device baseline (MPSGraph + .ev and zero-malloc "
     "10-core GCD / 1T Tsit5)",
     "bm_gpu_ode_rk45_f32 (HETERO GPU + 10-core NEON Lorenz3)",
     ODE_HETERO_LORENZ_SIZES, "1024", vs_ode_prepare},
    {"gpu.ode.stiff_robertson.f32",
     "fastest passing of MPSGraph log-ROS4 (L1/L0/exL1/exL0 + .ev) and "
     "zero-malloc 10-core GCD / 1T ROS4",
     "bm_gpu_ode_stiff_f32 (GPU Robertson ROS4)", ODE_GPU_ROBERTSON_SIZES,
     "256", vs_ode_prepare},
    {"gpu.ode.stiff_chain.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK sgetrf_/sgetrs_, "
     "10-core GCD, and 1T $NEWLAPACK ROS4",
     "bm_gpu_ode_stiff_f32 (GPU zero-TG simdgroup-LU ROS4)",
     ODE_GPU_STIFF_CHAIN_SIZES, "256x16", vs_ode_prepare},
    {"gpu.ode.neural_adjoint.f32",
     "fastest passing of MPSGraph autodiff (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate cblas_sgemm+vForce",
     "bm_gpu_ode_adjoint_f32 (GPU simdgroup-MMA O(1) Adjoint)",
     ODE_GPU_ADJOINT_SIZES, "64x64x8", vs_ode_prepare},
    {"ode.hetero.sde_milstein.f32",
     "fastest passing single-device baseline (MPSGraph + .ev, 10-core "
     "Accelerate vForce, and 10-core GCD)",
     "bm_gpu_ode_sde_f32 (HETERO GPU + 10-core NEON Milstein)",
     ODE_HETERO_SDE_SIZES, "4096x20", vs_ode_prepare},
    // Whole-machine baremetal phased-array radar/sonar beamforming, pulse
    // compression, Range-Doppler cube, 2D CFAR + 3x3 NMS, and MVDR/MUSIC DoA
    // engine raced against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
    // (vDSP_fft_zipt, cblas_cgemm/ctrsm, $NEWLAPACK cpotrf_/cheevd_/cheev_,
    // vForce), and zero-malloc 10-core GCD baselines.
    {"rf.hetero.pulse_compress.f32",
     "fastest passing single-device baseline (MPSGraph FFT + .ev and "
     "10-core Accelerate vDSP_fft_zipt)",
     "bm_gpu_rf_pulse_compress_f32 (HETERO GPU + 10-core NEON)",
     RF_HETERO_PC_SIZES, "64x256", vs_rf_prepare},
    {"gpu.rf.range_doppler.f32",
     "fastest passing of MPSGraph 2D FFT cube (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate vDSP_fft_zipt",
     "bm_gpu_rf_range_doppler_f32 (GPU L2-chunked Range-Doppler)",
     RF_GPU_RD_SIZES, "4x64x256", vs_rf_prepare},
    {"gpu.rf.cfar2d.f32",
     "fastest passing of MPSGraph 2D conv+NMS (L1/L0/exL1/exL0 + .ev) and "
     "zero-malloc 10-core GCD integral CA-CFAR",
     "bm_gpu_rf_cfar2d_f32 (GPU single-CB tiled CFAR + NMS + scan)",
     RF_GPU_CFAR_SIZES, "2x64x128", vs_rf_prepare},
    {"rf.hetero.beamform_das.f32",
     "fastest passing single-device baseline (MPSGraph DAS + .ev, "
     "10-core Accelerate vForce, and 10-core GCD)",
     "bm_gpu_rf_beamform_das_f32 (HETERO GPU + 10-core NEON 3D DAS)",
     RF_HETERO_DAS_SIZES, "16x1024", vs_rf_prepare},
    {"gpu.rf.mvdr_doa.f32",
     "fastest passing of MPSGraph 2M-real inverse (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate $NEWLAPACK cpotrf_+ctrsm+cgemm",
     "bm_gpu_rf_mvdr_music_f32 (GPU simdgroup-MMA + TG Cholesky MVDR)",
     RF_GPU_MVDR_SIZES, "16x8x64", vs_rf_prepare},
    {"gpu.rf.music_doa.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK cheevd_/cheev_+cgemm "
     "and 1T $NEWLAPACK",
     "bm_gpu_rf_mvdr_music_f32 (GPU TG Householder-QL/Jacobi + MMA MUSIC)",
     RF_GPU_MUSIC_SIZES, "16x8x64", vs_rf_prepare},
    // Whole-machine baremetal Gaussian Processes, RBF/Matern kernel matrices,
    // Flash-GP matrix-free MVM, exact Cholesky LML + analytic gradients,
    // inducing-point VFE SGPR, single-CB pivoted-Cholesky PCG, and Bayesian
    // Optimization acquisitions (LogEI / batched qEI) raced against Apple
    // MPSGraph (L1/L0/exL1/exL0 + .ev), MPS Cholesky, Accelerate ($NEWLAPACK,
    // cblas_sgemm, vForce), and 10-core zero-malloc GCD baselines.
    {"gp.hetero.kernel_matern52.f32",
     "fastest passing of MPSGraph Matern-5/2 (L1/L0/exL1/exL0 + .ev), "
     "Accelerate cblas_sgemm+vForce, and 10-core GCD",
     "bm_gpu_gp_kernel_f32 (HETERO Metal MMA + Dual-SME2 Matern-5/2)",
     GP_HETERO_KERNEL_SIZES, "256x256x16", vs_gp_prepare},
    {"gp.hetero.kernel_mvm.f32",
     "fastest passing of MPSGraph tiled MVM (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate tiled cblas_sgemm+vForce",
     "bm_gpu_gp_kernel_mvm_f32 (HETERO Flash-GP Metal MMA + Dual-SME2)",
     GP_HETERO_MVM_SIZES, "512x16x8", vs_gp_prepare},
    {"gpu.gp.fit_exact_lml.f32",
     "fastest passing of Accelerate $NEWLAPACK (spotrf/spotrs/spotri+vForce) "
     "and MPSGraph+MPS Cholesky (.ev)",
     "bm_gpu_gp_fit_exact_f32 (single-CB Metal blocked Cholesky + LML + grad)",
     GP_GPU_FIT_SIZES, "128x8", vs_gp_prepare},
    {"gp.hetero.sgpr_fit.f32",
     "fastest passing of MPSGraph tiled VFE (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate tiled cblas_sgemm+vForce+$NEWLAPACK",
     "bm_gpu_gp_sgpr_fit_f32 (HETERO Metal + Dual-SME2 Titsias VFE SGPR)",
     GP_HETERO_SGPR_SIZES, "1024x32x8", vs_gp_prepare},
    {"gpu.gp.cg_solve.f32",
     "fastest passing of 10-core Accelerate tiled PCG and MPSGraph PCG "
     "(L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_gp_cg_solve_f32 (single-CB Metal indirect-dispatch Flash-PCG)",
     GP_GPU_CG_SIZES, "256x16x4", vs_gp_prepare},
    {"gp.hetero.acq_ei.f32",
     "fastest passing of MPSGraph LogEI/qEI (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate vForce/GCD",
     "bm_gpu_gp_acq_f32 (HETERO Metal + 10-core NEON LogEI/qEI)",
     GP_HETERO_ACQ_SIZES, "1024x1", vs_gp_prepare},
    // Whole-machine baremetal discrete differential geometry and 3D triangle
    // surface mesh processing engine raced against Apple MPSGraph
    // (L1/L0/exL1/exL0 + .ev), Accelerate (SparseMultiply, SparseSolve,
    // $NEWLAPACK sgesvd_), and zero-malloc 10-core GCD baselines.
    {"mesh.hetero.curvature.f32",
     "fastest passing single-device baseline (MPSGraph L1/L0/exL1/exL0 + .ev "
     "and zero-malloc 10-core GCD)",
     "bm_gpu_mesh_curvature_f32 (HETERO GPU + 10-core NEON ring DDG)",
     MESH_HETERO_CURV_SIZES, "1024", vs_mesh_prepare},
    {"mesh.hetero.laplacian_spmv.f32",
     "fastest passing single-device baseline (Accelerate SparseMultiply, "
     "MPSGraph L1/L0/exL1/exL0 + .ev, and 10-core GCD)",
     "bm_gpu_mesh_laplacian_spmv_f32 (HETERO GPU + 10-core NEON SpMV)",
     MESH_HETERO_SPMV_SIZES, "1024", vs_mesh_prepare},
    {"gpu.mesh.smooth_taubin.f32",
     "fastest passing of MPSGraph forLoop (L1/L0/exL1/exL0 + .ev) and "
     "zero-malloc 10-core GCD",
     "bm_gpu_mesh_smooth_f32 (single-CB GPU Taubin fairing)",
     MESH_GPU_TAUBIN_SIZES, "1024x4", vs_mesh_prepare},
    {"gpu.mesh.smooth_implicit.f32",
     "fastest passing of Accelerate SparseSolve CG and zero-malloc 10-core GCD",
     "bm_gpu_mesh_smooth_f32 (single-CB GPU indirect Jacobi-PCG MCF)",
     MESH_GPU_IMPLICIT_SIZES, "1024x20", vs_mesh_prepare},
    {"gpu.mesh.geodesic_heat.f32",
     "fastest passing of Accelerate SparseSolve CG and zero-malloc 10-core GCD",
     "bm_gpu_mesh_geodesic_heat_f32 (single-CB 3-stage Crane Heat Method)",
     MESH_GPU_GEODESIC_SIZES, "642", vs_mesh_prepare},
    {"gpu.mesh.arap.f32",
     "fastest passing of Accelerate SparseSolve + $NEWLAPACK sgesvd_ and "
     "zero-malloc 10-core GCD",
     "bm_gpu_mesh_arap_f32 (single-CB GPU polar-SVD + pinned-PCG ARAP)",
     MESH_GPU_ARAP_SIZES, "642x4", vs_mesh_prepare},
    // Whole-machine baremetal sparse-dense graph neural networks (GCN SpMM,
    // GraphSAGE, multi-head GATv2 forward and analytical backward, SDDMM,
    // and segmented edge softmax) on Barabasi-Albert power-law graphs, raced
    // against Apple MPSGraph gather/scatter (L1/L0/exL1/exL0 + .ev),
    // Accelerate (Sparse BLAS, SparseMultiply, cblas_sgemm, vForce, vDSP),
    // and zero-malloc 10-core GCD baselines.
    {"gnn.hetero.spmm_gcn.f32",
     "fastest passing single-device baseline (MPSGraph gather/scatter + .ev, "
     "Accelerate Sparse BLAS / SparseMultiply, and 10-core GCD)",
     "bm_gpu_gnn_spmm_f32 (HETERO GPU + 10-core NEON GCN_SYM)",
     GNN_HETERO_SPMM_SIZES, "4096x65536x32", vs_gnn_prepare},
    {"gpu.gnn.sage_layer.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and 10-core GCD / "
     "Sparse BLAS aggregation + Accelerate cblas_sgemm",
     "bm_gpu_gnn_sage_f32 (GPU fused MEAN + simdgroup-MMA + GELU)",
     GNN_GPU_SAGE_SIZES, "4096x65536x64", vs_gnn_prepare},
    {"gpu.gnn.gatv2_fwd.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and zero-malloc "
     "10-core GCD / GCD + vForce",
     "bm_gpu_gnn_gatv2_fwd_f32 (GPU online edge softmax, no [E,H,D])",
     GNN_GPU_GATV2_FWD_SIZES, "2048x32768x4x16", vs_gnn_prepare},
    {"gpu.gnn.gatv2_bwd.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and zero-malloc "
     "10-core GCD / GCD + vForce",
     "bm_gpu_gnn_gatv2_bwd_f32 (GPU analytical dQ/dK/dV/da)",
     GNN_GPU_GATV2_BWD_SIZES, "2048x32768x4x16", vs_gnn_prepare},
    {"gnn.hetero.sddmm.f32",
     "fastest passing single-device baseline (MPSGraph + .ev and zero-malloc "
     "10-core GCD / GCD + vDSP)",
     "bm_gpu_gnn_sddmm_f32 (HETERO GPU + 10-core NEON multi-head SDDMM)",
     GNN_HETERO_SDDMM_SIZES, "4096x131072x4x16", vs_gnn_prepare},
    {"gpu.gnn.edge_softmax.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and zero-malloc "
     "10-core GCD / GCD + vForce",
     "bm_gpu_gnn_edge_softmax_f32 (GPU segmented multi-head edge softmax)",
     GNN_GPU_EDGE_SOFTMAX_SIZES, "4096x131072x8", vs_gnn_prepare},
    // Whole-machine baremetal computer vision geometry, pyramidal Lucas-Kanade
    // sparse tracking, single-CB dense TV-L1 optical flow, single-CB & batched
    // Census + 8-path SGM stereo matching, and batched Homography / Fundamental
    // Matrix RANSAC + exact LM refinement raced against Apple MPSGraph
    // (L1/L0/exL1/exL0 + .ev), Accelerate (vImage, vDSP, $NEWLAPACK), and
    // 10-core zero-malloc GCD baselines.
    {"vision.hetero.lk_track.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev), 10-core Accelerate "
     "vImage+GCD, and 10-core GCD pyramidal LK",
     "bm_gpu_vision_lk_track_f32 (HETERO Metal + 10-core NEON pyramidal LK)",
     VISION_HETERO_LK_SIZES, "256x256x512", vs_vision_prepare},
    {"gpu.vision.flow_tvl1.f32",
     "fastest passing of MPSGraph TV-L1 (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate vDSP+GCD, and 10-core GCD",
     "bm_gpu_vision_flow_tvl1_f32 (single-CB GPU fused-4 tile TV-L1)",
     VISION_GPU_TVL1_SIZES, "128x96", vs_vision_prepare},
    {"gpu.vision.stereo_sgm.f32",
     "fastest passing of MPSGraph Census+SGM (L1/L0/exL1/exL0 + .ev) and "
     "10-core zero-malloc GCD 8-path SGM",
     "bm_gpu_vision_stereo_sgm_f32 (single-CB GPU simdgroup-register 8-path SGM)",
     VISION_GPU_SGM_SIZES, "96x64x32", vs_vision_prepare},
    {"vision.hetero.stereo_sgm.f32",
     "fastest passing single-device baseline (MPSGraph Census+SGM + .ev and "
     "10-core zero-malloc GCD batched SGM)",
     "bm_gpu_vision_stereo_sgm_f32 (HETERO Metal + 10-core NEON batched SGM)",
     VISION_HETERO_SGM_SIZES, "4x96x64x32", vs_vision_prepare},
    {"vision.hetero.ransac_homography.f32",
     "fastest passing of MPSGraph MSAC (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate $NEWLAPACK+GCD, and 10-core GCD",
     "bm_gpu_vision_ransac_homography_f32 (HETERO Metal + 10-core NEON H-RANSAC+LM)",
     VISION_HETERO_RANSAC_H_SIZES, "512x512", vs_vision_prepare},
    {"vision.hetero.ransac_fundamental.f32",
     "fastest passing of MPSGraph MSAC (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate $NEWLAPACK+GCD, and 10-core GCD",
     "bm_gpu_vision_ransac_fundamental_f32 (HETERO Metal + 10-core NEON F-RANSAC+LM)",
     VISION_HETERO_RANSAC_F_SIZES, "512x512", vs_vision_prepare},
    // Whole-machine baremetal wireless baseband, 5G NR OFDM, MIMO MMSE, Gray
    // QAM Log-MAP, QC-LDPC Min-Sum BP, and CRC-aided Polar SCL engine raced
    // against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP, vForce,
    // $NEWLAPACK), and zero-malloc 10-core GCD baselines.
    {"comm.hetero.ofdm_rx.f32",
     "fastest passing single-device baseline (MPSGraph FFT+Wiener+EQ + .ev and "
     "10-core Accelerate vDSP_fft_zipt)",
     "bm_gpu_comm_ofdm_rx_f32 (HETERO TG-fused GPU + 10-core NEON)",
     COMM_HETERO_OFDM_SIZES, "32x256", vs_comm_prepare},
    {"comm.hetero.qam_demap.f32",
     "fastest passing single-device baseline (MPSGraph Log-MAP + .ev, 10-core "
     "Accelerate vForce, and 10-core GCD)",
     "bm_gpu_comm_qam_demap_f32 (HETERO 1D-PAM GPU + 10-core NEON)",
     COMM_HETERO_QAM_SIZES, "4096x6", vs_comm_prepare},
    {"gpu.comm.mimo_mmse.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK cpotrf_/cpotrs_ and "
     "MPSGraph (L1/L0/exL1/exL0 + .ev)",
     "bm_gpu_comm_mimo_detect_f32 (GPU zero-TG simdgroup Cholesky MMSE)",
     COMM_GPU_MIMO_SIZES, "256x4x4", vs_comm_prepare},
    {"comm.hetero.mimo_mmse.f32",
     "fastest passing single-device baseline (10-core Accelerate $NEWLAPACK "
     "cpotrf_/cpotrs_ and MPSGraph + .ev)",
     "bm_gpu_comm_mimo_detect_f32 (HETERO GPU + 10-core NEON MMSE)",
     COMM_HETERO_MIMO_SIZES, "256x4x4", vs_comm_prepare},
    {"comm.hetero.ldpc_decode.f32",
     "fastest passing single-device baseline (10-core zero-malloc GCD and "
     "MPSGraph NMS + .ev)",
     "bm_gpu_comm_ldpc_decode_f32 (HETERO TG-compressed GPU + 10-core NEON)",
     COMM_HETERO_LDPC_SIZES, "32x16x10", vs_comm_prepare},
    {"comm.hetero.polar_scl.f32",
     "fastest passing single-device baseline (10-core zero-malloc GCD and "
     "MPSGraph SCL + .ev)",
     "bm_gpu_comm_polar_decode_f32 (HETERO 1-SG GPU + 10-core NEON CA-SCL)",
     COMM_HETERO_POLAR_SIZES, "32x64x4", vs_comm_prepare},
    // Whole-machine baremetal pseudospectral PDE & Chebyshev/Fourier fluid/wave
    // solver engine: batched 1D Chebyshev-Gauss-Lobatto DCT-I differentiation,
    // batched 2D periodic & single-CB 2D Chebyshev-Fourier Helmholtz/Poisson,
    // single-CB 2D incompressible Navier-Stokes IFRK4 + 2/3 Orszag dealiasing,
    // single-CB 2D Strang split-step NLS/Gross-Pitaevskii, and batched 1D
    // Kuramoto-Sivashinsky ETDRK4 raced against Apple MPSGraph (L1/L0/exL1/exL0
    // + .ev) and zero-malloc 10-core Accelerate vDSP/vForce/GCD baselines.
    {"spectral.hetero.cheb_diff1d.f32",
     "fastest passing single-device baseline (MPSGraph DCT-I+cumSum + .ev and "
     "10-core Accelerate vDSP_fft_zrip+GCD)",
     "bm_gpu_spectral_cheb_diff_f32 (HETERO Metal + 10-core NEON DCT-I)",
     SPECTRAL_HETERO_CHEB1D_SIZES, "64x64", vs_spectral_prepare},
    {"spectral.hetero.poisson2d.f32",
     "fastest passing single-device baseline (MPSGraph 2D FFT+Green + .ev and "
     "10-core Accelerate vDSP_fft+GCD)",
     "bm_gpu_spectral_poisson2d_f32 (HETERO Metal + 10-core NEON 2D Poisson)",
     SPECTRAL_HETERO_POISSON2D_SIZES, "4x64", vs_spectral_prepare},
    {"gpu.spectral.ns2d.f32",
     "fastest passing of MPSGraph 2D IFRK4 (exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP_fft+GCD",
     "bm_gpu_spectral_ns2d_f32 (single-CB zero-phys-DRAM Metal IFRK4)",
     SPECTRAL_GPU_NS2D_SIZES, "64x4", vs_spectral_prepare},
    {"gpu.spectral.nls2d.f32",
     "fastest passing of MPSGraph 2D Strang split-step (exL1/exL0 + .ev) and "
     "10-core Accelerate vDSP_fft+vForce+GCD",
     "bm_gpu_spectral_nls2d_f32 (single-CB coalesced Metal Strang NLS)",
     SPECTRAL_GPU_NLS2D_SIZES, "64x4", vs_spectral_prepare},
    {"spectral.hetero.ks1d.f32",
     "fastest passing single-device baseline (MPSGraph ETDRK4 + .ev and "
     "10-core Accelerate vDSP_fft_zrip+GCD)",
     "bm_gpu_spectral_ks1d_f32 (HETERO persistent Metal + 10-core NEON ETDRK4)",
     SPECTRAL_HETERO_KS1D_SIZES, "32x64x10", vs_spectral_prepare},
    {"gpu.spectral.cheb_poisson2d.f32",
     "fastest passing of 10-core Accelerate vDSP_fft_zrip+GCD Tau and 1T "
     "Accelerate vDSP+Tau",
     "bm_gpu_spectral_poisson2d_f32 (single-CB Metal Chebyshev-Fourier Tau)",
     SPECTRAL_GPU_CHEB_POISSON2D_SIZES, "64", vs_spectral_prepare},
    // Whole-machine baremetal Smoothed Particle Hydrodynamics (WCSPH & DFSPH)
    // free-surface fluid engine raced against Apple MPSGraph
    // (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP, vForce), and zero-malloc
    // 10-core GCD baselines.
    {"gpu.sph.build_grid.f32",
     "fastest passing of MPSGraph Morton+argSort+gather (L1/L0/exL1/exL0 + "
     ".ev) and zero-malloc 10-core GCD / 1T radix grid",
     "bm_gpu_sph_build_grid_f32 (GPU 30-bit Morton + 2-bank radix)",
     SPH_GPU_GRID_SIZES, "4096", vs_sph_prepare},
    {"sph.hetero.density.f32",
     "fastest passing single-device baseline (MPSGraph 27-cell + .ev, "
     "10-core Accelerate vForce, and 10-core GCD)",
     "bm_gpu_sph_density_pressure_f32 (HETERO GPU + 10-core NEON Wendland-C2)",
     SPH_HETERO_DENSITY_SIZES, "4096", vs_sph_prepare},
    {"sph.hetero.forces.f32",
     "fastest passing single-device baseline (MPSGraph 27-cell + .ev, "
     "10-core Accelerate vForce, and 10-core GCD)",
     "bm_gpu_sph_forces_f32 (HETERO GPU + 10-core NEON pressure+visc+Akinci)",
     SPH_HETERO_FORCES_SIZES, "4096", vs_sph_prepare},
    {"gpu.sph.wcsph_step.f32",
     "fastest passing of 10-core Accelerate vForce + GCD and 10-core/1T GCD "
     "multi-substep WCSPH",
     "bm_gpu_sph_wcsph_step_f32 (single-CB GPU multi-substep WCSPH)",
     SPH_GPU_WCSPH_SIZES, "2048x2", vs_sph_prepare},
    {"gpu.sph.dfsph_step.f32",
     "fastest passing of 10-core Accelerate vForce + GCD and 10-core/1T GCD "
     "Bender-Koschier DFSPH",
     "bm_gpu_sph_dfsph_step_f32 (single-CB GPU indirect-exit DFSPH)",
     SPH_GPU_DFSPH_SIZES, "2048x1", vs_sph_prepare},
    {"sph.hetero.neighbor_query.f32",
     "fastest passing single-device baseline (MPSGraph 27-cell matmul + .ev, "
     "10-core Accelerate vDSP_vsma, and 10-core GCD)",
     "bm_gpu_sph_neighbor_query_f32 (HETERO SG-coalesced GPU + 10-core NEON)",
     SPH_HETERO_QUERY_SIZES, "2048x16", vs_sph_prepare},
    // Whole-machine baremetal MLS-MPM against MPSGraph (L1/L0/exL1/exL0 +
    // .ev), Accelerate ($NEWLAPACK sgesvd_), and zero-malloc 10-core GCD
    // baselines, on seeded particle blocks at 8 per cell.
    {"mpm.hetero.constitutive.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) Jacobi SVD, "
     "10-core GCD, and 10-core GCD + $NEWLAPACK sgesvd_",
     "bm_gpu_mpm_constitutive_f32 (HETERO GPU + 10-core NEON snow)",
     MPM_HETERO_CONS_SIZES, "16384", vs_mpm_prepare},
    {"gpu.mpm.p2g.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) scatter-add and "
     "zero-malloc 10-core GCD two-color slabs",
     "bm_gpu_mpm_p2g_f32 (GPU brick-binned threadgroup MLS-MPM P2G)",
     MPM_GPU_P2G_SIZES, "16384x32", vs_mpm_prepare},
    {"mpm.hetero.g2p.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) gather and "
     "zero-malloc 10-core GCD",
     "bm_gpu_mpm_g2p_f32 (HETERO GPU + 10-core NEON APIC/MLS G2P)",
     MPM_HETERO_G2P_SIZES, "16384x32", vs_mpm_prepare},
    {"mpm.hetero.grid_op.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) and zero-malloc "
     "10-core GCD",
     "bm_gpu_mpm_grid_op_f32 (HETERO GPU + 10-core NEON walls + colliders)",
     MPM_HETERO_GRID_SIZES, "32", vs_mpm_prepare},
    {"gpu.mpm.step_elastic.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) four-graph "
     "substeps and zero-malloc 10-core GCD",
     "bm_gpu_mpm_step_f32 (GPU fixed-corotated substeps, one command buffer)",
     MPM_GPU_STEP_SIZES, "16384x32x4", vs_mpm_prepare},
    {"gpu.mpm.step_plastic.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) four-graph "
     "substeps and zero-malloc 10-core GCD",
     "bm_gpu_mpm_step_f32 (GPU Drucker-Prager sand substeps, one command "
     "buffer)",
     MPM_GPU_STEP_SIZES, "16384x32x4", vs_mpm_prepare},
    // Whole-machine baremetal satellite astrodynamics engine: universal-
    // variable Kepler, J2/J3/J4 Yoshida propagation with compensated sums,
    // Izzo Lambert, single-CB conjunction screening, and single-CB batch
    // Levenberg-Marquardt orbit determination raced against Apple MPSGraph
    // (L1/L0/exL1/exL0 + .ev) and zero-malloc 10-core GCD baselines.
    {"astro.hetero.kepler_solve.f32",
     "fastest passing single-device baseline (MPSGraph universal-variable "
     "Kepler + .ev and 10-core GCD)",
     "bm_gpu_astro_kepler_f32 (HETERO Metal + 10-core NEON Laguerre-Conway)",
     ASTRO_HETERO_KEPLER_SIZES, "4096", vs_astro_prepare},
    {"astro.hetero.propagate_j4.f32",
     "fastest passing single-device baseline (MPSGraph unrolled Yoshida + .ev "
     "and 10-core GCD)",
     "bm_gpu_astro_propagate_f32 (HETERO Metal + 10-core NEON Yoshida)",
     ASTRO_HETERO_PROPAGATE_SIZES, "1024x16", vs_astro_prepare},
    {"gpu.astro.propagate_j4.f32",
     "fastest passing of MPSGraph unrolled Yoshida (exL1/exL0 + .ev) and "
     "10-core GCD",
     "bm_gpu_astro_propagate_f32 (single-CB Metal compensated Yoshida)",
     ASTRO_GPU_PROPAGATE_SIZES, "1024x16", vs_astro_prepare},
    {"astro.hetero.lambert.f32",
     "fastest passing single-device baseline (MPSGraph Izzo Householder + .ev "
     "and 10-core GCD)",
     "bm_gpu_astro_lambert_f32 (HETERO Metal + 10-core NEON Izzo)",
     ASTRO_HETERO_LAMBERT_SIZES, "4096", vs_astro_prepare},
    {"gpu.astro.conjunction.f32",
     "10-core zero-malloc GCD screen (apsis + Bezier hull + Hermite TCA)",
     "bm_gpu_astro_conjunction_f32 (single-CB Metal tiled screen + sort)",
     ASTRO_GPU_CONJUNCTION_SIZES, "32x2048", vs_astro_prepare},
    {"gpu.astro.batch_od.f32",
     "10-core zero-malloc GCD Levenberg-Marquardt",
     "bm_gpu_astro_batch_od_f32 (single-CB Metal simdgroup LM + covariance)",
     ASTRO_GPU_BATCH_OD_SIZES, "64x64", vs_astro_prepare},
    // Whole-machine baremetal quantum chemistry engine (contracted GTO S/T/V
    // 1-electron integrals, batched 4-center ERI quartets, direct Schwarz J/K
    // Fock build, single-CB RHF-SCF + Pulay DIIS, and molecular Becke-grid PBE
    // GGA DFT XC) raced against Apple MPSGraph (L1/L0/exL1/exL0 + .ev),
    // Accelerate ($NEWLAPACK ssyevd_, cblas_sgemm, vForce, vDSP),
    // MPSMatrixMultiplication, and zero-malloc 10-core GCD baselines.
    {"chem.hetero.one_electron.f32",
     "fastest passing of 10-core Accelerate vForce and zero-malloc 10-core GCD",
     "bm_gpu_chem_one_electron_f32 (HETERO GPU + 10-core NEON S/T/V)",
     CHEM_HETERO_1E_SIZES, "32", vs_chem_prepare},
    {"chem.hetero.eri_quartets.f32",
     "fastest passing single-device baseline (MPSGraph L1/L0/exL1/exL0 + .ev, "
     "10-core Accelerate vForce, and 10-core GCD)",
     "bm_gpu_chem_eri_f32 (HETERO GPU + 10-core NEON McMurchie-Davidson ERI)",
     CHEM_HETERO_ERI_SIZES, "16384", vs_chem_prepare},
    {"chem.hetero.fock_build.f32",
     "fastest passing of 10-core Accelerate vForce and zero-malloc 10-core GCD",
     "bm_gpu_chem_fock_build_f32 (HETERO GPU + 10-core NEON direct J/K Fock)",
     CHEM_HETERO_FOCK_SIZES, "32", vs_chem_prepare},
    {"gpu.chem.fock_build.f32",
     "fastest passing of 10-core Accelerate vForce and zero-malloc 10-core GCD",
     "bm_gpu_chem_fock_build_f32 (single-CB zero-atomic GPU direct J/K Fock)",
     CHEM_GPU_FOCK_SIZES, "32", vs_chem_prepare},
    {"gpu.chem.rhf_scf.f32",
     "fastest passing of Accelerate $NEWLAPACK ssyevd_+cblas_sgemm (+ vForce) "
     "and MPSMatrixMultiplication+$NEWLAPACK + 10-core GCD",
     "bm_gpu_chem_rhf_scf_f32 (single-CB indirect-dispatch GPU RHF-SCF+DIIS)",
     CHEM_GPU_SCF_SIZES, "14x15", vs_chem_prepare},
    {"chem.hetero.dft_xc.f32",
     "fastest passing single-device baseline (MPSGraph PBE GGA + .ev and "
     "Accelerate cblas_sgemm+vForce/GCD)",
     "bm_gpu_chem_dft_xc_f32 (HETERO GPU MMA + Dual-SME2/NEON PBE GGA XC)",
     CHEM_HETERO_DFT_SIZES, "4096x32", vs_chem_prepare},
    // Whole-machine baremetal computational seismology engine: 8th-order 3D
    // acoustic FDTD with CPML, 4th-order Virieux staggered elastic FDTD with
    // CPML, boundary-reconstructed RTM, 3D Block-FIM Eikonal, 3D Kirchhoff
    // PSDM, and multi-shot acoustic FDTD raced against Apple MPSGraph
    // (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP/vForce), and zero-malloc
    // 10-core GCD baselines.
    {"gpu.geo.acoustic_fdtd.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev), vDSP + 10-core GCD, "
     "and 10-core GCD",
     "bm_gpu_geo_acoustic_fdtd_f32 (2.5D Z-stream Metal 8th-order + CPML)",
     GEO_GPU_ACOUSTIC_SIZES, "32x32x32x4", vs_geo_prepare},
    {"gpu.geo.elastic_fdtd.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev) and 10-core GCD",
     "bm_gpu_geo_elastic_fdtd_f32 (2.5D Z-stream Metal Virieux 4th-order + CPML)",
     GEO_GPU_ELASTIC_SIZES, "24x24x24x4", vs_geo_prepare},
    {"gpu.geo.rtm.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev) and 10-core GCD",
     "bm_gpu_geo_rtm_f32 (single-CB boundary-reconstructed Metal RTM)",
     GEO_GPU_RTM_SIZES, "24x24x24x4", vs_geo_prepare},
    {"gpu.geo.eikonal3d.f32",
     "fastest passing of sequential 8-octant sweep and 10-core block-plane GCD",
     "bm_gpu_geo_eikonal3d_f32 (single-CB Metal 8x8x8 Red-Black Block-FIM)",
     GEO_GPU_EIKONAL_SIZES, "24x24x24", vs_geo_prepare},
    {"geo.hetero.kirchhoff.f32",
     "fastest passing single-device baseline (MPSGraph + .ev, vForce + "
     "10-core GCD, and 10-core GCD)",
     "bm_gpu_geo_kirchhoff_f32 (HETERO Metal + 10-core NEON Kirchhoff PSDM)",
     GEO_HETERO_KIRCHHOFF_SIZES, "16x16x16x32", vs_geo_prepare},
    {"geo.hetero.acoustic_shots.f32",
     "fastest passing single-device baseline (MPSGraph + .ev, vDSP + 10-core "
     "GCD, and 10-core GCD)",
     "bm_gpu_geo_acoustic_fdtd_f32 (HETERO Metal + 10-core NEON shot batch)",
     GEO_HETERO_ACOUSTIC_SHOTS_SIZES, "2x24x24x24x4", vs_geo_prepare},
    // Whole-machine baremetal particle-in-cell plasma against MPSGraph
    // (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP FFT, vForce), and zero-malloc
    // 10-core GCD baselines, on seeded plasmas at 32 particles per cell.
    {"plasma.hetero.gather_fields.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) 27-point gathers "
     "and zero-malloc 10-core GCD",
     "bm_gpu_plasma_gather_fields_f32 (HETERO GPU + 10-core NEON TSC Yee "
     "gather)",
     PLASMA_PARTICLE_SIZES, "16384", vs_plasma_prepare},
    {"plasma.hetero.boris_push.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) gathers + Boris "
     "and zero-malloc 10-core GCD",
     "bm_gpu_plasma_boris_push_f32 (HETERO GPU + 10-core NEON fused CIC "
     "gather + relativistic Boris)",
     PLASMA_PARTICLE_SIZES, "16384", vs_plasma_prepare},
    {"gpu.plasma.deposit_esirkepov.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) scatter-add and "
     "zero-malloc 10-core GCD private grids",
     "bm_gpu_plasma_deposit_f32 (GPU brick-sorted threadgroup Esirkepov "
     "current)",
     PLASMA_PARTICLE_SIZES, "16384", vs_plasma_prepare},
    {"gpu.plasma.em_pic_step.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) substep graphs "
     "and zero-malloc 10-core GCD",
     "bm_gpu_plasma_em_pic_step_f32 (GPU relativistic EM-PIC substeps, one "
     "command buffer)",
     PLASMA_STEP_SIZES, "16384x2", vs_plasma_prepare},
    {"gpu.plasma.es_pic_step.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) FFT substep "
     "graphs and zero-malloc 10-core GCD + vDSP FFT",
     "bm_gpu_plasma_es_pic_step_f32 (GPU FFT-Poisson ES-PIC substeps, one "
     "command buffer)",
     PLASMA_STEP_SIZES, "16384x2", vs_plasma_prepare},
    {"plasma.hetero.coulomb_collide.f32",
     "fastest passing of zero-malloc 10-core GCD and 10-core GCD + vForce",
     "bm_gpu_plasma_coulomb_collide_f32 (HETERO GPU + 10-core NEON "
     "Takizuka-Abe)",
     PLASMA_PARTICLE_SIZES, "16384", vs_plasma_prepare},
    // Whole-machine baremetal sparse linear, convex quadratic, and second-order
    // cone optimization engine raced against Apple MPSGraph
    // (exL1/exL0/L1/L0 + .ev), Accelerate (SparseMultiply, vDSP, vForce), and
    // zero-malloc 10-core GCD baselines.
    {"lp.hetero.cone_project.f32",
     "fastest passing single-device baseline (MPSGraph exL1/exL0/L1/L0 + .ev, "
     "vForce + 10-core GCD, and 10-core GCD)",
     "bm_gpu_lp_cone_project_f32 (HETERO Metal + 10-core NEON RSOC)",
     LP_HETERO_CONE_SIZES, "16384", vs_lp_prepare},
    {"gpu.lp.equilibrate.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev), vForce + 10-core "
     "GCD, and 10-core GCD",
     "bm_gpu_lp_equilibrate_f32 (single-CB Metal Ruiz + Pock-Chambolle)",
     LP_GPU_EQUIL_SIZES, "2048x16", vs_lp_prepare},
    {"gpu.lp.pdlp_solve.f32",
     "fastest passing of Accelerate SparseMultiply + vDSP and 10-core GCD + "
     "vDSP",
     "bm_gpu_lp_pdlp_f32 (single-CB Metal restarted adaptive PDLP)",
     LP_GPU_PDLP_SIZES, "512x64", vs_lp_prepare},
    {"gpu.lp.qp_admm.f32",
     "fastest passing of Accelerate SparseMultiply + vDSP and 10-core GCD + "
     "vDSP",
     "bm_gpu_lp_qp_admm_f32 (single-CB Metal ADMM + Jacobi-PCG)",
     LP_GPU_QP_SIZES, "512x32", vs_lp_prepare},
    {"gpu.lp.socp_solve.f32",
     "fastest passing of Accelerate SparseMultiply + GCD10 and 10-core GCD + "
     "vDSP",
     "bm_gpu_lp_socp_f32 (single-CB Metal restarted adaptive SOCP)",
     LP_GPU_SOCP_SIZES, "512x64", vs_lp_prepare},
    {"lp.hetero.batch_pdlp.f32",
     "fastest passing single-device baseline (Accelerate SparseMultiply + "
     "10-core GCD and 10-core GCD)",
     "bm_gpu_lp_pdlp_f32 (HETERO Metal + 10-core NEON batch PDLP)",
     LP_HETERO_BATCH_PDLP_SIZES, "8x256x64", vs_lp_prepare},
    // Whole-machine baremetal radiation and neutron transport against
    // MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vForce, vDSP, sparse
    // CG), and zero-malloc 10-core GCD baselines on seeded media.
    {"transport.hetero.ray_tau.f32",
     "fastest passing of zero-malloc 10-core GCD voxel walks and 10-core "
     "GCD + vForce",
     "bm_gpu_transport_ray_tau_f32 (HETERO GPU + 10-core NEON voxel walk + "
     "Woodcock/ratio tracking)",
     TRANSPORT_RAY_SIZES, "16384x16", vs_transport_prepare},
    {"transport.hetero.mc_radiative.f32",
     "zero-malloc 10-core GCD photon walks with private flux grids",
     "bm_gpu_transport_mc_radiative_f32 (HETERO GPU + 10-core NEON "
     "Henyey-Greenstein + NEE)",
     TRANSPORT_MC_SIZES, "8192x16", vs_transport_prepare},
    {"gpu.transport.mc_keff.f32",
     "zero-malloc 10-core GCD histories + systematic resampling",
     "bm_gpu_transport_mc_keff_f32 (GPU 4-group power iteration, one command "
     "buffer)",
     TRANSPORT_KEFF_SIZES, "4096x2", vs_transport_prepare},
    {"gpu.transport.sn_sweep.f32",
     "zero-malloc 10-core GCD direction-parallel diamond-difference sweeps",
     "bm_gpu_transport_sn_sweep_f32 (GPU 8-octant KBA wavefronts, one "
     "command buffer)",
     TRANSPORT_SN_SIZES, "8x8x8x24", vs_transport_prepare},
    {"transport.hetero.sn_sweep.f32",
     "zero-malloc 10-core GCD direction-parallel diamond-difference sweeps",
     "bm_gpu_transport_sn_sweep_f32 (HETERO GPU + 10-core NEON direction "
     "split)",
     TRANSPORT_SN_SIZES, "8x8x8x24", vs_transport_prepare},
    {"gpu.transport.fld_step.f32",
     "fastest passing of MPSGraph (L1/L0/exL1/exL0 + .ev) while-loop PCG, "
     "Accelerate sparse CG, and zero-malloc 10-core GCD (+ vDSP) PCG",
     "bm_gpu_transport_fld_step_f32 (GPU Levermore-Pomraning Jacobi-PCG, "
     "one command buffer)",
     TRANSPORT_FLD_SIZES, "8x8x8x2", vs_transport_prepare},
    // Whole-machine baremetal compressible Euler and ideal MHD finite-volume
    // engine (HLLC and HLLD Riemann batches, WENO5-Z reconstruction, SSPRK3
    // WENO5-Z Euler and HLLD constrained-transport MHD steps, and a batched
    // Euler ensemble) raced against Apple MPSGraph (L1/L0/exL1/exL0 + .ev),
    // Accelerate vDSP/vForce, and zero-malloc 10-core GCD baselines.
    {"mhd.hetero.riemann_hllc.f32",
     "fastest passing of MPSGraph HLLC (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate vDSP/vForce, and 10-core GCD",
     "bm_gpu_mhd_riemann_f32 (HETERO Metal + 10-core NEON HLLC)",
     MHD_HETERO_HLLC_SIZES, "16384", vs_mhd_prepare},
    {"mhd.hetero.riemann_hlld.f32",
     "fastest passing of MPSGraph HLLD (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate vDSP/vForce, and 10-core GCD",
     "bm_gpu_mhd_riemann_f32 (HETERO Metal + 10-core NEON HLLD)",
     MHD_HETERO_HLLD_SIZES, "16384", vs_mhd_prepare},
    {"mhd.hetero.weno5_reconstruct.f32",
     "fastest passing of MPSGraph WENO5-Z (L1/L0/exL1/exL0 + .ev), 10-core "
     "Accelerate vDSP/vForce, and 10-core GCD",
     "bm_gpu_mhd_reconstruct_f32 (HETERO Metal + 10-core NEON WENO5-Z)",
     MHD_HETERO_RECON_SIZES, "16x16x16", vs_mhd_prepare},
    {"gpu.mhd.euler_step.f32",
     "fastest passing of MPSGraph SSPRK3 step (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate vDSP/vForce, and 10-core GCD",
     "bm_gpu_mhd_euler_step_f32 (single-CB Metal WENO5-Z + HLLC SSPRK3)",
     MHD_GPU_EULER_SIZES, "16x16x16x2", vs_mhd_prepare},
    {"gpu.mhd.ideal_mhd_step.f32",
     "fastest passing of MPSGraph SSPRK3 step (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate vDSP/vForce, and 10-core GCD",
     "bm_gpu_mhd_step_f32 (single-CB Metal WENO5-Z + HLLD + CT SSPRK3)",
     MHD_GPU_MHD_SIZES, "16x16x16x2", vs_mhd_prepare},
    {"mhd.hetero.euler_ensemble.f32",
     "fastest passing of MPSGraph batched step (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate vDSP/vForce, and 10-core GCD",
     "bm_gpu_mhd_euler_step_f32 (HETERO Metal + 10-core NEON grid split)",
     MHD_HETERO_ENSEMBLE_SIZES, "2x16x16x16x2", vs_mhd_prepare},
    // Whole-machine baremetal Synthetic Aperture Radar (SAR) imaging,
    // migration, autofocus, and InSAR engine raced against Apple MPSGraph
    // (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP FFT, vForce), and zero-malloc
    // 10-core GCD baselines.
    {"sar.hetero.range_compress.f32",
     "fastest passing single-device baseline (MPSGraph exL1/exL0/L1/L0 + .ev, "
     "vDSP 10-core, and vDSP 1T)",
     "bm_gpu_sar_range_compress_f32 (HETERO Metal + 10-core NEON LFM matched "
     "filter)",
     SAR_HETERO_RC_SIZES, "128x256", vs_sar_prepare},
    {"sar.hetero.backproject.f32",
     "fastest passing single-device baseline (MPSGraph exL1/exL0/L1/L0 + .ev, "
     "vForce + 10-core GCD, and 10-core GCD)",
     "bm_gpu_sar_backproject_f32 (HETERO Metal + 10-core NEON 3D TDBP)",
     SAR_BP_SIZES, "64x64x64", vs_sar_prepare},
    {"gpu.sar.backproject.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev), vForce + 10-core "
     "GCD, and 10-core GCD",
     "bm_gpu_sar_backproject_f32 (GPU tiled 48-bit 3D TDBP)",
     SAR_BP_SIZES, "64x64x64", vs_sar_prepare},
    {"gpu.sar.omega_k.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev) and vDSP 10-core "
     "2D FFT + Stolt",
     "bm_gpu_sar_omega_k_f32 (single-CB Metal 2D FFT + fused RFM/Stolt)",
     SAR_GPU_OK_SIZES, "64x64", vs_sar_prepare},
    {"gpu.sar.pga_autofocus.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev) and vDSP 10-core "
     "Wahl-Eichel PGA",
     "bm_gpu_sar_pga_autofocus_f32 (single-CB Metal iterative PGA)",
     SAR_GPU_PGA_SIZES, "64x64x4", vs_sar_prepare},
    {"sar.hetero.insar_unwrap.f32",
     "fastest passing single-device baseline (MPSGraph exL1/exL0/L1/L0 + .ev "
     "and vDSP 10-core Goldstein + DCT WLS-PCG)",
     "bm_gpu_sar_insar_unwrap_f32 (HETERO Metal + 10-core NEON InSAR + DCT "
     "WLS-PCG)",
     SAR_HETERO_INSAR_SIZES, "64x64", vs_sar_prepare},
    // Whole-machine baremetal computational diffractive optics, phase
    // retrieval, ptychography, sequential even-asphere ray-tracing, and Noll
    // Zernike wavefront + Fraunhofer PSF/MTF engine raced against Apple
    // MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP_fft2d, cblas_sgemm,
    // vForce), and zero-malloc 10-core GCD baselines.
    {"optics.hetero.propagate.f32",
     "fastest passing single-device baseline (MPSGraph 2D FFT ASM + .ev and "
     "10-core Accelerate vDSP_fft2d_zip)",
     "bm_gpu_optics_propagate_f32 (HETERO Metal + 10-core NEON ASM)",
     OPTICS_PROP_SIZES, "2x64x64", vs_optics_prepare},
    {"gpu.optics.phase_retrieve.f32",
     "fastest passing of MPSGraph unrolled GS (exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP_fft2d_zip",
     "bm_gpu_optics_phase_retrieve_f32 (single-CB Metal fused GS)",
     OPTICS_PR_SIZES, "2x64x64x8", vs_optics_prepare},
    {"gpu.optics.epie.f32",
     "fastest passing of MPSGraph unrolled ePIE (exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP_fft2d_zip",
     "bm_gpu_optics_epie_f32 (single-CB Metal parallel ePIE)",
     OPTICS_EPIE_SIZES, "16x32x32x4", vs_optics_prepare},
    {"optics.hetero.raytrace.f32",
     "fastest passing single-device baseline (MPSGraph asphere + .ev and "
     "10-core GCD)",
     "bm_gpu_optics_raytrace_f32 (HETERO Metal + 10-core CPU asphere)",
     OPTICS_RT_SIZES, "4096x4", vs_optics_prepare},
    {"optics.hetero.zernike_psf.f32",
     "fastest passing single-device baseline (MPSGraph GEMM+FFT + .ev and "
     "10-core Accelerate cblas_sgemm+vForce+vDSP)",
     "bm_gpu_optics_zernike_psf_f32 (HETERO Metal + 10-core NEON Kintner)",
     OPTICS_ZERN_SIZES, "2x64x64x15", vs_optics_prepare},
    {"gpu.optics.propagate.f32",
     "fastest passing of MPSGraph 2D FFT ASM (L1/L0/exL1/exL0 + .ev) and "
     "10-core Accelerate vDSP_fft2d_zip",
     "bm_gpu_optics_propagate_f32 (single-CB Metal 3-dispatch ASM)",
     OPTICS_PROP_SIZES, "2x64x64", vs_optics_prepare},
    // Whole-machine baremetal high-order nodal DG-SEM engine (HETERO and GPU
    // sum-factorized volume terms, a HETERO modal filter with a smoothness
    // sensor, and single-CB GPU SIPG Poisson PCG, LSERK4 acoustic and SSP-RK3
    // split-form Euler steps) raced against Apple MPSGraph (L1/L0/exL1/exL0 +
    // .ev), Accelerate cblas_sgemm/vDSP/vForce, and zero-malloc 10-core GCD
    // baselines.
    {"dg.hetero.volume_rhs.f32",
     "fastest passing of MPSGraph volume terms (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate cblas_sgemm/vDSP/vForce, and 10-core GCD",
     "bm_gpu_dg_volume_rhs_f32 (HETERO Metal + 10-core NEON element split)",
     DG_ELEM_P_SIZES, "256x3", vs_dg_prepare},
    {"dg.hetero.modal_filter.f32",
     "fastest passing of MPSGraph filter + sensor (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate cblas_sgemm/vDSP/vForce, and 10-core GCD",
     "bm_gpu_dg_modal_filter_f32 (HETERO Metal + 10-core NEON element "
     "split)",
     DG_ELEM_P_SIZES, "256x3", vs_dg_prepare},
    {"gpu.dg.sipg_solve.f32",
     "fastest passing of MPSGraph for-loop PCG (L1/L0/exL1/exL0 + .ev), "
     "Accelerate cblas_sgemm+vDSP Kronecker PCG, and 10-core GCD banded PCG",
     "bm_gpu_dg_sipg_solve_f32_encode (single-CB Metal matrix-free SIPG "
     "Jacobi-PCG)",
     DG_SIPG_SIZES, "64x2x8", vs_dg_prepare},
    {"gpu.dg.acoustic_step.f32",
     "fastest passing of MPSGraph LSERK4 steps (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate cblas_sgemm/vDSP/vForce, and 10-core GCD",
     "bm_gpu_dg_acoustic_step_f32_encode (single-CB Metal upwind LSERK4)",
     DG_ACOUSTIC_SIZES, "64x2x2", vs_dg_prepare},
    {"gpu.dg.euler_step.f32",
     "fastest passing of MPSGraph SSP-RK3 steps (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate cblas_sgemm/vDSP/vForce, and 10-core GCD",
     "bm_gpu_dg_euler_step_f32_encode (single-CB Metal split-form SSP-RK3)",
     DG_EULER_SIZES, "64x2x2", vs_dg_prepare},
    {"gpu.dg.volume_rhs.f32",
     "fastest passing of MPSGraph volume terms (L1/L0/exL1/exL0 + .ev), "
     "10-core Accelerate cblas_sgemm/vDSP/vForce, and 10-core GCD",
     "bm_gpu_dg_volume_rhs_f32 (Metal GPU sum-factorized volume terms)",
     DG_ELEM_P_SIZES, "256x3", vs_dg_prepare},
    // Whole-machine boundary element engine on torus meshes raced against
    // Apple MPSGraph, Accelerate (cblas gemv on the pre-assembled operator,
    // $NEWLAPACK cgesv, vForce), and zero-malloc 10-core GCD baselines.
    {"bem.hetero.assemble_helmholtz.f32",
     "fastest passing of vForce + 10-core GCD and 10-core GCD tiered "
     "S/D assembly",
     "bm_gpu_bem_assemble_f32 (HETERO Metal + 10-core NEON S/D rows)",
     BEM_ASM_SIZES, "512", vs_bem_prepare},
    {"bem.hetero.matvec_helmholtz.f32",
     "fastest passing of cblas_cgemv on the pre-assembled operator, vForce "
     "+ 10-core GCD, and 10-core GCD",
     "bm_gpu_bem_matvec_f32 (HETERO Metal + 10-core NEON Burton-Miller)",
     BEM_MV_SIZES, "2048", vs_bem_prepare},
    {"gpu.bem.fmm_laplace.f32",
     "fastest passing exact operator: cblas_sgemv on the pre-assembled "
     "matrix, vForce + 10-core GCD, and 10-core GCD",
     "bm_gpu_bem_fmm_f32 (single-CB Metal Morton treecode, theta 0.5)",
     BEM_FMM_SIZES, "4096", vs_bem_prepare},
    {"gpu.bem.fmm_helmholtz.f32",
     "fastest passing exact operator: cblas_cgemv on the pre-assembled "
     "matrix, vForce + 10-core GCD, and 10-core GCD",
     "bm_gpu_bem_fmm_f32 (single-CB Metal Morton treecode, theta 0.5)",
     BEM_FMM_SIZES, "4096", vs_bem_prepare},
    {"gpu.bem.solve_helmholtz.f32",
     "fastest passing of $NEWLAPACK cgesv and GMRES(30) on cblas_cgemv, "
     "both on the pre-assembled operator",
     "bm_gpu_bem_solve_f32 (single-CB Metal GMRES with indirect early exit)",
     BEM_SOLVE_SIZES, "1024x30", vs_bem_prepare},
    {"bem.hetero.eval_field.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev), cblas_cgemv on "
     "the pre-assembled kernel, vForce + 10-core GCD, and 10-core GCD",
     "bm_gpu_bem_eval_field_f32 (HETERO Metal + 10-core NEON targets)",
     BEM_EVAL_SIZES, "4096x2048", vs_bem_prepare},
    // Whole-machine baremetal atmospheric & ocean geophysical fluid dynamics
    // engine (forward/inverse Gauss-Legendre SHT, rotating-sphere spectral SWE,
    // 3D semi-Lagrangian tricubic advection, 3D hydrostatic baroclinic C-grid
    // primitive equations + vertical Thomas solve, and LETKF data assimilation)
    // raced against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
    // (vDSP_fft_zipt, cblas_sgemm, $NEWLAPACK ssyevd_/ssyev_), and 10-core GCD.
    {"gfd.hetero.sht_fwd.f32",
     "fastest passing single-device baseline (MPSGraph FFT+GEMM + .ev and "
     "10-core Accelerate vDSP_fft_zipt+cblas_sgemm)",
     "bm_gpu_gfd_sht_fwd_f32 (HETERO Metal MMA + 10-core NEON SHT)",
     GFD_SHT_SIZES, "32x4", vs_gfd_prepare},
    {"gfd.hetero.sht_inv.f32",
     "fastest passing single-device baseline (MPSGraph GEMM+FFT + .ev and "
     "10-core Accelerate cblas_sgemm+vDSP_fft_zipt)",
     "bm_gpu_gfd_sht_inv_f32 (HETERO Metal MMA + 10-core NEON SHT)",
     GFD_SHT_SIZES, "32x4", vs_gfd_prepare},
    {"gpu.gfd.swe_step.f32",
     "fastest passing of MPSGraph spectral RK4 (exL1/exL0 + .ev) and 10-core "
     "Accelerate vDSP_fft_zipt+cblas_sgemm",
     "bm_gpu_gfd_swe_step_f32 (single-CB Metal spectral SWE RK4)",
     GFD_SWE_SIZES, "32x2", vs_gfd_prepare},
    {"gfd.hetero.semilag.f32",
     "fastest passing single-device baseline (MPSGraph tricubic + .ev and "
     "zero-malloc 10-core GCD)",
     "bm_gpu_gfd_semilag_f32 (HETERO Metal + 10-core NEON QM tricubic)",
     GFD_SEMILAG_SIZES, "8x16x16x2", vs_gfd_prepare},
    {"gpu.gfd.baroclinic_step.f32",
     "fastest passing of MPSGraph C-grid+GEMM (L1/L0/exL1/exL0 + .ev) and "
     "zero-malloc 10-core GCD",
     "bm_gpu_gfd_baroclinic_step_f32 (single-CB Metal C-grid + Thomas)",
     GFD_BAROCLINIC_SIZES, "8x16x16x2", vs_gfd_prepare},
    {"gfd.hetero.letkf.f32",
     "fastest passing of 10-core Accelerate cblas_sgemm + $NEWLAPACK "
     "(ssyevd_/ssyev_) and 1T Accelerate",
     "bm_gpu_gfd_letkf_f32 (HETERO TG-SRAM GPU + 10-core NEON)",
     GFD_LETKF_SIZES, "256x16x16", vs_gfd_prepare},
    // Whole-machine analog SPICE circuit simulation engine raced against Apple
    // MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate ($NEWLAPACK sgesv_/cgesv_,
    // SparseSolve CG, vDSP/vForce), and zero-malloc 10-core GCD baselines.
    {"circuit.hetero.device_eval.f32",
     "fastest passing of MPSGraph (exL1/exL0/L1/L0 + .ev), vForce + 10-core "
     "GCD, and 10-core GCD",
     "bm_gpu_circuit_device_eval_f32 (HETERO Metal + 10-core NEON compact "
     "models)",
     CIRCUIT_DEV_EVAL_SIZES, "4096", vs_circuit_prepare},
    {"circuit.hetero.dc_solve.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK sgesv_ and 10-core GCD "
     "Newton-Raphson MNA",
     "bm_gpu_circuit_dc_solve_f32 (HETERO Metal + 10-core NEON batched NR MNA)",
     CIRCUIT_DC_SOLVE_SIZES, "64x8", vs_circuit_prepare},
    {"gpu.circuit.transient.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK sgesv_ and 10-core GCD "
     "TR-BDF2 MNA",
     "bm_gpu_circuit_transient_f32 (single-CB Metal L-stable TR-BDF2 MNA)",
     CIRCUIT_TRANSIENT_SIZES, "64x8x8", vs_circuit_prepare},
    {"circuit.hetero.ac_sweep.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK cgesv_ and 10-core GCD "
     "complex MNA LU",
     "bm_gpu_circuit_ac_sweep_f32 (HETERO Metal + 10-core NEON AC sweep)",
     CIRCUIT_AC_SWEEP_SIZES, "16x16x8", vs_circuit_prepare},
    {"gpu.circuit.pdn_solve.f32",
     "fastest passing of Accelerate SparseSolve CG, MPSGraph for-loop PCG "
     "(exL1/exL0/L1/L0 + .ev), 10-core GCD + vDSP, and 10-core GCD Cheb3",
     "bm_gpu_circuit_pdn_solve_f32 (single-CB indirect-dispatch Metal PDN PCG)",
     CIRCUIT_PDN_SOLVE_SIZES, "32x32x80", vs_circuit_prepare},
    {"gpu.circuit.dc_solve.f32",
     "fastest passing of 10-core Accelerate $NEWLAPACK sgesv_ and 10-core GCD "
     "Newton-Raphson MNA",
     "bm_gpu_circuit_dc_solve_f32 (GPU register/TG-SRAM batched NR MNA)",
     CIRCUIT_DC_SOLVE_SIZES, "64x8", vs_circuit_prepare},
    // Whole-machine baremetal statistical mechanics and 4D lattice gauge
    // theory engine (3D Ising and Heisenberg replica batches, SU(2) and SU(3)
    // heatbath + overrelaxation sweeps, stout-smeared Wilson loop measurement)
    // raced against Apple MPSGraph (exL1/exL0 + .ev), Accelerate vForce, and
    // 10-core GCD.
    // Sizes: nx x ny x nz x replicas, nx x ny x nz x nt x sweeps (or x
    // replicas for the batch), and nx x ny x nz x nt for the loops.
    {"lattice.hetero.ising3d.f32",
     "fastest passing of MPSGraph checkerboard Metropolis (exL1/exL0 + .ev) "
     "and zero-malloc 10-core GCD",
     "bm_gpu_lattice_ising_sweep_f32 (HETERO Metal + 10-core NEON, 16 sweeps)",
     LATTICE_ISING_SIZES, "8x8x8x4", vs_lattice_prepare},
    {"lattice.hetero.heisenberg3d.f32",
     "fastest passing of 10-core GCD with libm and 10-core Accelerate vForce",
     "bm_gpu_lattice_heisenberg_sweep_f32 (HETERO Metal + 10-core NEON, 8 "
     "sweeps of overrelaxation + heatbath)",
     LATTICE_HEIS_SIZES, "8x8x8x4", vs_lattice_prepare},
    {"gpu.lattice.su2_4d.f32",
     "zero-malloc 10-core GCD Kennedy-Pendleton heatbath + overrelaxation "
     "with libm",
     "bm_gpu_lattice_su2_sweep_f32 (Metal checkerboard heatbath + "
     "overrelaxation)",
     LATTICE_SU2_SIZES, "4x4x4x4x1", vs_lattice_prepare},
    {"gpu.lattice.su3_4d.f32",
     "zero-malloc 10-core GCD Cabibbo-Marinari heatbath + overrelaxation "
     "with libm",
     "bm_gpu_lattice_su3_sweep_f32 (Metal checkerboard Cabibbo-Marinari + "
     "overrelaxation)",
     LATTICE_SU3_SIZES, "4x4x4x4x1", vs_lattice_prepare},
    {"lattice.hetero.su2_batch.f32",
     "zero-malloc 10-core GCD Kennedy-Pendleton heatbath + overrelaxation "
     "with libm",
     "bm_gpu_lattice_su2_sweep_f32 (HETERO Metal + 10-core NEON replicas, 2 "
     "sweeps)",
     LATTICE_SU2B_SIZES, "4x4x4x4x4", vs_lattice_prepare},
    {"gpu.lattice.wilson_loops.f32",
     "zero-malloc 10-core GCD SU(3) 2-step spatial stout smearing, "
     "plaquette, rectangle, Polyakov and Wilson loops",
     "bm_gpu_lattice_measure_f32 (Metal SU(3) 2-step spatial stout smearing "
     "+ loops up to 4x4, TwoSum sums)",
     LATTICE_WILSON_SIZES, "4x4x4x4", vs_lattice_prepare},
};

#define CASE_COUNT (sizeof cases / sizeof cases[0])

// Samples per side of a cold run.
#define VS_COLD_SAMPLES 200

static void vs_usage(FILE *out)
{
    fprintf(out,
            "usage: bm vs <case>... | all | list [--size <s>]... [--reps <n>]"
            "\n             [--sweeps <r>] [--cold] [--quick] [--corrupt <side>]"
            "\n             [--json-out <file>]\n\n"
            "%s.\n\n"
            "Each case fills one set of inputs and gives each side its own "
            "copy of\nthem and its own outputs. It runs ours once and checks "
            "its output\nagainst a CPU reference (bit for bit for vadd, either "
            "rounding of\na * x + y for saxpy, the worst-case summation bound "
            "for sdot and 256\nsampled entries of a product), then checks and "
            "times each public\nAccelerate call that computes the case and "
            "keeps the fastest as the\nbase. The run then alternates blocks. "
            "A hot block runs untimed calls\nof one side in 1 ms windows until "
            "three windows in a row agree within\n2%% (at least 10 ms, at most "
            "200 ms; warm_ms and unsettled report it),\nthen timed samples "
            "covering at least 2 ms; the other side then takes\nas many. The "
            "base goes first in even turns and ours in odd ones, so\nneither "
            "side is timed in the state the other left. A hot sample times\n"
            "back-to-back "
            "calls covering about 65536 elements or 4M flops; every\nfigure "
            "is per call. ratio is the base's median over ours, so above 1\n"
            "means ours is faster; of_%.0f is the ideal bytes at %.0f GB/s "
            "(bm mem,\n10 threads) over the median. cpu_ns is the process's "
            "CPU time, every\nthread, per timed call. A failed check on "
            "either side exits 1.\n\n"
            "The split cases time our routine on one thread against the same "
            "call\nsplit across every performance core at every size: where "
            "the split\nstarts to win is the parallel threshold.\n\n"
            "  --size <s>        run only these sizes (repeatable): n, MxNxK, "
            "MxNxDxK,\n                    or BxMxNxDxK"
            "\n  --reps <n>        exactly n samples per side after 5 warmup "
            "samples\n                    (default: at least 30 and 200 ms of "
            "ours)\n"
            "  --sweeps <r>      run the whole list r times; the table pools "
            "the sweeps\n"
            "  --cold            also time every size cold: one call per "
            "sample, each\n                    after 100 us asleep, when our "
            "pool's threads have\n                    stopped spinning (200 "
            "samples per side)\n"
            "  --quick           each case at one small size, 10 samples\n"
            "  --corrupt <side>  replace the first output of base or ours "
            "with a NaN\n                    before its check, so the check "
            "fails and bm vs exits 1\n"
            "  --json-out <file> write every result as a results document\n\n"
            "cases, base against ours, and their default sizes:\n",
            cmd_vs_summary, BM_APPLE_CPU_GBS, BM_APPLE_CPU_GBS);
    for (size_t c = 0; c < CASE_COUNT; c++) {
        fprintf(out, "  %-13s %s against %s\n  %-13s sizes: %s\n",
                cases[c].name, cases[c].base, cases[c].ours, "",
                cases[c].sizes);
    }
}

static const vs_case *find_case(const char *name)
{
    for (size_t c = 0; c < CASE_COUNT; c++) {
        if (strcmp(cases[c].name, name) == 0) {
            return &cases[c];
        }
    }
    return NULL;
}

// The base side's samples, kept beside ours in a result's "details" object.
typedef struct vs_details {
    const vs_case *c;
    int cold;
    uint32_t calls;
    char base_call[48];
    bm_samples base;
    bm_summary base_summary;
    // Process CPU time over each side's timed samples and the calls they made.
    uint64_t cpu_ns[2];
    uint64_t cpu_calls[2];
} vs_details;

static void details_free(void *ctx)
{
    vs_details *details = ctx;
    bm_samples_free(&details->base);
    free(details);
}

static bm_status write_u64(FILE *out, int indent, int level, const char *key,
                           uint64_t value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, key);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "%" PRIu64, value));
    return bm_json_write_end(out, last);
}

static bm_status write_number(FILE *out, int indent, int level,
                              const char *key, double value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, key);
    if (status == BM_OK) {
        status = bm_json_write_double(out, value);
    }
    return status == BM_OK ? bm_json_write_end(out, last) : status;
}

static bm_status write_text(FILE *out, int indent, int level, const char *key,
                            const char *value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, key);
    if (status == BM_OK) {
        status = bm_json_write_string(out, value);
    }
    return status == BM_OK ? bm_json_write_end(out, last) : status;
}

static bm_status details_write(FILE *out, const void *ctx, int indent,
                               int depth)
{
    const vs_details *details = ctx;
    const bm_summary *s = &details->base_summary;
    int level = depth + 1;
    BM_WRITE(fputs("{\n", out));
    bm_status status =
        write_text(out, indent, level, "base", details->base_call, 0);
    if (status == BM_OK) {
        status = write_text(out, indent, level, "ours", details->c->ours, 0);
    }
    if (status == BM_OK) {
        status = write_text(out, indent, level, "mode",
                            details->cold ? "cold" : "hot", 0);
    }
    if (status == BM_OK) {
        status = write_u64(out, indent, level, "calls_per_sample",
                           details->cold ? 1 : details->calls, 0);
    }
    for (int side = 0; status == BM_OK && side < 2; side++) {
        status = write_u64(out, indent, level,
                           side == VS_BASE ? "base_cpu_ns" : "ours_cpu_ns",
                           details->cpu_ns[side], 0);
        if (status == BM_OK) {
            status = write_u64(out, indent, level,
                               side == VS_BASE ? "base_cpu_calls"
                                               : "ours_cpu_calls",
                               details->cpu_calls[side], 0);
        }
    }
    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "base_summary_ns");
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));
    struct {
        const char *key;
        double value;
    } stats[] = {{"min", (double)s->min}, {"p5", s->p5},
                 {"median", s->median},   {"p95", s->p95},
                 {"max", (double)s->max}, {"mad", s->mad}};
    status = write_u64(out, indent, level + 1, "n", s->n, 0);
    for (size_t i = 0; status == BM_OK && i < 6; i++) {
        status = write_number(out, indent, level + 1, stats[i].key,
                              stats[i].value, i == 5);
    }
    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, level);
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("},\n", out));
    status = bm_json_write_name(out, indent, level, "base_samples_ns");
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("[", out));
    for (size_t i = 0; i < details->base.count; i++) {
        BM_WRITE(fprintf(out, "%s%" PRIu64, i == 0 ? "" : ", ",
                         details->base.values[i]));
    }
    BM_WRITE(fputs("]\n", out));
    status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

// Every result the invocation took, in order.
typedef struct vs_session {
    bm_result *results;
    size_t count;
    size_t capacity;
    uint32_t reps;
    int corrupt;
    int failed_checks;
} vs_session;

static bm_status param(bm_result *result, const char *key, const char *format,
                       ...) __attribute__((format(printf, 3, 4)));

static bm_status param(bm_result *result, const char *key, const char *format,
                       ...)
{
    char value[256];
    va_list args;
    va_start(args, format);
    vsnprintf(value, sizeof value, format, args);
    va_end(args);
    return bm_result_add_param(result, key, value);
}

static const char *param_of(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return NULL;
}

static const vs_details *details_of(const bm_result *result)
{
    for (size_t i = 0; i < result->attachment_count; i++) {
        if (strcmp(result->attachments[i].key, "details") == 0) {
            return result->attachments[i].ctx;
        }
    }
    return NULL;
}

static const bm_clock_snapshot *clocks_of(const bm_result *result)
{
    for (size_t i = 0; i < result->attachment_count; i++) {
        if (strcmp(result->attachments[i].key, "clocks") == 0) {
            return result->attachments[i].ctx;
        }
    }
    return NULL;
}

static double cpu_per_call(const vs_details *details, int side)
{
    return details->cpu_calls[side] > 0
               ? (double)details->cpu_ns[side] / (double)details->cpu_calls[side]
               : NAN;
}

static bm_status describe(bm_result *result, const vs_case *c,
                          const vs_pair *pair, const char *size, int sweep,
                          double load)
{
    const vs_details *details = details_of(result);
    double calls = details->cold ? 1 : pair->calls;
    double base_ns = details->base_summary.median / calls;
    double ours_ns = result->summary.median / calls;
    double ideal = bm_apple_ideal_ns(pair->bytes, BM_APPLE_CPU_GBS, 0, 0);
    bm_linalg_config config;
    bm_linalg_config_get(&config);
    char active[256] = "";
    char used[128] = "";
    const bm_clock_snapshot *snapshot = clocks_of(result);
    if (snapshot != NULL) {
        bm_stream_clusters(snapshot, active, sizeof active, used, sizeof used);
    }
    struct {
        const char *key;
        const char *format;
        double value;
    } numbers[] = {
        {"sweep", "%.0f", sweep},
        {"bytes", "%.0f", pair->bytes},
        {"flops", "%.0f", pair->flops},
        {"calls_per_sample", "%.0f", calls},
        {"load_avg_1m", "%.2f", load},
        {"base_median_ns", "%.1f", base_ns},
        {"ours_median_ns", "%.1f", ours_ns},
        {"ratio", "%.4f", vs_ratio(base_ns, ours_ns)},
        {"base_cpu_ns", "%.1f", cpu_per_call(details, VS_BASE)},
        {"ours_cpu_ns", "%.1f", cpu_per_call(details, VS_OURS)},
        {"base_gbs", "%.4g", pair->bytes / base_ns},
        {"ours_gbs", "%.4g", pair->bytes / ours_ns},
        {"base_fraction_of_229", "%.4f", ideal / base_ns},
        {"ours_fraction_of_229", "%.4f", ideal / ours_ns},
        {"ours_threads", "%.0f", config.threads},
    };
    bm_status status = param(result, "case", "%s", c->name);
    if (status == BM_OK) {
        status = param(result, "size", "%s", size);
    }
    if (status == BM_OK) {
        status = param(result, "mode", "%s", details->cold ? "cold" : "hot");
    }
    if (status == BM_OK) {
        status = param(result, "base", "%s", pair->base_call);
    }
    if (status == BM_OK && pair->trials[0] != '\0') {
        status = param(result, "base_trials_ns", "%s", pair->trials);
    }
    if (status == BM_OK) {
        status = param(result, "ours", "%s", c->ours);
    }
    for (size_t i = 0; status == BM_OK && i < sizeof numbers / sizeof *numbers;
         i++) {
        status = param(result, numbers[i].key, numbers[i].format,
                       numbers[i].value);
    }
    for (int side = 0; status == BM_OK && side < 2; side++) {
        status = param(result, side == VS_BASE ? "check_base" : "check_ours",
                       "%s [%s]", pair->check_pass[side] ? "pass" : "fail",
                       pair->check[side]);
    }
    if (status == BM_OK) {
        status = param(result, "cluster_active", "%s", active);
    }
    if (status == BM_OK) {
        status = param(result, "clusters", "%s", used);
    }
    return status;
}

static bm_result *push_result(vs_session *session)
{
    if (session->count == session->capacity) {
        size_t capacity = session->capacity == 0 ? 32 : 2 * session->capacity;
        bm_result *grown = realloc(session->results, capacity * sizeof *grown);
        if (grown == NULL) {
            return NULL;
        }
        session->results = grown;
        session->capacity = capacity;
    }
    bm_result *result = &session->results[session->count++];
    bm_result_init(result);
    return result;
}

static bm_status parse_vs_size(const char *text, uint64_t dims[VS_MAX_DIMS],
                               int *count)
{
    if (text == NULL || text[0] == '\0' || dims == NULL || count == NULL) {
        return BM_ERR_ARG;
    }
    const char *p = text;
    int n = 0;
    while (n < VS_MAX_DIMS) {
        if (*p < '0' || *p > '9') {
            return BM_ERR_ARG;
        }
        errno = 0;
        char *end = NULL;
        unsigned long long v = strtoull(p, &end, 10);
        if (errno != 0 || end == p || v == 0ull) {
            return BM_ERR_ARG;
        }
        dims[n++] = (uint64_t)v;
        if (*end == '\0') {
            *count = n;
            return BM_OK;
        }
        if (*end != 'x' && *end != 'X') {
            return BM_ERR_ARG;
        }
        p = end + 1;
    }
    return BM_ERR_ARG;
}

static bm_status run_one(vs_session *session, const vs_case *c,
                         const char *size, int sweep, int cold, char *message,
                         size_t message_size)
{
    vs_request request = {.name = c->name, .corrupt = session->corrupt};
    if (parse_vs_size(size, request.dims, &request.dim_count) != BM_OK) {
        snprintf(message, message_size, "%s: bad size '%s'", c->name, size);
        return BM_ERR_ARG;
    }
    vs_pair pair = {0};
    bm_status status = c->prepare(&request, &pair, message, message_size);
    if (status != BM_OK) {
        return status;
    }
    vs_details *details = calloc(1, sizeof *details);
    bm_result *result = details != NULL ? push_result(session) : NULL;
    if (result == NULL) {
        free(details);
        pair.release(pair.state);
        snprintf(message, message_size, "cannot hold another result");
        return BM_ERR_MEMORY;
    }
    details->c = c;
    details->cold = cold;
    details->calls = pair.calls;
    snprintf(details->base_call, sizeof details->base_call, "%s",
             pair.base_call);

    double load[3] = {0, 0, 0};
    getloadavg(load, 3);
    bm_run_policy policy = bm_run_policy_default();
    if (cold) {
        policy.min_samples = VS_COLD_SAMPLES;
        policy.max_samples = VS_COLD_SAMPLES;
        policy.min_duration_ns = 0;
    }
    if (session->reps > 0) {
        policy.min_samples = session->reps;
        policy.max_samples = session->reps;
        policy.min_duration_ns = 0;
    }
    char name[64];
    snprintf(name, sizeof name, "vs.%s", c->name);
    vs_runner runner = {.pair = &pair,
                        .policy = cold ? vs_block_policy_cold()
                                       : vs_block_policy_hot()};
    status =
        bm_run_samples(name, &policy, vs_runner_sample, &runner, NULL, result);
    pair.release(pair.state);
    details->base = runner.base;
    for (int side = 0; side < 2; side++) {
        details->cpu_ns[side] = runner.cpu_ns[side];
        details->cpu_calls[side] = runner.calls[side];
    }
    if (status == BM_OK) {
        vs_runner_trim(&runner, policy.warmup, result->samples.count);
        details->base = runner.base;
        status = bm_summary_compute(&details->base, &details->base_summary);
    }
    if (status == BM_OK) {
        bm_attachment attachment = {"details", details_write, details,
                                    details_free};
        status = bm_result_attach(result, &attachment);
    }
    if (status != BM_OK) {
        details_free(details);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "clock", "cntvct_el0");
    }
    // A cold sample is one call, which at small sizes can fall inside one
    // counter step and read 0 ns, so only hot results carry a rate.
    if (status == BM_OK && !cold) {
        bm_rate rate = {"GB/s", pair.bytes * pair.calls, 1e9};
        status = bm_result_set_rate(result, &rate);
    }
    if (status == BM_OK) {
        status = describe(result, c, &pair, size, sweep, load[0]);
    }
    if (status != BM_OK) {
        bm_result_free(result);
        session->count--;
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s %s: %s", c->name, size,
                     bm_status_str(status));
        }
        return status;
    }
    int pass = vs_checks_pass(&pair);
    session->failed_checks += !pass;
    char warmed[96];
    snprintf(warmed, sizeof warmed,
             "turns=%llu warm_ms=%.1f,%.1f unsettled=%llu,%llu",
             (unsigned long long)runner.turns, runner.warm_ns[VS_BASE] / 1e6,
             runner.warm_ns[VS_OURS] / 1e6,
             (unsigned long long)runner.unsettled[VS_BASE],
             (unsigned long long)runner.unsettled[VS_OURS]);
    printf("%s size=%s sweep=%d mode=%s base=\"%s\" base_ns=%s ours_ns=%s "
           "ratio=%s base_cpu_ns=%s ours_cpu_ns=%s "
           "base_gbs=%s ours_gbs=%s base_of_229=%s ours_of_229=%s n=%zu %s "
           "check=%s base[%s] ours[%s] load=%s clusters=\"%s\"%s%s%s\n",
           result->name, size, sweep, cold ? "cold" : "hot", pair.base_call,
           param_of(result, "base_median_ns"),
           param_of(result, "ours_median_ns"), param_of(result, "ratio"),
           param_of(result, "base_cpu_ns"), param_of(result, "ours_cpu_ns"),
           param_of(result, "base_gbs"), param_of(result, "ours_gbs"),
           param_of(result, "base_fraction_of_229"),
           param_of(result, "ours_fraction_of_229"), result->summary.n, warmed,
           pass ? "pass" : "FAIL", pair.check[VS_BASE], pair.check[VS_OURS],
           param_of(result, "load_avg_1m"), param_of(result, "cluster_active"),
           pair.trials[0] != '\0' ? " trials=\"" : "", pair.trials,
           pair.trials[0] != '\0' ? "\"" : "");
    fflush(stdout);
    return BM_OK;
}

static int same_run(const bm_result *a, const bm_result *b)
{
    return strcmp(a->name, b->name) == 0 &&
           strcmp(param_of(a, "size"), param_of(b, "size")) == 0;
}

static int is_cold(const bm_result *result)
{
    return strcmp(param_of(result, "mode"), "cold") == 0;
}

static double median_of(const bm_samples *samples)
{
    bm_summary summary;
    return bm_summary_compute(samples, &summary) == BM_OK ? summary.median
                                                           : NAN;
}

// Every sweep of one (case, size, mode) pooled.
typedef struct vs_pooled {
    size_t results;
    double base_ns;
    double ours_ns;
    double low;
    double high;
    double load_low;
    double load_high;
    double cpu_ns[2];
    int pass;
    char calls[96];
} vs_pooled;

static bm_status pool_runs(const vs_session *session, size_t from, int cold,
                           vs_pooled *out)
{
    const bm_result *first = &session->results[from];
    bm_samples base = {0};
    bm_samples ours = {0};
    uint64_t cpu_ns[2] = {0, 0};
    uint64_t cpu_calls[2] = {0, 0};
    double calls = 1;
    *out = (vs_pooled){.low = INFINITY, .load_low = INFINITY, .pass = 1};
    bm_status status = BM_OK;
    for (size_t e = from; e < session->count && status == BM_OK; e++) {
        const bm_result *result = &session->results[e];
        if (!same_run(result, first) || is_cold(result) != cold) {
            continue;
        }
        const vs_details *details = details_of(result);
        calls = cold ? 1 : details->calls;
        for (size_t i = 0; status == BM_OK && i < details->base.count; i++) {
            status = bm_samples_push(&base, details->base.values[i]);
        }
        for (size_t i = 0; status == BM_OK && i < result->samples.count; i++) {
            status = bm_samples_push(&ours, result->samples.values[i]);
        }
        for (int side = 0; side < 2; side++) {
            cpu_ns[side] += details->cpu_ns[side];
            cpu_calls[side] += details->cpu_calls[side];
        }
        double ratio = strtod(param_of(result, "ratio"), NULL);
        double load = strtod(param_of(result, "load_avg_1m"), NULL);
        out->low = fmin(out->low, ratio);
        out->high = fmax(out->high, ratio);
        out->load_low = fmin(out->load_low, load);
        out->load_high = fmax(out->load_high, load);
        out->pass = out->pass &&
                    strncmp(param_of(result, "check_base"), "pass", 4) == 0 &&
                    strncmp(param_of(result, "check_ours"), "pass", 4) == 0;
        const char *call = param_of(result, "base");
        if (strstr(out->calls, call) == NULL &&
            strlen(out->calls) + strlen(call) + 2 < sizeof out->calls) {
            strcat(out->calls, out->calls[0] != '\0' ? "," : "");
            strcat(out->calls, call);
        }
        out->results++;
    }
    if (status == BM_OK && out->results > 0) {
        out->base_ns = median_of(&base) / calls;
        out->ours_ns = median_of(&ours) / calls;
        for (int side = 0; side < 2; side++) {
            out->cpu_ns[side] = cpu_calls[side] > 0 ? (double)cpu_ns[side] /
                                                          (double)cpu_calls[side]
                                                    : NAN;
        }
    }
    bm_samples_free(&base);
    bm_samples_free(&ours);
    return status;
}

// One row per (case, size): every sweep's samples pooled per side, hot and,
// when it ran, cold, with each side's CPU time per call.
static bm_status print_table(const vs_session *session, int sweeps)
{
    printf("\n%-13s %-13s %-22s %11s %11s %7s %13s %11s %11s %7s %11s %11s "
           "%11s %11s %8s %8s %5s %s\n",
           "case", "size", "base", "base_ns", "ours_ns", "ratio",
           "sweep_ratios", "cold_base", "cold_ours", "cold_r", "base_cpu",
           "ours_cpu", "cbase_cpu", "cours_cpu", "base/229", "ours/229",
           "check", "load");
    for (size_t r = 0; r < session->count; r++) {
        const bm_result *first = &session->results[r];
        int seen = 0;
        for (size_t e = 0; e < r && !seen; e++) {
            seen = same_run(&session->results[e], first);
        }
        if (seen) {
            continue;
        }
        vs_pooled hot;
        vs_pooled cold;
        bm_status status = pool_runs(session, r, 0, &hot);
        if (status == BM_OK) {
            status = pool_runs(session, r, 1, &cold);
        }
        if (status != BM_OK) {
            return status;
        }
        double bytes = strtod(param_of(first, "bytes"), NULL);
        double ideal = bm_apple_ideal_ns(bytes, BM_APPLE_CPU_GBS, 0, 0);
        char spread[40] = "-";
        char loads[40];
        if (sweeps > 1) {
            snprintf(spread, sizeof spread, "%.3f-%.3f", hot.low, hot.high);
        }
        snprintf(loads, sizeof loads, "%.2f-%.2f",
                 fmin(hot.load_low, cold.load_low),
                 fmax(hot.load_high, cold.load_high));
        int pass = hot.pass && cold.pass;
        if (cold.results == 0) {
            cold.base_ns = cold.ours_ns = NAN;
            cold.cpu_ns[0] = cold.cpu_ns[1] = NAN;
        }
        printf("%-13s %-13s %-22s %11.1f %11.1f %7.3f %13s %11.1f %11.1f %7.3f "
               "%11.1f %11.1f %11.1f %11.1f %8.3f %8.3f %5s %s\n",
               param_of(first, "case"), param_of(first, "size"),
               hot.results > 0 ? hot.calls : cold.calls, hot.base_ns,
               hot.ours_ns, vs_ratio(hot.base_ns, hot.ours_ns), spread,
               cold.base_ns, cold.ours_ns, vs_ratio(cold.base_ns, cold.ours_ns),
               hot.cpu_ns[VS_BASE], hot.cpu_ns[VS_OURS], cold.cpu_ns[VS_BASE],
               cold.cpu_ns[VS_OURS], ideal / hot.base_ns, ideal / hot.ours_ns,
               pass ? "pass" : "FAIL", loads);
    }
    fflush(stdout);
    return BM_OK;
}

static int write_document(const char *path, const vs_session *session)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status == BM_OK) {
        status = bm_results_write_json_file(path, &machine, session->results,
                                            session->count);
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: vs: cannot write '%s': %s\n", path,
                status == BM_ERR_WRITE ? strerror(errno)
                                       : bm_status_str(status));
        return 0;
    }
    return 1;
}

static int parse_count(const char *value, unsigned long limit,
                       unsigned long *out)
{
    char *end = NULL;
    errno = 0;
    unsigned long count = strtoul(value, &end, 10);
    if (value[0] < '1' || value[0] > '9' || *end != '\0' || errno != 0 ||
        count > limit) {
        return 0;
    }
    *out = count;
    return 1;
}

int cmd_vs(int argc, char **argv)
{
    const vs_case *chosen[CASE_COUNT];
    size_t chosen_count = 0;
    char sizes[512] = "";
    const char *json_path = NULL;
    int quick = 0;
    int cold = 0;
    unsigned long sweeps = 1;
    vs_session session = {.corrupt = -1};
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            vs_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "list") == 0) {
            for (size_t c = 0; c < CASE_COUNT; c++) {
                printf("%s\n", cases[c].name);
            }
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "--quick") == 0) {
            quick = 1;
            continue;
        }
        if (strcmp(arg, "--cold") == 0) {
            cold = 1;
            continue;
        }
        if (strcmp(arg, "all") == 0) {
            for (size_t c = 0; c < CASE_COUNT; c++) {
                chosen[c] = &cases[c];
            }
            chosen_count = CASE_COUNT;
            continue;
        }
        if (arg[0] != '-') {
            const vs_case *c = find_case(arg);
            if (c == NULL) {
                fprintf(stderr, "bm: vs: unknown case '%s'\n", arg);
                return 2;
            }
            if (chosen_count == CASE_COUNT) {
                fprintf(stderr, "bm: vs: too many cases\n");
                return 2;
            }
            chosen[chosen_count++] = c;
            continue;
        }
        if (i + 1 == argc) {
            fprintf(stderr, "bm: vs: %s needs a value\n", arg);
            vs_usage(stderr);
            return 2;
        }
        const char *value = argv[++i];
        unsigned long count = 0;
        if (strcmp(arg, "--size") == 0) {
            uint64_t dims[VS_MAX_DIMS];
            int dim_count = 0;
            if (parse_vs_size(value, dims, &dim_count) != BM_OK ||
                strlen(sizes) + strlen(value) + 2 > sizeof sizes) {
                fprintf(stderr,
                        "bm: vs: --size wants 1 to 5 positive dimensions "
                        "joined by x, not '%s'\n",
                        value);
                return 2;
            }
            strcat(sizes, sizes[0] != '\0' ? " " : "");
            strcat(sizes, value);
        } else if (strcmp(arg, "--reps") == 0) {
            if (!parse_count(value, 100000, &count)) {
                fprintf(stderr, "bm: vs: --reps wants a count from 1 to "
                                "100000, not '%s'\n",
                        value);
                return 2;
            }
            session.reps = (uint32_t)count;
        } else if (strcmp(arg, "--sweeps") == 0) {
            if (!parse_count(value, 100, &count)) {
                fprintf(stderr, "bm: vs: --sweeps wants a count from 1 to "
                                "100, not '%s'\n",
                        value);
                return 2;
            }
            sweeps = count;
        } else if (strcmp(arg, "--corrupt") == 0) {
            if (strcmp(value, "base") == 0) {
                session.corrupt = VS_BASE;
            } else if (strcmp(value, "ours") == 0) {
                session.corrupt = VS_OURS;
            } else {
                fprintf(stderr, "bm: vs: --corrupt wants base or ours, not "
                                "'%s'\n",
                        value);
                return 2;
            }
        } else if (strcmp(arg, "--json-out") == 0) {
            json_path = value;
        } else {
            fprintf(stderr, "bm: vs: unknown option '%s'\n", arg);
            vs_usage(stderr);
            return 2;
        }
    }
    if (chosen_count == 0) {
        fprintf(stderr, "bm: vs: name a case, all or list\n");
        vs_usage(stderr);
        return 2;
    }
    if (quick && session.reps == 0) {
        session.reps = 10;
    }

    int exit_code = EXIT_SUCCESS;
    char message[512] = "";
    for (unsigned long sweep = 1; sweep <= sweeps && exit_code == 0;
         sweep++) {
        for (size_t c = 0; c < chosen_count && exit_code == 0; c++) {
            char list[512];
            snprintf(list, sizeof list, "%s",
                     sizes[0] != '\0' ? sizes
                     : quick          ? chosen[c]->quick
                                      : chosen[c]->sizes);
            char *save = NULL;
            for (char *size = strtok_r(list, " ", &save); size != NULL;
                 size = strtok_r(NULL, " ", &save)) {
                bm_status status = BM_OK;
                for (int mode = 0; mode <= cold && status == BM_OK; mode++) {
                    status = run_one(&session, chosen[c], size, (int)sweep,
                                     mode, message, sizeof message);
                }
                if (status != BM_OK) {
                    fprintf(stderr, "bm: vs: %s\n", message);
                    exit_code = status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
                    break;
                }
            }
        }
    }
    if (session.count > 0 && print_table(&session, (int)sweeps) != BM_OK) {
        fprintf(stderr, "bm: vs: cannot pool the sweeps\n");
        exit_code = EXIT_FAILURE;
    }
    if (session.failed_checks > 0) {
        fprintf(stderr, "bm: vs: %d result(s) failed the output check\n",
                session.failed_checks);
        exit_code = EXIT_FAILURE;
    }
    if (json_path != NULL && session.count > 0 &&
        !write_document(json_path, &session)) {
        exit_code = EXIT_FAILURE;
    }
    for (size_t r = 0; r < session.count; r++) {
        bm_result_free(&session.results[r]);
    }
    free(session.results);
    if (fflush(stdout) != 0) {
        exit_code = EXIT_FAILURE;
    }
    return exit_code;
}
