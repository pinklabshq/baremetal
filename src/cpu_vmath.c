// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/vmath.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON FP32 and FP64 transcendental math engine.
// Every op uses Estrin minimax polynomials and Tang double-double tables
// (for FP64 exp/exp2/log/log2/pow) to satisfy <= 1 ULP (<= 2 ULP for erf/pow)
// across the full IEEE-754 domain while preserving all special values.

static pthread_once_t vmath_p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t vmath_cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_VMATH_MAX_THREADS) {
        cores = BM_VMATH_MAX_THREADS;
    }
    vmath_cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&vmath_p_cores_once, detect_p_cores);
    return vmath_cached_p_cores;
}

static int valid_op(bm_vmath_op op)
{
    return op >= BM_VMATH_EXP && op <= BM_VMATH_POW;
}

static int valid_unary_op(bm_vmath_op op)
{
    return valid_op(op) && op != BM_VMATH_SINCOS && op != BM_VMATH_POW;
}

static int ranges_overlap(const void *a, const void *b, size_t bytes)
{
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return ub - ua < bytes;
    }
    return ua - ub < bytes;
}

static int partial_overlap(const void *a, const void *b, size_t bytes)
{
    return a != b && ranges_overlap(a, b, bytes);
}

bm_status bm_vmath_supports(bm_vmath_op op, bm_vmath_dtype dtype,
                            bm_vmath_mode mode)
{
    if (!valid_op(op) ||
        (dtype != BM_VMATH_F32 && dtype != BM_VMATH_F64) ||
        (mode < BM_VMATH_AUTO || mode > BM_VMATH_HETERO)) {
        return BM_ERR_ARG;
    }
    if (dtype == BM_VMATH_F64 &&
        (mode == BM_VMATH_GPU || mode == BM_VMATH_HETERO)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static uint32_t choose_threads(uint32_t req, size_t n, size_t min_par,
                               size_t min_chunk)
{
    if (req == 1u || n < min_par) {
        return 1u;
    }
    uint32_t nt = (req == 0u) ? get_p_cores() : req;
    if (nt > BM_VMATH_MAX_THREADS) {
        nt = BM_VMATH_MAX_THREADS;
    }
    size_t max_parts = (n + min_chunk - 1u) / min_chunk;
    if ((size_t)nt > max_parts) {
        nt = (uint32_t)max_parts;
    }
    return nt < 1u ? 1u : nt;
}

// ---------------------------------------------------------------------------
// 106-bit Tang double-double tables for FP64 exp/exp2/log/log2/pow (1-2 KiB)
// ---------------------------------------------------------------------------

static const double k_exp64_hi[64] = {
    0x1.0000000000000p+0, 0x1.02c9a3e778061p+0,
    0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0,
    0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0,
    0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0,
    0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0,
    0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
    0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0,
    0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
    0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0,
    0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0,
    0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0,
    0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
    0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0,
    0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0,
    0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0,
    0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
    0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0,
    0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
    0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0,
    0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
    0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0,
    0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0,
    0x1.9c49182a3f090p+0, 0x1.a0c667b5de565p+0,
    0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
    0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0,
    0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0,
    0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0,
    0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
    0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0,
    0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
    0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0,
    0x1.f50765b6e4540p+0, 0x1.fa7c1819e90d8p+0,
};

static const double k_exp64_lo[64] = {
    0x0.0p+0, -0x1.19083535b085dp-56,
    0x1.d73e2a475b465p-55, 0x1.186be4bb284ffp-57,
    0x1.8a62e4adc610bp-54, 0x1.03a1727c57b53p-59,
    -0x1.6c51039449b3ap-54, -0x1.32fbf9af1369ep-54,
    -0x1.19041b9d78a76p-55, 0x1.e5b4c7b4968e4p-55,
    0x1.e016e00a2643cp-54, 0x1.dc775814a8495p-55,
    0x1.9b07eb6c70573p-54, 0x1.2bd339940e9d9p-55,
    0x1.612e8afad1255p-55, 0x1.0024754db41d5p-54,
    0x1.6f46ad23182e4p-55, 0x1.32721843659a6p-54,
    -0x1.63aeabf42eae2p-54, -0x1.5e436d661f5e3p-56,
    0x1.ada0911f09ebcp-55, -0x1.ef3691c309278p-58,
    0x1.89b7a04ef80d0p-59, 0x1.3c1a3b69062f0p-56,
    0x1.d4397afec42e2p-56, -0x1.4b309d25957e3p-54,
    -0x1.07abe1db13cadp-55, 0x1.9bb2c011d93adp-54,
    0x1.6324c054647adp-54, 0x1.ba6f93080e65ep-54,
    -0x1.383c17e40b497p-54, -0x1.bb60987591c34p-54,
    -0x1.bdd3413b26456p-54, -0x1.bbe3a683c88abp-57,
    -0x1.16e4786887a99p-55, -0x1.0245957316dd3p-54,
    -0x1.41577ee04992fp-55, 0x1.05d02ba15797ep-56,
    -0x1.d4c1dd41532d8p-54, -0x1.fc6f89bd4f6bap-54,
    0x1.6e9f156864b27p-54, 0x1.5cc13a2e3976cp-55,
    -0x1.75fc781b57ebcp-57, -0x1.d185b7c1b85d1p-54,
    0x1.c7c46b071f2bep-56, -0x1.359495d1cd533p-54,
    -0x1.d2f6edb8d41e1p-54, 0x1.0fac90ef7fd31p-54,
    0x1.7a1cd345dcc81p-54, -0x1.2805e3084d708p-57,
    -0x1.5584f7e54ac3bp-56, 0x1.23dd07a2d9e84p-55,
    0x1.11065895048ddp-55, 0x1.2884dff483cadp-54,
    0x1.503cbd1e949dbp-56, -0x1.cbc3743797a9cp-54,
    0x1.2ed02d75b3707p-55, 0x1.c2300696db532p-54,
    -0x1.1a5cd4f184b5cp-54, 0x1.39e8980a9cc8fp-55,
    -0x1.e9c23179c2893p-54, 0x1.dc7f486a4b6b0p-54,
    0x1.9d3e12dd8a18bp-54, 0x1.74853f3a5931ep-55,
};

static const double k_log64_invc[128] = {
    0x1.6a13cd1537290p+0, 0x1.6816816816817p+0,
    0x1.661ec6a5122f9p+0, 0x1.642c8590b2164p+0,
    0x1.623fa77016240p+0, 0x1.6058160581606p+0,
    0x1.5e75bb8d015e7p+0, 0x1.5c9882b931057p+0,
    0x1.5ac056b015ac0p+0, 0x1.58ed2308158edp+0,
    0x1.571ed3c506b3ap+0, 0x1.5555555555555p+0,
    0x1.5390948f40febp+0, 0x1.51d07eae2f815p+0,
    0x1.5015015015015p+0, 0x1.4e5e0a72f0539p+0,
    0x1.4cab88725af6ep+0, 0x1.4afd6a052bf5bp+0,
    0x1.49539e3b2d067p+0, 0x1.47ae147ae147bp+0,
    0x1.460cbc7f5cf9ap+0, 0x1.446f86562d9fbp+0,
    0x1.42d6625d51f87p+0, 0x1.4141414141414p+0,
    0x1.3fb013fb013fbp+0, 0x1.3e22cbce4a902p+0,
    0x1.3c995a47babe7p+0, 0x1.3b13b13b13b14p+0,
    0x1.3991c2c187f63p+0, 0x1.3813813813814p+0,
    0x1.3698df3de0748p+0, 0x1.3521cfb2b78c1p+0,
    0x1.33ae45b57bcb2p+0, 0x1.323e34a2b10bfp+0,
    0x1.30d190130d190p+0, 0x1.2f684bda12f68p+0,
    0x1.2e025c04b8097p+0, 0x1.2c9fb4d812ca0p+0,
    0x1.2b404ad012b40p+0, 0x1.29e4129e4129ep+0,
    0x1.288b01288b013p+0, 0x1.27350b8812735p+0,
    0x1.25e22708092f1p+0, 0x1.2492492492492p+0,
    0x1.23456789abcdfp+0, 0x1.21fb78121fb78p+0,
    0x1.20b470c67c0d9p+0, 0x1.1f7047dc11f70p+0,
    0x1.1e2ef3b3fb874p+0, 0x1.1cf06ada2811dp+0,
    0x1.1bb4a4046ed29p+0, 0x1.1a7b9611a7b96p+0,
    0x1.19453808ca29cp+0, 0x1.1811811811812p+0,
    0x1.16e0689427379p+0, 0x1.15b1e5f75270dp+0,
    0x1.1485f0e0acd3bp+0, 0x1.135c81135c811p+0,
    0x1.12358e75d3033p+0, 0x1.1111111111111p+0,
    0x1.0fef010fef011p+0, 0x1.0ecf56be69c90p+0,
    0x1.0db20a88f4696p+0, 0x1.0c9714fbcda3bp+0,
    0x1.0b7e6ec259dc8p+0, 0x1.0a6810a6810a7p+0,
    0x1.0953f39010954p+0, 0x1.0842108421084p+0,
    0x1.073260a47f7c6p+0, 0x1.0624dd2f1a9fcp+0,
    0x1.05197f7d73404p+0, 0x1.0410410410410p+0,
    0x1.03091b51f5e1ap+0, 0x1.0204081020408p+0,
    0x1.0101010101010p+0, 0x1.0000000000000p+0,
    0x1.fc07f01fc07f0p-1, 0x1.f81f81f81f820p-1,
    0x1.f44659e4a4271p-1, 0x1.f07c1f07c1f08p-1,
    0x1.ecc07b301ecc0p-1, 0x1.e9131abf0b767p-1,
    0x1.e573ac901e574p-1, 0x1.e1e1e1e1e1e1ep-1,
    0x1.de5d6e3f8868ap-1, 0x1.dae6076b981dbp-1,
    0x1.d77b654b82c34p-1, 0x1.d41d41d41d41dp-1,
    0x1.d0cb58f6ec074p-1, 0x1.cd85689039b0bp-1,
    0x1.ca4b3055ee191p-1, 0x1.c71c71c71c71cp-1,
    0x1.c3f8f01c3f8f0p-1, 0x1.c0e070381c0e0p-1,
    0x1.bdd2b899406f7p-1, 0x1.bacf914c1bad0p-1,
    0x1.b7d6c3dda338bp-1, 0x1.b4e81b4e81b4fp-1,
    0x1.b2036406c80d9p-1, 0x1.af286bca1af28p-1,
    0x1.ac5701ac5701bp-1, 0x1.a98ef606a63bep-1,
    0x1.a6d01a6d01a6dp-1, 0x1.a41a41a41a41ap-1,
    0x1.a16d3f97a4b02p-1, 0x1.9ec8e951033d9p-1,
    0x1.9c2d14ee4a102p-1, 0x1.999999999999ap-1,
    0x1.970e4f80cb872p-1, 0x1.948b0fcd6e9e0p-1,
    0x1.920fb49d0e229p-1, 0x1.8f9c18f9c18fap-1,
    0x1.8d3018d3018d3p-1, 0x1.8acb90f6bf3aap-1,
    0x1.886e5f0abb04ap-1, 0x1.8618618618618p-1,
    0x1.83c977ab2beddp-1, 0x1.8181818181818p-1,
    0x1.7f405fd017f40p-1, 0x1.7d05f417d05f4p-1,
    0x1.7ad2208e0ecc3p-1, 0x1.78a4c8178a4c8p-1,
    0x1.767dce434a9b1p-1, 0x1.745d1745d1746p-1,
    0x1.724287f46debcp-1, 0x1.702e05c0b8170p-1,
    0x1.6e1f76b4337c7p-1, 0x1.6c16c16c16c17p-1,
};

static const double k_log64_hi[128] = {
    -0x1.630030b3aac48p-2, -0x1.5d5bddf595f31p-2,
    -0x1.57bf753c8d1fbp-2, -0x1.522ae0738a3d7p-2,
    -0x1.4c9e09e172c3dp-2, -0x1.4718dc271c41cp-2,
    -0x1.419b423d5e8c6p-2, -0x1.3c25277333183p-2,
    -0x1.36b6776be1116p-2, -0x1.314f1e1d35ce3p-2,
    -0x1.2bef07cdc9355p-2, -0x1.269621134db91p-2,
    -0x1.214456d0eb8d5p-2, -0x1.1bf99635a6b95p-2,
    -0x1.16b5ccbacfb73p-2, -0x1.1178e8227e47ap-2,
    -0x1.0c42d676162e2p-2, -0x1.07138604d5864p-2,
    -0x1.01eae5626c691p-2, -0x1.f991c6cb3b37ap-3,
    -0x1.ef5ade4dcffe5p-3, -0x1.e530effe71013p-3,
    -0x1.db13db0d48941p-3, -0x1.d1037f2655e7bp-3,
    -0x1.c6ffbc6f00f71p-3, -0x1.bd087383bd8aap-3,
    -0x1.b31d8575bce3bp-3, -0x1.a93ed3c8ad9e5p-3,
    -0x1.9f6c407089663p-3, -0x1.95a5adcf70182p-3,
    -0x1.8beafeb38fe8fp-3, -0x1.823c16551a3c0p-3,
    -0x1.7898d85444c74p-3, -0x1.6f0128b756ab9p-3,
    -0x1.6574ebe8c1339p-3, -0x1.5bf406b543db0p-3,
    -0x1.527e5e4a1b58dp-3, -0x1.4913d8333b563p-3,
    -0x1.3fb45a59928cap-3, -0x1.365fcb0159014p-3,
    -0x1.2d1610c86813dp-3, -0x1.23d712a49c201p-3,
    -0x1.1aa2b7e23f729p-3, -0x1.1178e8227e47ap-3,
    -0x1.08598b59e3a07p-3, -0x1.fe89139dbd565p-4,
    -0x1.ec739830a1126p-4, -0x1.da7276384469ep-4,
    -0x1.c885801bc4b20p-4, -0x1.b6ac88dad5b1dp-4,
    -0x1.a4e7640b1bc38p-4, -0x1.9335e5d594988p-4,
    -0x1.8197e2f40e3f0p-4, -0x1.700d30aeac0e8p-4,
    -0x1.5e95a4d9791cdp-4, -0x1.4d3115d207eacp-4,
    -0x1.3bdf5a7d1ee5ep-4, -0x1.2aa04a44717a1p-4,
    -0x1.1973bd1465561p-4, -0x1.08598b59e3a06p-4,
    -0x1.eea31c006b87cp-5, -0x1.ccb73cdddb2d0p-5,
    -0x1.aaef2d0fb1108p-5, -0x1.894aa149fb34bp-5,
    -0x1.67c94f2d4bb65p-5, -0x1.466aed42de3f9p-5,
    -0x1.252f32f8d1840p-5, -0x1.0415d89e74440p-5,
    -0x1.c63d2ec14aad7p-6, -0x1.8492528c8cac5p-6,
    -0x1.432a925980cbcp-6, -0x1.0205658935837p-6,
    -0x1.82448a388a283p-7, -0x1.010157588de69p-7,
    -0x1.0080559588b25p-8, 0x0.0p+0,
    0x1.fe02a6b106799p-8, 0x1.fc0a8b0fc03c4p-7,
    0x1.7b91b07d5b126p-6, 0x1.f829b0e7832f8p-6,
    0x1.39e87b9febd68p-5, 0x1.77458f632dcffp-5,
    0x1.b42dd711971b9p-5, 0x1.f0a30c01162a8p-5,
    0x1.16536eea37ae3p-4, 0x1.341d7961bd1d0p-4,
    0x1.51b073f06183cp-4, 0x1.6f0d28ae56b4ep-4,
    0x1.8c345d6319b23p-4, 0x1.a926d3a4ad562p-4,
    0x1.c5e548f5bc743p-4, 0x1.e27076e2af2eap-4,
    0x1.fec9131dbeabcp-4, 0x1.0d77e7cd08e5bp-3,
    0x1.1b72ad52f67a2p-3, 0x1.29552f81ff521p-3,
    0x1.371fc201e8f75p-3, 0x1.44d2b6ccb7d1cp-3,
    0x1.526e5e3a1b438p-3, 0x1.5ff3070a793d6p-3,
    0x1.6d60fe719d21bp-3, 0x1.7ab890210d907p-3,
    0x1.87fa06520c911p-3, 0x1.9525a9cf456b6p-3,
    0x1.a23bc1fe2b561p-3, 0x1.af3c94e80bff3p-3,
    0x1.bc286742d8cd4p-3, 0x1.c8ff7c79a9a20p-3,
    0x1.d5c216b4fbb94p-3, 0x1.e27076e2af2e8p-3,
    0x1.ef0adcbdc5935p-3, 0x1.fb9186d5e3e29p-3,
    0x1.0402594b4d041p-2, 0x1.0a324e27390e2p-2,
    0x1.1058bf9ae4ad4p-2, 0x1.1675cababa60fp-2,
    0x1.1c898c16999fbp-2, 0x1.22941fbcf7966p-2,
    0x1.2895a13de86a4p-2, 0x1.2e8e2bae11d31p-2,
    0x1.347dd9a987d56p-2, 0x1.3a64c556945eap-2,
    0x1.404308686a7e4p-2, 0x1.4618bc21c5ec2p-2,
    0x1.4be5f957778a1p-2, 0x1.51aad872df82ep-2,
    0x1.5767717455a6cp-2, 0x1.5d1bdbf5809cap-2,
};

static const double k_log64_lo[128] = {
    -0x1.ee0c6728fffccp-56, -0x1.d5f75b9a23ae4p-59,
    0x1.2908d15f88b63p-57, -0x1.3840b263acb43p-56,
    0x1.123615b147a5fp-58, -0x1.d8fb4c14c56eep-56,
    -0x1.5b7648704e721p-58, -0x1.152d81af5713ap-56,
    0x1.324f0e8838590p-58, -0x1.22966f61a3c23p-56,
    0x1.22dad7fd86088p-56, -0x1.e0efadd9db02ap-56,
    0x1.50a2dca28b3edp-58, 0x1.e9575c2124912p-56,
    -0x1.56fbd28b40935p-56, -0x1.b8ce2d07f1cb7p-56,
    0x1.5a74e18a8bb85p-56, 0x1.24e912b16ec8bp-60,
    -0x1.d9f5bd0b5b348p-57, -0x1.ecca0cdf30143p-58,
    -0x1.7754d2238f75fp-58, 0x1.f7627ef82f3f0p-57,
    0x1.8af715b0349a4p-57, 0x1.3f3adb7b71cbcp-58,
    0x1.ae58b2c57a4a5p-57, 0x1.1165504ad749ep-59,
    0x1.0d4eace1aa537p-59, -0x1.bcafa9de97202p-57,
    0x1.52979a7e86605p-57, -0x1.8a16283fdbd1cp-57,
    0x1.54aae92cd0b87p-59, -0x1.6dcd318f4187ep-57,
    -0x1.be3dbaf3ec804p-60, 0x1.37967087859b9p-59,
    -0x1.c5961e173bc82p-57, 0x1.1f5b44c0df7f7p-61,
    0x1.b8d4b411cadffp-60, 0x1.0d5604930f137p-58,
    0x1.d87e6a354d057p-57, -0x1.bea08d2dca256p-57,
    -0x1.d997036941a6dp-60, -0x1.51c7e9efae297p-57,
    -0x1.6e44389934420p-57, 0x1.0e63a5f01c693p-58,
    0x1.fd7009902bf32p-57, 0x1.ac9f4215f9394p-58,
    -0x1.eea033743f95bp-58, -0x1.401fa71733017p-58,
    0x1.5c734aa6598fcp-58, 0x1.002bf768e52d0p-58,
    0x1.9b5ca203e4259p-58, 0x1.478a85704ccb7p-58,
    0x1.230690020895fp-59, -0x1.a36a677b4c8b2p-59,
    0x1.4c78ba3a3baf6p-58, -0x1.da7d0b1e10b2fp-60,
    -0x1.f52eda76b68acp-60, -0x1.aea2c72d05c08p-58,
    0x1.7aac1b3d35680p-58, 0x1.dd7009902bf32p-58,
    0x1.7c9f9276f6cd8p-60, 0x1.e48fb0500efd5p-59,
    -0x1.68d4eed0b82aep-59, 0x1.2ba0b44cfaee5p-59,
    -0x1.0413e6505e5f9p-59, 0x1.9badefe942718p-60,
    -0x1.ae021b67a9ba8p-61, -0x1.c05cf1d753621p-59,
    -0x1.8fe7acbca131dp-63, 0x1.d192d0619fa68p-60,
    0x1.8cdaf39004193p-60, -0x1.27c8e8416e717p-60,
    -0x1.04b16137f0970p-62, -0x1.46662d417cecep-62,
    -0x1.f96638cf63675p-62, 0x0.0p+0,
    -0x1.e44b7e3711e7fp-67, -0x1.83092c5964281p-62,
    -0x1.6d80ab38e9430p-62, 0x1.33e3f04f1ef25p-60,
    -0x1.5bfa937f551b7p-59, 0x1.8d3ca87b92968p-63,
    0x1.0a34531f67db5p-59, 0x1.85f325c5bbacdp-59,
    0x1.2189705cf74cap-58, -0x1.3599f227becbbp-58,
    -0x1.5b61c65e5741ap-58, -0x1.20db323097324p-59,
    -0x1.294d2f5668495p-58, -0x1.d7a16eab1e2adp-59,
    0x1.2eb0bf7c0b0d9p-59, -0x1.61578001e015ap-60,
    -0x1.5746b9981b36cp-58, 0x1.9a5dc5e9030adp-57,
    -0x1.fbe7ee5c69946p-57, 0x1.301771c407dc0p-57,
    0x1.e6cb62af18a02p-62, 0x1.7d3d950f87e23p-59,
    -0x1.546ff8a470d3ap-57, -0x1.bc60efafc6f6cp-58,
    0x1.d551d97132e87p-57, -0x1.1072534a57e7dp-57,
    -0x1.9f7fdbfa08d9ap-57, -0x1.26fb3e2b1d1dap-57,
    0x1.24dc46c1ea664p-57, 0x1.a3398064df33ep-57,
    0x1.cfce744870f57p-58, -0x1.4f689f8434011p-57,
    -0x1.a37794d03657dp-58, -0x1.61578001e015ep-59,
    0x1.e8637950dc20dp-57, 0x1.355519b0de535p-57,
    -0x1.08ec217a5022dp-57, 0x1.bdcfde8061c03p-56,
    0x1.3f415699663ecp-63, 0x1.ce63eab883727p-61,
    0x1.9f1a39d500e3cp-56, -0x1.dbd7ac258a2bdp-58,
    0x1.7ad24c13f040fp-56, -0x1.1e99b72bd7bf2p-57,
    -0x1.16ea62c048cfbp-56, 0x1.cbcd735d03424p-60,
    -0x1.f79f6c1059cdbp-57, -0x1.7a42642661c62p-61,
    -0x1.4b366b609027ap-58, -0x1.d8db0a7cc1543p-56,
    -0x1.fb2a49af933e8p-57, -0x1.7dc9c7c23801fp-56,
};

static const double k_log2_64_hi[128] = {
    -0x1.0014332be0032p-1, -0x1.f804ae8d0cd04p-2,
    -0x1.efec61b011f85p-2, -0x1.e7df5fe538ab3p-2,
    -0x1.dfdd89d586e2cp-2, -0x1.d7e6c0abc357bp-2,
    -0x1.cffae611ad12ap-2, -0x1.c819dc2d45fe4p-2,
    -0x1.c043859e2fdb2p-2, -0x1.b877c57b1b06fp-2,
    -0x1.b0b67f4f46812p-2, -0x1.a8ff971810a5dp-2,
    -0x1.a152f142981b5p-2, -0x1.99b072a96c6b2p-2,
    -0x1.921800924dd3bp-2, -0x1.8a8980abfbd30p-2,
    -0x1.8304d90c11fd1p-2, -0x1.7b89f02cf2aafp-2,
    -0x1.7418acebbf18fp-2, -0x1.6cb0f6865c8ebp-2,
    -0x1.6552b49986277p-2, -0x1.5dfdcf1eeae0fp-2,
    -0x1.56b22e6b578e5p-2, -0x1.4f6fbb2cec598p-2,
    -0x1.48365e695d797p-2, -0x1.4106017c3eca0p-2,
    -0x1.39de8e1559f6ep-2, -0x1.32bfee370ee6ap-2,
    -0x1.2baa0c34be1ebp-2, -0x1.249cd2b13cd6fp-2,
    -0x1.1d982c9d5270ap-2, -0x1.169c05363f157p-2,
    -0x1.0fa848044b352p-2, -0x1.08bce0d95fa36p-2,
    -0x1.01d9bbcfa61d4p-2, -0x1.f5fd8a9063e32p-3,
    -0x1.e857d3d361368p-3, -0x1.dac22d3e441d6p-3,
    -0x1.cd3c712d31106p-3, -0x1.bfc67a7fff4cap-3,
    -0x1.b2602497d534ap-3, -0x1.a5094b54d2828p-3,
    -0x1.97c1cb13c7ec0p-3, -0x1.8a8980abfbd30p-3,
    -0x1.7d60496cfbb4cp-3, -0x1.7046031c79f84p-3,
    -0x1.633a8bf437ce6p-3, -0x1.563dc29ffacafp-3,
    -0x1.494f863b8df32p-3, -0x1.3c6fb650cde51p-3,
    -0x1.2f9e32d5bfdd1p-3, -0x1.22dadc2ab3496p-3,
    -0x1.162593186da70p-3, -0x1.097e38ce6064ep-3,
    -0x1.f9c95dc1d1167p-4, -0x1.e0b1ae8f2fd56p-4,
    -0x1.c7b528b70f1bcp-4, -0x1.aed391ab6674ap-4,
    -0x1.960caf9abb7c1p-4, -0x1.7d60496cfbb4bp-4,
    -0x1.64ce26c067157p-4, -0x1.4c560fe68af8bp-4,
    -0x1.33f7cde14cf63p-4, -0x1.1bb32a60054a2p-4,
    -0x1.0387efbca86a7p-4, -0x1.d6ebd1f1fec14p-5,
    -0x1.a6f9c377dd31dp-5, -0x1.77394c9d958d0p-5,
    -0x1.47aa07357703cp-5, -0x1.184b8e4c56afcp-5,
    -0x1.d23afc49139f1p-6, -0x1.743ee861f353fp-6,
    -0x1.16a21e20a0a29p-6, -0x1.72c7ba20f731cp-7,
    -0x1.720d9c06a8348p-8, 0x0.0p+0,
    0x1.6fe50b6ef085dp-7, 0x1.6e79685c2d212p-6,
    0x1.11cd1d513341bp-5, 0x1.6bad3758efd81p-5,
    0x1.c4dfab90aab6ap-5, 0x1.0eb389fa29f9dp-4,
    0x1.3aa2fdd27f1bfp-4, 0x1.663f6fac91318p-4,
    0x1.918a16e46335ep-4, 0x1.bc84240adabb9p-4,
    0x1.e72ec117fa5adp-4, 0x1.08c588cda79e5p-3,
    0x1.1dcd197552b7dp-3, 0x1.32ae9e278ae19p-3,
    0x1.476a9f983f74dp-3, 0x1.5c01a39fbd68bp-3,
    0x1.70742d4ef0280p-3, 0x1.84c2bd02f03b6p-3,
    0x1.98edd077e70e1p-3, 0x1.acf5e2db4ec91p-3,
    0x1.c0db6cdd94defp-3, 0x1.d49ee4c32596cp-3,
    0x1.e840be74e6a4dp-3, 0x1.fbc16b902680dp-3,
    0x1.0790adbb03009p-2, 0x1.11307dad30b74p-2,
    0x1.1ac05b291f070p-2, 0x1.24407ab0e073ap-2,
    0x1.2db10fc4d9aaep-2, 0x1.37124cea4cdedp-2,
    0x1.406463b1b0448p-2, 0x1.49a784bcd1b8ap-2,
    0x1.52dbdfc4c96b5p-2, 0x1.5c01a39fbd689p-2,
    0x1.6518fe4677ba6p-2, 0x1.6e221cd9d0cddp-2,
    0x1.771d2ba7efb3cp-2, 0x1.800a563161c53p-2,
    0x1.88e9c72e0b224p-2, 0x1.91bba891f170ap-2,
    0x1.9a802391e2330p-2, 0x1.a33760a7f6051p-2,
    0x1.abe18797f1f4ap-2, 0x1.b47ebf73882a1p-2,
    0x1.bd0f2e9e79032p-2, 0x1.c592fad295b57p-2,
    0x1.ce0a4923a587dp-2, 0x1.d6753e032ea0ep-2,
    0x1.ded3fd442364cp-2, 0x1.e726aa1e754d3p-2,
    0x1.ef6d67328e220p-2, 0x1.f7a8568cb06cep-2,
};

static const double k_log2_64_lo[128] = {
    -0x1.89a1406e32848p-57, 0x1.7f26898edf303p-56,
    -0x1.5610d7b2285dbp-56, 0x1.a6bba73a4b72bp-56,
    -0x1.ec6aebd763585p-56, 0x1.4a0f01ebcfde3p-57,
    0x1.00b1f6c60bc47p-57, 0x1.a3fc6c5fa8c00p-56,
    -0x1.4519e3dae8c73p-59, -0x1.67605cac48719p-56,
    0x1.dbf0f15d37a39p-56, 0x1.64f1e45ceac62p-56,
    0x1.8152d119fb2fcp-57, 0x1.f985970c7a96cp-59,
    -0x1.e6af239046163p-56, -0x1.4e04c59d14c4dp-56,
    -0x1.16df520312b8cp-57, -0x1.9dea463052c2cp-56,
    -0x1.86a6fadac06e2p-58, 0x1.c84aae3be625bp-56,
    0x1.3d0e89fa03861p-58, 0x1.ac206233f7e96p-56,
    0x1.85c6cbe880ccep-58, -0x1.c8fcac637214fp-58,
    0x1.6e6f3f6e3c95dp-56, -0x1.355746781a69ap-56,
    -0x1.071ad88ab7bb6p-56, 0x1.484a01a34cd41p-57,
    0x1.3c28e180d9979p-58, 0x1.6b4a82d7fe1a1p-56,
    -0x1.8d3919b168d76p-57, -0x1.d12bf89dfaf60p-56,
    0x1.861ab04c8a075p-56, 0x1.07bb7f5aae567p-60,
    -0x1.4d477b551c301p-62, 0x1.4863f501fda67p-57,
    0x1.369a5d50a1255p-57, 0x1.f119e79f40af4p-59,
    -0x1.3ed3a50a8ce52p-57, 0x1.fd8e8cc786676p-57,
    -0x1.8d32305665191p-58, 0x1.98dc4a74f5539p-58,
    0x1.f455603734c50p-58, 0x1.f0f9449d09a6fp-57,
    -0x1.6ec2857d8c04dp-57, -0x1.5be41b06e36f6p-61,
    0x1.132dead902125p-58, -0x1.4ef1a1c718c01p-58,
    -0x1.8a3b278a35951p-61, -0x1.0be4fa2f11c07p-57,
    0x1.c5b627c235e59p-57, -0x1.a27ffc9cb04f3p-59,
    0x1.a832290aa700cp-57, -0x1.99dad32e3848cp-57,
    0x1.80e402a2a3a87p-58, -0x1.0bd0ff2086d0cp-61,
    -0x1.d858cf3109badp-59, 0x1.90f87244276f2p-59,
    -0x1.537eaf0c6453ep-65, 0x1.43262817eda5bp-61,
    0x1.a563b043cf4bap-59, 0x1.e9a084e2495d3p-61,
    0x1.1feb8a7e27ee4p-58, -0x1.d70b977e426afp-58,
    -0x1.2abf3667d8905p-64, -0x1.27597bcf45294p-63,
    0x1.bc9348fcc0f79p-60, 0x1.9db057278adc6p-59,
    -0x1.b56338878f8cfp-62, -0x1.f4850f40e51c9p-59,
    -0x1.949d7b78ec8c6p-60, -0x1.0868f1ace3ee3p-61,
    0x1.625cf39794701p-62, 0x1.7a34d25ca8edbp-62,
    0x1.b96130c82c613p-62, 0x0.0p+0,
    0x1.463d48b85f0c2p-64, 0x1.d49b0ada3a0c8p-60,
    0x1.5f8bd2c8d414ep-62, 0x1.af90b696d7e10p-59,
    0x1.fe72abfe9eeabp-59, -0x1.4171a24e24942p-58,
    -0x1.fa374515f3944p-60, -0x1.1df362ae68bc6p-60,
    0x1.b9acb4dc3255fp-60, 0x1.0446f0f41f7cbp-59,
    -0x1.30fc17715a264p-58, 0x1.ad360c66fed99p-58,
    -0x1.78c7111c9a72ep-57, -0x1.9855ac57fff35p-60,
    0x1.e61c679fd0076p-58, -0x1.f6dc21221666bp-57,
    -0x1.d95a7dbcc6993p-59, -0x1.f84eecba83c8ep-59,
    -0x1.97764e85ed0f6p-60, 0x1.a70644c9f70f2p-60,
    0x1.85b1a824e6d56p-57, 0x1.cb858f16e12d5p-57,
    -0x1.655b43c26275fp-58, 0x1.94718f85f92e0p-61,
    -0x1.6bdc592e7d975p-56, 0x1.47523d83ea177p-58,
    0x1.61471580a9b58p-56, 0x1.a46a0cfd5da7cp-56,
    0x1.02f77814ac1edp-57, 0x1.05c3d2cf67559p-56,
    0x1.fd241480569abp-59, -0x1.cc2d296ee388cp-56,
    0x1.ff7288d78220ap-57, 0x1.0f48164c23670p-58,
    0x1.254b5c0b8ba99p-56, 0x1.c2e2205e47646p-56,
    -0x1.5cac151a2fa98p-58, -0x1.3c83c71cbe6b3p-57,
    0x1.0c2033a4f6641p-58, 0x1.30395ac11db40p-57,
    -0x1.7ba78836b5b85p-57, -0x1.8ba864ee95507p-60,
    0x1.4be3a2a043d68p-56, 0x1.a63236ae58807p-64,
    -0x1.799337667c7d9p-59, -0x1.295fe9031806bp-57,
    -0x1.86ed1fbe6bf74p-57, 0x1.16520bc0d0f59p-56,
    0x1.9741831905d00p-56, -0x1.d821361d7bb7ep-57,
    -0x1.619b4afe65de7p-56, -0x1.7e86fec6d27fap-57,
};

static const double k_cbrt2_hi64[3] = {
    0x1.0000000000000p+0, 0x1.428a2f98d728bp+0, 0x1.965fea53d6e3dp+0,
};
static const double k_cbrt2_lo64[3] = {
    0x0.0p+0, -0x1.ddc22548ea41ep-56, -0x1.f53e999952f09p-54,
};

static const float k_cbrt2_hi32[3] = {
    0x1.000000p+0f, 0x1.428a30p+0f, 0x1.965feap+0f,
};
static const float k_cbrt2_lo32[3] = {
    0x0.0p+0f, -0x1.cd22f2p-26f, 0x1.4f5ba2p-25f,
};

// ---------------------------------------------------------------------------
// NEON double-double and double-float helpers
// ---------------------------------------------------------------------------

static inline void two_sum_f64(float64x2_t a, float64x2_t b, float64x2_t *s,
                               float64x2_t *e)
{
    float64x2_t sum = vaddq_f64(a, b);
    float64x2_t v = vsubq_f64(sum, a);
    *s = sum;
    *e = vaddq_f64(vsubq_f64(a, vsubq_f64(sum, v)), vsubq_f64(b, v));
}

static inline void two_sum_f32(float32x4_t a, float32x4_t b, float32x4_t *s,
                               float32x4_t *e)
{
    float32x4_t sum = vaddq_f32(a, b);
    float32x4_t v = vsubq_f32(sum, a);
    *s = sum;
    *e = vaddq_f32(vsubq_f32(a, vsubq_f32(sum, v)), vsubq_f32(b, v));
}

static inline int all_u64_true(uint64x2_t m)
{
    return vminvq_u32(vreinterpretq_u32_u64(m)) != 0u;
}

static inline int all_u32_true(uint32x4_t m)
{
    return vminvq_u32(m) != 0u;
}

// ---------------------------------------------------------------------------
// FP64 NEON fast-path vector kernels (<= 1 ULP; <= 2 ULP for erf/pow)
// ---------------------------------------------------------------------------

static inline float64x2_t neon_exp_f64_v(float64x2_t x)
{
    const float64x2_t inv_ln2_64 = vdupq_n_f64(0x1.71547652b82fep+6);
    const float64x2_t ln2_64_hi = vdupq_n_f64(0x1.62e42fefa0000p-7);
    const float64x2_t ln2_64_lo = vdupq_n_f64(0x1.cf79abc9e3b3ap-46);

    float64x2_t z = vmulq_f64(x, inv_ln2_64);
    float64x2_t kd = vrndnq_f64(z);
    int64x2_t ki = vcvtq_s64_f64(kd);

    float64x2_t r = vfmsq_f64(x, kd, ln2_64_hi);
    r = vfmsq_f64(r, kd, ln2_64_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t p23 =
        vfmaq_f64(vdupq_n_f64(0x1.ffffffffff57fp-2),
                  vdupq_n_f64(0x1.555555555493bp-3), r);
    float64x2_t p45 =
        vfmaq_f64(vdupq_n_f64(0x1.55556b3305040p-5),
                  vdupq_n_f64(0x1.111123dc32a3cp-7), r);
    float64x2_t poly = vfmaq_f64(r, r2, vfmaq_f64(p23, r2, p45));

    uint64_t j0 = (uint64_t)vgetq_lane_s64(ki, 0) & 63u;
    uint64_t j1 = (uint64_t)vgetq_lane_s64(ki, 1) & 63u;
    float64x2_t t_hi = (float64x2_t){k_exp64_hi[j0], k_exp64_hi[j1]};
    float64x2_t t_lo = (float64x2_t){k_exp64_lo[j0], k_exp64_lo[j1]};

    int64x2_t m = vshrq_n_s64(ki, 6);
    float64x2_t scale = vreinterpretq_f64_s64(
        vshlq_n_s64(vaddq_s64(m, vdupq_n_s64(1023)), 52));
    float64x2_t val = vaddq_f64(t_hi, vfmaq_f64(t_lo, t_hi, poly));
    return vmulq_f64(val, scale);
}

static inline float64x2_t neon_exp_dd_f64_v(float64x2_t x_hi, float64x2_t x_lo)
{
    const float64x2_t inv_ln2_64 = vdupq_n_f64(0x1.71547652b82fep+6);
    const float64x2_t ln2_64_hi = vdupq_n_f64(0x1.62e42fefa0000p-7);
    const float64x2_t ln2_64_lo = vdupq_n_f64(0x1.cf79abc9e3b3ap-46);

    float64x2_t kd = vrndnq_f64(vmulq_f64(x_hi, inv_ln2_64));
    int64x2_t ki = vcvtq_s64_f64(kd);

    float64x2_t r = vfmsq_f64(x_hi, kd, ln2_64_hi);
    r = vaddq_f64(vfmsq_f64(r, kd, ln2_64_lo), x_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t p23 =
        vfmaq_f64(vdupq_n_f64(0x1.ffffffffff57fp-2),
                  vdupq_n_f64(0x1.555555555493bp-3), r);
    float64x2_t p45 =
        vfmaq_f64(vdupq_n_f64(0x1.55556b3305040p-5),
                  vdupq_n_f64(0x1.111123dc32a3cp-7), r);
    float64x2_t poly = vfmaq_f64(r, r2, vfmaq_f64(p23, r2, p45));

    uint64_t j0 = (uint64_t)vgetq_lane_s64(ki, 0) & 63u;
    uint64_t j1 = (uint64_t)vgetq_lane_s64(ki, 1) & 63u;
    float64x2_t t_hi = (float64x2_t){k_exp64_hi[j0], k_exp64_hi[j1]};
    float64x2_t t_lo = (float64x2_t){k_exp64_lo[j0], k_exp64_lo[j1]};

    int64x2_t m = vshrq_n_s64(ki, 6);
    float64x2_t scale = vreinterpretq_f64_s64(
        vshlq_n_s64(vaddq_s64(m, vdupq_n_s64(1023)), 52));
    float64x2_t val = vaddq_f64(t_hi, vfmaq_f64(t_lo, t_hi, poly));
    return vmulq_f64(val, scale);
}

static inline float64x2_t neon_exp2_dd_f64_v(float64x2_t x_hi, float64x2_t x_lo)
{
    float64x2_t kd = vrndnq_f64(vmulq_f64(x_hi, vdupq_n_f64(64.0)));
    int64x2_t ki = vcvtq_s64_f64(kd);
    float64x2_t r = vaddq_f64(vfmsq_f64(x_hi, kd, vdupq_n_f64(0.015625)), x_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t p12 =
        vfmaq_f64(vdupq_n_f64(0x1.62e42fefa39efp-1),
                  vdupq_n_f64(0x1.ebfbdff82ac52p-3), r);
    float64x2_t p34 =
        vfmaq_f64(vdupq_n_f64(0x1.c6b08d70486acp-5),
                  vdupq_n_f64(0x1.3b2ad0385b56cp-7), r);
    float64x2_t poly =
        vmulq_f64(r, vfmaq_f64(p12, r2,
                               vfmaq_f64(p34, r2,
                                         vdupq_n_f64(0x1.5d881a7ed12a0p-10))));

    uint64_t j0 = (uint64_t)vgetq_lane_s64(ki, 0) & 63u;
    uint64_t j1 = (uint64_t)vgetq_lane_s64(ki, 1) & 63u;
    float64x2_t t_hi = (float64x2_t){k_exp64_hi[j0], k_exp64_hi[j1]};
    float64x2_t t_lo = (float64x2_t){k_exp64_lo[j0], k_exp64_lo[j1]};

    int64x2_t m = vshrq_n_s64(ki, 6);
    float64x2_t scale = vreinterpretq_f64_s64(
        vshlq_n_s64(vaddq_s64(m, vdupq_n_s64(1023)), 52));
    float64x2_t val = vaddq_f64(t_hi, vfmaq_f64(t_lo, t_hi, poly));
    return vmulq_f64(val, scale);
}

static inline float64x2_t neon_log_f64_v(float64x2_t x)
{
    uint64x2_t xi = vreinterpretq_u64_f64(x);
    uint64x2_t off = vdupq_n_u64(0x3fe6900000000000ull);
    uint64x2_t tmp = vsubq_u64(xi, off);
    int64x2_t e = vshrq_n_s64(vreinterpretq_s64_u64(tmp), 52);
    float64x2_t m = vreinterpretq_f64_u64(
        vaddq_u64(vandq_u64(tmp, vdupq_n_u64(0x000fffffffffffffull)), off));
    uint64_t j0 = (vgetq_lane_u64(tmp, 0) >> 45) & 127u;
    uint64_t j1 = (vgetq_lane_u64(tmp, 1) >> 45) & 127u;

    float64x2_t inv_c = (float64x2_t){k_log64_invc[j0], k_log64_invc[j1]};
    float64x2_t l_hi = (float64x2_t){k_log64_hi[j0], k_log64_hi[j1]};
    float64x2_t l_lo = (float64x2_t){k_log64_lo[j0], k_log64_lo[j1]};

    float64x2_t r = vfmaq_f64(vdupq_n_f64(-1.0), m, inv_c);
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t p23 =
        vfmaq_f64(vdupq_n_f64(-0x1.0000000000000p-1),
                  vdupq_n_f64(0x1.5555555555555p-2), r);
    float64x2_t p45 =
        vfmaq_f64(vdupq_n_f64(-0x1.0000000000000p-2),
                  vdupq_n_f64(0x1.999999999999ap-3), r);
    float64x2_t p67 =
        vfmaq_f64(vdupq_n_f64(-0x1.5555555555555p-3),
                  vdupq_n_f64(0x1.2492492492492p-3), r);
    float64x2_t poly = vmulq_f64(
        r2, vfmaq_f64(vfmaq_f64(p23, r2, p45), r4,
                      vfmaq_f64(p67, r2, vdupq_n_f64(-0x1.0000000000000p-3))));

    float64x2_t ed = vcvtq_f64_s64(e);
    float64x2_t e_hi = vmulq_f64(ed, vdupq_n_f64(0x1.62e42fefa3800p-1));
    float64x2_t s, err;
    two_sum_f64(e_hi, l_hi, &s, &err);
    float64x2_t lo =
        vaddq_f64(vfmaq_f64(l_lo, ed, vdupq_n_f64(0x1.ef35793c76730p-45)), err);
    float64x2_t s2, err2;
    two_sum_f64(s, r, &s2, &err2);
    return vaddq_f64(s2, vaddq_f64(err2, vaddq_f64(lo, poly)));
}

static inline void neon_log2_dd_f64_v(float64x2_t x, float64x2_t *out_hi,
                                      float64x2_t *out_lo)
{
    uint64x2_t xi = vreinterpretq_u64_f64(x);
    uint64x2_t off = vdupq_n_u64(0x3fe6900000000000ull);
    uint64x2_t tmp = vsubq_u64(xi, off);
    int64x2_t e = vshrq_n_s64(vreinterpretq_s64_u64(tmp), 52);
    float64x2_t m = vreinterpretq_f64_u64(
        vaddq_u64(vandq_u64(tmp, vdupq_n_u64(0x000fffffffffffffull)), off));
    uint64_t j0 = (vgetq_lane_u64(tmp, 0) >> 45) & 127u;
    uint64_t j1 = (vgetq_lane_u64(tmp, 1) >> 45) & 127u;

    float64x2_t inv_c = (float64x2_t){k_log64_invc[j0], k_log64_invc[j1]};
    float64x2_t l_hi = (float64x2_t){k_log2_64_hi[j0], k_log2_64_hi[j1]};
    float64x2_t l_lo = (float64x2_t){k_log2_64_lo[j0], k_log2_64_lo[j1]};

    float64x2_t r = vfmaq_f64(vdupq_n_f64(-1.0), m, inv_c);
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t p23 =
        vfmaq_f64(vdupq_n_f64(-0x1.0000000000000p-1),
                  vdupq_n_f64(0x1.5555555555555p-2), r);
    float64x2_t p45 =
        vfmaq_f64(vdupq_n_f64(-0x1.0000000000000p-2),
                  vdupq_n_f64(0x1.999999999999ap-3), r);
    float64x2_t p67 =
        vfmaq_f64(vdupq_n_f64(-0x1.5555555555555p-3),
                  vdupq_n_f64(0x1.2492492492492p-3), r);
    float64x2_t poly = vmulq_f64(
        r2, vfmaq_f64(vfmaq_f64(p23, r2, p45), r4,
                      vfmaq_f64(p67, r2, vdupq_n_f64(-0x1.0000000000000p-3))));

    const float64x2_t iln2_hi = vdupq_n_f64(0x1.71547652b82fep+0);
    const float64x2_t iln2_lo = vdupq_n_f64(0x1.777d0ffda0d24p-56);
    float64x2_t r_hi = vmulq_f64(r, iln2_hi);
    float64x2_t r_err = vfmaq_f64(vnegq_f64(r_hi), r, iln2_hi);
    float64x2_t r_lo = vfmaq_f64(vfmaq_f64(r_err, r, iln2_lo), poly, iln2_hi);

    float64x2_t s, err;
    two_sum_f64(vcvtq_f64_s64(e), l_hi, &s, &err);
    float64x2_t s2, err2;
    two_sum_f64(s, r_hi, &s2, &err2);
    float64x2_t lo = vaddq_f64(vaddq_f64(err2, err), vaddq_f64(l_lo, r_lo));
    two_sum_f64(s2, lo, out_hi, out_lo);
}

static inline void neon_sincos_f64_v(float64x2_t x, float64x2_t *sout,
                                     float64x2_t *cout)
{
    uint64x2_t sign_x =
        vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(0x8000000000000000ull));
    float64x2_t a = vabsq_f64(x);

    const float64x2_t inv_pio2 = vdupq_n_f64(0x1.45f306dc9c883p-1);
    const float64x2_t pio2_1 = vdupq_n_f64(0x1.921fb54400000p+0);
    const float64x2_t pio2_2 = vdupq_n_f64(0x1.0b4611a600000p-34);
    const float64x2_t pio2_3 = vdupq_n_f64(0x1.3198a2e037073p-69);

    float64x2_t qd = vrndnq_f64(vmulq_f64(a, inv_pio2));
    uint64x2_t q = vreinterpretq_u64_s64(vcvtq_s64_f64(qd));

    float64x2_t r1 = vfmsq_f64(a, qd, pio2_1);
    float64x2_t qp2 = vmulq_f64(qd, pio2_2);
    float64x2_t r2_hi, r2_lo;
    two_sum_f64(r1, vnegq_f64(qp2), &r2_hi, &r2_lo);
    float64x2_t r, r_lo;
    two_sum_f64(r2_hi, vfmsq_f64(r2_lo, qd, pio2_3), &r, &r_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r2_err = vfmaq_f64(vnegq_f64(r2), r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t sp0 = vfmaq_f64(vdupq_n_f64(-0x1.5555555555555p-3),
                                vdupq_n_f64(0x1.1111111111110p-7), r2);
    float64x2_t sp1 = vfmaq_f64(vdupq_n_f64(-0x1.a01a01a019938p-13),
                                vdupq_n_f64(0x1.71de3a546095bp-19), r2);
    float64x2_t sp2 = vfmaq_f64(vdupq_n_f64(-0x1.ae645412c560cp-26),
                                vdupq_n_f64(0x1.61217f0b800d5p-33), r2);
    float64x2_t sp = vfmaq_f64(
        vfmaq_f64(sp0, r4, sp1), r8,
        vfmaq_f64(sp2, r4, vdupq_n_f64(-0x1.ab17d404de5b3p-41)));
    // sin(r + r_lo) = r + (r_lo*(1 - 0.5*r^2) + r^3*sp)
    float64x2_t s_corr =
        vfmaq_f64(vmulq_f64(r_lo, vfmsq_f64(vdupq_n_f64(1.0),
                                            vdupq_n_f64(0.5), r2)),
                  vmulq_f64(r, r2), sp);
    float64x2_t sr = vaddq_f64(r, s_corr);

    float64x2_t cp0 = vfmaq_f64(vdupq_n_f64(0x1.5555555555555p-5),
                                vdupq_n_f64(-0x1.6c16c16c16967p-10), r2);
    float64x2_t cp1 = vfmaq_f64(vdupq_n_f64(0x1.a01a019f4eb01p-16),
                                vdupq_n_f64(-0x1.27e4fa17da09ep-22), r2);
    float64x2_t cp2 = vfmaq_f64(vdupq_n_f64(0x1.1eeb68e93b64cp-29),
                                vdupq_n_f64(-0x1.907da367a37cbp-37), r2);
    float64x2_t cp = vfmaq_f64(vfmaq_f64(cp0, r4, cp1), r8, cp2);
    float64x2_t half_r2 = vmulq_f64(vdupq_n_f64(0.5), r2);
    float64x2_t c_hi = vsubq_f64(vdupq_n_f64(1.0), half_r2);
    float64x2_t c_lo =
        vsubq_f64(vsubq_f64(vdupq_n_f64(1.0), c_hi), half_r2);
    float64x2_t c_corr = vfmaq_f64(
        vfmsq_f64(vfmsq_f64(c_lo, vdupq_n_f64(0.5), r2_err), r, r_lo), r4, cp);
    float64x2_t cr = vaddq_f64(c_hi, c_corr);

    uint64x2_t swap = vtstq_u64(q, vdupq_n_u64(1ull));
    uint64x2_t s_neg =
        veorq_u64(sign_x, vshlq_n_u64(vandq_u64(q, vdupq_n_u64(2ull)), 62));
    uint64x2_t c_neg = vshlq_n_u64(
        vandq_u64(vaddq_u64(q, vdupq_n_u64(1ull)), vdupq_n_u64(2ull)), 62);

    float64x2_t s = vbslq_f64(swap, cr, sr);
    float64x2_t c = vbslq_f64(swap, sr, cr);
    *sout = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(s), s_neg));
    *cout = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(c), c_neg));
}

static inline float64x2_t neon_tanh_f64_v(float64x2_t x)
{
    uint64x2_t sign_x =
        vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(0x8000000000000000ull));
    float64x2_t a = vabsq_f64(x);
    uint64x2_t is_small = vcltq_f64(a, vdupq_n_f64(0.55));
    uint64x2_t is_sat = vcgeq_f64(a, vdupq_n_f64(19.1));

    // Small polynomial on [0, 0.55]
    float64x2_t u = vmulq_f64(a, a);
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t u4 = vmulq_f64(u2, u2);
    float64x2_t u8 = vmulq_f64(u4, u4);
    float64x2_t q0 = vfmaq_f64(vdupq_n_f64(-0x1.5555555555555p-2),
                               vdupq_n_f64(0x1.111111111110ap-3), u);
    float64x2_t q1 = vfmaq_f64(vdupq_n_f64(-0x1.ba1ba1ba1a7e6p-5),
                               vdupq_n_f64(0x1.664f4882332e4p-6), u);
    float64x2_t q2 = vfmaq_f64(vdupq_n_f64(-0x1.226e353aaddfap-7),
                               vdupq_n_f64(0x1.d6d3c63b86d82p-9), u);
    float64x2_t q3 = vfmaq_f64(vdupq_n_f64(-0x1.7da262250ecd0p-10),
                               vdupq_n_f64(0x1.3547f791577d7p-11), u);
    float64x2_t q4 = vfmaq_f64(vdupq_n_f64(-0x1.f4208d2fcbf49p-13),
                               vdupq_n_f64(0x1.8ca4f2a1f9550p-14), u);
    float64x2_t q5 = vfmaq_f64(vdupq_n_f64(-0x1.1b0f058c4fd40p-15),
                               vdupq_n_f64(0x1.08abaef8a597bp-17), u);
    float64x2_t pt = vfmaq_f64(vfmaq_f64(vfmaq_f64(q0, u2, q1), u4,
                                         vfmaq_f64(q2, u2, q3)),
                               u8, vfmaq_f64(q4, u2, q5));
    float64x2_t p_small = vfmaq_f64(a, vmulq_f64(a, u), pt);

    // Medium ratio: 1 - 2 / (exp(2a) + 1) avoids numerator cancellation near 1
    float64x2_t ac = vminq_f64(a, vdupq_n_f64(19.1));
    float64x2_t e2 = neon_exp_f64_v(vaddq_f64(ac, ac));
    float64x2_t p_med = vsubq_f64(
        vdupq_n_f64(1.0),
        vdivq_f64(vdupq_n_f64(2.0), vaddq_f64(e2, vdupq_n_f64(1.0))));

    float64x2_t res = vbslq_f64(is_small, p_small, p_med);
    res = vbslq_f64(is_sat, vdupq_n_f64(1.0), res);
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(res), sign_x));
}

static inline float64x2_t poly13_f64(float64x2_t t, const double c[14])
{
    float64x2_t t2 = vmulq_f64(t, t);
    float64x2_t t4 = vmulq_f64(t2, t2);
    float64x2_t t8 = vmulq_f64(t4, t4);
    float64x2_t p0 = vfmaq_f64(vdupq_n_f64(c[0]), vdupq_n_f64(c[1]), t);
    float64x2_t p1 = vfmaq_f64(vdupq_n_f64(c[2]), vdupq_n_f64(c[3]), t);
    float64x2_t p2 = vfmaq_f64(vdupq_n_f64(c[4]), vdupq_n_f64(c[5]), t);
    float64x2_t p3 = vfmaq_f64(vdupq_n_f64(c[6]), vdupq_n_f64(c[7]), t);
    float64x2_t p4 = vfmaq_f64(vdupq_n_f64(c[8]), vdupq_n_f64(c[9]), t);
    float64x2_t p5 = vfmaq_f64(vdupq_n_f64(c[10]), vdupq_n_f64(c[11]), t);
    float64x2_t p6 = vfmaq_f64(vdupq_n_f64(c[12]), vdupq_n_f64(c[13]), t);
    float64x2_t lo = vfmaq_f64(vfmaq_f64(p0, t2, p1), t4, vfmaq_f64(p2, t2, p3));
    float64x2_t hi = vfmaq_f64(vfmaq_f64(p4, t2, p5), t4, p6);
    return vfmaq_f64(lo, t8, hi);
}

static inline float64x2_t neon_erf_f64_v(float64x2_t x)
{
    static const double k_m1[14] = {
        -0x1.e9e61914f0bafp-1, -0x1.2ce2be62065d3p-1, 0x1.183216f5a3b68p-3,
        -0x1.1faddac4122f1p-5, 0x1.13c271363ace8p-7, -0x1.c29a451d2917ap-10,
        0x1.064f0540ab8c5p-12, -0x1.44f569eaf4cd4p-19, -0x1.ed4dfef6879b6p-17,
        0x1.a8ac728121629p-18, -0x1.bb4a4b0a968cfp-20, 0x1.04ceb0a4e6cacp-22,
        0x1.b54bd541ff9e9p-26, -0x1.00a66f627ae73p-25,
    };
    static const double k_m2[14] = {
        -0x1.4fbaf8daf0353p+0, -0x1.c08949d7a9e27p-2, 0x1.5309f0250d811p-4,
        -0x1.2cfb0a3111adcp-6, 0x1.0a2f76ec3d145p-8, -0x1.b8dd347910c86p-11,
        0x1.43761ae60b68ap-13, -0x1.79762b2e5938cp-16, 0x1.a85ef03745234p-20,
        0x1.ff5ed83594a48p-22, -0x1.205b84e2e6a1ap-22, 0x1.6058255c4bdacp-24,
        -0x1.3cc23167491dcp-26, 0x1.81b97a0c4baf3p-29,
    };
    static const double k_m3[15] = {
        0x1.07a1f784aeaefp-24, 0x1.20dd06f4e35a7p-1, 0x1.50eff26e3f08fp-14,
        -0x1.2215a2cbf359ep-2, 0x1.84badac9f3decp-7, 0x1.5c42c09dc277ap-2,
        0x1.a5891ea635eb0p-2, -0x1.397eede3d0ebap+1, 0x1.5b85b317c2187p+1,
        0x1.cd8d851d26271p+1, -0x1.03ad2a20d32c4p+4, 0x1.9e971553a3ae6p+4,
        -0x1.76b94a5f0eb41p+4, 0x1.7ddee0910204bp+3, -0x1.58aa010096d66p+1,
    };

    uint64x2_t sign_x =
        vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(0x8000000000000000ull));
    float64x2_t a = vabsq_f64(x);
    uint64x2_t m_s = vcleq_f64(a, vdupq_n_f64(0.85));
    uint64x2_t m_sat = vcgeq_f64(a, vdupq_n_f64(6.0));

    float64x2_t res = vdupq_n_f64(1.0);
    if (!all_u64_true(m_sat)) {
        // Check if any element needs small poly [0, 0.85]: erf(a) = a + a * (c0_m1 + u * P(u))
        if (vmaxvq_u32(vreinterpretq_u32_u64(m_s)) != 0u) {
            float64x2_t u = vmulq_f64(a, a);
            float64x2_t u2 = vmulq_f64(u, u);
            float64x2_t u4 = vmulq_f64(u2, u2);
            float64x2_t u8 = vmulq_f64(u4, u4);
            float64x2_t p0 = vfmaq_f64(vdupq_n_f64(-0x1.812746b0379e5p-2),
                                       vdupq_n_f64(0x1.ce2f21a042a8fp-4), u);
            float64x2_t p1 = vfmaq_f64(vdupq_n_f64(-0x1.b82ce3128041ap-6),
                                       vdupq_n_f64(0x1.565bcd0caa4a9p-8), u);
            float64x2_t p2 = vfmaq_f64(vdupq_n_f64(-0x1.c02db3927dd67p-11),
                                       vdupq_n_f64(0x1.f9a315e29511fp-14), u);
            float64x2_t p3 = vfmaq_f64(vdupq_n_f64(-0x1.f4d09a6b409dbp-17),
                                       vdupq_n_f64(0x1.b9c7ce934451ep-20), u);
            float64x2_t p4 = vfmaq_f64(vdupq_n_f64(-0x1.5e08f56dabfdep-23),
                                       vdupq_n_f64(0x1.e7683403a8fd9p-27), u);
            float64x2_t pu = vfmaq_f64(
                vfmaq_f64(vfmaq_f64(p0, u2, p1), u4, vfmaq_f64(p2, u2, p3)),
                u8, vfmaq_f64(p4, u2, vdupq_n_f64(-0x1.e541dca3c3d89p-31)));
            float64x2_t corr =
                vfmaq_f64(vdupq_n_f64(0x1.06eba8214db69p-3), u, pu);
            float64x2_t ps = vfmaq_f64(a, a, corr);
            res = vbslq_f64(m_s, ps, res);
            if (all_u64_true(vorrq_u64(m_s, m_sat))) {
                return vreinterpretq_f64_u64(
                    veorq_u64(vreinterpretq_u64_f64(res), sign_x));
            }
        }
        // Remaining active elements lie in (0.85, 6.0)
        float64x2_t ac = vminq_f64(vmaxq_f64(a, vdupq_n_f64(0.85)),
                                   vdupq_n_f64(6.0));
        float64x2_t a2_hi = vmulq_f64(ac, ac);
        float64x2_t a2_lo = vfmaq_f64(vnegq_f64(a2_hi), ac, ac);

        uint64x2_t m_mid = vandq_u64(vcleq_f64(a, vdupq_n_f64(2.25)),
                                     vcgtq_f64(a, vdupq_n_f64(0.85)));
        uint64x2_t m_m1 = vcleq_f64(a, vdupq_n_f64(1.50));
        if (vmaxvq_u32(vreinterpretq_u32_u64(m_mid)) != 0u) {
            float64x2_t pm1 =
                poly13_f64(vsubq_f64(ac, vdupq_n_f64(1.175)), k_m1);
            float64x2_t pm2 =
                poly13_f64(vsubq_f64(ac, vdupq_n_f64(1.875)), k_m2);
            float64x2_t pm = vbslq_f64(m_m1, pm1, pm2);
            float64x2_t arg_hi, arg_lo;
            two_sum_f64(vnegq_f64(a2_hi), pm, &arg_hi, &arg_lo);
            arg_lo = vsubq_f64(arg_lo, a2_lo);
            float64x2_t em =
                vsubq_f64(vdupq_n_f64(1.0), neon_exp_dd_f64_v(arg_hi, arg_lo));
            res = vbslq_f64(m_mid, em, res);
        }
        uint64x2_t m_hi =
            vandq_u64(vcgtq_f64(a, vdupq_n_f64(2.25)), vcltq_f64(a, vdupq_n_f64(6.0)));
        if (vmaxvq_u32(vreinterpretq_u32_u64(m_hi)) != 0u) {
            float64x2_t inv_a = vdivq_f64(vdupq_n_f64(1.0), ac);
            float64x2_t p = vdupq_n_f64(k_m3[14]);
            for (int k = 13; k >= 0; k--) {
                p = vfmaq_f64(vdupq_n_f64(k_m3[k]), inv_a, p);
            }
            float64x2_t ex =
                neon_exp_dd_f64_v(vnegq_f64(a2_hi), vnegq_f64(a2_lo));
            float64x2_t eh = vfmsq_f64(vdupq_n_f64(1.0), ex, p);
            res = vbslq_f64(m_hi, eh, res);
        }
    }
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(res), sign_x));
}

static inline float64x2_t neon_cbrt_f64_v(float64x2_t x)
{
    uint64x2_t xi = vreinterpretq_u64_f64(x);
    uint64x2_t sign_x = vandq_u64(xi, vdupq_n_u64(0x8000000000000000ull));
    uint64x2_t ax = vandq_u64(xi, vdupq_n_u64(0x7fffffffffffffffull));

    int64_t e0 = (int64_t)(vgetq_lane_u64(ax, 0) >> 52);
    int64_t e1 = (int64_t)(vgetq_lane_u64(ax, 1) >> 52);
    int64_t q0 = (e0 * 0x55555556ll) >> 32;
    int64_t q1 = (e1 * 0x55555556ll) >> 32;
    int64_t rem0 = e0 - 3 * q0;
    int64_t rem1 = e1 - 3 * q1;
    q0 -= 341;
    q1 -= 341;

    float64x2_t m = vreinterpretq_f64_u64(
        vorrq_u64(vandq_u64(ax, vdupq_n_u64(0x000fffffffffffffull)),
                  vdupq_n_u64(0x3ff0000000000000ull)));

    // Degree-5 minimax initial approximation on [1, 2) (< 1.8e-6 rel error)
    float64x2_t m2 = vmulq_f64(m, m);
    float64x2_t m4 = vmulq_f64(m2, m2);
    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(0x1.e68ceb1fc3429p-2),
                                vdupq_n_f64(0x1.a9da3cc66f245p-1), m);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(-0x1.d758498b983bcp-2),
                                vdupq_n_f64(0x1.92bfc00e33107p-3), m);
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(-0x1.8bd2dce403127p-5),
                                vdupq_n_f64(0x1.4c7608a04eba1p-8), m);
    float64x2_t y0 = vfmaq_f64(vfmaq_f64(p01, m2, p23), m4, p45);

    // One exact Halley iteration + single-rounded cbrt2 product (<= 1 ULP)
    float64x2_t y2 = vmulq_f64(y0, y0);
    float64x2_t y2_err = vfmaq_f64(vnegq_f64(y2), y0, y0);
    float64x2_t y3_hi = vmulq_f64(y2, y0);
    float64x2_t y3_diff =
        vfmaq_f64(vfmaq_f64(vnegq_f64(m), y2, y0), y2_err, y0);
    float64x2_t denom = vfmaq_f64(m, vdupq_n_f64(2.0), y3_hi);
    float64x2_t delta = vnegq_f64(vmulq_f64(y0, vdivq_f64(y3_diff, denom)));

    float64x2_t c_hi = (float64x2_t){k_cbrt2_hi64[rem0], k_cbrt2_hi64[rem1]};
    float64x2_t c_lo = (float64x2_t){k_cbrt2_lo64[rem0], k_cbrt2_lo64[rem1]};
    float64x2_t p_hi = vmulq_f64(y0, c_hi);
    float64x2_t p_err = vfmaq_f64(vnegq_f64(p_hi), y0, c_hi);
    float64x2_t y = vaddq_f64(
        p_hi, vfmaq_f64(vfmaq_f64(p_err, y0, c_lo), delta, c_hi));

    int64x2_t qv = (int64x2_t){q0 + 1023, q1 + 1023};
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(qv, 52));
    float64x2_t res = vmulq_f64(y, scale);
    return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(res), sign_x));
}

// ---------------------------------------------------------------------------
// FP32 NEON fast-path vector kernels (<= 1 ULP; <= 2 ULP for erf/pow)
// ---------------------------------------------------------------------------

static inline float32x4_t neon_exp_f32_v(float32x4_t x)
{
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t xf =
        vminq_f32(vmaxq_f32(x, vdupq_n_f32(-104.0f)), vdupq_n_f32(89.0f));
    float32x4_t k = vrndnq_f32(vmulq_f32(xf, inv_ln2));
    float32x4_t r = vfmsq_f32(xf, k, ln2_hi);
    r = vfmsq_f32(r, k, ln2_lo);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p23 =
        vfmaq_f32(vdupq_n_f32(0x1.000000p-1f), vdupq_n_f32(0x1.5554dep-3f), r);
    float32x4_t p45 =
        vfmaq_f32(vdupq_n_f32(0x1.5554b8p-5f), vdupq_n_f32(0x1.120b66p-7f), r);
    float32x4_t poly = vfmaq_f32(
        r, r2,
        vfmaq_f32(p23, r2,
                  vfmaq_f32(p45, r2, vdupq_n_f32(0x1.6d7580p-10f))));

    int32x4_t ki = vcvtq_s32_f32(k);
    int32x4_t k1 = vshrq_n_s32(ki, 1);
    int32x4_t k2 = vsubq_s32(ki, k1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vfmaq_f32(s1, poly, s1), s2);

    res = vbslq_f32(vcgeq_f32(x, vdupq_n_f32(88.72283935546875f)),
                    vdupq_n_f32(INFINITY), res);
    res = vbslq_f32(vcleq_f32(x, vdupq_n_f32(-103.97208404541016f)),
                    vdupq_n_f32(0.0f), res);
    res = vbslq_f32(vceqq_f32(x, x), res, x);
    return res;
}

static inline float32x4_t neon_exp2_f32_v(float32x4_t x)
{
    float32x4_t xf =
        vminq_f32(vmaxq_f32(x, vdupq_n_f32(-150.0f)), vdupq_n_f32(128.0f));
    float32x4_t k = vrndnq_f32(xf);
    float32x4_t r = vsubq_f32(xf, k);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p12 =
        vfmaq_f32(vdupq_n_f32(0x1.62e430p-1f), vdupq_n_f32(0x1.ebfbe0p-3f), r);
    float32x4_t p34 =
        vfmaq_f32(vdupq_n_f32(0x1.c6af6cp-5f), vdupq_n_f32(0x1.3b29e4p-7f), r);
    float32x4_t p56 = vfmaq_f32(vdupq_n_f32(0x1.5f0896p-10f),
                                vdupq_n_f32(0x1.446d08p-13f), r);
    float32x4_t poly =
        vmulq_f32(r, vfmaq_f32(p12, r2, vfmaq_f32(p34, r2, p56)));

    int32x4_t ki = vcvtq_s32_f32(k);
    int32x4_t k1 = vshrq_n_s32(ki, 1);
    int32x4_t k2 = vsubq_s32(ki, k1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vfmaq_f32(s1, poly, s1), s2);

    res = vbslq_f32(vcgeq_f32(x, vdupq_n_f32(128.0f)), vdupq_n_f32(INFINITY),
                    res);
    res = vbslq_f32(vcleq_f32(x, vdupq_n_f32(-150.0f)), vdupq_n_f32(0.0f), res);
    res = vbslq_f32(vceqq_f32(x, x), res, x);
    return res;
}

static inline float32x4_t neon_log_f32_v(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t tmp = vsubq_u32(xi, vdupq_n_u32(0x3f3504f3u));
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f3504f3u)));

    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);

    float32x4_t p0 = vfmaq_f32(vdupq_n_f32(-0x1.fffffep-2f),
                               vdupq_n_f32(0x1.555548p-2f), r);
    float32x4_t p1 = vfmaq_f32(vdupq_n_f32(-0x1.0001f8p-2f),
                               vdupq_n_f32(0x1.99a7b6p-3f), r);
    float32x4_t p2 = vfmaq_f32(vdupq_n_f32(-0x1.548f8cp-3f),
                               vdupq_n_f32(0x1.22463ep-3f), r);
    float32x4_t p3 = vfmaq_f32(vdupq_n_f32(-0x1.0bb94cp-3f),
                               vdupq_n_f32(0x1.088b42p-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.4a4e3cp-4f)));

    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo = vfmaq_f32(poly, ef, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t s, err;
    two_sum_f32(vmulq_f32(ef, vdupq_n_f32(0.693145751953125f)), r, &s, &err);
    return vaddq_f32(s, vaddq_f32(err, lo));
}

static inline float32x4_t neon_log2_f32_v(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t tmp = vsubq_u32(xi, vdupq_n_u32(0x3f3504f3u));
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f3504f3u)));

    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);

    float32x4_t p0 = vfmaq_f32(vdupq_n_f32(-0x1.715476p-1f),
                               vdupq_n_f32(0x1.ec709ap-2f), r);
    float32x4_t p1 = vfmaq_f32(vdupq_n_f32(-0x1.71576ap-2f),
                               vdupq_n_f32(0x1.277b70p-2f), r);
    float32x4_t p2 = vfmaq_f32(vdupq_n_f32(-0x1.eb41e6p-3f),
                               vdupq_n_f32(0x1.a3b3c8p-3f), r);
    float32x4_t p3 = vfmaq_f32(vdupq_n_f32(-0x1.83df38p-3f),
                               vdupq_n_f32(0x1.77e8bcp-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.c574f6p-4f)));

    const float32x4_t iln2_hi = vdupq_n_f32(0x1.715476p+0f);
    const float32x4_t iln2_lo = vdupq_n_f32(0x1.4ae0c0p-26f);
    float32x4_t r_hi = vmulq_f32(r, iln2_hi);
    float32x4_t r_err = vfmaq_f32(vnegq_f32(r_hi), r, iln2_hi);
    float32x4_t r_lo = vaddq_f32(vfmaq_f32(r_err, r, iln2_lo), poly);

    float32x4_t s, err;
    two_sum_f32(vcvtq_f32_s32(e), r_hi, &s, &err);
    return vaddq_f32(s, vaddq_f32(err, r_lo));
}

static inline void neon_sincos_f32_v(float32x4_t x, float32x4_t *sout,
                                     float32x4_t *cout)
{
    uint32x4_t sign_x =
        vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    float32x4_t a = vabsq_f32(x);

    float32x4_t qd = vrndnq_f32(vmulq_f32(a, vdupq_n_f32(0x1.45f306p-1f)));
    uint32x4_t q = vreinterpretq_u32_s32(vcvtq_s32_f32(qd));

    float32x4_t r1 = vfmsq_f32(a, qd, vdupq_n_f32(0x1.920000p+0f));
    float32x4_t r2 = vfmsq_f32(r1, qd, vdupq_n_f32(0x1.fb4000p-12f));
    float32x4_t qp3 = vmulq_f32(qd, vdupq_n_f32(0x1.444000p-24f));
    float32x4_t r3_hi, r3_lo;
    two_sum_f32(r2, vnegq_f32(qp3), &r3_hi, &r3_lo);
    float32x4_t r, r_lo;
    two_sum_f32(r3_hi, vfmsq_f32(r3_lo, qd, vdupq_n_f32(0x1.68c234p-39f)), &r,
                &r_lo);

    float32x4_t rr2 = vmulq_f32(r, r);
    float32x4_t rr2_err = vfmaq_f32(vnegq_f32(rr2), r, r);
    float32x4_t r4 = vmulq_f32(rr2, rr2);

    float32x4_t sp = vfmaq_f32(
        vfmaq_f32(vdupq_n_f32(-0x1.555556p-3f), vdupq_n_f32(0x1.11110ep-7f),
                  rr2),
        r4,
        vfmaq_f32(vdupq_n_f32(-0x1.a013a8p-13f), vdupq_n_f32(0x1.6dbe4cp-19f),
                  rr2));
    float32x4_t s_corr =
        vfmaq_f32(vmulq_f32(r_lo, vfmsq_f32(vdupq_n_f32(1.0f),
                                            vdupq_n_f32(0.5f), rr2)),
                  vmulq_f32(r, rr2), sp);
    float32x4_t sr = vaddq_f32(r, s_corr);

    float32x4_t cp = vfmaq_f32(
        vfmaq_f32(vdupq_n_f32(0x1.555556p-5f), vdupq_n_f32(-0x1.6c16c0p-10f),
                  rr2),
        r4,
        vfmaq_f32(vdupq_n_f32(0x1.a015c6p-16f), vdupq_n_f32(-0x1.252474p-22f),
                  rr2));
    float32x4_t half_r2 = vmulq_f32(vdupq_n_f32(0.5f), rr2);
    float32x4_t c_hi = vsubq_f32(vdupq_n_f32(1.0f), half_r2);
    float32x4_t c_lo =
        vsubq_f32(vsubq_f32(vdupq_n_f32(1.0f), c_hi), half_r2);
    float32x4_t c_corr = vfmaq_f32(
        vfmsq_f32(vfmsq_f32(c_lo, vdupq_n_f32(0.5f), rr2_err), r, r_lo), r4,
        cp);
    float32x4_t cr = vaddq_f32(c_hi, c_corr);

    uint32x4_t swap = vtstq_u32(q, vdupq_n_u32(1u));
    uint32x4_t s_neg =
        veorq_u32(sign_x, vshlq_n_u32(vandq_u32(q, vdupq_n_u32(2u)), 30));
    uint32x4_t c_neg = vshlq_n_u32(
        vandq_u32(vaddq_u32(q, vdupq_n_u32(1u)), vdupq_n_u32(2u)), 30);

    float32x4_t s = vbslq_f32(swap, cr, sr);
    float32x4_t c = vbslq_f32(swap, sr, cr);
    *sout = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s), s_neg));
    *cout = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c), c_neg));
}

static inline float32x4_t neon_tanh_f32_v(float32x4_t x)
{
    uint32x4_t sign_x =
        vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    float32x4_t a = vabsq_f32(x);
    uint32x4_t is_small = vcltq_f32(a, vdupq_n_f32(0.70f));
    uint32x4_t is_sat = vcgeq_f32(a, vdupq_n_f32(9.02f));

    float32x4_t u = vmulq_f32(a, a);
    float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t u4 = vmulq_f32(u2, u2);
    float32x4_t q0 = vfmaq_f32(vdupq_n_f32(-0x1.555554p-2f),
                               vdupq_n_f32(0x1.1110a8p-3f), u);
    float32x4_t q1 = vfmaq_f32(vdupq_n_f32(-0x1.b9f32ap-5f),
                               vdupq_n_f32(0x1.636ebcp-6f), u);
    float32x4_t q2 = vfmaq_f32(vdupq_n_f32(-0x1.0a3456p-7f),
                               vdupq_n_f32(0x1.0f3368p-9f), u);
    float32x4_t p_small =
        vfmaq_f32(a, vmulq_f32(a, u), vfmaq_f32(vfmaq_f32(q0, u2, q1), u4, q2));

    float32x4_t ac = vminq_f32(a, vdupq_n_f32(9.02f));
    float32x4_t e2 = neon_exp_f32_v(vaddq_f32(ac, ac));
    float32x4_t p_med = vsubq_f32(
        vdupq_n_f32(1.0f),
        vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(e2, vdupq_n_f32(1.0f))));

    float32x4_t res = vbslq_f32(is_small, p_small, p_med);
    res = vbslq_f32(is_sat, vdupq_n_f32(1.0f), res);
    res = vbslq_f32(vceqq_f32(x, x),
                    vreinterpretq_f32_u32(
                        veorq_u32(vreinterpretq_u32_f32(res), sign_x)),
                    x);
    return res;
}

static inline float32x4_t neon_erf_f32_v(float32x4_t x)
{
    uint32x4_t sign_x =
        vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    float32x4_t a = vabsq_f32(x);
    uint32x4_t is_small = vcleq_f32(a, vdupq_n_f32(0.92f));
    uint32x4_t is_sat = vcgeq_f32(a, vdupq_n_f32(4.0f));

    // Small [0, 0.92]: a + a * (c0_m1 + u * P5(u))
    float32x4_t u = vmulq_f32(a, a);
    float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t u4 = vmulq_f32(u2, u2);
    float32x4_t p01 = vfmaq_f32(vdupq_n_f32(-0x1.812744p-2f),
                                vdupq_n_f32(0x1.ce2e24p-4f), u);
    float32x4_t p23 = vfmaq_f32(vdupq_n_f32(-0x1.b810e8p-6f),
                                vdupq_n_f32(0x1.54df1cp-8f), u);
    float32x4_t p45 = vfmaq_f32(vdupq_n_f32(-0x1.ab1074p-11f),
                                vdupq_n_f32(0x1.5f958ep-14f), u);
    float32x4_t pu = vfmaq_f32(vfmaq_f32(p01, u2, p23), u4, p45);
    float32x4_t corr = vfmaq_f32(vdupq_n_f32(0x1.06eba8p-3f), u, pu);
    float32x4_t ps = vfmaq_f32(a, a, corr);

    // Large (0.92, 4.0): 1 - exp(-a^2 + P8(a - 2))
    float32x4_t ac = vminq_f32(a, vdupq_n_f32(4.0f));
    float32x4_t t = vsubq_f32(ac, vdupq_n_f32(2.0f));
    float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t t4 = vmulq_f32(t2, t2);
    float32x4_t q01 = vfmaq_f32(vdupq_n_f32(-0x1.5d6ccap+0f),
                                vdupq_n_f32(-0x1.ac325cp-2f), t);
    float32x4_t q23 = vfmaq_f32(vdupq_n_f32(0x1.385108p-4f),
                                vdupq_n_f32(-0x1.0dc22ap-6f), t);
    float32x4_t q45 = vfmaq_f32(vdupq_n_f32(0x1.d40a0ap-9f),
                                vdupq_n_f32(-0x1.80730cp-11f), t);
    float32x4_t q67 = vfmaq_f32(vdupq_n_f32(0x1.1bd014p-13f),
                                vdupq_n_f32(-0x1.4d8b60p-16f), t);
    float32x4_t ql = vfmaq_f32(
        vfmaq_f32(q01, t2, q23), t4,
        vfmaq_f32(vfmaq_f32(q45, t2, q67), t4, vdupq_n_f32(0x1.b93140p-20f)));
    float32x4_t a2_hi = vmulq_f32(ac, ac);
    float32x4_t a2_lo = vfmaq_f32(vnegq_f32(a2_hi), ac, ac);
    float32x4_t ex = neon_exp_f32_v(vsubq_f32(ql, a2_hi));
    // 1 - exp(ql - a2_hi) * (1 - a2_lo) = 1 - ex + ex * a2_lo
    float32x4_t pl =
        vfmaq_f32(vsubq_f32(vdupq_n_f32(1.0f), ex), ex, a2_lo);

    float32x4_t res = vbslq_f32(is_small, ps, pl);
    res = vbslq_f32(is_sat, vdupq_n_f32(1.0f), res);
    res = vbslq_f32(vceqq_f32(x, x),
                    vreinterpretq_f32_u32(
                        veorq_u32(vreinterpretq_u32_f32(res), sign_x)),
                    x);
    return res;
}

static inline float32x4_t neon_cbrt_f32_v(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t sign_x = vandq_u32(xi, vdupq_n_u32(0x80000000u));
    uint32x4_t ax = vandq_u32(xi, vdupq_n_u32(0x7fffffffu));

    uint32_t ax_arr[4];
    vst1q_u32(ax_arr, ax);
    int32_t q_arr[4];
    float chi_arr[4], clo_arr[4];
    for (int k = 0; k < 4; k++) {
        int32_t e_off = (int32_t)(ax_arr[k] >> 23) - 1; // e + 126 in [0, 253]
        int32_t q_off = (int32_t)(((int64_t)e_off * 0x55555556ll) >> 32);
        int32_t rem = e_off - 3 * q_off;
        q_arr[k] = (q_off - 42) + 127;
        chi_arr[k] = k_cbrt2_hi32[rem];
        clo_arr[k] = k_cbrt2_lo32[rem];
    }

    float32x4_t m = vreinterpretq_f32_u32(
        vorrq_u32(vandq_u32(ax, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f800000u)));
    float32x4_t m2 = vmulq_f32(m, m);
    float32x4_t p01 = vfmaq_f32(vdupq_n_f32(0x1.0392e8p-1f),
                                vdupq_n_f32(0x1.6fb194p-1f), m);
    float32x4_t p23 = vfmaq_f32(vdupq_n_f32(-0x1.33d2eap-2f),
                                vdupq_n_f32(0x1.60a044p-4f), m);
    float32x4_t y0 = vfmaq_f32(
        p01, m2, vfmaq_f32(p23, m2, vdupq_n_f32(-0x1.5b7692p-7f)));

    float32x4_t y2 = vmulq_f32(y0, y0);
    float32x4_t y2_err = vfmaq_f32(vnegq_f32(y2), y0, y0);
    float32x4_t y3_hi = vmulq_f32(y2, y0);
    float32x4_t y3_diff =
        vfmaq_f32(vfmaq_f32(vnegq_f32(m), y2, y0), y2_err, y0);
    float32x4_t denom = vfmaq_f32(m, vdupq_n_f32(2.0f), y3_hi);
    float32x4_t y1 = vfmsq_f32(y0, y0, vdivq_f32(y3_diff, denom));

    float32x4_t c_hi = vld1q_f32(chi_arr);
    float32x4_t c_lo = vld1q_f32(clo_arr);
    float32x4_t y = vfmaq_f32(vmulq_f32(y1, c_hi), y1, c_lo);

    float32x4_t scale =
        vreinterpretq_f32_s32(vshlq_n_s32(vld1q_s32(q_arr), 23));
    float32x4_t res = vmulq_f32(y, scale);
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(res), sign_x));
}

static inline float32x2_t neon_pow_f32_pair_f64(float64x2_t xd, float64x2_t yd,
                                                uint64x2_t *p_ok_out)
{
    // Pure-NEON zero-LUT 38-bit FP64 log2 + exp2 -> <= 1 ULP in FP32
    uint64x2_t xi = vreinterpretq_u64_f64(xd);
    uint64x2_t off = vdupq_n_u64(0x3fe6a09e667f3bcdull);
    uint64x2_t tmp = vsubq_u64(xi, off);
    int64x2_t e = vshrq_n_s64(vreinterpretq_s64_u64(tmp), 52);
    float64x2_t m = vreinterpretq_f64_u64(
        vaddq_u64(vandq_u64(tmp, vdupq_n_u64(0x000fffffffffffffull)), off));

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t u = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t u4 = vmulq_f64(u2, u2);
    float64x2_t l0 = vfmaq_f64(vdupq_n_f64(0x1.71547652b82fep+1),
                               vdupq_n_f64(0x1.ec709dc3a03fep-1), u2);
    float64x2_t l1 = vfmaq_f64(vdupq_n_f64(0x1.2776c50ef9bfep-1),
                               vdupq_n_f64(0x1.a61762a7adedap-2), u2);
    float64x2_t l2 = vfmaq_f64(vdupq_n_f64(0x1.484b13d7c02a9p-2),
                               vdupq_n_f64(0x1.0c9a84994022dp-2), u2);
    float64x2_t lp =
        vfmaq_f64(vfmaq_f64(l0, u4, l1), vmulq_f64(u4, u4),
                  vfmaq_f64(l2, u4, vdupq_n_f64(0x1.c68f568d31761p-3)));
    float64x2_t lg2 = vfmaq_f64(vcvtq_f64_s64(e), u, lp);

    float64x2_t pv = vmulq_f64(yd, lg2);
    *p_ok_out = vcaleq_f64(pv, vdupq_n_f64(125.0));
    float64x2_t pc =
        vminq_f64(vmaxq_f64(pv, vdupq_n_f64(-125.0)), vdupq_n_f64(125.0));

    float64x2_t kd = vrndnq_f64(pc);
    int64x2_t ki = vcvtq_s64_f64(kd);
    float64x2_t f = vsubq_f64(pc, kd);
    float64x2_t f2 = vmulq_f64(f, f);
    float64x2_t f4 = vmulq_f64(f2, f2);
    float64x2_t e0 = vfmaq_f64(one, vdupq_n_f64(0x1.62e42fefa39efp-1), f);
    float64x2_t e1 = vfmaq_f64(vdupq_n_f64(0x1.ebfbdff82c58ep-3),
                               vdupq_n_f64(0x1.c6b08d704a0bfp-5), f);
    float64x2_t e2 = vfmaq_f64(vdupq_n_f64(0x1.3b2ab6fba4e77p-7),
                               vdupq_n_f64(0x1.5d87fe78a6730p-10), f);
    float64x2_t e3 = vfmaq_f64(vdupq_n_f64(0x1.430912f86c786p-13),
                               vdupq_n_f64(0x1.ffcbfc588b0c5p-17), f);
    float64x2_t e4 = vfmaq_f64(vdupq_n_f64(0x1.62c0223a5c822p-20),
                               vdupq_n_f64(0x1.b5253d395e7c1p-24), f);
    float64x2_t res = vfmaq_f64(
        vfmaq_f64(vfmaq_f64(e0, f2, e1), f4, vfmaq_f64(e2, f2, e3)),
        vmulq_f64(f4, f4), e4);
    uint64x2_t sc = vreinterpretq_u64_s64(
        vshlq_n_s64(vaddq_s64(ki, vdupq_n_s64(1023)), 52));
    return vcvt_f32_f64(vmulq_f64(res, vreinterpretq_f64_u64(sc)));
}

static inline float32x4_t neon_pow_pos_f32_v(float32x4_t x, float32x4_t y,
                                             uint32x4_t *ok_out)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t x_ok = vcltq_u32(vsubq_u32(xi, vdupq_n_u32(0x00800000u)),
                                vdupq_n_u32(0x7f000000u));
    uint32x4_t y_ok = vcaleq_f32(y, vdupq_n_f32(1.0e12f));
    float32x4_t xs = vbslq_f32(x_ok, x, vdupq_n_f32(1.0f));

    uint64x2_t pok0, pok1;
    float32x2_t r0 = neon_pow_f32_pair_f64(vcvt_f64_f32(vget_low_f32(xs)),
                                           vcvt_f64_f32(vget_low_f32(y)),
                                           &pok0);
    float32x2_t r1 = neon_pow_f32_pair_f64(vcvt_f64_f32(vget_high_f32(xs)),
                                           vcvt_f64_f32(vget_high_f32(y)),
                                           &pok1);
    uint32x4_t p_ok = vcombine_u32(vmovn_u64(pok0), vmovn_u64(pok1));
    *ok_out = vandq_u32(vandq_u32(x_ok, y_ok), p_ok);
    return vcombine_f32(r0, r1);
}

static inline float64x2_t neon_pow_pos_f64_v(float64x2_t x, float64x2_t y,
                                             uint64x2_t *ok_out)
{
    uint64x2_t xi = vreinterpretq_u64_f64(x);
    uint64x2_t x_ok =
        vcltq_u64(vsubq_u64(xi, vdupq_n_u64(0x0010000000000000ull)),
                  vdupq_n_u64(0x7fe0000000000000ull));
    uint64x2_t y_ok = vcaleq_f64(y, vdupq_n_f64(1.0e12));

    // Safe x for log2 table indexing even when x_ok is false
    float64x2_t xs = vbslq_f64(x_ok, x, vdupq_n_f64(1.0));
    float64x2_t l_hi, l_lo;
    neon_log2_dd_f64_v(xs, &l_hi, &l_lo);

    float64x2_t p_hi = vmulq_f64(y, l_hi);
    float64x2_t p_err = vfmaq_f64(vnegq_f64(p_hi), y, l_hi);
    float64x2_t ps, pe;
    two_sum_f64(p_hi, vfmaq_f64(p_err, y, l_lo), &ps, &pe);

    uint64x2_t p_ok = vcaleq_f64(ps, vdupq_n_f64(1020.0));
    *ok_out = vandq_u64(vandq_u64(x_ok, y_ok), p_ok);

    float64x2_t pc =
        vminq_f64(vmaxq_f64(ps, vdupq_n_f64(-1020.0)), vdupq_n_f64(1020.0));
    return neon_exp2_dd_f64_v(pc, pe);
}

// ---------------------------------------------------------------------------
// Scalar exact fallbacks for rare out-of-range / special / tail elements
// ---------------------------------------------------------------------------

static inline float scalar_unary_f32(bm_vmath_op op, float x)
{
    switch (op) {
    case BM_VMATH_EXP: return expf(x);
    case BM_VMATH_EXP2: return exp2f(x);
    case BM_VMATH_LOG: return logf(x);
    case BM_VMATH_LOG2: return log2f(x);
    case BM_VMATH_SIN: return sinf(x);
    case BM_VMATH_COS: return cosf(x);
    case BM_VMATH_TANH: return tanhf(x);
    case BM_VMATH_ERF: return erff(x);
    case BM_VMATH_CBRT: return cbrtf(x);
    default: return NAN;
    }
}

static inline double scalar_unary_f64(bm_vmath_op op, double x)
{
    switch (op) {
    case BM_VMATH_EXP: return exp(x);
    case BM_VMATH_EXP2: return exp2(x);
    case BM_VMATH_LOG: return log(x);
    case BM_VMATH_LOG2: return log2(x);
    case BM_VMATH_SIN: return sin(x);
    case BM_VMATH_COS: return cos(x);
    case BM_VMATH_TANH: return tanh(x);
    case BM_VMATH_ERF:
        return isnan(x) ? x : vgetq_lane_f64(neon_erf_f64_v(vdupq_n_f64(x)), 0);
    case BM_VMATH_CBRT: return cbrt(x);
    default: return NAN;
    }
}

// ---------------------------------------------------------------------------
// 4-way unrolled range loops (FP64)
// ---------------------------------------------------------------------------

static void range_unary_f64(bm_vmath_op op, const double *x, double *y,
                            size_t n)
{
    size_t i = 0u;
    switch (op) {
    case BM_VMATH_EXP: {
        const float64x2_t lim = vdupq_n_f64(708.0);
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 = vcaleq_f64(x0, lim);
            uint64x2_t ok1 = vcaleq_f64(x1, lim);
            uint64x2_t ok2 = vcaleq_f64(x2, lim);
            uint64x2_t ok3 = vcaleq_f64(x3, lim);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                vst1q_f64(y + i, neon_exp_f64_v(x0));
                vst1q_f64(y + i + 2u, neon_exp_f64_v(x1));
                vst1q_f64(y + i + 4u, neon_exp_f64_v(x2));
                vst1q_f64(y + i + 6u, neon_exp_f64_v(x3));
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u64_true(ov[g])) {
                        vst1q_f64(y + i + 2u * g, neon_exp_f64_v(xv[g]));
                    } else {
                        y[i + 2u * g] = exp(vgetq_lane_f64(xv[g], 0));
                        y[i + 2u * g + 1u] = exp(vgetq_lane_f64(xv[g], 1));
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_EXP2: {
        const float64x2_t lim = vdupq_n_f64(1021.0);
        const float64x2_t zero = vdupq_n_f64(0.0);
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 = vcaleq_f64(x0, lim);
            uint64x2_t ok1 = vcaleq_f64(x1, lim);
            uint64x2_t ok2 = vcaleq_f64(x2, lim);
            uint64x2_t ok3 = vcaleq_f64(x3, lim);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                vst1q_f64(y + i, neon_exp2_dd_f64_v(x0, zero));
                vst1q_f64(y + i + 2u, neon_exp2_dd_f64_v(x1, zero));
                vst1q_f64(y + i + 4u, neon_exp2_dd_f64_v(x2, zero));
                vst1q_f64(y + i + 6u, neon_exp2_dd_f64_v(x3, zero));
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u64_true(ov[g])) {
                        vst1q_f64(y + i + 2u * g,
                                  neon_exp2_dd_f64_v(xv[g], zero));
                    } else {
                        y[i + 2u * g] = exp2(vgetq_lane_f64(xv[g], 0));
                        y[i + 2u * g + 1u] = exp2(vgetq_lane_f64(xv[g], 1));
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_LOG: {
        const uint64x2_t lo_b = vdupq_n_u64(0x0010000000000000ull);
        const uint64x2_t span = vdupq_n_u64(0x7fe0000000000000ull);
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x0), lo_b), span);
            uint64x2_t ok1 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x1), lo_b), span);
            uint64x2_t ok2 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x2), lo_b), span);
            uint64x2_t ok3 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x3), lo_b), span);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                vst1q_f64(y + i, neon_log_f64_v(x0));
                vst1q_f64(y + i + 2u, neon_log_f64_v(x1));
                vst1q_f64(y + i + 4u, neon_log_f64_v(x2));
                vst1q_f64(y + i + 6u, neon_log_f64_v(x3));
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u64_true(ov[g])) {
                        vst1q_f64(y + i + 2u * g, neon_log_f64_v(xv[g]));
                    } else {
                        y[i + 2u * g] = log(vgetq_lane_f64(xv[g], 0));
                        y[i + 2u * g + 1u] = log(vgetq_lane_f64(xv[g], 1));
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_LOG2: {
        const uint64x2_t lo_b = vdupq_n_u64(0x0010000000000000ull);
        const uint64x2_t span = vdupq_n_u64(0x7fe0000000000000ull);
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x0), lo_b), span);
            uint64x2_t ok1 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x1), lo_b), span);
            uint64x2_t ok2 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x2), lo_b), span);
            uint64x2_t ok3 =
                vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(x3), lo_b), span);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                float64x2_t h, l;
                neon_log2_dd_f64_v(x0, &h, &l);
                vst1q_f64(y + i, h);
                neon_log2_dd_f64_v(x1, &h, &l);
                vst1q_f64(y + i + 2u, h);
                neon_log2_dd_f64_v(x2, &h, &l);
                vst1q_f64(y + i + 4u, h);
                neon_log2_dd_f64_v(x3, &h, &l);
                vst1q_f64(y + i + 6u, h);
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u64_true(ov[g])) {
                        float64x2_t h, l;
                        neon_log2_dd_f64_v(xv[g], &h, &l);
                        vst1q_f64(y + i + 2u * g, h);
                    } else {
                        y[i + 2u * g] = log2(vgetq_lane_f64(xv[g], 0));
                        y[i + 2u * g + 1u] = log2(vgetq_lane_f64(xv[g], 1));
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_SIN:
    case BM_VMATH_COS: {
        const float64x2_t lim = vdupq_n_f64(1048576.0);
        const int is_sin = (op == BM_VMATH_SIN);
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 = vcaleq_f64(x0, lim);
            uint64x2_t ok1 = vcaleq_f64(x1, lim);
            uint64x2_t ok2 = vcaleq_f64(x2, lim);
            uint64x2_t ok3 = vcaleq_f64(x3, lim);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                float64x2_t s0, c0, s1, c1, s2, c2, s3, c3;
                neon_sincos_f64_v(x0, &s0, &c0);
                neon_sincos_f64_v(x1, &s1, &c1);
                neon_sincos_f64_v(x2, &s2, &c2);
                neon_sincos_f64_v(x3, &s3, &c3);
                vst1q_f64(y + i, is_sin ? s0 : c0);
                vst1q_f64(y + i + 2u, is_sin ? s1 : c1);
                vst1q_f64(y + i + 4u, is_sin ? s2 : c2);
                vst1q_f64(y + i + 6u, is_sin ? s3 : c3);
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u64_true(ov[g])) {
                        float64x2_t sv, cv;
                        neon_sincos_f64_v(xv[g], &sv, &cv);
                        vst1q_f64(y + i + 2u * g, is_sin ? sv : cv);
                    } else {
                        double a0 = vgetq_lane_f64(xv[g], 0);
                        double a1 = vgetq_lane_f64(xv[g], 1);
                        y[i + 2u * g] = is_sin ? sin(a0) : cos(a0);
                        y[i + 2u * g + 1u] = is_sin ? sin(a1) : cos(a1);
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_TANH: {
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 = vceqq_f64(x0, x0);
            uint64x2_t ok1 = vceqq_f64(x1, x1);
            uint64x2_t ok2 = vceqq_f64(x2, x2);
            uint64x2_t ok3 = vceqq_f64(x3, x3);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                vst1q_f64(y + i, neon_tanh_f64_v(x0));
                vst1q_f64(y + i + 2u, neon_tanh_f64_v(x1));
                vst1q_f64(y + i + 4u, neon_tanh_f64_v(x2));
                vst1q_f64(y + i + 6u, neon_tanh_f64_v(x3));
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                for (size_t g = 0u; g < 4u; g++) {
                    y[i + 2u * g] = tanh(vgetq_lane_f64(xv[g], 0));
                    y[i + 2u * g + 1u] = tanh(vgetq_lane_f64(xv[g], 1));
                }
            }
        }
        break;
    }
    case BM_VMATH_ERF: {
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 = vceqq_f64(x0, x0);
            uint64x2_t ok1 = vceqq_f64(x1, x1);
            uint64x2_t ok2 = vceqq_f64(x2, x2);
            uint64x2_t ok3 = vceqq_f64(x3, x3);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                vst1q_f64(y + i, neon_erf_f64_v(x0));
                vst1q_f64(y + i + 2u, neon_erf_f64_v(x1));
                vst1q_f64(y + i + 4u, neon_erf_f64_v(x2));
                vst1q_f64(y + i + 6u, neon_erf_f64_v(x3));
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                for (size_t g = 0u; g < 4u; g++) {
                    double a0 = vgetq_lane_f64(xv[g], 0);
                    double a1 = vgetq_lane_f64(xv[g], 1);
                    y[i + 2u * g] = scalar_unary_f64(BM_VMATH_ERF, a0);
                    y[i + 2u * g + 1u] = scalar_unary_f64(BM_VMATH_ERF, a1);
                }
            }
        }
        break;
    }
    case BM_VMATH_CBRT: {
        const uint64x2_t mask_abs = vdupq_n_u64(0x7fffffffffffffffull);
        const uint64x2_t lo_b = vdupq_n_u64(0x0010000000000000ull);
        const uint64x2_t span = vdupq_n_u64(0x7fe0000000000000ull);
        for (; i + 8u <= n; i += 8u) {
            float64x2_t x0 = vld1q_f64(x + i);
            float64x2_t x1 = vld1q_f64(x + i + 2u);
            float64x2_t x2 = vld1q_f64(x + i + 4u);
            float64x2_t x3 = vld1q_f64(x + i + 6u);
            uint64x2_t ok0 = vcltq_u64(
                vsubq_u64(vandq_u64(vreinterpretq_u64_f64(x0), mask_abs), lo_b),
                span);
            uint64x2_t ok1 = vcltq_u64(
                vsubq_u64(vandq_u64(vreinterpretq_u64_f64(x1), mask_abs), lo_b),
                span);
            uint64x2_t ok2 = vcltq_u64(
                vsubq_u64(vandq_u64(vreinterpretq_u64_f64(x2), mask_abs), lo_b),
                span);
            uint64x2_t ok3 = vcltq_u64(
                vsubq_u64(vandq_u64(vreinterpretq_u64_f64(x3), mask_abs), lo_b),
                span);
            if (__builtin_expect(
                    all_u64_true(
                        vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                    1)) {
                vst1q_f64(y + i, neon_cbrt_f64_v(x0));
                vst1q_f64(y + i + 2u, neon_cbrt_f64_v(x1));
                vst1q_f64(y + i + 4u, neon_cbrt_f64_v(x2));
                vst1q_f64(y + i + 6u, neon_cbrt_f64_v(x3));
            } else {
                float64x2_t xv[4] = {x0, x1, x2, x3};
                uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u64_true(ov[g])) {
                        vst1q_f64(y + i + 2u * g, neon_cbrt_f64_v(xv[g]));
                    } else {
                        y[i + 2u * g] = cbrt(vgetq_lane_f64(xv[g], 0));
                        y[i + 2u * g + 1u] = cbrt(vgetq_lane_f64(xv[g], 1));
                    }
                }
            }
        }
        break;
    }
    default:
        break;
    }
    for (; i < n; i++) {
        y[i] = scalar_unary_f64(op, x[i]);
    }
}

static void range_sincos_f64(const double *x, double *so, double *co, size_t n)
{
    const float64x2_t lim = vdupq_n_f64(1048576.0);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        float64x2_t x0 = vld1q_f64(x + i);
        float64x2_t x1 = vld1q_f64(x + i + 2u);
        float64x2_t x2 = vld1q_f64(x + i + 4u);
        float64x2_t x3 = vld1q_f64(x + i + 6u);
        uint64x2_t ok0 = vcaleq_f64(x0, lim);
        uint64x2_t ok1 = vcaleq_f64(x1, lim);
        uint64x2_t ok2 = vcaleq_f64(x2, lim);
        uint64x2_t ok3 = vcaleq_f64(x3, lim);
        if (__builtin_expect(
                all_u64_true(
                    vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                1)) {
            float64x2_t sv, cv;
            neon_sincos_f64_v(x0, &sv, &cv);
            vst1q_f64(so + i, sv);
            vst1q_f64(co + i, cv);
            neon_sincos_f64_v(x1, &sv, &cv);
            vst1q_f64(so + i + 2u, sv);
            vst1q_f64(co + i + 2u, cv);
            neon_sincos_f64_v(x2, &sv, &cv);
            vst1q_f64(so + i + 4u, sv);
            vst1q_f64(co + i + 4u, cv);
            neon_sincos_f64_v(x3, &sv, &cv);
            vst1q_f64(so + i + 6u, sv);
            vst1q_f64(co + i + 6u, cv);
        } else {
            float64x2_t xv[4] = {x0, x1, x2, x3};
            uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
            for (size_t g = 0u; g < 4u; g++) {
                if (all_u64_true(ov[g])) {
                    float64x2_t sv, cv;
                    neon_sincos_f64_v(xv[g], &sv, &cv);
                    vst1q_f64(so + i + 2u * g, sv);
                    vst1q_f64(co + i + 2u * g, cv);
                } else {
                    double a0 = vgetq_lane_f64(xv[g], 0);
                    double a1 = vgetq_lane_f64(xv[g], 1);
                    __sincos(a0, &so[i + 2u * g], &co[i + 2u * g]);
                    __sincos(a1, &so[i + 2u * g + 1u], &co[i + 2u * g + 1u]);
                }
            }
        }
    }
    for (; i < n; i++) {
        double v = x[i];
        __sincos(v, &so[i], &co[i]);
    }
}

static void range_pow_f64(const double *x, const double *y, double *z, size_t n)
{
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        float64x2_t x0 = vld1q_f64(x + i), y0 = vld1q_f64(y + i);
        float64x2_t x1 = vld1q_f64(x + i + 2u), y1 = vld1q_f64(y + i + 2u);
        float64x2_t x2 = vld1q_f64(x + i + 4u), y2 = vld1q_f64(y + i + 4u);
        float64x2_t x3 = vld1q_f64(x + i + 6u), y3 = vld1q_f64(y + i + 6u);
        uint64x2_t ok0, ok1, ok2, ok3;
        float64x2_t z0 = neon_pow_pos_f64_v(x0, y0, &ok0);
        float64x2_t z1 = neon_pow_pos_f64_v(x1, y1, &ok1);
        float64x2_t z2 = neon_pow_pos_f64_v(x2, y2, &ok2);
        float64x2_t z3 = neon_pow_pos_f64_v(x3, y3, &ok3);
        if (__builtin_expect(
                all_u64_true(
                    vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3))),
                1)) {
            vst1q_f64(z + i, z0);
            vst1q_f64(z + i + 2u, z1);
            vst1q_f64(z + i + 4u, z2);
            vst1q_f64(z + i + 6u, z3);
        } else {
            float64x2_t xv[4] = {x0, x1, x2, x3};
            float64x2_t yv[4] = {y0, y1, y2, y3};
            float64x2_t zv[4] = {z0, z1, z2, z3};
            uint64x2_t ov[4] = {ok0, ok1, ok2, ok3};
            for (size_t g = 0u; g < 4u; g++) {
                if (all_u64_true(ov[g])) {
                    vst1q_f64(z + i + 2u * g, zv[g]);
                } else {
                    z[i + 2u * g] = pow(vgetq_lane_f64(xv[g], 0),
                                        vgetq_lane_f64(yv[g], 0));
                    z[i + 2u * g + 1u] = pow(vgetq_lane_f64(xv[g], 1),
                                             vgetq_lane_f64(yv[g], 1));
                }
            }
        }
    }
    for (; i < n; i++) {
        z[i] = pow(x[i], y[i]);
    }
}

// ---------------------------------------------------------------------------
// 4-way unrolled range loops (FP32)
// ---------------------------------------------------------------------------

static void range_unary_f32(bm_vmath_op op, const float *x, float *y, size_t n)
{
    size_t i = 0u;
    switch (op) {
    case BM_VMATH_EXP:
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            vst1q_f32(y + i, neon_exp_f32_v(x0));
            vst1q_f32(y + i + 4u, neon_exp_f32_v(x1));
            vst1q_f32(y + i + 8u, neon_exp_f32_v(x2));
            vst1q_f32(y + i + 12u, neon_exp_f32_v(x3));
        }
        break;
    case BM_VMATH_EXP2:
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            vst1q_f32(y + i, neon_exp2_f32_v(x0));
            vst1q_f32(y + i + 4u, neon_exp2_f32_v(x1));
            vst1q_f32(y + i + 8u, neon_exp2_f32_v(x2));
            vst1q_f32(y + i + 12u, neon_exp2_f32_v(x3));
        }
        break;
    case BM_VMATH_LOG:
    case BM_VMATH_LOG2: {
        const uint32x4_t lo_b = vdupq_n_u32(0x00800000u);
        const uint32x4_t span = vdupq_n_u32(0x7f000000u);
        const int is_log2 = (op == BM_VMATH_LOG2);
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            uint32x4_t ok0 =
                vcltq_u32(vsubq_u32(vreinterpretq_u32_f32(x0), lo_b), span);
            uint32x4_t ok1 =
                vcltq_u32(vsubq_u32(vreinterpretq_u32_f32(x1), lo_b), span);
            uint32x4_t ok2 =
                vcltq_u32(vsubq_u32(vreinterpretq_u32_f32(x2), lo_b), span);
            uint32x4_t ok3 =
                vcltq_u32(vsubq_u32(vreinterpretq_u32_f32(x3), lo_b), span);
            if (__builtin_expect(
                    all_u32_true(
                        vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3))),
                    1)) {
                vst1q_f32(y + i, is_log2 ? neon_log2_f32_v(x0)
                                         : neon_log_f32_v(x0));
                vst1q_f32(y + i + 4u, is_log2 ? neon_log2_f32_v(x1)
                                              : neon_log_f32_v(x1));
                vst1q_f32(y + i + 8u, is_log2 ? neon_log2_f32_v(x2)
                                              : neon_log_f32_v(x2));
                vst1q_f32(y + i + 12u, is_log2 ? neon_log2_f32_v(x3)
                                               : neon_log_f32_v(x3));
            } else {
                float32x4_t xv[4] = {x0, x1, x2, x3};
                uint32x4_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u32_true(ov[g])) {
                        vst1q_f32(y + i + 4u * g,
                                  is_log2 ? neon_log2_f32_v(xv[g])
                                          : neon_log_f32_v(xv[g]));
                    } else {
                        float tmp[4];
                        vst1q_f32(tmp, xv[g]);
                        for (size_t k = 0u; k < 4u; k++) {
                            y[i + 4u * g + k] =
                                is_log2 ? log2f(tmp[k]) : logf(tmp[k]);
                        }
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_SIN:
    case BM_VMATH_COS: {
        const float32x4_t lim = vdupq_n_f32(8192.0f);
        const int is_sin = (op == BM_VMATH_SIN);
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            uint32x4_t ok0 = vcaleq_f32(x0, lim);
            uint32x4_t ok1 = vcaleq_f32(x1, lim);
            uint32x4_t ok2 = vcaleq_f32(x2, lim);
            uint32x4_t ok3 = vcaleq_f32(x3, lim);
            if (__builtin_expect(
                    all_u32_true(
                        vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3))),
                    1)) {
                float32x4_t s0, c0, s1, c1, s2, c2, s3, c3;
                neon_sincos_f32_v(x0, &s0, &c0);
                neon_sincos_f32_v(x1, &s1, &c1);
                neon_sincos_f32_v(x2, &s2, &c2);
                neon_sincos_f32_v(x3, &s3, &c3);
                vst1q_f32(y + i, is_sin ? s0 : c0);
                vst1q_f32(y + i + 4u, is_sin ? s1 : c1);
                vst1q_f32(y + i + 8u, is_sin ? s2 : c2);
                vst1q_f32(y + i + 12u, is_sin ? s3 : c3);
            } else {
                float32x4_t xv[4] = {x0, x1, x2, x3};
                uint32x4_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u32_true(ov[g])) {
                        float32x4_t sv, cv;
                        neon_sincos_f32_v(xv[g], &sv, &cv);
                        vst1q_f32(y + i + 4u * g, is_sin ? sv : cv);
                    } else {
                        float tmp[4];
                        vst1q_f32(tmp, xv[g]);
                        for (size_t k = 0u; k < 4u; k++) {
                            y[i + 4u * g + k] =
                                is_sin ? sinf(tmp[k]) : cosf(tmp[k]);
                        }
                    }
                }
            }
        }
        break;
    }
    case BM_VMATH_TANH:
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            vst1q_f32(y + i, neon_tanh_f32_v(x0));
            vst1q_f32(y + i + 4u, neon_tanh_f32_v(x1));
            vst1q_f32(y + i + 8u, neon_tanh_f32_v(x2));
            vst1q_f32(y + i + 12u, neon_tanh_f32_v(x3));
        }
        break;
    case BM_VMATH_ERF:
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            vst1q_f32(y + i, neon_erf_f32_v(x0));
            vst1q_f32(y + i + 4u, neon_erf_f32_v(x1));
            vst1q_f32(y + i + 8u, neon_erf_f32_v(x2));
            vst1q_f32(y + i + 12u, neon_erf_f32_v(x3));
        }
        break;
    case BM_VMATH_CBRT: {
        const uint32x4_t mask_abs = vdupq_n_u32(0x7fffffffu);
        const uint32x4_t lo_b = vdupq_n_u32(0x00800000u);
        const uint32x4_t span = vdupq_n_u32(0x7f000000u);
        for (; i + 16u <= n; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
            uint32x4_t ok0 = vcltq_u32(
                vsubq_u32(vandq_u32(vreinterpretq_u32_f32(x0), mask_abs), lo_b),
                span);
            uint32x4_t ok1 = vcltq_u32(
                vsubq_u32(vandq_u32(vreinterpretq_u32_f32(x1), mask_abs), lo_b),
                span);
            uint32x4_t ok2 = vcltq_u32(
                vsubq_u32(vandq_u32(vreinterpretq_u32_f32(x2), mask_abs), lo_b),
                span);
            uint32x4_t ok3 = vcltq_u32(
                vsubq_u32(vandq_u32(vreinterpretq_u32_f32(x3), mask_abs), lo_b),
                span);
            if (__builtin_expect(
                    all_u32_true(
                        vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3))),
                    1)) {
                vst1q_f32(y + i, neon_cbrt_f32_v(x0));
                vst1q_f32(y + i + 4u, neon_cbrt_f32_v(x1));
                vst1q_f32(y + i + 8u, neon_cbrt_f32_v(x2));
                vst1q_f32(y + i + 12u, neon_cbrt_f32_v(x3));
            } else {
                float32x4_t xv[4] = {x0, x1, x2, x3};
                uint32x4_t ov[4] = {ok0, ok1, ok2, ok3};
                for (size_t g = 0u; g < 4u; g++) {
                    if (all_u32_true(ov[g])) {
                        vst1q_f32(y + i + 4u * g, neon_cbrt_f32_v(xv[g]));
                    } else {
                        float tmp[4];
                        vst1q_f32(tmp, xv[g]);
                        for (size_t k = 0u; k < 4u; k++) {
                            y[i + 4u * g + k] = cbrtf(tmp[k]);
                        }
                    }
                }
            }
        }
        break;
    }
    default:
        break;
    }
    for (; i < n; i++) {
        y[i] = scalar_unary_f32(op, x[i]);
    }
}

static void range_sincos_f32(const float *x, float *so, float *co, size_t n)
{
    const float32x4_t lim = vdupq_n_f32(8192.0f);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4u);
        float32x4_t x2 = vld1q_f32(x + i + 8u);
        float32x4_t x3 = vld1q_f32(x + i + 12u);
        uint32x4_t ok0 = vcaleq_f32(x0, lim);
        uint32x4_t ok1 = vcaleq_f32(x1, lim);
        uint32x4_t ok2 = vcaleq_f32(x2, lim);
        uint32x4_t ok3 = vcaleq_f32(x3, lim);
        if (__builtin_expect(
                all_u32_true(
                    vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3))),
                1)) {
            float32x4_t s0, c0, s1, c1, s2, c2, s3, c3;
            neon_sincos_f32_v(x0, &s0, &c0);
            neon_sincos_f32_v(x1, &s1, &c1);
            neon_sincos_f32_v(x2, &s2, &c2);
            neon_sincos_f32_v(x3, &s3, &c3);
            vst1q_f32(so + i, s0);
            vst1q_f32(co + i, c0);
            vst1q_f32(so + i + 4u, s1);
            vst1q_f32(co + i + 4u, c1);
            vst1q_f32(so + i + 8u, s2);
            vst1q_f32(co + i + 8u, c2);
            vst1q_f32(so + i + 12u, s3);
            vst1q_f32(co + i + 12u, c3);
        } else {
            float32x4_t xv[4] = {x0, x1, x2, x3};
            uint32x4_t ov[4] = {ok0, ok1, ok2, ok3};
            for (size_t g = 0u; g < 4u; g++) {
                if (all_u32_true(ov[g])) {
                    float32x4_t sv, cv;
                    neon_sincos_f32_v(xv[g], &sv, &cv);
                    vst1q_f32(so + i + 4u * g, sv);
                    vst1q_f32(co + i + 4u * g, cv);
                } else {
                    float tmp[4];
                    vst1q_f32(tmp, xv[g]);
                    for (size_t k = 0u; k < 4u; k++) {
                        __sincosf(tmp[k], &so[i + 4u * g + k],
                                  &co[i + 4u * g + k]);
                    }
                }
            }
        }
    }
    for (; i < n; i++) {
        float v = x[i];
        __sincosf(v, &so[i], &co[i]);
    }
}

static void range_pow_f32(const float *x, const float *y, float *z, size_t n)
{
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        float32x4_t x0 = vld1q_f32(x + i), y0 = vld1q_f32(y + i);
        float32x4_t x1 = vld1q_f32(x + i + 4u), y1 = vld1q_f32(y + i + 4u);
        float32x4_t x2 = vld1q_f32(x + i + 8u), y2 = vld1q_f32(y + i + 8u);
        float32x4_t x3 = vld1q_f32(x + i + 12u), y3 = vld1q_f32(y + i + 12u);
        uint32x4_t ok0, ok1, ok2, ok3;
        float32x4_t z0 = neon_pow_pos_f32_v(x0, y0, &ok0);
        float32x4_t z1 = neon_pow_pos_f32_v(x1, y1, &ok1);
        float32x4_t z2 = neon_pow_pos_f32_v(x2, y2, &ok2);
        float32x4_t z3 = neon_pow_pos_f32_v(x3, y3, &ok3);
        if (__builtin_expect(
                all_u32_true(
                    vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3))),
                1)) {
            vst1q_f32(z + i, z0);
            vst1q_f32(z + i + 4u, z1);
            vst1q_f32(z + i + 8u, z2);
            vst1q_f32(z + i + 12u, z3);
        } else {
            float32x4_t xv[4] = {x0, x1, x2, x3};
            float32x4_t yv[4] = {y0, y1, y2, y3};
            float32x4_t zv[4] = {z0, z1, z2, z3};
            uint32x4_t ov[4] = {ok0, ok1, ok2, ok3};
            for (size_t g = 0u; g < 4u; g++) {
                if (all_u32_true(ov[g])) {
                    vst1q_f32(z + i + 4u * g, zv[g]);
                } else {
                    float tx[4], ty[4];
                    vst1q_f32(tx, xv[g]);
                    vst1q_f32(ty, yv[g]);
                    for (size_t k = 0u; k < 4u; k++) {
                        z[i + 4u * g + k] = powf(tx[k], ty[k]);
                    }
                }
            }
        }
    }
    for (; i < n; i++) {
        z[i] = powf(x[i], y[i]);
    }
}

// ---------------------------------------------------------------------------
// Persistent pool dispatchers
// ---------------------------------------------------------------------------

typedef struct vmath_job {
    bm_vmath_op op;
    int is_f64;
    size_t n;
    uint32_t parts;
    const void *in0;
    const void *in1;
    void *out0;
    void *out1;
} vmath_job;

static void vmath_part(void *ctx, uint32_t idx)
{
    const vmath_job *j = (const vmath_job *)ctx;
    const size_t align = j->is_f64 ? 8u : 16u;
    size_t s = ((j->n * (size_t)idx) / (size_t)j->parts) & ~(align - 1u);
    size_t e = (idx + 1u == j->parts)
                   ? j->n
                   : (((j->n * (size_t)(idx + 1u)) / (size_t)j->parts) &
                      ~(align - 1u));
    if (e <= s) {
        return;
    }
    size_t cnt = e - s;
    if (j->is_f64) {
        if (j->op == BM_VMATH_SINCOS) {
            range_sincos_f64((const double *)j->in0 + s, (double *)j->out0 + s,
                             (double *)j->out1 + s, cnt);
        } else if (j->op == BM_VMATH_POW) {
            range_pow_f64((const double *)j->in0 + s,
                          (const double *)j->in1 + s, (double *)j->out0 + s,
                          cnt);
        } else {
            range_unary_f64(j->op, (const double *)j->in0 + s,
                            (double *)j->out0 + s, cnt);
        }
    } else {
        if (j->op == BM_VMATH_SINCOS) {
            range_sincos_f32((const float *)j->in0 + s, (float *)j->out0 + s,
                             (float *)j->out1 + s, cnt);
        } else if (j->op == BM_VMATH_POW) {
            range_pow_f32((const float *)j->in0 + s, (const float *)j->in1 + s,
                          (float *)j->out0 + s, cnt);
        } else {
            range_unary_f32(j->op, (const float *)j->in0 + s,
                            (float *)j->out0 + s, cnt);
        }
    }
}

// ---------------------------------------------------------------------------
// Public C11 CPU API
// ---------------------------------------------------------------------------

bm_status bm_cpu_vmath_unary_f32(bm_vmath_op op, size_t n, const float *x,
                                 float *y, uint32_t threads)
{
    if (!valid_unary_op(op) || n > SIZE_MAX / sizeof(float)) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    if (x == NULL || y == NULL || partial_overlap(x, y, n * sizeof(float))) {
        return BM_ERR_ARG;
    }
    uint32_t parts = choose_threads(threads, n, 4096u, 1024u);
    if (parts == 1u) {
        range_unary_f32(op, x, y, n);
        return BM_OK;
    }
    vmath_job job = {op, 0, n, parts, x, NULL, y, NULL};
    bm_sme_pool_run(vmath_part, &job, parts);
    return BM_OK;
}

bm_status bm_cpu_vmath_unary_f64(bm_vmath_op op, size_t n, const double *x,
                                 double *y, uint32_t threads)
{
    if (!valid_unary_op(op) || n > SIZE_MAX / sizeof(double)) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    if (x == NULL || y == NULL || partial_overlap(x, y, n * sizeof(double))) {
        return BM_ERR_ARG;
    }
    uint32_t parts = choose_threads(threads, n, 2048u, 512u);
    if (parts == 1u) {
        range_unary_f64(op, x, y, n);
        return BM_OK;
    }
    vmath_job job = {op, 1, n, parts, x, NULL, y, NULL};
    bm_sme_pool_run(vmath_part, &job, parts);
    return BM_OK;
}

bm_status bm_cpu_vmath_sincos_f32(size_t n, const float *x, float *sin_out,
                                  float *cos_out, uint32_t threads)
{
    if (n > SIZE_MAX / sizeof(float)) {
        return BM_ERR_ARG;
    }
    if (sin_out != NULL && sin_out == cos_out) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    size_t bytes = n * sizeof(float);
    if (x == NULL || sin_out == NULL || cos_out == NULL ||
        ranges_overlap(sin_out, cos_out, bytes) ||
        partial_overlap(x, sin_out, bytes) ||
        partial_overlap(x, cos_out, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t parts = choose_threads(threads, n, 4096u, 1024u);
    if (parts == 1u) {
        range_sincos_f32(x, sin_out, cos_out, n);
        return BM_OK;
    }
    vmath_job job = {BM_VMATH_SINCOS, 0, n, parts, x, NULL, sin_out, cos_out};
    bm_sme_pool_run(vmath_part, &job, parts);
    return BM_OK;
}

bm_status bm_cpu_vmath_sincos_f64(size_t n, const double *x, double *sin_out,
                                  double *cos_out, uint32_t threads)
{
    if (n > SIZE_MAX / sizeof(double)) {
        return BM_ERR_ARG;
    }
    if (sin_out != NULL && sin_out == cos_out) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    size_t bytes = n * sizeof(double);
    if (x == NULL || sin_out == NULL || cos_out == NULL ||
        ranges_overlap(sin_out, cos_out, bytes) ||
        partial_overlap(x, sin_out, bytes) ||
        partial_overlap(x, cos_out, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t parts = choose_threads(threads, n, 2048u, 512u);
    if (parts == 1u) {
        range_sincos_f64(x, sin_out, cos_out, n);
        return BM_OK;
    }
    vmath_job job = {BM_VMATH_SINCOS, 1, n, parts, x, NULL, sin_out, cos_out};
    bm_sme_pool_run(vmath_part, &job, parts);
    return BM_OK;
}

bm_status bm_cpu_vmath_pow_f32(size_t n, const float *x, const float *y,
                               float *z, uint32_t threads)
{
    if (n > SIZE_MAX / sizeof(float)) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    size_t bytes = n * sizeof(float);
    if (x == NULL || y == NULL || z == NULL ||
        partial_overlap(x, z, bytes) || partial_overlap(y, z, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t parts = choose_threads(threads, n, 2048u, 512u);
    if (parts == 1u) {
        range_pow_f32(x, y, z, n);
        return BM_OK;
    }
    vmath_job job = {BM_VMATH_POW, 0, n, parts, x, y, z, NULL};
    bm_sme_pool_run(vmath_part, &job, parts);
    return BM_OK;
}

bm_status bm_cpu_vmath_pow_f64(size_t n, const double *x, const double *y,
                               double *z, uint32_t threads)
{
    if (n > SIZE_MAX / sizeof(double)) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    size_t bytes = n * sizeof(double);
    if (x == NULL || y == NULL || z == NULL ||
        partial_overlap(x, z, bytes) || partial_overlap(y, z, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t parts = choose_threads(threads, n, 1024u, 256u);
    if (parts == 1u) {
        range_pow_f64(x, y, z, n);
        return BM_OK;
    }
    vmath_job job = {BM_VMATH_POW, 1, n, parts, x, y, z, NULL};
    bm_sme_pool_run(vmath_part, &job, parts);
    return BM_OK;
}
