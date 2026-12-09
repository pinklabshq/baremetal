// SPDX-License-Identifier: Apache-2.0
#include "gemm_plan.h"

uint32_t bm_gemm_tile_threads(const bm_gemm_tile *tile)
{
    return tile->sg_m * tile->sg_n * 32u;
}

uint32_t bm_gemm_tile_memory(const bm_gemm_tile *tile, uint32_t element_bytes)
{
    uint32_t staged = (tile->bm * (tile->bk + tile->pad) +
                       tile->bk * (tile->bn + tile->pad)) *
                      element_bytes * tile->stages;
    uint32_t out = tile->sg_m * tile->sg_n * 64u * 4u;
    return staged > out ? staged : out;
}

bm_status bm_gemm_tile_check(const bm_gemm_tile *tile, uint32_t element_bytes)
{
    if (tile == NULL || (element_bytes != 2 && element_bytes != 4)) {
        return BM_ERR_ARG;
    }
    const bm_gemm_tile *t = tile;
    if (t->bm == 0 || t->bn == 0 || t->bk == 0 || t->sg_m == 0 ||
        t->sg_n == 0 || t->swizzle == 0 || t->bm > 256 || t->bn > 256 ||
        t->bk > 256 || t->sg_m > 32 || t->sg_n > 32 || t->pad > 64 ||
        t->swizzle > 64 || t->stages == 0 || t->stages > 2) {
        return BM_ERR_ARG;
    }
    uint32_t threads = bm_gemm_tile_threads(t);
    if (t->bm % (8 * t->sg_m) != 0 || t->bn % (8 * t->sg_n) != 0 ||
        t->bk % 8 != 0 || t->pad % 4 != 0 || threads > 1024 ||
        bm_gemm_tile_memory(t, element_bytes) > BM_GEMM_THREADGROUP_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_gemm_tile bm_gemm_choose(uint64_t m, uint64_t n, uint64_t k,
                            uint32_t element_bytes)
{
    if (m <= 8) {
        return (bm_gemm_tile){8, 32, 32, 1, 4, 4, 1, 2};
    }
    if (n <= 8) {
        return element_bytes == 2 ? (bm_gemm_tile){8, 8, 64, 1, 1, 4, 1, 2}
                                  : (bm_gemm_tile){16, 8, 64, 2, 1, 4, 1, 2};
    }
    if (k <= 32 && element_bytes == 2) {
        return (bm_gemm_tile){64, 64, 8, 2, 2, 4, 1, 2};
    }
    return (bm_gemm_tile){64, 64, 16, 2, 2, 4, 1, 2};
}

static uint32_t blocks(uint64_t size, uint32_t block)
{
    return (uint32_t)((size + block - 1) / block);
}

int bm_gemm_small_applies(uint64_t m, uint64_t n, uint64_t k,
                          uint32_t element_bytes)
{
    if (element_bytes != 4) {
        return 0;
    }
    if (m == 0 || n == 0 || k == 0 || m % 8 != 0 || n % 8 != 0 || k % 8 != 0) {
        return 0;
    }
    return m <= BM_GEMM_SMALL_SIDE && n <= BM_GEMM_SMALL_SIDE &&
           k <= BM_GEMM_SMALL_SIDE;
}

bm_status bm_gemm_plan_make(uint64_t m, uint64_t n, uint64_t k,
                            const bm_gemm_tile *tile, uint32_t element_bytes,
                            bm_gemm_plan *plan)
{
    if (plan == NULL || bm_gemm_tile_check(tile, element_bytes) != BM_OK ||
        m == 0 || n == 0 || k == 0) {
        return BM_ERR_ARG;
    }
    const uint64_t limit = 1ull << 32;
    if (m >= limit || n >= limit || k >= limit || m * k >= limit ||
        k * n >= limit || m * n >= limit) {
        return BM_ERR_ARG;
    }
    bm_gemm_plan p = {
        .tile = *tile,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .tiles_m = blocks(m, tile->bm),
        .tiles_n = blocks(n, tile->bn),
        .threads = bm_gemm_tile_threads(tile),
        .edge_m = m % tile->bm != 0,
        .edge_n = n % tile->bn != 0,
        .edge_k = k % tile->bk != 0,
    };
    if ((uint64_t)p.tiles_m * p.tiles_n >= limit ||
        (uint64_t)tile->swizzle * p.tiles_n >= limit) {
        return BM_ERR_ARG;
    }
    p.groups = p.tiles_m * p.tiles_n;
    p.small = bm_gemm_small_applies(m, n, k, element_bytes);
    if (p.small) {
        uint32_t blocks_of_c = (uint32_t)((m / 8) * (n / 8));
        p.threads = BM_GEMM_SMALL_SIMDGROUPS * 32u;
        p.groups = (blocks_of_c + BM_GEMM_SMALL_SIMDGROUPS - 1) /
                   BM_GEMM_SMALL_SIMDGROUPS;
    }
    *plan = p;
    return BM_OK;
}

void bm_gemm_block_of(const bm_gemm_plan *plan, uint32_t group, uint32_t *row,
                      uint32_t *col)
{
    uint32_t swizzle = plan->tile.swizzle;
    uint32_t span = swizzle * plan->tiles_n;
    uint32_t band = group / span;
    uint32_t first = band * swizzle;
    uint32_t rows = plan->tiles_m - first < swizzle ? plan->tiles_m - first
                                                    : swizzle;
    uint32_t within = group - band * span;
    *row = (first + within % rows) * plan->tile.bm;
    *col = (within / rows) * plan->tile.bn;
}
