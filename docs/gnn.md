# Sparse-Dense Graph Neural Network Engine (`gnn`)

`include/baremetal/gnn.h` provides CSR message passing (GCN, mean, sum and
max aggregation), a fused GraphSAGE layer, a multi-head GATv2 forward pass
with an analytical backward, a segmented edge softmax, multi-head SDDMM, a
deterministic scatter-reduce, and a multi-layer GCN / GraphSAGE / GATv2
pipeline. Each operation runs on the CPU, on the GPU, or split across both
at once (`BM_GNN_HETERO`). Under it there are 10-thread NEON loops (SME2 for
the dense transforms) and Metal kernels compiled at runtime under
`MTLMathModeSafe`. `libbaremetal.dylib` links no Apple compute framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core G16 GPU, 24 GiB LPDDR5X. The streaming
references are 229 GB/s for the CPU (`bm mem`, 10 threads) and 247 GB/s for
the GPU.

## 1. API

### Graph

`bm_gnn_graph_create(device, n_dst, n_src, n_edges, row_ptr, col_idx,
flags, &graph, msg, size)` copies and validates a CSR graph before it
creates any device buffer:

- `BM_ERR_ARG`: a NULL array, `row_ptr[0] != 0`, a decreasing `row_ptr`,
  or `row_ptr[n_dst] != n_edges`.
- `BM_ERR_RANGE`: `n_dst` or `n_src` outside `[1, 2^27]`, `n_edges > 2^30`,
  or any `col_idx[e] >= n_src`.

Row `i` lists its in-edges `e` in `[row_ptr[i], row_ptr[i + 1])`, and edge
`e` carries a message from source `j = col_idx[e]` to destination `i`. A
NULL device gives a host-only graph for the CPU calls. A bridged
`id<MTLDevice>` gives shared buffers usable by every mode, or GPU-only
private buffers with `BM_GNN_GRAPH_PRIVATE`. `BM_GNN_GRAPH_TRANSPOSE` also
builds the transposed CSR that the GATv2 backward needs. Graph creation
also precomputes the hub lists (section 2) and the GCN degree factors
`1 / sqrt(deg)`. `bm_gnn_graph_stats_get` reports `max_degree`,
`isolated`, `hub_rows` and `hub_segments`.

### Operations

| Operation | Formula | CPU / GPU entry points |
|---|---|---|
| SpMM | `Y[i] = sum_e c_e X[j]`, with `c_e` from `SUM`, `MEAN` (`/deg(i)`), `GCN_SYM` (`w_e / sqrt(deg(i) deg(j))`) or `MAX` (elementwise max), and optional edge weights `w_e` | `bm_cpu_gnn_spmm_f32`, `bm_gpu_gnn_spmm_f32[_encode]` |
| GraphSAGE | `Y = act(W_neigh AGG(X) + W_self X[:n_dst] + b)`, act in `NONE`, `RELU`, `GELU` (tanh form), `SILU` | `*_sage_f32` |
| GATv2 forward | `e_ij^h = <a_h, LeakyReLU(Q[i,h] + K[j,h])>`, `alpha = softmax_j(e)`, `out[i,h] = sum_j alpha_ij^h V[j,h]`; optional `lse[i,h]` and `alpha[e,h]` | `*_gatv2_fwd_f32` |
| GATv2 backward | `dQ`, `dK`, `dV`, `da` of `L = <dout, out>` from the saved `out` and `lse` | `*_gatv2_bwd_f32` |
| Edge softmax | `alpha[e,h] = exp(x[e,h] - lse[i,h])` over each row; optional `lse` | `*_edge_softmax_f32` |
| SDDMM | `out[e,h] = scale <Q[i,h], K[j,h]>` on the edges only | `*_sddmm_f32` |
| Scatter-reduce | `out[i,f] = reduce_e src[e,f]`, `SUM`, `MEAN`, `MAX`, `MIN`, with the first selected edge index for `MAX`/`MIN` | `*_scatter_f32` |
| Layer stack | up to 8 GCN / SAGE / GATv2 layers with residual, LayerNorm and activation, packed weights | `*_layer_f32` |

Caps: `BM_GNN_MAX_FEAT = 4096` aggregated features, `BM_GNN_MAX_DENSE_FEAT
= 1024` for the dense transforms, `BM_GNN_MAX_HEADS = 16`,
`BM_GNN_MAX_HEAD_DIM = 256`, `BM_GNN_MAX_LAYERS = 8`. Every input must be
finite (`BM_ERR_NONFINITE`) and at most `1e15` in magnitude
(`BM_ERR_RANGE`). A result that overflows returns `BM_ERR_NONFINITE`.

### Modes and buffers

`bm_gpu_gnn_create(device, queue, mode, ...)` takes `BM_GNN_AUTO`,
`BM_GNN_GPU`, `BM_GNN_CPU` or `BM_GNN_HETERO`. The synchronous calls take
bridged `id<MTLBuffer>`s. CPU and HETERO reject a private buffer or a
private graph with `BM_ERR_ARG`; GPU and AUTO run private data on the GPU at
every shape. The `_encode` calls add the caller's command buffer, 4-byte
aligned byte offsets per buffer, and an optional 16-byte summary `[rows,
edges, non-finite outputs, status]`. They check every bound, every pairwise
overlap among outputs and between outputs and inputs (the only aliasing
allowed is `alpha == logits` in the edge softmax), and every pipeline's
threadgroup limit before any encoder opens. Scratch comes from a per-slot
pool, and each slot is fenced by its own `MTLSharedEvent`, so there are no
completion handlers. Nothing past `offset + bytes` of an output is written;
the header lists the exact byte count per call.

## 2. How it runs

### Hub segmentation

Power-law graphs have a few rows with thousands of edges and most rows with
a handful. One thread or simdgroup per row leaves the GPU waiting on the
longest row. At graph creation every row with more than
`BM_GNN_HUB_DEGREE = 256` edges is cut into 256-edge segments. Those
segments are dispatched as extra work items next to the ordinary rows, and
each writes a partial result to scratch. A merge kernel then combines the
partials in segment order:

- Sum and mean rows (`gnn_rowred`, then `gnn_rowmerge`) add the partials.
- Max rows keep the first index among equal maxima, so the arg output does
  not depend on the order in which segments finish.
- GATv2 forward segments (`gnn_gatf_fast` / `gnn_gatf_gen`, then
  `gnn_gatf_merge`) carry `(m, s, acc)` triples and merge them with the
  online-softmax rule in section 3.
- GATv2 backward pass 1 (`gnn_gatb1_*`, then `gnn_gatb1_merge`) segments
  the destination side the same way.
- Edge softmax segments (`gnn_sm_fast` / `gnn_sm_gen`) store `(m, s)` per
  head. `gnn_sm_hmerge` combines a hub row's pairs in a fixed shuffle tree
  and writes `lse`, then `gnn_sm_hwrite` normalizes each segment's
  `[len, H]` block with one simdgroup per segment.

The merge order is fixed, so results are deterministic run to run.

### GPU kernels (`src/gpu_gnn.m`)

| Kernel | Work item | Notes |
|---|---|---|
| `gnn_rowred` (`_v` float4, `_s` scalar) | one row or one hub segment per thread, features across the grid's second axis | SpMM, SAGE aggregation and scatter; GCN factors from the graph; NaN/Inf count into the summary |
| `gnn_rowmerge` | one hub row | segment partials in order; first-index ties for MAX/MIN |
| `gnn_gemm` | 32 x 32 output tile per 4 simdgroups (16 x 16 each) | `C = A1 W1^T (+ A2 W2^T) + b`, then act; SAGE's two products share one pass |
| `gnn_epilogue` | one simdgroup per row | bias, residual, LayerNorm, activation for the layer stack |
| `gnn_gatf_fast4/8/16` | one simdgroup per row or segment, every head | `H` divides 32 and `H * D` in {128, 256, 512}: each thread owns 4, 8 or 16 contiguous features, so a K or V row is one coalesced read; per-head logits reduce by xor shuffles |
| `gnn_gatf_gen1/2/4/8` | one simdgroup per (row, head) | any `H <= 16`, `D <= 256` |
| `gnn_gatf_merge` | one hub row | online-softmax merge of segment triples |
| `gnn_gat_delta` | one simdgroup per row | `delta[i,h] = <dout[i,h], out[i,h]>` |
| `gnn_gatb1_*`, `gnn_gatb1_merge` | destination rows and hub segments | `dQ` and per-simdgroup `da` partials |
| `gnn_gatb2_*` | source rows of the transposed CSR | `dK`, `dV` |
| `gnn_gat_da_reduce` | `H * D` threads | sums the `da` partials in a fixed order |
| `gnn_sm_fast`, `gnn_sm_gen` | one simdgroup per row or hub segment (`_gen`: per row or segment and head) | `H` divides 32: the 32 threads walk the row's `[deg, H]` block flat and merge per head by xor shuffles; online max with a Kahan-compensated sum |
| `gnn_sm_hmerge`, `gnn_sm_hwrite` | one simdgroup per (hub row, head); one per hub segment | merge the segment `(m, s)` pairs, then write `exp(x - m) / s` |
| `gnn_sd_fast4/8/16`, `gnn_sd_gen` | 32-edge chunks per simdgroup | SDDMM; the fast path reads float4 rows under the same shape rule as the GATv2 fast path |
| `gnn_finalize`, `gnn_zero_u32` | one thread | summary status from the error words; scratch clears |

Pipelines are compiled once per device into a cached library and held in a
pipeline cache. Every kernel indexes with 32-bit element offsets, and the
validator rejects shapes whose buffers would overflow them.

### CPU (`src/cpu_gnn.c`)

Rows are split into contiguous blocks with equal edges plus rows per thread
and run on the 10 performance cores through the library's SME pool. Inner
loops are normal-mode NEON: `tests/check_streaming.sh` finds no SVE
instruction outside streaming mode in the dylib, `bm` or `tests/test_gnn`.

- Long rows accumulate in 256-edge chunks of float NEON sums, and the chunk
  totals are added in double. This keeps the error of a 70 000-edge row
  below 1e-6 relative.
- The GATv2 forward segments hub rows at 256 edges, as the GPU does, and
  merges the segments in double.
- The edge softmax sums its exponentials in float32x4 blocks of 256,
  carried in double.
- The dense transforms of GraphSAGE and the layer stack call `bm_sme_sgemm`
  (SME2 streaming mode).

### Whole machine (`BM_GNN_HETERO`)

The GPU takes destination rows `[0, g)` and the CPU takes `[g, n_dst)` (for
SDDMM, edges). `g` is the first row whose edge-plus-row cost reaches the
GPU's share, moved to a multiple of `cacheline_step_u64(row bytes)` so that
no 128-byte line holds both a GPU row and a CPU row of any output. The
calling thread encodes and commits the GPU share, runs the CPU share, then
waits on the shared event. Both halves report non-finite outputs, and the
call returns one merged status.

The GPU share is chosen per operation and shape key. The first four calls
time both sides with GPU timestamps and keep exponential averages of GPU
and CPU throughput (`r_g`, `r_c`) and of GPU launch latency `t_0`. The
share then solves `t_0 + f W / r_g = (1 - f) W / r_c`:

```
f = (W / r_c - t_0) / (W (1 / r_g + 1 / r_c)),  clamped to [0.05, 0.97]
```

`f` changes only when the new value differs by 0.02 or more, and every
64th call recalibrates.

The two sides share one memory system, so a balanced split can still lose
to the GPU alone: the CPU share's reads slow the GPU's. Each window of 64
calls therefore runs the split for its first 4 calls and the GPU alone for
the next 2, keeps an exponential average of the call time of each plan,
and runs the rest of the window on the plan that is at least 3% faster.
`bm_gpu_gnn_set_split(ctx, f)` pins the share for tests and sweeps, and 0
restores the adaptive split.

## 3. Mathematics

**GCN normalization.** `Y = D^{-1/2} A D^{-1/2} X` with unweighted row
degrees, and a factor of 0 where a degree is 0. The factors depend only on
the topology, so they are computed once per graph. The bench graphs are
symmetric (each attachment adds both directions), so row degree equals
column degree.

**Online softmax merge.** For a set of logits `x_k` with values `v_k`,
define the triple `(m, s, a)` with `m = max x_k`, `s = sum exp(x_k - m)`
and `a = sum exp(x_k - m) v_k`. Two disjoint sets merge exactly:

```
m = max(m1, m2)
s = s1 exp(m1 - m) + s2 exp(m2 - m)
a = a1 exp(m1 - m) + a2 exp(m2 - m)
```

Expanding the definitions shows this. The merge is associative and has the
identity `(-inf, 0, 0)`, so hub segments merged in fixed order give the
same `out = a / s` and `lse = m + log s` as one pass over the row. Every
exponent is `<= 0`, so nothing overflows.

**Edge softmax precision.** A thread walks at most 256 edges of a hub
segment, or a whole row of up to 256 edges, times the heads it covers. The
GPU sum uses Kahan compensation anyway: when a new maximum rescales the
running sum, the compensation term is rescaled with it. Segment pairs
merge by the same rule as the GATv2 triples.
`test_hw_gpu_parity` checks rows of up to 70 000 edges against double and
requires every row sum within `1e-5` of 1. The CPU test requires `2e-6`.

**GATv2 backward.** With `z = Q_i + K_j`, `e = <a, LeakyReLU(z)>`,
`alpha = exp(e - lse_i)` and `L = sum_i <dout_i, out_i>`:

```
dL/dalpha_ij = <dout_i, V_j>
dL/de_ij     = alpha_ij (<dout_i, V_j> - delta_i),   delta_i = <dout_i, out_i>
dV_j        += alpha_ij dout_i
dQ_i        += ds_ij a * LeakyReLU'(z)
dK_j        += ds_ij a * LeakyReLU'(z)
da          += ds_ij LeakyReLU(z)
```

Here `ds = dL/de`, and the second line uses
`sum_j alpha_ij <dout_i, V_j> = <dout_i, out_i>`. So the softmax Jacobian
costs one dot product per row (`delta`) and no `[E, H, D]` tensor. Pass 1
walks destination rows for `dQ` and `da`. Pass 2 walks the transposed CSR
for `dK` and `dV`, so every output row has a single writer and no atomics
are used. The tests check this against central finite differences in
double: `rel_l2 < 5e-4`, and in practice 4e-7 to 1e-6.

**SDDMM.** `out[e,h] = scale <Q[i,h], K[j,h]>` with an edge-range split
under HETERO, aligned so the `[E, H]` output rows of the two sides do not
share a 128-byte line.

**Permutation equivariance.** Relabelling nodes by `pi`, with every row
keeping its edge order, permutes every per-node output by `pi` and every
per-edge output by the matching edge map. The forward operations add each
row in an order that depends only on that row's edge order, so
`test_cpu_permutation_equivariance` checks them for bitwise equality. The
backward's `dK`/`dV` sums run in transposed-CSR order, which relabelling
changes, so they are compared at `1e-6`.

## 4. Tests (`tests/test_gnn.m`)

`test_gnn` runs the CPU suite in under a second (label-free). `test_gnn hw`
runs the GPU and HETERO suite in about 5 s (`gnn_hw`, label `hw`). The
graph zoo has Erdős–Rényi graphs, power-law hubs (rows of 256, 257, 300,
513, 1000 and 2600 edges, and rows of 30 000 and 70 000 in the giant-hub
tests), bipartite graphs (300 x 1100), molecular mini-batches, isolated
rows, self-loops, one-node graphs and empty graphs. Every operation is
compared with a pure-double reference at `rel_l2 < 1e-5`.

| Test | What it checks |
|---|---|
| `test_validators`, `test_graph_create_and_stats` | parameter checks, CSR corruption (`row_ptr` order, `col_idx` bound, NULL arrays, 0 dimensions), stats |
| `test_cpu_guards`, `test_cpu_nonfinite_and_range` | aliasing, NaN/Inf/`1e15` inputs, overflow to Inf |
| `test_cpu_spmm_scatter_parity`, `test_cpu_sage_parity` | four aggregations with and without weights, scatter arg indices, `deg == 0` rows |
| `test_cpu_gat_fwd_bwd_parity`, `test_cpu_gat_finite_diff` | attention sums to 1 per row and head; backward against double and central differences |
| `test_cpu_softmax_sddmm_parity`, `test_cpu_layer_parity` | edge softmax, SDDMM, a GCN → SAGE → GATv2 stack with residual and LayerNorm |
| `test_cpu_giant_hub_rows` | 70 000- and 30 000-edge rows at `1e-6` per row |
| `test_cpu_permutation_equivariance`, `test_cpu_determinism`, `test_cpu_4thread_tsan` | exact equivariance, bitwise repeatability, 4 concurrent callers |
| `test_hw_gpu_parity` | every operation on 8 shapes x the zoo, plus a 40 000-node graph with 5 000-, 20 000- and 70 000-edge hubs |
| `test_hw_gat_finite_diff` | GPU and HETERO (split 0.5) backward against central differences |
| `test_hw_summary_codes` | summary words, including an edge count past 2^24; NaN and range on both HETERO sides |
| `test_hw_private_matrix` | private buffers and graphs from one node upward; CPU and HETERO reject them |
| `test_hw_hetero_splits_and_recal` | splits 0.01, 0.99 and 0.5 on a 24 000-node graph, then 66 adaptive calls on two shapes |
| `test_hw_single_cb_chaining_and_canaries` | 8 encoders in one command buffer at offsets 4 and 16, `0xA5` canaries 256 bytes past every output |
| `test_hw_4caller_shared_engine_tsan` | 4 threads on one HETERO engine, then on one GPU engine with the encode path |

Backward against central differences (step `1e-6 max(1, |x|)`, double),
worst `dQ` per case: GPU `4.2e-7`, `9.8e-7`, `6.6e-7`; HETERO `5.3e-7`,
`7.0e-7`, `6.6e-7`.

## 5. CPU, GPU and HETERO, and hub balancing

Each operation at its largest `bm vs` shape on a Barabási–Albert graph:
medians of 9 CPU calls and of 31 GPU and HETERO calls, after 3, 20 and
320 warm-up calls. The plan columns show what HETERO ran on the last
timed call, a split or the GPU alone.

| Operation | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU / HETERO | CPU / HETERO | HETERO plan | GPU rows : CPU rows | GPU edge share | GPU hub segments |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| SpMM GCN | `131072x2097152x128` | 9.476 | 3.600 | 3.498 | 1.029x | 2.709x | split | 86241 : 44831 | 81.1% | 364 |
| GraphSAGE layer | `131072x2097152x128` | 17.976 | 6.647 | 6.592 | 1.008x | 2.727x | GPU alone | 131072 : 0 | 100.0% | 364 |
| GATv2 forward | `65536x1048576x8x32` | 32.162 | 7.754 | 7.738 | 1.002x | 4.157x | GPU alone | 65536 : 0 | 100.0% | 190 |
| GATv2 backward | `32768x524288x8x32` | 107.570 | 8.040 | 8.006 | 1.004x | 13.437x | GPU alone | 32768 : 0 | 100.0% | 96 |
| SDDMM | `131072x4194304x8x32` | 55.148 | 15.860 | 15.152 | 1.047x | 3.640x | split | 87090 : 43982 | 81.5% | 0 |
| edge softmax | `131072x4194304x16` | 7.774 | 2.668 | 2.671 | 0.999x | 2.911x | GPU alone | 131072 : 0 | 100.0% | 1435 |

Hub balancing on the GPU: 131 072 rows and 2 097 152 edges, laid out
three ways. `uniform16` gives every row 16 edges; `onehub_2^20` puts
1 048 576 edges on row 0 and spreads the rest; `ba_m8` is the
Barabási–Albert graph used by `bm vs`. SpMM and SAGE use `F = 128`,
GATv2 forward and SDDMM 8 heads of 32, the softmax 16 heads. Medians
of 31 calls after 5 warm-up calls.

| Operation | uniform16 (ms) | onehub_2^20 (ms) | hub segments | ba_m8 (ms) | max degree (ba_m8) | onehub / uniform | ba / uniform |
|---|---:|---:|---:|---:|---:|---:|---:|
| SpMM GCN | 4.057 | 5.289 | 4096 | 3.587 | 1920 | 1.304x | 0.884x |
| GraphSAGE layer | 7.074 | 8.127 | 4096 | 6.616 | 1920 | 1.149x | 0.935x |
| GATv2 forward | 17.481 | 19.680 | 4096 | 16.598 | 1920 | 1.126x | 0.950x |
| SDDMM | 8.721 | 8.902 | 4096 | 8.248 | 1920 | 1.021x | 0.946x |
| edge softmax | 1.246 | 1.588 | 4096 | 1.342 | 1920 | 1.275x | 1.078x |

## 6. `bm vs` head to head

Each case builds a Barabási–Albert graph: a complete seed of `2m + 1`
nodes, then every new node attaches to `m` distinct earlier nodes chosen in
proportion to degree, and both directions are added. That gives exactly
`E = 2 m N` edges, power-law degrees and hubs of a few thousand edges. The
seed is 130 mixed with `N` and `E`. Both sides get their own copy of the
same inputs. Every output element of both sides is checked against a
pure-double reference: finite, `rel_l2 <= 1e-5` (`1e-4` for the backward),
and every `|error| <= 1e-4` (`1e-3`) of `max(1, max |ref|)`. The base is the
fastest passing candidate of a short timed trial:

- MPSGraph `l1`, `l0`, `exl1`, `exl0` (graph at optimization level 1 and 0,
  and compiled executables at both levels), each waited on a shared event.
  The formulation is the edge-list form graph libraries lower to:
  `gatherWithUpdatesTensor` by `src[E]` / `dst[E]`, elementwise work, and
  `scatterWithUpdatesTensor` / `scatterWithDataTensor` (Add, Max) back to
  rows. Work that would make `[E, H D]` or `[E, F]` tensors runs over edge
  chunks of at most 1 GiB, chained through scatter-with-data. The backward
  uses the same saved-statistics formula as ours. Chunking does not bound
  the GATv2 graphs, whose gathers of every chunk stay alive until the
  scatter chain consumes them, so a GATv2 shape skips MPSGraph
  (`mpsg.skip.mem`) when 0.6 of its whole edge work passes 3 GiB. No brief
  size reaches that; one survey shape does. MPSGraph's CSR sparse
  tensor (`sparseTensorWithType:` + matmul) is not a candidate: on this GPU
  its command buffer never completed even at 4 x 4, and a 65 536-row probe
  held the GPU at 100% until it was killed.
- Accelerate: Sparse BLAS `sparse_matrix_product_dense_float`
  (`accel.sblas`), `SparseMultiply` on a column-major copy (`accel.smul`),
  `cblas_sgemm` for the SAGE transforms, `vvexpf` for the softmax
  exponentials (`+vforce`), `vDSP_dotpr` for SDDMM (`+vdsp`).
- A 10-thread GCD loop (`10c.gcd`) on the same edge-balanced row blocks,
  with all scratch allocated before timing.

Ours runs `BM_GNN_HETERO` for SpMM and SDDMM and `BM_GNN_GPU` for the
others; GATv2 forward computes `out` only (no `lse`, no `alpha`). Times are
medians per call, hot (back to back) and cold (one call after 100 µs idle).
GB/s is the ideal traffic (CSR, inputs once, outputs once) over the
median, and GFLOP/s the arithmetic of section 3 over the median. Load is
the 1-minute load average at the start of the hot and cold runs. Other
jobs shared the machine during these runs; the load column records how
busy it was.

All 24 sizes pass the check on both sides, hot and cold, and ours is
faster at every one: hot ratios run from 1.41x to 8.59x (median 3.90x),
cold from 1.72x to 8.53x (median 3.69x).

### `gnn.hetero.spmm_gcn.f32`

| Shape | Fastest base | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours GB/s | Ours GFLOP/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `65536x1048576x64` | `10c.gcd` | 1.149 | 0.815 | **1.41x** | 1.101 | 0.638 | 1.72x | 46.7 | 164.8 | pass | 3.83/3.83 |
| `65536x1048576x128` | `accel.sblas` | 4.525 | 1.490 | **3.04x** | 3.289 | 1.540 | 2.14x | 48.0 | 180.1 | pass | 3.60/3.60 |
| `131072x2097152x64` | `10c.gcd` | 4.223 | 1.726 | **2.45x** | 4.269 | 1.635 | 2.61x | 44.1 | 155.6 | pass | 3.40/3.40 |
| `131072x2097152x128` | `10c.gcd` | 11.618 | 3.585 | **3.24x** | 11.630 | 3.606 | 3.23x | 39.9 | 149.8 | pass | 3.28/3.28 |

### `gpu.gnn.sage_layer.f32`

| Shape | Fastest base | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours GB/s | Ours GFLOP/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32768x524288x128` | `10c.gcd+sgemm` | 4.193 | 1.353 | **3.10x** | 4.238 | 1.612 | 2.63x | 26.6 | 1668.0 | pass | 5.68/5.47 |
| `65536x1048576x128` | `10c.gcd+sgemm` | 13.912 | 3.049 | **4.56x** | 13.875 | 3.052 | 4.55x | 23.5 | 1480.4 | pass | 5.47/5.19 |
| `65536x1048576x256` | `10c.gcd+sgemm` | 25.816 | 9.644 | **2.68x** | 25.649 | 9.615 | 2.67x | 14.4 | 1826.7 | pass | 5.57/5.57 |
| `131072x2097152x128` | `10c.gcd+sgemm` | 24.651 | 6.604 | **3.73x** | 24.783 | 6.605 | 3.75x | 21.7 | 1366.8 | pass | 4.63/4.63 |

### `gpu.gnn.gatv2_fwd.f32`

| Shape | Fastest base | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours GB/s | Ours GFLOP/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `16384x262144x8x32` | `10c.gcd+vforce` | 5.902 | 1.448 | **4.08x** | 5.506 | 1.515 | 3.63x | 47.1 | 324.4 | pass | 4.15/5.02 |
| `32768x524288x8x32` | `10c.gcd` | 15.995 | 3.462 | **4.62x** | 16.035 | 3.471 | 4.62x | 39.4 | 271.4 | pass | 5.02/4.86 |
| `65536x1048576x4x64` | `10c.gcd+vforce` | 27.812 | 7.770 | **3.58x** | 27.207 | 7.783 | 3.50x | 35.1 | 241.8 | pass | 5.27/5.81 |
| `65536x1048576x8x32` | `10c.gcd` | 39.657 | 7.792 | **5.09x** | 39.579 | 7.767 | 5.10x | 35.0 | 241.2 | pass | 6.10/6.34 |

### `gpu.gnn.gatv2_bwd.f32`

| Shape | Fastest base | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours GB/s | Ours GFLOP/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `8192x131072x8x32` | `10c.gcd` | 6.718 | 1.607 | **4.18x** | 6.437 | 1.637 | 3.93x | 42.6 | 313.2 | pass | 6.47/6.75 |
| `16384x262144x8x32` | `10c.gcd` | 18.894 | 3.557 | **5.31x** | 18.500 | 3.579 | 5.17x | 38.5 | 283.0 | pass | 6.75/7.01 |
| `32768x524288x4x64` | `10c.gcd+vforce` | 39.581 | 8.009 | **4.94x** | 39.450 | 8.032 | 4.91x | 34.1 | 251.4 | pass | 6.98/6.50 |
| `32768x524288x8x32` | `10c.gcd` | 46.417 | 8.072 | **5.75x** | 44.120 | 8.094 | 5.45x | 33.9 | 249.4 | pass | 6.78/6.32 |

### `gnn.hetero.sddmm.f32`

| Shape | Fastest base | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours GB/s | Ours GFLOP/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32768x1048576x8x32` | `10c.gcd+vdsp` | 6.829 | 3.064 | **2.23x** | 8.042 | 2.817 | 2.86x | 34.3 | 175.2 | pass | 3.82/3.67 |
| `65536x2097152x8x32` | `10c.gcd+vdsp` | 22.128 | 7.034 | **3.15x** | 22.107 | 7.020 | 3.15x | 29.9 | 152.7 | pass | 3.67/4.26 |
| `65536x2097152x8x64` | `10c.gcd+vdsp` | 46.464 | 15.097 | **3.08x** | 46.384 | 15.121 | 3.07x | 22.8 | 142.2 | pass | 4.58/4.69 |
| `131072x4194304x8x32` | `10c.gcd+vdsp` | 59.276 | 15.886 | **3.73x** | 59.262 | 15.690 | 3.78x | 26.4 | 135.2 | pass | 5.31/5.47 |

### `gpu.gnn.edge_softmax.f32`

| Shape | Fastest base | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours GB/s | Ours GFLOP/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32768x1048576x8` | `10c.gcd+vforce` | 2.805 | 0.416 | **6.74x** | 2.808 | 0.810 | 3.47x | 161.6 | 100.8 | pass | 7.05/7.05 |
| `65536x2097152x8` | `10c.gcd+vforce` | 5.598 | 0.703 | **7.96x** | 5.596 | 1.423 | 3.93x | 191.3 | 119.3 | pass | 6.64/6.64 |
| `131072x4194304x8` | `10c.gcd+vforce` | 11.187 | 1.303 | **8.59x** | 11.216 | 1.347 | 8.32x | 206.5 | 128.8 | pass | 6.91/7.16 |
| `131072x4194304x16` | `10c.gcd+vforce` | 22.474 | 2.645 | **8.50x** | 22.695 | 2.659 | 8.53x | 203.2 | 126.9 | pass | 6.67/6.29 |

### Verifier integrity

`--corrupt ours` and `--corrupt base` write a NaN into the first output
element before the check; the checker reports any non-finite element as
`rel_l2=inf`. All 12 probes exit 1:

```
gnn.hetero.spmm_gcn.f32 --corrupt ours rc=1
gnn.hetero.spmm_gcn.f32 --corrupt base rc=1
gpu.gnn.sage_layer.f32 --corrupt ours rc=1
gpu.gnn.sage_layer.f32 --corrupt base rc=1
gpu.gnn.gatv2_fwd.f32 --corrupt ours rc=1
gpu.gnn.gatv2_fwd.f32 --corrupt base rc=1
gpu.gnn.gatv2_bwd.f32 --corrupt ours rc=1
gpu.gnn.gatv2_bwd.f32 --corrupt base rc=1
gnn.hetero.sddmm.f32 --corrupt ours rc=1
gnn.hetero.sddmm.f32 --corrupt base rc=1
gpu.gnn.edge_softmax.f32 --corrupt ours rc=1
gpu.gnn.edge_softmax.f32 --corrupt base rc=1
```

The check fields of the two edge-softmax probes at the `--quick` size:

```
--corrupt ours: check=FAIL base[alpha rel_l2=8.55e-08 max=2.48e-07 vs f64 (all 1048576)] ours[alpha rel_l2=inf max=inf vs f64 (all 1048576)]
  bm: vs: 1 result(s) failed the output check
--corrupt base: check=FAIL base[alpha rel_l2=inf max=inf vs f64 (all 1048576)] ours[alpha rel_l2=6.53e-08 max=1.09e-07 vs f64 (all 1048576)]
  bm: vs: 1 result(s) failed the output check
```

## 7. 20-shape random survey (`seed = 130`)

Twenty shapes drawn by Python `random.Random(130)`: four SpMM, four
SAGE and three of each other operation. Every graph is Barabási–Albert
with `m` drawn per operation (`E = 2 m N`); `N`, `F`, `H` and `D` are
drawn from ranges that keep each case under 6 GiB (SDDMM and softmax
redraw when `E H` passes 32 Mi or 64 Mi). Each row is one
`bm vs <case> --size <shape>` run; peak is the process footprint from
`/usr/bin/time -l`. Times are hot medians.

| Case | Shape | Fastest base | Base (ms) | Ours (ms) | Ratio | Check | Peak (GB) |
|---|---|---|---:|---:|---:|---|---:|
| `gnn.hetero.spmm_gcn.f32` | `88128x2820096x64` | `10c.gcd` | 3.810 | 1.556 | **2.45x** | pass | 2.05 |
| `gnn.hetero.spmm_gcn.f32` | `122828x3930496x192` | `10c.gcd` | 32.766 | 10.178 | **3.22x** | pass | 5.74 |
| `gnn.hetero.spmm_gcn.f32` | `80146x641168x64` | `10c.gcd` | 0.934 | 0.680 | **1.37x** | pass | 1.11 |
| `gnn.hetero.spmm_gcn.f32` | `51458x1234992x48` | `10c.gcd` | 0.786 | 0.729 | **1.08x** | pass | 1.25 |
| `gpu.gnn.sage_layer.f32` | `60518x1936576x160` | `10c.gcd+sgemm` | 22.316 | 5.340 | **4.18x** | pass | 2.18 |
| `gpu.gnn.sage_layer.f32` | `103852x3323264x32` | `10c.gcd+sgemm` | 4.248 | 0.991 | **4.28x** | pass | 1.34 |
| `gpu.gnn.sage_layer.f32` | `89184x2853888x256` | `accel.sblas+sgemm` | 53.382 | 17.740 | **3.01x** | pass | 3.93 |
| `gpu.gnn.sage_layer.f32` | `43451x695216x32` | `10c.gcd+sgemm` | 1.320 | 0.540 | **2.44x** | pass | 0.46 |
| `gpu.gnn.gatv2_fwd.f32` | `35140x281120x4x32` | `10c.gcd` | 3.756 | 0.970 | **3.87x** | pass | 1.81 |
| `gpu.gnn.gatv2_fwd.f32` | `9807x313824x8x64` | `10c.gcd` | 10.343 | 3.898 | **2.65x** | pass | 3.39 |
| `gpu.gnn.gatv2_fwd.f32` | `30306x484896x8x64` | `10c.gcd+vforce` | 22.576 | 7.541 | **2.99x** | pass | 4.91 |
| `gpu.gnn.gatv2_bwd.f32` | `6646x212672x2x64` | `10c.gcd` | 5.347 | 0.850 | **6.29x** | pass | 1.91 |
| `gpu.gnn.gatv2_bwd.f32` | `29642x948544x8x64` | `10c.gcd` | 113.976 | 28.588 | **3.99x** | pass | 1.63 |
| `gpu.gnn.gatv2_bwd.f32` | `24855x198840x8x64` | `10c.gcd` | 28.104 | 7.913 | **3.55x** | pass | 4.65 |
| `gnn.hetero.sddmm.f32` | `32981x1055392x8x16` | `10c.gcd` | 2.414 | 1.198 | **2.01x** | pass | 2.63 |
| `gnn.hetero.sddmm.f32` | `36303x290424x1x128` | `10c.gcd+vdsp` | 0.604 | 0.454 | **1.33x** | pass | 1.15 |
| `gnn.hetero.sddmm.f32` | `117457x1879312x1x64` | `10c.gcd+vdsp` | 2.924 | 1.594 | **1.83x** | pass | 2.35 |
| `gpu.gnn.edge_softmax.f32` | `115250x3688000x2` | `10c.gcd+vforce` | 2.443 | 0.503 | **4.85x** | pass | 0.61 |
| `gpu.gnn.edge_softmax.f32` | `36257x580112x1` | `10c.gcd+vforce` | 0.267 | 0.463 | **0.58x** | pass | 0.17 |
| `gpu.gnn.edge_softmax.f32` | `49608x793728x12` | `10c.gcd+vforce` | 3.274 | 1.208 | **2.71x** | pass | 0.62 |

20 of 20 pass the check on both sides, and ours is faster in 19 of 20. Ratio min 0.58x, median 2.85x, max 6.29x. The largest peak footprint is 5.74 GB.

The loss is the smallest edge-softmax shape, 580 112 single-head edges.
One such call alone in a command buffer spends 324 µs on the GPU, while 20
of them encoded into one command buffer take 87 µs each, and the largest
`bm vs` softmax shape costs about 300 µs either way. A lone small call
pays the GPU's start-up, and the 10-thread vForce loop finishes in 267 µs.

## 8. 30-second holds

Each operation runs back to back for 30 seconds at its largest shape
(HETERO for SpMM and SDDMM, GPU for the rest), after 3 warm-up calls.
Early and late are the median call times of the first and last 5
seconds; retention is early over late, so 100% means no slowdown.

| Workload | Shape | Mode | Calls in 30 s | Early 5 s (ms) | Late 5 s (ms) | Median (ms) | Retention | GFLOP/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SpMM GCN | `131072x2097152x128` | HETERO | 8551 | 3.554 | 3.447 | 3.457 | 103.1% | 155.3 |
| GraphSAGE layer | `131072x2097152x128` | GPU | 4513 | 6.640 | 6.634 | 6.636 | 100.1% | 1334.8 |
| GATv2 forward | `65536x1048576x8x32` | GPU | 3852 | 7.785 | 7.783 | 7.781 | 100.0% | 241.5 |
| GATv2 backward | `32768x524288x8x32` | GPU | 3711 | 8.062 | 8.056 | 8.059 | 100.1% | 249.8 |
| SDDMM | `131072x4194304x8x32` | HETERO | 1928 | 15.809 | 15.248 | 15.613 | 103.7% | 137.5 |
| edge softmax | `131072x4194304x16` | GPU | 11200 | 2.673 | 2.670 | 2.671 | 100.1% | 125.6 |

## 9. Limits

- A HETERO layer stack runs as one GPU command buffer, because splitting
  between layers would force a full synchronization per layer.
- The backward's pass 2 (sources) does not segment hub columns. A source
  with tens of thousands of out-edges runs as one work item.
- The HETERO CPU share of SAGE calls `bm_sme_sgemm`, which packs its
  operand into memory it allocates.
- The synchronous and encode calls need non-nil buffers even when `E = 0`.
  SDDMM with `E = 0` returns `BM_OK` without touching the device.
