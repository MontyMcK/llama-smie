# Vulkan in-graph MoE cache (b13526-vkmoe)

Port of llama.cpp's CUDA-only "lookup within the graph" MoE cache path to ggml-vulkan, for Mistral 5 Nano
(nemochonk, 512 experts, 10 used, 28 MoE layers) on the RX 9070 XT with the experts in RAM.

## What changed

Before (live b13526): every decode graph has 3 scheduler splits per MoE layer: Vulkan up to the slot map,
host lookup in the copy callback, CPU computes its 95% share of the misses, Vulkan continues. Each split is a full
GPU->host->GPU sync, and the cache hits are computed only after the CPU finished.

Now: one Vulkan graph per ubatch of <= 8 tokens. Per MoE layer:

1. `ggml_internal_cache_assign` (shader `moe_cache_assign.comp`, one workgroup): the cache lookup and LRU update
   on the GPU, incl. the CPU-share decision (`--moe-cache-cpu-share`).
2. `ggml_internal_cache_fill` x3 (gate/up/down): the GPU copies the fill list (slot, expert) to pinned memory;
   the submission signals a timeline semaphore.
3. `ggml_internal_cache_book` (shader `moe_cache_book.comp`): the rest of the LRU bookkeeping.
4. `ggml_internal_host_call`: the GPU copies host_ids, the selected experts and the layer input to the pinned
   host-part memory; the submission signals the semaphore. The batch is submitted at once (eager).
5. The cache hits (pass 1) are recorded and submitted.
6. Before pass 2 (the copied misses) is recorded, the host waits for the semaphore and memcpys the missing expert
   rows from the (mmap'd) host experts straight into the cache bank (host-visible VRAM via ReBAR), or through a
   pinned staging buffer + vkCmdCopyBuffer when the bank is not host-visible.
7. Before `ggml_internal_host_add` is recorded, the host runs `serve()` (the CPU share of the misses, the
   CPU-part graph of llama-moe-cache) while the GPU computes passes 1 and 2, then records the ticket and
   `moe_host_add.comp` (adds the CPU rows).

So the CPU share overlaps the GPU hits, and the scheduler's split/sync/copy machinery is gone. There is still one
host wait per layer (the CPU needs the layer input), done by spinning on the timeline semaphore counter.

The device never reads the host experts directly: the fill is host-driven (memcpy + vkCmdCopyBuffer from a
pinned staging buffer), so mmap'd experts (`-lm auto`) work and nothing big is pinned or imported (GTT on this
card is 31 GiB; 50 GiB of experts cannot be pinned, which is why `-lm none` died before).

## Files

(see the final report for line counts)

- `ggml/src/ggml-vulkan/ggml-vulkan-types.h`: pipelines, `vk_moe_state` (semaphore, readback/staging buffers, pending fills/calls).
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: helpers (`ggml_vk_moe_*`), the five ops, supports_op/build_graph cases,
  graph_compute hooks (`ggml_vk_moe_before`, `ggml_vk_moe_finish`, `moe_flush`), graph replay off for such graphs,
  reg proc address `ggml_backend_internal_cache_fill_pageable`.
- `ggml/src/ggml-vulkan/vulkan-shaders/moe_cache*.comp|glsl`, `moe_host_add.comp`, vulkan-shaders-gen.cpp entries.
- `src/llama-moe-cache.cpp` `supports_in_graph()`: experts in any host buffer are accepted when the backend
  exposes `ggml_backend_internal_cache_fill_pageable` (CUDA does not, so CUDA is unchanged).

## Env vars

- `LLAMA_MOE_CACHE_IN_GRAPH=0` : old host lookup (as before; the A/B switch).
- `GGML_VK_MOE_SPIN_US` (default 2000): how long the host spins on the semaphore before a blocking wait.
- `GGML_VK_MOE_STAGING_MIB` (default 64): pinned staging for expert uploads when the cache bank is not host-visible
  (rows larger than it go in pieces). With ReBAR (this card) the host memcpys the missing rows straight into the
  VRAM cache bank and staging is not allocated.
- `GGML_VK_MOE_FILL_STAGING=1`: force the staging path even with ReBAR (A/B, debugging).
- `GGML_VK_DISABLE_GRAPH_REPLAY` unaffected; replay is off automatically for graphs with these ops.

## Load mode

`-lm auto` (the default, mmap'd experts) is the one to use: nothing is pinned or imported. `-lm mmap` also works.
`-lm none` works only for models whose experts fit in GTT (31 GiB here), so NOT for Nano.

## What was verified without the GPU

- Builds clean (`llama-server`, `test-moe-cache-ops`), no warnings in the new code.
- `test-moe-cache-ops` on lavapipe (Mesa's CPU Vulkan driver; `VK_DRIVER_FILES=.../lvp_icd.x86_64.json`):
  24/24 pass (5 fill, 9 cache, 6 cache-with-share, 4 host-call cases; bit-exact vs the host reference), also with
  `GGML_VK_MOE_FILL_STAGING=1 GGML_VK_MOE_STAGING_MIB=1` (staging path, chunked).
- End-to-end on lavapipe (`docs/smie/e2e/e2e.cpp`, a tiny qwen3moe with experts on the CPU, 2 MiB cache, ubatches of
  1-8 tokens, logits vs a CPU-only context): the in-graph path is active ("look up and fill the cache within the
  graph, the CPU computes its share..."), hit/miss/CPU counts are identical to the old host lookup (238/250/116 at
  share 0.5), the logits error equals the old path's (NMSE 1.2e-4 both ways, lavapipe float noise), and decode graphs
  go from 11 scheduler splits (4 layers) to 1 Vulkan split.
- Helpers also ran assign and book bit-exact on lavapipe against the host reference over thousands of steps,
  including Nano-like shapes (512 experts, 10 used, 1/4/8 tokens, shares).

## Test commands (GPU free, in this order)

```bash
B=build-vk/bin
cd $B
# 1. op tests on the 9070 XT (a few MB of VRAM). Expect "25 passed, 0 failed" (24 + the "borrow" tiny-model case).
env -u LD_LIBRARY_PATH ./test-moe-cache-ops
# 2. same with the staging fill path forced
env -u LD_LIBRARY_PATH GGML_VK_MOE_FILL_STAGING=1 ./test-moe-cache-ops
# 3. tiny end-to-end model on the GPU (expect "worst NMSE ... OK" or ~1e-4, and "within the graph" in the log)
env -u LD_LIBRARY_PATH ./e2e 0.95 2>&1 | grep -E "within the graph|llama_moe_cache:|NMSE"
```

4. The server, same arguments as the live unit minus speculation first (compare with the 31.7 tok/s plain figure),
   on port 8091:

```bash
cd build-vk/bin
env -u LD_LIBRARY_PATH ./llama-server \
    --model Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf --alias mistral-5-nano \
    --device Vulkan0 -ngl 99 -ot exps=CPU --moe-cache-mib 4600 --moe-cache-cpu-share 0.95 \
    -t 8 -C 0x3CF --cpu-strict 1 --poll 100 \
    --host 127.0.0.1 --port 8091 --ctx-size 131072 -ctk q8_0 -ctv q8_0 --parallel 1 \
    --flash-attn on --cache-ram 2048 --jinja --no-webui-mcp-proxy 2>&1 | tee vkmoe-server.log
```

   - A/B: the same with `LLAMA_MOE_CACHE_IN_GRAPH=0` in front (old host lookup, same binary).
   - Split check: add `GGML_SCHED_DEBUG=2` and `-v` for one short request; decode graphs should show ~1-2 splits
     instead of 86.
   - Then with speculation: append the live unit's `--spec-type ngram-simple,draft-mtp ... --spec-draft-n-max 2` flags
     (3-token verify ubatches are <= 8, so they use the in-graph path too).

## What to expect in the log

- `init_dev: 28 layers: ubatches of up to N tokens look up and fill the cache within the graph, the CPU computes its
  share of the misses while the graph runs if the threads leave 2 CPUs free` (N = 8, or less if the cache has fewer
  than 8*10 slots per group). If this line is missing, the in-graph path is off (check the `-t`/CPU-count rule
  below, `-lm`, or an eval callback).
- `impl: Vulkan0 MoE cache size = ... 95% of the misses on the CPU`.
- At exit: `llama_moe_cache: ubatch <= 8: hits = ..., misses = ... (X on the CPU) ...`. X > 0 means serve() ran
  inside the graph.
- No `ggml_vulkan: MoE cache fill: ... staging buffer` line with ReBAR (only when the bank is not host-visible).

## Risks / open points

- Untested on RADV/9070 XT. The CRF uses `precise fma`. It should be fused on ACO; test 1 checks crf bit for bit.
- The wait remains: each layer's host part needs the layer input, so there is still one GPU->host->GPU hand-off
  per MoE layer (now about 2-3 vkQueueSubmits and a spin on the timeline semaphore, with no scheduler copies). The gain
  comes from overlapping the CPU share with the GPU's cache hits and from dropping the split machinery. It is not
  measured yet.
- After serve() returns, the GPU idles until the host records host_add and the next nodes and the next flush comes.
  If profiles show this, submit the first few batches after a serve smaller (see the host helper's PATCH.md §3.2), or
  move to the async worker-thread design (PATCH.md §4).
- The CPU-share threadpool of llama-moe-cache (`hp`) is created without a CPU mask, so `-C 0x3CF --cpu-strict 1`
  does not apply to the 8 threads that compute the misses in-graph. Pinning it is a llama-side follow-up.
- `host_threads_spare`: the CPU share runs in-graph only if `-t + 2 <= nproc` (8 + 2 <= 24 here). CUDA needs this for
  its spinning runtime thread; Vulkan does not, so it could be relaxed later.
- Misses are memcpy'd from the mmap on one thread. Experts not in the page cache fault from disk (cold tail; about 46
  GB of experts vs about 41 GiB available). During warm-up (empty cache) a layer can copy about 35 MB.
- GGML_VK_PERF_LOGGER together with these graphs is untested (it asserts an open command buffer at the end of the
  graph).
- Graph capture/replay is off for graphs with these ops (by design, they need the host).

## Files

- Full diff vs b13526: `vkmoe.diff` (in this dir), +1656/-2 lines in 9 files (ggml-vulkan.cpp +1062, types.h +50,
  push-constants.h +20, 4 new shaders 516 lines, shader gen +4, llama-moe-cache.cpp +6/-2).
- Helper notes: `../b13526-vk-{assign,book,fill,host}/PATCH.md`. Shared interface: `INTERFACE.md`.

## Update 21 Dec: speed work merged (overlap, GPU kernels, per-token overhead, CPU kernels)

Tree: this dir, binaries in `build-vk/bin`. Full diff vs b13526: `vkmoe-final.diff` (28 files, +3915/-117).

### Lead changes (overlap / pipelining)
- `expert_skip` early-out in `mul_mat_vec.comp` / `mul_mat_vecq.comp`: a MUL_MAT_ID slot with id -1 reads no weights
  (before: it computed expert 0 and zeroed the row; the two-pass lookup ran 20 slots per layer instead of ~6).
- `ggml_vk_moe_hoist` (graph_optimize, `GGML_VK_MOE_HOIST`, default on, window `GGML_VK_MOE_HOIST_WINDOW`=384):
  nodes after each `host_add` that do not depend on it (shared expert, attention, in-place KV/state writes that no
  remaining node touches) move before it, so the device computes them while the host serves.
- NemoChonk (`src/models/nemochonk.cpp`, `LLAMA_NEMOCHONK_MOE_EARLY`, default on): the routed experts read the
  shortcut, which is read before the attention, so they are built before it (`build_moe_routed` / `build_moe_shared`).
- `GGML_VK_MOE_ASYNC=1` (default off; keep off with replay): host calls on a worker thread. Do not combine with
  `LLAMA_MOE_CACHE_SHARED_TP=1` (7 tok/s).
- `GGML_VK_MOE_RAMP=n` (default off): small submits after a serve. No gain measured.
- `LLAMA_MOE_CACHE_SHARED_TP=1`, `LLAMA_MOE_CACHE_CPUMASK=0x..`, `LLAMA_MOE_CACHE_POLL`: serve() thread pool options.
  Neutral; the fused CPU kernel uses its own OpenMP region anyway.
- Profiler `GGML_VK_MOE_PROF=N` (per graph: record/submit/wait/serve/fill/sync, GPU busy/idle by batch kind via
  timestamp queries, serve GB/s). The Vulkan perf logger now works with these graphs.
### Merged specialist patches
- GPU kernels: NemoChonk hyper-connection via hc_pre/hc_post + fused HC kernels (`LLAMA_NEMOCHONK_HC_MATMUL=1` = old graph).
- Overhead: MoE graph replay (`GGML_VK_MOE_REPLAY`, default on) and lift (`GGML_VK_MOE_LIFT`, default on).
- CPU kernels: AVX-512 MXFP4 fused CPU share (`LLAMA_MOE_CACHE_FUSED=0` / `GGML_MXFP4_MMID=0` to turn off).

See the final report for the measured numbers and the KLD check.
