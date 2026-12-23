# llama-SMIE: Space Monkeys Inference Engine

A llama.cpp fork tuned for one machine: an RX 9070 XT (16 GB, RADV Vulkan) and a Ryzen 9 9900X with 62 GB of DDR5. Its
first target is Mistral 5 Nano 95B-A7B (the `nemochonk` architecture: 512 experts, 10 used, 28 MoE layers, MXFP4 experts
in RAM, Q8_0 dense layers on the GPU).

Based on llama.cpp b13526 (upstream commit `d2413ce`, MIT licence, see `LICENSE`), plus our need_n_rs_seq fix for
ngram drafters (filed upstream as ggml-org/llama.cpp#35291).

## Result (21 Dec 2026)

Mistral 5 Nano, 3 x 600-token generations after a 300-token warm-up, same window, run order alternated:

| build | tok/s |
|---|---|
| stock b13526, no speculation | 32.5-33.8 |
| stock b13526 + ngram + MTP draft (the old live setup) | 36.6-37.1 |
| **S.M.I.E, no speculation** | **56.7-57.9** |

Speculation is now slower than plain decoding (ngram 53, MTP n-max 1 54, ngram+MTP 50), so it's off.

Update (21 Dec, evening): **63.4-63.7 tok/s** live on the same machine, see [smie65](#smie65-21-dec-2026-evening).

Quality against stock (llama-perplexity --kl-divergence, 24 x 512 tokens): mean KLD 0.0025, top token the same 97.9% of
the time, PPL +0.12% +-0.13%. That is the same drift as changing only stock's `--moe-cache-mib` (KLD 0.0023), i.e.
float reordering at the model's router near-ties, not a quality loss.

## What's different from stock

1. **In-graph MoE cache on Vulkan** (port of llama.cpp's CUDA-only path): cache lookup, LRU and fills on the GPU, the
   CPU's share of the misses served from pinned memory under timeline semaphores. One Vulkan graph per small ubatch
   instead of 3 scheduler splits per MoE layer. Notes: [VULKAN-MOE-INGRAPH.md](VULKAN-MOE-INGRAPH.md).
2. **Overlap:** the routed experts are built before attention (early MoE), the hoist runs independent nodes during the
   CPU serve, and LIFT moves each MoE layer's router/fills/host_call ahead of its attention/GDP.
3. **Graph replay for MoE graphs:** captured command buffers plus the host steps between them are resubmitted with
   remapped timeline values (record time 2.3 ms -> 0.1 ms per token). The replay check keys on a unique id per
   VkBuffer, so a reallocated compute buffer never matches an old capture (fix1, 21 Dec).
4. **Fused hyper-connection kernels for nemochonk:** `hc_pre+rms_norm+mul` and `hc_post+hc_pre+rms_norm+mul`, the HC
   streams through the dsv4 HC ops (3 streams, shared weights). Barrier groups per token 1206 -> 949.
5. **Zen 5 CPU experts:** AVX-512 MXFP4 x Q8_0 rows kernel with prefetch, and the whole up/scale/tanh/scale/relu
   clamp/sqr/down chain fused into one OpenMP region (`ggml/src/ggml-cpu/mxfp4-mmid.cpp`). Bit-exact.
6. **expert_skip early-out:** a skipped MUL_MAT_ID slot no longer reads expert 0.

The change set is the commits on top of tag b13526 in this repo (the first snapshot, then smie65).

## Build

```sh
cmake -B build-vk -DGGML_VULKAN=ON -DGGML_NATIVE=ON
cmake --build build-vk -j --target llama-server llama-perplexity
```

## Run (the live flags)

```sh
llama-server --model Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf --alias mistral-5-nano \
  --device Vulkan0 -ngl 99 -ot exps=CPU --moe-cache-mib 6800 --moe-cache-cpu-share 0.95 \
  -t 8 -C 0x3CF --cpu-strict 1 --poll 100 --ctx-size 131072 -ctk q8_0 -ctv q8_0 \
  --parallel 1 --flash-attn on --cache-ram 2048 --jinja
```

`-C 0x3CF` = 4 + 4 threads over both CCDs of the 9900X. `--moe-cache-mib 6800` peaks at about 15.3 GB of VRAM with a
desktop running; 6200 (about 58.8 tok/s) leaves more room.

## Switches (environment, all default on unless noted)

| variable | what |
|---|---|
| `LLAMA_MOE_CACHE_IN_GRAPH=0` | back to the stock split path |
| `GGML_VK_MOE_REPLAY=0` | no MoE graph replay |
| `GGML_VK_MOE_LIFT=0` | no LIFT reordering (`GGML_VK_MOE_LIFT_LOG=1` logs it per layer) |
| `GGML_VK_MOE_ASYNC=1` | async serve (off; never with replay) |
| `LLAMA_NEMOCHONK_HC_MATMUL=1` | the old HC graph (matmuls) |
| `GGML_VK_DISABLE_HC_PRE_NORM_FUSION`, `GGML_VK_DISABLE_HC_POST_PRE_FUSION` | the HC fusions off |
| `GGML_MXFP4_MMID=0`, `LLAMA_MOE_CACHE_FUSED=0` | CPU kernel / fused CPU chain off |
| `GGML_VK_MOE_PROF=N` | per-token profile every N tokens |
| `GGML_VK_GRAPH_LOOKAHEAD` | graph_optimize lookahead (default 20) |
| `GGML_VK_MOE_SINK=0` | no sink of the copied-miss pass (smie65) |
| `LLAMA_MOE_CACHE_MISS_LATE=0` | copied-miss pass back before the host_add (smie65) |
| `SMIE_SPEC_PROF=N` | server: per-step draft / decode+sync / process ms of speculative decoding (off) |
| `GGML_VK_PERF_NAMES=1`, `GGML_VK_MOE_PROG_DUMP`, `GGML_VK_MOE_FILL_DUMP`, `GGML_VK_MOE_LIFT_DUMP`, `GGML_VK_MOE_SINK_LOG` | debug dumps (off) |
| `GGML_VK_MOE_LIFT_CHAIN`, `GGML_VK_MXFP4_MMVQ`, `GGML_VK_MXFP4_ID_RM`, `GGML_VK_Q8_TALL_RM`, `GGML_VK_MOE_HOST_SEM` | rejected experiments, off (see smie65) |
| `GGML_VK_MOE_HOST_WAIT=1` | **wrong results, never enable** (see smie65) |

## smie65 (21 Dec 2026, evening)

Target 65 tok/s. Reached 60-63.7 with correct output; 65 only with a wrong build (below).

| change | default | measured (same window, 3 x 600 tokens) | output |
|---|---|---|---|
| `--moe-cache-mib` 4600 -> 6800 (flag) | live flag | 57.2/56.4 -> 60.5/60.1 | KLD 0.00211 vs stock (4600: 0.00211) |
| **sink**: the pass over the copied misses moves to just before the host_add, so the cached-expert pass and attention are submitted before the host waits for the fill lists | on | 60.0 -> 60.9 | bit-exact (greedy 400/400) |
| **miss-late**: the copied-miss pass is added after the host_add (each expert row comes from exactly one of cached / host / copied, so the sum is unchanged); 115 -> 88 submits per token | on | with sink 60.2/60.0 vs 58.7 at the same cache size | bit-exact (greedy 400/400) |
| assign shader: the selected experts' scores read once into shared memory | on | below noise | bit-exact |

Live check after the switch (1000-token story prompt, the one in the demo video): 63.37 / 63.67 tok/s, was 57.9.
Quality: greedy 400 tokens with top-5 logprobs identical to fix1 (logprob difference 0); KLD 0.002109 vs stock on the
1-token decode path, PPL ratio 1.0015 +- 0.0013; test-backend-ops 24/24 cache ops and 20/20 MXFP4 MUL_MAT_ID cases.
Stress: 41 turns up to 35,642 prompt tokens plus fresh prompts up to 26,829: no assert, no device lost.

**The wall at 16.6 ms per token:** per MoE layer the GPU runs about 15 small dependent dispatches (90-120 us), then the
host copies the misses (~20 us) and runs the CPU experts (~190 us) before it submits the next batch. The GPU sits idle
40-55 us per layer waiting for that submit: 1.1-1.5 ms per token, the gap between 60 and 65.

**Ruled out:**
- Speculation. MTP acceptance is 64% at n-max 1 (Project Maya's built-in drafter: 63%), but a 2-token verify costs
  24.6-28 ms against 17.2 ms for one token: the CPU expert work doubles, the cache assign goes 21 -> 73 us per layer,
  and the expert mat-vecs scale with the union of experts. Replay does cover the 2-token shape. MTP n-max 1: 52.2 vs
  53.9-54.9 without.
- Pre-submitting the next batch and letting the GPU poll a word in host memory (`GGML_VK_MOE_HOST_WAIT=1`):
  65.3-66.1 tok/s, but the tokens diverge from fix1 at token 13 and a cache-op test fails, because the GPU sees the
  host's writes stale within one submission on RADV/gfx12. Correct variants were slower: acquire-atomic polling 12-13,
  host-signalled timeline semaphore (`GGML_VK_MOE_HOST_SEM=1`) 47-51, host-set VkEvent hung the compute ring (the
  kernel reset only that ring).
- Keeping the top-k MoE chain whole so it fuses (`GGML_VK_MOE_LIFT_CHAIN=1`): 51 vs 57.5 (the host_call loses its
  early slot). q8_1 activations for the expert up-projection: about -1.8. Rows per workgroup for the expert and
  output-head mat-vecs: no gain. `--moe-cache-cpu-share 0.97`: same as 0.95.

**Next lead:** shorten the dispatch chain itself (fuse the fills into the assign; fuse host_add, the weighting and the
sum), estimated +2.5 tok/s. Prefill was untouched here; it is now 3.7-3.9x faster, see [Fast prefill](#fast-prefill--post-prefill-vram-no-drop-23-dec-2026) below.

## Fast prefill + post-prefill VRAM no-drop (23 Dec 2026)

Two fixes ship together as `b13526-fast` (= smie65 + `vramfix.diff` + `prefill.diff`; the diffs touch disjoint files).
Live on the one machine since 23 Dec.

### 1. Post-prefill VRAM realloc / GTT-spill fix (vramfix)

After any long prefill, decode used to drop from about 63 tok/s to about 50 and stay there. Cause: at the first real
prefill ggml-alloc reallocated the device compute buffer while VRAM was nearly full; the driver freed the old buffer
lazily, so the new one landed in GTT (system memory) and every later decode step then ran partly from there.

Fix: pad each device compute-buffer chunk at reserve (a sixteenth plus a 64 MiB step, capped at the buffer type's
maximum; host buffers exempt), so the startup reserve already holds the worst case, and if a chunk is ever undersized,
grow only that chunk instead of reallocating the whole buffer. `GGML_GALLOC_PAD_MIB` (default 64, 0 = off);
`GGML_GALLOC_GROW_ALL=1` restores the old all-realloc behaviour; `GGML_VK_STAGING_MAX_MIB` (default 64) splits large
unpinned host copies so the host-visible staging buffer stays small.

A/B, same window, 3.2K-token prefill then decode (measured 22 Dec):

| build | decode before prefill | decode after prefill | compute-buffer reallocs | GTT delta |
|---|---|---|---|---|
| smie65 (old) | 64.1 tok/s | 50.4 / 52.4 (dropped) | 1 (973.5 MiB != 1096) | +1127 MiB |
| b13526-fast | 64.0 tok/s | 62.5 / 64.9 (held) | 0 | +79 MiB |

### 2. Fast prefill (staged pinned uploads + prefetch + attention-in-blocks + bigger ubatch)

For a prefill ubatch over 32 tokens the MoE cache lookup is bypassed and every expert the ubatch uses is uploaded to the
GPU (about 35 GiB per ubatch from about 64 tokens on). ggml-vulkan did that upload as one single-threaded memcpy into
one staging buffer, then submit and wait, the GPU idle meanwhile, so each 512 tokens cost one full expert sweep at any
context depth. Four changes:

- **Staged pinned uploads** (`moe_cache_reader` staged mode): 8 worker threads copy the experts from the mmap into a
  ring of 24 pinned 8 MiB slots, each DMA'd as it fills. `LLAMA_MOE_CACHE_STAGED` (on), `_STAGE_THREADS` / `_STAGE_MIB`
  / `_STAGE_SLOTS`.
- **Prefetch**: while the GPU computes, the workers copy the head (512 MiB) of the next upload, in the order learned
  from the previous graph. `LLAMA_MOE_CACHE_PREFETCH_MIB` (default 512, 0 = off).
- **Attention in blocks of 512 queries** (nemochonk): the indexer, top-k mask and flash attention of a large ubatch run
  in 512-query blocks, so their [n_kv, n_tokens] tensors stay small and the ub2048 compute buffer is 1880 MiB instead of
  2864. Bit-exact per block (every query sees the same keys and the same mask). `SMIE_ATTN_SUB` (default 512, 0 = off).
- **`-b 2048 -ub 2048`** (flag): one expert sweep per 2048 tokens instead of per 512.

Prefill, clean window (measured 21 Dec; under a disk-busy window the same build did 304 / 341 / 346):

| prompt | live smie65 | b13526-fast -ub 2048 | speedup |
|---|---|---|---|
| 6.5K | 137 tok/s | 511 | 3.7x |
| 33K | 144 tok/s | 571 | 3.9x |

Live sanity after the 23 Dec swap: 516 tok/s on a 9.1K-token prompt.

### Decode is unchanged, quality is identical

Decode nanobench, 3 x 400-600 tokens (measured): smie65 62.4 tok/s, b13526-fast -ub 2048 62.5. No regression from the
merge or the bigger ubatch.

Quality gate, llama-perplexity --kl-divergence, 4 x 4096, base = smie65 at ub512:

| compare | mean KLD | 99% KLD | same top token | PPL ratio |
|---|---|---|---|---|
| b13526-fast ub2048 vs base | 0.000375 | 0.0077 | 99.79% | 1.000135 |
| b13526-fast ub512 vs base (noise floor) | 0.000000 | 0.00001 | 100.00% | 1.000000 |

The bigger ubatch is quality-identical to the live engine: the ub2048 path diverges only in matmul-batch float noise,
and greedy at ub512 is bit-exact (400/400, max logprob difference 0). test-moe-cache-ops 24/24; test-backend-ops
MUL_MAT_ID / TOP_K / FLASH_ATTN_EXT OK; test-alloc 39/39 (both the partial-grow and the GGML_GALLOC_GROW_ALL paths).
Stress: 41 turns up to 35,642 prompt tokens plus fresh prompts up to 30K, no assert, no device lost.

### Live flags

Same as smie65 plus `-b 2048 -ub 2048`. The ub2048 compute buffer is about 780 MiB bigger, so with cache 6800 the card
has only about 300 MiB free at peak; the live unit runs `--moe-cache-mib 6200` for headroom next to the desktop (costs
about 1 tok/s decode). cache 6800 is fine on a machine with the GPU to itself.


## Loading F16 hyper-connection mixes (23 Dec 2026)

Some nemochonk quants (an abliterated 95B-A7B build among them) store the 72 tiny 3x3 `hc_attn_mix` /
`hc_ffn_mix` matrices as F16; every other hyper-connection vector stays F32. The mix feeds
`ggml_dsv4_hc_post` as its `comb` input, and the fused f32 kernel (CPU and the Vulkan `dsv4_hc_post_f32`
shader) asserts `comb` is F32, so loading such a model aborted inside `ggml_dsv4_hc_post` at graph build.

Fix (one line in `src/models/nemochonk.cpp`): upcast the mix to F32 at graph build with `ggml_cast`
(Vulkan runs it as a CPY F16 -> F32, which `supports_op` allows) only when it is not already F32. F16 ->
F32 is exact, so the fused kernel sees the same values an F32-stored mix would give; F32 mixes pass
through untouched; the hot kernel is unchanged; and any future F16 model loads.

Gate (llama-perplexity --kl-divergence, 4 x 4096, base = stock b13526 with identical flags both sides,
abliterated model):

| compare | mean KLD | same top token | PPL ratio |
|---|---|---|---|
| S.M.I.E ub512 vs stock | 0.000385 | 99.79% | 0.999994 |
| S.M.I.E ub2048 vs stock | 0.000380 | 99.84% | 1.000076 |

So the engine computes the F16-mix model the same as stock. It loads, generates coherently, and the
new HC graph / replay / fusions all run (graphs reused = 2484 over the run). Decode on that abliterated
model is ~51 tok/s steady against ~62 on the F32-mix model: that gap is **not** the cast (replay is
intact) but the model's own routing, its MoE cache hit rate is only 64% at 6800 MiB, so about 43 GB of
experts stream from RAM over the run. The abliteration spreads expert selection and costs cache
locality; the F16 -> F32 cast itself is free.

## Known limits and next leads

- The model (51 GB) is bigger than the free page cache, so 2-5 expert pages per token still come from disk.
- The 2.7 ms tail after the last MoE layer (2 dense layers + the 855 MB Q8_0 LM head) is untouched.
- Per-token small buffers may be fetched from host memory over PCIe (GPU busy rises when the CPU pulls bandwidth).
- CUDA's `supports_op` rejects the shared-weight HC form; only Vulkan and CPU run the new HC graph.
