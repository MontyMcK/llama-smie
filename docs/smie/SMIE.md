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

The whole change set is the one commit on top of tag b13526 in this repo.

## Build

```sh
cmake -B build-vk -DGGML_VULKAN=ON -DGGML_NATIVE=ON
cmake --build build-vk -j --target llama-server llama-perplexity
```

## Run (the live flags)

```sh
llama-server --model Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf --alias mistral-5-nano \
  --device Vulkan0 -ngl 99 -ot exps=CPU --moe-cache-mib 4600 --moe-cache-cpu-share 0.95 \
  -t 8 -C 0x3CF --cpu-strict 1 --poll 100 --ctx-size 131072 -ctk q8_0 -ctv q8_0 \
  --parallel 1 --flash-attn on --cache-ram 2048 --jinja
```

`-C 0x3CF` = 4 + 4 threads over both CCDs of the 9900X.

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

## Known limits and next leads

- The model (51 GB) is bigger than the free page cache, so 2-5 expert pages per token still come from disk.
- The 2.7 ms tail after the last MoE layer (2 dense layers + the 855 MB Q8_0 LM head) is untouched.
- Per-token small buffers may be fetched from host memory over PCIe (GPU busy rises when the CPU pulls bandwidth).
- CUDA's `supports_op` rejects the shared-weight HC form; only Vulkan and CPU run the new HC graph.
