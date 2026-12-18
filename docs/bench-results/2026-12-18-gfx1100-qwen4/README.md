# Qwen4-35B-A3B on an RX 7900 XT (gfx1100): prefill work of 2026-12-18

This page covers one day of tuning on one AMD card. Prompt speed (prefill) went up 30-114 % from 1K to 32K tokens, and
output speed (decode) stayed the same. Every number below was measured on the machine described here, on 2026-12-18.

## Machine and model

- GPU: AMD Radeon RX 7900 XT, 20 GB (gfx1100), ROCm 10.2, Linux 7.3 (CachyOS)
- CPU: Intel Core i7-13790F; RAM: 62 GiB
- Model: SC117 Qwen4-35B-A3B abliterated GSQ-RCO IQ3_S, the PLE n-gram table in BF16 read with `--ple-io direct`
- Engine: HIP build, `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON
  -DSTRATA_PP890_ANY_GFX11=ON`, on Strata 0.2.34 / engine 0.1.84 with the changes of this branch
- Serving: DFlash2 drafter, context 524288, int8 KV, `--prefill 16384`, every expert in VRAM (10240 of 10240 slots)
- Environment of the run config: `STRATA_SPEC_COST=1 STRATA_RDNA23=1 STRATA_RDNA23_EXACT=0 STRATA_PF_HCDOWN=1
  STRATA_Q8_INPLACE=1 STRATA_NO_ARENA_THP=1 STRATA_SH_STREAM=1 STRATA_GDN_CHUNKED=1 STRATA_PP890_MOE=1
  STRATA_PP890_GFX11=1`. `STRATA_RDNA23_EXACT=0` and `STRATA_GDN_CHUNKED=1` change the answers slightly (lossy).

## What changed

1. The prompt GEMM work of the closed #8433 (moro-mugi), ported onto 0.2.34: the BK64 128- and 64-column tiles, the 64x64
   HC-down tile, the packed Q8_0 direct-to-WMMA kernels, WMMA for prompts up to 256 tokens, and a `ldw` / BF16 field in
   the FP16 weight cache key. #9509 and #9506 carry parts of the same code as opt-in switches.
2. PP890 on gfx1100. Upstream's fused prompt-expert kernels for the Radeon 890M (`moe_pp890.cuh`, `native_h11p_kernel`:
   the i-quant weights are decoded in registers, multiplied on the WMMA units, with SwiGLU in the epilogue) were built
   only for gfx1150. The CMake option `STRATA_PP890_ANY_GFX11` builds them for any gfx11 target, and
   `STRATA_PP890_GFX11=1` lets a gfx11 WMMA card use them under `STRATA_PP890_MOE=1`. Both are off by default; with
   them off the build gives the same numbers as before (15.5K prompt: 2817-2831 ms against 2800-2807 ms).
3. An image prompt grows the upload ring once before its chunks start, so no pinned allocation waits for the GPU
   between chunks.

## Results

### Full sweep (llm_bench, 1K-128K)

![llm_bench sweep](llm-bench-full.png)

`llm_bench.py` against the running server, 512 output tokens, the server's `usage` counts, 5 runs a length, averaged.
Raw data: [llm-bench-full.json](llm-bench-full.json).

| Prompt tokens | 1046 | 2070 | 4118 | 8214 | 16406 | 32790 | 65558 | 131094 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 2926 | 3544 | 4306 | 4884 | 5428 | 5621 | 5583 | 5299 |
| Decode tok/s | 266 | 276 | 206 | 270 | 281 | 265 | 265 | 243 |

The prefill runs of one length differ by about 1 %. The decode numbers do not describe chat speed: the prompt is random
words and every output token is thinking, and single runs move between 147 and 313 tok/s with the drafter's acceptance.
The 206 at 4K is that spread, not a slowdown.

### Against the start of the day

![comparison](llm-bench-compare.png)

The same `llm_bench.py` settings, the same day. Before: the previous model (Abiray Qwen4-35B-A3B Uncensored GSQ-RCO
IQ3_S) on the previous branch (engine 0.1.74). After update: SC117 IQ3_XXS on 0.2.34, no tuning. Now: this page.

| Prefill tok/s | 1K | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Before | 1366 | 3038 | 4109 | 4339 |
| After update | 1363 | 2811 | 3851 | 4039 |
| Now | 2926 | 4306 | 5428 | 5621 |
| Now against before | +114 % | +42 % | +32 % | +30 % |

### A/B runs of single changes

`terminal/tools/strata_bench.py --long --runs 3`, the two configs run in turn. Short / agent decode in tok/s, prefill in
tok/s at 4K / 16K / 32K.

| Change | Decode short / agent | Prefill 4K / 16K / 32K |
| --- | --- | --- |
| tuning switches, without #8433 | 174.2 / 169.7 | 3185 / 4880 / 5041 |
| with the #8433 port | 166.7-171.1 / 165-176 | 3458-3469 / 4986-4996 / 5169-5183 |
| PP890 off (2 runs) | 153.1-159.8 / 165.7-168.3 | 3428-3429 / 5000-5003 / 5169-5179 |
| PP890 on (2 runs) | 161.8-162.4 / 165.2-169.7 | 5076-5078 / 5760-5777 / 5858-5878 |

PP890: +48 % at 4K, +15 % at 16K, +13 % at 32K; decode moves within its run-to-run spread. The engine's own timing of a
15.5K prompt (`STRATA_PREFILL_TIMING=1`, three prompts in one process, the first one excluded) went from 2800-2807 ms to
2386-2406 ms. `STRATA_PF_DM16=1` on top made no difference (2394-2399 ms).

## Output check

- #8433 port: five short prompts at temperature 0 gave the same text with and without it.
- PP890: three questions about a 12,000-token document at temperature 0. Without PP890 two runs gave the same text;
  with it the wording differs from the third sentence on (another summation order), with the same facts taken from the
  document. Upstream measured the same kernels on the 890M at KL 0.044790 against 0.044398 without them.
- No KL or task-score run was made on this card.

## Not tested

- Cards other than gfx1100, and models other than this IQ3_S pack (all its expert pairs are on PP890: gate/up IQ1_M,
  IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S; down IQ2_S, IQ3_S).
- Vision prompts after the PP890 change.
- Windows.
