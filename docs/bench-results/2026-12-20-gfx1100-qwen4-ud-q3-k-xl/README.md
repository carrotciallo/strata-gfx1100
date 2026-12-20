# Qwen4-35B-A3B on an RX 7900 XT (gfx1100): UD-Q3_K_XL, 2026-12-20

SC117 Qwen4-35B-A3B abliterated **UD-Q3_K_XL** (shard 1 only, BF16 n-gram table with `--ple-io direct`) on the
same machine, at 270 W / -70 mV / SCLK 3000 MHz / MCLK 1250 MHz, with `STRATA_PP890_Q4K_DOWN=1` (fork commit
`09bc4a3a7`), `STRATA_Q8_PACKED=0`, `STRATA_Q6_PACKED=0`, `STRATA_HC_Q8=1`, `--vram-reserve-mib 128`,
`--kv-resident 4096`, `STRATA_CACHE_SPARE_MIB=0`, and `--expert-profile terminal/data/qwen4_strp_ranks.bin`. All
10,240 experts fit in VRAM (`15.03 GiB`, zero-doorbell graph). The green line in the chart is the same-day
`GSQ-RCO IQ3_S` baseline. Raw data: [llm-bench-full.json](llm-bench-full.json).

![llm_bench sweep](llm-bench-full.png)

| Prompt tokens | 1046 | 2070 | 4118 | 8214 | 16406 | 32790 | 65558 | 131094 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s (UD-Q3_K_XL) | 3149 | 3644 | 4457 | 5059 | 5614 | 5841 | 5796 | 5511 |
| Prefill tok/s (IQ3_S, same day) | 3597 | 4251 | 4465 | 5207 | 5671 | 5800 | 5718 | 5422 |
| Decode tok/s (UD-Q3_K_XL) | 284 | 302 | 285 | 253 | 264 | 268 | 268 | 254 |
| Decode tok/s (IQ3_S, same day) | 303 | 296 | 280 | 273 | 283 | 272 | 255 | 235 |

Against the unmodified engine on `UD-Q3_K_XL` (40/40 layers on the int8 kernels, 8,279/10,240 experts resident,
prefill 2454 / 2781 / 3543 / 4007 / 4388 / 4560 / 4563 / 4401 tok/s), prefill is 25-31 % faster across 1K-128K.
Against the same-day `IQ3_S` run, prefill matches from 4K to 16K and is 0.7-1.6 % faster from 32K to 128K; 1K-2K
are 12-14 % slower because all VRAM is occupied by experts and no spare slots are left for the prompt loan.

Decode in `llm_bench.py` is thinking tokens on random words with DFlash2. On a same-batch check of 3 prose prompts
(256 tokens, temperature 0, thinking off), `UD-Q3_K_XL` averaged 175.0 tok/s (`[183.8, 178.2, 163.1]`) against
179.8 tok/s (`[173.8, 189.0, 176.5]`) for `IQ3_S` (-2.7 %).

Limits of this config on 20 GB VRAM:

- `331 MiB` free after capturing the 7-token window (`312 MiB` free at request start, below the 512 MiB warning
  threshold).
- At 64K-128K, `--kv-resident 4096` logs `KV streaming ... OVERFLOW (too few resident cells)` (84-91 % VRAM hit
  rate, 1.0-1.8 GiB read from RAM); no OOM occurred in the 1K-128K sweep.
