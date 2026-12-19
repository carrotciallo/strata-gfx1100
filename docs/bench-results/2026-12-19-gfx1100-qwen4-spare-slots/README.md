# Qwen4-35B-A3B on an RX 7900 XT (gfx1100): spare expert slots, 2026-12-19

The same machine, model, run config and `llm_bench.py` settings as
[2026-12-18](../2026-12-18-gfx1100-qwen4/README.md), on strata-gfx1100 main 6ce8ecc3d with
`STRATA_CACHE_SPARE_MIB=2048`. The green line in the chart is the 2026-12-18 run. Raw data:
[llm-bench-full.json](llm-bench-full.json).

![llm_bench sweep](llm-bench-full.png)

| Prompt tokens | 1046 | 2070 | 4117 | 8214 | 16406 | 32790 | 65558 | 131094 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 3490 | 4060 | 4431 | 5173 | 5635 | 5757 | 5654 | 5345 |
| Decode tok/s | 302 | 271 | 276 | 279 | 265 | 266 | 252 | 244 |

Prefill is 1-19 % faster than on 12-18, most at short prompts. Decode is thinking tokens on random words with the
DFlash2 drafter; single runs went from 233 to 327 tok/s, so the decode row shows no change against 12-18.
