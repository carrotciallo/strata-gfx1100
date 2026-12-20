# DFlash2 acceptance experiment

Research tooling, not shipped with the app. It measures how many tokens per round the incoai DFlash2 drafter for
Qwen3.8-Flash-Next would accept on Strata's quantized target. The measurement is offline, from hidden states the
engine dumps. It is for developers who want to repeat or extend the experiment.

The scripts keep the paths of the original run (`C:\dflash2-work` on the development PC, `C:\strata-test\dflash2` on
the test box). Edit the paths before you reuse them. The method and results are in the project's internal notes
and are not part of this tree.

## Engine variables

Both are off unless set.

| Variable | Effect |
| --- | --- |
| `STRATA_TAP_FILE=<file>` | Writes `pos, token, taps` records. `Verifier::record_window` copies each verified row's completed layer output (the mean of the 4 hyper-connection streams, the quantity the drafter was trained on) and `Verifier::run` appends it. |
| `STRATA_TAP_LAYERS` | Layers to tap, default `5,15,25,35,45`. Used with `STRATA_TAP_FILE`. |
| `STRATA_SPEC_T_CYCLE=1,2,...,8` | CLI bench only. The verify window size cycles; the report line `window cost (ms/round)` gives the cost of each width. |

## Scripts

| Script | Purpose |
| --- | --- |
| `mk_prompts.py` | Builds chat-template prompt ids with the server's own tokenizer and template. |
| `orch.py <prompt> <max_new> [gen,genf,genfm,tap]` | Drives `run_one.ps1` on the test box: free generation (ids and MTP statistics), the same text with MTP only, and the teacher-forced tap dump with oracle drafts (`--spec 8 --spec-oracle --spec-follow`, a 2-token prompt, because a native pack never starts the speculative loop from a 1-token prompt). |
| `dflash2_ref.py` | Plain-torch port of z-lab's `DFlash2DraftModel`, with the target's embedding and head dequantized from the GGUF. `test_port.py` checks it against the original. |
| `run_eval.py` | Walks the tap file with a few block sizes. |
| `run_all2.py` | Evaluates every position, resumable: per-anchor correctness and the selector's confidences. |
| `analyze2.py`, `final_tables.py` | Moved to history/tools/dflash2: policies, and speed estimates from the measured window costs. They read result files that only exist in `C:\dflash2-work` on the original PC. |

## NemoChonk (strata-nemochonk)

The same check for TensorFold's `NemoChonk-Nano-95B-A7B-DFlash2` drafter on the GGUF engine.

- `NC_DF2_TAP_FILE=<file>` makes `strata-nemochonk` write every forwarded row's raw residual streams after the
  listed blocks (`NC_DF2_TAP_LAYERS`, default `0,10,19,29,39`). Record: `int32 pos, int32 token, float32
  [taps][R][H]`; header: `"NCDT"`, version 1, H, R, taps, then the block ids. Off unless set.
- `nc_eval.py <drafter_dir> <gguf> <taps...> [--variants next,headnorm] [--anchors N]` runs the drafter (torch, GPU)
  on the model's own greedy output and reports tokens per round for the full block and for a verify window of 4.
  The drafter's tap mode is `block_readout`, which the model card does not define; the script tries readouts
  (`head`, `next`, `mean`, `sum`, `headnorm`).

Tap files come from `strata-nemochonk --chat "<prompt>" --gen 512 --reasoning none|low` with the variable set.

Measured 2026-12-20 on an RX 7900 XT, Q3_K_M target, greedy 512 tokens, every generated position used as an anchor
(window 4 / full block, tokens per round; `next` and `headnorm` readouts):

| Prompt | Anchors | `next` | `headnorm` |
| --- | --- | --- | --- |
| Python code | 495 | 2.94 / 3.86 | 2.91 / 3.89 |
| JSON | 495 | 3.07 / 4.11 | 3.20 / 5.04 |
| Reasoning (low) | 268 | 2.67 / 3.25 | 2.49 / 2.97 |
| English prose | 275 | 1.91 / 1.98 | 2.07 / 2.17 |
| Chinese prose | 315 | 1.24 / 1.24 | 1.27 / 1.28 |

A verify forward costs 11.2 ms at 1 token, 18.4 ms at 4 and 39 ms at 8 (32K context), so window 4 is the useful
limit. Estimated gain: about 1.3 to 1.5x on code, JSON and reasoning, none on English, and a slowdown on Chinese.
Not implemented in the engine.
