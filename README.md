# strata-gfx1100

A fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) tuned for one AMD card: the **Radeon RX 7900 XT
(gfx1100, RDNA 3)**. It runs **Qwen4-35B-A3B** locally with the HIP engine, a 512K context and every expert in VRAM.
It also runs **NemoChonk-Nano-95B-A7B** (Mistral 5 Nano) with a separate GGUF engine: see
[NemoChonk-Nano](#nemochonk-nano-95b-a7b-mistral-5-nano).

This fork is ROCm only. The desktop app, the Metal (Mac), SYCL (Intel) and CUDA-only parts, and the docs and
packaging for those systems were removed. For what Strata is and how its Terminal works, read the
[upstream README](https://github.com/Niko1221/Strata#readme) and [docs/](docs/).

## What it adds

`main` started from upstream `main` (Strata 0.2.34, engine 0.1.84). These commits are on top, oldest first:

| Commit | Change | Default |
| --- | --- | --- |
| e6ed1f7d8 | gfx1100 decode switches on by default: QSA_ROWS, VERIFY_QDEDUP; on Linux also ADAPT_OVERLAP, GR_FUSED (#8139) | on |
| 8c2fd6e29 | HIP `dequant_wide`, vectorized packed Q8_0 to FP16, padded leading dimension (#8430) | on |
| 2b11ac140 | KV host DMA on by default on HIP; IQ3_S lookup table in `rdna_kq_kernel` | on |
| cddcf1e4c | An image prompt grows the upload ring once before its chunks start | on |
| acac6a828 | Prompt GEMM kernels of the closed #8433: BK64 tiles, 64x64 HC-down tile, packed Q8_0 straight to WMMA, WMMA up to 256 tokens | on |
| e1fe28cc2 | Upstream's fused PP890 prompt-expert kernels (written for the 890M, gfx1150) built for any gfx11 WMMA card | opt-in |
| f17dc415c | Benchmark results of 2026-12-18 | - |
| f26a6ce54 | `STRATA_CACHE_SPARE_MIB`: empty expert-cache slots above the profile slots, so a prompt loan that fits in them evicts no expert | opt-in |
| 6ce8ecc3d | ROCm only: the app, Metal, SYCL and CUDA-only parts and their docs removed | - |
| a7f341613 | The residency table is uploaded after a refill even when the next loan lends no slot (a fix for the spare slots) | on |
| 169d8f473 | `STRATA_GR_Q32_PF=1`: `gr_up_q8_q32` loads a warp's weight rows before the norm; the kernel 10.5 -> 8.2 us, plain decode +1.3 %, same output tokens | opt-in |
| 09bc4a3a7 | `STRATA_PP890_Q4K_DOWN=1`: lets `Q4_K` down pass `pp890_takes_pair` into `native_h11p_kernel<T_Q4_K>` (UD-Q3_K_XL prefill +22-27 % at 2K-128K) | opt-in |

The PP890 path needs both a CMake option and two environment variables (below). Without them the build gives the same
numbers as without the commit.

## Measured speed

RX 7900 XT 20 GB, i7-13790F, 62 GiB RAM, CachyOS (Linux 7.3), ROCm 10.2. Model: SC117 Qwen4-35B-A3B abliterated
GSQ-RCO IQ3_S with the BF16 n-gram table. `llm_bench.py`, 5 runs a length, averaged, the run config below:

| Prompt tokens | 1K | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s, 2026-12-18 | 2926 | 3544 | 4306 | 4884 | 5428 | 5621 | 5583 | 5299 |
| Prefill tok/s, 2026-12-19, spare slots | 3490 | 4060 | 4431 | 5173 | 5635 | 5757 | 5654 | 5345 |
| Decode tok/s, 2026-12-18 | 266 | 276 | 206 | 270 | 281 | 265 | 265 | 243 |
| Decode tok/s, 2026-12-19, spare slots | 302 | 271 | 276 | 279 | 265 | 266 | 252 | 244 |

![2026-12-19 sweep with the 2026-12-18 run](docs/bench-results/2026-12-19-gfx1100-qwen4-spare-slots/llm-bench-full.png)

The decode numbers are thinking tokens on random words with the DFlash2 drafter, so they move with the drafter's
acceptance: single runs went from 147 to 313 tok/s on 12-18 and from 233 to 327 tok/s on 12-19. They do not show a
change in decode speed between the two days. Against upstream at the start of 2026-12-18, prefill was already
30-114 % faster from 1K to 32K. How the 12-18 run was measured, the raw data and the charts are in
[docs/bench-results/2026-12-18-gfx1100-qwen4](docs/bench-results/2026-12-18-gfx1100-qwen4/README.md); the raw data of
the 12-19 run is in
[llm-bench-full.json](docs/bench-results/2026-12-19-gfx1100-qwen4-spare-slots/llm-bench-full.json).

The first follow-up message in a conversation (about 58 new tokens on a 4K or 16K conversation) takes 126 / 137 ms
with `--short-read 32`, against 174 / 191 ms with the default `--short-read 64` (2026-12-19, the same machine, both
with the spare slots). With the spare slots a batched read of 30 tokens or more is faster than the token windows.

### Current serving config: UD-Q3_K_XL (2026-12-20)

Same machine, GPU set to 270 W / -70 mV / SCLK 3000 MHz / MCLK 1250 MHz. Model: SC117 Qwen4-35B-A3B abliterated
**UD-Q3_K_XL** (shard 1 only) with the BF16 n-gram table (`--ple-io direct`). `llm_bench.py`, 5 runs a length,
averaged, alongside the same-day `GSQ-RCO IQ3_S` run:

| Prompt tokens | 1K | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s, UD-Q3_K_XL (100% resident) | 3149 | 3644 | 4457 | 5059 | 5614 | 5841 | 5796 | 5511 |
| Prefill tok/s, IQ3_S (same day) | 3597 | 4251 | 4465 | 5207 | 5671 | 5800 | 5718 | 5422 |
| Decode tok/s, UD-Q3_K_XL (100% resident) | 284 | 302 | 285 | 253 | 264 | 268 | 268 | 254 |
| Decode tok/s, IQ3_S (same day) | 303 | 296 | 280 | 273 | 283 | 272 | 255 | 235 |

![2026-12-20 UD-Q3_K_XL sweep with the same-day IQ3_S run](docs/bench-results/2026-12-20-gfx1100-qwen4-ud-q3-k-xl/llm-bench-full.png)

`UD-Q3_K_XL` has 110 `Q8_0` dense matrices (against 6 in `IQ3_S`), so `STRATA_Q8_PACKED=1` duplicated 1,275 MiB
of VRAM. Turning off `STRATA_Q8_PACKED` and `STRATA_Q6_PACKED` (while keeping `STRATA_HC_Q8=1`), setting
`--vram-reserve-mib 128 --kv-resident 4096`, `STRATA_PP890_Q4K_DOWN=1`, `STRATA_CACHE_SPARE_MIB=0`, and
`--expert-profile terminal/data/qwen4_strp_ranks.bin` fits all 10,240 experts in VRAM (15.03 GiB, zero-doorbell
graph, `331 MiB` free after window capture / `312 MiB` at request start). On 3 prose prompts (256 tokens, temp 0,
thinking off), `UD-Q3_K_XL` averaged 175.0 tok/s against 179.8 tok/s for `IQ3_S` (-2.7 %). Raw data and caveats
(including the 64K-128K `KV streaming OVERFLOW` note for `--kv-resident 4096`):
[docs/bench-results/2026-12-20-gfx1100-qwen4-ud-q3-k-xl](docs/bench-results/2026-12-20-gfx1100-qwen4-ud-q3-k-xl/README.md).

## Build

Needs ROCm with HIP, CMake and Ninja. The build tree goes outside the source tree:

```sh
cmake -S engine -B /path/to/build -G Ninja \
  -DSTRATA_ENABLE_HIP=ON -DGPU_TARGETS=gfx1100 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_PP890_ANY_GFX11=ON
cmake --build /path/to/build --target strata
```

Then set up the model with `python setup.py` (see [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md)) and point the run
config's `exe` at `/path/to/build/strata`.

## Run config

The settings the numbers above were measured with:

- Engine flags: `--max-context 524288 --kv int8 --kv-resident 32768 --prefill 16384 --vram-reserve-mib 1024
  --ple-io direct --short-read 32`, DFlash2 drafting.
- Environment:

  ```sh
  STRATA_SPEC_COST=1 STRATA_RDNA23=1 STRATA_RDNA23_EXACT=0 STRATA_PF_HCDOWN=1 STRATA_Q8_INPLACE=1
  STRATA_NO_ARENA_THP=1 STRATA_SH_STREAM=1 STRATA_GDN_CHUNKED=1 STRATA_PP890_MOE=1 STRATA_PP890_GFX11=1
  STRATA_CACHE_SPARE_MIB=2048
  ```

`STRATA_CACHE_SPARE_MIB=2048` gives 1395 empty slots here and leaves about 1.6 GiB of VRAM free. Short prompts gain
most (1K +20 %), because their loan fits in the empty slots and nothing is copied back after them. It needs a card
with that much VRAM left after every expert has a slot; the engine adds only the slots that fit.

`STRATA_RDNA23_EXACT=0`, `STRATA_GDN_CHUNKED=1` and the PP890 path change answers slightly (summation order). Leave
them out for output that matches upstream.

Notes for this model on this card:

- Qwen4-35B-A3B is trained for 1,048,576 tokens. The engine's warning about a trained context of 262144 is wrong
  (upstream #8373). Do not add YaRN or `--rope-scaling`: it slows prefill.
- The n-gram table is read at random. On btrfs, put it in a directory with `chattr +m` before you copy it in. A
  compressed copy made decode 13 % slower here.

## NemoChonk-Nano-95B-A7B (Mistral 5 Nano)

`strata-nemochonk` is upstream's GGUF engine for this model, built for HIP. The model has 95B weights and 7B active,
so most experts stay in host RAM and the CPU runs the ones that miss the VRAM cache. These commits are on top of
upstream's code, oldest first:

| Commit | Change | Default |
| --- | --- | --- |
| 43e880dbe | Port the NemoChonk GGUF engine from upstream (the NemoChonk files only, no merge) | - |
| de2e380e3 | Pictures through the prefix cache, read by the fork's Pixtral encoder | on |
| 71dc8ba3e | `--idx-k q8_0`: the DSA index keys stored as Q8_0 blocks (136 instead of 256 bytes a row) | opt-in |
| 6115267ec | HTTP: tool-call arguments streamed as they are generated | on |
| 1e6798fe6 | HTTP: the stream opens before the prefill | on |
| c59181e4c | Tap recorder and offline DFlash2 acceptance check | opt-in |
| 7d5fa035c | DFlash2 speculative decoding (`--dflash2 DIR`) | opt-in |
| ead79cf6b | RDNA3 INT8 WMMA for the routed-expert w1 (Q3_K) in prefill | on |
| c8220db22 | RDNA3 INT8 WMMA for the routed-expert w2 (Q4_K) in prefill | on |
| 59205fcd4 | CPU Q3_K/Q4_K expert dot sums kept in vector lanes | on |
| 95a9e7abd | Prefill runs two chunks in flight | on |
| 37e3ad42e | Default sampling from the model card: temperature 1.0, top_p 1.0 | on |

`NC_MOE_WMMA=0` turns the WMMA kernels off and `NC_PREFILL_PIPE=0` the two-chunk prefill.

### Measured speed

RX 7900 XT 20 GB, i7-13790F, DDR4-2667, ROCm 10.2, GPU at SCLK 3000 MHz, -70 mV, 270 W, MCLK 1250 MHz. Model: AtomicChat NemoChonk-Nano-95B-A7B
Preview Uncensored Q3_K_M with the BF16 mmproj loaded. Run config: `--ctx 327680 --kv q8 --idx-k q8 --cpu-threads 12
--chunk 1024`.

`llm_bench.py` on 2026-12-20 at commit 1e6798fe6 (before the prefill commits), no speculative decoding, 5 runs a
length, averaged:

| Prompt tokens | 1K | 2K | 4K | 8K | 16K | 32K | 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 730 | 781 | 716 | 759 | 805 | 785 | 779 |
| Decode tok/s | 84.8 | 84.4 | 77.8 | 86.5 | 85.1 | 82.8 | 80.1 |

The prefill commits, each measured on an 8K prompt against the commit before it:

| Commit | Prefill tok/s |
| --- | --- |
| ead79cf6b (WMMA w1) | 856-882 -> 975-991 |
| c8220db22 (WMMA w2) | 872 without WMMA -> 1012-1016 |
| 59205fcd4 (CPU dot lanes) | 1008-1037 -> 1221-1243 |
| 95a9e7abd (two chunks in flight) | 1217-1229 -> 1373-1386 |

Decode did not change with them. The full length sweep was not rerun after them.

DFlash2 (7d5fa035c), 8K context, greedy, 512 tokens: JSON 90.3 -> 121.9 tok/s, Python code 81.7 -> 96-99,
reasoning 75.2 -> 87.3, Chinese prose 87.1 -> 83.2. It helps code and JSON and costs a little on Chinese. Details:
[terminal/tools/dflash2/README.md](terminal/tools/dflash2/README.md).

Other measurements on the same machine:

- `--idx-k q8_0`: 4676 VRAM expert slots against 4564 with bf16. Over 65,536 random keys the index scores match bf16
  at cos 0.9999959 and pick 2043 of the same Top-2048.
- The picture encoder stays loaded: decode 56-64 tok/s with it against 63-70 without it (4564 against 4704 VRAM
  expert slots).

### Sampling

Use the model card's sampling: temperature 1.0, top_p 1.0, min_p 0.005, and set `reasoning_effort` yourself (the
server's default is `low`, the card's is `high`). Greedy decoding loops on long answers. With 4000-token answers,
2 of 4 long prompts looped at temperature 0, and also at 0.0001 without speculative decoding. None looped at 1.0.
Since 37e3ad42e the engine's default is 1.0. A client that sends `temperature: 0` still gets greedy decoding.

## Taking changes from upstream

This branch is not rebased or merged on upstream any more. Useful ROCm and HIP changes are taken one at a time:

```sh
git remote add upstream https://github.com/Niko1221/Strata.git
git fetch upstream
git cherry-pick <commit>      # or port the change by hand where the files have diverged
```

Rebuild and rerun the benchmark after taking a change that touches the engine.

## License

Same as upstream: see [LICENSE](LICENSE).
