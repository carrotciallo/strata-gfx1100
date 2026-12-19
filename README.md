# strata-gfx1100

A fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) tuned for one AMD card: the **Radeon RX 7900 XT
(gfx1100, RDNA 3)**. It runs **Qwen4-35B-A3B** locally with the HIP engine, a 512K context and every expert in VRAM.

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
