# strata-gfx1100

A ROCm-only fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) tuned for the **AMD Radeon RX 7900 XT (gfx1100, RDNA 3)**. Based on upstream Strata 0.2.34 / engine 0.1.84 with the desktop app, Metal, SYCL, CUDA-only paths, and their docs removed.

- **Qwen4-35B-A3B** (primary): HIP engine with 512K context and all experts resident in VRAM.
- **NemoChonk-Nano-95B-A7B** (Mistral 5 Nano): separate `strata-nemochonk` GGUF engine.

For general Strata internals, see the [upstream README](https://github.com/Niko1221/Strata#readme) and [docs/](docs/).

[Quick Start](#quick-start) · [Qwen4 Setup](#current-qwen4-setup) · [Benchmarks](#qwen4-benchmarks) · [Fork Changes](#key-fork-changes) · [NemoChonk-Nano](#nemochonk-nano-95b-a7b) · [Upstream Sync](#syncing-from-upstream)

## Quick Start

### Build

Requires ROCm with HIP, CMake, and Ninja. Build outside the source tree:

```sh
cmake -S engine -B /path/to/build -G Ninja \
  -DSTRATA_ENABLE_HIP=ON -DGPU_TARGETS=gfx1100 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_PP890_ANY_GFX11=ON
cmake --build /path/to/build --target strata
```

Prepare the model with `python setup.py` (see [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md)), then point the run config's `exe` at `/path/to/build/strata`.

### Local CLI (`strata`)

The local `strata-qwen4.service` systemd user unit runs `strata_cli.gfx1100` on `http://127.0.0.1:8080/v1` with lazy loading, 900s idle unload, and a single active profile (`abl`, `UD-Q3_K_XL-abliterated`).

```sh
strata status                  # service, model, VRAM, RAM cache, SSD spill usage
strata start | stop | restart  # manage strata-qwen4.service
strata load | unload           # load model or wait and release VRAM
strata model [abl|abliterated] # list or select the configured model
strata cache                   # inspect SSD conversation spill usage
strata cache clear <abl|all>   # remove inactive spill files only
strata config [abl|check|diff] # inspect or validate profile settings
strata log [-f] [service|requests]
```

## Current Qwen4 Setup

Single serving profile: SC117 **Qwen4-35B-A3B abliterated `UD-Q3_K_XL`** (shard 1 only) + BF16 n-gram table (`--ple-io direct`) + DFlash2 drafting (`--spec 5 --draft-conf 0.35 --draft-tap block-input --draft-fallback none`).

- **Engine flags**:

  ```sh
  --max-context 524288 --kv int8 --kv-resident 4096 --prefill 16384 \
  --vram-reserve-mib 128 --ple-io direct --short-read 32 --vision \
  --expert-cache auto --expert-profile terminal/data/qwen4_strp_ranks.bin \
  --conversation-spill-persist --conversation-spill-mib 32768
  ```

- **Environment**:

  ```sh
  STRATA_SPEC_COST=1 STRATA_RDNA23=1 STRATA_RDNA23_EXACT=0 STRATA_PF_HCDOWN=1 \
  STRATA_Q8_INPLACE=1 STRATA_NO_ARENA_THP=1 STRATA_SH_STREAM=1 STRATA_GDN_CHUNKED=1 \
  STRATA_PP890_MOE=1 STRATA_PP890_GFX11=1 STRATA_PP890_Q4K_DOWN=1 \
  STRATA_GR_Q32_PF=1 STRATA_HC_Q8=1 \
  STRATA_Q8_PACKED=0 STRATA_Q6_PACKED=0 STRATA_CACHE_SPARE_MIB=0
  ```

Why these values matter on a 20 GB card:

- `UD-Q3_K_XL` contains 110 `Q8_0` dense matrices (vs. 6 in `IQ3_S`), so `STRATA_Q8_PACKED=1` duplicated 1,275 MiB of VRAM. Disabling `STRATA_Q8_PACKED` / `STRATA_Q6_PACKED` while keeping `STRATA_HC_Q8=1` and setting `--vram-reserve-mib 128 --kv-resident 4096` fits all 10,240 experts in VRAM (15.03 GiB, zero-doorbell graph, ~312 MiB free at request start).
- `--conversation-spill-mib 32768` caps the persistent SSD conversation cache at 32 GiB (`Strata-data/conversation-spill/abliterated`).

### Caveats & Notes

- **64K–128K context**: `--kv-resident 4096` can trigger `KV streaming OVERFLOW` notes at long contexts; see the benchmark report below for details.
- **Numerically approximate paths**: `STRATA_RDNA23_EXACT=0`, `STRATA_GDN_CHUNKED=1`, and PP890 slightly change summation order. Omit them if you need output matching upstream.
- **Optional spare slots (`STRATA_CACHE_SPARE_MIB=2048`)**: intended for smaller builds with ~2 GiB VRAM headroom (such as `IQ3_S`). It reserves 1,395 empty slots so short-prompt loans avoid evicting experts (1K prefill +20%).
- **Context & RoPE**: Qwen4-35B-A3B is trained for 1,048,576 tokens; the engine's 262144 warning is inaccurate (upstream #8373). Do not enable YaRN or `--rope-scaling`.
- **btrfs**: the n-gram table is read randomly. Place it in a `chattr +m` directory before copying; transparent compression cut decode speed by 13% here.
- **Optional LoRA projection**: `--lora-scaled FILE:SCALE[,...]` applies rank-1 abliteration LoRA GGUFs across residual streams (implies `--cvec-mode project`).

## Qwen4 Benchmarks

RX 7900 XT 20 GB (270 W / -70 mV / SCLK 3000 MHz / MCLK 1250 MHz), i7-13790F, 62 GiB RAM, CachyOS (Linux 7.3), ROCm 10.2. `llm_bench.py`, 5 runs per length, averaged (2026-12-20):

| Prompt tokens | 1K | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s, `UD-Q3_K_XL` (100% resident) | 3149 | 3644 | 4457 | 5059 | 5614 | 5841 | 5796 | 5511 |
| Prefill tok/s, `IQ3_S` (same day) | 3597 | 4251 | 4465 | 5207 | 5671 | 5800 | 5718 | 5422 |
| Decode tok/s, `UD-Q3_K_XL` (100% resident) | 284 | 302 | 285 | 253 | 264 | 268 | 268 | 254 |
| Decode tok/s, `IQ3_S` (same day) | 303 | 296 | 280 | 273 | 283 | 272 | 255 | 235 |

![2026-12-20 UD-Q3_K_XL sweep with the same-day IQ3_S run](docs/bench-results/2026-12-20-gfx1100-qwen4-ud-q3-k-xl/llm-bench-full.png)

- Decode figures above are thinking tokens on random words with DFlash2, so they fluctuate with drafter acceptance.
- On 3 prose prompts (256 tokens, temp 0, thinking off), `UD-Q3_K_XL` averaged **175.0 tok/s** vs. **179.8 tok/s** for `IQ3_S` (-2.7%).
- Follow-up latency with `--short-read 32` (2026-12-19, `IQ3_S` + spare slots, ~58 new tokens on 4K / 16K context): **126 / 137 ms** vs. **174 / 191 ms** with default `--short-read 64`.

Earlier runs and raw data:

- [2026-12-20: `UD-Q3_K_XL` report and caveats](docs/bench-results/2026-12-20-gfx1100-qwen4-ud-q3-k-xl/README.md)
- [2026-12-19: `IQ3_S` spare-slots sweep (JSON)](docs/bench-results/2026-12-19-gfx1100-qwen4-spare-slots/llm-bench-full.json)
- [2026-12-18: initial gfx1100 Qwen4 baseline](docs/bench-results/2026-12-18-gfx1100-qwen4/README.md) (prefill 30–114% faster than upstream at 1K–32K)

## Key Fork Changes

### Always on (gfx1100 / HIP)

- **Decode & memory defaults**: `QSA_ROWS` and `VERIFY_QDEDUP` on gfx1100 (plus `ADAPT_OVERLAP` and `GR_FUSED` on Linux); KV host DMA enabled on HIP.
- **HIP kernels**: `dequant_wide` (vectorized packed `Q8_0` to FP16 with padded leading dimension), IQ3_S lookup table in `rdna_kq_kernel`, and prompt GEMM kernels from #8433 (BK64 tiles, 64x64 HC-down tile, packed `Q8_0` straight to WMMA, WMMA up to 256 tokens).
- **Correctness & UX**: upload ring grown once before image prompt chunks; residency table uploaded after refill even when the next loan lends no slot; `--lora-scaled` rank-1 abliteration LoRA residual projection.
- **ROCm-only cleanup & local CLI**: non-ROCm platforms/app removed; trimmed `strata` CLI for single-model `strata-qwen4.service` management with SSD spill cache controls.

### Opt-in switches

| Variable | Effect | Default |
| --- | --- | --- |
| `STRATA_PP890_MOE=1`, `STRATA_PP890_GFX11=1` | Build & run fused PP890 prompt-expert kernels on gfx11 WMMA cards (requires `-DSTRATA_PP890_ANY_GFX11=ON`) | off |
| `STRATA_PP890_Q4K_DOWN=1` | Route `Q4_K` down through `native_h11p_kernel<T_Q4_K>` (`UD-Q3_K_XL` prefill +22–27% at 2K–128K) | off |
| `STRATA_GR_Q32_PF=1` | Prefetch warp weight rows before norm in `gr_up_q8_q32` (kernel 10.5 → 8.2 us, plain decode +1.3%) | off |
| `STRATA_CACHE_SPARE_MIB=N` | Reserve `N` MiB of empty expert-cache slots above profile slots to avoid evictions on short prompt loans | `0` |
| `STRATA_HC_Q8=1` | Quantized hyper-connection path used with `STRATA_Q8_PACKED=0` / `STRATA_Q6_PACKED=0` on `UD-Q3_K_XL` | off |

## NemoChonk-Nano-95B-A7B

`strata-nemochonk` is upstream's GGUF engine for NemoChonk-Nano-95B-A7B (Mistral 5 Nano), built for HIP. Most experts stay in host RAM and CPU handles misses from the VRAM cache.

### Fork features

- Prefix-cached vision input using the fork's Pixtral encoder.
- `--idx-k q8_0`: stores DSA index keys as `Q8_0` blocks (136 vs. 256 bytes/row), raising VRAM expert slots from 4,564 to 4,676 with cos 0.9999959 vs. BF16.
- HTTP streaming opened before prefill, with streamed tool-call arguments.
- DFlash2 speculative decoding (`--dflash2 DIR`), tap recorder, and offline acceptance check; see [terminal/tools/dflash2/README.md](terminal/tools/dflash2/README.md).
- RDNA3 INT8 WMMA prefill for routed-expert `w1` (`Q3_K`) and `w2` (`Q4_K`), vectorized CPU `Q3_K`/`Q4_K` dot sums, and two-chunk pipelined prefill. Disable with `NC_MOE_WMMA=0` or `NC_PREFILL_PIPE=0`.
- Default sampling matches the model card (`temperature 1.0`, `top_p 1.0`).

### Measured speed

Same RX 7900 XT machine (DDR4-2667, GPU at 3000 MHz / -70 mV / 270 W / MCLK 1250 MHz). AtomicChat `Q3_K_M` + BF16 mmproj, `--ctx 327680 --kv q8 --idx-k q8 --cpu-threads 12 --chunk 1024`.

Baseline sweep before the prefill commits (no speculative decoding, 5 runs/length, 2026-12-20):

| Prompt tokens | 1K | 2K | 4K | 8K | 16K | 32K | 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill tok/s | 730 | 781 | 716 | 759 | 805 | 785 | 779 |
| Decode tok/s | 84.8 | 84.4 | 77.8 | 86.5 | 85.1 | 82.8 | 80.1 |

Subsequent 8K prefill improvements (decode unchanged; full sweep not rerun):

- RDNA3 INT8 WMMA `w1` (`Q3_K`): `856–882 → 975–991 tok/s`
- RDNA3 INT8 WMMA `w2` (`Q4_K`): `872 → 1012–1016 tok/s`
- Vectorized CPU `Q3_K`/`Q4_K` dot sums: `1008–1037 → 1221–1243 tok/s`
- Two-chunk pipelined prefill: `1217–1229 → 1373–1386 tok/s`

DFlash2 (8K context, greedy, 512 tokens): JSON `90.3 → 121.9`, Python `81.7 → 96–99`, reasoning `75.2 → 87.3`, Chinese prose `87.1 → 83.2` tok/s. Keeping the image encoder loaded trades ~140 VRAM expert slots (56–64 vs. 63–70 tok/s decode).

### Sampling

Use the model card's defaults: `temperature: 1.0`, `top_p: 1.0`, `min_p: 0.005`, and set `reasoning_effort` explicitly (server default `low`, card default `high`). Greedy decoding (`temperature: 0` or `0.0001` without speculative decoding) looped on 2 of 4 long 4,000-token prompts; none looped at `1.0`.

## Syncing from Upstream

This branch is no longer rebased or merged onto upstream. Pull useful ROCm/HIP commits individually:

```sh
git remote add upstream https://github.com/Niko1221/Strata.git
git fetch upstream
git cherry-pick <commit>   # or port manually where files have diverged
```

Rebuild and rerun benchmarks after any engine change.

## License

Same as upstream: see [LICENSE](LICENSE).
