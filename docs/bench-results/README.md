# Benchmark results

Raw results and short reports from measurement runs, one folder per run, named by date. They stay here as they were written: each states
the Strata version, hardware and method of its own day, and none is a statement about a later release. Current numbers are in the
[docs](../README.md) and the [README](../../README.md); how to measure is in [BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md).

This page is built by `python tools/bench_results_index.py` (`--check` fails when a folder is missing from it). 3 folders and 0 loose files, 10 files in all.


## 2026-12

| Folder | What | Files |
| --- | --- | ---: |
| [2026-12-18-gfx1100-qwen4](2026-12-18-gfx1100-qwen4/) | Qwen4-35B-A3B on an RX 7900 XT (gfx1100): prefill work of 2026-12-18 | 4 |
| [2026-12-19-gfx1100-qwen4-spare-slots](2026-12-19-gfx1100-qwen4-spare-slots/) | Qwen4-35B-A3B on an RX 7900 XT (gfx1100): spare expert slots, 2026-12-19 | 3 |
| [2026-12-20-gfx1100-qwen4-ud-q3-k-xl](2026-12-20-gfx1100-qwen4-ud-q3-k-xl/) | Qwen4-35B-A3B on an RX 7900 XT (gfx1100): UD-Q3_K_XL, 2026-12-20 | 3 |
