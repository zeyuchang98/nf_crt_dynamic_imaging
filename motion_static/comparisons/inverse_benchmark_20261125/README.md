# Timings of the whole-series nested and single hash-grid architectures (window, 2026-11-25)

- **Question:** component timings of the two whole-series architectures (nested model and
  single hash grid) on the window data, to estimate the compute of the single hash-grid
  whole-series run.
- **Configs:** saved in this folder: `window_nested_fullarch.json` and
  `window_hash_fullarch.json` (whole-series architectures on the window data).
- **Made by:** [inverse/benchmark.py](../../inverse/benchmark.py) (medians, MPS); recorded in
  commit `9587ad2`. Timings in `window_{nested,hash}_fullarch_timings.json`, whose `config`
  field names the old `results/` path.
- **Record:** [PROGRESS.md, Single hash-grid baseline](../../PROGRESS.md#single-hash-grid-baseline-2026-11-2526-done-rrmse-474-26-times-faster-than-nested).
- **Files:** JSON only, no figures.
- Moved from `results/inverse_benchmark_20261125/` on 2026-11-29.
