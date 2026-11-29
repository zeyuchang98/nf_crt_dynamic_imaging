# Component timings of the four 2D inverse combinations (window, 2026-11-18)

- **Question:** time and memory per component (render, direct step, gradient step, inner step,
  CG) for direct and proximal reconstruction with POUnet and the nested model on the 151-frame
  window, to plan the whole-series runs on this machine (Apple M4, 24 GB, MPS).
- **Configs:** [experiments/inverse/](../../experiments/inverse/)`window_{direct,proximal}_{nested,pou}.json`.
  `window_proximal_nested_cpu10.json` is the proximal nested configuration on the CPU with 10
  threads; its config was a scratch copy.
- **Made by:** [inverse/benchmark.py](../../inverse/benchmark.py) (medians), added and run in
  commit `8e2c025`: `python -m motion_static.inverse.benchmark --config C --out F.json`.
- **Record:** [PROGRESS.md, Stage 5](../../PROGRESS.md#stage-5-2026-11-18-throughput-memory-and-the-longest-frame-range-on-this-machine).
- **Files:** one JSON of timings per configuration, no figures.
- Moved from `results/inverse_benchmark_20261118/` on 2026-11-29.
