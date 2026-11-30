# Proximal nested with ProxNF's penalty against the four proximal runs (2026-11-30)

- **Question:** whether the nested model with ProxNF's penalty (squared spatial gradient,
  weight 1e4: the same objective as proximal POUnet, so only the representation differs) beats
  POUnet, and how the penalty changes nested against nested without a penalty.
- **Runs:** [POUnet, time -1..1](../../results/inverse_full_20261125_proximal_pou_time1/),
  [POUnet, time -100..100](../../results/inverse_full_20261119_proximal_pou/),
  [nested, no penalty](../../results/inverse_full_20261119_proximal_nested/),
  [single hash grid](../../results/inverse_full_20261125_proximal_hash/),
  [nested, squared gradient 1e4](../../results/inverse_full_20261129_proximal_nested_sqgrad/)
  (config [full_proximal_nested_sqgrad.json](../../experiments/inverse/full_proximal_nested_sqgrad.json));
  window check: [results/inverse_window_check_20261129_nested_sqgrad1e4](../../results/inverse_window_check_20261129_nested_sqgrad1e4/).
- **Made by:**
  - `comparison_frames.png`, `comparison_curves.png`:
    [evaluation/inverse_figures.py](../../evaluation/inverse_figures.py)
    (`python -m motion_static.evaluation.inverse_figures PREFIX RUN ...`) at code `a3ea86e`.
    `figures.log` holds its consistency check: the renders against each run's saved per-frame
    RRMSE.
  - `eval/`: [evaluation/inverse_evaluate.py](../../evaluation/inverse_evaluate.py) at code
    `a3ea86e` on MPS, with the five run folders (default labels from `inverse_figures.STYLE`)
    and `--data-file` (a local copy of the z = 100 slice file, sha256 recorded in
    `eval/inverse_eval.json`); console output in `eval/run.log`. The four earlier runs score
    exactly as in [inverse_eval_20261127](../inverse_eval_20261127/).
  - `window_nested_fullarch_sqgrad*.json`: `inverse/benchmark.py` timings of the whole-series
    nested architecture with the penalty, on the window data (made before the run, code
    `a088f97`).
- **Record:** [PROGRESS.md, Proximal nested with ProxNF's penalty](../../PROGRESS.md#proximal-nested-with-proxnfs-penalty-2026-11-2930-done-rrmse-465-against-366-without).
- **Earlier comparisons of the first four runs:** [inverse_full_20261125](../inverse_full_20261125/),
  [inverse_eval_20261127](../inverse_eval_20261127/).

## Figures

Truth, reconstructions and signed errors at five times (pre-contrast, wash-in, activity peak,
300 s, 600 s):

![Frames](comparison_frames.png)

Per-frame RRMSE averaged over one sensor revolution, the saved activity curve, and the monitor
RRMSE over training:

![Curves](comparison_curves.png)

Time-activity curves at the three fixed pixels (raw p0), with each run's curve RRMSE:

![Point curves](eval/point_curves.png)

Lesion LACs of the whole lesion, its shell and its core:

![Lesion curves](eval/lesion_curves.png)

Per-frame RRMSE and SSIM (thin lines: every frame; thick lines: 72-frame moving average):

![Per-frame scores](eval/per_frame_scores.png)
