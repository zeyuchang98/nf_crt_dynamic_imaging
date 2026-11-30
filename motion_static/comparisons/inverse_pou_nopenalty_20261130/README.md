# Representation x penalty: six proximal runs, POUnet without a penalty added (2026-11-30)

- **Question:** the fourth cell of representation (POUnet, nested) x penalty (ProxNF's squared
  gradient 1e4, none): how much of nested's gain over the ProxNF baseline comes from dropping
  the penalty and how much from the representation.
- **Runs:** [POUnet, time -1..1](../../results/inverse_full_20261125_proximal_pou_time1/),
  [POUnet, time -100..100](../../results/inverse_full_20261119_proximal_pou/),
  [nested, no penalty](../../results/inverse_full_20261119_proximal_nested/),
  [single hash grid](../../results/inverse_full_20261125_proximal_hash/),
  [nested, squared gradient 1e4](../../results/inverse_full_20261129_proximal_nested_sqgrad/),
  [POUnet, time -1..1, no penalty](../../results/inverse_full_20261130_proximal_pou_time1_nopenalty/)
  (config [full_proximal_pou_time1_nopenalty.json](../../experiments/inverse/full_proximal_pou_time1_nopenalty.json));
  window check: [results/inverse_window_check_20261130_pou_nopenalty](../../results/inverse_window_check_20261130_pou_nopenalty/).
- **Made by:**
  - `comparison_frames.png`, `comparison_curves.png`:
    [evaluation/inverse_figures.py](../../evaluation/inverse_figures.py)
    (`python -m motion_static.evaluation.inverse_figures PREFIX RUN ...`) as committed with
    these files (legend in rows of four, row labels wrapped). `figures.log` holds its
    consistency check: the renders against each run's saved per-frame RRMSE.
  - `eval/`: [evaluation/inverse_evaluate.py](../../evaluation/inverse_evaluate.py) at code
    `d49b777` on MPS (unchanged since `7051b5e`), with the six run folders (default labels from
    `inverse_figures.STYLE`) and `--data-file` (a local copy of the z = 100 slice file, sha256
    recorded in `eval/inverse_eval.json`); console output in `eval/run.log`.
- **Record:** [PROGRESS.md, Proximal POUnet without a penalty](../../PROGRESS.md#proximal-pounet-without-a-penalty-2026-11-30-done-rrmse-413-against-492-with-it).
- **Earlier comparisons:** [inverse_nested_sqgrad_20261129](../inverse_nested_sqgrad_20261129/)
  (the first five runs), [inverse_full_20261125](../inverse_full_20261125/),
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
