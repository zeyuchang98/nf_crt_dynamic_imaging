# 2D inverse evaluation of the four proximal runs (2026-11-27)

- **Question:** how the four whole-series proximal reconstructions compare on RRMSE,
  space-time SSIM (data range 1, and ProxNF's reconstruction max - min), the time-activity
  curves at three fixed pixels (tumor core, tumor shell, artery) and the lesion LACs.
  Definitions: [METRICS.md Section 3.8](../../METRICS.md#38-2d-inverse-runs-two-ssim-ranges-and-time-activity-curves)
  and [Section 3.6](../../METRICS.md#36-lesion-activity-curve-rrmse-dce-moby-embedding-protocol).
- **Runs:** [POUnet, time -1..1](../../results/inverse_full_20261125_proximal_pou_time1/),
  [POUnet, time -100..100](../../results/inverse_full_20261119_proximal_pou/),
  [nested](../../results/inverse_full_20261119_proximal_nested/),
  [single hash grid](../../results/inverse_full_20261125_proximal_hash/).
- **Made by:** [evaluation/inverse_evaluate.py](../../evaluation/inverse_evaluate.py) at code
  `7051b5e` on MPS (`code_commit` in `inverse_eval.json`), with the four run folders, their
  labels (in `inverse_eval.json`) and `--data-file` (a local copy of the z = 100 slice file,
  sha256 recorded); recorded in commit `c68e98f`.
- **Record:** [PROGRESS.md, Reusable 2D inverse evaluation](../../PROGRESS.md#reusable-2d-inverse-evaluation-2026-11-27-two-ssim-ranges-single-pixel-curves-lesion-lac).
- **Files:** `inverse_eval.json` (scores, definitions, pixels and each run's difference from its
  own metrics.json), `inverse_eval.npz` (curves in raw p0 and per-frame scores), `run.log`
  (console output).
- Moved from `results/inverse_eval_20261127/` and `results/inverse_eval_20261127.log` on
  2026-11-29.

## Figures

Time-activity curves at the three pixels (raw p0), with each run's curve RRMSE:

![Point curves](point_curves.png)

Lesion LACs of the whole lesion, its shell and its core:

![Lesion curves](lesion_curves.png)

Per-frame RRMSE and SSIM (thin lines: every frame; thick lines: 72-frame moving average):

![Per-frame scores](per_frame_scores.png)
