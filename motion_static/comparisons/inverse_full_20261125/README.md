# Whole-series 2D inverse reconstructions: four proximal runs (2026-11-26)

- **Question:** how the four whole-series proximal reconstructions compare frame by frame and
  over time: POUnet with psi's time input on -1..1 (the ProxNF convention) and on -100..100,
  the nested model, and the single hash grid.
- **Runs:** [POUnet, time -1..1](../../results/inverse_full_20261125_proximal_pou_time1/),
  [POUnet, time -100..100](../../results/inverse_full_20261119_proximal_pou/),
  [nested](../../results/inverse_full_20261119_proximal_nested/),
  [single hash grid](../../results/inverse_full_20261125_proximal_hash/).
- **Made by:** [evaluation/inverse_figures.py](../../evaluation/inverse_figures.py)
  (`python -m motion_static.evaluation.inverse_figures PREFIX RUN ...`); first drawn in commit
  `73a194a` with three runs, redrawn with the hash run in `f9017f2`. The renders match the
  saved per-frame scores (largest difference 8.4e-6).
- **Records:** [PROGRESS.md, ProxNF baseline](../../PROGRESS.md#proxnf-baseline-psis-time-input-2026-11-25-fixed-and-rerun-no-flicker-rrmse-492)
  and [Single hash-grid baseline](../../PROGRESS.md#single-hash-grid-baseline-2026-11-2526-done-rrmse-474-26-times-faster-than-nested).
- **Scores of the same runs:** [inverse_eval_20261127](../inverse_eval_20261127/).
- Moved from `results/inverse_full_20261125_comparison_{frames,curves}.png` on 2026-11-29.

## Figures

Truth, reconstructions and signed errors at five times (pre-contrast, wash-in, activity peak,
300 s, 600 s):

![Frames](comparison_frames.png)

Per-frame RRMSE averaged over one sensor revolution, the saved activity curve, and the monitor
RRMSE over training:

![Curves](comparison_curves.png)
