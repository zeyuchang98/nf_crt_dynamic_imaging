# Whole-series 2D inverse reconstructions: proximal POUnet and proximal nested (2026-11-20)

- **Question:** how the whole-series (14,401 frames) proximal reconstructions with POUnet and
  the nested model compare frame by frame and over time.
- **Runs:** [proximal POUnet](../../results/inverse_full_20261119_proximal_pou/),
  [proximal nested](../../results/inverse_full_20261119_proximal_nested/). The first version
  of the figures (commit `56fd43c`) also showed direct POUnet, dropped on 2026-11-20.
- **Made by:** [evaluation/inverse_figures.py](../../evaluation/inverse_figures.py)
  (`python -m motion_static.evaluation.inverse_figures PREFIX RUN ...`), added in `56fd43c`;
  redrawn with the two runs in commit `d6d21ab`. The per-frame RRMSE of its renders equals the
  saved scores to 1e-5.
- **Record:** [PROGRESS.md, Whole-series runs](../../PROGRESS.md#whole-series-runs-2026-11-1920-three-finished-direct-nested-stopped-direct-pounet-diagnosed-and-dropped).
- Moved from `results/inverse_full_20261119_comparison_{frames,curves}.png` on 2026-11-29.

## Figures

Truth, reconstructions and signed errors at five times (pre-contrast, wash-in, activity peak,
300 s, 600 s):

![Frames](comparison_frames.png)

Per-frame RRMSE averaged over one sensor revolution, the saved activity curve, and the monitor
RRMSE over training:

![Curves](comparison_curves.png)
