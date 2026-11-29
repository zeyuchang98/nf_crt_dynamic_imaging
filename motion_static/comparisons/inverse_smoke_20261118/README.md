# Smoke runs of the four 2D inverse combinations (window, 2026-11-18)

- **Purpose:** check the pipeline and records on real data with a few hundred steps, for
  direct and proximal reconstruction with POUnet and the nested model. Budgets, rates and
  penalty weights are untuned and differ between the runs, so this is not a method comparison.
- **Runs:** [direct nested](../../results/inverse_smoke_20261118_direct_nested/),
  [direct POUnet](../../results/inverse_smoke_20261118_direct_pou/),
  [proximal nested](../../results/inverse_smoke_20261118_proximal_nested/),
  [proximal POUnet](../../results/inverse_smoke_20261118_proximal_pou/).
- **Made by:** a one-off plotting script that was not committed; the figure was recorded in
  commit `b6d0b84`.
- **Record:** [PROGRESS.md, Stage 4](../../PROGRESS.md#stage-4-2026-11-18-smoke-runs-of-the-four-combinations-on-the-window).
- Moved from `results/inverse_smoke_20261118_comparison.png` on 2026-11-29.

## Figure

Truth and the four reconstructions at series frames 1250, 1325 and 1400 (the window's first,
middle and last frames); display 0 to the truth's 99.5th percentile.

![Truth and the four smoke-run reconstructions](comparison.png)
