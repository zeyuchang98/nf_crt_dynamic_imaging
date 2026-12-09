# Artery time-activity curves at one pixel per artery segment (2026-12-08)

- **Question:** the user's advisor noted that a pixel truly in the artery should not have a
  curve below its pre-injection level, but the artery pixel of METRICS.md 3.8 (row 129, col 148)
  dips about 6% at the AIF peak. The diagnosis (PROGRESS.md) found that this pixel is in the
  artery, 7.7 mm below the body outline, where the phantom's p0 = mu_a * fluence falls as
  contrast enters. The user then asked for one pixel in every artery segment of the slice
  ("都用上") and for the time-activity curves of POUnet against ComposedHash (nested) at all of
  them.
- **Runs:** the two pairs of [inverse_pou_vs_nested_20261201](../inverse_pou_vs_nested_20261201/):
  - With the penalty (`with_penalty*`): [POUnet, time -1..1](../../results/inverse_full_20261125_proximal_pou_time1/)
    and [nested](../../results/inverse_full_20261129_proximal_nested_sqgrad/), squared gradient 1e4.
  - Without (`no_penalty*`): [POUnet, time -1..1](../../results/inverse_full_20261130_proximal_pou_time1_nopenalty/)
    and [nested](../../results/inverse_full_20261119_proximal_nested/).
- **Points:** METRICS.md 3.10. Seven artery segments, one pixel each, named A-G from the
  shallowest; F is the 3.8 artery pixel. Only F lies in the artery at every phase; the others
  are 1-2 pixel vessels that move in and out of their pixel with each breath (2.5 s; the 200
  respiratory phases, 10 s, hold four nearly identical breaths), so their truth curves swing
  between tissue and vessel level every 2.5 s (right-hand columns).
- **Styles:** as the pair figures (POUnet blue #2a78d6, nested orange #eb6834). Left column:
  each curve's mean over one cycle of the 200 phases (200 frames, 10 s, four breaths), for display only; right column: every frame
  from -36 to 150 s. Legends: curve RRMSE over every frame of the series / of -36 to 150 s.
- **Made by:** [evaluation/inverse_artery_points.py](../../evaluation/inverse_artery_points.py),
  as committed with these files, on MPS with `--data-file` (sha256 in each JSON). Each run is
  rendered at the seven pixels only. `--check-eval` compares point F with the pair's saved
  `inverse_evaluate` curves (`check` in each JSON; relative difference 0 for both models and
  3e-8 for the truth, from its float32 normalization). Console output in `*.log`; curves in
  raw p0 in `*.npz` (keys `<point>|<run folder>`, truth `<point>|Object`).
- **Record:** [PROGRESS.md, Artery pixel diagnosis and artery segment points](../../PROGRESS.md#artery-pixel-diagnosis-and-artery-segment-points-2026-12-0708).

## With the penalty (squared gradient 1e4)

![Artery points with the penalty](with_penalty_curves.png)

## Without a penalty

![Artery points without a penalty](no_penalty_curves.png)
