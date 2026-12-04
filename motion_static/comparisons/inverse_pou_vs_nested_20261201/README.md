# POUnet against nested, with and without ProxNF's penalty (2026-12-01)

- **Question:** the two like-for-like pairs of the representation x penalty comparison, each
  on its own: POUnet against nested with ProxNF's squared-gradient penalty (weight 1e4, the
  same objective), and POUnet against nested without a penalty. Asked by the user for figures
  of curves and images.
- **Runs:**
  - With the penalty (`with_penalty_*`): [POUnet, time -1..1](../../results/inverse_full_20261125_proximal_pou_time1/)
    (the ProxNF baseline) and [nested](../../results/inverse_full_20261129_proximal_nested_sqgrad/).
  - Without (`no_penalty_*`): [POUnet, time -1..1](../../results/inverse_full_20261130_proximal_pou_time1_nopenalty/)
    and [nested](../../results/inverse_full_20261119_proximal_nested/).
  - POUnet with psi's time on -100..100 (superseded by -1..1) is left out; all six runs are
    side by side in [inverse_pou_nopenalty_20261130](../inverse_pou_nopenalty_20261130/).
- **Styles:** one colour per model in both pairs (POUnet blue #2a78d6, nested orange
  #eb6834; categorical slots 1 and 2, which pass the palette check), so the two sets read side
  by side; this differs from the per-run colours of the six-run figures. Both frame figures use
  the same signed-error range, 0.0286 (the larger of the two pairs' 99.5th percentiles of the
  absolute error: 0.0286 with the penalty, 0.0262 without).
- **Made by:**
  - `*_frames.png`, `*_curves.png`: [evaluation/inverse_figures.py](../../evaluation/inverse_figures.py)
    with `--labels`, `--colors` and `--error-max 0.0286`, as committed with these files.
    `*_figures.log` holds its consistency check: the renders against each run's saved per-frame
    RRMSE.
  - `with_penalty_eval/`, `no_penalty_eval/`: [evaluation/inverse_evaluate.py](../../evaluation/inverse_evaluate.py)
    with the same labels and colours, on MPS with `--data-file` (sha256 recorded in each
    `inverse_eval.json`); its scores equal those of the six-run evaluation. Console output in
    each `run.log`.
  - `*_window_point_curves.png`, `*_window_lesion_curves.png`, `*_window_scores.json`:
    [evaluation/inverse_window_curves.py](../../evaluation/inverse_window_curves.py) on each
    pair's evaluation, window -36 to 150 s (chosen by the user: baseline, wash-in, lesion
    peaks and early washout), with the curve RRMSE over that window next to the whole-series
    one (METRICS.md 3.9); `*_window.log` is its console output.
  - `no_penalty_artery_components.{json,log}`: [evaluation/inverse_pixel_components.py](../../evaluation/inverse_pixel_components.py)
    on the no-penalty evaluation and the nested run: nested's three rank components at the
    artery pixel, the weights the truth curve would need on them, and the motion there (why
    nested's artery curve rises in the wash-in where the truth dips).
- **Record:** [PROGRESS.md, Proximal POUnet without a penalty](../../PROGRESS.md#proximal-pounet-without-a-penalty-2026-11-30-done-rrmse-413-against-492-with-it).

## With the penalty (squared gradient 1e4)

![Frames with the penalty](with_penalty_frames.png)

![Curves with the penalty](with_penalty_curves.png)

![Pixel curves with the penalty](with_penalty_eval/point_curves.png)

![Lesion curves with the penalty](with_penalty_eval/lesion_curves.png)

Pixel and lesion curves from -36 to 150 s:

![Window pixel curves with the penalty](with_penalty_window_point_curves.png)

![Window lesion curves with the penalty](with_penalty_window_lesion_curves.png)

![Per-frame scores with the penalty](with_penalty_eval/per_frame_scores.png)

## Without a penalty

![Frames without a penalty](no_penalty_frames.png)

![Curves without a penalty](no_penalty_curves.png)

![Pixel curves without a penalty](no_penalty_eval/point_curves.png)

![Lesion curves without a penalty](no_penalty_eval/lesion_curves.png)

Pixel and lesion curves from -36 to 150 s:

![Window pixel curves without a penalty](no_penalty_window_point_curves.png)

![Window lesion curves without a penalty](no_penalty_window_lesion_curves.png)

![Per-frame scores without a penalty](no_penalty_eval/per_frame_scores.png)
