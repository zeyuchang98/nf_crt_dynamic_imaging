# Embedding study B: SS(r) and NF on the 37 held-out test frames (2026-10-25)

- **Question:** accuracy of the semiseparable baseline SS(r) and the NF on held-out frames of
  the 151-frame DCE-MOBY z = 100 window: both are fitted to the training frames and scored on
  the 37 test midpoints (held-out protocol), in the format of Lozenski et al. 2022.
- **Inputs:** SS(r) from [results/dce_moby_svd_20261025_z100_w1250](../../results/dce_moby_svd_20261025_z100_w1250/)
  (ranks 6, 13, 25); NF plateau-schedule runs with three seeds:
  [p01](../../results/dce_moby_plateau_20261023_p01_ih512_b16k_r2_s0/),
  [p02](../../results/dce_moby_plateau_20261023_p02_ih512_b16k_r2_s1/),
  [p03](../../results/dce_moby_plateau_20261023_p03_ih512_b16k_r2_s2/).
- **Made by:** [evaluation/moby_embedding_figures.py](../../evaluation/moby_embedding_figures.py)
  at code `e648a69` (`embedding_figures.json` records the commit and every choice); recorded in
  commit `5258944`.
- **Record:** [PROGRESS.md, Embedding study](../../PROGRESS.md#embedding-study-in-the-format-of-lozenski-et-al-2022-2026-10-25-completed).
- Moved from `results/dce_moby_embedding_20261025_B_test_frames/` on 2026-11-29.

## Table

Also in [table.md](table.md) and `table.csv`.

![Table](table.png)

## Figures

Singular values:

![Singular values](fig_singular_values.png)

Test frames nearest to and farthest from window frame 0:

![Frames](fig_frames.png)

Activity curves at the tumor centroid and at the body pixel with the largest temporal standard
deviation:

![Activity curves](fig_activity_curves.png)

NF decomposition at six times:

![NF decomposition](fig_nf_decomposition.png)
