# Embedding study A: SS(r) and NF on all 151 window frames (2026-10-25)

- **Question:** representation accuracy of the semiseparable baseline SS(r) and the NF, both
  fitted to every frame of the 151-frame DCE-MOBY z = 100 window (embedding protocol), in the
  format of Lozenski et al. 2022.
- **Inputs:** SS(r) from [results/dce_moby_svd_20261025_z100_w1250_embedding](../../results/dce_moby_svd_20261025_z100_w1250_embedding/)
  (ranks 6, 7, 13); NF runs with three seeds:
  [e01](../../results/dce_moby_embedding_20261025_12k_e01_ih512_b16k_r2_s0/),
  [e02](../../results/dce_moby_embedding_20261025_12k_e02_ih512_b16k_r2_s1/),
  [e03](../../results/dce_moby_embedding_20261025_12k_e03_ih512_b16k_r2_s2/).
- **Made by:** [evaluation/moby_embedding_figures.py](../../evaluation/moby_embedding_figures.py)
  at code `e648a69` (`embedding_figures.json` records the commit and every choice); recorded in
  commit `5258944`.
- **Record:** [PROGRESS.md, Embedding study](../../PROGRESS.md#embedding-study-in-the-format-of-lozenski-et-al-2022-2026-10-25-completed).
- Moved from `results/dce_moby_embedding_20261025_A_all_frames/` on 2026-11-29.

## Table

Also in [table.md](table.md) and `table.csv`.

![Table](table.png)

## Figures

Singular values:

![Singular values](fig_singular_values.png)

Frames nearest to and farthest from window frame 0:

![Frames](fig_frames.png)

Activity curves at the tumor centroid and at the body pixel with the largest temporal standard
deviation:

![Activity curves](fig_activity_curves.png)

NF decomposition at six times:

![NF decomposition](fig_nf_decomposition.png)
