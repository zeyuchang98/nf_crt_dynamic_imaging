# Embedding study on the whole series: SS(r) and the formal NF run (2026-10-27)

- **Question:** representation accuracy of the semiseparable baseline SS(r) and the formal NF
  run, both fitted to all 14,401 frames of the DCE-MOBY z = 100 series (embedding protocol), in
  the format of Lozenski et al. 2022.
- **Inputs:** SS(r) from [results/dce_moby_svd_20261027_z100_full_embedding](../../results/dce_moby_svd_20261027_z100_full_embedding/)
  (ranks 17, 21); NF run [dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0](../../results/dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0/).
- **Made by:** [evaluation/moby_embedding_figures.py](../../evaluation/moby_embedding_figures.py)
  at code `5e52615` (`embedding_figures.json` records the commit and every choice), run on Vista
  as Slurm job 1104766 (`slurm-1104766.log`); recorded in commit `d18f5d2`.
- **Record:** [PROGRESS.md, Full-series fit on Vista](../../PROGRESS.md#full-series-fit-on-vista-2026-10-2629-data-checks-a-10k-step-trial-ssr-and-the-formal-run-done).
- Moved from `results/dce_moby_embedding_20261027_full_A_all_frames/` on 2026-11-29.

## Table

Also in [table.md](table.md) and `table.csv`.

![Table](table.png)

## Figures

Singular values:

![Singular values](fig_singular_values.png)

Frames nearest to and farthest from series frame 0:

![Frames](fig_frames.png)

Activity curves at the tumor centroid and at the body pixel with the largest temporal standard
deviation:

![Activity curves](fig_activity_curves.png)

NF decomposition at six times:

![NF decomposition](fig_nf_decomposition.png)
