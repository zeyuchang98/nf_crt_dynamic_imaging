# Lesion activity curves on the whole series: truth, SS(r) and the formal NF run (2026-10-30)

- **Question:** how well SS(17), SS(21) and the formal NF run reproduce the lesion activity
  curves (whole lesion, shell, core) over all 14,401 frames of the DCE-MOBY z = 100 series
  (embedding protocol). Definition: [METRICS.md Section 3.6](../../METRICS.md#36-lesion-activity-curve-rrmse-dce-moby-embedding-protocol).
- **Inputs:** SS(r) rebuilt from the frame Gram matrix and checked against
  [results/dce_moby_svd_20261027_z100_full_embedding](../../results/dce_moby_svd_20261027_z100_full_embedding/);
  NF run [dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0](../../results/dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0/);
  a local copy of the z = 100 slice file (sha256 recorded).
- **Made by:** [evaluation/moby_lesion_curves.py](../../evaluation/moby_lesion_curves.py) at
  code `ccf0b6b` (`code_commit` in `lesion_curves.json`); recorded in commit `218151c`,
  figure regenerated with the rise panel in `dd1f1c3`.
- **Record:** [PROGRESS.md, Full-series fit on Vista](../../PROGRESS.md#full-series-fit-on-vista-2026-10-2629-data-checks-a-10k-step-trial-ssr-and-the-formal-run-done).
- **Files:** `lesion_curves.json` (definition, regions, scores), `lesion_curves.npz` (curves in
  raw p0), `lesion_curves.png`.
- Moved from `results/dce_moby_lesion_curves_20261030_full_A/` on 2026-11-29.

## Figure

![Lesion activity curves](lesion_curves.png)
