# Comparisons

Cross-run comparisons: figures, tables and evaluation records that put several runs (or runs
and a baseline) side by side. Single training runs stay in [results/](../results/);
conclusions stay in [PROGRESS.md](../PROGRESS.md), which links here.

## Conventions

- One folder per comparison, named `<topic>_<YYYYMMDD>` like the run folders.
- Each folder has a README with the question, the compared runs (links into `results/`), the
  tool and code commit that made the files, the PROGRESS section with the conclusions, and the
  figures embedded, so the folder reads as one page on GitHub. Numbers stay in the JSON files
  and PROGRESS; the README does not repeat them.
- Comparison commands write here directly: `--out motion_static/comparisons/<topic>_<date>`
  (e.g. `inverse_evaluate`), or the prefix `motion_static/comparisons/<topic>_<date>/comparison`
  for `inverse_figures`.
- Unlike `results/`, this folder is tracked by git. Keep model weights and rendered series out.
- The folders below were moved here from `results/` on 2026-11-29; paths recorded inside their
  JSON files still name the old location.

## Index

| Folder | Made | What is compared | Main outputs |
|---|---|---|---|
| [dce_moby_embedding_20261025_A_all_frames](dce_moby_embedding_20261025_A_all_frames/) | 2026-10-25 | SS(r) and NF, embedding protocol, all 151 window frames | figures in the format of Lozenski et al. 2022, table |
| [dce_moby_embedding_20261025_B_test_frames](dce_moby_embedding_20261025_B_test_frames/) | 2026-10-25 | SS(r) and NF (plateau runs), held-out protocol, 37 test midpoints | same |
| [dce_moby_embedding_20261027_full_A_all_frames](dce_moby_embedding_20261027_full_A_all_frames/) | 2026-10-27 | SS(r) and the formal NF run, embedding protocol, all 14,401 frames | same |
| [dce_moby_lesion_curves_20261030_full_A](dce_moby_lesion_curves_20261030_full_A/) | 2026-10-30 | lesion activity curves of the truth, SS(17), SS(21) and the formal NF run | curves, LAC RRMSE |
| [dce_moby_reference_intensity_20261104_full_A](dce_moby_reference_intensity_20261104_full_A/) | 2026-11-04 | the formal NF run's intensity branch at frames in t0's configuration | scores (JSON only) |
| [inverse_smoke_20261118](inverse_smoke_20261118/) | 2026-11-18 | 2D inverse smoke runs, direct/proximal x POUnet/nested, window (not a method comparison) | truth and reconstructions |
| [inverse_benchmark_20261118](inverse_benchmark_20261118/) | 2026-11-18 | component timings and memory of the four 2D inverse combinations | JSON |
| [inverse_full_20261119](inverse_full_20261119/) | 2026-11-20 | whole-series proximal POUnet and proximal nested | frames, per-frame curves |
| [inverse_benchmark_20261125](inverse_benchmark_20261125/) | 2026-11-25 | timings of the whole-series nested and single hash-grid architectures | JSON |
| [inverse_full_20261125](inverse_full_20261125/) | 2026-11-26 | whole series: four proximal runs (POUnet with two time scales, nested, single hash grid) | frames, per-frame curves |
| [inverse_eval_20261127](inverse_eval_20261127/) | 2026-11-27 | the same four runs: RRMSE, two SSIM ranges, single-pixel curves, lesion LAC | JSON, NPZ, curves |
| [inverse_nested_sqgrad_20261129](inverse_nested_sqgrad_20261129/) | 2026-11-30 | the four runs and proximal nested with ProxNF's squared-gradient penalty (1e4); timings of that architecture | frames, per-frame curves, evaluation JSON and curves, timings JSON |
| [inverse_pou_nopenalty_20261130](inverse_pou_nopenalty_20261130/) | 2026-11-30 | the five runs and proximal POUnet without a penalty (representation x penalty) | frames, per-frame curves, evaluation JSON and curves |
| [inverse_pou_vs_nested_20261201](inverse_pou_vs_nested_20261201/) | 2026-12-01 | POUnet against nested in two pairs: with ProxNF's penalty (1e4) and without | frames, per-frame curves, evaluation curves per pair |
| [inverse_artery_points_20261208](inverse_artery_points_20261208/) | 2026-12-08 | the same two pairs at one pixel per artery segment (seven pixels, METRICS.md 3.10) | curves, curve RRMSE JSON |

The rank selection of the 2026-10-14 baseline comparison,
[results/baselines_20261014_8k_selection.json](../results/baselines_20261014_8k_selection.json),
stays in `results/`: [baselines.py](../baselines.py) writes it next to the runs it selects from.
