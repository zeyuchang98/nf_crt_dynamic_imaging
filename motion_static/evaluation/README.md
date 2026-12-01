# Evaluation and optional visualization

[METRICS.md](../METRICS.md) documents formulas and current implementation status.
This layout update preserves numerical definitions, evaluation grids, masks,
reference coordinates and intensity ranges. No proposed metric was implemented.

## Default evaluation

The shared runner writes one `metrics.json` and no automatic visualization files.
It retains the existing full-grid, ROI, per-frame and temporal-curve measurements.

| JSON key | Contents |
|---|---|
| `evaluation_split` | `midpoints` or `blocks`; these are different protocols |
| `image` | Image metrics on the declared train/evaluation selections |
| `reference_intensity` | Midpoint protocol: fixed-reference intensity metrics |
| `reference_intensity_full_grid` | Block protocol: separate full-grid intensity diagnosis |
| `motion` | Direct displacement errors, foreground/FOV selections, framewise errors and existing auxiliary diagnostics |
| `motion_components` | Existing ux/uy scalar metric reports |
| `diagnostics` / `diagnostics_on_test_pixels` | Existing branch replacement checks |
| `intensity_rank` | Uncentered spatial-by-time singular values and rank tail, when applicable |

Scalar computations remain in `metrics.py`; masked spatial-window SSIM remains in
`masked_metrics.py`. 3D (box) runs score the image frame block by frame block
(`evaluate_sequence_in_blocks`, same report and definitions), so their evaluation memory
does not grow with the number of frames. Midpoint and block SSIM conventions are still distinct.
Raw predictions are never clipped before metrics. Turning off exports does not
subsample evaluation times or use the monitoring subset as the evaluation set.

## Figures of whole-series reconstructions (2D CRT inverse runs)

```bash
python -m motion_static.evaluation.inverse_figures motion_static/comparisons/<topic>_<date>/comparison \
    motion_static/results/inverse_full_<date>_<name> ...
```

Cross-run outputs belong in [comparisons/](../comparisons/), one folder per comparison with a
README (conventions in [comparisons/README.md](../comparisons/README.md)).

Writes `OUT_PREFIX_frames.png` (truth, reconstructions and signed errors at five fixed times:
pre-contrast, wash-in, activity peak, 300 s, 600 s) and `OUT_PREFIX_curves.png` (per-frame
RRMSE averaged over one sensor revolution, the saved activity curve, and the monitor RRMSE over
training). It reads model.pt, metrics.json and loss.csv, renders five frames on the CPU and
prints their per-frame RRMSE next to the saved scores; it changes no record.

## Evaluation of 2D CRT inverse runs

```bash
python -m motion_static.evaluation.inverse_evaluate --runs motion_static/results/inverse_full_<date>_<name> ... \
    --out motion_static/comparisons/<topic>_<date> --device mps
```

Renders every window frame of each run from its model.pt and writes, in a new folder
([METRICS.md](../METRICS.md) Section 3.8): `inverse_eval.json` (image RRMSE, PSNR and
space-time SSIM as the run's metrics.json, the same SSIM with ProxNF's data-range convention,
the curve RRMSE at three fixed pixels (tumor core, tumor shell, artery), the lesion LAC RRMSE
of Section 3.6, and each run's difference from its own metrics.json), `inverse_eval.npz`
(curves in raw p0 and per-frame scores), `point_curves.png`, `lesion_curves.png` and
`per_frame_scores.png`. The runs must share one data window; `--labels` names them in the
figures and `--data-file` reads a local copy of the slice file with the recorded sha256. It
holds the truth and one reconstruction in memory (about 3.5 GB each for the whole series).

## Generate GIFs for selected runs

```bash
python -m motion_static.evaluation.render /path/to/run --views image intensity motion motion_only
```

| View | Meaning |
|---|---|
| `image` | Full image prediction versus truth |
| `intensity` | Intensity at fixed reference coordinates, without motion |
| `motion` | True motion (left), predicted motion (middle), absolute image error (right); both use true intensity frozen at t0 |
| `motion_only` | Learned intensity frozen at the reference time, then warped by learned motion |

Only `visuals/` is created or updated. The command checks the saved configuration,
checkpoint and numerical source hashes, then performs inference without optimizer
updates. It uses all configured evaluation times and the saved block mask where
applicable. Model, phantom and data-construction sources must match their saved
hashes. A change confined to the unused `evaluate()` reporting entrypoint is
accepted only after comparing the remaining module syntax with the hash-verified
`source.zip`. Changed inference functions still require the original sources.
`motion_only`'s fixed first panel is intentional
and its third panel is change from that reference, not motion ground-truth error.

The standard `motion_effect.gif` definition, adopted on 2026-10-15, is

\[
L(r,t)=I_{\mathrm{true}}(r+u_{\mathrm{true}}(r,t),t_0),\qquad
P(r,t)=I_{\mathrm{true}}(r+\phi_{\mathrm{motion}}(r,t),t_0),\qquad
E(r,t)=|P(r,t)-L(r,t)|.
\]

Here t0 is the model's motion reference time, not the first displayed midpoint.
Displacements are evaluated at each current time t. Both panels query the same
continuous true phantom intensity at t0; no learned intensity network enters
this comparison. [motion_visuals.py](motion_visuals.py) shares this definition
across the standard renderer, branch diagnostics and multi-run comparisons.
Display ranges remain fixed over time. This is an image visualization of motion;
direct displacement metrics and the existing time-varying branch-replacement
metrics are unchanged. GIFs remain opt-in.

## Other explicit analysis commands

`evaluation.summarize` regenerates `results/summary.csv`; `summarize_blocks` is a
compatibility alias to the same protocol-labeled index. `diagnose_branches` and
`compare_gifs` can read explicitly saved predictions or infer them from a model.
`compare_training` reads the compact metric record and any explicitly saved
checkpoints. These commands are never invoked automatically by training.
Known-shape geometry diagnosis remains specific to the toy phantom.

`moby_svd_baseline` computes the semiseparable baseline SS(r) for a dce_moby window,
with `--protocol heldout` (fit the training frames, interpolate held-out frames) or
`--protocol embedding` (fit and score every window frame). `moby_embedding_figures`
draws the embedding-study figures and table in the format of Lozenski et al. 2022 for
SS(r) against saved neural-field runs of the same protocol. `moby_branch_gifs` animates
a run's image, fixed-coordinate intensity and motion-only views; for long series,
`--frames` selects window frame ranges starting at frame 0 (e.g. `0:14401:50`, one frame
per breath) and `--name` prefixes the files.
`moby_lesion_curves` computes the lesion activity curves and their RRMSE (definition in
[METRICS.md](../METRICS.md) Section 3.6) for the whole lesion, its shell and its core, for
the truth, chosen SS(r) ranks and embedding-protocol runs; it rebuilds SS(r) from the
frame Gram matrix and checks it against the saved SS(r) results. `--data-file` reads a
local copy of the slice file with the recorded sha256.
`moby_reference_intensity` scores the intensity branch of embedding-protocol runs at the
frames where the true displacement (from `phantoms.moby_motion_slice`) is within 1e-3
grid spacings of t0's configuration ([METRICS.md](../METRICS.md) Section 3.7); its core
functions take 2D or 3D grids.
`moby_box_gif` draws the GIF of a 3D box run: truth (left) and NF (right) as
maximum-intensity volume renders with one fixed display range and camera; it needs
the optional PyVista. A run trained on the source phase files reads its truth, frame by
frame, from `--data-file`, an extracted file of its box over every series frame
(`moby_slice.extract_box`; box, extent and window times are checked), or else from the
source files. Its `--frames` may start at any window frame (a clip). Where the data and
the renderer are on different machines (the whole volume on Vista, without PyVista),
`--export FILE` writes the selected frames' truth and NF in raw p0 to an h5 file, with no
rendering. `--frames-file FILE` then draws the same GIF from that file alone. The file must
name the run, and its axes and frames must fit the run's extent and window. `--view POLAR
AZIMUTH` (degrees; polar from +z, azimuth from +x toward +y) replaces the default oblique
camera; `45 255` shows the whole-volume run's lesion, which the default view hides
behind vessels.
`series_score_plots` plots a run's saved per-frame RRMSE and SSIM and its ROI-mean curve
(the `activity_curve` of `metrics.json`, not the lesion curve) over time, from
`metrics.json` alone.
`moby_series_checks` is data only (no model): tissue mean curves over a whole slice
series, the time-grid resolution they need, the breathing periodicity, and the SVD of
frames of one respiratory phase (the rank of the intensity change without motion).

`moby_split_eval` re-scores saved dce_moby runs (from their `model.pt`) on the
alternate validation/test split of the midpoints and writes
`metrics_alternate_split.json`, leaving `metrics.json` unchanged; this compares
cosine runs with plateau-schedule runs on the same test frames. `moby_fit_gif`
draws the test frames by default for runs that use that split.

`monitor_samples.npz` stores fixed training/validation pool indices used by
`loss.csv`. The generator is independent of training batches, and validation has
no gradients. For block experiments, indices address the selected observed and
held-out pools respectively. `split.npz` preserves the corresponding exact masks.
