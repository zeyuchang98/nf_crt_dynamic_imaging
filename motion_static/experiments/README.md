# Reusable experiment template

`template.json` is the reusable experiment input. Copy it to a scratch
location, edit explicit settings, and run the shared trainer. Generated sweep
configurations do not belong in this directory; the only other inputs are the agreed
whole-series DCE-MOBY configurations (z = 100 slice and 64^3 lesion box), with their Vista job scripts in `vista/` (see
"Vista (TACC) runs"). Every run saves its resolved configuration in its own output folder.

## Data and model settings

The default benchmark is **complex, 64x64, 3 complete cycles, 379 training frames**:
time [-0.5, 2.5], 126 intervals per cycle and 378 unseen midpoint evaluation frames.
Phantom shapes, motion and brightness laws are unchanged.

The template retains the previous generic low-rank configuration's **rank 3,
8,000 steps and eight hash levels from 8 to 128**. These are editable starting
values, not a newly selected best configuration. Motion settings are now explicit;
they equal the previously inherited settings. The earlier rank-2 prototype can be
selected with `--rank 2`. Training remains observed-image MSE with no additional
regularization or branch supervision.

| Setting | Meaning |
|---|---|
| `model` | `nested_low_rank_hash_nf`, `low_rank_hash_nf`, `nested_hash_nf`, `nested_mlp`, or `hash_nf` |
| `rank` | Total rank including static intensity; reference intensity for nested, full image for motion-free |
| `encoding` | Intensity hash levels, features, table size, minimum and maximum resolution |
| `motion_encoding` | Independent overrides for `nested_low_rank_hash_nf`; scalar or `[x,y,t]` resolutions |
| `head_width`, `temporal_width` | Hash head and low-rank temporal MLP widths |
| `steps`, `batch_size`, `seed`, `threads` | Optimizer updates, samples per update, random seed and CPU threads |
| `hash_lr`, `mlp_lr` | Initial Adam rates; cosine schedules end at the selected step budget |
| `monitor_samples`, `monitor_seed`, `log_interval` | Fixed training/validation monitoring pools and recording interval |
| `evaluation_split` | `midpoints` by default; `blocks` remains an explicit separate protocol |
| `checkpoint_steps` | Optional intermediate saves; empty by default |
| `output.gifs` | Save GIFs under `visuals/`; false by default |
| `output.predictions` | Save one `predictions.npz`; false by default |

For `nested_mlp`, explicit `intensity_width` and `motion_width` may be added;
the retained defaults are 128 and 32. The direct `hash_nf` model retains its
built-in architecture and does not consume the nested model's encoding settings.
Model implementations and metric formulas are not changed by this template.

`low_rank_hash_nf` uses the existing low-rank module directly at observation
coordinates, without motion. `--rank` works for both low-rank models. The runner
removes inapplicable `motion_encoding` and `reference_time` fields for the
motion-free model and rejects the nested-only temporal penalty for it.

### Low-rank time network options

Both low-rank models keep `phi(q,t) = sum_k b_k(q) a_k(t)`. By default `a(t)` is
the Tanh MLP of width `temporal_width`. Optional `temporal_encoding: {"levels",
"features", "min_resolution", "max_resolution"}` replaces it with a dense 1D
multi-resolution grid ([models/time_grid.py](../models/time_grid.py)) plus a
ReLU MLP of width `temporal_width`; resolutions count cells over the whole time
span, and the grid table uses `hash_lr`. Optional `temporal_mlp_lr` sets the
time MLP's rate; it defaults to `mlp_lr`. Omitting both keys leaves existing
models, parameter groups and checkpoints unchanged.

### Oracle-branch diagnostics

`"oracle_branch": "motion"` or `"intensity"` replaces that branch of
`nested_low_rank_hash_nf` with the complex phantom's true field
([models/oracle_branches.py](../models/oracle_branches.py)) and trains only the
other branch from image MSE. Both branches are built first, so the learned
branch's initialization and the training batches match the same configuration
without an oracle. Only the complex phantom, midpoint split and reference time
-0.5 are accepted; the temporal penalty is rejected. Runs are labelled with
`true_motion_used_for_training` or `reference_intensity_labels_used_for_training`
and an `oracle_branch` summary column. They diagnose branch capacity and
identifiability; they are not reconstruction methods.

### Compute device

Optional `"device"`: `"cpu"` (default, unchanged), `"cuda"` (or `"cuda:N"`) or `"mps"`.
The model, training batches, validation frames, monitoring and evaluation run on that
device; batch indices are still drawn with the CPU generator, and `model.pt` is saved
on the CPU. GPU runs are not bitwise reproducible. Unavailable devices and oracle
branches with a GPU device are rejected. MPS accumulates monitoring MSE on the CPU,
since it has no float64.

### Embedding protocol (dce_moby only)

`"held_out_split": "none"` fits and scores every window frame, as in the embedding
study of Lozenski et al. 2022; nothing is held out or monitored. `metrics.json`
reports `all_window_frames`; the summary row is labelled "embedding, all frames". It
cannot be combined with the plateau schedule, which needs validation frames.

### Streamed source data and several processes (dce_moby, embedding only)

Instead of an extracted file (`data.file`), `data.source_root` reads the DCE-MOBY source
phase files directly ([phantoms/moby_source.py](../phantoms/moby_source.py)): the whole
volume, or a box with `data.box_start` and `data.box_shape` (x, y, z voxels, as
`moby_slice.py --box`). A box read this way equals the extracted box file bit for bit.
Frames are read from h5 one at a time; only the chunks overlapping the region are
decompressed. The `global_maximum` scale is the maximum over every source frame of the
region (the whole series), found in one pass before training, together with the ROI and
the monitor's fixed samples (the same rule and indices as in memory); the source files'
sha256 go to `config.json` (`data.source_sha256`).

Training and sampling ([streaming.py](../streaming.py), [distributed.py](../distributed.py)):
- Run with `--distributed` under `experiments/vista/train_multinode.sbatch` (one process per
  node) for several processes, or without it for one. Process p owns the contiguous
  window frames S_p (`data_parallel.frame_shards`), draws `batch_size / P` points per step
  from them, and the gradients `w_p grad(loss_p)`, `w_p = |S_p| / F`, are summed over
  processes, so every process makes the same update. Process 0 writes every file; the
  parameters are checked for agreement whenever losses are logged.
- `"frame_groups": {"frames_per_group": G, "steps_per_group": K}` keeps only G frames of a
  shard in memory: each round shuffles the shard into equal groups (sizes differ by one at
  most), and each group is trained for K steps; `steps` must be a whole number of rounds.
  Without `frame_groups` each process keeps its whole shard. See streaming.py for the
  sampling math (unbiased over a round, not per step, with groups).
- `"support_mask": true` (default false) restricts the points to the voxels with p0 > 0 in
  any window frame (the union over time, saved as `support_mask.npz`): batches and the
  monitor's fixed samples come from these voxels only, and the evaluation queries the model
  only there and sets the image to 0 elsewhere, then computes every metric as without a
  mask. The model is unchanged. A mask that holds every voxel changes nothing.
- Segments (`run.py --continue --out OUT`, with `--segment-minutes M` or `--segment-steps N`):
  the job starts the run in OUT, or continues it if it is paused, and pauses at the first
  log step after M minutes (from the process start) or N steps, saving
  `checkpoints/resume.pt` (weights, Adam, schedule, every process's random generators and
  frame groups); a continued run equals the run without breaks. Later segments reuse the
  first one's `scan.npz` (positive voxels, monitor values) and check the source files'
  sizes and modification times instead of hashing them again. A paused run continues only
  with the same settings, process count and code; a complete run is left alone, a failed
  one is refused. Scoring happens in the job that finishes the run; `config.json` lists
  the segments (`segments`).
- One process without `frame_groups` reproduces the in-memory run of the extracted file
  (same batches, weights and metrics; `tests/test_streamed_training.py`).
- Evaluation: each process scores its own frames from h5 and process 0 combines the sums;
  equal to the one-pass evaluation up to rounding. `output.predictions`, held-out splits
  and the plateau schedule are not supported for streamed data.
- `"excluded_phases": [..]` (in `data`) leaves out every frame of these respiratory phases
  (damaged files): they are not trained on, not scored and do not count for the
  `global_maximum` scale, and their p0 files are never read (known by the number in the
  file name; their frame times come from their own file if it opens, else from the same
  phase's p0_ref file). The window, its time bounds and the frame indices stay those of the
  whole series; `frames` counts the other window frames, and `data.excluded_window_frames`
  records how many were left out. evaluation/moby_truth_scores.py leaves them out too.

### Plateau schedule and early stop (dce_moby only)

`"schedule": "plateau"` replaces the cosine schedule and requires
`"held_out_split": "alternate_validation_test"`, which divides the held-out midpoints
into validation frames (window frames 1, 5, 9, ...) and test frames (3, 7, 11, ...).
Every `log_interval` steps the image MSE on all validation frames is evaluated after
the update. Optional `"plateau": {"factor", "patience", "threshold", "max_reductions"}`
(defaults 0.5, 3, 1e-3, 4) follows `torch.optim.lr_scheduler.ReduceLROnPlateau`:
after more than `patience` evaluations without a relative improvement of `threshold`,
all rates are multiplied by `factor`. The plateau after `max_reductions` reductions
stops the run; `steps` is only an upper limit. The weights with the lowest
validation-frame MSE are kept in `model.pt` and evaluated. Validation labels never
enter the loss; test frames are not used during training or monitoring. `config.json`
and `metrics.json` record `early_stopping` (kept step, stop step, reduction steps).
`metrics.json` reports `training_grid`, `validation_midpoints` and `test_midpoints`;
the summary row uses the test frames. Without `schedule` the cosine schedule and all
outputs are unchanged.

### Reconstruction from simulated CRT data (dce_moby slice, 2D)

An `"inverse"` entry trains from measurements instead of images (inverse/; inputs in
[inverse/](inverse/)). First build the operator and simulate the window's data:

```bash
python -m motion_static.inverse.crt_operator --data-file ~/Data/dce-moby/moby_z100.h5 --ring-spacing-mm 0.15
python -m motion_static.inverse.measurements --file ~/Data/dce-moby/moby_z100.h5 --first-frame 1250 --cycles 3 \
  --frames-per-cycle 50 --operator motion_static/results/inverse_data/crt_N248_fov37.2_R26.304_dr0.15_a1.npz
```

- `inverse.method`: `direct` (backpropagation through P_k) or `proximal` (ProxNF's splitting:
  a gradient step on the data term in image space with an exact line search, then fitting
  the field to the result; inverse/proximal.py). Both minimize the same objective.
- `inverse.measurements`: the file above; it must come from the same `data` window.
- `inverse.frames_per_step`: K whole frames per step (P_k needs every pixel of a frame).
- Proximal only: `inverse.outer_iterations`, `inverse.inner_steps` (Adam steps per proximal
  fit, a fresh optimizer with constant rates as in ProxNF), `steps` = their product, and
  `batch_size` random space-time points per inner step. POUnet: `inverse.coefficient_cg`
  `{max_iterations, tolerance}` (100, 1e-6, ProxNF) solves C exactly with psi fixed, then
  Adam updates psi alone; null updates both by Adam. `inner_loss.csv` holds every inner step.
  `inverse.frames_per_outer` (absent: every frame): J frames drawn anew without replacement
  every outer iteration (the ProxNF paper's subsets); the gradient step uses only them and
  the proximal fit keeps the model before the iteration as the target of the other frames
  (ProxNF's code). Not allowed with a penalty yet; the drawn frames go to `outer_frames.npy`.
- `inverse.regularizer`: `{"type": "none" | "squared_gradient" | "tv", "weight", "epsilon" (tv)}`.
- `inverse.monitor_frames`: null (all frames) or a fixed number of frames for the monitor.
- `inverse.warm_start`: group LSQR images from `frames_per_group` consecutive frames (36),
  `lsqr_atol` (`"proxnf"`, `"discrepancy"` (default, chosen 2026-11-18) or a number). POUnet:
  `partition_steps` (10,000) for psi; null disables it. Other models (required `fit_steps`):
  the field is fitted to the group images at the group center times, motion branch frozen.
- `model: "pou_net"` (inverse runs only): `pou` `{partitions, width, depth}` (10, 140, 4) and
  the rates `pou_lr`, `coefficient_lr`. psi's time input is one unit per sensor revolution
  (ProxNF's code) unless `pou.time_half_range` a maps the run's frames to -a..a.

Requires `held_out_split: "none"` (protocol E1: every frame has data and is scored) and the
cosine schedule. `loss.csv`/`loss.png` record the batch objective, the normalized data
fidelity on the monitor frames (about 1 at the noise level) and the truth RRMSE
(monitoring only). The final all-frame data fidelity is in `config.json`
(`inverse.final_all_frames`), the image metrics in `metrics.json` as for the embedding; both
come from one rendering pass, scored frame block by frame block (`output.predictions` is not
supported). `python -m motion_static.inverse.benchmark --config C --out F.json` times the
parts of a run. Long runs on a laptop need the lid open or power: macOS sleeps a closed
laptop on battery, which pauses the run.

Configs in [inverse/](inverse/): `window_*` are the smoke runs on frames 1250-1400;
`full_*` are the whole-series runs (frames 0-14400, 2026-11-19), whose penalty weights and
nested inner rates were chosen by the truth-free window checks (PROGRESS.md). Their
measurements: `--first-frame 0 --cycles 288` in the command above. `full_direct_pou` collapsed
to a near-static image and is not part of the comparison (kept as the record of that run).
`full_proximal_pou_time1` is `full_proximal_pou` with psi's time input on -1..1 over the
series (`pou.time_half_range: 1`, 2026-11-25) instead of -100..100 per revolution.

## Usage

From the repository root, inspect the resolved configuration without training or
creating output files:

```bash
python -m motion_static.run --dry-run
python -m motion_static.run --config /path/to/chosen.json --rank 2 --steps 24000 --dry-run
```

After choosing an experiment, run it explicitly:

```bash
python -m motion_static.run --config /path/to/chosen.json --name comparison_r2
```

CLI values override corresponding JSON fields. `--phantom simple` selects its
original one-cycle/64-frame sampling unless explicit `--cycles`/`--frames` are also
provided. A single-cycle complex comparison must explicitly use `--cycles 1
--frames 64`. The model, rank, step budget and hash settings should be reviewed
before each new comparison; the directory name is not a configuration.

Block holdouts use `block_split: {"block_shape": [8, 8, 2], "test_fraction": 0.2,
"seed": 0}` unless supplied explicitly. The existing block algorithm requires
exact divisibility; 379 frames are incompatible with a temporal block size of 2.
The runner rejects that combination rather than modifying the protocol. Choose
compatible settings only as part of an explicitly agreed block experiment.

### Vista (TACC) runs

[dce_moby_full_series.json](dce_moby_full_series.json) is the input for the whole
DCE-MOBY z = 100 series on Vista (all 14,401 frames, protocol A, R = 3, `device` cuda;
its data path is Vista's). [vista/train.sbatch](vista/train.sbatch) runs one
configuration on one GH200 node, using the venv `$WORK/envs/nf-crt` (Python 3.11 module,
torch with CUDA); see `PROGRESS.md` for its setup. From the repository root on Vista:

```bash
sbatch -p gh-dev -t 02:00:00 motion_static/experiments/vista/train.sbatch motion_static/experiments/dce_moby_full_series.json NAME
```

[dce_moby_box64_full_series.json](dce_moby_box64_full_series.json) is the same design for
the 3D 64^3 lesion box (`moby_slice.py --box 93 161 65 64 64 64`): intensity hash 8-128
cells per axis (2^19), motion 2-8 cells per spatial axis and 384-1536 in time. Since
2026-11-12 it is the formal run's input (agreed with the user): 1,220,000 steps (e01's
21 samples per point), motion table 2^21 so every motion level is dense, checkpoints at
steps 400,000 and 800,000; the 10,000-step throughput trial used motion 2^17 and no
checkpoints (its `config.json` keeps them). Since 2026-11-17 it reads the source files
(`data.source_root`, the same box and frames; the 2-node check found the same scale as the
box file) so that it runs on several nodes, without frame groups or a support mask; the
user chose 32 nodes and a 5 h limit:

```bash
sbatch -p gh -N 32 -t 05:00:00 motion_static/experiments/vista/train_multinode.sbatch motion_static/experiments/dce_moby_box64_full_series.json NAME
```

[dce_moby_whole_full_series.json](dce_moby_whole_full_series.json) is the whole 248 x 248 x
200 volume over all 14,401 frames (no `box_start` or `box_shape`, no support mask), with the
settings agreed with the user on 2026-11-19. The encodings' cell counts are per axis of the
data's bounds (37.2 x 37.2 x 30 mm instead of 9.6 mm), so they are scaled to keep the box's
cells per mm: intensity 31-496 cells in x and y and 25-400 in z (box 8-128), motion 8-31 and
6-25 in space (box 2-8) and 384-1536 in time as before; both hash tables 2^22 (72,746,801
parameters). The sampling keeps the box's 21 samples per voxel and frame: 224,000 steps of
16,777,216 points, i.e. 64 processes of 262,144; the same learning rates and cosine schedule;
checkpoints at the box's fractions (steps 73,500 and 147,000). Each process holds its 225-226
frames, about 11 GB. The user chose 64 nodes and 24 h, pausing at 21 h if training is not
done (then continued with `--continue`):

```bash
sbatch -p gh -N 64 -t 24:00:00 motion_static/experiments/vista/train_multinode.sbatch motion_static/experiments/dce_moby_whole_full_series.json NAME --continue --segment-minutes 1260
```
[dce_mobyx_box64_full_series.json](dce_mobyx_box64_full_series.json) is the box run's input
for the new data (`dce-mobyx/pipeline2`, read through the links in
`$WORK/dce-mobyx-pipeline2`): every setting of `dce_moby_box64_full_series.json`, with the
box start (161, 93, 65), the old box with x and y swapped as in the new data (the same
tissue); every one of the 14,401 window frames is trained on. Chosen by the user on
2026-12-16. Phases 35-38 were left out (`excluded_phases`) while their files were damaged;
the regenerated files passed `evaluation/moby_file_scan.py` and the user added them back on
2026-12-17 (PROGRESS.md). Not submitted yet; the node count and time limit are to be
agreed.

3D box data take `"held_out_split": "none"` (embedding) or `"midpoints"` (even window
frames observed, odd frames only scored, as on the slice); the alternate split and the
plateau schedule are not implemented for 3D.

[box64_window_tuning/](box64_window_tuning/) holds the inputs of the 3D settings tuning on
the 64^3 test window (frames 1250-1400, `moby_box64_f1250_1400.h5`), held-out midpoints:
R = 2 and the time grid 3-48 of the 2D window design, motion table 2^17, 12,800 steps at
batch 65,536 (42 samples per training point, as the best 2D tuning budget), seed 0.
Round 1: `table19_space2-8_time16` (the 2D window design in 3D) and, with the intensity
table 2^22, motion 2-8, 1-4 or 1-2 cells per spatial axis by 4-16, 4-32 or 4-64 cells in
time (`table22_spaceS_timeT`). Each run is one short `gh-dev` job:

```bash
sbatch -p gh-dev -t 00:45:00 motion_static/experiments/vista/train.sbatch motion_static/experiments/box64_window_tuning/table19_space2-8_time16.json NAME
```

Extra arguments go to `run.py` (for example `--steps`). The job log, with the peak host
memory, and a per-minute GPU record are moved into the run folder.

[vista/evaluate.sbatch](vista/evaluate.sbatch) runs one evaluation module on a CPU node,
for example the SS(r) baseline of the whole series:

```bash
sbatch -p gg -t 12:00:00 motion_static/experiments/vista/evaluate.sbatch motion_static.evaluation.moby_svd_baseline RUN --out NEW --protocol embedding --max-rank 60
```

Its log (code commit, thread counts, peak host memory) stays in `motion_static/results/`. It sets
numpy's BLAS threads to the node's cores and torch's to 16, since TACC jobs start with 1.

[vista/truth_scores.sbatch](vista/truth_scores.sbatch) scores a 3D run against the new
DCE-MOBY truth (`evaluation/moby_truth_scores.py`, METRICS.md 3.11) as a job array of
one-node tasks, each scoring its share of the 200 respiratory phases (about 45-64 s per
phase on a GH200 GPU, 2026-12-22); merge the partials afterwards, anywhere, since they hold
sums only:

```bash
sbatch -p gh -t 01:00:00 --array=0-7 motion_static/experiments/vista/truth_scores.sbatch RUN OUT --epsilon 1e-6 --artery-connectivity none --device cuda
python -m motion_static.evaluation.moby_truth_scores merge --out OUT
```

[vista/train_multinode.sbatch](vista/train_multinode.sbatch) runs a streamed source-data
configuration (see "Streamed source data and several processes") with one process per
node; choose the node count with `-N`:

```bash
sbatch -p gh -N 4 -t 02:00:00 motion_static/experiments/vista/train_multinode.sbatch CONFIG NAME
```

[vista/submit_chain.sh](vista/submit_chain.sh) submits a streamed run as a chain of short
`gh` jobs (afterok dependencies), each one `--continue --segment-minutes MINUTES`; MINUTES
must leave time in each job for the checkpoint and, in the last one, for the scoring:

```bash
motion_static/experiments/vista/submit_chain.sh JOBS NODES TIME MINUTES CONFIG NAME
```

[dce_moby_box64_source_check.json](dce_moby_box64_source_check.json) is the 2-node check
(passed on Vista, job 1147432, 2026-11-16; see PROGRESS.md): the formal full-series model on the 64^3 box read from the source files, test
window 1250-1400 (151 frames), 2,000 steps, frame groups of 40 frames for 250 steps
(2 groups per round, 4 rounds), no checkpoints.

## Output and later visualization

Normal runs save `config.json`, `metrics.json`, `loss.csv`, `loss.png`, `model.pt`,
`monitor_samples.npz`, `source.zip` and `run.log`. See the [main guide](../README.md).
`loss.csv` includes batch losses, fixed training/validation losses, elapsed time
and each optimizer group's next learning rate. Monitoring indices are retained
for exact loss rechecks; they never replace the full evaluation set.

```bash
python -m motion_static.evaluation.render /path/to/run --views intensity motion
python -m motion_static.evaluation.render /path/to/run --views image motion_only
```

Rendering uses the saved checkpoint and evaluation times without training. It
checks model/config consistency and numerical source hashes. If code has changed,
use the run's saved `source.zip` in a separate checkout. Existing model, metrics
and loss records are not rewritten by rendering. `motion` means a visualization
with true intensity; direct displacement errors remain in `metrics.json`.

The optional historical 36-setting generator in `hash_sweep.py` remains available
for explicitly requested comparisons. It requires a fresh `--config-dir` outside
`experiments/` and `results/`, records source/config hashes and uses the same flat
outputs. It no longer publishes artifacts or generates GIF comparisons
automatically. No batch experiment was launched during this cleanup.

## Approved baseline comparison (2026-10-14)

The user selected the earlier visually preferred 8-level, 8-to-128 configuration,
with 8,000 updates per run. The five jobs are nested hash, low-rank + motion R=2,
and motion-free low rank at R=8,16,24. All share the complex 64x64, 3-cycle/379-frame
benchmark, seed 0, batch size 4096, CPU with four threads, Adam hash/MLP learning
rates 0.01/0.001, a cosine schedule, head width 64 and temporal width 32 where
applicable. Only observed image MSE is optimized. Monitoring uses seed 2026 and
65,536 fixed samples per split; logs are saved every 500 steps and at step 1.

The shared [baseline script](../baselines.py) prepares explicit inputs outside
this directory and runs serially through the same trainer:

```bash
python -m motion_static.baselines prepare --config-dir /tmp/baselines_20261014_8k
python -m motion_static.baselines run --config-dir /tmp/baselines_20261014_8k
```

Preparation freezes input/source hashes. Execution pulls with `--ff-only` before
each run and stops if code changes or an existing run is incomplete. Completed
matching runs can be reused. Run directories remain flat under `results/`.
GIFs, prediction arrays and intermediate checkpoints stay disabled.

Select the best motion-free rank using the final fixed midpoint validation image
MSE; exact ties choose the smaller rank. There is no early stopping or checkpoint
selection. All candidate records and models are retained, and
`results/baselines_20261014_8k_selection.json` identifies the selected model and
reports full-grid midpoint RRMSE/PSNR/SSIM for all three candidates.
The same midpoints are used for selection and reporting, so these are validation
comparisons, not an independent test. Equal seeds do not imply identical initial
parameters or training batches when model sizes differ; monitoring indices are
identical. This is a single-seed comparison, with no claim of convergence.
