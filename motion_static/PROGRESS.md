# Motion and Intensity Separation: Current Progress

Last updated: 2026-12-28.

## Hand-off: where the 3D work stands (2026-12-28)

Read this first when continuing in a new chat; the dated sections at the end hold the details.
The newest results are in the error analysis of the box run (2026-12-28, last sections; METRICS.md 3.12).

**Scope and data.** 3D only from 2026-12-27 (user). New DCE-MOBY data with truth on Vista:
`$WORK/dce-mobyx-pipeline2` -> `/work/03453/villa13/vista/proj/dce-mobyx/pipeline2` (p0, p0_ref,
disp, indicators; phases 35-38 regenerated and back in use since 2026-12-17). The user's plan
is in Overleaf `zeyu_motionIntensityNF`, `2026_12_11_Plan_3D_Embedding.tex` (clone in
`~/Documents/PhD/Presentations/motion-aware-nf/zeyu_motionIntensityNF`; Sections 1-7; a Section 8
on anchors was added and removed again on 2026-12-27). Score definitions: METRICS.md 3.11.

**The box run and its evaluations.** Run
`results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/` (job 1246669; box start (161, 93, 65),
64^3, all 14,401 frames, R = 3, f(x, t) = J(x + d(x, t), t) with d(x, t0) = 0 at frame 0 only;
`model.pt` is on Vista only). Scores use B = B_0 (epsilon 1e-6, 198,524 voxels), no artery points,
and give nRMSE with RRMSE beside it, in percent (user's preference).

| Evaluation (folder) | Job | Result |
| --- | --- | --- |
| Raw truth scores (`truth_scores/`) | 1262116 | E_fit 3.17% (RRMSE 2.45%); E_mot 96.4%; E_int 117% (91.3%); tumor-core curve 3.16%, tumor curve 142% |
| Motion arrows (`motion_slices/`) | 1279597 | J's anatomy sits about 0.37-0.41 mm along the breathing direction from phase 0, at every checked frame including frame 0 |
| Aligned scores (`aligned_scores/`) | 1281731/1281732 | one fixed per-voxel map g_bar (time mean of e): E_mot 25.6% (38.2% of u - u_bar), E_int 14.7% (11.5%), tumor curve 6.4%; the reference choice was 93% of the raw squared motion error |
| Error analysis (`error_analysis/`) | 1285815/1285816 | J read through g_rest (map from the phases at rest): E_int 1.81%; motion slope 0.75, correlation 0.93, error 90% per-voxel amplitude, largest in flat tissue |
| 3D page, truth against model (`volume_view/volume_view.html`) | 1285982 | image, intensity (through g_rest) and motion; one breath and the contrast over time |
| Best rank of p_ref (`rank_check/`) | 1281982 | one gap after R = 3 (sigma_3/sigma_4 = 10.3); best rank-3 error 0.36% RRMSE (0.46% nRMSE); the one-phase data rule also gives 3 |

**What the evidence says.** (1) The raw motion and intensity scores are dominated by the model's
choice of reference: the anchor fixes d only at t0, J sits near the average breathing position
(its uniform part within 0.046 mm of the true average u_bar) plus a 0.19 mm non-uniform warp.
(2) J does not move measurably with the breathing (aligned E_int is the same at every breath
position). (3) After alignment the motion error follows u - u_bar at 35-50% of it. The
earlier reading "50-65% of the true amplitude" is withdrawn (2026-12-28): it took all of this error
for amplitude loss; three saved planes give a slope of 0.82. (4) Rank is not the
cause of the remaining 14.7% aligned E_int (rank-3 bound 0.46%). (5) Its cause is the map g_bar, not J:
through g_rest E_int is 1.81% (error analysis, 2026-12-28). The main error of the model is a motion
amplitude that is too small in flat tissue.

**User decisions (2026-12-27).** Align at evaluation first (done). Retraining with anchors at
every phase-0 frame: set aside ("I don't like this multi anchor approach"). The user prefers to
change the intensity rank or add a loss term; the rank check found R = 3 right.
**User decision (2026-12-28).** Keep R = 3.

**Open, for the user to decide (nothing is implemented for training):**
1. Fixing the reference in training. Proposed, not approved, plan not written: a zero
   time-average motion loss, lambda |mean_t d(x, t)|^2, in place of the frame-0 anchor (needs no
   breathing signal; makes the reference the average position). It changes the evaluation
   convention: compare motion with u - u_bar and read J at X + u_bar (u_bar from the truth, not
   fitted). Costs: one weight lambda, extra motion queries per step.
2. Closed 2026-12-28: the user keeps R = 3. (R = 4 would lower the best tumor curves from about
   3-4% to about 1%; pooled change 0.36% -> 0.22%.)
3. Answered 2026-12-28 (error analysis): the motion error falls with the image gradient and is 90% a
   per-voxel amplitude error. Open: whether to add a motion prior (for example spatial smoothness).
4. Answered 2026-12-28 (error analysis): the source is the alignment map g_bar, not J.
5. Per-frame raw E_mot at phases 50, 100, 150 (u about 1e-8 mm, so the ratio is meaningless): also
   leave them out like phase 0?
6. Stage D, the whole volume: artery points and the node count and wall time.

**How to rerun the evaluations** (each module's docstring has the commands; all on Vista through
Slurm, never on a login node): truth scores `experiments/vista/truth_scores.sbatch`
(`evaluation/moby_truth_scores.py`, array of 8 + local `merge`); aligned scores
`experiments/vista/aligned_scores.sbatch` (`evaluation/moby_aligned_scores.py`: `motion` array,
then `aligned` array with `--dependency=afterok:ID`, then local `merge`; the motion partials,
8 x 7.6 MB, are not in git); rank check and motion arrows through `experiments/vista/evaluate.sbatch`
(`evaluation/moby_rank_check.py`, `evaluation/moby_motion_slices.py`). Vista: the user logs in
(`ssh vista.tacc.utexas.edu`, shared ControlMaster socket); gh-dev allows 1 running job;
Vista's sbatch prints a banner to stdout, so take the job id from "Submitted batch job"; do not
pull on Vista while submitted jobs that read the code are pending.

## Earlier status (2026-11-18; 2D items from 2026-10-30; for the 3D work see the hand-off above)

Summary for continuing on another machine; details and links are in the dated sections
at the end of this file.

- **Data in use:** DCE-MOBY z = 100 slice, window frames 1250-1400 (26.5-34.0 s, three
  breaths, 248 x 248), file `~/Data/dce-moby/moby_z100.h5` (sha256 `89958d21...59da`; the
  Vista copy is in `$WORK/moby_slice/`).
- **Best setting (held-out protocol B):** J5 structure with intensity hash 8-512 (table
  2^19), batch 16,384, rates 0.01/0.001 and the plateau schedule: 11.96% +- 0.28
  test-frame RRMSE, PSNR 51.73 dB, SSIM 0.9985 (776,062 parameters, 3.1 MB checkpoint).
  Cosine 12k steps gives 12.18% +- 0.32 at a third of the time.
- **SS(r) comparison:** on the held-out test frames the NF is slightly better than every
  SS(r) (floor 12.12%, frame interpolation). Under the embedding protocol A (all frames
  fitted and scored) SS(r) is more parameter-efficient on that window: SS(13) 5.18%
  versus NF 8.86%. On the whole series (14,401 frames, protocol A) the NF is more
  efficient: 4.10% with 1.31 M parameters versus SS(17) 4.82% at the same size; it lies between SS(20)
  and SS(21) (single seed). Lesion activity curve RRMSE (Lozenski et al. 2024's LAC,
  2026-10-30): whole lesion NF 0.41% versus SS(17) 1.10% and SS(21) 1.07%.
- **Branches:** the learned motion matches the size and direction of the small in-plane
  outline motion (about 1.5 px) and halves the outline mismatch; the intensity branch
  still carries organ-edge changes, possibly from out-of-plane motion.
- **Code:** `device` option (cpu, cuda, mps; CUDA verified on Vista 2026-10-26), `held_out_split`
  (midpoints, alternate_validation_test, none), plateau schedule, SS(r) baseline,
  embedding figures, branch GIFs (with frame subsets), whole-series data checks,
  time-chunked SSIM, Vista job scripts, lesion activity curves, streamed source data over several processes
  (2026-11-16), optional support mask, resume over segments (2026-11-17), the 2D inverse
  problem (2026-11-18), per-frame score plots (2026-11-20), the 2D inverse evaluator
  (2026-11-27). 224 tests pass (2026-11-27) in this machine's `nf-crt` conda
  environment (Python 3.11, torch 2.14.0, numpy 1.26.4, h5py 3.16.0); 136 passed earlier
  in the second machine's `.venv-hash-sweep` and Vista's `$WORK/envs/nf-crt`.
- **Comparisons:** cross-run figures, tables and evaluation records are in
  [comparisons/](comparisons/) (one folder per comparison with a README; index in
  [comparisons/README.md](comparisons/README.md)); `results/` holds single runs (2026-11-29).
- **Local only on the second machine (not on GitHub):** `model.pt` of the DCE-MOBY runs
  (33 files, 116 MB) and `predictions.npz` (14 files, 454 MB). Re-scoring, branch GIFs
  and the embedding figures need `model.pt`.
- **Full-series run on Vista (2026-10-26/29):** agreed: protocol A, no
  model change, rank from a data-only check; a breathing-phase motion input (M2) is
  recorded as an idea only. Data-only checks done: the contrast change has rank 3,
  the kinetics are slow (fastest rise 23 s) and breathing repeats only approximately
  every 50 frames. Adopted: R = 3 and an intensity time grid of at most 288 cells, on
  all 14,401 frames. Time-chunked SSIM is implemented and the GPU works on Vista
  (`$WORK/envs/nf-crt`). A 10k-step trial of the draft design (job 1102639, 18 min on
  one GH200) gave 10.61% all-frame RRMSE, 54.4 ms per step at batch 65,536 and a
  67.7 GB host-memory peak; the per-frame error depends strongly on the breathing
  phase. SS(r) on the full series (job 1104733) is done: 4.82% RRMSE at r = 17, the
  rank closest to the NF's parameter count; the trial lies between SS(6) and SS(7).
  The formal run (288k steps, job 1104729, 5.1 h of training) gave 4.10% all-frame
  RRMSE, PSNR 62.92 dB, SSIM 0.99977. Frame 0, the motion reference t0, still fits
  worst (54%), and the learned motion never returns to t0's geometry. Branch GIFs A
  and B and the embedding figures are done (GIF A on its second submission, 1109328).
  The source data's `motion_vectors.h5` holds 3D displacements from respiratory phase 0
  on the full-body grid (inspected 2026-11-04; see the last section). Scored against the
  289 frames in t0's configuration (METRICS.md Section 3.7), the formal run's intensity
  branch has 53.4% RRMSE: it is not in t0's geometry.
- **3D lesion box (2026-11-09 to 11-13):** a 64^3 box around the lesion (9.6 mm, 0.15 mm
  voxels) over all 14,401 frames (`$WORK/moby_box/moby_box64_full.h5`, 11.9 GB) and the
  test window 1250-1400 (local copy). Code: 3D nested low-rank model (4D motion hash,
  three motion components), on-demand coordinate rows, streamed evaluation, held-out
  midpoints in 3D, truth | NF volume GIF; 158 tests pass. 10k-step trial on the full
  series (0.17 samples per point): 11.78% all-frame RRMSE, 84.3 ms per step. Window
  tuning round 1 (ten runs, midpoint RRMSE): the 2D window design carried to 3D is best
  (16.67%); finer motion time axes interpolate worse; but the mean of the two
  neighbouring training frames gives 16.19%, so this metric does not separate the NF
  from a cross-fade, and the phantom's fast-phase motion is unevenly sampled in time.
  The user stopped tuning there. Formal full-series input agreed (1.22 M steps, motion
  table 2^21, 6.6 M parameters, about 29 h on one node); its job queued 22.5 h on `gh`
  and was cancelled. Streamed training is now implemented (2026-11-16): the source phase
  files are read directly, frame by frame (box or whole volume), with frame shards over
  processes and frame groups per round; tested locally (gloo) and checked on 2 Vista nodes
  (NCCL, job 1147432, 2026-11-16): about 51 ms per step at batch 65,536.
  The formal box run (32 nodes, 21.5 ms per step) finished on 2026-11-20 as one long job
  continuing a copy of the chain's first 2 h segment: all-frame RRMSE 2.47%, PSNR 62.99
  dB, SSIM 0.99974; frame 0 fits worst (80%); a per-frame score plot and a truth | NF GIF
  of one frame per breath were made locally. The whole-volume run (248 x 248 x 200, no
  mask, 72.7 M parameters, 64 nodes, two jobs, 0.375 s per step) finished on 2026-11-24:
  all-frame RRMSE 4.67%, SSIM 0.99986, ROI-mean curve 0.50% (not comparable with the box's
  scores: about 60% of the volume is zero background). Slurm marks its second job FAILED:
  processes waiting at the final gather of the scores hit the 600 s NCCL timeout, as
  process 0 was writing the complete results. Its truth | NF volume GIF of window frames
  1250-1400 (2026-11-30) was exported on Vista and drawn locally.
- **2D inverse problem (started 2026-11-18):** plan agreed with the user (last section):
  caSRT's circular Radon transform on the 248^2 grid, ProxNF's 2D geometry and noise
  (R = 26.3 mm, 5 + 5 views per frame rotating 5 degrees, dr = 0.15 mm, sigma = 4% of
  the maximum datum), direct backpropagation and ProxNF's proximal splitting, each with
  POUnet and the nested model. Stages 1-2 done: operator, window measurements, direct
  backpropagation, POUnet and its warm start (204 tests pass; 10-step checks of both models
  on MPS). Warm-start LSQR stops at the noise level (user's choice). Stage 3 done:
  proximal splitting for any model, ProxNF's CG coefficient update for POUnet (212 tests).
  Stage 4 done: smoke runs of all four combinations on the window run and record completely
  (untuned; not a method comparison). Stage 5 done: on this machine (M4, 24 GB, MPS) all four
  combinations run on the whole series, 14,401 frames (peak 9.5-13.2 GiB after three memory
  fixes), so the data, not memory, set the longest range. Whole-series runs (2026-11-19/20):
  proximal nested 36.6%, proximal POUnet 47.5% all-frame RRMSE; direct POUnet dropped.
  2026-11-25: ProxNF's per-revolution time input (-100..100 on 200 revolutions) makes psi
  jitter frame to frame; the user chose -1..1 over the series for the ProxNF baseline
  (`pou.time_half_range`), all frames per outer iteration. The rerun removes the jitter but
  scores 49.2% (final DF 1.229, as before). A single hash-grid baseline (one (x, y, t) grid,
  1.29 M parameters, proximal nested's settings; 2026-11-26) scores 47.4% (final DF 1.237) in
  about 3.0 h of compute, 2.6 times faster per outer iteration than nested (36.6%, 7.8 h).
  2026-11-27: a reusable evaluator (`evaluation/inverse_evaluate.py`, METRICS.md 3.8) adds
  the space-time SSIM with ProxNF's data range (the reconstruction's max - min), curve
  RRMSE at fixed tumor core, shell and artery pixels, and the lesion LAC RRMSE; nested is
  best on every score. 2026-11-29/30: nested with ProxNF's penalty (squared gradient 1e4, the
  same problem as proximal POUnet) scores 46.5% (final DF 1.212, 8.1 h): better than both
  POUnet runs on every score, by about 1 point of RRMSE, but 10.0 points worse than nested
  without a penalty; its truth RRMSE rises during training as POUnet's does. 2026-11-30:
  proximal POUnet without a penalty (time -1..1) scores 41.3% (final DF 1.133, 0.84 h), so of
  the 12.7-point gap from the ProxNF baseline to nested, dropping the penalty gives 8.0 points
  and the representation 4.7 (its section). 2026-12-08: penalty tuning by Morozov's
  discrepancy principle agreed with the user (local convergence checks without a penalty
  first, then the weight sweeps on Vista, later also in 3D). POUnet convergence check done:
  1,000 / 10,000 psi steps per outer iteration end at DF 1.103 / 1.084 (RRMSE 42.0% / 42.8%),
  still falling and above 1 after 125 outer iterations. Nested with 1/4 random frames per outer
  iteration on the window: DF 0.907 after 25 passes (every frame: 1.024), RRMSE 45.2% (43.6%);
  on the whole series: DF 1.066 after 25 passes in the same time (every frame: 1.126), RRMSE
  33.9% (36.6%), both still falling (last section).
- **New DCE-MOBY data (2026-12-16):** `dce-mobyx/pipeline2` adds the truth: p0_ref (the frames in
  the reference configuration), disp (u_i per respiratory phase) and reference indicators. The
  user's plan of 2026-12-11 (3D embedding of box and whole volume, scores E_fit, E_mot, E_int and
  point curves, METRICS.md 3.11): readers, score code and data checks done. p0 and p0_ref of
  respiratory phases 35-38 were damaged; they were left out for a day (`data.excluded_phases`)
  and, regenerated by the data owner and passing the scan, added back by the user on
  2026-12-17. The new data's x and y are the old data's y and x. Box run (start [161, 93,
  65], all 14,401 frames) complete (job 1246669, 2026-12-18, 7 h 16 min): image fit as the
  old box run's (relative L2 2.467% vs 2.472%). Raw truth scores (epsilon 1e-6, no artery
  points, job 1262116, 2026-12-23), nRMSE (RRMSE): E_fit 3.17% (2.45%), E_int 117% (91.3%);
  E_mot 96.4% (its own ratio |e|/|u|); tumor-core curve 3.2% (1.2%), tumor point 142% (38%).
  Motion arrows (2026-12-27): the true motion in the box is nearly a uniform shift along
  (y, z); the model's J sits about 0.3 mm along that direction from phase 0, and its motion
  amplitude is about 79% of the truth's. A nearly constant 0.37 mm motion error wherever u = 0 points to an
  offset between the model's reference configuration and phase 0. The user chose (2026-12-27)
  to align at evaluation first (one fixed per-voxel map fitted with the true motion, plus a
  translation-only comparison; METRICS.md 3.11); a retraining with anchors at every phase-0
  frame was discussed and set aside by the user. Aligned scores (jobs 1281731/1281732): E_mot
  96.4% -> 25.6% (38.2% of the motion around its mean), E_int 117% (91.3%) -> 14.7% (11.5%),
  tumor curve 142% -> 6.4%; the reference choice was 93% of the raw squared motion error (last
  section). Best rank of p_ref (job 1281982): R = 3 confirmed (best rank-3 error 0.36%). From
  2026-12-27 all new tests are 3D only (user). Current open decisions: the hand-off at the top.
- **Open, to decide with the user:** more spatial compression
  for 3D (Umberto, 2026-10-25: e.g. hash-table size); the NF budget under protocol A;
  POUnet as a later baseline.

## Goal and current baseline

Represent real dynamic objects for PACT reconstruction, including both motion and
genuine brightness changes. Current experiments fit toy images directly. A 2D circular
Radon transform operator and simulated measurements exist since 2026-11-18 (last
section); no reconstruction from measurements has been run yet.

The default data are the **complex 64x64 phantom, 3 complete cycles, 379 training
frames**, time [-0.5, 2.5], 126 intervals per cycle, and 378 unseen midpoint frames.
The phantom has an elliptical body, two spots, x/y translation, unequal x/y
expansion, and global/local brightness changes. The multicycle extension retains
these dynamics and doubles the original temporal sampling density.

The maintained input is [experiments/template.json](experiments/template.json).
It retains the previous generic configuration's rank 3, 8k steps and eight-level
8-128 hash settings. These are editable starting values, not a new best-setting
claim. R=2 remains the working research prototype; select it explicitly when
planning a run. Rank, budget and architecture changes require an agreed experiment.

## Current best results (2026-10-15)

Best joint models (both branches learned, no ground-truth branch), with the earlier
joint baseline for reference. Details are in the dated sections below.

| Metric | Joint baseline | J1 | J3 | **J5 (best)** |
|---|---:|---:|---:|---:|
| Motion cells space / time; time network; steps | 8-32 / 8-32; Tanh MLP; 8k | 2-8 / 8-32; grid 96; 8k | 2-8 / 4-16; grid 48; 8k | **2-8 / 4-16; grid 48; 24k** |
| Image RRMSE / PSNR (dB) / SSIM | 5.36% / 46.11 / 0.998119 | 1.51% / 57.12 / 0.999881 | 1.63% / 56.43 / 0.999839 | **0.92% / 61.42 / 0.999939** |
| Ref. intensity RRMSE / PSNR (dB) / SSIM | 52.03% / 27.87 / 0.880784 | 40.61% / 30.02 / 0.921483 | 22.51% / 35.15 / 0.971153 | **9.61% / 42.54 / 0.994251** |
| Ref. center / spot curve RRMSE | 79.45% / 22.37% | 1.20% / 0.83% | 0.81% / 0.74% | **0.36% / 0.36%** |
| Motion EPE RMSE / mean / max (px) | 4.860 / 4.188 / 15.21 | 1.076 / 0.968 / 3.22 | 0.636 / 0.581 / 2.04 | **0.336 / 0.291 / 2.04** |
| Motion vector RRMSE / folding | 80.07% / 31.39% | 17.72% / 0 | 10.48% / 0 | **5.53% / 0** |
| Fixed training / validation MSE | 2.560e-05 / 2.613e-05 | 1.976e-06 / 1.783e-06 | 2.282e-06 / 2.128e-06 | **7.412e-07 / 7.272e-07** |
| Parameters / training seconds | 224,372 / 265 | 85,102 / 223 | 79,336 / 264 | 79,336 / 876 |

Links: [baseline](results/baselines_20261015_8k_low_rank_motion_r2_m32/metrics.json),
[J1](results/joint_tuning_20261015_8k_j1_mt8-32_grid96/metrics.json),
[J3](results/joint_tuning_20261015_8k_j3_mt4-16_grid48/metrics.json),
[J5](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/config.json) (config) /
[metrics](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/metrics.json).
Zero-motion foreground EPE RMSE is 6.070 px.

Single-branch diagnostic upper bounds use one ground-truth branch, so they are not
reconstruction methods:
[E4](results/intensity_fit_20261015_8k_e4_grid_c3-96/metrics.json) (true motion,
time grid 3-96) gives image 0.42% and reference intensity 0.35%;
[M1c](results/motion_fit_20261015_8k_m1c_s2-8_t8-96/metrics.json) (true
intensity, motion cells [2,2,8]-[8,8,96]) gives image 0.42%, EPE 0.129 px and no
folding.

**J5 run name** `joint_tuning_20261015_24k_j5_mt4-16_grid48`:
- `joint`: both branches learned.
- `tuning`: part of the config-only reference-frame tuning series.
- `24k`: 24,000 updates of 4,096 sampled space-time points; the cosine rate ends
  at step 24,000.
- `j5`: fifth run in that series.
- `mt4-16`: motion hash time axis, 4 to 16 cells over [-0.5, 2.5] in eight levels
  (about 5.3 cells, or 24 frames per cell, per cycle at the finest level).
- `grid48`: the intensity time network is a six-level 1D grid with 3 to 48 cells
  (16 cells per cycle at the finest level).
- Not in the name: complex 64x64, 379 frames, R=2, seed 0, motion space 2-8
  cells, intensity spatial hash 8-128, hash/MLP rates 0.01/0.001, image MSE only,
  t0=-0.5. The `config.json` is authoritative; the name is only a label.

**Metric domains:**
- All RRMSE, PSNR, SSIM, curve and motion values here are from the 378 unseen
  midpoint frames (`unseen_time_midpoints`, `motion.midpoint`).
- Image and reference intensity cover the full 64x64 grid (ROI values are
  nearly identical). Motion EPE, vector RRMSE and folding use the true
  foreground mask.
- Fixed training/validation MSE are on fixed 65,536-point subsamples of the
  training frames and midpoint frames.
- The ad hoc first-frame error quoted below for the jump uses training frame t0.

**Limits:** single seed. J5's reference intensity is just under 10%, and a small
reference-frame jump at t0 remains (first-frame image error 8.77%).

## Representation and conventions

$$
q=r+\phi_{\mathrm{motion}}(r,t),\qquad
\hat I(r,t)=\phi_{\mathrm{intensity}}(q,t),\qquad
\phi_{\mathrm{intensity}}(q,t)=\sum_{k=1}^{R} b_k(q)a_k(t).
$$

The spatial hash produces R bases; a small temporal MLP produces R coefficients.
R is the total rank, including static intensity. There is no extra residual or
nonlinearity after the inner product. Motion is a backward displacement to the
reference frame, anchored by subtracting its output at t0=-0.5, so it is exactly
zero at the first frame. Reference intensity is evaluated at fixed q coordinates.

Only observed image values supervise training. True motion, reference intensity
and held-out labels are for evaluation/monitoring. A step is one optimizer update
on a sampled batch, normally 4,096 space-time points. The main objective remains
image MSE, without branch supervision or an added regularizer.

[METRICS.md](METRICS.md) contains formulas and implementation status. Motion accuracy
compares displacement vectors directly; applying motion to true intensity is for
visualization. Existing pixel endpoint RMSE, mean EPE, vector RRMSE and scalar
RRMSE/PSNR/SSIM remain implemented. Proposed dynamic-intensity RRMSE, physical/FOV
units and unified spatial-frame SSIM remain unimplemented. Historical midpoint
volume-SSIM and masked block spatial-SSIM are different protocols.

## Historical findings retained after artifact deletion

The following numbers summarize previously completed experiments. Old run folders,
configs, metrics files and loss curves were deleted at the user's request during
the current cleanup. These are historical conclusions, not newly reproduced
results or links to available models. Local and second-machine runs remain distinct.

### Nested models and low-rank intensity

Single cycle, 64 training frames, 63 unseen midpoints, seed 0, 8k steps:

| Model | Image RRMSE | Intensity RRMSE | Foreground motion endpoint RMSE |
|---|---:|---:|---:|
| Direct Hash NF | 4.03% | — | — |
| Nested MLP | 13.53% | 98.72% | 6.553 px |
| Nested Hash NF | 3.40% | 98.99% | 6.421 px |
| Low-rank R=2 | 5.16% | 46.65% | 4.775 px |
| Low-rank R=3 | 5.31% | 52.04% | 4.817 px |

The zero-motion baseline was 6.066 px. Original nested models fit images while
intensity retains geometry changes. Low rank improves branch errors but does not
establish correct separation. R=2 was slightly better in this single-seed comparison.

The user preferred the early R=2 intensity GIF (the fourth reviewed example).
That run used eight 8-128 levels in both encoders, two features per level, capacity
2^15 per level, head width 64, temporal width 32, Adam hash/MLP rates 0.01/0.001 and
an 8k cosine schedule. This visual preference does not verify the true temporal
waveform. The GIF and model are no longer retained in the current worktree.

### More cycles, denser frames and longer training

Three cycles, 379 training frames, seed 0, R=2:

| Independent budget | Image RRMSE | Intensity RRMSE | Motion RMSE | Fixed train / validation MSE |
|---|---:|---:|---:|---|
| 8k | 2.46% | 63.87% | 5.473 px | 4.02896e-6 / 4.96784e-6 |
| 32k | 1.88% | 68.66% | 5.484 px | 1.09396e-6 / 2.83704e-6 |

Each run had its own cosine schedule; the 32k run did not continue the 8k model.
Image fitting improved without recovering true branches. No sustained validation
loss increase was observed; the late plateau with decaying learning rate does not
prove complete convergence. Cycle count and density changed together, and the
normalized temporal grid changed relative to physical cycles, so their effects
were not isolated. Single- and multicycle aggregate errors cover different domains.

### Hash-grid tuning

At 32k steps, reducing motion spatial resolution from 8-128 to 2-32 while retaining
its time resolution improved motion RMSE from 5.484 to 4.339 px and intensity RRMSE
from 68.66% to 55.06%, while image RRMSE increased from 1.88% to 3.14%.

With this motion grid, the eight-level intensity max-64 run had the lowest image
and intensity RRMSE among max 128/64/32: 3.13% / 35.10%. Max 32 gave 3.60% / 42.04%
and motion RMSE 3.29 px. Lower maximum resolution was not uniformly better.

The 24k sweep varied motion levels 4/8/12 and max 16/32, and intensity levels
4/8/12 and max 32/64, for 36 combinations. All used the three-cycle data and R=2.
The local machine completed 10; the second machine completed all 36.

| Source and distinction | Motion levels/max | Intensity levels/max | Image RRMSE | Intensity RRMSE | Motion RMSE |
|---|---|---|---:|---:|---:|
| Local: lowest intensity and motion errors | 4/32 | 8/64 | 5.1053% | 28.5814% | 2.7565 px |
| Second machine: lowest image error | 12/32 | 8/64 | 2.5825% | 33.8151% | 3.4273 px |
| Second machine: lowest intensity/motion errors | 4/32 | 8/64 | 5.0667% | 28.8133% | 2.8088 px |

The local low-error intensity prediction was nearly static: center brightness
0.3315-0.3386 versus truth 0.21-0.35, and spot brightness 0.7879-0.8300 versus truth
0.4056-0.9744. Lower aggregate error alone does not establish better intensity
dynamics. Reliable separation remains unresolved. These are single-seed toy
comparisons, not real-object validation or an independent generalization test.

### Earlier auxiliary experiments

The simple translating disk also showed accurate image fitting with poor branch
recovery. Its 8k Nested MLP result had 2.55% image RRMSE, 97.71% intensity RRMSE and
7.874 px motion RMSE.

The separate 64-frame block-holdout study used 8x8x2 blocks and 20.02% held-out
pixels. Nested Hash NF had 11.09% test image RRMSE, 98.20% reference-intensity RRMSE
and 6.475 px motion RMSE; the zero-motion control was 5.974 px. This is missing-region
completion, not the unseen-frame midpoint protocol.

An earlier non-low-rank, single-cycle temporal-L2 experiment used weight 1e-4 and
time difference 1/63 at fixed, detached warped q. Image RRMSE changed 3.40% to
5.79%, intensity RRMSE 98.99% to 85.72%, and motion RMSE 6.421 to 5.925 px. Estimated
true brightness variation was suppressed. This loss is not adopted for the default
low-rank setup.

## Decisions and unresolved directions

- Preserve both geometry and true brightness dynamics; a low image loss alone is insufficient.
- R=2 is a useful toy prototype, not a proven rank bound for real PACT objects.
- No Jacobian training penalty was adopted; existing auxiliary evaluation diagnostics remain.
- New motion/intensity separation losses and alternative intensity coordinates remain discussion only.
- Proposed standardized metrics in `METRICS.md` require review before implementation.
- Future training must retain numeric losses, learning rates, fixed training/held-out monitoring and a loss curve.
- Oracle diagnostics (2026-10-15, below): with true motion the R=2 intensity still learns nearly static
  brightness, and with true intensity the motion branch still misses most displacement.
- With true motion, an optional 1D multi-resolution time grid (R=2 hash space x time network kept)
  fits the intensity to 0.35% RRMSE (below). It has not been tried with learned motion.
- With true intensity, a spatially coarse motion hash (x,y 2-8, t 8-96; same single 3D network)
  recovers motion to 0.13 px foreground endpoint RMSE with no folding (below).
- Joint training with both fixes (below) removes folding and recovers the brightness waveforms, but
  selects a different reference frame (about 1.4x / 1.5x larger) everywhere except at t0, via a jump
  right after t0.
- Config-only joint tuning (below): coarser motion time resolution (t 4-16) removes most of that
  reference-frame shift. At 24k steps all raw criteria are met (reference intensity 9.61%, motion
  0.34 px, no folding, image 0.92%); a small residual jump at t0 remains. The anchor definition and
  evaluation protocol are unchanged.

## Current organization cleanup

The user approved removal of old experiment inputs and results, one reusable
template, flat run folders, retained monitoring indices and opt-in GIFs. Removed
50 old experiment files and 593 old result files (about 66.6 MiB of results).
Research conclusions above replace obsolete links; no old results were rerun.

Training now records config/environment/source/status, one complete metric JSON,
loss CSV/PNG, final model, monitoring indices, actual source ZIP and console log.
Optional exports are one prediction archive, selected intermediate checkpoints
and GIFs in `visuals/`. Block experiments additionally preserve their exact split.
`summary.csv` is derived from flat run records with explicit protocol labels.
A dry-run command previews settings without creating files or training.

The old sweep helper now requires explicitly generated scratch inputs and uses
flat runs. It no longer publishes results or creates plots/GIF comparisons
automatically. Shared models, phantom dynamics and numerical metric definitions
are retained. Unrelated `nfCRT/` and `applications/` edits are preserved.

**Validation completed:** all 79 unit tests passed. Default and opt-in exports
produce identical metrics; later rendering leaves the model, metrics, loss and
monitoring samples unchanged. Inference-only comparisons against the pre-cleanup
evaluation code reproduced every existing midpoint and block metric, including
ux/uy reports, exactly on small fixtures. The template preserves the previous
generic model's parameter layout and seeded initialization exactly. Dry-run and
failure recording checks passed; local documentation links resolve. Refreshed
`BASELINE.json` and confirmed unrelated files are byte-identical.

No research experiment or parameter search was launched. New integration fixtures
used initialized models without optimizer updates; existing numerical unit tests
retain their small synthetic optimizer checks. These checks establish software
consistency, not model quality on the new benchmark.

### Comparison folder (2026-11-29)

Agreed with the user: cross-run comparisons get their own tracked folder,
[comparisons/](comparisons/), next to `results/`, which keeps single runs. Each comparison
folder has a README with the question, the compared runs, the tool and code commit, the
PROGRESS section with its conclusions and the figures embedded; numbers stay in the JSON
files and here. [comparisons/README.md](comparisons/README.md) indexes them and states the
conventions. Eleven existing comparisons were moved from `results/` with `git mv` (no file
content changed; the inverse figure PNGs were renamed into folders, e.g.
`inverse_full_20261125_comparison_frames.png` to `inverse_full_20261125/comparison_frames.png`,
and `inverse_eval_20261127.log` to `inverse_eval_20261127/run.log`), and the links in this
file now point there. Paths recorded inside the moved JSON files still name `results/`. The
baseline rank selection `results/baselines_20261014_8k_selection.json` stays in `results/`
because [baselines.py](baselines.py) writes it next to its runs. The smoke-run figure
(`inverse_smoke_20261118`) was drawn by a script that was never committed.

## Training readability refactor

`run.train()` now reads as sampling, objective calculation, optimizer update and
recording. Optimizer groups are built separately. `losses.compute_training_losses()`
assembles named scalar terms and their weighted total; the monitor receives names
instead of relying on tuple order. Run metadata, source snapshots and checkpoints
are in `run_records.py`, whose summary extraction explicitly separates midpoint
and block report fields. The README documents where to edit an agreed future loss.
Current formulas, weights, defaults, logging intervals and output schemas are unchanged.

**Validation completed:** 81 tests passed, including analytic objective/gradient
checks and verification that zero temporal weight skips that penalty's queries.
Compared with commit `208b8ffc4ec0c1b2232a0b174ee506ed822fe541`, seven four-step
synthetic checks covered all four model families and both zero/nonzero temporal
weight for nested models. Loss history, weights, RNG, optimizer/scheduler checkpoint
state, monitoring indices, console values and loss CSV values matched exactly
(elapsed time excluded). Sixteen summary-row comparisons also matched. Refreshed
`BASELINE.json`; results remain empty except for `.gitkeep`. No research experiment
or parameter search was launched, and no new scientific conclusion is implied.

## Approved baseline comparison: completed

The user approved local CPU runs with the earlier visually preferred 8-level
8-128 grids and 8k updates: nested hash, low-rank + motion R=2, and motion-free
low rank at R=8,16,24. All use the complex 64x64, 3-cycle/379-frame benchmark,
seed 0, batch 4096, Adam hash/MLP rates 0.01/0.001 and the existing cosine schedule.
The three motion-free candidates are ranked by final fixed midpoint validation
image MSE. Full midpoint image RRMSE/PSNR/SSIM are reported for all; these are
validation results after rank selection. No extra seeds or rank expansion is approved.

Added `low_rank_hash_nf` by directly reusing `LowRankIntensity` at observation
coordinates. The runner, optimizer and checkpoint loader now support it; its
metrics report full-image rank and image quality, without invented motion or
reference-intensity branch scores. Existing nested models and loss formulas are
unchanged. `baselines.py` prepares the exact five inputs in scratch storage,
checks code/config hashes and runs serially into flat result folders, retaining
all records and identifying the selected rank. GIFs remain opt-in.

**Preflight verified:** 87 tests passed, including all five actual model settings,
rank bounds, coordinate gradients, reference anchors where applicable, optimizer
parameter coverage, three-step synthetic motion-free updates, checkpoint reload,
image-only evaluation and validation-based selection. A fresh agent executed the
documented seeded runtime witness successfully. Existing local Python 3.11.16 /
PyTorch 2.14.0 environment is reused on CPU; no dependencies changed.

All five runs completed on 2026-10-14 local. The first used commit
`4c74bf9a527860e251b1027b42914a63e772cb67`; the remaining runs used `75343b6`,
which only updated this progress record. Every run's Python source hashes are
identical. Scratch inputs/queue log are under `/tmp/baselines_20261014_8k`;
resolved configurations, numerical results and curves are retained below.

### Complete midpoint image comparison

All rows use the same 378 midpoint frames, data range 1 and existing sequence
SSIM convention. RRMSE is displayed as a percentage. Training time includes
fixed monitoring and plotting, and excludes the final full-grid evaluation.

| Model and full metrics | Image RRMSE | PSNR (dB) | SSIM | Fixed validation MSE | Train (s) | Loss/LR curve |
|---|---:|---:|---:|---:|---:|---|
| [Nested hash](results/baselines_20261014_8k_nested_hash/metrics.json) | 1.1988% | 59.1210 | 0.999882 | 1.2356603e-06 | 281.23 | [PNG](results/baselines_20261014_8k_nested_hash/loss.png), [CSV](results/baselines_20261014_8k_nested_hash/loss.csv) |
| [Low rank + motion, R=2](results/baselines_20261014_8k_low_rank_motion_r2/metrics.json) | 2.5181% | 52.6742 | 0.999630 | 5.3106635e-06 | 277.42 | [PNG](results/baselines_20261014_8k_low_rank_motion_r2/loss.png), [CSV](results/baselines_20261014_8k_low_rank_motion_r2/loss.csv) |
| [Low rank only, R=8](results/baselines_20261014_8k_low_rank_only_r8/metrics.json) | 61.4310% | 24.9278 | 0.761793 | 0.0031772972 | 67.80 | [PNG](results/baselines_20261014_8k_low_rank_only_r8/loss.png), [CSV](results/baselines_20261014_8k_low_rank_only_r8/loss.csv) |
| [Low rank only, R=16](results/baselines_20261014_8k_low_rank_only_r16/metrics.json) | 65.4166% | 24.3818 | 0.750756 | 0.0035703279 | 68.07 | [PNG](results/baselines_20261014_8k_low_rank_only_r16/loss.png), [CSV](results/baselines_20261014_8k_low_rank_only_r16/loss.csv) |
| [Low rank only, R=24 (selected)](results/baselines_20261014_8k_low_rank_only_r24/metrics.json) | 59.7455% | 25.1695 | 0.772001 | 0.0029911024 | 67.66 | [PNG](results/baselines_20261014_8k_low_rank_only_r24/loss.png), [CSV](results/baselines_20261014_8k_low_rank_only_r24/loss.csv) |

### Branch comparison

Only the two nested models have independently evaluated motion and reference
intensity. Motion errors compare displacement vectors directly on the existing
true foreground mask; the zero-motion endpoint RMSE is 6.0701 px.

| Model | Reference intensity RRMSE | Motion vector RRMSE | Motion endpoint RMSE (px) |
|---|---:|---:|---:|
| Nested hash | 94.2346% | 101.7730% | 6.1777 |
| Low rank + motion, R=2 | 59.0838% | 85.9171% | 5.2153 |

**Selected motion-free baseline: R=24**, by the lowest final fixed validation MSE
among R=8,16,24. See the [selection record](results/baselines_20261014_8k_selection.json)
and [all-run summary](results/summary.csv). All candidate records and local models
are retained. Model weights remain local in each run's `model.pt`; lightweight
records (config, metrics, losses, curve, monitoring indices, source and log) are
published. GIFs were subsequently generated on request (links below); prediction
arrays and intermediate checkpoints remain absent.

Nested hash fits the image best but does not recover the true branches. Low-rank
+ motion reduces both branch errors while retaining substantial decomposition
error. Motion-free low rank fits poorly at this budget, even for the selected
R=24. These runs do not distinguish insufficient capacity from optimization or
training-budget limitations; they do not establish a fundamental limitation of
motion-free low-rank representations. There is no extra rank search or training.

**Post-run verification:** reloaded all five saved models and reproduced their
final fixed training and validation MSE exactly. All five runs use identical
monitoring indices. Checked the 8k final step, complete loss/LR rows, zero final
learning rates, eight-file core output layout, source archive hashes, motion anchors
and absence of fictitious branch metrics for motion-free models. Rank tails were
below 6.1e-8 for the trained low-rank predictions. Recomputed the rank selection
and matched the saved selection record. These checks validate saved results,
not convergence or physical separation.

### GIFs generated on request

Rendered all five saved models with the existing `evaluation.render` command;
no optimization, model/configuration changes or metric recomputation. GIFs remain
opt-in for future runs. Each animation uses all 378 unseen midpoint frames over
three cycles, 90 ms per frame and infinite looping.

| Model | Full image | Reference intensity | Motion effect | Motion only |
|---|---|---|---|---|
| Nested hash | [GIF](results/baselines_20261014_8k_nested_hash/visuals/image.gif) | [GIF](results/baselines_20261014_8k_nested_hash/visuals/reference_intensity.gif) | [GIF](results/baselines_20261014_8k_nested_hash/visuals/motion_effect.gif) | [GIF](results/baselines_20261014_8k_nested_hash/visuals/motion_only.gif) |
| Low rank + motion, R=2 | [GIF](results/baselines_20261014_8k_low_rank_motion_r2/visuals/image.gif) | [GIF](results/baselines_20261014_8k_low_rank_motion_r2/visuals/reference_intensity.gif) | [GIF](results/baselines_20261014_8k_low_rank_motion_r2/visuals/motion_effect.gif) | [GIF](results/baselines_20261014_8k_low_rank_motion_r2/visuals/motion_only.gif) |
| Low rank only, R=8 | [GIF](results/baselines_20261014_8k_low_rank_only_r8/visuals/image.gif) | N/A | N/A | N/A |
| Low rank only, R=16 | [GIF](results/baselines_20261014_8k_low_rank_only_r16/visuals/image.gif) | N/A | N/A | N/A |
| Low rank only, R=24 (selected) | [GIF](results/baselines_20261014_8k_low_rank_only_r24/visuals/image.gif) | N/A | N/A | N/A |

Full image compares truth, prediction and absolute error. Reference intensity is
queried at fixed coordinates, without applying motion. As updated on 2026-10-15,
the linked motion-effect GIFs apply true and predicted motion to the same true
intensity frozen at t0; their right panel is absolute image error. The original
exports used time-varying true intensity. Motion only freezes the learned intensity at the motion reference time:
the left panel is the fixed learned image, the middle applies predicted motion,
and the right shows absolute change, not error against ground truth. Motion-free
models have only the full-image view.

Truth/prediction display ranges are fixed at 0..1. Each GIF's error/change range
is fixed over time but scaled independently and printed above its right panel;
compare the numerical metrics rather than error-panel brightness across GIFs.

**Rendering verification:** all 11 GIFs decode to 378 frames at 864x408, with
90 ms duration and looping. All prediction panels vary over time; both motion-only
left panels remain identical across all frames as intended. Inspected labeled
frames for every GIF. SHA-256 checks confirmed all 42 original result artifacts
(including models, metrics and losses) and 49 unrelated local files are unchanged.
The new GIFs occupy 36.22 MiB and are published with this index.

## Motion maximum resolution 32 baseline (2026-10-15): completed

Approved one additional local CPU run of low-rank + motion R=2, changing only
`motion_encoding.max_resolution` from 128 to scalar 32 and enabling requested GIF
exports. The scalar setting applies to x, y and t; motion resolutions are
`[8, 9, 11, 14, 17, 21, 26, 32]`. Intensity remains eight levels from 8 to 128.
The 8k budget, seed 0, complex 64x64/3-cycle/379-frame benchmark, batch size,
optimizer, learning rates, loss, monitoring samples and evaluation protocol match
the original R=2 baseline. No loss or implementation changes are made.

The unchanged local `nf-crt` runtime is reused. Preflight checked exact setting
and source parity, identical intensity initialization, optimizer coverage,
coordinate gradients, motion reference anchoring and rank bounds. Three tiny
synthetic updates verified gradient flow through both branches. The initial
scratch check incorrectly demanded nonzero motion-table gradients before the
zero-initialized output head updated; the corrected check verifies the expected
initial zero and subsequent nonzero gradients. Model parameters: 224,372 versus
390,934 for max=128. Scratch inputs/checks are in `/tmp/baseline_motion32_20261015`.
The run completed all 8,000 updates using commit `fab901e1e02a71953a9f301393ff6df81408b937`.
Its Python source hashes match the original baseline exactly. The resolved
[configuration](results/baselines_20261015_8k_low_rank_motion_r2_m32/config.json),
[full metrics](results/baselines_20261015_8k_low_rank_motion_r2_m32/metrics.json),
[loss/LR curve](results/baselines_20261015_8k_low_rank_motion_r2_m32/loss.png),
[numeric losses](results/baselines_20261015_8k_low_rank_motion_r2_m32/loss.csv),
monitoring indices, source archive and run log are retained. Weights remain local
in `model.pt`, consistent with the other baselines.

All image/intensity scores below use the complete 378 midpoint frames. Motion
scores compare displacement vectors directly on the existing true foreground mask.

| Metric | Motion max 128 | Motion max 32 |
|---|---:|---:|
| Image RRMSE | 2.5181% | 5.3585% |
| Image PSNR (dB) | 52.6742 | 46.1147 |
| Image SSIM | 0.999630 | 0.998119 |
| Reference intensity RRMSE | 59.0838% | 52.0252% |
| Reference intensity PSNR (dB) | 26.7674 | 27.8725 |
| Reference intensity SSIM | 0.874101 | 0.880784 |
| Motion vector RRMSE | 85.9171% | 80.0716% |
| Motion endpoint RMSE (px) | 5.2153 | 4.8604 |
| Fixed training MSE | 4.0248556e-06 | 2.5598572e-05 |
| Fixed validation MSE | 5.3106635e-06 | 2.6125811e-05 |
| Parameters | 390,934 | 224,372 |
| Training time (s; excludes final evaluation/GIFs) | 277.42 | 264.65 |

At this budget, reducing motion resolution improves both branch errors but
worsens complete-image fit. Substantial branch errors remain. This single-seed
comparison changes spatial and temporal resolution together; it does not establish
an optimal grid or convergence. Monitoring samples and intensity initialization
match exactly, while different motion table sizes alter subsequent random-number
consumption, so equal seeds do not imply matched training batches.

Requested GIFs use the existing definitions and display conventions described above:
[full image](results/baselines_20261015_8k_low_rank_motion_r2_m32/visuals/image.gif),
[reference intensity](results/baselines_20261015_8k_low_rank_motion_r2_m32/visuals/reference_intensity.gif),
[motion effect with true intensity fixed at t0](results/baselines_20261015_8k_low_rank_motion_r2_m32/visuals/motion_effect.gif),
and [motion only with frozen learned intensity](results/baselines_20261015_8k_low_rank_motion_r2_m32/visuals/motion_only.gif).
Motion-only still uses the learned intensity at t0. The motion-effect link was
subsequently regenerated with frozen true intensity in the visualization update
below; that change was not part of this configuration-only training run.
Default GIF export remains disabled in the reusable template.

**Post-run verification:** the saved model reproduces final fixed training and
validation MSE exactly; monitoring indices match the max=128 run. Checked all
18 loss rows, finite values, cosine rates ending at zero, source archive hashes,
the zero-motion reference anchor and rank-2 tails below 3.7e-8. All four GIFs
decode to 378 frames at 864x408 and 90 ms per frame; inspected the labels and
sampled frames, and verified the frozen left panel in motion-only. The loss curve
was visually checked. SHA-256 checks preserve all 53 old result artifacts and
49 unrelated local files; all existing summary rows are unchanged.

## Motion max 32: 24k-step follow-up (2026-10-15): completed

Approved one additional run with the exact R=2, motion max=32 setup above,
changing only `steps` from 8,000 to 24,000. Training starts from the same seeded
initialization; the existing cosine scheduler now reaches zero at step 24,000.
This is a new run with a longer schedule, not a continuation of the finished 8k
checkpoint. All data, model, optimizer, loss, monitoring and evaluation settings
remain identical, including the four requested GIF views. The reusable template
is unchanged.

Preflight confirmed the input differs only in `steps`, all numerical source
hashes and the runtime match, and the complete initial model state is identical
to a fresh model under the 8k configuration. The model still has 224,372 parameters.
Scratch inputs and checks are in `/tmp/baseline_motion32_24k_20261015`.
Completed all 24,000 updates using commit `5774f44cfcbaf739fbffd9a2dccd0c582c699cd5`.
The saved [configuration](results/baselines_20261015_24k_low_rank_motion_r2_m32/config.json),
[full metrics](results/baselines_20261015_24k_low_rank_motion_r2_m32/metrics.json),
[loss/LR curve](results/baselines_20261015_24k_low_rank_motion_r2_m32/loss.png),
[numeric losses](results/baselines_20261015_24k_low_rank_motion_r2_m32/loss.csv),
monitoring indices, source archive and log are retained. The final `model.pt`
remains local, as for the other baselines.

### 8k versus 24k at motion max 32

Full-image and reference-intensity scores use all 378 midpoint frames; motion
scores compare displacement vectors directly on the same true foreground mask.

| Metric | 8k steps | 24k steps |
|---|---:|---:|
| Image RRMSE | 5.3585% | 3.7109% |
| Image PSNR (dB) | 46.1147 | 49.3060 |
| Image SSIM | 0.998119 | 0.999122 |
| Reference intensity RRMSE | 52.0252% | 59.3448% |
| Reference intensity PSNR (dB) | 27.8725 | 26.7291 |
| Reference intensity SSIM | 0.880784 | 0.855292 |
| Motion vector RRMSE | 80.0716% | 83.5368% |
| Motion endpoint RMSE (px) | 4.8604 | 5.0708 |
| Fixed training MSE | 2.5598572e-05 | 1.0711806e-05 |
| Fixed validation MSE | 2.6125811e-05 | 1.2019928e-05 |
| Training time (s; excludes final evaluation/GIFs) | 264.65 | 658.16 |

The [loss comparison](results/baselines_20261015_24k_low_rank_motion_r2_m32/visuals/loss_comparison.png)
plots both numeric histories without smoothing. Longer training with the longer
cosine schedule reduces fixed validation MSE by about 54% and improves image
RRMSE/PSNR/SSIM, but both branch errors become worse. In this comparison, better
image fitting does not produce better motion/intensity separation. The late loss
curve flattens as the learning rate approaches zero; this does not prove full
convergence. These are two single-seed runs with different schedule horizons,
not an isolated test of extra updates at an unchanged learning-rate schedule.

All four requested animations are saved:
[full image](results/baselines_20261015_24k_low_rank_motion_r2_m32/visuals/image.gif),
[reference intensity](results/baselines_20261015_24k_low_rank_motion_r2_m32/visuals/reference_intensity.gif),
[motion effect with true intensity fixed at t0](results/baselines_20261015_24k_low_rank_motion_r2_m32/visuals/motion_effect.gif),
and [motion only with frozen learned intensity](results/baselines_20261015_24k_low_rank_motion_r2_m32/visuals/motion_only.gif).
At training completion the GIF definitions, clipping and individual fixed error
scales were unchanged. The linked motion-effect GIF was subsequently regenerated
with frozen true intensity in the visualization update below.

**Post-run verification:** reloading the final model reproduces fixed training
and validation MSE exactly. Monitoring indices match the 8k run. Checked the
24k final step, all 50 finite loss/LR rows, the cosine schedule ending at zero,
source archive hashes, zero reference motion and rank-2 tails below 3.6e-8.
Initial monitoring and the first pre-update batch loss match exactly. An extra
bitwise check of first post-update monitoring failed on absolute differences of
3.59e-13 (training) and 4.29e-12 (validation); the original values were preserved
and these checks pass at 1e-8 relative tolerance. This check did not alter any
training, metrics or saved loss values; its initial failure log is retained in
the scratch folder. All four GIFs decode to 378 frames at 864x408 and 90 ms, and
motion-only has the intended fixed left panel. Sampled GIF frames and both loss
plots were visually checked. All 65 old result artifacts, 49 unrelated local
files and prior summary rows are unchanged.

## Standard motion GIF: true intensity frozen at t0 (2026-10-15)

The user approved replacing the motion-effect visualization with a shared true
reference frozen at the model's motion reference time (t0=-0.5 for these runs):
left `I_true(r + u_true(r,t), t0)`, middle
`I_true(r + phi_motion(r,t), t0)`, right the absolute image difference.
Both motion fields retain their current observation time. Neither panel uses
the learned intensity network. The true reference is evaluated continuously at
the displaced coordinates, rather than warped from a rendered reference bitmap.

`evaluation/motion_visuals.py` implements the shared definition for the standard
renderer, optional training exports, branch diagnostics and multi-run GIFs.
This replaces the former time-varying true-intensity motion view. The separately
named `motion_only.gif` retains its learned-reference diagnostic definition.
The template still disables automatic GIF generation. Numerical evaluation,
including direct motion errors and time-varying branch-replacement metrics,
is unchanged; no model was trained or metric record recomputed.

Regenerated all four existing motion-effect GIFs from the saved models:

| Model | Updated motion GIF |
|---|---|
| Low rank + motion R=2, motion max 32, 24k | [GIF](results/baselines_20261015_24k_low_rank_motion_r2_m32/visuals/motion_effect.gif) |
| Low rank + motion R=2, motion max 32, 8k | [GIF](results/baselines_20261015_8k_low_rank_motion_r2_m32/visuals/motion_effect.gif) |
| Low rank + motion R=2, motion max 128, 8k | [GIF](results/baselines_20261014_8k_low_rank_motion_r2/visuals/motion_effect.gif) |
| Nested hash, 8k | [GIF](results/baselines_20261014_8k_nested_hash/visuals/motion_effect.gif) |

**Validation:** 91 tests passed. Controls verify zero image error when predicted
motion equals true motion, a time-constant image for zero predicted motion,
custom t0 handling and unchanged inputs. Checked every panel of all 378 frames
in each regenerated GIF against the frozen-reference formula: decoded grayscale
values match exactly. All four left-panel sequences are identical and move over
time. Dimensions (864x408), 90 ms duration, looping, fixed 0..1 image display and
per-GIF fixed error scales are preserved; labeled frames were visually inspected.
Source syntax comparisons confirm that midpoint/block numerical modules changed
only at the GIF export call. Rendering old checkpoints verifies unchanged model,
phantom and data-source hashes; the revised evaluation export call is accepted
only after comparing all remaining module syntax with the hash-verified source
archive. Changed inference functions still fail the provenance check.

Checksums preserve all 75 other result files (including models, configurations,
metrics, losses, source archives and other GIFs) and 37 unrelated working files.
Validation scripts/logs are in `/tmp/frozen_true_motion_20261015`. The updated
images visualize existing motion errors; this is not a new experiment or evidence
of improved model performance.

## Oracle-branch diagnostics A1/A2 (2026-10-15): completed

Approved two 8k runs that each replace one branch of the R=2, motion-max-32 baseline
with the complex phantom's true field and train only the other branch from image MSE:
**A1** uses true backward motion `u = (r - T(t))/S(t) - r` and learns the low-rank
intensity; **A2** uses the true reference intensity `C(q,t)` (exactly rank 2) and
learns the motion hash field. These runs use ground-truth branch labels and are
diagnostics, not reconstruction methods. All other settings match the baseline.

`models/oracle_branches.py` holds torch copies of the phantom formulas (A2 needs
coordinate gradients through `C`); `phantoms/complex.py` is unchanged. The option
`oracle_branch` is accepted only for `nested_low_rank_hash_nf`, complex, midpoints
and t0=-0.5; runs set `true_motion_used_for_training` or
`reference_intensity_labels_used_for_training` and a new `oracle_branch` summary
column. Both branches are built before replacement, so the learned branch's
initialization and every training batch equal the baseline's.

**Preflight:** 98 tests passed (7 new: torch/NumPy formulas agree to 1e-12, anchors,
both oracles reproduce observed images, initialization/RNG parity, optimizer scope,
gradient flow through the true intensity, CLI rejection, complete run and reload).
At full size, dry-run inputs differ from the baseline only in `oracle_branch`; RNG
state, learned-branch initialization and the first two batches matched exactly, and
the unchanged baseline path reproduced its saved step-1 batch MSE exactly.
Implementation commit `703aa29`; both runs used it. Scratch inputs and checks are in
the session scratch folder `oracle_20261015`.

| Metric (378 midpoints) | Baseline (joint) | A1: true motion | A2: true intensity |
|---|---:|---:|---:|
| Image RRMSE | 5.3585% | 17.7370% | 10.3651% |
| Image PSNR (dB) / SSIM | 46.1147 / 0.998119 | 35.7180 / 0.991679 | 40.3841 / 0.996908 |
| Reference intensity RRMSE | 52.0252% | 19.0426% | (true) |
| Reference intensity center / spot curve RRMSE | 79.45% / 22.37% | 17.65% / 21.76% | (true) |
| Motion vector RRMSE | 80.0716% | (true) | 64.6749% |
| Motion endpoint RMSE / mean (px) | 4.8604 / 4.1877 | (true) | 3.9258 / 3.0206 |
| Foreground nonpositive-Jacobian fraction | 31.39% | 0 | 15.82% |
| Fixed training / validation MSE | 2.5599e-05 / 2.6126e-05 | 2.7660e-04 / 2.5991e-04 | 9.6457e-05 / 9.0028e-05 |
| Trainable parameters / training seconds | 224,372 / 264.65 | 67,468 / 47.87 | 156,904 / 134.85 |

Records: A1 [config](results/oracle_20261015_8k_true_motion_r2/config.json),
[metrics](results/oracle_20261015_8k_true_motion_r2/metrics.json),
[loss curve](results/oracle_20261015_8k_true_motion_r2/loss.png),
[losses](results/oracle_20261015_8k_true_motion_r2/loss.csv),
GIFs: [image](results/oracle_20261015_8k_true_motion_r2/visuals/image.gif),
[reference intensity](results/oracle_20261015_8k_true_motion_r2/visuals/reference_intensity.gif).
A2 [config](results/oracle_20261015_8k_true_intensity_m32/config.json),
[metrics](results/oracle_20261015_8k_true_intensity_m32/metrics.json),
[loss curve](results/oracle_20261015_8k_true_intensity_m32/loss.png),
[losses](results/oracle_20261015_8k_true_intensity_m32/loss.csv),
GIFs: [image](results/oracle_20261015_8k_true_intensity_m32/visuals/image.gif),
[motion effect](results/oracle_20261015_8k_true_intensity_m32/visuals/motion_effect.gif).
Weights remain local in `model.pt`.

**A1, intensity branch:** even with exact motion, the image fit is worse than the
joint baseline, and the learned intensity is nearly static. Its reference-space
singular values are 94.81 and 0.54, versus 96.46 and 5.60 for the truth. At the
body center, learned intensity has standard deviation 0.0063 over time versus
0.0495 for truth. In a least-squares fit, span(a_1, a_2, 1) of the learned temporal
coefficients explains R^2=0.021 of g(t) and 0.063 of g(t)s(t) (baseline: 0.017 and
0.053). The reference-intensity GIF also shows vertical streaks in the body. At
this architecture and budget, the temporal coefficients do not learn the true
brightness waveforms, which oscillate 9 and up to 15 times over [-0.5, 2.5]. The
joint baseline's better image fit therefore relies on incorrect, folded motion.
These runs do not distinguish temporal-MLP capacity from optimization (learning
rate 0.001, 8k steps).

*Rank versus time (analysis of the saved A1 model, no training):* R=2 is not the
limit, because the truth is exactly rank 2 and even its best rank-1 approximation
has 5.80% RRMSE. A1's 19.04% reference-intensity error comes from the temporal
coefficients. Keeping the learned a(t) and fitting optimal spatial bases by least
squares only lowers it to 18.36%; keeping the learned b(q) and fitting optimal
time coefficients lowers it to 5.60%. Of the learned coefficients' variance,
78-82% lies below 1.5 cycles per period, whereas 99-100% of the true g(t) and
g(t)s(t) variance lies above it. This is consistent with a low-frequency bias of
the temporal MLP; capacity versus optimization remains untested.

**A2, motion branch:** even with exact intensity, the learned motion recovers only
part of the displacement and still folds 15.8% of the foreground. Per-frame
foreground endpoint RMSE correlates with true displacement magnitude (r=0.60);
frames whose true foreground RMS displacement exceeds 6 px average 4.19 px error
(234 frames), versus 2.16 px below 2 px (30 frames). The median ratio of error to
true displacement is 0.70. Flat-interior motion is unobservable, so part of the
endpoint error is unidentifiable; the 10.37% image error with true intensity shows
that edge correspondence is also wrong, mainly around spot1 and the body edge.
This is consistent with a limited capture range for large displacements of sharp
edges, but that cause has not been isolated.

The waveform R^2, center standard deviation and per-frame correlations above are
ad hoc analyses of the saved models and metrics, computed outside the pipeline;
they are not adopted metrics. Single seed, single configuration.

**Post-run verification:** reloading both models reproduces final fixed training
and validation MSE exactly; monitoring indices equal the baseline's. Checked all
18 finite loss/LR rows, cosine rates ending at zero, the optimizer groups (A1:
intensity hash/MLP/time MLP; A2: motion hash/MLP), zero motion at t0, the A1 rank-2
tail (3.9e-8), source archive hashes, and sampled GIF frames.

**Provenance note:** `run.py` changed, so `evaluation.render` now refuses earlier
checkpoints by design. Re-render them from their `source.zip` or the original
commit. For this analysis, the baseline was loaded with `build_model` plus its
`state_dict`; this reproduced its saved fixed validation MSE exactly.

## Intensity fitting with true motion: time-network options (2026-10-15): completed

The user asked to keep the architecture (R=2, hash spatial bases x time network)
and to make the intensity fit with true motion, by widening the time MLP, using a
1D time grid, or tuning. All runs use the A1 setting above (true motion, learned
R=2 intensity, 8k steps, seed 0, identical data, batches and monitoring indices);
only the time network or its learning rate changes. These are oracle diagnostics.

Implementation commit `d0733e2` adds two optional keys; omitting both leaves models,
parameter groups and checkpoints unchanged:
- `temporal_encoding`: dense 1D multi-resolution grid with linear interpolation,
  then a ReLU MLP (width `temporal_width`) to R coefficients. Its table uses `hash_lr`.
- `temporal_mlp_lr`: the time MLP's own rate, defaulting to `mlp_lr`.

E4 uses six levels with 3, 6, 12, 24, 48 and 96 cells over the three-cycle span
(1 to 32 cells per cycle; 126 training intervals per cycle). It has no periodicity
assumption. **Validation:** 105 tests passed (7 new: interpolation against
`np.interp`, level rule shared with the hash grid, locality, rank bound,
optimizer groups and rates, gradient flow, CLI rejection, complete run and reload).
Replaying the saved A1 and baseline configurations reproduced their step-0 fixed
MSE and step-1 batch MSE bitwise. Post-update fixed MSE differed by about 1e-10
relative and varied between identical replays, consistent with the CPU
nondeterminism noted in the 24k follow-up.

| Run (true motion, R=2, 8k) | Time network | Image RRMSE | Ref. intensity RRMSE | Center / spot curve | Singular values (truth 96.46 / 5.60) | Fixed val. MSE | Params / s |
|---|---|---:|---:|---:|---|---:|---:|
| A1 | Tanh MLP w32, lr 1e-3 | 17.74% | 19.04% | 17.65% / 21.76% | 94.81 / 0.54 | 2.599e-04 | 67,468 / 48 |
| [E1](results/intensity_fit_20261015_8k_e1_mlp_w32_tlr1e-2/metrics.json) | Tanh MLP w32, time lr 1e-2 | 14.51% | 15.51% | 13.75% / 18.62% | 94.88 / 2.84 | 1.682e-04 | 67,468 / 50 |
| [E2](results/intensity_fit_20261015_8k_e2_mlp_w128/metrics.json) | Tanh MLP w128, lr 1e-3 | 17.13% | 18.43% | 16.97% / 20.99% | 94.46 / 0.99 | 2.467e-04 | 83,308 / 81 |
| [E3](results/intensity_fit_20261015_8k_e3_mlp_w128_tlr1e-2/metrics.json) | Tanh MLP w128, time lr 1e-2 | 7.41% | 7.49% | 7.51% / 6.74% | 96.20 / 4.77 | 4.706e-05 | 83,308 / 95 |
| [E4](results/intensity_fit_20261015_8k_e4_grid_c3-96/metrics.json) | 1D grid 3-96 + ReLU MLP w32 | **0.42%** | **0.35%** | **0.14% / 0.25%** | 96.51 / 5.69 | **1.532e-07** | 68,210 / 83 |

Each run has its config, loss CSV/curve, monitoring indices, source and log beside
the linked metrics. E4 GIFs:
[image](results/intensity_fit_20261015_8k_e4_grid_c3-96/visuals/image.gif) and
[reference intensity](results/intensity_fit_20261015_8k_e4_grid_c3-96/visuals/reference_intensity.gif).
E4 reference-intensity PSNR/SSIM are 71.23 dB / 0.999995, with fixed training
MSE 1.125e-07 versus validation 1.532e-07 on unseen midpoints.

**Findings:**
- The 1D grid meets the proposed success criteria (reference intensity < 5%,
  point curves < 10%): both temporal waveforms are recovered. In the ad hoc
  span(a_1, a_2, 1) fit, R^2 is 1.000 for both g(t) and g(t)s(t), versus 0.021 and
  0.064 in A1. The A1 streak artifacts are absent; a sampled frame shows maximum
  error 0.016.
- For the Tanh MLP, width alone does nothing (E2) and a higher time rate alone
  helps a little (E1). Together they reach 7.49% (E3), but a sampled waveform plot
  shows E3 missing about one oscillation near t=1.0-1.4. This supports an
  optimization/low-frequency limit of the Tanh MLP rather than rank; whether E3
  converges with longer training was not tested.
- The time grid did not need a separate learning rate; its table used the
  existing hash rate.

**Post-run verification:** all four reloads reproduce final fixed training and
validation MSE exactly; monitoring indices equal the baseline's; 18 finite loss/LR
rows each with the expected optimizer groups and zero final rates; zero motion at
t0; rank-2 tails at most 4.0e-8; source archive hashes match commit `d0733e2`.
The E4 GIFs were rendered afterwards with `evaluation.render` (no training or
metric change), and sampled frames were inspected.

**Not established:** single seed, one grid setting, toy phantom only. The grid
has not been tested with learned motion, where a more flexible time network may
also make crossfade-like explanations of motion easier. The grid resolution is a
bandwidth assumption that would need a physical choice for real PACT data.

## Motion fitting with true intensity: per-axis motion hash resolution (2026-10-15): completed

Approved: tune the existing motion network in the A2 setting (true reference
intensity, learned motion, 8k steps, seed 0; identical data, monitoring indices and
evaluation). The motion network stays one 3D (x,y,t) hash field plus MLP, anchored at
t0; only the existing per-axis `motion_encoding` resolutions change. No code change;
runs used commit `bb82ad0`. Separable motion was explicitly excluded by the user.
All runs use eight levels, two features and 2^15 table entries per level.

| Run (true intensity) | Motion cells (x,y,t) min -> max | Image RRMSE | Foreground EPE RMSE / mean / max (px) | Vector RRMSE | Folding | Fixed val. MSE | Params / s |
|---|---|---:|---:|---:|---:|---:|---:|
| A2 | 8 -> 32 (all axes) | 10.37% | 3.926 / 3.021 / 12.83 | 64.67% | 15.82% | 9.003e-05 | 156,904 / 135 |
| [M1a](results/motion_fit_20261015_8k_m1a_s8-32_t8-96/metrics.json) | [8,8,8] -> [32,32,96] | 4.37% | 3.645 / 2.894 / 10.55 | 60.05% | 13.30% | 1.712e-05 | 224,500 / 154 |
| [M1b](results/motion_fit_20261015_8k_m1b_s2-8_t8-32/metrics.json) | [2,2,8] -> [8,8,32] | 0.64% | 0.156 / 0.107 / 0.87 | 2.57% | 0 | 3.336e-07 | 16,892 / 176 |
| [M1c](results/motion_fit_20261015_8k_m1c_s2-8_t8-96/metrics.json) | [2,2,8] -> [8,8,96] | **0.42%** | **0.129 / 0.087 / 0.69** | **2.12%** | 0 | **1.525e-07** | 34,364 / 196 |
| [M1d](results/motion_fit_20261015_8k_m1d_s2-16_t8-96/metrics.json) | [2,2,8] -> [16,16,96] | 0.48% | 0.257 / 0.183 / 1.34 | 4.24% | 0 | 1.947e-07 | 94,258 / 181 |

The zero-motion foreground EPE RMSE is 6.070 px. In M1a, the two finest levels
exceed the table and are hashed; all M1b-M1d levels are dense. Each run has its
config, loss CSV/curve, monitoring indices, source and log beside the linked metrics.
M1c GIFs: [image](results/motion_fit_20261015_8k_m1c_s2-8_t8-96/visuals/image.gif) and
[motion effect](results/motion_fit_20261015_8k_m1c_s2-8_t8-96/visuals/motion_effect.gif).

**Findings:**
- Spatial motion resolution was the limiting factor. Coarsening space to 2-8 cells
  recovers motion (M1b-M1d meet the proposed criteria: EPE < 1 px, folding < 1%,
  image < 2%). Refining only time while keeping space at 8-32 (M1a) leaves 3.6 px
  error and 13% folding. A finer time axis gives a smaller further gain (M1b to M1c).
- Ad hoc split (computed outside the pipeline, not an adopted metric): on
  foreground pixels where the true frame has spatial gradient (63% of the
  foreground) versus flat interior pixels, endpoint RMSE is 3.856 / 4.042 px for A2
  and 0.147 / 0.089 px for M1c. A2 was also wrong at edges, and the coarse grid
  interpolates the unobservable flat interior correctly for this globally affine
  motion.
- Whole-FOV EPE remains 2.650 px for M1c (zero motion: 6.722 px). Background motion
  has no image signal there and is not constrained by the data.
- A sampled M1c motion-effect frame matches the true panel; its fixed error scale
  is 0-0.018, versus 0-0.38 for A2.

**Post-run verification:** all four reloads reproduce final fixed training and
validation MSE exactly; monitoring indices equal the baseline's; 18 finite loss/LR
rows each with motion hash/MLP groups and zero final rates; zero motion at t0; source
archive hashes match `bb82ad0`. M1c GIFs were rendered afterwards with
`evaluation.render`. The optional learning-rate variants were not run, because the
criteria were met.

**Not established:** single seed, toy phantom with globally affine motion. A
2-8 spatial grid is a strong smoothness prior that may be too coarse for real
local deformations. True intensity was supplied, and joint training with both
fixes has not been run.

## Joint training with both fixes (2026-10-15): completed

Approved: one joint run (no oracle) combining the E4 time grid and the M1c motion
resolution. Everything else matches the R=2, motion-max-32, 8k joint baseline
(complex 64x64, 3 cycles, seed 0, same optimizer, image-MSE loss and evaluation).
No code change; commit `40b3875`. Records:
[config](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/config.json),
[metrics](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/metrics.json),
[loss curve](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/loss.png),
[losses](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/loss.csv); GIFs:
[image](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/visuals/image.gif),
[reference intensity](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/visuals/reference_intensity.gif),
[motion effect](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/visuals/motion_effect.gif),
[motion only](results/joint_20261015_8k_r2_timegrid_motion_s2-8_t8-96/visuals/motion_only.gif).

| Metric (378 midpoints) | Joint baseline (motion 8-32, Tanh MLP) | Joint, time grid + motion [2,2,8]->[8,8,96] |
|---|---:|---:|
| Image RRMSE / PSNR / SSIM | 5.3585% / 46.11 / 0.998119 | 2.3155% / 53.40 / 0.999792 |
| Reference intensity RRMSE / PSNR / SSIM | 52.03% / 27.87 / 0.880784 | 91.01% / 23.01 / 0.789538 |
| Reference center / spot curve RRMSE | 79.45% / 22.37% | 10.45% / 1.93% |
| Motion foreground EPE RMSE / mean / max (px) | 4.860 / 4.188 / 15.21 | 3.190 / 2.960 / 5.90 |
| Motion vector RRMSE / folding | 80.07% / 31.39% | 52.55% / 0 |
| Learned singular values (truth 96.46 / 5.60) | 114.70 / 8.25 | 140.85 / 7.43 |
| Fixed training / validation MSE | 2.560e-05 / 2.613e-05 | 2.611e-06 / 4.152e-06 |
| Parameters / training seconds | 224,372 / 265 | 102,574 / 232 |

**Reference-frame (gauge) finding (ad hoc analysis of the saved model; not adopted
metrics):**
- The learned motion is nearly affine at every time, with a per-frame affine fit
  residual of 0.14-0.50 px, and periodic. Relative to the truth it differs by one
  fixed map: q_hat ~ W q_true + c, with W = [[1.382, -0.039], [-0.037, 1.516]] and
  c = (0.79, -0.69) px. That is close to the phantom's maximum expansion (1.30, 1.45).
- The anchor u(r,t0)=0 holds only at the instant t0. Within about 0.01 time units
  after t0 (about one frame interval), the learned affine scale jumps from (1.00,
  1.00) to about (1.36, 1.58), and the temporal coefficients jump with it.
- Training-frame image RRMSE is 22.83% at t0 and 8.00%, 4.89%, 2.90% for the next
  three frames, versus a 1.33% median.
- The learned reference intensity is the same object enlarged by about 1.4x / 1.5x
  (reference-intensity GIF), which explains the 91% raw reference-intensity error.
- After removing the fitted fixed map W (fit with the true motion, t > -0.48),
  motion error drops from 3.19 px to 0.52 px RMSE (max 2.63 px), and
  reference-intensity RRMSE drops from 91.0% to 18.7%.
- Interpretation: image MSE, rank 2 and a smooth motion field are unchanged by
  any fixed reparameterization of the reference frame. A single-instant anchor
  fixes that frame only at t0, so a flexible time representation can switch
  frames immediately after t0 at a small image cost. The old baseline did not show
  this behaviour (its motion slope relative to truth was 0.57, with large affine
  residuals), but its branches were wrong for other reasons.

**Post-run verification:** reloading the model reproduces final fixed training and
validation MSE exactly; monitoring indices equal the baseline's; 18 finite loss/LR
rows with all six optimizer groups and zero final rates; zero motion at t0; rank-2
tail 3.4e-8; source archive hashes match `40b3875`. All four GIFs decode to 378
frames; a sampled reference-intensity frame was inspected.

**Open decision (not implemented):** how to pin the reference frame (for example
limiting how fast motion may change after t0, or a different anchor definition),
or whether to evaluate up to a fixed reference-frame map. These change the model
meaning or the evaluation protocol and require the user's choice. Single seed.

## Joint tuning against the reference-frame jump (2026-10-15): completed

The user asked to keep tuning parameters (config only: anchor definition, loss and
evaluation unchanged). Every run starts from the joint configuration above (R=2,
time grid, motion space 2-8) and changes only the motion time resolution, the
time-grid maximum resolution, `hash_lr` or the step budget. Seed 0, no GIFs during
tuning, commit `a416cd6`; at most six runs were planned and five were used.
Proposed success criteria on raw metrics: reference intensity < 10%, motion EPE <
1 px, folding < 1%, image < 2%. `W` and the aligned EPE are ad hoc diagnostics
(a fixed affine map fit with the true motion for t > -0.48), not adopted metrics.

| Run | Motion t cells | Time grid max | Other | Image | Ref. intensity | Center / spot | Motion EPE RMSE (px) | Folding | W_xx / W_yy | Aligned EPE (px) | First-frame image error |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| Joint above | 8-96 | 96 | 8k | 2.32% | 91.01% | 10.5% / 1.9% | 3.190 | 0 | 1.382 / 1.516 | 0.520 | 22.83% |
| [J1](results/joint_tuning_20261015_8k_j1_mt8-32_grid96/metrics.json) | 8-32 | 96 | 8k | 1.51% | 40.61% | 1.2% / 0.8% | 1.076 | 0 | 1.115 / 1.169 | 0.391 | 26.51% |
| [J2](results/joint_tuning_20261015_8k_j2_mt8-32_grid48/metrics.json) | 8-32 | 48 | 8k | 1.62% | 45.64% | 1.2% / 0.9% | 1.202 | 0 | 1.139 / 1.190 | 0.424 | 32.43% |
| [J3](results/joint_tuning_20261015_8k_j3_mt4-16_grid48/metrics.json) | 4-16 | 48 | 8k | 1.63% | 22.51% | 0.8% / 0.7% | 0.636 | 0 | 1.040 / 1.083 | 0.387 | 19.60% |
| [J4](results/joint_tuning_20261015_8k_j4_mt4-16_grid48_hashlr3e-3/metrics.json) | 4-16 | 48 | hash lr 0.003 | 2.18% | 25.36% | 0.9% / 0.8% | 0.772 | 0 | 1.054 / 1.100 | 0.464 | 21.95% |
| [J5](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/metrics.json) | 4-16 | 48 | **24k steps** | **0.92%** | **9.61%** | **0.4% / 0.4%** | **0.336** | 0 | **1.017 / 1.023** | 0.247 | 8.77% |

All tuning runs use motion space 2-8 cells; the time grid has six levels from 3
cells. J5 full metrics: image PSNR/SSIM 61.42 dB / 0.999939; reference intensity
42.54 dB / 0.994251; motion mean/max EPE 0.291 / 2.04 px and vector RRMSE 5.53%;
fixed training/validation MSE 7.412e-07 / 7.272e-07; 79,336 parameters; 876 s.
For the temporal coefficients, the ad hoc span R^2 is 1.000 for both waveforms.
J5 GIFs: [image](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/visuals/image.gif),
[reference intensity](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/visuals/reference_intensity.gif),
[motion effect](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/visuals/motion_effect.gif),
[motion only](results/joint_tuning_20261015_24k_j5_mt4-16_grid48/visuals/motion_only.gif).

**Findings:**
- The motion's time resolution controls the reference-frame shift. Going from
  8-96 to 8-32 to 4-16 cells moves W from 1.38/1.52 to 1.12/1.17 to 1.04/1.08.
  Coarser motion time cells make an immediate frame switch after t0 more costly.
- Halving the time-grid maximum (96 to 48) changed little. A lower shared hash
  rate (J4) was slightly worse than J3.
- With the J3 settings, the 24k schedule (J5) reaches every proposed criterion on
  raw metrics, with W = 1.017/1.023. The reference-intensity GIF shows the
  correct object size, with a thin edge-ring error (maximum about 0.14 in the
  sampled frame).
- A smaller residual jump remains: first-frame image error is 8.77% versus a
  0.92% midpoint average. Motion t 4-16 means about 5.3 cells per cycle for motion
  whose fastest component (y translation) has 2 oscillations per cycle. This is a
  bandwidth assumption that suits this phantom but needs a physical basis for
  real data.

**Post-run verification:** all five reloads reproduce final fixed training and
validation MSE exactly; monitoring indices equal the baseline's; finite loss/LR
rows (18, or 50 for J5) with all six optimizer groups and zero final rates; zero
motion at t0; rank-2 tails at most 3.6e-8; source archive hashes match
`a416cd6`. J5 GIFs (378 frames) were rendered afterwards with `evaluation.render`.

**Not established:** single seed. J5 differs from J3 in step budget and cosine
horizon, not only extra updates. Reference intensity (9.61%) is only just under
the proposed threshold. The single-instant anchor is still weak in principle;
tuning made the frame switch costly rather than impossible.

## DCE-MOBY z-slice extraction (2026-10-20/21): completed for z = 100

Goal: test the toy-validated model on the DCE-MOBY p0 data. The full set is too large
(269 GB of p0 on Vista at `/work/03453/villa13/vista/proj/moby-data`), so the plan is
to extract one z plane of every respiratory phase on Vista and copy only that back.

Verified source facts (`p0_00000/00001`, `indicator_00000/00001`, copied to `~/Data/dce-moby/`):
- `p0` is (x, y, z, frame) = (248, 248, 200, 73 or 72) float32, 0.15 mm voxels,
  fov x,y 0-37.2 mm and z 26.25-56.25 mm, wavelength 800. Frame count is 73 for
  phase 0 and 72 for phase 1 (the README says 72).
- Frames are 10 s apart within a phase; phase p is offset by 0.05 p s
  (indicator attribute `dt` = 0.05, 200 phases), so the interlaced series has 0.05 s
  steps. Time 0 is injection; the series starts at -36 s.
- Indicator files hold `artery`, `liver`, `tumor`, `tumor_core` partial volumes on
  the same (248, 248, 200) grid with the same geometry attributes.

[phantoms/moby_slice.py](phantoms/moby_slice.py) (numpy + h5py only, runs standalone)
reads one z plane from every selected phase, interlaces all frames by `time`, and
writes `p0` (x, y, frame) with `time`, `resp_phase`, `frame_in_phase`, the indicator
planes (x, y, phase), source geometry, `z_index` and the code commit. Axis order is
unchanged; nothing is resampled. It rejects inconsistent geometry and duplicate times.

Validated: [tests/test_moby_slice.py](tests/test_moby_slice.py) (synthetic files, 3
tests) passes. On the two local phases at z = 100 (test index only): 145 frames,
every frame equals the source plane, indicator planes match, 2.3 s and 0.18 GB peak
memory. Estimated full run: about 14,500 frames, 3.6 GB in memory.

**Full extraction (2026-10-21):** user chose the z midpoint, `z_index = 100`
(200 planes; 100 = 200 // 2, one of the two central planes). Ran as Slurm job 1087728
on Vista (`gg` queue, 1 node, allocation ASC25089) in 55 min 46 s, about 16 s per
phase; a first 30-min `idev` attempt timed out at phase 84 and wrote nothing. Job
script, logs and output are in `$WORK/moby_slice/` on Vista (`/work/11803/zc7665/vista`);
the script there was copied from commit `948d7b9`, so the file's `code_commit` reads
`unknown`. Python on Vista: `module load gcc python3` plus a venv at `$WORK/envs/moby`
(h5py, numpy), following the Vista user guide.

Output `~/Data/dce-moby/moby_z100.h5` (1.46 GB, lzf): `p0` (248, 248, 14401), times
-36 to 684 s, strictly increasing with 0.05 s steps; phases cycle 0..199; phase 0 has
73 frames, the other 199 phases 72. Values finite, range 0 to 0.450. Indicator planes
(248, 248, 200) for all four tissues.

Verified: every frame of phases 0 and 1 and their indicator planes equal the local
source files; frames (57, 30), (150, 0), (199, 71) have the same SHA-1 and time as the
source files on Vista. Other phases were not compared frame by frame.

Open decisions (user): whether the out-of-plane respiratory motion of a fixed z slice
is acceptable for the 2D model, and the observation geometry and evaluation for this
data.

## DCE-MOBY z = 100 GIFs (2026-10-22): completed

[evaluation/moby_gifs.py](evaluation/moby_gifs.py) writes two GIFs from the slice file
so each effect is seen on its own: one respiratory cycle of consecutive frames (cycle 0,
-36 to -26 s, before injection, so almost pure motion) and every frame of one phase
(phase 0, 73 frames, -36 to 684 s, so only the contrast changes). Both use one fixed
display range, x to the right and y upward like the toy GIFs, 90 ms per frame, a still
PNG and a `gifs.json` with source hash, frame range and code commit.
[tests/test_moby_gifs.py](tests/test_moby_gifs.py) (frame selection, orientation) passes.

With the default range 0..0.450 (global maximum) the GIFs are 0.94 MB and 0.32 MB but
almost black: the maximum comes from a few vessel voxels (99th / 99.9th percentile of
nonzero values 0.029 / 0.108; tumor mean 0.008 to 0.048 over time). `--display-max`
sets another fixed range. The user chose 0..0.05 (a display normalization only; data
and metrics are unchanged), which clips 0.31% of nonzero pixels over all frames.
Published: [results/dce_moby_z100/](results/dce_moby_z100/) `respiratory_cycle0.gif`
(2.3 MB) and `contrast_phase0.gif` (2.0 MB), stills and `gifs.json` (code `34fd088`).

Observed in the slice (verified numerically):
- Motion repeats every 50 phases (2.5 s): phases 0, 50, 100 and 150 give identical
  images, so the 200 phases (10 s) hold four breaths, not one. Up to about 6,800
  pixels change between phases. *Correction (2026-10-26):* the repetition is exact for
  these phases but only approximate in general; 19 of 150 phase pairs p, p + 50 differ
  by more than 1%, up to 33% (see the full-series data checks at the end).
  *Correction (2026-11-04):* phases 50, 100 and 150 equal phase 0 to about 1e-6
  relative, not bitwise (last section).
- In-plane motion is small: the tumor centroid moves by one pixel (0.15 mm) in x.
- The z = 100 plane contains no liver (its indicator is zero); tumor and artery are
  present.

## J5 structure on the DCE-MOBY z = 100 plane (2026-10-22): completed, poor fit

Question (user): can the existing structure fit this measured-style plane? Evaluation is
image only, as agreed: there is no true motion or reference intensity for these data.

Setup ([phantoms/moby.py](phantoms/moby.py), `dce_moby` path in [run.py](run.py),
`evaluate_image_only` in [evaluation/evaluate.py](evaluation/evaluate.py)):
- Window: frames 1250-1400 of `moby_z100.h5`, t = 26.5-34.0 s, 3 breaths (motion repeats
  every 50 frames). Chosen where tumor enhancement rises fastest: tumor mean rises about
  27% within the window, so both motion and intensity change.
- Grid 248x248, no resampling. Physical coordinates (mm, s) with
  `coordinate_bounds` [[0, 37.2], [0, 37.2], [26.5, 34.0]], normalized inside the model
  by the existing `CoordinateNormalizer`; pixel centers at (i + 0.5) * 0.15 mm (assumed
  from fov = 248 * 0.15). Reference time is the first frame, 26.5 s.
- Intensity divided by the global maximum of the slice, 0.4504, so data lie in [0, 1].
- Even frames observed (76), odd frames held out (75), as in the toy midpoint protocol.
- Model and optimizer exactly J5 (R=2, motion hash 2-8 space / 4-16 time, intensity hash
  8-128, time grid 3-48, rates 0.01/0.001), 8,000 steps of 4,096 points, seed 0.
  Because 3 breaths map to [0, 1] in time like J5's 3 cycles, the time resolutions keep
  their per-cycle meaning.

Result [results/dce_moby_20261022_8k_j5_z100](results/dce_moby_20261022_8k_j5_z100/metrics.json)
(188 s training, 79,336 parameters, code `24889b7`):

| Image metric | Training frames | Held-out midpoints |
|---|---:|---:|
| RRMSE | 16.42% | 18.03% |
| PSNR (dB, range 1) | 48.99 | 48.16 |
| SSIM | 0.99700 | 0.99661 |
| Fixed-sample MSE (final) | 1.83e-05 | 1.49e-05 |

For comparison J3 (same structure, 8k steps, toy) reached 1.63% held-out image RRMSE.
Per-frame held-out RRMSE ranges from 8.0% to 36.5% (median 16.6%).

Where the error is (held-out frames, checked numerically and on a still frame):
- The 0.10% of pixels brighter than raw 0.05 (small vessels, 1-2 px) carry 60% of the
  squared error; pixels on sharp edges (3.85%) carry 66% (the two overlap). Away from
  both, RRMSE is 7.55%. The prediction is visually close; errors line the organ and
  body boundaries and the vessels.
- Training and held-out errors are equal, so this is underfitting, not overfitting.

Not established (untested explanations): the intensity hash maximum 128 is coarser than
the 248-pixel grid, which would limit edges and 1-pixel vessels; each training point is
sampled about 7 times in 8k steps versus about 21 in the toy; the loss was still
decreasing when the cosine rate reached zero. Motion and reference intensity are not
evaluated, so whether the branches separate correctly is unknown. Single seed.

Visual check (2026-10-22): [evaluation/moby_fit_gif.py](evaluation/moby_fit_gif.py) draws
whole-image truth (left) and prediction (right) from a dce_moby run's saved predictions,
in raw p0 units with the fixed 0..0.05 display range of the data GIFs.
[visuals/midpoint_truth_vs_prediction.gif](results/dce_moby_20261022_8k_j5_z100/visuals/midpoint_truth_vs_prediction.gif)
shows the 75 held-out frames (6.5 MB); `predictions.npz` itself stays local (34 MB).

## DCE-MOBY whole-image tuning (2026-10-22/23): completed

Goal (user, 2026-10-22): before defining dynamic or branch metrics, tune the existing
structure on the same z = 100 window for the three whole-image metrics (RRMSE, PSNR,
SSIM). Approved plan: about 20 config-only runs in stages (intensity hash, motion hash,
learning rates, step budget and batch, extra seeds). Held-out midpoint image RRMSE
selects; PSNR ranks identically on the same data, SSIM is reported. Window, even/odd
split, loss, R=2, anchor and evaluation are unchanged. Selecting on the held-out
midpoints makes them a validation set: no independent test frames remain.

Setup: start from the J5 structure of `dce_moby_20261022_8k_j5_z100` (8k steps), run
on the second machine (Apple M6, CPU, torch 2.14.0). Inputs are generated from that
configuration; each run's `config.json` is authoritative.

**Result (24 runs, S0-S5):** the best setting is J5 with an intensity hash of 8-512
(table 2^19), unchanged motion hash and learning rates, and 12k steps of 16,384
points (`threads=1`). Over seeds 0-2 (t18, t20, t21) it gives held-out image RRMSE
**12.63% +- 0.12**, PSNR **51.25 +- 0.08 dB** and SSIM **0.9985**. The J5
configuration itself gave 18.03-19.35% (three single runs). The remaining error is
mainly the gap from training to held-out frames: training RRMSE is 7.15% +- 0.41.
More intensity capacity (8-1024) lowers training error further but not held-out
error. Single window, one data set, held-out frames used for selection.

| Run | Change from J5 | Train RRMSE | Held-out RRMSE | PSNR (dB) | SSIM | Params |
|---|---|---:|---:|---:|---:|---:|
| [t00](results/dce_moby_tuning_20261022_8k_t00_base/metrics.json) | none | 17.23% | 18.68% | 47.85 | 0.99652 | 79,336 |
| [t00b](results/dce_moby_tuning_20261022_8k_t00b_base_repeat/metrics.json) | none (repeat) | 17.91% | 19.35% | 47.54 | 0.99632 | 79,336 |
| [t01](results/dce_moby_tuning_20261022_8k_t01_ih256/metrics.json) | intensity hash 8-256, table 2^17 | 14.16% | 16.28% | 49.04 | 0.99718 | 229,102 |
| [t02](results/dce_moby_tuning_20261022_8k_t02_ih512/metrics.json) | intensity hash 8-512, table 2^19 | 12.19% | 14.48% | 50.06 | 0.99809 | 776,062 |
| [t03](results/dce_moby_tuning_20261022_8k_t03_ih512_l12/metrics.json) | as t02, 12 levels | 12.95% | 15.31% | 49.57 | 0.99780 | 1,010,706 |
| [t08](results/dce_moby_tuning_20261022_8k_t08_ih1024/metrics.json) | intensity hash 8-1024, table 2^21 | 10.93% | 14.09% | 50.29 | 0.99840 | 2,822,768 |
| [t04](results/dce_moby_tuning_20261022_8k_t04_ih512_mt32/metrics.json) | t02 + motion t max 32 | 11.48% | 14.25% | 50.20 | 0.99813 | 780,506 |
| [t05](results/dce_moby_tuning_20261022_8k_t05_ih512_mt64/metrics.json) | t02 + motion t max 64 | 10.32% | 14.38% | 50.12 | 0.99814 | 788,888 |
| [t06](results/dce_moby_tuning_20261022_8k_t06_ih512_ms16/metrics.json) | t02 + motion x,y max 16 | 14.42% | 16.54% | 48.90 | 0.99761 | 787,444 |
| [t07](results/dce_moby_tuning_20261022_8k_t07_ih512_ms32/metrics.json) | t02 + motion x,y max 32 | 14.30% | 16.63% | 48.86 | 0.99770 | 828,742 |

Table sizes keep every level dense (vertex count at most the table size). Motion tables
stay 2^15, dense for all motion settings above. All runs: seed 0, `threads=4`.

**Run-to-run variation:** with `threads=4` the training is not bitwise reproducible.
The same J5 configuration gave 18.03% (first machine), 18.68% and 19.35% (this machine);
loss histories agree at step 1 and differ by step 500, with identical code, torch,
numpy and Python versions. In a 600-step check, two `threads=1` runs had identical
loss histories while two `threads=4` runs did not; `threads=1` was about 1.45 times
slower per run. From S3 on, all runs use `threads=1` (a compute setting only).
Single-run differences below about 1 point are not resolved.

**Findings so far (single runs):**
- Intensity hash maximum 128 -> 256 -> 512 lowers held-out RRMSE 18.7% -> 16.3% ->
  14.5%, with training RRMSE falling alike: the J5 run was underfitting spatially.
  Twelve levels at 512 were not better; 1024 (14.1%) is within the variation of 512.
- A finer spatial motion hash (x,y maximum 16 or 32) is worse by about 2 points.
  A finer motion time axis (32 or 64) lowers training RRMSE (11.5%, 10.3%) but not
  held-out RRMSE, and raises the worst held-out frame (36.0%, 37.6% versus 30.6%).
- SSIM follows RRMSE but stays within 0.9963-0.9984.
- t02 (intensity 8-512, motion unchanged) is carried forward as the simplest of the
  tied best settings.

**S3: seeds and learning rates** (t02 configuration, `threads=1`, 8k steps):

| Run | Change from t02 | Train RRMSE | Held-out RRMSE | PSNR (dB) | SSIM |
|---|---|---:|---:|---:|---:|
| [t09](results/dce_moby_tuning_20261022_8k_t09_ih512_th1_s0/metrics.json) | seed 0 | 12.00% | 14.69% | 49.93 | 0.99810 |
| [t10](results/dce_moby_tuning_20261022_8k_t10_ih512_th1_s1/metrics.json) | seed 1 | 12.65% | 15.13% | 49.68 | 0.99793 |
| [t11](results/dce_moby_tuning_20261022_8k_t11_ih512_th1_s2/metrics.json) | seed 2 | 12.42% | 14.99% | 49.76 | 0.99800 |
| [t12](results/dce_moby_tuning_20261022_8k_t12_ih512_th1_hlr3e-3/metrics.json) | hash rate 0.003 | 14.37% | 16.31% | 49.02 | 0.99715 |
| [t13](results/dce_moby_tuning_20261022_8k_t13_ih512_th1_hlr3e-2/metrics.json) | hash rate 0.03 | 12.30% | 14.87% | 49.83 | 0.99781 |
| [t14](results/dce_moby_tuning_20261022_8k_t14_ih512_th1_mlr3e-4/metrics.json) | MLP rate 0.0003 | 15.69% | 18.03% | 48.16 | 0.99579 |
| [t15](results/dce_moby_tuning_20261022_8k_t15_ih512_th1_mlr3e-3/metrics.json) | MLP rate 0.003 | 12.29% | 14.92% | 49.80 | 0.99801 |

- Seeds 0-2 give 14.94% +- 0.22 (sample standard deviation): the yardstick for
  single-run differences at 8k.
- Lower rates are worse (hash 0.003: +1.4 points; MLP 0.0003: +3.1 points). Higher
  rates (hash 0.03, MLP 0.003) tie the defaults, so 0.01/0.001 are kept.

**S4: step budget and batch** (t02 configuration, `threads=1`, seed 0, predictions
saved locally; t19 uses the intensity 8-1024 hash of t08):

| Run | Steps x batch | Train RRMSE | Held-out RRMSE | PSNR (dB) | SSIM | Worst held-out frame | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| [t09](results/dce_moby_tuning_20261022_8k_t09_ih512_th1_s0/metrics.json) | 8k x 4,096 | 12.00% | 14.69% | 49.93 | 0.99810 | 31.40% | 399 |
| [t16](results/dce_moby_tuning_20261022_24k_t16_ih512_th1/metrics.json) | 24k x 4,096 | 8.36% | 13.23% | 50.84 | 0.99842 | 31.50% | 1,012 |
| [t17](results/dce_moby_tuning_20261022_48k_t17_ih512_th1/metrics.json) | 48k x 4,096 | 7.66% | 12.81% | 51.12 | 0.99847 | 29.21% | 1,773 |
| [t18](results/dce_moby_tuning_20261022_12k_t18_ih512_th1_b16k/metrics.json) | 12k x 16,384 | 7.01% | 12.68% | 51.21 | 0.99846 | 25.74% | 1,667 |
| [t19](results/dce_moby_tuning_20261022_24k_t19_ih1024_th1/metrics.json) | 24k x 4,096, intensity 8-1024 | 5.55% | 12.89% | 51.07 | 0.99853 | 27.67% | 1,076 |

Seconds are training time with four runs in parallel on one thread each.

- More samples help with diminishing returns: 14.7% -> 13.2% -> 12.8% held-out
  RRMSE for 8k -> 24k -> 48k steps. At the same sample count as t17, the larger batch
  (t18) gives 12.68% with similar wall time.
- Training error keeps falling (to 5.6-8.4%) while held-out error levels off near
  12.7-12.9%. In t18 the fixed held-out MSE stays at about 8.5e-6 from step 5,000
  while the fixed training MSE keeps decreasing. The remaining error is mostly the
  gap between observed and held-out frames, not fitting capacity.
- The top runs (t17, t18, t19) lie within about one 8k seed standard deviation.
- The fixed-sample training MSE is occasionally above the held-out value (t17: 1.5e-5
  versus 8.5e-6) although the full-grid training RRMSE is lower. Probably a few large
  vessel errors in the 65,536 fixed samples; not investigated further.

**S5: seeds of the best setting and a combination** (12k x 16,384, `threads=1`):

| Run | Setting | Train RRMSE | Held-out RRMSE | PSNR (dB) | SSIM | Worst held-out frame |
|---|---|---:|---:|---:|---:|---:|
| [t18](results/dce_moby_tuning_20261022_12k_t18_ih512_th1_b16k/metrics.json) | intensity 8-512, seed 0 | 7.01% | 12.68% | 51.21 | 0.99846 | 25.74% |
| [t20](results/dce_moby_tuning_20261022_12k_t20_ih512_th1_b16k_s1/metrics.json) | intensity 8-512, seed 1 | 7.61% | 12.71% | 51.19 | 0.99842 | 20.56% |
| [t21](results/dce_moby_tuning_20261022_12k_t21_ih512_th1_b16k_s2/metrics.json) | intensity 8-512, seed 2 | 6.83% | 12.49% | 51.34 | 0.99851 | 25.90% |
| [t22](results/dce_moby_tuning_20261022_12k_t22_ih1024_th1_b16k/metrics.json) | intensity 8-1024, seed 0 | 4.11% | 13.24% | 50.84 | 0.99844 | 30.60% |

- The t18 setting is stable over seeds (held-out RRMSE sd 0.12 points).
- Combining the 8-1024 hash with the larger batch is worse on held-out frames (13.24%)
  while its training RRMSE drops to 4.11%.
- `predictions.npz` and `model.pt` of t16-t22 are kept locally only, as for earlier
  runs. No GIFs were made for these runs; branch, dynamic and tissue-curve metrics
  were not evaluated. The tuning used 24 runs, four more than the planned ~20,
  because of the added repeat, 1024-hash and seed runs.
- Not established: whether the setting transfers to other windows or a longer window.
- Data-only check (2026-10-23, no model): averaging the two true training frames
  around each held-out frame gives 12.76% held-out RRMSE (previous frame alone:
  17.65%), close to the best model's 12.63%. Per-frame model errors correlate with
  this interpolation error (r = 0.85 for t18). The 15 hardest frames lie at fast
  breathing transitions and are intermediate states, not copies of a neighbour (1 of
  15); there t18 averages 18.1% versus 21.2% for the truth average. The held-out
  plateau therefore mostly reflects how much the image changes between 0.1 s training
  frames. At 8k steps a finer motion time axis lowered the easier frames slightly
  (11.7% -> 11.0%) but not the hardest ones; the user decided not to test it further.

## Plateau schedule and early stop (2026-10-23): implemented

Approved by the user (2026-10-23) so that the step budget no longer needs tuning.
Optional `"schedule": "plateau"` for dce_moby ([run.py](run.py), documented in
[experiments/README.md](experiments/README.md)) with
`"held_out_split": "alternate_validation_test"`
([phantoms/moby.py](phantoms/moby.py) `split_midpoints`): the 75 midpoints become 38
validation frames (window frames 1, 5, 9, ...) and 37 test frames (3, 7, 11, ...).
Every 500 steps the MSE on all validation frames sets `ReduceLROnPlateau` (factor
0.5, patience 3, relative threshold 1e-3, all rate groups together); the plateau
after 4 reductions stops the run, `steps` is an upper limit, and the weights with the
lowest validation-frame MSE are kept and evaluated. Validation labels never enter the
loss; test frames are not seen in training or monitoring. `metrics.json` reports
training, validation and test frames; the summary row uses the test frames.
[evaluation/moby_split_eval.py](evaluation/moby_split_eval.py) re-scores saved runs
from `model.pt` on the same test frames (`metrics_alternate_split.json`).

**Validation completed:** 122 unit tests pass (5 new in
[tests/test_plateau_schedule.py](tests/test_plateau_schedule.py): split, rate
reductions and stop on a synthetic plateau, kept weights equal the best logged
validation MSE, configuration rules, end-to-end outputs and re-scoring). Without
`schedule`, a 400-step `threads=1` dce_moby run reproduces the pre-change loss
history, metrics and predictions exactly. The reloaded t18 model reproduces its saved
`metrics.json` exactly. A 3000-step smoke run (patience 1, at most 2 reductions,
every 100 steps) halved all rates once after two non-improving evaluations, stopped
at the step limit and kept step 2,900; one full validation evaluation costs about
5 s. The smoke run was not kept.

Cosine runs re-scored on the 37 test frames
([t16](results/dce_moby_tuning_20261022_24k_t16_ih512_th1/metrics_alternate_split.json),
[t17](results/dce_moby_tuning_20261022_48k_t17_ih512_th1/metrics_alternate_split.json),
[t18](results/dce_moby_tuning_20261022_12k_t18_ih512_th1_b16k/metrics_alternate_split.json),
[t19](results/dce_moby_tuning_20261022_24k_t19_ih1024_th1/metrics_alternate_split.json),
[t20](results/dce_moby_tuning_20261022_12k_t20_ih512_th1_b16k_s1/metrics_alternate_split.json),
[t21](results/dce_moby_tuning_20261022_12k_t21_ih512_th1_b16k_s2/metrics_alternate_split.json),
[t22](results/dce_moby_tuning_20261022_12k_t22_ih1024_th1_b16k/metrics_alternate_split.json)):
t16 12.31%, t17 12.20%, t18 11.99%, t19 12.49%, t20 12.55%, t21 12.00%, t22 12.51%
test-frame RRMSE. The best setting (t18, t20, t21) gives 12.18% +- 0.32 on these
frames, PSNR 51.57 dB, SSIM 0.9985.

**Plateau runs at R=2 and R=3 (2026-10-23): completed.** The best setting (intensity
hash 8-512, batch 16,384, rates 0.01/0.001, `threads=1`) with default plateau settings,
step limit 100k, seeds 0-2, six runs in parallel. Test frames: the same 37 as above.

| Run | Rank, seed | Kept / stop step | Reduction steps | Train RRMSE | Validation RRMSE | Test RRMSE | Test PSNR (dB) | Test SSIM | Minutes |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [p01](results/dce_moby_plateau_20261023_p01_ih512_b16k_r2_s0/metrics.json) | R=2, 0 | 22,500 / 24,500 | 12.5k, 17k, 19k, 21k | 4.53% | 12.73% | 11.64% | 51.96 | 0.99863 | 88 |
| [p02](results/dce_moby_plateau_20261023_p02_ih512_b16k_r2_s1/metrics.json) | R=2, 1 | 12,000 / 18,000 | 7.5k, 10.5k, 14k, 16k | 7.69% | 13.42% | 12.18% | 51.57 | 0.99841 | 68 |
| [p03](results/dce_moby_plateau_20261023_p03_ih512_b16k_r2_s2/metrics.json) | R=2, 2 | 22,000 / 26,000 | 9k, 15k, 20k, 24k | 5.14% | 12.37% | 12.07% | 51.65 | 0.99856 | 91 |
| [p04](results/dce_moby_plateau_20261023_p04_ih512_b16k_r3_s0/metrics.json) | R=3, 0 | 15,000 / 23,000 | 11.5k, 17k, 19k, 21k | 6.50% | 13.12% | 12.21% | 51.55 | 0.99850 | 85 |
| [p05](results/dce_moby_plateau_20261023_p05_ih512_b16k_r3_s1/metrics.json) | R=3, 1 | 18,000 / 22,000 | 8.5k, 13k, 16k, 20k | 5.42% | 13.41% | 12.38% | 51.43 | 0.99860 | 82 |
| [p06](results/dce_moby_plateau_20261023_p06_ih512_b16k_r3_s2/metrics.json) | R=3, 2 | 19,500 / 21,500 | 10.5k, 13k, 16k, 18k | 4.27% | 12.87% | 12.37% | 51.44 | 0.99860 | 80 |

Minutes are training time with six runs in parallel on one thread each.

- All six runs stopped at the plateau after four reductions (18k-26k steps); none
  reached the step limit. The kept step varies by seed (12k-22.5k).
- R=2: test RRMSE 11.96% +- 0.28, PSNR 51.73 dB, SSIM 0.9985, versus 12.18% +- 0.32
  for the cosine 12k runs (t18, t20, t21) on the same frames: within seed variation,
  with no step budget to choose, at about three times the training time.
- R=3: test RRMSE 12.32% +- 0.10, PSNR 51.47 dB, SSIM 0.9986. It adds 98 parameters
  and is not better than R=2 on the whole-image metrics; training RRMSE is similar
  (5.40% versus 5.79%).
- Training RRMSE falls to 4-8% while validation and test stay near 12-13%: the same
  observed-to-held-out gap as before.
- Not established: branch, dynamic or tissue-curve behaviour at R=3; other windows.
  `predictions.npz` and `model.pt` stay local.

## Branch GIFs of the best R=2 run (2026-10-23): motion partly captured, not cleanly separated

On request, [evaluation/moby_branch_gifs.py](evaluation/moby_branch_gifs.py) draws three
views of p01 (R=2, seed 0, kept step 22,500) over all 151 window frames in time order,
from `model.pt`; there is no true motion or reference intensity for these data:
[image](results/dce_moby_plateau_20261023_p01_ih512_b16k_r2_s0/visuals/window_image.gif)
(truth | prediction | absolute error),
[intensity](results/dce_moby_plateau_20261023_p01_ih512_b16k_r2_s0/visuals/window_intensity.gif)
(J(q, t) at fixed pixels, no motion | J(q, t) - J(q, t0)) and
[motion](results/dce_moby_plateau_20261023_p01_ih512_b16k_r2_s0/visuals/window_motion.gif)
(J(r + d(r, t), t0), learned intensity frozen at t0 = 26.5 s and moved by the learned
motion | |d(r, t)| in mm). These are the toy `reference_intensity` and `motion_only`
definitions. Fixed raw ranges: images 0..0.05, error 0..0.02, change +-0.01,
displacement 0..0.55 mm. One shared undithered palette keeps the GIFs at 5.4, 4.5 and
10.9 MB. [branch_gifs.json](results/dce_moby_plateau_20261023_p01_ih512_b16k_r2_s0/visuals/branch_gifs.json)
stores the settings and, per frame, ||V(t) - V(t0)|| / ||V(t0)|| for each view.
[tests/test_moby_branch_gifs.py](tests/test_moby_branch_gifs.py) (3 tests) passes; all
125 tests pass.

Observed (relative change from t0; frames 50, 100, 150 share t0's breathing geometry,
verified before injection, so the truth changes there by contrast only):

| View | Max | At frames 50 / 100 / 150 | Mean over other frames | Profile correlation with truth |
|---|---:|---:|---:|---:|
| Truth | 79.5% | 3.1 / 5.7 / 7.9% | 55.4% | 1 |
| Prediction | 80.1% | 9.1 / 10.3 / 11.3% | 55.3% | 0.99 |
| Intensity J(q, t) | 68.5% | 14.5 / 14.6 / 15.2% | 46.8% | 0.95 |
| Motion only J(r + d, t0) | 72.0% | 19.8 / 19.8 / 20.1% | 52.8% | 0.88 |

- The intensity branch carries most of the image change from breathing: J at fixed
  coordinates changes by up to 68.5%, following the truth's breathing profile, where
  contrast alone would change it by about 3-8%. The change view shows red/blue dipoles
  along internal organ boundaries, i.e. moving edges. These norms are dominated by
  high-contrast edges, so shifts of 1-2 pixels already give large relative changes.
- The true in-plane motion is small, and the learned motion matches its size and
  direction at the body outline (ad hoc checks on the truth, from `model.pt`). Over the
  window the body area varies by 0.84%; the body outline moves at most by a mean of
  1.52 px (0.23 mm; 95th percentile 3 px, maximum 4 px) from frame 0, at frame 27. On
  that outline the learned |d| is 1.46 px on average (95th percentile 2.63 px).
  Moving frame 0 by the learned motion lowers the symmetric outline distance to frame k
  from about 1.5 to 0.7 px at mid-breath frames (22, 27, 75, 125) and raises the tumor
  IoU from 0.65 to 0.72-0.74.
- The learned motion is smooth (maximum 0.50 mm): the body-mean |d| is about 0.19 mm
  at frames 25 and 75 and about 0.07 mm at frames 50, 100 and 150. It follows the
  breathing period but does not return to zero at t0's geometry; at frame 40, close
  to that geometry, it lowers the tumor IoU from 0.81 to 0.71.
- Contrast is not cleanly in the intensity branch either. Ad hoc tumor means at frames
  50/100/150 relative to t0 (each frame's own indicator; J with t0's indicator): truth
  9.3/18.5/27.6%, prediction 11.3/17.9/20.7%, J at fixed coordinates 2.4/4.6/6.2%; tumor
  core truth 19.1/38.8/58.7%, prediction 20.7/30.2/34.7%, J 11.9/14.2/16.2%.
- Not established: how much of the breathing change an in-plane displacement can
  represent at all. The z = 100 slice has out-of-plane motion (tumor area per phase
  245-284 pixels), so part of it must appear as intensity change in a 2D model.
  *Correction (2026-10-30):* "tumor" in this section is the `tumor` indicator, which is
  the lesion's outer shell; `tumor_core` is its centre. The two are complementary partial
  volumes (their sum is at most 1), so the whole lesion is their sum. Per phase the
  partial-volume area is 244-284 pixels for the shell and 382-415 for the whole lesion.
  Visual and ad hoc diagnostics only; no branch metric is defined for these data.

## Semiseparable SS(r) baseline on the DCE-MOBY window (2026-10-25): completed

Approved by the user as the first baseline (2026-10-25), following the SS(r) comparisons
in Lozenski et al. 2022 and 2024. [evaluation/moby_svd_baseline.py](evaluation/moby_svd_baseline.py)
takes the uncentered truncated SVD of the 76 training frames (61,504 x 76), so
f(r, t) ~ sum_i u_i(r) v_i(t) with r (61,504 + 76) parameters. Validation and test frames
never enter the SVD; they use v_i(t) linearly interpolated in time. Scores come from the
same image report and the same 37 test frames as the neural fields.
[tests/test_moby_svd_baseline.py](tests/test_moby_svd_baseline.py) (2 tests: exact
recovery of rank-2 data with linear curves, outputs) passes; 127 tests pass. Results:
[svd_ranks.csv](results/dce_moby_svd_20261025_z100_w1250/svd_ranks.csv) (r = 1-76),
[svd_baseline.json](results/dce_moby_svd_20261025_z100_w1250/svd_baseline.json), full
reports for r = 1, 12, 13, 46 and
[rrmse_vs_parameters.png](results/dce_moby_svd_20261025_z100_w1250/rrmse_vs_parameters.png).
The J5 runs t00/t00b were re-scored on the test frames for this comparison.

| Representation | Parameters | Test RRMSE | Test PSNR (dB) | Test SSIM |
|---|---:|---:|---:|---:|
| SS(1) | 61,580 | 37.70% | | |
| NF, J5 structure, 8k (t00 / t00b) | 79,336 | 18.25% / 18.77% | 48.06 / 47.81 | 0.9967 / 0.9964 |
| SS(2) | 123,160 | 22.50% | | |
| SS(5) | 307,900 | 13.11% | | |
| SS(8) | 492,640 | 12.20% | | |
| SS(12) | 738,960 | 12.19% | 51.56 | 0.99869 |
| NF best, plateau (p01-p03) | 776,062 | 11.96% +- 0.28 | 51.73 | 0.9985 |
| NF best, cosine 12k (t18, t20, t21) | 776,062 | 12.18% +- 0.32 | 51.57 | 0.9985 |
| SS(13) | 800,540 | 12.28% | | |
| NF hash 8-1024 (t19 / t22) | 2,822,768 | 12.49% / 12.51% | | |
| SS(r), r >= 30 | >= 1.85 M | 12.14% | | |

- SS(r) reaches a floor of 12.14% (minimum 12.12% at r = 25) once it reproduces the
  training frames (training RRMSE 0.36% at r = 30, 0 at r = 76). At full rank it equals
  linear interpolation of the true training frames, the data-only check above.
- At a small budget the NF is much better: 79k parameters give 18.3-18.8% versus 37.7%
  for SS(1) and 22.5% for SS(2) with 1.6 times the parameters.
- At the tuned budget the two are comparable: 11.96% +- 0.28 (plateau) versus 12.19% for
  SS(12) and 12.28% for SS(13). The best NF seed (11.64%) is below the SS floor, but
  SS(8) already reaches 12.20% with 493k parameters, and SS(12) has the higher SSIM.
- Both are limited by the change between 0.1 s training frames; this window cannot
  separate them further. Consistent with Lozenski et al. 2024, where the NF matched a
  semiseparable approximation of similar size in embedding.

## Embedding study in the format of Lozenski et al. 2022 (2026-10-25): completed

Approved by the user (2026-10-25): compare only SS(r) and the current architecture, under
both protocols, and add a compute-device option for later full-frame runs on Vista.

Code (commits `13f0cb8`, `e648a69`):
- Optional `"device"` (`cpu` default, `cuda`, `mps`) in [run.py](run.py); batches are still
  drawn with the CPU generator and `model.pt` is saved on the CPU. Without it, 400-step
  cosine and plateau runs reproduce the pre-change loss histories, metrics and
  predictions exactly. On this machine's MPS a 400-step run matched the CPU at steps 0-1
  and then drifted slightly (held-out RRMSE 30.08% versus 30.30%), 2.4 times faster.
  **CUDA is not verified yet** (no NVIDIA GPU here).
- Protocol A, `"held_out_split": "none"` ([phantoms/moby.py](phantoms/moby.py)): all 151
  window frames are fitted and scored (`all_window_frames`). Protocol B is the held-out
  setting above (37 test frames).
- [evaluation/moby_svd_baseline.py](evaluation/moby_svd_baseline.py) `--protocol embedding`;
  [evaluation/moby_embedding_figures.py](evaluation/moby_embedding_figures.py) draws the
  paper's Figs. 4-6 and Table IV for our data, and in place of the POUnet partition maps
  (Fig. 7) the NF's intensity change and displacement at six times. SS ranks follow the
  paper's rules (closest parameter count, first to reach the NF's SSIM, first to reach its
  RRMSE). Frames: the scored frame nearest to and farthest from window frame 0. Points:
  tumor centroid at frame 0 and the body pixel with the largest temporal std.
- [tests/test_moby_embedding.py](tests/test_moby_embedding.py) (3 tests); 130 tests pass.

Protocol A runs: the best setting (intensity hash 8-512, 12k cosine steps of 16,384
points, `threads=1`) on all frames, seeds 0-2
([e01](results/dce_moby_embedding_20261025_12k_e01_ih512_b16k_r2_s0/metrics.json),
[e02](results/dce_moby_embedding_20261025_12k_e02_ih512_b16k_r2_s1/metrics.json),
[e03](results/dce_moby_embedding_20261025_12k_e03_ih512_b16k_r2_s2/metrics.json)):
8.64%, 9.14%, 8.81% all-frame RRMSE, 26 minutes each with three in parallel.
SS(r) embedding: [svd_ranks.csv](results/dce_moby_svd_20261025_z100_w1250_embedding/svd_ranks.csv).

| Protocol | Representation | Parameters | RRMSE | PSNR (dB) | SSIM |
|---|---|---:|---:|---:|---:|
| A (all 151 frames) | SS(6) | 369,930 | 9.07% | 54.14 | 0.9991 |
| A | SS(7) | 431,585 | 7.99% | 55.23 | 0.9993 |
| A | SS(13) | 801,515 | 5.18% | 59.00 | 0.9996 |
| A | NF (3 runs) | 776,062 | 8.86% +- 0.25 | 54.34 +- 0.25 | 0.9991 |
| B (37 test frames) | SS(6) | 369,480 | 12.75% | 51.17 | 0.9985 |
| B | SS(13) | 800,540 | 12.28% | 51.50 | 0.9987 |
| B | SS(25) | 1,539,500 | 12.12% | 51.61 | 0.9988 |
| B | NF (plateau, 3 runs) | 776,062 | 11.96% +- 0.28 | 51.73 +- 0.21 | 0.9985 |

Figures and tables: [A](comparisons/dce_moby_embedding_20261025_A_all_frames/),
[B](comparisons/dce_moby_embedding_20261025_B_test_frames/) (each folder holds
`fig_singular_values`, `fig_frames`, `fig_activity_curves`, `fig_nf_decomposition` and
`table` PNGs, plus `embedding_figures.json` with every choice).

- Under the paper's embedding protocol, SS(r) is more parameter-efficient than the NF on
  this window: at about the same size SS(13) reaches 5.18% versus 8.86%, and SS(7)
  already beats the NF with 56% of its parameters. Under the held-out protocol the NF is
  slightly better than every SS(r), whose floor is frame interpolation.
- At the tumor centroid no representation follows the slow enhancement closely in either
  protocol; the breathing pixel is reproduced by all of them.
- Not established: whether the NF's embedding fit is limited by its 12k-step budget,
  which was tuned on the held-out protocol with half as many fitted frames (protocol A
  has no validation frames for the plateau schedule). Single window and slice.

## Full-series fit on Vista (2026-10-26/29): data checks, a 10k-step trial, SS(r) and the formal run done

Agreed so far (user, 2026-10-26):
- Protocol A (embedding, `held_out_split: "none"`): every frame is fitted and scored.
- No model change for now. Time stays in the existing motion time hash and intensity
  time grid; only their configured resolutions change.
- Rank is chosen from a data-only check (below): the SVD of frames of one respiratory
  phase, i.e. the rank of the contrast change alone.

Scale (checked against the code and the slice file):
- The whole series is 14,401 frames = 288 breaths x 50 frames + 1 (-36 to 684 s), which
  the existing window definition covers exactly (`first_frame` 0, `frames_per_cycle` 50,
  `cycles` 288). That is 61,504 x 14,401 = 885.7 M points; the data are 3.5 GB as float32.
- `run.py` materializes the full coordinate grid (float64 in numpy, 21 GB, plus the
  meshgrid copies; 10.6 GB as float32 on the device). Coordinates must be computed from
  the sampled indices instead. No resume from a checkpoint exists yet.
- Time is normalized over the window, so the current resolutions lose their per-breath
  meaning: the motion time hash (4-16 cells over 3 breaths, 5.3 per breath) would need
  about 1,536 cells for 288 breaths, and the intensity time grid (3-48, 16 per breath)
  4,608 to keep its per-breath resolution.
- Reference effort: e01 sampled each of its 9.3 M points about 21 times (12k x 16,384).
  The same density on the full series would be 18.8 B samples; the frames are highly
  redundant, so the actual budget is to be set from measured throughput and a pilot.

Recorded idea, not to be implemented without approval (M2): drive the motion branch by
the breathing phase psi(t) = (t mod T) / T with T = 2.5 s (50 frames), d(r, psi), so
all breaths share one displacement field. Even this phantom is only approximately
periodic (data checks below: most phases repeat to 0.1%, a few transition phases differ
by up to 33%), and real data would need a respiratory signal or a learned phase; it is
a physical assumption and a model change.

**Data-only checks (2026-10-26): completed.**
[evaluation/moby_series_checks.py](evaluation/moby_series_checks.py) (no model, code
`006286d`, 28 s, 1.2 GB peak memory) on all 14,401 frames of `moby_z100.h5`:
[series_checks.json](results/dce_moby_series_checks_20261026_z100/series_checks.json),
[tissue_curves.png](results/dce_moby_series_checks_20261026_z100/tissue_curves.png),
[time_resolution.png](results/dce_moby_series_checks_20261026_z100/time_resolution.png),
[same_phase_svd.png](results/dce_moby_series_checks_20261026_z100/same_phase_svd.png) and
`tissue_curves.csv`. [tests/test_moby_series_checks.py](tests/test_moby_series_checks.py)
(4 tests) passes; 134 tests pass.

- *Breathing periodicity.* Before injection, frames of the same respiratory phase are
  identical (10 s apart). Phase p and p + 50 differ by a median of 0.10%
  (||f(p) - f(p + 50)|| / ||f(p)||; consecutive phases differ by 13.3%), but 19 of 150
  pairs differ by more than 1% and 12 by more than 5%, up to 33% (phases 31, 36, 81, 86,
  132, 137, ...: fast breathing transitions). Phases 0, 50, 100, 150 are identical, so
  the branch-GIF reasoning above, which used them, stands.
- *Tissue kinetics* (partial-volume weighted mean with each frame's phase indicator;
  timing from the mean over each 50-frame breath). Liver is absent at z = 100.

  | Tissue | Pre-injection | Peak (time) | Rise 10-90% | Breathing modulation, RMS / enhancement range |
  |---|---:|---:|---:|---:|
  | artery | 0.121 | 0.154 (42.7 s) | 23.0 s | 32% |
  | tumor | 0.0078 | 0.044 (97.7 s) | 52.7 s | 2.0% |
  | tumor core | 0.0010 | 0.039 (102.7 s) | 54.0 s | 0.9% |
  | whole image | 0.0030 | 0.0048 (45.3 s) | 25.4 s | 0.6% |

  *Correction (2026-10-30):* the `tumor` row is the lesion's outer shell, not the whole
  lesion; `tumor_core` is its centre, and the whole lesion is the sum of the two indicators.

  The kinetics are slow: the fastest rise (artery) takes 23 s, about nine breaths.
  The modulation is what remains after the mask follows the motion; for the artery it
  is large (pre-injection peak-to-peak 128% of its enhancement range). Its cause is not
  established (partial volume of a thin vessel, or out-of-plane motion).
- *Time resolution* (least-squares piecewise-linear fit on N equal cells over the 720 s,
  error relative to the enhancement range). The breath-mean trend needs few cells:
  N = 72 (10 s per cell) gives at most 0.45% (artery), N = 288 (2.5 s, one cell per
  breath) at most 0.09%. Every-frame curves keep the modulation error (artery 32%, tumor
  2.0%) up to N = 288 and only begin to follow breathing from N = 576 (1.25 s). By
  construction the trend is linear between breath means, so its error drop beyond
  N = 576 says nothing about faster kinetics.
- *Rank of the contrast change* (uncentered SVD of the 72-73 frames of respiratory
  phases 0, 10, 20, 30, 40; the five agree within 0.4 points): rank 2 leaves 13.5-13.7%
  of the change from the first frame unexplained (image RRMSE 4.1-4.3%), rank 3 leaves
  0.8% (RRMSE 0.25%), rank 4 0.36% (0.11%).

Adopted from these checks (user, 2026-10-26):
- Rank R = 3: the smallest rank that explains the contrast change at fixed geometry
  (0.8% unexplained versus 13.6% at R = 2). It is a lower bound for the NF, whose
  intensity also has to carry what the motion branch does not.
- Intensity time grid: finest level of at most 288 cells over the series (2.5 s). This
  resolves the kinetics to 0.1% of their range and cannot follow the 2.5 s breathing,
  which then has to go to the motion branch or remain as error (for the artery about
  32% of its enhancement range).

**Draft run design (2026-10-26): input config and job script added (commit `9352257`),
tested by the 10k-step trial below; the formal step budget awaits approval.**
- Input: all 14,401 frames (`first_frame` 0, `cycles` 288, `frames_per_cycle` 50),
  protocol A, R = 3, seed 0, `device` cuda, reference time t0 = -36 s (frame 0).
- Changed from e01: motion time hash 384-1536 cells (same cells per breath as e01:
  1.33-5.33) with table 2^17 so every level stays dense; intensity time grid 3-288 cells;
  batch 65,536 (S4: a larger batch at the same sample count tied or helped); steps set
  after a throughput measurement (e01's density, 21 samples per point, would be about
  288k steps at this batch).
- Unchanged from e01: intensity hash 8-512 (2^19), motion space 2-8, rates 0.01/0.001,
  widths 64/32, image MSE only, cosine schedule, monitoring on fixed training samples.
- Model size 1,308,330 parameters (motion 542,720, intensity spatial 757,630), close to
  SS(17) with 1,290,385 on this series (75,905 per rank).
- Memory: training as coded should peak at an estimated 45 GB host memory (float64
  coordinate grid and its meshgrid copies; not measured) and 10.6 GB on the GPU. The
  whole-array SSIM would need about 114 GB for 14,401 frames (16 float64 copies of the
  volume, traced), so it is now computed in time chunks (below). With that, in-process
  evaluation is estimated at 50-70 GB host memory, dominated by the float64 coordinate
  grids of training and prediction (estimate, not measured).
- Code changes: chunked SSIM (done, below); Slurm scripts and the input config under
  `experiments/`; resume from a checkpoint only if the step budget exceeds the queue
  time limit; coordinates computed per frame block only if the host memory is too small.
  The deferred evaluation proposed first is no longer needed. SS(r) needs no change
  (`--protocol embedding --max-rank 60`, on a CPU node).
- Vista steps: environment (aarch64 torch with CUDA) and data hash check; CUDA check on
  the e01 window (400 steps, CPU versus CUDA); throughput at batch 16k/65k/262k; seed 0
  main run with in-process evaluation; SS(r) on a CPU node; seeds 1-2 if seed 0 is sound.
- Confirmed on Vista (GPU test below): 212 GB host memory, 2-day `gh`/`gg` limits, and
  the source data's `motion_vectors.h5` (displacement vectors per respiratory phase,
  per its README) exists.

**Time-chunked SSIM (2026-10-26): implemented, approved by the user.** skimage's SSIM
holds 16 float64 arrays of the input's size (traced with tracemalloc: exactly 16.0 at
500 and 1,000 frames of 248 x 248). [evaluation/metrics.py](evaluation/metrics.py)
`_ssim` now scores space-time arrays above 2^24 voxels in chunks of the last (time)
axis: each chunk's kept frames are computed with 3-frame halos and only the interior of
the SSIM map is summed, which is the whole-array mean up to rounding. Arrays at or
below 2^24 voxels (every earlier run: the DCE-MOBY window is 9.3 M) use the unchanged
single call. Validated:
- Two new tests in [tests/test_metrics.py](tests/test_metrics.py): 2D+t and 3D+t random
  arrays at four chunk sizes agree with the whole-array value to 1e-13 relative; below
  the threshold the result is bit-identical; `settings.ssim.computation` is written only
  when chunks are used. 136 tests pass.
- Real data: 1,000 DCE-MOBY frames (prediction = next frame) give whole-array
  0.998404721799573 and chunked 0.998404721799575 (relative difference 1.8e-15).
- Re-scoring `dce_moby_20261022_8k_j5_z100` from its `model.pt` reproduces the image
  section of its `metrics.json` exactly.
- Memory (tracemalloc, above the float32 inputs): 2.37 GB at 500 and 2.99 GB at 1,000
  frames, about 1.2 MB per frame, so about 20 GB at 14,401 frames instead of 114 GB.
  About 8 s per 1,000 frames on this machine. macOS RSS readings understate these
  values (compressed memory), so tracemalloc is used.

**Vista GPU test (2026-10-26): completed, CUDA verified.** The user asked for a simple
check that the GPU can be used; nothing else was run.
- Environment: load `gcc/15.1.0` and then `python3/3.11.8` as two separate
  `module load` calls (on one line python3 did not load). Venv `$WORK/envs/nf-crt`
  (5.6 GB) with torch 2.14.0+cu130, numpy 1.26.4, h5py 3.16.0, scipy 1.13.1,
  scikit-image 0.26.0, matplotlib 3.9.4, the local versions except the CUDA build. The
  venv's python needs the module loaded (libpython). Code: a clone of `motion-static`
  at `$WORK/nf_crt_dynamic_imaging` (commit `4123848`); 136 tests pass on the login
  node. `$WORK/moby_slice/moby_z100.h5` has the local file's sha256.
- Test: e01's window setting (protocol A, R = 2, batch 16,384, seed 0) for 400 steps
  with `device` cuda on a `gh-dev` node (job 1102585, `srun`, allocation ASC25089;
  NVIDIA GH200 120GB, 97,871 MiB GPU memory, driver 590.48.01). The step-1 batch MSE
  equals the local CPU run (3.98318e-4); afterwards the runs drift as on MPS:
  all-frame RRMSE 24.21% versus 23.76% on the CPU, SSIM 0.99161 versus 0.99177.
  Training took 14.4 s versus 61.3 s on this machine's CPU (one thread). Outputs stay in
  `$WORK/gpu_test/cuda_400`; nothing was committed from the test.
- Vista facts: the GH200 node has 212 GB host memory, so the estimated 45 GB training
  and 50-70 GB in-process evaluation fit and per-block coordinates are not needed.
  Queue limits: `gh` and `gg` 2 days, `gh-dev` 2 h, `gb` 12 h; resume is needed only for
  runs over 48 h. ASC25089 has 14,947 SUs (expires 2027-10-31).
- The source folder `/work/03453/villa13/vista/proj/moby-data` does contain
  `motion_vectors.h5` (16.5 GB, readable), `phantom_anatomy_0.h5` and `moby_mesh.h5`.
  True motion may therefore exist for these data; the files were not opened. *Update
  (2026-11-04):* `motion_vectors.h5` was inspected; see the last section.

**10k-step trial on the full series (2026-10-26): completed.** Agreed with the user as a
short job to measure throughput and memory before the formal run; no other change.
- Input [experiments/dce_moby_full_series.json](experiments/dce_moby_full_series.json)
  (the draft design above with 10,000 cosine steps) and the job script
  [experiments/vista/train.sbatch](experiments/vista/train.sbatch), both commit
  `9352257`, which the run's `config.json` records. Job 1102639, `sbatch -p gh-dev -t
  02:00:00`, one node, allocation ASC25089. It started at 18:27:35, the same evening,
  far earlier than Slurm's estimate, and ended after 18 min 04 s with exit code 0
  (about 0.3 SU).
- Records: [dce_moby_full_20261026_10k_f00_ih512_b64k_r3_s0](results/dce_moby_full_20261026_10k_f00_ih512_b64k_r3_s0/)
  (`config.json`, `metrics.json`, `loss.csv`, `loss.png`, `run.log`,
  `monitor_samples.npz`, `source.zip`, the Slurm log and `gpu-1102639.csv`; checksums
  match Vista's). `model.pt` (5.3 MB) stays on Vista in the same folder.
- Throughput: training took 549 s, 54.4 ms per step at batch 65,536 (1.2 M samples/s);
  the 10k steps drew 655 M samples, 0.74 per point. The GPU ran at 97% utilization
  with 14,940 MiB in use (nvidia-smi, includes PyTorch's cache) of 97,871 MiB.
  Evaluation of all 14,401 frames took about 8 min (GPU 25%, then idle during SSIM).
- Host memory peak 67.7 GB (`/usr/bin/time -v` maximum RSS), within the 50-70 GB
  estimate and a third of the node's 212 GB. Per-block coordinates are not needed.
- Fit (protocol A, all frames): RRMSE 10.61%, PSNR 54.67 dB, SSIM 0.99913 (time-chunked);
  activity-curve RRMSE 0.27%. The fixed-sample training MSE fell from 2.65e-4 (step 1) to
  3.34e-6 and was still falling when the cosine schedule reached zero.
- Per-frame RRMSE: median 10.04% (10th-90th percentile 5.45-14.15%, 99th 20.37%). It
  does not grow over the series: the median is 9.9-10.6% in every interval from
  pre-injection to 684 s. It depends strongly on the breathing phase: the median over
  frames of one phase (frame index mod 50) ranges from 3.53% (phase 23) to 16.52%
  (phase 49). The worst frames are the first ones: 55.4% at frame 0 (t = -36 s, the
  motion reference frame) and 38-55% for frames 0-4, against 15.6% at frame 50.
- Not comparable with e01 (8.64% on the 151-frame window): different frames, rank and
  budget. SS(r) on the full series has not been computed. Whether the phase-dependent
  error comes from the step budget, the motion branch or the time resolution is not
  established.
- Projection, not measured: e01's sampling density (21 samples per point) would be
  about 288k steps, 4.4 h of training at this speed plus 8 min of evaluation, about
  4.5 SU on `gh`, well inside its 48 h limit.

**Formal run, SS(r), GIFs and embedding figures (2026-10-27): submitted; all done (results below).**
Approved by the user: e01's sampling density, about 288k steps at batch 65,536, cosine
schedule, seed 0, on `gh`; GIFs of (A) one frame per breath at respiratory phase 0 and
(B) three-breath segments at the start, the artery peak, the tumor peak and the end;
the embedding figures in the format of Lozenski et al. 2022 against SS(r) on the full series.
- Vista's `summary.csv` held the trial's row, byte-identical to the pushed commit; it
  was restored and the clone pulled (commit `b630abe` at submission, `5e52615` later;
  neither changes training or scoring code).
- Jobs (allocation ASC25089; each later job starts only after its inputs succeed):

  | Job | Queue, limit | What | Output in `results/` |
  |---|---|---|---|
  | 1104729 | `gh`, 8 h | `train.sbatch dce_moby_full_series.json --steps 288000` (21.3 samples per point; e01's density is 286,113 steps) | `dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0` |
  | 1104733 | `gg`, 12 h | `moby_svd_baseline` on the trial run's data settings, `--protocol embedding --max-rank 60`, trial marked | `dce_moby_svd_20261027_z100_full_embedding` |
  | 1104764 | `gg`, 1 h, after 1104729 | branch GIFs A: `--frames 0:14401:50 --name phase0` (289 frames) | the run's `visuals/phase0_*` |
  | 1104765 | `gg`, 1 h, after 1104729 | branch GIFs B: `--frames 0:151 1500:1651 2600:2751 14250:14401 --name segments` (604 frames) | the run's `visuals/segments_*` |
  | 1104766 | `gg`, 6 h, after both | `moby_embedding_figures` with the formal run | `dce_moby_embedding_20261027_full_A_all_frames` |

  Estimates, not measured: training 4.4 h plus 8 min evaluation; SS(r) 4-6 h (about
  5 min of scoring per rank); embedding figures 1-2 h (SVD again and a CPU prediction of
  all 885.7 M points at about 0.3 M points/s); about 7 SU in all.
- New job script [experiments/vista/evaluate.sbatch](experiments/vista/evaluate.sbatch)
  runs one evaluation module on a CPU node. TACC jobs start with `OMP_NUM_THREADS=1`, so
  the first SS(r) submission (1104730) started with one BLAS thread; it was cancelled
  after 1 min, while still loading data, and resubmitted with every core. With 144
  threads, loading, the SVD and the first two ranks took under 13 min.
  The script now gives numpy's BLAS every core and torch 16 threads: CPU inference in
  batches of 8,192 points peaks at about 8 threads (laptop: 0.17, 0.30, 0.33 and 0.28 M
  points/s at 1, 4, 8 and 10 threads).
- [evaluation/moby_branch_gifs.py](evaluation/moby_branch_gifs.py): `--frames`
  (window frame ranges START:STOP[:STEP], which must start at frame 0, the motion
  reference frame from which every change is measured) and `--name` (output prefix;
  the default keeps `window_*.gif` and `branch_gifs.json`). Captions give window frame
  indices; the record adds `frame_ranges` and `window_frames`. Without `--frames` the GIFs
  and stills are byte-identical to the previous code on a tiny run. Two tests added
  ([tests/test_moby_branch_gifs.py](tests/test_moby_branch_gifs.py)); 137 tests pass.
- Fixed a test failure left by commit `9352257`: the experiments layout test allowed
  only `README.md` and `template.json`. It now allows the agreed
  `dce_moby_full_series.json` and `vista/`, and the experiments README says so.
- Preview with the 10k-step trial model, made on this machine (scratch copy of the run
  with the local data path, same sha256; not committed). A: 2.5 min, 6.1 GB, GIFs of
  6.7, 3.5 and 20.6 MB; B: 5 min, 37.3 MB for the largest GIF. What it shows for the trial:
  at the phase-0 frames, where the true geometry repeats, the learned displacement is
  still up to 0.19 mm and the motion-only view differs from t0 by a median 52%. The
  predicted image's change from frame 0 (median 67%) is twice the truth's (32%), because
  frame 0 itself fits worst (55% RRMSE). The intensity-change panel saturates at the
  tumor, whose enhancement (about 0.036 raw) exceeds the default display range of
  +-0.01; the formal GIFs keep the default ranges.
  A further preview of window frames 0-150 (`--frames 0:151`, every frame of the first
  three breaths) shows the breathing, which phase-0 frames cannot show. In-plane motion
  is small (learned |d| at most 0.20 mm, 1.3 px). From the trial's `metrics.json`: the
  truth changes from frame 0 by up to 79% within a breath, while the median per-frame
  RRMSE at each of the 50 breathing phases is 3.5-16.5%, so the prediction follows the
  breathing.

**SS(r) on the full series (job 1104733): completed 2026-10-27.**
[results/dce_moby_svd_20261027_z100_full_embedding/](results/dce_moby_svd_20261027_z100_full_embedding/)
holds `svd_baseline.json`, `svd_ranks.csv`, `rrmse_vs_parameters.png` and the job log
`slurm-1104733.log` (checksums match Vista's).
- 3 h 39 min on one `gg` node (about 1.2 SU; about 3.5 min of scoring per rank), peak
  host memory 40.0 GB, code `b630abe` with 144 threads (from the job log).
  `svd_baseline.json` records `code_commit` `5e52615`, because the module reads the
  commit when it writes the record and the clone was pulled during the run;
  `b630abe..5e52615` changes only the branch GIFs, tests, READMEs and
  `evaluate.sbatch`, not SS(r) or scoring. The record is left as written.
- Embedding protocol, all 14,401 frames fitted and scored; r(61,504 + 14,401) parameters:

  | r | Parameters | RRMSE | PSNR (dB) | SSIM |
  |---:|---:|---:|---:|---:|
  | 1 | 75,905 | 37.72% | 43.65 | 0.9837 |
  | 3 | 227,715 | 18.01% | 50.07 | 0.9969 |
  | 6 | 455,430 | 10.93% | 54.41 | 0.9988 |
  | 7 | 531,335 | 9.94% | 55.23 | 0.9989 |
  | 10 | 759,050 | 7.45% | 57.74 | 0.9995 |
  | 17 | 1,290,385 | 4.82% | 61.52 | 0.9997 |
  | 18 | 1,366,290 | 4.59% | 61.95 | 0.9997 |
  | 30 | 2,277,150 | 2.41% | 67.54 | 0.9999 |
  | 60 | 4,554,300 | 0.55% | 80.40 | 1.0000 |

- The NF has 1,308,330 parameters, between SS(17) and SS(18). The 10k-step trial
  (10.61%) matches SS(6)-SS(7), which use 35-41% of its parameters. The formal run is
  the comparison to make; the trial is marked in the figure only for reference.
- Queue: at 2026-10-28 10:12 CDT the training job 1104729 had been pending for 19.5 h
  (reason Priority; 605 jobs pending on `gh`, 136 of them with higher priority, 572 of
  576 nodes allocated). Slurm gave no start estimate.

**Formal run and its evaluation jobs (2026-10-28/30): completed.**
Records copied from Vista with matching checksums (`model.pt` stays on Vista); the
summary row is byte-identical to the one the run wrote on Vista.
- Training, [results/dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0/](results/dce_moby_full_20261027_288k_f01_ih512_b64k_r3_s0/):
  job 1104729 started 2026-10-28 19:19 after 28.6 h in the queue and ran 5 h 23 min
  (about 5.4 SU). Training took 18,456 s, 64.1 ms per step (the trial had 54.9 ms; the
  cause was not checked); 14.9 GB GPU memory at 97% utilization, 67.6 GB peak host
  memory. The fixed-sample training MSE fell to 6.19e-7 and flattened only as the
  cosine rate reached zero.
- All 14,401 frames: RRMSE 4.10%, PSNR 62.92 dB, SSIM 0.99977 (ROI: 4.10%, 60.26 dB,
  0.99958). Per-frame RRMSE: median 3.23%, 95th percentile 6.39%, maximum 54.25% at
  frame 0. The median per breathing phase is 1.6-7.2%; the median per 72 s block is
  3.2-3.5% over the whole series.
- Embedding figures and table (job 1104766, 16.5 min, 49.9 GB),
  [comparisons/dce_moby_embedding_20261027_full_A_all_frames/](comparisons/dce_moby_embedding_20261027_full_A_all_frames/):

  | Method | Parameters | RRMSE | PSNR (dB) | SSIM | Rank choice |
  |---|---:|---:|---:|---:|---|
  | SS(17) | 1,290,385 | 4.82% | 61.52 | 0.99971 | closest parameter count |
  | SS(21) | 1,594,005 | 3.91% | 63.34 | 0.99978 | first to reach the NF's RRMSE and SSIM |
  | NF | 1,308,330 | 4.10% | 62.92 | 0.99977 | one run, seed 0 |

  SS(r) needs r = 21 (22% more parameters) to match the NF; SS(20) (4.13%) does not.
  `fig_frames.png` shows frame 0 (the rule picks the frame nearest to frame 0, itself),
  which is the NF's worst frame. At the tumor centroid the activity curves agree; the
  second point (largest temporal std, an edge pixel that switches with every breath)
  becomes a filled band over 14,401 frames and cannot be read. The intensity-change row
  of `fig_nf_decomposition.png` saturates at the tumor at the +-0.01 range.
- Branch GIFs B (job 1104765, 10.8 min, 5.1 GB) in the run's `visuals/segments_*`
  (15.0, 1.8 and 37.1 MB), log `visuals/slurm-1104765.log`. Learned |d| is at most
  0.27 mm. As in the trial, t0 is a separate state of both branches: at frames 50, 100
  and 150, whose true geometry equals frame 0, the prediction differs from frame 0 by
  62% and the motion-only view by 58%, and the motion-only change never falls below
  16.5% in any segment. Intensity at fixed coordinates changes from t0 by 4.7% at
  frame 5 and 8.5% at frame 22, before the contrast arrives (about t = 0 s), then stays
  flat over the first segment (about 1% in the trial). Not tested why; a possibility is
  that frame 0, the only frame with zero motion, carries 1/14,401 of the loss.
- GIF A (job 1104764) timed out at 1 h with no output, on node i617-052, after 4 s of
  CPU time, 0.3 GB of memory and 14.7 MB read: it stalled at startup, not in rendering
  (cause not diagnosed). Resubmitted on 2026-10-29 as job 1109328 with the same command
  (`gg`, 1 h, excluding that node; code `d18f5d2`, no change to the GIF code since
  `5e52615`): completed in 2 min 17 s on i614-023 after 2.4 h in the queue, 11.0 GB peak.
  Outputs in the run's `visuals/phase0_*` (GIFs of 4.7, 2.9 and 18.8 MB), log
  `visuals/slurm-1109328.log`; checksums match Vista's.
- GIF A at the 289 phase-0 frames, where the true geometry equals t0's: learned |d| is
  at most 0.23 mm. The motion-only view differs from t0 by 57.5-58.6% at every one of
  them over the 720 s, so the motion at phase 0 is a constant offset from t0 that does
  not drift with the contrast. The intensity at fixed coordinates follows the truth's
  change from frame 0 (median 41% versus the truth's 32%) and exceeds it by about
  0.08-0.10 throughout, about the size of its step right after t0 (8.4% at frame 50).
- With the user's approval, Vista's `summary.csv` (identical to the pushed file) was
  restored and the clone pulled to `d18f5d2`; the copied records there were unchanged.

**Lesion activity curves of the formal run (2026-10-30): completed.** Approved by the user:
the LAC of Lozenski et al. 2024 (ProxNF, Table II), whose embedding study compares one
parameter-matched SS(r) with the NF by whole-image and lesion-ROI RRMSE/SSIM and the LAC
RRMSE. Definition in [METRICS.md](METRICS.md) Section 3.6 (agreed with the user): partial-volume
weighted mean with each frame's own respiratory-phase mask, for the whole lesion
(`tumor` + `tumor_core`), the shell (`tumor`) and the core (`tumor_core`).
- Code `cf2314a`: [evaluation/moby_lesion_curves.py](evaluation/moby_lesion_curves.py) and
  [tests/test_moby_lesion_curves.py](tests/test_moby_lesion_curves.py) (2 tests: Gram-matrix
  SS factors equal the full SVD; truth, SS(r) and NF curves equal weighted means of the full
  images on an asymmetric lesion; four rejections). 139 tests pass. On the user's request
  the figure's first column shows the 10-90% rise of the whole lesion's breath-mean curve
  (16.5-71.5 s) instead of all 14,401 frames, which were unreadable, and the legend moved
  clear of it (`6fc5b53`, `ccf0b6b`, one more test; 140 tests pass). The outputs were
  regenerated at `ccf0b6b`: the curves are bitwise identical, only the figure and the
  recorded commit changed.
- Run on this machine (3.4 min, 5.3 GB) with the formal run's `model.pt` (sha256 equal to
  Vista's) and `--data-file ~/Data/dce-moby/moby_z100.h5` (recorded sha256):
  [comparisons/dce_moby_lesion_curves_20261030_full_A/](comparisons/dce_moby_lesion_curves_20261030_full_A/).
  The rebuilt SS(17) and SS(21) reproduce the saved RRMSE (difference below 1e-12) and
  singular values (2e-13). An earlier scratch computation of the same definition agrees
  to 1e-7.

  | Region | SS(17) | SS(21) | NF | Pre-injection mean: truth / SS(17) / NF |
  |---|---:|---:|---:|---:|
  | whole lesion | 1.10% | 1.07% | 0.41% | 0.00553 / 0.00623 / 0.00563 |
  | shell | 1.54% | 1.50% | 0.61% | 0.00782 / 0.00873 / 0.00779 |
  | core | 0.74% | 0.69% | 0.63% | 0.00102 / 0.00135 / 0.00139 |

- In `lesion_curves.png`: before the injection SS(r) lies 12-13% above the whole-lesion
  and shell curves, while the NF follows them except right after frame 0 (t0's separate
  state). Within each breath the lesion mean still varies, as the mask follows the
  motion; at the peak the NF follows this variation and SS(r) falls short on the high
  plateaus. On the core all three are close and slightly above the truth.
- For context only (different phantom, frame rate and lesion): ProxNF's 2D embedding
  reports LAC RRMSE 2.82% for SS(12) and 2.91% for its NF at 430 K parameters.

Still open:
- Whether t0's separate state (frame 0 at 54%) needs a change; a model decision.
- Seeds: decided by the user (2026-10-29) that one seed (0) is enough for the full series; no seeds 1-2.
- Whether to widen the GIFs' intensity-change display range for the whole series.
- Whether to use `motion_vectors.h5` for motion evaluation (a separate decision; its
  layout and convention are in the next section).

## `motion_vectors.h5` of the DCE-MOBY source data (2026-11-04): inspected, read only

The user asked whether the phantom has motion ground truth. The file was read on a Vista
login node with h5py (interactive commands, no script saved); nothing was copied or
written. Verified:
- `/work/03453/villa13/vista/proj/moby-data/motion_vectors.h5` (16.5 GB), created
  2025-11-10 from MOBY's text output `moby_vec_frame1_to_frame{}.txt`. Datasets:
  `motion` (248, 248, 725, 3, 200) float32, attributes `dt` 0.05, `spacing` 0.15 mm,
  `units` mm; `interpolated` (248, 248, 725, 200) int8; one lzf chunk per phase.
- Grid and layout: the full-body grid of `phantom_anatomy_0.h5` (248, 248, 725), stored
  with x and y swapped relative to p0 and the indicators. The phase-0 liver indicator
  matches anatomy label 29 with Dice 0.93 after the swap at z offset 175
  (26.25 mm / 0.15 mm), 0.45 without it. So p0's `z_index` 100 is motion z index 275.
  The motion array has the anatomy's layout, with component k along its own axis k: in
  p0's (x, y, z) layout ux = component 1, uy = component 0, uz = component 2.
- Reference: u = 0 everywhere at phase 0. At z index 275 inside the run's ROI, u is also
  0 at phases 50, 100 and 150, and phases 25, 75, 125, 175 are equal (the four identical
  breaths of the slice). Elsewhere phase 50 differs from phase 0 by up to 0.64 mm.
- Direction: u(X) moves the phase-0 position X to its phase-p position, as the source
  file name says. Warping the phase-0 indicators (all four tissues, linear
  interpolation) by I_p(x) = I_0(X(x)) with X + u(X) = x leaves 28% of the no-warp
  difference at phase 25 (one step x - u(x): 29%; 33% at phase 12). The opposite sign
  gives 124-136%, the other layouts and component orders 53-101%, a flipped x or z sign
  over 120%. The y component hardly changes the indicators (y sign flipped 31%, y = 0
  29%), so its sign is not separately confirmed.
- By tissue (one step, phase 25): liver 14%, lesion 60%, artery 72% of the no-warp
  difference. The lesion's 3D indicator centroid moves (2.70, -0.59, 3.73) voxels at
  phase 25; the mean u over the phase-0 lesion is (2.39, -0.82, 2.44). The signs agree,
  but the z shift is 1.5 times larger, so the lesion's motion in the indicators follows
  this field only approximately.
- `interpolated`: -1 at 99.3% of voxels outside the anatomy and at 5.3% of body voxels in
  the p0 crop (u = 0 there; 2.8% of body pixels of the ROI at z = 100); 0 at 31% and 1 at
  64% of body voxels. The values are not documented; 0 and 1 are probably direct and
  interpolated vectors (an assumption).
- At z = 100, phase 25 (the largest of the checked phases): in-plane |u| up to 3.95 px
  (0.59 mm) in the ROI and |uz| up to 5.64 voxels (0.85 mm); on the lesion, mean in-plane
  |u| 2.78 px and mean uz +2.88 voxels. Through-plane motion is as large as in-plane
  motion. The lesion's cross-section centroid moves (1.02, 0.15) px while its mean
  in-plane u is (2.58, -0.68) px, because the slice cuts the lesion at another height: the earlier "the tumor
  centroid moves by one pixel" is the cross-section's apparent motion, not the in-plane
  tissue displacement.

In the model's convention Î(r,t) = J(r + φ(r,t), t) with t0 at phase 0, the in-plane
truth would be φ(x) = X(x) - x ≈ -u(x) (x and y components). Through-plane motion
changes the slice content in a way no in-plane warp explains, so a comparison with the
2D φ is incomplete. Whether and how to use the field for evaluation is the user's
decision; nothing was implemented.

**Reference intensity against reference-configuration frames (2026-11-04): defined,
displacement extraction running.** The user chose to score the intensity branch only at
the frames whose true displacement on the scored grid equals t0's (rule A, METRICS.md
Section 3.7; 2D for now, written to be reused in 3D), with spatial SSIM per frame and the
full grid and ROI. The metric itself is not implemented yet.
[phantoms/moby_motion_slice.py](phantoms/moby_motion_slice.py) copies the displacement at
chosen p0 planes into p0's layout: `displacement` (x, y, z, 3, phase) in mm with
components (ux, uy, uz), the `interpolated` flag, the z offset (175, from p0's `fov`) and
the source's sha256; it rejects a nonzero phase 0.
[tests/test_moby_motion_slice.py](tests/test_moby_motion_slice.py) (2 tests: layout,
component order and planes on a synthetic source; rejections) passes; 142 tests pass.
Computation on Vista runs as Slurm jobs, not on the login node (user, 2026-11-04).

**Displacement extraction for z_index 100 (2026-11-04): completed.** Slurm job 1121656
(`gg`, `evaluate.sbatch`, code `8cb8b1e`, 5 min, 0.65 GB peak) wrote
`~/Data/dce-moby/moby_z100_motion.h5` (43 MB, sha256 `38d57e80...f269`, equal to the
Vista copy in `$WORK/moby_slice/`; job log `motion_slice.1121656.log` next to it). The
source's sha256 is `74620e72...3192`. Verified locally:
- Phase 0 is zero; phase 25 in the ROI matches the inspection above (in-plane up to
  3.95 px, |uz| up to 5.64 voxels).
- Only phase 0 has exactly zero displacement on the slice, so rule A as written in
  METRICS.md Section 3.7 gives the 73 phase-0 frames, not the expected 289.
- Phases 50, 100 and 150 differ from zero by at most 9.15e-6 mm (6e-5 px; 129 to 566 of
  184,512 values). Their indicators equal phase 0's exactly, and their pre-injection
  frames differ from frame 0 by 0.8e-6 to 1.4e-6 relative. Frame 200 (phase 0, 10 s
  later) equals frame 0 bitwise, so the pre-injection intensity is constant and these
  differences come from the configuration.
- The next closest phases (39, 89, 139, 189) have up to 5.3e-3 mm (0.036 px) and a
  2.9e-4 relative image difference; phase 25 differs by 78%.

Decided by the user (2026-11-04): a tolerance of 1e-3 grid spacings (1.5e-4 mm) on the
length of the displacement difference, instead of exact equality (which gives 73 frames).

**Reference intensity of the formal run (2026-11-04): completed.**
[evaluation/moby_reference_intensity.py](evaluation/moby_reference_intensity.py)
implements METRICS.md Section 3.7; its core functions take 2D or 3D grids (one phase of
the displacement is read at a time). `spatial_ssim()` in
[evaluation/metrics.py](evaluation/metrics.py) exposes the existing SSIM settings for one
frame. [tests/test_moby_reference_intensity.py](tests/test_moby_reference_intensity.py)
(3 tests) checks the vector-length deviation on a 3D HDF5 grid and the frame choice, the
pooled and per-frame scores against direct computation (error_metrics and skimage SSIM,
on 3D frames), and the command on a tiny embedding run whose t0 is not at phase 0, with
four rejections. 145 tests pass.

Run locally (code `fd30541`, 7.5 GB peak, about 1 min):
[comparisons/dce_moby_reference_intensity_20261104_full_A/](comparisons/dce_moby_reference_intensity_20261104_full_A/).
- Frames: phases 0, 50, 100, 150 qualify, 289 frames from -36 to 684 s every 2.5 s.
  Deviation lengths: 9.15e-6 to 9.42e-6 mm for phases 50, 100, 150; the next closest
  phases (89, 139, 189) 6.52e-3 mm. The tolerance lies 16 times above the first and 43
  times below the second.
- Scores of the intensity branch J^: RRMSE 53.43% on the full grid and the ROI, PSNR
  40.31 dB (full) / 37.65 dB (ROI), mean frame SSIM 0.9727 (full) / 0.9505 (ROI). The
  per-frame RRMSE is 52-55% at every frame: 55.0% before the injection, 54.1% during the
  rise (16.5-71.5 s), 52.2% at 71.5-200 s, 53.6% after 200 s, the same for all four
  phases. Frame 0 (54.25%) is the image error at t0, where the motion is zero by
  construction.
- So the intensity branch is not in t0's configuration at any reference frame, while
  the image fits these frames (2.0% at frames 5000 and 10000). This is the earlier
  observation that the learned motion never returns to t0's geometry, now measured.
- Scratch check (not saved, not a metric): at frames 5000 and 10000, J^ is closest to
  the observed frames of phases 184 and 10 of the same breath (17% RRMSE) and 53-56% from
  most other phases. J^ lies near a configuration between breaths, not t0's, and matches
  no observed frame closely.

## 3D embedding of a lesion box (2026-11-09): code ready, small real-data test passed

Decided with the user: set the ground truth aside and try the embedding in 3D. The full
3D series (248 x 248 x 200 voxels, 14,401 frames, 708 GB as float32) does not fit one
GH200 node (about 96 GB GPU, 212 GB host memory) and would need streamed data and
multi-GPU training. The user chose a 64^3 box around the lesion over the full series
(15 GB): source voxels x 93-156, y 161-224, z 65-128, centered on the phase-0 lesion
(x 108-142, y 175-210, z 80-114, from the local indicator files). First a small test to
check the code, then a Vista trial for throughput and memory.

Code (2D behavior unchanged):
- [phantoms/moby_slice.py](phantoms/moby_slice.py) `extract_box` (`--box X0 Y0 Z0 NX NY
  NZ`, optional `--frames FIRST STOP` of the time-sorted series): p0 (x, y, z, frame) and
  every phase's indicators in the box, with the box's own `fov`; prints the lesion's
  smallest margin to the box faces over all phases. The frame-time pass is shared with
  the slice extraction (`frame_order`).
- [phantoms/moby.py](phantoms/moby.py) reads box files: truth (y, x, z, t), axis z,
  four coordinate bounds, `spatial_dimensions` 3 and `depth` in the run config.
- Models: time is the last coordinate everywhere (`[:, :-1]` space, `[:, -1]` time);
  the hash grid accepts 4 coordinates (dense row-major index and Instant-NGP's fourth
  prime); the motion field outputs one component per spatial axis; the low-rank spatial
  basis uses a 3D grid in 3D.
- [phantoms/data.py](phantoms/data.py) `CoordinateGrid` computes training rows from flat
  indices, so the (N, 4) coordinate array (60 GB for the full box series) is never
  built; 2D runs still use the coordinate array. Evaluation predicts 3D grids in frame
  blocks (`predict_entry`).
- [run.py](run.py): 3D data support only `nested_low_rank_hash_nf` with
  `held_out_split` none; resolution lists must have 3 (intensity) or 4 (motion) entries.

Validated:
- [tests/test_moby_3d.py](tests/test_moby_3d.py) (6 tests): CoordinateGrid rows equal
  coordinate_grid rows in 2D and 3D; a dense 4D grid gives every vertex its own row; the
  3D model has three motion components, zero motion at t0 and image = intensity at the
  displaced point, with gradients to the motion; the box loader's layout and bounds; a
  tiny 3D embedding run whose saved metrics equal those of a direct prediction; two
  rejections. Two new tests in [tests/test_moby_slice.py](tests/test_moby_slice.py) (box
  contents, sorted frame range, fov, rejections; lesion margins). 153 tests pass.
- 2D regression: six tiny runs (toy nested low-rank with and without the temporal
  penalty, toy nested hash, toy low-rank, dce_moby embedding and midpoints) give
  bitwise identical weights, loss.csv and metrics.json before (`af1b2d6`) and after the
  change, on the CPU.
- Not checked: old toy runs can no longer be re-rendered by `evaluation.render` from this
  checkout, which refuses any changed numerical source file by design; their saved
  source.zip still reproduces them.

**Real-data test window (2026-11-09): completed.** Slurm job 1132080 (`gg`,
`evaluate.sbatch`, code `9407737`, 2 min, 1.1 GB peak) extracted the 64^3 box for frames
1250-1400 (e01's window, 26.5-34.0 s, 151 frames): `~/Data/dce-moby/moby_box64_f1250_1400.h5`
(136 MB, sha256 `b958fa9f...f86b`, equal to the Vista copy in `$WORK/moby_box/`; job log
`box64_f1250_1400.1132080.log` next to it). Over all 200 phases the lesion keeps at least
(14, 13, 14) voxels to the low faces and (12, 14, 9) to the high faces (x, y, z).
Verified locally (scratch script): the box's plane 35 (source z = 100) equals
`moby_z100.h5` bitwise in all 151 frames: p0, times, phases and the four indicators.

Small test run (local CPU, 8 threads, code `9407737`): e01's settings extended to 3D,
R = 2, intensity hash 8-128 cells per axis (2^19), motion [2, 2, 2, 4] to [8, 8, 8, 16]
cells (2^15), time grid 3-48; 2,000 steps at batch 16,384 (0.83 samples per point; e01
used 21), 2.73 M parameters.
[results/dce_moby_box64_20261109_2k_test_window_r2_s0/](results/dce_moby_box64_20261109_2k_test_window_r2_s0/metrics.json)
- Training 323 s (0.16 s per step), 564 s with evaluation, 3.0 GB peak memory.
- Fixed-sample training MSE 9.8e-4 to 3.2e-5. All-frame RRMSE 16.10%, PSNR 44.71 dB,
  SSIM 0.9953; per-frame RRMSE median 14.8%, frame 0 (t0) 58.7%. The ROI is box rows
  y 0-56 (the rows above are air), all x and z.
- Slice figures (scratch, not saved): the xy plane at z = 100 and the xz plane through
  the lesion are reproduced; errors sit at moving edges and are largest at frame 0.
- This only shows that the 3D code runs end to end on real data. The run is far from
  converged and not comparable with e01 (8.64% after 21 samples per point).

Next steps, each to be agreed: extract the full-series box on Vista (about 15 GB); a
short `gh-dev` trial for GPU speed and memory; then fix the step budget, hash sizes and
the motion's spatial resolution (e01's 2-8 cells per axis are about four times finer in
mm on the 9.6 mm box than on the 37.2 mm slice) before the formal run.

**3D visualization (2026-11-09): trying PyVista.** Suggested by the user's advisor and
approved by the user: PyVista 0.49.2 (VTK 9.7.2) installed by pip into the local `nf-crt`
environment only; numpy, torch and matplotlib versions are unchanged and 153 tests pass.
Offscreen rendering works. Scratch renders of the small test (not saved; layout to be
agreed before a module is written): maximum-intensity volume renders of truth, NF and
|NF - truth| at four frames (plain opacity hid the interior behind the body surface), the
true lesion shell and core surfaces with an xy and a yz slice of truth and NF intensity,
and a GIF of the truth and NF renders over the window.

**Truth | NF volume GIF (2026-11-09): completed.** The user asked for one simple view
first: [evaluation/moby_box_gif.py](evaluation/moby_box_gif.py) renders truth (left) and
NF (right) as maximum-intensity volume renders, gray, one fixed display range (default
0..0.05 raw p0, as the 2D GIFs) and one camera, 90 ms per frame, with `--frames` ranges
as in `moby_branch_gifs`. The renderer keeps one scene and replaces the volume values
each frame; an explicit render before each screenshot is needed (without it, PyVista
returned the previous frame). [tests/test_moby_box_gif.py](tests/test_moby_box_gif.py)
(2 tests, skipped without PyVista): an updated scene renders exactly like a fresh one,
and a tiny run's GIF has one frame per selected window frame, with a rejection for slice
runs. 155 tests pass. For the small test run (all 151 frames, 4.2 min):
[visuals/window_volume.gif](results/dce_moby_box64_20261109_2k_test_window_r2_s0/visuals/window_volume.gif)
(7.4 MB) and its middle-frame still.

**Streamed evaluation for 3D runs (2026-11-09): completed, approved by the user.** The
in-process evaluation holds about 20 times the data size (2D formal run: 3.5 GB of data,
67.7 GB peak; the 3D test window: 151 MiB, 3.3 GiB), which for the 64^3 full series
(14 GiB) would be about 300 GB, above the 212 GB of a Vista node. Multiple GPUs would not
help: the metrics are CPU numpy code on the host.
[evaluation/metrics.py](evaluation/metrics.py) `evaluate_sequence_in_blocks` computes the
report of `evaluate_sequence` frame block by frame block (64 frames for 64^3 voxels, with
3-frame SSIM halos): sums of squared error and squared truth, per-frame scores, the
time-chunked whole-array SSIM, ROI and activity curve; the prediction is requested per
block and never held whole. [evaluation/evaluate.py](evaluation/evaluate.py) uses it for
3D data (`streamed_image_report`); predictions of 3D runs are returned only when
`output.predictions` is set. The settings, ROI and SSIM-settings code of
`evaluate_sequence` moved into shared helpers without changing its output. Validated:
- Two tests in [tests/test_metrics.py](tests/test_metrics.py): random 3D+t (block sizes 1,
  4, 23 and 50 frames) and 2D+t sequences with ROIs, and a sequence with an axis shorter
  than the window, give the same report as `evaluate_sequence` to 1e-12; each prediction
  request covers one block and its halos. 157 tests pass; the six-run 2D regression is
  bitwise unchanged.
- The small 3D test run re-evaluated this way reproduces its saved metrics.json (whole
  array) to 6.2e-15 relative; 272 s.
- Memory (tracemalloc, synthetic 64^3 sequences): 2.43 GiB beyond the data at 151 and at
  600 frames, so about 14 GiB + 2.4 GiB for the full series.

**Full-series box and 10k-step trial (2026-11-09): completed.** Approved by the user as a
short `gh-dev` job to measure speed and memory before the formal run, as for the 2D trial.
- Data: Slurm job 1132716 (`gg`, `evaluate.sbatch`, 53 min, 1.1 GB peak) extracted the
  64^3 box over all 14,401 frames to `$WORK/moby_box/moby_box64_full.h5` (11.9 GB, sha256
  `c2bb7db1...c887e`). Check job 1132807 (`gg`, 6 min): times strictly increasing (-36 to
  684 s), phases 0-199 cycling, frames 1250-1400 equal to the test-window file (p0, times,
  phases, indicators), p0 range 0-0.4674.
- Input [experiments/dce_moby_box64_full_series.json](experiments/dce_moby_box64_full_series.json)
  (commit `50d4d9c`, recorded in the run's `config.json`): the 2D full-series design in
  3D, R = 3, intensity hash 8-128 cells per axis (2^19), motion [2, 2, 2, 384] to
  [8, 8, 8, 1536] cells (2^17), time grid 3-288, 10,000 cosine steps at batch 65,536,
  seed 0; 3.85 M parameters. Job 1132808, `sbatch -p gh-dev -t 02:00:00`, after the check
  job; 1 h 03 min, exit code 0 (about 1 SU).
- Records: [dce_moby_box64_20261109_10k_trial_r3_s0](results/dce_moby_box64_20261109_10k_trial_r3_s0/)
  (`config.json`, `metrics.json`, `loss.csv`, `loss.png`, `run.log`, `monitor_samples.npz`,
  `source.zip`, the Slurm log and `gpu-1132808.csv`; copied with rsync). `model.pt`
  (15 MB) stays on Vista in the same folder.
- Time: loading the 11.9 GB file about 6 min (GPU idle); training 843 s, 84.3 ms per step
  (0.78 M samples/s, 1.5 times the 2D trial's 54.4 ms), GPU 98-99% busy; the 10k steps
  drew 655 M samples, 0.17 per point (3.78 B points). The streamed evaluation of all
  frames took 42 min (GPU 0-35%, the CPU metrics dominate).
- Memory: GPU 16,228 MiB (nvidia-smi, includes PyTorch's cache) of 97,871 MiB; host peak
  30.2 GB (`/usr/bin/time -v` maximum RSS) of the node's 212 GB, about twice the 15.1 GB
  of float32 data, so the streamed evaluation kept the host well inside the node.
- Fit (protocol A, all frames): RRMSE 11.78%, PSNR 49.43 dB, SSIM 0.99712; ROI 11.78%;
  activity-curve RRMSE 0.63%. The fixed-sample training MSE fell from 1.12e-3 (step 1) to
  1.06e-5 and was flattening as the cosine schedule reached zero.
- Per-frame RRMSE: median 11.29% (10th-90th percentile 5.01-15.46%, 99th 24.42%), flat over
  the series (median 11.1-12.3% in each interval from pre-injection to 684 s). It depends
  on the breathing phase: the median over frames of one phase (frame index mod 50) ranges
  from 4.20% (phase 25) to 16.81% (phase 32). The worst frames are the first ones: 81.6%
  at frame 0 (t = -36 s, the motion reference frame) and 63-80% for frames 0-4, against
  9.6% at frame 50. The same pattern as the 2D trial (frame 0: 55.4%).
- Not comparable with the 2D trial (10.61%): a different region (the box around the
  lesion, not the whole slice) and 0.17 instead of 0.74 samples per point.
- Projection, not measured: e01's sampling density (21 samples per point) would be about
  1.21 M steps, 28 h of training at this speed plus about 50 min of loading and evaluation,
  about 29 SU on `gh`, inside its 48 h limit; the 2D formal run's 288k steps would be
  6.7 h (5 samples per point).

Next steps, to be agreed with the user before the formal run: the step budget (samples per
point), the hash table sizes (at 2^19 the two finest intensity levels, 87^3 and 129^3
vertices, are hashed; at 2^17 so are the three finest motion levels, 0.22-0.79 M
vertices), and the motion's spatial resolution (2-8 cells per axis on the 9.6 mm box are
about four times finer in mm than on the 37.2 mm slice).

## 3D settings: held-out midpoints for the box window (2026-11-10)

Decided with the user: the 2D settings are not carried to 3D. The 3D settings are tuned
first on the 64^3 test window (frames 1250-1400, the window of the 2D tuning) and then
used on the full series, with the 2D tuning's selection criterion, the image RRMSE on the
held-out midpoints (A). The run list is still to be agreed.

Code (2D behavior unchanged): [run.py](run.py) accepts `"held_out_split": "midpoints"`
for 3D box data (the alternate split and the plateau schedule stay 2D only); training
and held-out pools come from `coordinate_rows` in [phantoms/data.py](phantoms/data.py),
which gives a `CoordinateGrid` for 3D grids, so the held-out monitor pool has its z rows.
The evaluation already streamed every split. [evaluation/moby_box_gif.py](evaluation/moby_box_gif.py)
now refuses held-out runs, whose training entry holds only the even frames.

Validated:
- [tests/test_moby_3d.py](tests/test_moby_3d.py): a tiny 3D midpoint run observes the
  even window frames and scores the odd ones (times and volumes equal the window's);
  the logged final held-out MSE is reproduced from the saved monitor indices and the
  final weights; `training_grid` and `unseen_time_midpoints` equal the metrics of a
  direct prediction. The alternate split is still rejected for 3D; the GIF test covers
  the new refusal. [tests/test_phantoms.py](tests/test_phantoms.py) now lists
  `dce_moby_box64_full_series.json`: commit `50d4d9c` had added it to `experiments/`
  without updating that test, which failed until now. 158 tests pass.
- 2D regression: the six tiny runs give bitwise identical weights, loss.csv and
  metrics.json to the `af1b2d6` baseline.
- Smoke run on the real window (local CPU, scratch, not kept): the test-window settings
  with midpoints and 300 steps; 76 training frames (26.5-34.0 s), 75 midpoint frames each
  halfway between two training frames, the held-out MSE logged at every interval;
  training 69 s, 462 s with evaluation, 3.0 GB peak.

**Round 1 of the 3D window tuning (2026-11-10): completed (results at the end).** Agreed
with the user: run in parallel as separate short jobs (Vista schedules by requested wall
time), as one grid submitted at once, then a second round of three runs (the round-1 best
with 2x steps, and seeds 1-2 of it). The motion's time axis is tuned too (user, same day):
in the window data the image changes fast during about 35 of the 50 frames of a breath
(relative change between consecutive frames 10-41%; quiet at breath frames 20-29 and
42-46), and the 3D trial's per-phase median RRMSE follows that change (correlation 0.83
over the 50 breath positions; 4.2% where quiet, up to 16.8%). In 2D a finer motion time
axis did not help the midpoints, but there through-plane motion had to go into the
intensity; in 3D the motion carries it. The correlation could also come from the trial's
small budget (0.17 samples per point), so it is tested rather than assumed.

Common settings: the test-window design in 3D (R = 2, intensity 8-128 cells per axis,
time grid 3-48), motion table 2^17 (every motion level dense; dense levels do not depend
on the table size), held-out midpoints, 12,800 cosine steps at batch 65,536 (42.1 samples
per training point, the budget of the best 2D tuning runs), seed 0, one `gh-dev` node and
45 min each. Inputs: [experiments/box64_window_tuning/](experiments/box64_window_tuning/)
(they replace the six inputs of commit `ba26d8f`, never submitted).

Submitted from code `d4f9f73` (Vista checkout fast-forwarded after restoring its
`results/summary.csv`, which the trial run had rewritten to the committed content; user
approved), run names `dce_moby_box64_tune_20261110_<input>_s0`, `-t 00:45:00`: job 1135550
(`table19_space2-8_time16`) on `gh-dev`, jobs 1135553-1135561 (the nine `table22` inputs,
in file-name order) on `gh`. `qlimits` shows `gh-dev` allows one running and three
submitted jobs per user (`gh`: 20 and 40, same nodes), so the other `gh-dev` submissions
were refused or cancelled while pending (1135551-1135552) and resubmitted on `gh`.

| Input | Intensity table | Motion cells per spatial axis | Motion time cells (per breath) | Parameters |
|---|---|---|---|---:|
| `table19_space2-8_time16` | 2^19 (two finest levels hashed) | 2-8 (4.8-1.2 mm) | 4-16 (1.3-5.3) | 2,727,185 |
| `table22_space2-8_time16` | 2^22 (all levels dense) | 2-8 | 4-16 | 6,240,417 |
| `table22_space1-4_time16` | 2^22 | 1-4 (9.6-2.4 mm) | 4-16 | 6,204,643 |
| `table22_space1-2_time16` | 2^22 | 1-2 (9.6-4.8 mm) | 4-16 | 6,198,983 |
| `table22_space2-8_time32` | 2^22 | 2-8 | 4-32 (1.3-10.7) | 6,275,297 |
| `table22_space1-4_time32` | 2^22 | 1-4 | 4-32 | 6,210,651 |
| `table22_space1-2_time32` | 2^22 | 1-2 | 4-32 | 6,200,279 |
| `table22_space2-8_time64` | 2^22 | 2-8 | 4-64 (1.3-21.3; finest cell 0.12 s) | 6,342,491 |
| `table22_space1-4_time64` | 2^22 | 1-4 | 4-64 | 6,222,209 |
| `table22_space1-2_time64` | 2^22 | 1-2 | 4-64 | 6,202,679 |

The first input is the 2D window design carried to 3D unchanged, the table-size
reference. Local dry runs (CPU, local copy of the window file) resolve each input to 76
training frames and the midpoint split. Selection: lowest held-out midpoint RRMSE; within
about 1 point, the simpler or smaller setting. Not tuned here: learning rates, batch, the
intensity resolution and time grid, and R (a 7.5 s window cannot set the full series'
rank). The chosen setting goes to the full series with the same motion time cells per
breath (4-16 on 3 breaths is 384-1536 on 288), R = 3 and the full-series time grid; the
formal step budget is to be agreed then.

Round-1 results (checked 2026-11-12, after the Vista maintenance of 2026-11-11): all ten
jobs completed on 2026-11-10 (20-24 min each; training 1,153-1,210 s, 90-95 ms per step;
GPU memory at most 1.9 GB in the per-minute samples). Records copied without `model.pt`
(kept on Vista) to `results/dce_moby_box64_tune_20261110_<input>_s0/`; `summary.csv`
regenerated (ten new rows). Sorted by the selection metric:

| Input | Training-grid RRMSE | Midpoint RRMSE | Midpoint PSNR (dB) | Midpoint SSIM |
|---|---:|---:|---:|---:|
| `table19_space2-8_time16` | 3.83% | **16.67%** | 44.40 | 0.99556 |
| `table22_space2-8_time16` | 3.20% | 16.74% | 44.36 | 0.99565 |
| `table22_space1-4_time16` | 3.16% | 16.80% | 44.32 | 0.99589 |
| `table22_space2-8_time32` | 2.65% | 17.41% | 44.02 | 0.99563 |
| `table22_space1-4_time32` | 2.91% | 17.54% | 43.95 | 0.99566 |
| `table22_space1-2_time16` | 3.14% | 17.63% | 43.91 | 0.99575 |
| `table22_space1-2_time32` | 3.03% | 18.00% | 43.73 | 0.99562 |
| `table22_space2-8_time64` | 1.94% | 18.43% | 43.52 | 0.99521 |
| `table22_space1-4_time64` | 2.47% | 18.49% | 43.49 | 0.99527 |
| `table22_space1-2_time64` | 2.61% | 19.23% | 43.15 | 0.99484 |

- By the agreed rule the selected setting is `table19_space2-8_time16`, which is both the
  lowest and the smallest (2.73 M parameters): the 2D window design carried to 3D
  unchanged. The top three differ by 0.13 points, a spread whose seed-to-seed size is not
  yet measured.
- The intensity table size does not matter here (2^19 vs 2^22: 16.67% vs 16.74%).
- In every spatial row the midpoint error rises with the motion time resolution (16 < 32
  < 64 cells), while the training-grid error falls: the finer time axes fit the observed
  frames better and interpolate worse. The best value is at the coarsest time axis
  tested, the edge of the grid; coarser axes were not run.
- Motion space 2-8 and 1-4 tie (16.74% vs 16.80% at time 16); 1-2 is worse (17.63%).
- The held-out monitor (fixed sample of 65,536 midpoint values) is flat after about
  2,000 steps: minimum at steps 2,000-6,500, final value 1-25% above it, while the fixed
  training MSE falls a further 8-13 times from step 2,000 to the end. The sample is noisy: it ranks
  `table22_space1-4_time16` first, the full midpoint grid ranks it third.
- Where the midpoint error sits (selected run, per-frame RRMSE averaged by breath
  position of the midpoint, window frame 2k+1 mod 50): 20.4% at 0-9, 14.9% at 10-19,
  3.5% at 20-29, 21.3% at 30-39, 11.4% at 40-49; worst frames 37 and 137 (30.9%,
  30.6%). It is concentrated in the fast phases of the breath, the quiet phase 20-29 is
  near the training-grid level (3.6% median).

Midpoint check (2026-11-12, local copy of the window file, scratch scripts, not kept):
- The midpoint truth is the window's real odd frames (`moby.make_pair`), not an
  interpolation.
- No-model baselines on the same split: the previous training frame gives 23.64%, the
  next 22.48%, the mean of the two neighbours 16.19%, against 16.67% for the selected
  run. The run beats the neighbour mean on 25 of 75 midpoints (per-frame correlation
  0.86); by breath position 0-9/10-19/20-29/30-39/40-49 the mean gives 17.5/14.6/2.3/23.8/
  10.0% and the run 20.4/14.9/3.5/21.3/11.4%. At this frame spacing the midpoint metric
  does not separate the model from a cross-fade.
- The phantom's motion is unevenly sampled in the fast phase: the tumor indicator's
  centroid moves 0.5-0.66 mm per breath, up to 0.18 mm per frame (more than one voxel),
  and the four breaths follow one trajectory with timing jitter (in some breaths a frame
  barely moves and the next makes a double step of 143-179 um). The two worst midpoints,
  window frames 37 and 137, sit at one end of their interval (171 um from the previous
  training frame and 35 um from the next; equal to the previous, then 143 um), where any
  time-smooth model predicts near the middle. The cause in the generator is not checked.
- With 9 midpoints whose organ state lies within 20% of one neighbour set aside (a
  coarse rule; it misses frame 37), the selected run gives 15.85% and the neighbour mean
  16.00%; the ten round-1 runs keep their order on the rest.

Decided by the user (2026-11-12): no further tuning and no round 2; the selected setting
goes straight to the full series.

## Formal 3D full-series run (2026-11-12)

Agreed with the user: [experiments/dce_moby_box64_full_series.json](experiments/dce_moby_box64_full_series.json)
(the selected window setting carried over by the agreed rule: R = 3, intensity 8-128
cells per axis at 2^19, motion 2-8 cells per spatial axis and 384-1536 in time, time grid
3-288, batch 65,536, rates 0.01/0.001, cosine schedule, seed 0, embedding protocol: all
14,401 frames observed and scored), changed from the 10k-step trial in three fields:
- 1,220,000 steps: e01's density, 21.2 samples per point, the rule of the 2D formal run.
  The window tuning's 42 samples per point would be about 2.42 M steps (57 h), beyond the
  48 h limit of `gh`, and run.py has no resume.
- Motion table 2^21: at 2^17 the three finest full-series motion levels (0.22, 0.43 and
  1.12 M vertices) were hashed; at 2^21 every motion level is dense, as on the window and
  in the 2D formal run. 6,615,461 parameters (trial 3,849,213).
- Checkpoints at steps 400,000 and 800,000 (weights, optimizer, scheduler), so a failed
  job still leaves weights to evaluate; they cannot be resumed from.

Expected time: 28.6 h of training at the trial's 84.3 ms per step (32 h at the window
runs' 95 ms) plus about 1 h of loading and evaluation; requested `-t 36:00:00` on `gh`,
one node. Validated locally: the model builds from the input with every motion level
dense and 6,615,461 parameters; the input differs from the trial's only in the three
fields above; 158 tests pass.

Submitted 2026-11-12 from code `554a881` (Vista's `results/summary.csv`, rewritten by the
round-1 jobs, restored to the committed content with the user's OK, then fast-forwarded):
job 1139396, `sbatch -p gh -t 36:00:00 motion_static/experiments/vista/train.sbatch
motion_static/experiments/dce_moby_box64_full_series.json dce_moby_box64_full_20261112_1220k_r3_s0`,
pending (Resources) at submission. Do not pull on Vista until the job has started.

Cancelled 2026-11-13 10:23 by the user's decision, never started (no output): after
22.5 h in the queue, `gh` had all 537 nodes allocated and 447 jobs pending on priority;
job 1139396 ranked 205th, with no start estimate (fairshare factor 56). A 36 h request
is hard to backfill. Decided by the user: run the formal full series with multi-node data
parallelism instead (shorter jobs); the implementation scope is to be agreed. The input
`dce_moby_box64_full_series.json` stays as agreed.

Parallel design, decided by the user (2026-11-13): the data-parallel code supports frame
sharding from the start (each node holds a contiguous block of frames; gradients are
averaged with weights M_p / M, so the step gradient stays unbiased; evaluation in
per-node partial sums), so it can later serve the whole volume (about 709 GB of float32
over 14,401 frames). Not implemented yet: the user will say when to start.

## Streamed source data and data parallelism (2026-11-16): implemented, tested locally

Decided by the user (2026-11-16), after the advisor's remark that h5 can be read in
chunks: implement chunked reading and parallel training together; ignore read speed
for now (no speed tests, no prefetch); read the source phase files directly, with one
reader for the box and the whole volume, instead of exporting a new file; random frame
groups per round when a shard does not fit; keep the monitor's fixed-sample rule; add
resume later.

Read-layout facts measured on this machine (scratch scripts, not kept; warm page cache,
so CPU cost only, not Lustre): reading one whole 248 x 248 x 200 frame from the source
layout (x, y, z, frame), chunks (62, 62, 50, 1), lzf, takes 36 ms with a selection that
keeps the frame axis, and about 310 ms with one that drops it (h5py then copies element
by element); a frame-first layout gives 32 ms, uncompressed 4 ms. So the source files
need no conversion. A first comparison that reported frame-first as 7-70 times faster
was this selection artifact and was corrected the same day. Frame 1400 of the series
(phase 0, frame 7), read from `p0_00000.h5` with the box region, equals the box test
window file bit for bit (8 of the frame's 64 chunks are read).

Code:
- [phantoms/moby_source.py](phantoms/moby_source.py): `SourceFrames` orders all phase
  files' frames by time (moby_slice.frame_order), reads one frame of a region (box or
  whole volume), returns (y, x, z) / scale in the training layout, C-contiguous;
  `resolve_settings` gives the same run settings as an extracted file of the region.
  Config: `data.source_root`, optional `data.box_start` and `data.box_shape`.
- [streaming.py](streaming.py): frame shards (contiguous, sizes differ by one at most,
  weights w_p = |S_p| / F), frame groups per round (`frame_groups.frames_per_group`,
  `steps_per_group`; `steps` a whole number of rounds), `StreamedSampler` (buffer
  (voxels, group frames), frame fastest, so one process with one group reproduces the
  in-memory draws), the pre-training scan (whole-series maximum, positive voxels for the
  ROI, monitor sample values) and `StreamedTruth` for evaluation. The sampling math is
  in the module docstring: unbiased per step without groups (stratified), unbiased over
  a round with groups.
- [distributed.py](distributed.py) and `run.py --distributed` (requires `--out`): one
  process per GPU; weighted gradients summed by all-reduce; parameters broadcast from
  process 0 and checked for agreement at every log step; process 0 writes every file.
  Process 0 draws batches from the default torch generator (as one process); process
  p > 0 from a generator seeded with SeedSequence([seed, p]).
- `run.execute_streamed`: one pass over each shard before training (scale, ROI, monitor
  values, sha256 of the source files split over processes), streamed training, model.pt,
  then each process scores its frames (metrics.sequence_block_partials) and process 0
  combines them (sequence_report_from_partials); `evaluate_sequence_in_blocks` is now these
  two steps over one range, with unchanged results.
- [experiments/vista/train_multinode.sbatch](experiments/vista/train_multinode.sbatch):
  `srun` with one process per node, MASTER_ADDR from the node list.
- Unchanged: runs with `data.file` (extracted files) and every other phantom use the
  original path; streamed data support the embedding protocol (`held_out_split` none)
  only, without `output.predictions` or the plateau schedule.

Normalization note: `global_maximum` for source data is the maximum over every source
frame of the region (the whole series, as moby.py states), also for a shorter window.
For the full series this equals the extracted full-series box file's scale; a window
file extracted alone (e.g. frames 1250-1400) has its own maximum, so a source-data run
of that window is scaled differently from the window-file runs.

Validated (2026-11-16, this machine): 171 tests pass (158 earlier + 13 in
[tests/test_streamed_training.py](tests/test_streamed_training.py)): the source box
equals `extract_box`'s file frame by frame with the same times, fov and run settings;
one streamed process reproduces the in-memory run of the extracted box bit for bit
(`loss.csv` apart from elapsed time, weights, `metrics.json` apart from training time);
two gloo processes with frame groups complete, and their combined scores equal the
one-process scores of the saved model (relative 1e-10, per-frame values exact); the
summed weighted gradients equal the single-process gradient of sum_p w_p loss_p; a
perturbed process is detected; partial evaluation sums over three frame ranges equal the
one-pass report (relative 1e-12). Real-data smoke run on this machine (scratch, not kept):
the 64^3 box from the two local phase files (145 frames, window of 101), 2 CPU steps,
completed in 3 min (scale 0.4588 over those 145 frames).

2-node Vista check (approved by the user 2026-11-16): input
[experiments/dce_moby_box64_source_check.json](experiments/dce_moby_box64_source_check.json)
(the formal full-series model, 6,615,461 parameters, on the 64^3 box read from the source
files, test window 1250-1400, 2,000 steps, frame groups of 40 frames for 250 steps, no
checkpoints). Submitted from code `f39dffe` (Vista fast-forwarded from `554a881`, clean
tree): job 1147351, `sbatch -p gh-dev -N 2 -t 00:45:00 motion_static/experiments/vista/train_multinode.sbatch
motion_static/experiments/dce_moby_box64_source_check.json dce_moby_box64_source_check_20261116_2node`,
pending (Priority) at submission. Pass criteria: the run completes (NCCL and the 20
parameter checks), `intensity_scale_value` equals the full box file's 0.4674420654773712
and `source_sha256` lists 200 files; the step time on 2 nodes is recorded.

Job 1147351 failed after 18 min 45 s (nodes c642-[042,072]), before training:
`ValueError: Tensors must be contiguous` in `Context.any` (the positive-voxel mask was a
transposed numpy view; NCCL needs contiguous tensors, gloo had accepted it in the local
tests). The process group itself worked across the two nodes (the start barrier and the
maximum's all-reduce passed). The 18 minutes went to hashing the 200 source files and the
scan: about 164 GB read per process (`/usr/bin/time` file-system inputs), about 150 MB/s.
Fixed: contiguous arrays in every reduction, contiguous scan frames, and only parameters
are broadcast (buffers follow from the configuration); a new test applies NCCL's
contiguity check to every reduction. The test that lists `experiments/` now includes the
check input (it failed after `f39dffe`, which added the input without rerunning the
suite). 172 tests pass.

Resubmitted 2026-11-16 with the user's OK (Vista's `results/summary.csv`, which the
failed run had extended by one row, restored to the committed content first; Vista
fast-forwarded to `c5912a6`): job 1147432, same command with the name
`dce_moby_box64_source_check_20261116_2node_try2`, pending (Priority) at submission.
The failed run's folder `dce_moby_box64_source_check_20261116_2node` stays on Vista.

Result: job 1147432 completed (2026-11-16 17:49-18:08, 19 min 44 s, nodes c642-[002,011],
both processes exit 0, peak host memory 5.1 GB each), code `c5912a6`. Records:
[results/dce_moby_box64_source_check_20261116_2node_try2/](results/dce_moby_box64_source_check_20261116_2node_try2/)
(`config.json`, `metrics.json`, `loss.csv`, `loss.png`, `run.log`, `monitor_samples.npz`,
`source.zip`, the Slurm log and the GPU record, copied with rsync; `model.pt` stays on
Vista). Every pass criterion holds:
- the run completed: NCCL worked across the two nodes and all 21 parameter checks (steps
  1, 100, ..., 2000) passed;
- `intensity_scale_value` is 0.4674420654773712, the full-series box file's value;
- `source_sha256` lists the 200 source files.
Step time on 2 nodes (32,768 points per process): median 51.1 ms over the 100-step
intervals (47.9-55.6 ms), except 92.0 ms for steps 200-300, which include the first switch
to a frame group not read before (read cold from Lustre). Not a clean speed comparison:
single-node runs of similar models took 84.3 ms (10k trial, motion table 2^17) and 90-95 ms
(window runs); this model (motion 2^21) was not timed on one node. Training took 120 s;
about 17 of the 19.7 minutes went to hashing the source files and the pre-training scan
(GPU idle in 18 of the 20 per-minute samples). The scores (all-frame RRMSE 8.22%, SSIM
0.99860, PSNR 50.86 dB on the 151-frame window after 2,000 steps) are a by-product of the
check, not a result; they are not comparable with the window-file runs (whole-series
scale, embedding protocol). Vista's `results/summary.csv` holds this run's row again,
like the committed one now; check it before the next pull there.

Support mask for the whole volume, decided by the user (2026-11-16), implemented the same
day as `"support_mask": true` (default false; plan approved by the user): the mask is the
voxels with p0 > 0 in any frame of the window (the whole series for a full-series run) (the indicator files hold
only four tissues and `phantom_anatomy_0.h5` only phase 0, so neither is used); training
samples only inside the mask; the model is unchanged; evaluation sets the prediction to 0
outside the mask and then computes every metric as now (whole volume, ROI, per frame,
activity curve), so RRMSE equals the in-mask RRMSE and SSIM keeps its definition. Measured
on this machine: 39.5% of the whole volume is positive in some frame of the two local
phases (145 frames; the union over all 200 phases is not known yet), 76.8% of the 64^3 box
over the test window; 56 of the 64 source chunks per frame contain positive voxels, so
reading barely shrinks. Default off: existing runs are unchanged.
Code: `phantoms/data.VoxelSubsetGrid` (the coordinate rows of the mask voxels, in
CoordinateGrid's order); `StreamedSampler(voxels=...)` keeps only mask voxels in the loaded
values; a second pass reads the monitor's fixed samples, drawn with the usual rule from the
mask voxels' points; `streamed_embedding_partials(voxels=...)` queries the model only on
mask voxels and fills 0 elsewhere; the run saves `support_mask.npz` and
`support_mask_details` in `config.json`. Validated (177 tests pass): a mask holding every
voxel reproduces the unmasked run bit for bit (`loss.csv`, weights, `metrics.json`); on data
with a background slab the run finds the expected mask, its monitor samples lie in the
masked pool, and its scores equal the unmasked evaluation of the prediction set to 0
outside the mask (relative 1e-6); two masked gloo processes with frame groups complete with
the same mask.

Open: resume; reading speed on Lustre (set aside by the user); post-hoc
tools that call `prepare_data` load a source-data window into memory (fine for the box,
not for the whole volume).

## Formal 3D full-series run on 32 nodes (2026-11-17)

Decided by the user (2026-11-17): run the formal full series with multi-node data
parallelism, minimizing the wall time: 32 nodes and a 5 h limit, no timing test first
(4- and 8-node timing jobs 1148078 and 1148079 were submitted and cancelled before they
started, at the user's request). The input
[experiments/dce_moby_box64_full_series.json](experiments/dce_moby_box64_full_series.json)
keeps every agreed setting (1,220,000 steps, batch 65,536, motion table 2^21, 6,615,461
parameters, checkpoints at 400,000 and 800,000) and now reads the same box and frames from
the source files (`data.source_root`, commit `b22dbdd`); no frame groups (each process
holds its 450-451 frames), no support mask; 2,048 points per process and step.

Estimate (not measured): T(P) = T0 + cB / P with cB of about 85 ms from the 2-node check
(51.1 ms per step) and an assumed fixed cost T0 of 5-10 ms gives 8-13 ms per step on 32
nodes, 2.6-4.3 h of training and about 2.7-4.4 h in all (about 110 SU). The 5 h limit
leaves little margin, and the checkpoints cannot be resumed from.

Submitted 2026-11-17 00:12:12 (Vista time) from code `b22dbdd` (Vista's
`results/summary.csv` restored first, as agreed; the pull also wrote the committed copies
of the 2-node check's records over identical files): job 1148080, `sbatch -p gh -N 32 -t
05:00:00 motion_static/experiments/vista/train_multinode.sbatch
motion_static/experiments/dce_moby_box64_full_series.json
dce_moby_box64_full_20261117_1220k_r3_s0_32node`, pending (Priority) at submission; gh had
568 nodes allocated and 475 jobs pending a few minutes earlier.

Queue waits, as the user asked to record (Slurm submit to start):
| Job | Nodes, limit, queue | Submitted | Started | Wait |
|---|---|---|---|---|
| 1139396 (formal, cancelled) | 1, 36 h, gh | 2026-11-12 | never | over 22.5 h, cancelled |
| 1147351 (check, failed) | 2, 45 min, gh-dev | 11-16 14:19:07 | 11-16 14:28:42 | 9 min 35 s |
| 1147432 (check) | 2, 45 min, gh-dev | 11-16 15:31:08 | 11-16 17:49:04 | 2 h 18 min |
| 1148080 (formal, cancelled) | 32, 5 h, gh | 11-17 00:12:12 | 11-17 21:57:05 | 21 h 45 min |
| 1149828 (formal chain, segment 1) | 32, 2 h, gh | 11-17 15:25:37 | 11-18 11:36:46 | 20 h 11 min |
| 1149832 (segment 2) | 32, 2 h, gh, afterok on 1149828 | 11-17 15:26:00, eligible 11-18 13:17:38 | 11-19 08:27:46 | 19 h 10 min after eligible |
| 1149833 (segment 3, cancelled) | 32, 2 h, gh, afterok on 1149832 | 11-17 15:26:01, eligible 11-19 10:08:54 | never | cancelled 11-20 09:50:55 after 23 h 42 min eligible |
| 1149834 (segment 4, cancelled) | 32, 2 h, gh, afterok on 1149833 | 11-17 15:26:01 | never | cancelled 11-20 09:50:55 |
| 1150575 (segment 5, cancelled) | 32, 2 h, gh, afterok on 1149834 | 11-17 22:20:10 | never | cancelled 11-20 09:50:55 |
| 1152425 (formal, one long continuation, replaced) | 32, 7 h, gh | 11-18 15:08:38 | never | cancelled after 2 min |
| 1152427 (formal, one long continuation) | 32, 10 h, gh | 11-18 15:10:41 | 11-20 01:05:00 | 33 h 54 min |
| 1246669 (new data's box run, 2026-12) | 32, 10 h, gh | 12-17 23:28:28 | 12-18 13:39:17 | 14 h 11 min |
| 1262116_[0-7] (its truth scores, array of 8) | 1 each, 1 h, gh | 12-22 22:38:15 | 12-23 04:47:35 to 05:03:26 | 6 h 9 min to 6 h 25 min |
| 1281731_[0-7] (its aligned scores, motion step, array of 8) | 1 each, 1 h, gh | 12-27 22:03:02 | 12-27 22:04:57 to 22:12:10 | 2 min to 9 min |
| 1281732_[0-7] (aligned step, afterok on 1281731) | 1 each, 1 h, gh | 12-27 22:03:08 | 12-27 22:16:15 to 22:21:22 | 2.5 to 7.6 min after the motion step ended |
| 1281982 (best rank of p_ref, `evaluate.sbatch`) | 1, 2 h, gh-dev | 12-27 22:56:57 | 12-27 23:00:29 | 3 min 32 s |

The same run as a chain of short jobs, submitted alongside 1148080 at the user's request
(2026-11-17) to compare how fast each finishes: `submit_chain.sh 4 32 02:00:00 100`, same
input, out `dce_moby_box64_full_20261117_1220k_r3_s0_32node_chain`, from code `9e06f0d`
in a second Vista checkout (`$WORK/nf_crt_dynamic_imaging_chain`, a detached git
worktree) so that 1148080 still starts from `b22dbdd` in the first. Three segments of 100
minutes cover the upper estimate (about 4.4 h) with little margin, so a fourth was queued;
it exits at once if the run is already complete. A fifth was added after the measured step
time below (four segments give about 1.1 million steps). At submission 1148080 had priority 1879
and 1149828 1562 (the difference is 1148080's 15 h of age); segments 2-4 accrue no age
until the one before ends. Measured from submission: when each run is complete.

Measured on 32 nodes (1148080, `loss.csv` elapsed time, steps 13,500-43,500): 20.9 ms per
step, steady, not the estimated 8-13 ms; startup (hashing and scan) about 2 min. 1,220,000
steps therefore need about 7.1 h of training: 1148080 will reach its 5 h limit near step
850,000, after the 400,000 and 800,000 checkpoints, without the final model or scores, and
those checkpoints cannot be continued (no sampler state; other code). With the 2-node
check's 51.1 ms the model T0 + cB / P gives T0 of about 18 ms and cB of about 66 ms
(two points, different windows and frame groups, so an estimate): the fixed per-step cost,
not the per-process batch, now sets the speed. The gradients are summed with one NCCL
all-reduce per parameter tensor (`Context.all_reduce_gradients`); how much of T0 that is
has not been measured.

1148080 cancelled at the user's request (it could not finish) at 2026-11-17 22:22:42,
after 25 min 37 s, last logged step 66,000 (1,391 s of training). Its records (no model,
no scores; `config.json` still says running, since the job was killed) are in
[results/dce_moby_box64_full_20261117_1220k_r3_s0_32node](results/dce_moby_box64_full_20261117_1220k_r3_s0_32node),
with the Slurm and GPU logs. The formal run continues as the chain only.

Segment 1 (1149828) ran 1 h 40 min 52 s and paused as planned after step 273,000 (status
paused, `checkpoints/resume.pt` of 80 MB, `scan.npz` saved, exit code 0, so segment 2
became eligible at 13:17:38). 5,899 s of training: 21.6 ms per step on average (21.2-22.5
ms over 100,000-step stretches). The remaining 947,000 steps need about 5.7 h, so segments
2-5 (about 270,000 steps each) suffice. The priority of the dependent segments did not
rise while they waited (1545 at submission, 1518 at 11-18 15:02): each segment starts
ageing only when the one before ends.

Priority parts of segment 2 at 11-18 15:06 (`sprio`): partition 1500, age 37 after 1.8 h
eligible (about 21 per hour), fairshare 16, job size 3; the requested time is not a
part. 1148080 started near priority 2017 and segment 1 near 1940, both after about 20 h
of age (two cases, so not a rule). If every segment waits that long, segments 2-5 would
add about 80 h of queue. So, at the user's request (2026-11-18), the chain stays queued
and one long job continues a copy of the paused run beside it: the chain folder after
segment 1 copied with `cp -a` to `dce_moby_box64_full_20261117_1220k_r3_s0_32node_long`
(`resume.pt` compared equal), job 1152425 from the chain checkout (`9e06f0d`), `sbatch -p
gh -N 32 -t 07:00:00 train_multinode.sbatch dce_moby_box64_full_series.json
..._32node_long --continue --segment-minutes 390` (remaining 947,000 steps at 21.6 ms
are about 5.7 h; the 390-minute limit pauses it, instead of Slurm killing it, if it is
slower). Checked locally first (ad-hoc, not a kept test): a paused run copied with its
modification times continues in the copy to the same loss, weights and metrics as the
run without breaks, bit for bit; no setting records the folder name.
The user then asked for 10 h, for margin: `scontrol update` did raise 1152425's limit, but
its `--segment-minutes 390` could not change, so it was replaced by job 1152427 (same
command with `-t 10:00:00 --segment-minutes 570`) and cancelled before it started.

Segment 2 (1149832) is the first continuation on Vista: it started 2026-11-19 08:27:46
and, by 09:57, had continued from step 273,000 to 520,000 (`run.log` marks it
continuing; `loss.csv` goes on at 273,500 with no repeated step and the same level of
loss; 21.1 ms per step, the first 500 steps after the restart 14.4 s). The bit-for-bit
check against a run without breaks exists only locally (no uninterrupted 32-node run got
past step 66,000). Segment 2 paused as planned after step 552,500 (1 h 41 min, ended
10:08:54, exit 0); segment 3 then became eligible.

**The formal box run is complete (2026-11-20), from the long job 1152427.** It continued
the copy from step 273,000 to 1,220,000 in one segment (5 h 43 min 52 s, exit 0, status
complete): 947,000 steps at 21.5 ms per step (20,342 s), startup and scoring about 3.7 min
together. Its `loss.csv` equals the chain's at every logged step up to 552,500, in every
column but the elapsed time: two continuations of the same paused state, in different jobs
on different nodes, agree bit for bit as far as logged. The loss curve is smooth through the restart.
Records (no `model.pt`, checkpoints or `scan.npz`; those stay on Vista):
[results/dce_moby_box64_full_20261117_1220k_r3_s0_32node_long/](results/dce_moby_box64_full_20261117_1220k_r3_s0_32node_long/metrics.json).
Scores, protocol A (all 14,401 frames fitted and scored, ROI box rows 0-57):
- Image: RRMSE 2.47%, PSNR 62.99 dB, SSIM 0.99974; the 10k-step trial on the same box and
  frames gave 11.78%. The ROI-mean curve (`activity_curve` in `metrics.json`, the mean
  over the rectangular ROI, not the lesion activity curve of METRICS.md Section 3.6, which
  exists for slice files only): RRMSE 0.45%.
- Per frame: median RRMSE 2.11% (best 1.18%). The first frames fit worst, as in the 2D
  formal run (frame 0 54%): frame 0 (t = -36 s) 80.4% with SSIM 0.862, then 73.5%, 47.9%,
  ... down to about 5% by frame 19. 164 frames are above 5%: 19 of frames 0-19 and isolated
  frames later in the series. The largest absolute error, 0.535, is in frame 0.

Visuals (2026-11-20, asked by the user), made on this machine from code `8ab1744`:
- [visuals/series_scores.png](results/dce_moby_box64_full_20261117_1220k_r3_s0_32node_long/visuals/series_scores.png):
  per-frame RRMSE and 1 - SSIM (log scales), the ROI-mean curve of truth and NF and its
  error over the 720 s, from `metrics.json` alone ([evaluation/series_score_plots.py](evaluation/series_score_plots.py)).
  Apart from the first frames, both scores spike briefly over and over through the series.
- [visuals/one_per_breath_volume.gif](results/dce_moby_box64_full_20261117_1220k_r3_s0_32node_long/visuals/one_per_breath_volume.gif)
  and its still: truth | NF maximum-intensity renders of frames 0:14401:50 (289 frames,
  one every 50 frames; the breathing repeats only approximately every 50 frames), display
  0-0.05 raw p0, 13 min 21 s on the CPU (8 threads). The truth is read frame by frame from
  the extracted full-series box `moby_box64_full.h5`, copied from Vista to `~/Data/dce-moby/`
  (sha256 `c2bb7db1...`, as recorded by the 10k trial): `moby_box_gif` now takes
  `--data-file` for runs on source files and checks the box, extent, series length and
  window times (test: the same stills as the run on the extracted file, up to one gray
  level). `model.pt` was copied to the run folder, local only.
- Seen in the GIF: in frame 0 (t = -36 s) the NF is wrong (the bright organ region nearly
  missing, the vessels displaced); from frame 50 on NF and truth look alike, the enhancing
  lesion at the end included.

The chain's remaining segments 3-5 (1149833, 1149834, 1150575, 32 nodes and 2 h each)
would only reach the same result: cancelled at the user's request on 2026-11-20 at
09:50:55, before any started. The chain's folder stays on Vista, paused at step 552,500.

## Resume over segments (2026-11-17): implemented, tested locally

Asked by the user (2026-11-17), since a shorter requested wall time queues faster on
Vista: split a run into short jobs that continue one another. Plan approved by the user,
with later segments reusing the first segment's scan instead of hashing the source files
again. Streamed source-data runs only; runs from extracted files are unchanged.
- `run.py --continue --out OUT` starts the run in OUT or continues it when it is paused;
  `--segment-minutes M` (from the process start) or `--segment-steps N` pauses it at the
  first log step after the limit (process 0 decides, every process stops at the same
  step). The final step always finishes the run, which is then scored.
- `checkpoints/resume.pt` (run_records.save_resume_checkpoint, replaced atomically): weights,
  Adam state, cosine schedule, step, training seconds, process 0's default torch generator
  and every process's sampler state (its batch generator, its group partition generator,
  the remaining groups of the round and the loaded group, `StreamedSampler.state`).
- The first segment saves `scan.npz` (positive voxels, monitor indices and raw values) and
  the source files' sizes and modification times (`data.source_files`); a continued
  segment reuses them. `loss.csv` and `run.log` are appended; `config.json` lists the
  segments (job, processes, first and last step, times, why it stopped).
- Refused (the run stays paused): other settings or process count (every setting resolved
  from this invocation must equal the saved one), other code (source hashes), changed
  source files; a failed run is refused, a complete one left alone.
- [experiments/vista/submit_chain.sh](experiments/vista/submit_chain.sh) submits K jobs
  with afterok dependencies, each `--continue --segment-minutes M`.

Validated (181 tests pass): for one process, two gloo processes with frame groups (pauses
in the middle of a round) and a masked run, three segments (a passed time limit pausing
after step 1, then 2 steps, then the rest) give the same `loss.csv` (apart from elapsed
time), weights and `metrics.json` (apart from training time) as the run without breaks,
bit for bit; the refusals above. Not run on Vista yet. The formal job 1148080 was
submitted before this change and runs without segments.

First use on Vista (2026-11-17, the formal chain above): `submit_chain.sh` read the job
id wrongly, since Vista's submit filter prints a banner on stdout before `--parsable`'s
id, so only segment 1 was submitted and segment 2 was refused (bad dependency). Segments
2-4 were then submitted by hand with the same command; the script now keeps the last line
of sbatch's output and stops if it is not a job id (tested with a stand-in sbatch that
prints a banner, and one that fails). The chain checkout keeps `9e06f0d` until the chain
ends, because each segment checks the code.


## Whole-volume full-series run (2026-11-19): input agreed, local checks; complete (2026-11-24)

Asked for by the user (2026-11-19): the whole 248 x 248 x 200 volume over all 14,401 frames,
from the source files, with no support mask (the user's choice after the cost and metric
notes below). Settings agreed with the user in
[experiments/dce_moby_whole_full_series.json](experiments/dce_moby_whole_full_series.json)
(everything else as the box's formal input):
- Resolution kept per mm: the encodings count cells per axis of the data's bounds (37.2 x
  37.2 x 30 mm, the box 9.6 mm), so the box's cells are scaled by 3.875 in x and y and 3.125
  in z: intensity 31-496 (z 25-400), motion space 8-31 (z 6-25), time unchanged.
- Hash tables 2^22 for intensity and motion (user's choice among unchanged 2^19 / 2^21, 2^22,
  and 2^25 / 2^26, which keeps the box's collision level but needs 1.1 GB of gradient sums per
  step): 72,746,801 parameters (intensity 33,292,608, motion 39,454,193).
- Sampling kept at the box's 21 samples per voxel and frame (1.77e11 points): 224,000 steps
  of 16,777,216 points = 64 processes x 262,144; the same learning rates and cosine schedule
  (user's choice over scaling them with the batch); checkpoints at the box's fractions,
  steps 73,500 and 147,000.
- Estimates (not measured): T = 18 ms + about 1.0-1.2 us per point per process (the three
  Vista step times: 2,048 points 20.9 ms, 32,768 51.1 ms, 65,536 84-95 ms) plus about
  10-20 ms of gradient sums for 291 MB, so 0.29-0.35 s per step and 18-22 h of training;
  evaluation 1-3 h (each 12.3 M-voxel frame is one SSIM block, so each frame is predicted
  with its 3 + 3 halo frames, 7 times in all). The user chose 64 nodes and 24 h, pausing at
  21 h if training is not done.
- Cost and metric notes given before the choice: without the mask about 60% of the samples
  fall on voxels that are zero in every frame (39.5% positive in the two local phases), so
  training costs about 2.5 times the masked run; whole-volume PSNR and SSIM are dominated by
  that background and are not comparable with the box's; the ROI (bounding box of positive
  voxels) is about the body's bounding box.

Checked locally (ad-hoc, not kept): the input resolves with the two local phases (bounds
37.2 x 37.2 x 30 mm); the model builds with the count above; two 262,144-point steps on the
CPU peak at 2.7 GiB of host memory. 214 tests pass (the experiments listing includes the new
input).

Submitted 2026-11-19 10:42:48 from code `6b8ecbb` in a third Vista checkout
(`$WORK/nf_crt_dynamic_imaging_whole`, a detached worktree; the box chain keeps its own):
job 1154656, `sbatch -p gh -N 64 -t 24:00:00 train_multinode.sbatch
dce_moby_whole_full_series.json dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node
--continue --segment-minutes 1260`, pending (Priority 1516). Vista allows 96 nodes per
user, so it cannot run while two 32-node box jobs run.

**First segment (2026-11-20/21): paused as planned at step 199,500 of 224,000 (89%).** Job
1154656 started 2026-11-20 22:24:15 (35 h 41 min after submission), ran 21 h 1 min and
exited 0 with status paused (`checkpoints/resume.pt` of 873 MB; the checkpoints at 73,500
and 147,000 saved, 873 MB each). Measured, against the estimates above:
- 0.378 s per step, steady (0.371-0.378 s over the stretches 1-5,000, 5,000-50,000 and
  50,000-199,500), not 0.29-0.35 s; 1,260 minutes therefore covered 199,500 steps.
- Startup about 3.5 min (the scan of every source frame on 64 nodes), first step at 33 s
  into training.
- Process 0's GPU: 31.4 GB of 96 GB in use, 100% utilization; peak host memory 4.8 GB
  (`/usr/bin/time`, per process).
- The fixed-sample training MSE fell to 1.6e-7 at step 199,500 (most samples lie on zero
  background, so not comparable with the box's 5.1e-7); the loss curve is smooth.
The remaining 24,500 steps need about 2.6 h, plus scoring (estimated 1-3 h, not measured).
Records stay on Vista until the run is complete. A continuation needs 64 nodes again (the
process count must equal the saved one) and the same code (`6b8ecbb` in the whole-volume
checkout).

Continuation submitted at the user's request (8 h chosen over 6 h, for scoring margin)
2026-11-23 15:17:58 from the same checkout (`6b8ecbb`, not pulled, run status paused): job
1164904, `sbatch -p gh -N 64 -t 08:00:00 train_multinode.sbatch
dce_moby_whole_full_series.json dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node
--continue --segment-minutes 300`, pending (Priority 1506) at submission.

**The whole-volume run is complete (2026-11-24); Slurm records its second job as FAILED,
after the results were saved.** Job 1164904 started 2026-11-24 04:32:51 (13 h 15 min after
submission) and ended 09:43:35 (5 h 10 min of the 8 h). Measured, against the estimates:
- Training continued from step 199,501 at 04:33:59 and reached 224,000 at 07:10:18:
  0.375 s per step (0.371 s over 199,500-200,000, the first 500 steps after the restart), as
  in the first segment. Training time over both jobs 84,602 s (23.5 h). The fixed-sample
  training MSE ended at 1.46e-7; the loss curve is smooth through the restart.
- Scoring (each process its 225 or 226 frames, every frame predicted with its 3 + 3 halo
  frames) took 2 h 15 min to 2 h 32 min per process (07:10 to 09:25-09:42), within the 1-3 h
  estimate. Process 0's GPU was 36-37% busy while scoring, with a stretch at 0% from about
  08:05 to 08:50 (cause not identified). Peak host memory 15.4-15.7 GB per process
  (`/usr/bin/time`, the 47 processes that reported), against 4.8 GB in the first job.
- The failure: the final `all_gather` of the 64 partial sums waits for the slowest
  process. 21 of the 64 processes had waited over PyTorch's default NCCL timeout of 600 s
  (606-1,042 s; the first finished at 09:25:07). Their watchdogs reported the timeout at
  09:42:29-30 and aborted them (SIGABRT, exit 134); srun then terminated the rest. By then
  the gather had completed: process 0 combined all 64 partials and wrote `metrics.json` and
  `config.json` (status complete) at 09:42:30 and printed "Saved results". The saved report
  lists the 64 frame ranges covering frames 0-14,401, and all 14,401 per-frame scores are
  finite. Not changed: the timeout (`init_process_group` takes a `timeout`); the box's
  32-node scoring took minutes and never came near it.
Scores, protocol A (all 14,401 frames fitted and scored, the whole volume, no mask):
- Image: RRMSE 4.67%, PSNR 68.21 dB, SSIM 0.99986, largest absolute error 0.518. ROI
  (rows, columns, slices 22-219 x 27-206 x 0-200 as saved, the bounding box of positive
  voxels): RRMSE
  4.67%, PSNR 65.80 dB, SSIM 0.99976. ROI-mean curve (`activity_curve`, not the lesion
  activity curve): RRMSE 0.50% (box 0.45%).
- Per frame: median RRMSE 4.23% (box 2.11%), best 2.57%. Frame 0 (t = -36 s) fits worst
  again, 67.6% (box 80.4%), then 63.5%, 54.7%, ... 13.1% at frame 11. 215 frames are above
  10%: 14 of frames 0-49 and 201 isolated later frames, which recur about once per breath;
  in both runs the worst 0.5% of frames after frame 50 lie mostly at the same few positions
  of the about 50-frame breath (positions 32, 36, 37 here; 12, 32, 36 in the box).
- Not comparable with the box's scores: different region, and about 60% of this volume is
  zero in every frame, so PSNR and SSIM are dominated by background (see the notes above).
  Scoring this run on the box's region would compare the two; not done.
Records (no `model.pt` of 291 MB, checkpoints or `scan.npz`; those stay on Vista):
[results/dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node/](results/dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node/metrics.json),
with both jobs' Slurm logs and GPU samples, and
[visuals/series_scores.png](results/dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node/visuals/series_scores.png)
(per-frame scores and the ROI-mean curve, from `metrics.json` alone; drawn on this machine).
The whole-volume checkout on Vista no longer needs to stay at `6b8ecbb`.

**Truth | NF volume GIF of window frames 1250-1400 (2026-11-30, asked by the user):
done.** The truth (about 709 GB) and `model.pt` are on Vista, which has no PyVista, so
`moby_box_gif` gained (`6b98419`) `--export FILE`: the selected frames' truth (from the
source files, which runs on source files now read by default) and NF prediction in raw
p0, written to an h5 file without rendering; and `--frames-file FILE`, which draws the GIF
from that file alone after checking that it names the run (`started_at`, the sha256 of a
local `model.pt` if present) and that its axes and frames fit the run's extent and window.
`--frames` may now start at any window frame here (no change panel is measured from the
first frame); `moby_branch_gifs` keeps its start at frame 0. Test: a clip exported and
drawn from the file gives the same GIF, frame for frame, as one drawn from the run; the
file's truth and NF equal the source frames and the prediction exactly. 218 tests pass.
- Export: job 1170551 (gh-dev, one GPU, code `6b98419`), 2026-11-25 16:51-17:06, 151 frames
  in 814 s (5.4 s per frame), peak host memory 2.2 GB. File
  `whole_window_1250_1400_frames.h5`, 9.76 GiB (two 248 x 248 x 200 x 151 float32
  arrays, lzf), sha256 `348e9e80...59d3`; copied by rsync (byte count equal) to
  `~/Data/dce-moby/`, and kept in `$SCRATCH/moby_whole_exports/`. Check: the relative L2
  error and largest absolute error recomputed from the file at frames 1250, 1325, 1387
  and 1400 equal the saved per-frame scores to six digits.
- [visuals/window_1250_1400_volume.gif](results/dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node/visuals/window_1250_1400_volume.gif)
  (8.4 MB, 151 frames, 26.5-34.0 s, three breaths) and its middle-frame still, display
  0-0.05 raw p0 and the camera of the box GIFs, drawn on this machine in 37 s; the job log
  is in the same folder. Seen: truth and NF look alike in every frame, and the volume's
  outline moves with the breathing (the truth panel's change from the first frame rises
  and falls about every 50 frames). Saved per-frame RRMSE in this window: median 4.52%,
  3.40-13.6%; the two frames above 10%, 1286 (13.6%) and 1387 (12.3%), are at breath
  positions 36 and 37 (frame mod 50). At this display range they look like their
  neighbors: the maximum-intensity render does not show where their error is.
- Lesion view (2026-12-01; the user could not find the mouse or the lesion in the GIF).
  The volume is only the trunk segment of the generator's field of view (37.2 x 37.2 x
  30 mm; each source phase file holds this whole volume, and the 200 files split time,
  not space). The lesion (phase-0 indicators: source voxels x 108-142, y 175-210, z
  80-114, about 5 mm, near the body's +y edge) is clear as a ring in slices, but in the
  default view vessels in front of and behind it saturate the projection, and early in
  the wash-in its shell (0.027 mean, 0.041 max at frame 1400) is about as bright as other
  tissue (99th percentile of body voxels 0.029 at frame 1325). Scan (scratch, frame 1400,
  phase-0 lesion mask, half resolution, directions every 15 degrees): the lesion is the
  brightest voxel on 91% of the rays through it looking along y, 84-87% at 45-60 degrees
  from z toward -y. `moby_box_gif --view POLAR AZIMUTH` (`8e2b581`; default camera
  unchanged; test: a bar along x is a dot seen along x and a line seen along y) and
  [visuals/window_1250_1400_lesion_view_volume.gif](results/dce_moby_whole_full_20261119_224k_b16m_r3_s0_64node/visuals/window_1250_1400_lesion_view_volume.gif)
  (`--view 45 255`, 8.3 MB, same frames file and display). Seen: the lesion is a round
  blob below the bright organ in every frame, brightening over the clip in the truth;
  the NF's lesion is grainy in every frame, most at frame 1387. At frame 1400 (phase-0
  mask; other frames not checked) the NF's relative L2 error is 22.6% in the lesion
  shell and 31.4% in its core against 3.0% in the rest of the body, and its largest
  values there are 0.069 and 0.047 against the truth's 0.041 and 0.018.

## 2D CRT inverse problem (2026-11-18): plan agreed, stage 1 (operator, measurements) done

Asked by the user (2026-11-18): start the 2D PACT inverse problem on the DCE-MOBY window,
with direct backpropagation through the operator as a baseline and ProxNF also run; the
nested model gets the same treatment. Work on the window first; the final run uses the
longest frame range that runs on this machine (Apple M4, 24 GB; MPS).

References read: ProxNF's 2D code is `applications/proximal_splitting/image_reconstruction.py`
(POUnet f(x,t) = sum_j psi_j(t) C[x,j]; per frame a gradient step on the data fidelity in
image space, then fitting the NF to that target with a squared spatial-gradient penalty,
C by CG and psi by Adam; warm start from LSQR of data averaged over two rotations). The
2022 paper's code (`applications/self_supervised_training/`) backpropagates through the
operator with TV. The caSRT clone (`../SRT_cylindrical_aperture`, `bd2a8b7`) holds only the
operators, no training code; ProxNF's 3D/4D training code is not public there.

Agreed by the user (2026-11-18):
- Operator: caSRT `CircularRadonTransform`, unmodified; all 360 views at 1 degree; R =
  sqrt(2)/2 L = 26.3 mm; ring spacing dr = 0.15 mm (the pixel size, 351 rings), because
  0.2 mm (ProxNF's value on its 0.2 mm grid) leaves pixels with no circle in a frame
  (21 of 133 on the sensor axis for one frame, measured in a scratch trial).
- Frame schedule (ProxNF 2D): 5 sensors at 1 degree plus the opposite group, rotating 5
  degrees per frame, tied to the source frame number (frame f starts at 5 f degrees).
  With 0.05 s frames this rotates 100 degrees per second, 10 times ProxNF's physical rate.
- Noise (ProxNF 2D): iid zero-mean Gaussian on the CRT data, sigma = 0.04 max(clean data of
  the file); one saved draw shared by all methods. Inverse crime accepted (same operator
  for data and reconstruction, as in ProxNF).
- Methods: direct backpropagation and proximal splitting, both model-agnostic, with POUnet
  (`nfCRT.pou.POU_Siren` imported, plus a pixel coefficient table) and the nested model.
  Baselines keep their own regularizers (ProxNF: squared spatial gradient; 2022: TV); the
  nested model has none by default. POUnet warm start: LSQR of four groups of 36 frames
  (36 frames cover all 360 degrees). Two quirks of the ProxNF code are corrected and noted:
  the CG warm start cast to int32 (line 277) and the averaged-data weight that is 10/9
  of the mean (line 157).
- Evaluation: protocol E1 (every frame has data and is scored against the truth). The
  truth only monitors and scores; no schedule or selection uses it, so the cosine
  schedule replaces the truth-driven plateau schedule. Budgets are set after smoke runs.
- Code organization: `applications/` stays untouched as reference; the methods are
  reimplemented in motion_static so all share data, metrics and run records.

Stage 1 implemented (`inverse/crt_operator.py`, `inverse/measurements.py`):
- `crt_operator` imports caSRT's CRT.py without CuPy (empty stand-in modules only during
  the import), builds the full-view CSR matrix and saves it (.npz) with metadata (.json):
  geometry, operator hash, caSRT commit and CRT.py hash, code commit and file hashes, and
  the ring center in data coordinates. caSRT's grid is half a pixel off the symmetric
  grid, so the ring center is at (18.525, 18.525) mm, not the FOV center 18.6 mm; the body
  is at most 15 mm from the center, so nothing is cut. Loading checks the hash and, when
  given, the expected geometry.
- `measurements` reads the window with `moby.read_window_entry` (the run configuration's
  `data` entry), computes P_k f_k per frame with the frame's 10 views, adds the noise and
  saves noisy and clean data (float32, (frame, view, ring)), frames, times, views and
  metadata with the file hash. `clean` is for diagnostics only.

Validated: 12 new tests (193 in total pass, `nf-crt` environment):
- row sums equal the arc length inside the image within 2 pixels;
- a single asymmetric pixel responds only on circles through its square (within
  sqrt(2)/2 pixel; a transposed image fails with 2.6 mm);
- the frame views equal the ProxNF code's index formula for 75 frames;
- each frame's data equal P_k applied to the transposed raw frame;
- the sample noise std is within 5% of sigma, and the draw is reproducible by seed;
- the hash and geometry checks reject changed files.

Files (local, regenerable in seconds; not in git):
- `results/inverse_data/crt_N248_fov37.2_R26.304_dr0.15_a1.npz`: 126,360 x 61,504 with
  24,670,008 nonzeros, built in 5.4 s, operator sha256 `aae185e3...dbb3`.
- `results/inverse_data/meas_z100_f1250-1400_rnl0.04_seed0.npz`: (151, 10, 351); clean
  maximum 1.2059, sigma 0.04823, about half of the data above sigma; npz sha256
  `9e68f6d6...5a86`.
- Both regenerated with committed code `64b41b7`, giving the same bytes as before the
  commit. A check figure, `results/inverse_data/meas_window_check.png` (truth, data,
  back-projection of frame 1250, sensors at 130 and 310 degrees), looks as expected.

Torch on MPS (checked 2026-11-18): COO sparse-dense products and their backward pass work,
CSR does not; the training operator will use COO.

Next (agreed stages): 2. direct backpropagation and the POUnet model; 3. proximal splitting;
4. smoke runs of all four combinations on the window (a few hundred steps, pipeline and
records only); 5. throughput and memory on this machine, then the longest frame range.

### Stage 2 (2026-11-18): direct backpropagation, POUnet and its warm start

Implemented:
- `inverse/frame_operator.py`: P_k as torch COO tensors, one per distinct view set (72 for
  ProxNF's schedule), with an optional stored adjoint for the splitting stage. About 8 ms
  for one frame's product and backward pass on CPU or MPS; within 1e-6 of scipy.
- `inverse/problem.py`: loads the measurement file, checks that it comes from the run's
  window (data file hash, frames, intensity scale) and that its operator file is the one it
  names (hash), renders whole frames x-fastest, and scores the normalized data fidelity
  mean(((P f - d) / sigma)^2) and the truth RRMSE. The truth is held apart and read only
  by the monitor and the final scoring.
- `losses.compute_measurement_losses`: 1/2 data fidelity + weight * R, with R
  `squared_gradient` (ProxNF) or isotropic `tv` (2022) from forward pixel differences.
- `inverse/direct.py`: each step draws K whole frames uniformly with replacement (CPU
  generator), renders them, and backpropagates through P_k; Adam with the cosine schedule
  and the existing optimizer groups.
- `inverse/monitor.py`: `loss.csv`/`loss.png` with the batch objective, the data fidelity,
  R and objective on the monitor frames (all by default) and the truth RRMSE (marked as
  monitoring only), and the learning rates.
- `models/pou_net.py`: f(x, y, t) = sum_j psi_j(t) C[pixel, j], psi = `nfCRT.pou.POU_Siren`
  (imported unchanged, its hash recorded), time in sensor revolutions from the window
  center as in ProxNF's code (3.6 s per unit here), rates `pou_lr` and `coefficient_lr`.
- `inverse/warm_start.py`: group LSQR (36 frames per group, true per-view mean), psi fitted
  to hat functions (10^4 Adam steps as in ProxNF), coefficients interpolated linearly in time
  from the group centers to the partition nodes (ProxNF has one group per partition).
- `inverse/execute.py` and run.py: an `inverse` entry dispatches to these; settings are
  checked (E1 only, cosine only, measurement window, K, regularizer, warm start).
  Example inputs: `experiments/inverse/window_direct_nested.json` (the window embedding
  run e01's model) and `window_direct_pou.json` (TV weight 1.0, untuned; 300 steps).
  Documented in experiments/README.md. `summary.csv` labels these runs
  "reconstruction (direct), all frames" instead of "embedding, all frames".

Validated (204 tests pass; 11 new): P_k against scipy and its adjoint; the torch path
reproduces the stored clean data from the truth; POUnet's partition sums to 1 and its frame
rendering equals its pointwise form; the autograd gradient of the objective equals
P^T (P f - d) / (sigma^2 M); both regularizers on a ramp; the per-view group mean and the
interpolation weights; LSQR's discrepancy stop on a static object; complete runs of both
models record losses, metrics and hashes; changing the truth leaves the training losses
identical (the truth is never read by training); invalid settings are refused.

Real-data checks (10 steps each on MPS, pipeline only, not experiments;
`results/inverse_check_20261118_direct_{nested,pou}_10steps`): both run. All-frame data
fidelity after 10 steps 13.5 (nested) and 5.58 (POUnet); 73 s and 35 s in total, including
loading and scoring.

Finding, for the user to decide: ProxNF's warm-start tolerance atol = 2e2 sigma / cover is
4.8 on our data; an atol above 1 always satisfies LSQR's second stopping test, so each group
stops after one iteration (a back-projection scaled by an exact line search): truth RRMSE of
the group images 76-77% against the groups' mean truth, data fidelity 8.9 and truth RRMSE
79.7% at step 0. (Whether this also happened in ProxNF depends on their data scale, which
we do not have.) LSQR on these data semi-converges: on group 1, 5 iterations give 36.9%, 300
give 228% (noise fitted). The new option `lsqr_atol: "discrepancy"` stops at the expected
noise norm of the averaged data: 7 iterations, 36-39% on the four groups. Decided by the
user (2026-11-18): "discrepancy" is the default; "proxnf" remains selectable.

### Stage 3 (2026-11-18): proximal splitting

Decided by the user before this stage: the warm start's LSQR stops at the noise level
(`lsqr_atol: "discrepancy"`, now the default).

Implemented (`inverse/proximal.py`, `method: "proximal"`): the objective is the one of direct
backpropagation, J = 1/2 mean(((P_k f_k - d_k) / sigma)^2) + w R, so one weight means one
problem for both methods. Each outer iteration, as ProxNF's code:
- forward step on every frame: g_k = P_k^T (P_k f_k - d_k) / sigma^2, tau = sigma^2 sum||g||^2 /
  sum||P g||^2 (exact line search on the data term), targets z_k = f_k - tau g_k;
- proximal step within the model: min 1/2 mean (f - z)^2 + tau (rows / pixels) w R, the prox of
  tau M w R per space-time point, by Adam on random points (`batch_size` per step,
  `inner_steps` steps), a fresh optimizer with constant rates per outer iteration (ProxNF);
  R is estimated from the sampled points and their +x / +y neighbours;
- POUnet (`coefficient_cg`, default 100 iterations, 1e-6, ProxNF's values): first the exact
  minimizer over C with psi fixed, (I + 2 mu D^T D) C G = Z^T Psi with G = Psi^T Psi and
  mu = tau rows w / (N (N - 1)), by CG from the current C (ProxNF's int32 cast of the start
  is not reproduced); then Adam on psi alone. CG needs a quadratic penalty (none or
  squared gradient). float32 throughout (MPS has no float64; ProxNF's system was float32 too).
- Records: `loss.csv` per outer iteration (tau, gradient norm, data fidelity before and after,
  CG iterations and residual, first and last inner loss, R, objective, truth RRMSE for
  monitoring, constant rates), `inner_loss.csv` with every inner step, `loss.png`.
- Example inputs `experiments/inverse/window_proximal_{nested,pou}.json` (5 outer x 100
  inner; POUnet with ProxNF's psi rate 1e-5 and 10^4 points per step). Smoke weights, untuned:
  squared gradient 200 and TV 27 (the direct POUnet input, previously 1.0), chosen so that
  w R(truth) = 0.05, a tenth of the data term at the noise level (truth R: squared gradient
  2.45e-4, TV 1.84e-3).

Validated (212 tests pass; 8 new): the targets equal f - tau g with g from scipy, and tau
minimizes the data term along -g; the image Laplacian is D^T D; CG solves a positive definite
system; the CG coefficients make the gradient of the sum-form proximal objective vanish (to
1e-3 relative in float32); the sampled R over every point equals the image mean R; complete
runs of both models record outer and inner losses (CG only for POUnet, which then has no
coefficient rate); training losses do not depend on the truth; invalid settings are refused.

Real-data checks (2 outer x 20 inner on MPS, pipeline only;
`results/inverse_check_20261118_proximal_{nested,pou}_2x20`): both run (94 s and 40 s in
total). POUnet after the discrepancy warm start begins at data fidelity 1.05 and reaches 0.969
after two outer iterations (CG 9 iterations each): POUnet has 615,040 coefficients for 530,010
measurements, so it can fit below the noise level, and the penalty decides how far it does.
Nested model: 19.9 -> 7.9 in two outer iterations.

### Stage 4 (2026-11-18): smoke runs of the four combinations on the window

Purpose agreed in the plan: check the pipeline and records on real data with a few hundred
steps. Budgets, rates and penalty weights are untuned, and the four runs differ in all of
them, so the numbers below are not a comparison of the methods. Inputs: the four files in
`experiments/inverse/`, MPS, seed 0, the window measurement file above (sigma 0.04823).

| Run | Model, parameters | Budget | Penalty (untuned) | Data fidelity: start -> end | Image RRMSE / PSNR / SSIM | Training |
|---|---|---|---|---:|---:|---:|
| direct, nested | J5-type nested low rank (window embedding e01), 776,062 | 300 steps, 4 frames per step | none | 19.9 -> 1.105 | 44.64% / 40.29 dB / 0.9661 | 216 s |
| direct, POUnet | 10 partitions, 695,690 | 300 steps, 4 frames per step | TV 27 | 1.051 -> 1.213 | 39.96% / 41.26 dB / 0.9756 | 10 s |
| proximal, nested | as above | 5 outer x 100 inner, 16,384 points | none | 19.9 -> 2.099 | 72.64% / 36.06 dB / 0.7875 | 132 s |
| proximal, POUnet | as above | 5 outer x 100 inner, 10^4 points, CG | squared gradient 200 | 1.051 -> 0.934 | 48.01% / 39.66 dB / 0.9438 | 20 s |

Data fidelity is mean(((P f - d) / sigma)^2) over all 151 frames (1 = noise level); "start"
is step 0, after POUnet's discrepancy warm start (group LSQR 7 iterations each). Image metrics
from `metrics.json` (all frames, as the embedding protocol scores).

Checked: every run completed with config, loss.csv, loss.png, metrics.json, monitor frames,
run.log and source.zip (proximal runs also inner_loss.csv with 500 rows); the proximal
"data fidelity before" of outer k + 1 equals the "after" of outer k; POUnet's CG took 9
iterations per outer iteration. A truth-versus-reconstruction figure of frames 1250, 1325 and
1400, [comparisons/inverse_smoke_20261118/](comparisons/inverse_smoke_20261118/):
- both direct runs already show the anatomy (organs, vessels, lesion ring); direct POUnet
  (TV) is smoother, with some streaks at frame 1325;
- proximal POUnet is noisy in the body and background: it fits below the noise level (0.93),
  so a squared-gradient weight of 200 is too weak for it;
- proximal nested is blurred and shows folded, warped structures: five outer iterations from a
  random start are about five steepest-descent steps of the data term in image space, and
  the motion branch may cause the folds (not examined).
Not concluded: any ranking of models or methods, and the right budgets and weights.

Cost on this machine (MPS, including one monitor pass of all 151 frames per log row): direct
nested about 0.65 s per step (4 frames, 246,016 points), direct POUnet 30 ms, proximal nested
0.24 s per inner step, proximal POUnet 40 ms. Peak resident memory 1.9 GB (nested) and 3.7 GB
(POUnet, which also holds the LSQR warm start). Stage 5 measures these without the monitor.

### Stage 5 (2026-11-18): throughput, memory and the longest frame range on this machine

"Longest" means the number of frames (the user's words), not a wall-time budget. Machine:
Apple M4, 24 GB unified memory, MPS. Memory is the lifetime peak physical footprint (it
includes MPS buffers; RSS does not).

Component timings (`inverse/benchmark.py`, window, MPS, medians; JSON files in
[comparisons/inverse_benchmark_20261118/](comparisons/inverse_benchmark_20261118/)):

| | render, ms per frame | direct step (4 frames), ms | gradient step, ms per frame | inner step, ms | CG, ms |
|---|---:|---:|---:|---:|---:|
| nested (776,062 parameters) | 71 | 452 | 72 | 31 (16,384 points) | - |
| POUnet (695,690) | 0.2-0.4 | 32 | 1.0-1.6 | 70-87 (with R) | 5-7 |

The nested model renders about 0.87 M points per second on MPS; on the CPU (10 threads) it is
slower (123 ms per frame, 1.29 s per direct step), so MPS stays the device.

Tiny pipeline runs (direct 10 steps; proximal 1 outer x 10 inner; 32 monitor frames), from
frame 0, with measurement files of 1,201, 3,601 and 14,401 frames (sigma 0.0439, 0.0508,
0.0508; the whole series is `meas_z100_f0-14400_rnl0.04_seed0.npz`):

| Peak footprint (GiB) | 1,201 | 3,601 | 14,401 (whole series) |
|---|---:|---:|---:|
| direct, nested | 8.3 | 9.9 | 12.2 |
| proximal, nested | 9.3 | 10.8 | 13.2 |
| direct, POUnet | 5.0 | 5.6 | 9.5 |
| proximal, POUnet | 6.0 | 8.3 | 10.6 |

Three memory problems were found and fixed on the way (the tables give the fixed values; the
1,201/3,601-frame nested runs and the whole-series direct runs predate fixes 2-3, which only
lower their peaks):
1. POUnet warm start: scipy's lsqr wraps each group's operator in LinearOperators that form
   reference cycles, so every group's operator copies (about 0.5 GB) stayed alive until the
   cyclic collector ran; peaks grew with the number of groups (21.5 / 37.1 GB at 1,201 / 3,601
   frames, swapping). `grouped_lsqr` now collects after each group and uses the full operator
   when a group saw every view; the results are unchanged (same metrics as before the fix).
2. Scoring: `predict_entry` builds the float64 coordinates of all frames at once (about 21 GB
   for the whole series). Inverse runs now score frame block by frame block
   (`metrics.evaluate_sequence_in_blocks`, the 3D path, equal to the whole-array evaluation up
   to rounding) on the truth already loaded, and the final data fidelity comes from the same
   rendering pass (one rendering instead of two). `output.predictions` is refused for inverse
   runs. Test: the run's metrics equal `image_only_report`'s to float32 rounding (the paths
   render in different batches).
3. Proximal splitting: the forward step stored both f and g (2 x 3.5 GB for the whole series)
   and MPS kept the freed blocks cached, so the whole-series nested run passed the 21 GiB
   guard during scoring and was stopped. The step now stores f only and recomputes g from it
   with the operators (no second rendering), the MPS cache is emptied after each outer
   iteration and before scoring, and POUnet's CG right-hand side is summed over frame chunks.
   Whole-series proximal POUnet went from 19.6 to 10.6 GiB with identical results.

Conclusion: every combination runs on all 14,401 frames (-36 to 684 s) with at least 10 GiB
to spare, so the longest local range is the whole series.

Compute time on the whole series (MPS; the wall time of the whole-series proximal nested
check, 4.0 h, is not compute: the laptop slept with its lid closed on battery from 17:18 to
about 20:47, so long runs need the lid open or power): one nested rendering of all frames
takes about 17 min and scoring about 20 min; the POUnet warm start about 4 min. With the
window smoke budgets scaled to the same visits per frame (about 8 per frame): direct nested
about 28,600 steps, 3.6 h; direct POUnet about 15 min; proximal POUnet about 30 s per outer
iteration; proximal nested about 17 min per outer iteration (ProxNF's 125 outer iterations
would be about 35 h). These are planning estimates, not decided budgets.

Before the whole-series run, to decide with the user: which combinations, budgets (steps,
outer and inner iterations), penalty weights, and the models' time resolution (the window
settings resolve 151 frames: nested temporal grid 3-48 and motion time 4-16 cells; POUnet
10 partitions over 12 min cannot follow breathing at about 2.5 s, 50 frames, per breath).

### Whole-series reconstruction plan (agreed by the user 2026-11-18)

All recommendations accepted:
- All four combinations on the whole series (frames 0-14400, 720 s, 200 sensor revolutions),
  measurement file `meas_z100_f0-14400_rnl0.04_seed0.npz` (sigma 0.0508, the maximum over the
  whole series); geometry, noise, dr, E1 and inverse crime unchanged.
- Nested model: the full-series embedding design (`experiments/dce_moby_full_series.json`:
  R = 3, temporal grid 3-288, motion time 384-1536 cells, motion table 2^17; 1.31 M
  parameters). POUnet: 20 partitions, about the same parameter count (1.31 M). Neither 20 nor
  ProxNF's density (about 111) can follow breathing (about 2.5 s); that is a property of the
  representation at these sizes.
- POUnet warm start: one group per partition interval, 757 frames, 19 groups (as ProxNF:
  one group per partition), LSQR stopped at the noise level. Nested warm start (option B,
  new: `warm_start_field`): the nested model is fitted to the same 19 group LSQR images at
  the group center times (5,000 steps, motion frozen at its initialization), the same start
  for both methods.
- Budgets: direct 76,000 steps of 4 frames (about 21 visits per frame, like the 21 samples
  per point of the full-series embedding run); proximal POUnet ProxNF's 125 outer x (CG +
  100 psi steps of 10^4 points at 1e-5); proximal nested 25 outer x 300 inner (16,384 points).
  Estimated 0.8, 1.2, 10 and 8 h on MPS. Monitor: 151 fixed frames; direct logs every 2,000
  steps.
- Window checks first, none using the truth: POUnet penalty weights by the discrepancy
  principle (final all-frame data fidelity closest to 1 from above; direct TV 3-300, proximal
  squared gradient 200-3e4) at budgets matching the whole-series ones per frame; the
  proximal nested inner rates (0.01/0.001 against 0.001/0.0001, by the final data
  fidelity); direct and proximal nested with the warm start.
- Long runs need the lid open and power (`caffeinate -i` against idle sleep).

`warm_start_field` (inverse/warm_start.py): group LSQR images as for POUnet, fitted by
run.train (random points, Adam, cosine) with the motion branch's parameters frozen and
restored afterwards. Test: motion parameters unchanged, intensity changed, a complete run
records the warm start; `fit_steps` is required (214 tests pass).

### Window checks before the whole-series runs (2026-11-18/19): done, settings chosen

13 runs on the window (frames 1250-1400), budgets matching the whole-series ones per frame,
all with the warm start (4 groups of 36 frames, LSQR stopped at the noise level after 7
iterations per group). Records: `results/inverse_window_check_20261118_<name>/` (model.pt not
committed). Selection used only the final all-frame data fidelity (DF, about 1 at the noise
level); the truth RRMSE is listed for information and was not used.

| Check | Setting | Final DF | Truth RRMSE |
|---|---|---|---|
| A direct POUnet, TV, 800 steps of 4 frames | w = 3 | **1.049** | 45.6% |
| | w = 10 | 1.121 | 39.8% |
| | w = 30 | 1.167 | 38.2% |
| | w = 100 | 1.220 | 40.4% |
| | w = 300 | 1.304 | 45.0% |
| B proximal POUnet, squared gradient, 125 x (CG + 100) | w = 200 | 0.635 | 54.2% |
| | w = 1e3 | 0.815 | 46.5% |
| | w = 3e3 | 0.971 | 46.1% |
| | w = 1e4 | **1.132** | 49.5% |
| | w = 3e4 | 1.257 | 54.9% |
| C proximal nested, no penalty, 25 x 300 | rates 0.01 / 0.001 | **1.024** | 43.6% |
| | rates 0.001 / 0.0001 | 1.094 | 40.4% |
| D direct nested, no penalty, 800 steps of 4 frames | (flow check) | 0.736 | 55.4% |

Chosen by the agreed rules: direct POUnet TV weight 3, proximal POUnet squared-gradient
weight 1e4 (closest to 1 from above; 3e3 is closer but below 1), proximal nested inner rates
0.01 / 0.001 (lower DF; the model's default rates).

Observations (not acted on):
- A: every weight ends above 1, so the rule picks the lowest grid point. DF here is limited
  by the budget more than by the weight: the POUnet warm start already has DF 1.051, the
  first Adam steps raise it to about 1.3 and it comes back down only as the cosine rate
  anneals (w = 3: 1.19 at step 600, 1.049 at step 800).
- In A, B and C the truth-free choice is not the one with the lowest truth RRMSE (A: w = 30,
  38.2%; B: w = 3e3, 46.1%; C: 0.001 / 0.0001, 40.4%).
- D (direct nested, no penalty) fits the noise: DF passes 1 near step 200 (0.973) and ends at
  0.736, while the truth RRMSE is lowest near step 200 (38.0%) and then rises to 55.4%. The
  whole-series direct nested run has the same visits per frame, so it may do the same; the
  plan (no penalty for the nested model) is unchanged and the run goes last.
- C: DF falls slowly and monotonically with the chosen rates (1.235 after the warm start,
  1.024 after 25 outer iterations). The nested warm start uses the run's rates, so with
  0.001 / 0.0001 it starts worse (DF 2.84).
- Time and memory: A 49 s per run, B about 525 s, C 924 s, D 603 s; peak footprint at most
  8.4 GiB.

Whole-series configs: `experiments/inverse/full_{direct,proximal}_{pou,nested}.json`
(settings of the plan above plus the chosen weights and rates; all pass `--dry-run`). Run
order: direct POUnet, proximal POUnet, proximal nested, direct nested, outputs
`results/inverse_full_20261119_<name>/`.

### Whole-series runs (2026-11-19/20): three finished, direct nested stopped, direct POUnet diagnosed and dropped

Runs (`results/inverse_full_20261119_<name>/`, model.pt not committed), all-frame scores:

| Run | RRMSE | PSNR | SSIM | Activity-curve RRMSE | Final DF | Training |
|---|---|---|---|---|---|---|
| Direct POUnet (TV 3), dropped from the comparison | 39.08% | 43.34 dB | 0.982 | 9.9% | 1.561 | 0.54 h |
| Proximal POUnet (squared gradient 1e4) | 47.50% | 41.65 dB | 0.976 | 2.7% | 1.229 | 1.32 h |
| Proximal nested | **36.56%** | **43.92 dB** | **0.985** | **2.4%** | 1.126 | 7.79 h |

- Direct nested: killed at step 70,000 of 76,000 (23:45 on 11-19) when the Claude Code session
  that had started it as a background task ended; inverse runs save no checkpoint, so no model
  or all-frame score exists. Its monitor (151 frames): truth RRMSE 40.3% (warm start), lowest
  16.9% at step 18,000, 21.6% at step 70,000; DF below 1 after about step 40,000 (0.986 at
  70,000), i.e. fitting the noise late, much less than on the window. A detached rerun was
  started and stopped by the user after about 1.5 min (folder `inverse_full_20261120_*`, not
  kept). Long local runs are now launched detached (setsid + nohup).
- Two lid-closed sleeps paused runs 3 and 4 (08:53-09:36, 15:36-18:01); compute times above
  exclude them.
- Figures: [comparisons/inverse_full_20261119/](comparisons/inverse_full_20261119/)
  (`evaluation/inverse_figures.py`; per-frame RRMSE of its renders equals the saved scores to
  1e-5). Since 2026-11-20 they show the two proximal runs only; the version with direct POUnet
  is in commit 56fd43c.
- Observations: proximal nested is still improving at its last iteration (budget-limited).
  Proximal POUnet ends worse than its warm start (monitor RRMSE 40.4% -> 47.1%, DF 1.17 ->
  1.21) and blurred. Nested against direct POUnet: lower on 68% of frames, mean gap 2.2 points,
  mostly in the first third of the series (5.3 points; 0.4 and 0.8 later); against proximal
  POUnet: lower on every frame, mean gap 11.1 points. With one noise realization and different
  penalties, inner solvers and compute, this does not show that the nested representation is
  better.

Direct POUnet: it collapsed to a nearly static image (flat activity curve; frame-to-frame
spread 2.6% of the mean intensity against 18% for proximal POUnet; psi entropy 2.96 of the
uniform log 20 = 3.0). Diagnosis (`results/inverse_pou_direct_diagnosis_20261120/`, scripts
and outputs):
1. Time scale. psi's input is time in sensor revolutions (ProxNF's convention), so the whole
   series spans -100..100 (window -1..1; ProxNF's own setting, nrevs = 18, spans -9..9). The
   warm start's hat fit there is poor: loss 5.4e-4 against 2.1e-6 on the window, RMS error at
   the frame times 0.033 (target RMS 0.18), and psi changes 0.27 per frame against the hats'
   0.0026, a jitter about 100 times too fast. With a 360 s time unit (-1..1) the fit loss is
   1.6e-6 and the change 0.0027. Both POUnet runs started from the jittery psi.
2. Training. The first 10,000 of the 76,000 steps were replayed (same warm start, schedule and
   step; step 0 reproduces DF 1.1686 and RRMSE 40.41%), one setting changed per variant
   (diagnosis only):

   | Variant | psi entropy 0 -> 1k -> 10k | psi change per frame at 10k | DF at 10k | RRMSE at 10k | coefficient range at 10k |
   |---|---|---|---|---|---|
   | as run (psi 1e-3, C 1e-3, -100..100) | 0.85 -> 2.16 -> 2.70 | 0.83 | 1.547 | 40.8% | -0.05..0.45 |
   | psi rate 1e-5 | 0.85 -> 1.96 -> 2.10 | 1.19 | 1.606 | 42.8% | -0.04..0.45 |
   | coefficient rate 1e-4 | 0.85 -> 2.12 -> 2.29 | 1.23 | 1.496 | 38.9% | -0.01..0.42 |
   | time unit 360 s | 0.56 -> 2.79 -> 2.93 | 0.34 | 1.507 | 40.3% | -0.05..0.45 |
   | time unit 360 s, coefficient rate 1e-4 | 0.56 -> 2.76 -> 2.81 | 0.63 | 1.477 | 38.7% | -0.01..0.46 |
   | time unit 360 s, psi rate 1e-5 | 0.56 -> 2.66 -> 2.78 | 0.012 | 1.123 | 44.6% | -0.82..1.04 |

   Every variant with psi rate 1e-3 mixes the partitions and raises DF from 1.16 to about 1.5
   within 1,000 steps; psi rate 1e-5 on -100..100 still jitters; psi rate 1e-5 on -1..1 stays
   smooth and lowers DF below the warm start, but fits the noise with overlapping partitions
   and large coefficients of opposite sign. No tested setting gives a sound reconstruction.
3. The original direct method (`applications/self_supervised_training`, Lozenski et al. 2022)
   is a different model and training: psi over (x, y, t) with 40 partitions and a cubic
   polynomial basis, time scaled to -1/2..1/2 over the series, alternating C and psi updates,
   and penalties on psi (l1/2 sparsity) and on C (Frobenius) that shrink to zero over the
   first quarter. The direct POUnet here (ProxNF's psi(t) x pixel C, joint Adam, neither
   penalty) is our own combination; the two failures above (mixing psi, large C) are what
   those penalties work against (not tested).

Conclusion: the whole-series direct POUnet (39.1%) is a near-static image, not a valid
baseline as run. Decision (user, 2026-11-20): direct POUnet is dropped from the comparison;
its config, run record and diagnosis stay as records, and it is not tuned further. Open, for
the user: whether POUnet's per-revolution time unit should be kept for a 200-revolution series
(it also affects proximal POUnet); a direct nested rerun (with checkpoints, a code change not
yet made); choosing weights or stopping by held-out data. No run is started until the user
says so.

### ProxNF baseline: psi's time input (2026-11-25): fixed and rerun; no flicker, RRMSE 49.2%

Asked by the user: do the 2D inverse settings follow the ProxNF paper (Lozenski et al., IEEE
TCI 10, 2024, Section IV-V and Table I)? Comparison:
- Same as the paper: FOV 37.2 mm, R = 26.3 mm, two opposite groups of 5 sensors 1 degree
  apart, 5 degrees per frame, 10 views per frame; iid Gaussian noise, RNL = sigma / max|d| =
  0.04; POUnet's psi network (`POU_Siren` 4 x 140, imported); the splitting (gradient step,
  C by CG, psi by Adam at 1e-5); squared spatial-gradient Tikhonov; a discrepancy-principle
  weight (the paper's Morozov rule; the code hard-codes `delta = 1e5/nB`).
- Our runs follow the public code where it differs from the text: all frames per outer
  iteration (text: J = 324 of 1,296 frames, randomly selected; the code's `--nB` gives
  cyclic subsets, weight delta/nB and 125 nB outer iterations, so nB = 4 gives J = 324,
  inferred), 100 inner steps of 10^4 points (text: 10,000 iterations of 100,000 points,
  ambiguous), a fixed 125 outer iterations (text: stop when the proximal-gradient norm fell
  by two orders), spatial differences only (text: spatial and temporal derivatives).
- Our own settings (agreed 2026-11-18): 248^2 pixels of 0.15 mm and 351 rings (paper 186^2,
  0.2 mm, 263); DCE-MOBY z = 100 (paper: its own MOBY perfusion slice); 14,401 frames of
  0.05 s, 720 s, 200 sensor revolutions (paper 1,296 frames of 0.5 s, 648 s, 18); caSRT's CRT
  (paper AirToolsII); warm start by group LSQR stopped at the noise level; 20 partitions on
  the whole series (paper 10).

Decided by the user (2026-11-25):
- Goal: a credible ProxNF baseline (our nested model is free to change).
- All frames per outer iteration (J = K, the code's default; the user asked for all frames
  rather than the paper's subsampling): the paper subsamples to save
  operator evaluations, not for accuracy, and with the same visits per frame J = K/4 would
  need 4x the outer iterations (more CG and psi steps, a confound) and more time here.
- psi's time input on -1..1 over the series (`pou.time_half_range: 1`, 360 s per unit), as a
  fixed normalization, not a tuned parameter.

Why the per-revolution input fails on this series: psi's first layer is sin(2 pi (w t + b))
with w ~ U(-1, 1) (PyTorch's default for one input), so at initialization psi varies about
once per 2 time units. In the paper 1 unit is 36 s and a partition about 1.8 units (65 s): the
two scales match. Per revolution here 1 unit is 3.6 s and a partition 10 units (36 s): psi
starts about 5 times too fast, the sine layers add faster harmonics, and psi's rate of 1e-5
(12,500 Adam steps, each weight moves at most about 0.1) cannot slow it down. With -1..1, psi
starts slower than its partitions, which training can sharpen.

Checks (`results/inverse_pou_time_scale_20261125/psi_time_scale.{py,json}`; no truth used).
psi change per frame = mean of sum_j |psi_j(t_k+1) - psi_j(t_k)|; ideal hats 0.0026 with 19
switches of the largest partition:

| | First-layer oscillations over the series | psi change per frame | Switches |
|---|---:|---:|---:|
| Initialization, -100..100 (3 seeds) | 95-100 | 0.284-0.290 | (psi near uniform) |
| Initialization, -18..18 | 17-18 | 0.083-0.084 | |
| Initialization, -9..9 | 8.6-9.0 | 0.042-0.043 | |
| Initialization, -1..1 | 1.0 | 0.0047-0.0050 | |
| Warm-start hat fit, `full_proximal_pou` (per revolution) | | 0.268 (fit loss 5.2e-4) | 1,423 |
| Warm-start hat fit, `full_proximal_pou_time1` (-1..1) | | **0.00268** (fit loss 2.5e-6) | **19** |
| Finished run `inverse_full_20261119_proximal_pou` | | 0.537 | 3,266 |

The hat fit barely changes the per-revolution psi (0.287 -> 0.268), and the finished run
switches its largest partition about every 4.4 frames (0.2 s): its frames jump between
coefficient images. The -1..1 fit matches the hats. Whether this flicker caused the run's
rise from 40.4% (warm start) to 47.1% monitor RRMSE is not shown.

Implemented: `pou.time_half_range` a maps the run's frames to -a..a (`time_unit_s` =
duration / 2a); absent, the per-revolution rule is unchanged, so earlier configs give the
same runs. `experiments/inverse/full_proximal_pou_time1.json` = `full_proximal_pou` plus
`time_half_range: 1`. Test: per-revolution unit by default, the range ends at -1 and 1,
invalid values refused (216 tests pass).

Open, for the user: the outer-iteration cap (125 as the code, about 1.3 h; or up to 500 with
the paper's stopping rule, which needs a code change); the weight (proposed: keep 1e4 and check
the final all-frame data fidelity afterwards). No run is started until the user says so.

Decided by the user (2026-11-25, later): 125 outer iterations (the config's value), 100 inner
steps of 10^4 points, psi rate 1e-5, squared-gradient weight 1e4 and the warm start
unchanged; one run, no tuning; the final all-frame data fidelity is reported as a check of
the discrepancy principle, not used to change the weight. Queued with the single hash-grid
baseline (next section).

**Rerun done (2026-11-25):** `results/inverse_full_20261125_proximal_pou_time1/` (model.pt not
committed), code 9587ad2, status complete; 15:25-16:24 on this laptop (MPS, AC, lid open),
training 3,352 s. All-frame scores against the earlier runs:

| Run | RRMSE | PSNR | SSIM | Activity-curve RRMSE | Final DF | psi change per frame | Switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Proximal POUnet, time -1..1 (new) | 49.22% | 41.34 dB | 0.9711 | 2.66% | 1.2289 | 0.0128 | 231 |
| Proximal POUnet, time -100..100 (2026-11-19) | 47.50% | 41.65 dB | 0.9761 | 2.70% | 1.2289 | 0.537 | 3,266 |
| Proximal nested (2026-11-19) | 36.56% | 43.92 dB | 0.9846 | 2.38% | 1.1255 | | |

(Ideal hats: psi change 0.0026 per frame, 19 switches.)
- Final all-frame data fidelity 1.2289 (old run 1.2289, the same to four digits): above 1, so
  by the discrepancy principle the weight 1e4 is larger than the whole series needs. Reported
  only; the weight was not changed.
- psi (`results/inverse_pou_time_scale_20261125/psi_finished_runs.{py,json}`, the measures
  of `psi_time_scale.py`; it repeats the old run's 0.537 and 3,266): the flicker is gone
  (0.0128 per frame, 42 times less than the old run), but training moved psi away from the
  hats of its warm start (0.00268, 19 switches): 4.8 times the hats' change, 231 switches and
  a mean largest partition of 0.32 (old run 0.63), i.e. overlapping partitions.
- Training: the monitor (151 frames) is best at the warm start (RRMSE 40.44%, DF 1.164) and
  rises monotonically to 49.22% (old run: up to 48.4% at about 45% of the budget, then 47.1%).
  In both runs the objective falls from 0.926 to 0.647 while the regularization falls about
  8 times and the data fidelity rises from 1.16 to 1.21: the iterations trade data fit for
  smoothness. The rise from the warm start therefore does not need the flicker; its cause is
  not shown.
- Over the series ([comparisons/inverse_full_20261125/](comparisons/inverse_full_20261125/)): the new
  run's per-frame error follows the old run's until about 80 s, then grows to 50-53% at the
  late frames (old 47-51%); its activity curve is smooth (the old run's jitters frame to
  frame). Both are blurred, with paired red/blue errors along the body edge.
- Compute: 25.8 s per outer iteration (old run 38.0 s), although CG took more iterations
  (3,722 in all, 13 at first and 50 at the end; old 1,555, 11-14); the cause of the shorter
  time is not identified.
- `evaluation/inverse_figures.py`: entries for this run and the hash run; the old run is
  relabelled "time -100..100"; the end labels of the top panel are spread apart with leaders.

### Single hash-grid baseline (2026-11-25/26): done, RRMSE 47.4%, 2.6 times faster than nested

Asked by the user: a proximal reconstruction with one hash grid over (x, y, t), no nested
model (no motion branch, no low-rank split), about the same parameter count, to see its time
and use it as a baseline.
- Model (`hash_nf`, `models/hash_nf.py`): one 3D grid of 8 levels x 2 features, 2^17 rows per
  level, resolution 8-512 in x and y (the nested intensity grid's) and 3-1,536 in t (from the
  nested model's coarsest temporal grid to its motion grid's finest, 0.47 s per cell), then a
  64-wide MLP with two hidden layers. 1,287,133 parameters (nested 1,308,330, -1.6%; POUnet
  1,312,140).
- `run.build_model` now passes `encoding` and `head_width` to `hash_nf`; configs without them
  keep the original defaults (8 levels, 2^15, 8-128, width 64, equal to the template's
  values), and no `hash_nf` run had been saved before. Test in `tests/test_coordinates.py`
  (217 tests pass).
- Config `experiments/inverse/full_proximal_hash.json`: everything else as
  `full_proximal_nested.json` (25 outer x 300 inner steps of 16,384 points, hash rate 0.01,
  MLP rate 0.001, no penalty, the same LSQR warm start fitted for 5,000 steps). The rates were
  chosen for the nested model on the window and are not tuned for this one.
- Timings (`inverse/benchmark.py`, the whole-series architectures on the window data, MPS,
  medians; [comparisons/inverse_benchmark_20261125/](comparisons/inverse_benchmark_20261125/)):

  | | render, ms per frame | gradient step, ms per frame | inner step (16,384 points), ms | direct step (4 frames), ms |
  |---|---:|---:|---:|---:|
  | single hash grid | 27.0 | 28.8 | 13.3 | 167 |
  | nested | 69.6 | 71.2 | 30.0 | 445 |

  A point needs one 3D lookup (8 levels x 8 corners) and one MLP; the nested model needs a 3D
  motion lookup and MLP, a 2D intensity lookup and MLP and its temporal branch. Estimate for
  the whole series: 14,401 x 28.8 ms + 300 x 13.3 ms = 419 s per outer iteration, times 1.06
  (the nested run's measured / benchmarked ratio) = 446 s; 25 iterations 3.1 h, plus about
  5 min of warm start and 10 min of scoring: about 3.4 h (nested 7.8 h).

Queue (2026-11-25): the two runs one after the other on this laptop (MPS), detached
(setsid + nohup + `caffeinate -is`), AC power and lid open; one at a time because together
they would need about 11 + 13 GiB of the 24 GB and would slow each other's timings:
1. `full_proximal_pou_time1.json` -> `results/inverse_full_20261125_proximal_pou_time1`
   (about 1.3 h);
2. `full_proximal_hash.json` -> `results/inverse_full_20261125_proximal_hash` (about 3.4 h).

Run done (code 9587ad2; 16:24 on 11-25 to 12:23 on 11-26; status complete; model.pt not
committed). All-frame scores, with the other proximal runs for reference:

| Run | RRMSE | PSNR | SSIM | Activity-curve RRMSE | Final DF | Training |
|---|---:|---:|---:|---:|---:|---:|
| Proximal single hash grid | 47.37% | 41.67 dB | 0.972 | 2.6% | 1.237 | 3.31 h (2.96 h without the sleep) |
| Proximal nested (2026-11-19) | 36.56% | 43.92 dB | 0.985 | 2.4% | 1.126 | 7.79 h |
| Proximal POUnet, time -1..1 (2026-11-25) | 49.22% | 41.34 dB | 0.971 | 2.7% | 1.229 | 0.93 h |
| Proximal POUnet, time -100..100 (2026-11-19) | 47.50% | 41.65 dB | 0.976 | 2.7% | 1.229 | 1.32 h |

- Compute: median 426 s per outer iteration (estimate 446 s; nested 1,121 s, 2.6 times as
  long); 25 iterations at the median 2.96 h. The lid was closed on battery at 17:31 (pmset:
  clamshell sleep) and the laptop slept until 10:31 on 11-26 (17.0 h); the run went on after
  waking, so the wall clock is 20 h. The run's timer (`perf_counter`) does not count the sleep,
  but outers 10 and 11, around it, took 1,212 and 858 s, 1,219 s above the median, and the
  recorded 11,901 s includes that; the cause of this excess is not pinned down. Data fidelity
  and the monitor show no break at these iterations.
- Monitor (151 frames): 57.6% at the warm start (nested 40.3% from the same LSQR target),
  falling monotonically to 47.7% at outer 25, still about 0.15 points per iteration at the end.
  Data fidelity 2.571 at the warm start, 1.228 after outer 25; final all-frame 1.237, above 1.
- Warm start: after the 5,000 fit steps the MSE to the LSQR target is 8.4e-7 (nested 2.5e-6),
  so the hash grid follows the warm-start target more closely yet is further from the truth.
  Cause not tested.
- The per-frame error dips every 37.8 s (19 dips, at -16.6, 20.9, 58.4, ..., 663.7 s): the
  centres of the warm start's 19 groups of 757 frames (37.85 s). The nested run has no such
  dips, and no time level of the grid has this spacing (cells 42.4 s at level 3, 16.7 s at
  level 4). So the warm start's group structure stays in the hash model through the 25
  iterations; why is not tested.
- Images: grainy noise over the whole body (no penalty), edges sharper than POUnet's. Frame
  RRMSE 38.7% before contrast, 41.9% at wash-in, 49.6% at the activity peak, 50.4-50.8% at
  300 and 600 s. Activity curve smooth; its peak is the closest to the truth's of the runs
  (0.0200 vs 0.0197; nested 0.0212, POUnet -1..1 0.0210), its pre-contrast level slightly high
  (0.0124 vs 0.0121).
- The rates are the nested model's, not tuned for this model; not a tuned method comparison.
- Figures: [comparisons/inverse_full_20261125/](comparisons/inverse_full_20261125/) now show four runs
  (POUnet -1..1, POUnet -100..100, nested, single hash grid); the renders match the saved
  per-frame scores (largest difference 8.4e-6).

### Reusable 2D inverse evaluation (2026-11-27): two SSIM ranges, single-pixel curves, lesion LAC

Asked by the user: a reusable evaluation of 2D inverse runs with RRMSE, SSIM and time-activity
curves at single points (tumor core, tumor shell, artery). Agreed on 2026-11-27, definitions in
METRICS.md 3.8:
- SSIM: the existing space-time SSIM over (y, x, t) with data range 1 stays the headline; also
  reported, the same SSIM with ProxNF's code convention, data range = the reconstruction's
  max - min. ProxNF's paper gives no SSIM settings; its code
  (`applications/proximal_splitting/create_animations.py`) calls skimage on the whole space-time
  array with that range. For these runs the mean of per-frame spatial SSIM equals the space-time
  value within 0.0005. With range 1, SSIM changes little between reconstructions: the truth's
  normalized maximum 1 comes from a few pixels (99% of pixels below 0.047), and C2 exceeds the
  local truth variance in 96% of body windows at frame 3000.
- Points (`artery` confirmed as the third region): one fixed pixel per region, wholly inside at
  every respiratory phase and deepest there; curve RRMSE over all 14,401 frames.
- Lesion LAC RRMSE (METRICS.md 3.6): ProxNF's only curve metric (its code uses a binary per-frame
  lesion mask; paper Table III: ProxNF 2D LAC RRMSE 0.0791 on its own phantom, not comparable).
- Discussed, not adopted: enhancement RRMSE (meaningless at the artery, whose contrast change is
  about 3%), peak value and time-to-peak (need a smoothing rule for single-pixel curves).

Implemented (commit 7051b5e): `evaluation/inverse_evaluate.py` renders every window frame of
each run from model.pt (as `InverseProblem.render`) and scores image metrics with the code of
`inverse/execute.score_all_frames`, then the ProxNF-range SSIM, the point curves and the lesion
LACs (reusing `moby_lesion_curves`); figures in raw p0. Six tests (`tests/test_inverse_evaluate.py`):
the deepest-pixel rule on a moving rectangle, (t, y, x) rendering for fields and POUnet,
LACs against the direct weighted mean, scores against whole-array evaluation and skimage, and a
complete tiny proximal run whose saved metrics are reproduced. 224 tests pass.

Pixels (row y, column x) on the whole z = 100 series: core (195, 121), depth 3.0 px, 74
candidates; shell (186, 118), 1.41 px, 97; artery (129, 148), 1.41 px, 8.

Run on the four proximal runs ([comparisons/inverse_eval_20261127/](comparisons/inverse_eval_20261127/), code 7051b5e, MPS): each run's
image scores equal its metrics.json (largest difference 2.2e-16); a first pass from the same code
before its commit gave identical scores and arrays.

| Run | RRMSE | SSIM (range 1) | SSIM (ProxNF range) | Reconstruction range | Core pixel | Shell pixel | Artery pixel | LAC whole | LAC shell | LAC core |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Proximal POUnet, time -1..1 | 49.22% | 0.9711 | 0.8632 | 0.185 | 4.7% | 19.2% | 55.5% | 11.42% | 18.96% | 8.74% |
| Proximal POUnet, time -100..100 | 47.50% | 0.9761 | 0.8928 | 0.205 | 8.4% | 19.0% | 55.5% | 11.92% | 18.81% | 11.33% |
| Proximal nested | **36.56%** | **0.9846** | **0.9638** | 0.479 | **2.6%** | **5.8%** | **4.2%** | **5.05%** | **7.23%** | **2.46%** |
| Proximal single hash grid | 47.37% | 0.9716 | 0.9252 | 0.427 | 9.8% | 20.2% | 38.5% | 8.56% | 15.41% | 8.55% |

Observations (not acted on; causes not tested):
- Nested is best on every score. The ProxNF-range SSIM puts the hash grid (0.925) above both
  POUnet runs (0.863, 0.893), unlike RRMSE and the range-1 SSIM; POUnet's reconstruction range is
  less than half the others' (0.19-0.21 against 0.43-0.48), so its SSIM constants are smaller.
- Artery pixel (truth 0.097-0.107 raw p0): both POUnet runs stay near 0.046, less than half
  (the 8-candidate vessel is blurred); the hash run swings between about 0.04 and 0.12 with peaks
  every 37.8 s, the spacing of its warm-start groups (as its per-frame dips); nested keeps the
  level but rises to about 0.115 between 15 and 30 s and decays over the next 100 s, while the
  truth rises briefly and dips near 45 s.
- Lesion: every run underestimates the shell LAC after the peak (nested least) and
  overestimates the core LAC after about 100 s. Pre-injection means: shell truth 0.0078,
  nested 0.0084, POUnet 0.0063, hash 0.0071.
- Compute: rendering 1,008 s (nested), 377 s (hash), 3 s (POUnet) on MPS; scoring about 155 s per
  run.

Records: [comparisons/inverse_eval_20261127/](comparisons/inverse_eval_20261127/) (`inverse_eval.json`, `inverse_eval.npz` 3.8 MB,
`point_curves.png`, `lesion_curves.png`, `per_frame_scores.png`, and the log `run.log`).

### Proximal nested with ProxNF's penalty (2026-11-29/30): done, RRMSE 46.5% against 36.6% without

Asked by the user: the nested model with a penalty, for a fair comparison with ProxNF. The
proximal POUnet uses ProxNF's squared spatial gradient, not TV (TV was only in the dropped
direct POUnet). The user chose the same penalty and weight for nested, so both solve the same
problem J(f) = 1/2 DF + 1e4 R_sq(f) and differ only in the representation:
- Penalty `squared_gradient`, weight 1e4 (proximal POUnet's, chosen on the window by the
  discrepancy rule without the truth); everything else as `full_proximal_nested.json` (25 outer
  x 300 inner steps of 16,384 points, rates 0.01 / 0.001, the same 19-group LSQR warm start
  fitted for 5,000 steps without penalty, monitor 151 frames, MPS). Config
  `experiments/inverse/full_proximal_nested_sqgrad.json`; no code change (the proximal inner
  fit estimates R from the sampled points and their +x / +y neighbours, tested against the
  image mean).
- Why not the discrepancy rule for nested: without a penalty nested already ends above 1 on the
  window (DF 1.024, check C), and a penalty raises DF, so the rule would pick the smallest weight
  of any grid.
- Window check (`experiments/inverse/window_proximal_nested_sqgrad.json`, the inputs of check C
  plus the penalty -> `results/inverse_window_check_20261129_nested_sqgrad1e4/`): a complete run
  of this path and its DF next to check C's 1.024; not used to choose anything. Done
  (code a088f97, 1,610 s, C 780 s; model.pt not committed):

  | Window check | DF warm start -> final | Truth RRMSE warm start -> final (lowest) | PSNR | SSIM | Activity-curve RRMSE |
  |---|---|---|---:|---:|---:|
  | C nested, no penalty | 1.235 -> **1.024** | 45.2% -> **43.6%** (43.6%) | **40.49 dB** | 0.957 | **1.8%** |
  | nested, squared gradient 1e4 | 1.287 -> 1.244 | 45.2% -> 46.4% (44.4%) | 39.97 dB | **0.968** | 1.9% |
  | B POUnet, squared gradient 1e4 | 1.051 -> 1.132 | 48.6% -> 49.5% (46.1%) | 39.39 dB | 0.952 | 1.7% |

  With the penalty, nested's DF goes from 1.203 after outer 1 up to 1.244 while the
  objective falls 1.197 -> 0.707 (R about 6.5 times smaller), and the truth RRMSE rises from
  44.7% after outer 1 to 46.4%: the same pattern as proximal POUnet with this weight, data fit
  traded for smoothness. SSIM rises (0.957 -> 0.968) while RRMSE and PSNR get worse. Reported to
  the user; the whole-series run was already queued and started (16:53, on AC power).
  The warm start (no penalty) should equal check C's, and the nested code path is unchanged
  since (later changes touch POUnet and `hash_nf` only); its LSQR is identical and its fit
  losses agree at step 1 but differ from step 1,000 on (MPS is not deterministic). The fitted
  warm starts have the same truth RRMSE (45.22% / 45.21%) but DF 1.287 against 1.235, so DF
  differences of about 0.05 can come from this run-to-run variation alone.
- Timings (`inverse/benchmark.py`, whole-series architecture on the window data, MPS;
  `comparisons/inverse_nested_sqgrad_20261129/`): inner step 166.6 ms with the penalty
  (30.0 ms without: two more model evaluations at the neighbours, with backward), render
  67.2 ms and gradient step 69.1 ms per frame (unchanged). Estimate: the nested run's 1,121 s
  per outer iteration + 300 x 0.137 s = about 1,160 s; 25 iterations 8.1 h, with warm start
  and scoring about 8.5 h.
- Evaluation after the run (done, below): metrics.json scores and final DF; the comparison figures and
  `evaluation/inverse_evaluate.py` on all five proximal runs (POUnet -1..1, POUnet -100..100,
  nested, single hash grid, nested with the penalty) into
  `comparisons/inverse_nested_sqgrad_20261129/`. `inverse_figures.STYLE` gives the new run
  slot 5 (magenta) and the nested label "no penalty"; five runs in this order pass the palette
  check on adjacent pairs (two nested runs alone, aqua and magenta, would be 6.1 apart for
  deutan, below the 8 target).
- Queue (2026-11-29): the whole-series run -> `results/inverse_full_20261129_proximal_nested_sqgrad`,
  detached (setsid + nohup + `caffeinate -is`), started after the window check only if that
  check finishes; laptop on AC power with the lid open (the user's task).
- Whole-series run (code a088f97; 16:53 -> 01:25, training 29,306 s = 8.14 h; model.pt not
  committed). Complete, no errors. The warm start matches the nested run's: on the 151 monitor
  frames DF 1.2063 against 1.2088 and truth RRMSE 40.30% against 40.32%. Outer iterations took
  1,139 s on average on AC power (nested without the penalty 1,100 s; estimate 1,160 s);
  outers 17-20 ran on battery (the charger was unplugged 21:55-23:10) and took 1,213-1,425 s.
- Scores of the five proximal runs (all 14,401 frames; DF = final all-frame data fidelity;
  SSIM over (y, x, t) with data range 1 and with ProxNF's range, the reconstruction's
  max - min; curve RRMSE at the fixed core / shell / artery pixels and the lesion LAC RRMSE of
  the whole lesion / shell / core, METRICS.md 3.8 and 3.6; activity = fixed-mask activity
  curve RRMSE from metrics.json; `comparisons/inverse_nested_sqgrad_20261129/eval/`):

  | Run | DF | RRMSE | PSNR | SSIM (range 1) | SSIM (ProxNF range) | Pixels core / shell / artery | Lesion LAC whole / shell / core | Activity |
  |---|---:|---:|---:|---:|---:|---|---|---:|
  | POUnet, time -1..1, sq. gradient 1e4 | 1.229 | 49.2% | 41.34 dB | 0.9711 | 0.863 | 4.7 / 19.2 / 55.5% | 11.4 / 19.0 / 8.7% | 2.66% |
  | POUnet, time -100..100, sq. gradient 1e4 | 1.229 | 47.5% | 41.65 dB | 0.9761 | 0.893 | 8.4 / 19.0 / 55.5% | 11.9 / 18.8 / 11.3% | 2.70% |
  | nested, no penalty | **1.126** | **36.6%** | **43.92 dB** | **0.9846** | **0.964** | **2.6 / 5.8 / 4.2%** | **5.1 / 7.2 / 2.5%** | **2.38%** |
  | single hash grid, no penalty | 1.237 | 47.4% | 41.67 dB | 0.9716 | 0.925 | 9.8 / 20.2 / 38.5% | 8.6 / 15.4 / 8.5% | 2.57% |
  | nested, sq. gradient 1e4 | 1.212 | 46.5% | 41.82 dB | 0.9774 | 0.900 | 3.3 / 14.0 / 49.4% | 10.3 / 16.9 / 7.4% | 2.41% |

  The four earlier runs score exactly as in `comparisons/inverse_eval_20261127/`, and the
  renders of the figures match every run's saved per-frame RRMSE (largest difference 8.4e-6).
- Observations (facts of these runs):
  - The penalty costs nested 10.0 points of RRMSE (36.6% -> 46.5%), 2.1 dB of PSNR and every
    other score. On the monitor frames the truth RRMSE rises at every outer iteration, from the
    warm start's 40.3% (its lowest) to 46.6%, while R falls 6.2 times (3.09e-5 -> 4.96e-6) and
    DF stays at 1.17-1.21 (1.175 after outer 1, 1.208 at the end). Without the penalty DF falls
    to 1.111 and the RRMSE to 36.5% on the same frames. Proximal POUnet with this weight shows
    the same rise (40.4% -> 47.1%).
  - With the same objective as proximal POUnet, nested with the penalty is better than both
    POUnet runs on every score in the table, by small margins on the image scores (RRMSE 46.5%
    against 47.5% and 49.2%, PSNR +0.18 dB, SSIM range 1 +0.0013) and larger ones at the core and
    shell pixels (3.3% / 14.0% against 4.7-8.4% / 19.0-19.2%). At the artery pixel all three
    penalized runs are 49-56% (the small artery is smoothed away; nested without the penalty
    4.2%). The single hash grid without a penalty beats it on the artery pixel, the whole-lesion
    and shell LACs and the ProxNF-range SSIM, and loses on the other scores.
  - The same objective, evaluated on the 151 monitor frames at the end, is lower for POUnet
    than for nested (0.6455 and 0.6469 against 0.6538: the same DF, 1.209 / 1.213 against
    1.208, and R 4.1e-6 against 5.0e-6), while nested's truth RRMSE is lower. The objective with
    this weight does not rank the reconstructions by their truth error.
  - Not tested: whether a smaller weight would help nested (the discrepancy rule cannot choose
    one, see above; a weight chosen with the truth would break the protocol). No setting was
    changed after the result.

### Proximal POUnet without a penalty (2026-11-30): done, RRMSE 41.3% against 49.2% with it

Asked by the user after the nested result: is POUnet without R worth comparing? Three of the
four representation x penalty cells were done (POUnet with squared gradient 1e4: 47.5% /
49.2%; nested with it: 46.5%; nested without: 36.6%). The missing cell separates the two
effects in nested's 10-point gain from dropping the penalty: the penalty itself, or the
representation. An ablation outside ProxNF's protocol (ProxNF always uses the penalty); weight
0 is not chosen by the discrepancy rule, the same footing as nested without a penalty. Agreed
by the user ("跑，先做 window 检查").
- Settings: `experiments/inverse/full_proximal_pou_time1_nopenalty.json` = the ProxNF baseline
  `full_proximal_pou_time1.json` (125 outer x (CG + 100 psi steps), 20 partitions, time
  -1..1, the same warm start) with `"regularizer": {"type": "none", "weight": 0}`. No code
  change: with weight 0 the CG step solves C G = Z^T Psi, the per-pixel least-squares
  projection onto psi.
- Window check (`experiments/inverse/window_proximal_pou_nopenalty.json`, check B's inputs
  without the penalty -> `results/inverse_window_check_20261130_pou_nopenalty/`): a path check
  next to check B's weight grid, not used to choose anything. Done (code e401212, 343 s; B
  495 s; model.pt not committed):

  | Window check | DF warm start -> final | Truth RRMSE warm start -> final (lowest) | PSNR | SSIM | Activity-curve RRMSE |
  |---|---|---|---:|---:|---:|
  | B, w = 200 | 1.051 -> 0.635 | 48.6% -> 54.2% (48.0%) | 38.60 dB | 0.903 | 0.95% |
  | B, w = 1e3 | 1.051 -> 0.815 | 48.6% -> 46.5% (46.1%) | 39.94 dB | 0.944 | 1.24% |
  | B, w = 3e3 | 1.051 -> 0.971 | 48.6% -> 46.1% (45.4%) | 40.01 dB | 0.956 | 1.48% |
  | B, w = 1e4 (chosen) | 1.051 -> 1.132 | 48.6% -> 49.5% (46.1%) | 39.39 dB | 0.952 | 1.66% |
  | no penalty | 1.051 -> 0.554 | 48.6% -> 63.8% (48.3%) | 37.18 dB | 0.856 | 0.82% |

  The warm start is identical to B's (DF 1.0513, truth RRMSE 48.6%). Without the penalty POUnet
  fits the noise on the window: DF falls below 1 after outer 1 (0.985) and keeps falling to
  0.554, and the truth RRMSE rises from 48.3% (outer 3) to 63.8%, continuing the trend of B's
  smallest weight. CG takes 9 iterations at every outer step (B at 1e4: 12-16).
- Not predicted by the window: there POUnet has more unknowns than data (615,040 coefficients
  for 530,010 measurements), on the whole series about 38 times fewer (1,312,140 parameters
  for 50,547,510 measurements), and proximal POUnet with 1e4 ends at DF 1.229 there.
- Figures: six runs; `inverse_figures.STYLE` gives this run categorical slot 6 (green
  #008300). In the plotted order the palette passes the check on adjacent pairs (worst CVD
  Delta E 9.1, protan; normal 19.6); on all pairs it fails (green and orange 3.2 for protan;
  magenta and orange 12.9 for normal vision, already so with five runs), so the legend and the
  end labels carry identity.
- Queue (2026-11-30): the whole-series run -> `results/inverse_full_20261130_proximal_pou_time1_nopenalty`
  (code 3f8725c), detached, started 10:31 after the window check; then the six-run figures and
  `inverse_evaluate.py` into a new comparison folder.
- Whole-series run (code 3f8725c; training 3,017 s = 0.84 h, 24.1 s per outer iteration against
  26.8 s with the penalty; CG 9-13 iterations against 13-50; model.pt not committed). Complete,
  no errors. On the 151 monitor frames DF drifts down, 1.164 -> 1.114 (rising at 55 of 125 outer steps), and stays above
  1 (final all-frame DF 1.133); the truth RRMSE falls from 40.4% to its lowest, 39.96% at outer
  34, then rises slowly to 41.15%.
- Scores of the four representation x penalty cells (same columns as the table in the
  previous section, which also has the other two runs;
  `comparisons/inverse_pou_nopenalty_20261130/eval/`):

  | Run | DF | RRMSE | PSNR | SSIM (range 1) | SSIM (ProxNF range) | Pixels core / shell / artery | Lesion LAC whole / shell / core | Activity |
  |---|---:|---:|---:|---:|---:|---|---|---:|
  | POUnet, time -1..1, sq. gradient 1e4 | 1.229 | 49.2% | 41.34 dB | 0.9711 | 0.863 | 4.7 / 19.2 / 55.5% | 11.4 / 19.0 / 8.7% | 2.66% |
  | POUnet, time -1..1, no penalty | 1.133 | 41.3% | 42.87 dB | 0.9750 | 0.949 | 6.0 / 9.2 / 6.3% | 5.14 / **7.07** / 3.7% | **2.35%** |
  | nested, sq. gradient 1e4 | 1.212 | 46.5% | 41.82 dB | 0.9774 | 0.900 | 3.3 / 14.0 / 49.4% | 10.3 / 16.9 / 7.4% | 2.41% |
  | nested, no penalty | **1.126** | **36.6%** | **43.92 dB** | **0.9846** | **0.964** | **2.6 / 5.8 / 4.2%** | **5.05** / 7.23 / **2.5%** | 2.38% |

  The five earlier runs score exactly as in `comparisons/inverse_nested_sqgrad_20261129/eval/`,
  and the figures' renders match every run's saved per-frame RRMSE (largest difference 8.4e-6).
- Observations (facts of these runs):
  - The 12.7-point RRMSE gap between the ProxNF baseline (49.2%) and nested without a penalty
    (36.6%) splits into 8.0 points from dropping the penalty (POUnet 49.2% -> 41.3%) and 4.7
    points from the representation (POUnet 41.3% -> nested 36.6%, both without). With the
    penalty the representation is worth 2.7 points (49.2% -> 46.5%). The penalty costs POUnet
    8.0 points and nested 10.0.
  - Without a penalty nested is better than POUnet on every score except the lesion-shell LAC
    (7.23% against 7.07%) and the activity curve (2.38% against 2.35%), both close.
  - Without a penalty POUnet's DF stays above 1 on the whole series, unlike on the window
    (0.554), as the data-to-parameter ratio suggested.
  - The SSIM with data range 1 ranks POUnet without a penalty (0.9750) below nested with the
    penalty (0.9774) and POUnet -100..100 with it (0.9761), although its RRMSE is 5-6 points
    lower; ProxNF's range ranks it second of six (0.949).
  - The time edges are worse without the penalty: per-frame RRMSE 48.6% over the last
    revolution (72 frames) against 42.3% over the 1,368 frames before, 54.6-56.4% over the last 10
    frames, and 47.5% over the first revolution against 42.7% over the next 1,368 frames (with
    the penalty 50.4% / 50.2% and 52.0% / 50.8%; nested without 37.3% / 36.7% and 38.4% / 38.1%).
    Psi's partitions at the ends of -1..1 are a possible cause; not tested.
  - Not tested: weights between 0 and 1e4 for either model. No setting was changed after the
    result.
- `inverse_figures.py` layout for six runs (presentation only, numbers unchanged): the legend
  wraps at four entries per row and the frame figure's row labels are wrapped by hand (long
  labels ran into the next row's; the five-run frame figure in
  `comparisons/inverse_nested_sqgrad_20261129/` has this overlap and was left as committed).
- Pair figures (2026-12-01, asked by the user: curves and images for "POUnet and nested with
  the penalty" and "both without"): `comparisons/inverse_pou_vs_nested_20261201/`, POUnet
  time -1..1 in both pairs, one colour per model (POUnet blue, nested orange) and one shared
  signed-error range (0.0286) in both frame figures, plus `inverse_evaluate.py` per pair for
  the pixel and lesion curves. Presentation options added, numbers unchanged:
  `inverse_figures.py --labels / --colors / --error-max` (it prints its default error range),
  `inverse_evaluate.py --colors`, and the frame figure's top margin fixed at 0.8 inch (the
  title ran into the column headings with two runs).
- Window curves (2026-12-01, agreed with the user: window -36 to 150 s, pixel curves and
  lesion LACs, with a window curve RRMSE, METRICS.md 3.9; `evaluation/inverse_window_curves.py`
  from each pair's saved evaluation, 3,721 frames; the whole-series check reproduces the saved
  scores to 6e-17). Curve RRMSE, whole series / window:

  | Curve | POUnet, 1e4 | nested, 1e4 | POUnet, no penalty | nested, no penalty |
  |---|---|---|---|---|
  | core pixel | 4.7 / 5.5% | **3.3 / 3.1%** | 6.0 / 6.2% | **2.6 / 3.2%** |
  | shell pixel | 19.2 / 18.9% | **14.0 / 13.0%** | 9.2 / **6.3%** | **5.8** / 7.5% |
  | artery pixel | 55.5 / 55.3% | **49.4 / 48.3%** | 6.3 / **6.1%** | **4.2** / 7.9% |
  | lesion LAC, whole | 11.4 / 12.1% | **10.3 / 10.2%** | 5.14 / 5.88% | **5.05 / 5.18%** |
  | lesion LAC, shell | 19.0 / 19.5% | **16.9 / 16.9%** | **7.07** / 7.74% | 7.23 / **7.59%** |
  | lesion LAC, core | 8.7 / 8.8% | **7.4 / 8.8%** | 3.7 / 4.5% | **2.5 / 3.4%** |

  (bold: the better of each pair, per column of numbers). With the penalty nested is better on
  all six window scores (core LAC 8.77% against 8.83%, a tie). Without, nested is better on
  the core pixel and the three lesion LACs in the window, POUnet on the shell pixel (nested
  sits about 0.002 above the truth before injection) and the artery pixel (neither follows the
  artery's rise at 13 s and dip at 45 s; nested rises by about 0.01 during the wash-in).
  POUnet's curves oscillate smoothly around the truth in both pairs (core pixel, artery after
  100 s); nested's carry finer, frame-to-frame noise.
- Why nested's artery curve goes the wrong way in the wash-in (2026-12-03, asked by the user;
  `evaluation/inverse_pixel_components.py` on the no-penalty pair's evaluation ->
  `comparisons/inverse_pou_vs_nested_20261201/no_penalty_artery_components.{json,log}`; the
  model at the pixel reproduces the saved curve to 3e-7). Truth at the artery pixel (129, 148):
  0.103 raw p0 before injection, about 25 times the tissue around it, in a 4 x 4 pixel vessel;
  -6.1e-3 at 40-50 s against before injection (-6%). Nested: +11.2e-3 (change correlation with
  the truth's over -36..150 s: -0.35). POUnet without a penalty: -2.8e-3 (+0.66).
  - Not the rank: the truth curve written with nested's own three a_k(t) (least squares over
    -36..150 s) has RRMSE 0.96% there and 0.76% over the series, against nested's 7.9% / 4.2%.
  - Not the motion: |u| at the pixel stays below 0.34 pixel with no drift after injection, so
    the weights b_k(r + u) vary by less than 0.7% over time.
  - The weights: nested's learned a_k have no constant curve (a_1 0.131 before injection ->
    0.002 at 40-50 s, a_3 0.047 -> 0.203, a_2 small), so a nearly constant pixel is a
    cancellation of two large changes. At the artery the truth needs b = (0.676, 0.357, 0.571)
    raw p0 and nested has (0.621, 0.259, 0.622), b_1 8% low and b_3 9% high: before injection
    the two errors cancel (level 101.4e-3 against 103.4e-3), but in the wash-in they add
    (component changes needed -86.8 / -8.9 / +89.2e-3, nested -79.7 / -6.5 / +97.3e-3), so
    -6.1e-3 becomes +11.2e-3. The truth's change is about 7% of either large term, so a split
    error above that can flip its sign. The data constrain the artery's level strongly (it is
    25 times brighter than tissue) and the split between components 1 and 3 only through that
    6% change.
  - POUnet's psi sum to 1, so equal coefficients give a constant and a common coefficient error
    is a level offset (+5.5e-3 here), not a time course.
  - Not tested: why the split is off by about 9% at the artery (candidates: the small vessel,
    blurred by both models; shared hash parameters; 10 views per frame), and whether an explicit
    constant component or normalized a_k would remove the effect.

### Artery pixel diagnosis and artery segment points (2026-12-07/08)

Raised by the user (2026-12-07): the advisor said a pixel truly in the artery should not have a
curve below its pre-injection brightness, but the artery pixel of METRICS.md 3.8 (row 129,
col 148) dips about 6% at the AIF peak. Diagnosis on the truth only (scratch analyses, scripts
not kept in the repo; z = 100 slice file):
- The pixel is in the artery: indicator 1 at all 200 phases, pre-injection p0 0.10 (about 25
  times the tissue around it). The 3.8 rule (inside at every phase, deepest) has 8 candidates,
  all in this one vessel, the only artery segment of the slice wide enough; it lies 7.7 mm below
  the body outline.
- Its truth, relative to the same phase before injection: +2.4% at most (15 s), 0.940 at
  42-44 s (the AIF peak), about 1.02 after 100 s. Rise and washout agree within about 0.01 at
  equal contrast levels of the shallow arteries (no hysteresis), so it is not a delayed or venous
  curve.
- Enhancement at 42-44 s against the same phase before injection, tissue outside the artery
  and lesion, median per 1 mm of depth: 1.92 (0-1 mm), 1.79, 1.65, 1.53, 1.41, 1.31 (5-6 mm),
  1.20, 1.10 (7-8 mm), 1.08, 1.01, 0.91 (10-11 mm), 0.90 (11-12 mm). Shallow arteries (2-3 mm)
  rise 1.5-1.7 times and peak at 42-44 s.
- The phantom's generator (precise-lab/dce-moby4d, `pipeline2/run_optical_model.py`, read as
  data) recomputes the fluence for each frame by a diffusion solve with that frame's mu_a(t) and
  stores p0 = mu_a * fluence, the light entering from 20 slits around the body. As contrast
  raises mu_a everywhere, less light reaches depth; below about 9 mm the fluence drop outweighs
  the local rise of mu_a. This explanation is inferred: the file stores only p0, so mu_a(t) and
  the fluence at the pixel were not separated.
- So the advisor's criterion holds for mu_a (concentration) and for p0 near the surface, not for
  p0 at depth in this phantom.
- Why F (129, 148) in particular dips (2026-12-08, the user: "就是F不太对"). In the generator
  (`moby/femPhantom.py`, `moby/pkModel.py`, read as data) an artery voxel has
  mu_a(t) = alpha + beta * AIF(t) (blood fraction 1, ICG; AIF 0 before 0 s, peak 1.18e-5 M at
  43 s), so mu_a at F rises with the AIF. Fluence-free check: tissue 2-4 px outside each
  vessel shares the pixel's fluence (diffusion length about 5 mm), so pixel / ring enhancement
  at 40-50 s is about mu_a(artery) / mu_a(tissue). It is 0.98-1.04 at A-E and G and 0.937 at F;
  the ring around F itself is at 1.004 (the deep fluence drop). Inside F's vessel (4 x 4 px,
  the widest artery of the slice, all 8 pixels wholly inside at every phase) the enhancement
  falls across the vessel away from the surface: column 149 (nearer the surface) 1.00-1.02,
  column 148 0.94-0.96, column 147 0.92-0.94, 6-8% over 0.3 mm where tissue changes about 1.5%.
  The column-149 pixels never fall below their pre-injection level (200-frame mean at least
  1.001). Inferred: the vessel shadows its own far side, more so as its blood absorption
  doubles, and the 3.8 rule (deepest inside) picks a pixel in that shadow. Even the near side
  stays flat (1.00-1.05), so no pixel of this vessel gives an AIF-like curve.

Artery segment points (2026-12-08). The user chose to use all seven artery segments of the slice
("都用上"), one fixed pixel each, and asked for the time-activity curves of POUnet against
ComposedHash (nested) at all of them. Rule in METRICS.md 3.10 (highest mean indicator per
segment; names A-G by depth); the 3.8 artery pixel stays the recorded artery score and is F.
Tool `evaluation/inverse_artery_points.py` (renders each run at the seven pixels only, 1-3 s per
run; tests `tests/test_inverse_artery_points.py`), output
`comparisons/inverse_artery_points_20261208/`. Check: at F both pairs reproduce the saved
`inverse_evaluate` curves exactly (relative difference 0; truth 3e-8).

| Point | (row, col) | Depth | Mean indicator | Wholly inside | Truth 40-50 s / before (same phase) |
|---|---|---:|---:|---:|---:|
| A | (56, 87) | 2.5 mm | 0.15 | 0/200 | 1.64 |
| B | (196, 94) | 3.0 mm | 0.69 | 129/200 | 1.52 |
| C | (162, 60) | 3.4 mm | 0.32 | 39/200 | 1.59 |
| D | (109, 170) | 4.4 mm | 0.16 | 0/200 | 1.44 |
| E | (112, 165) | 5.2 mm | 0.75 | 92/200 | 1.37 |
| F | (129, 148) | 7.7 mm | 1.00 | 200/200 | 0.94 |
| G | (117, 145) | 8.3 mm | 0.72 | 68/200 | 1.01 |

Curve RRMSE, whole series / -36 to 150 s (bold: the better of each pair):

| Point | POUnet, 1e4 | nested, 1e4 | POUnet, no penalty | nested, no penalty |
|---|---|---|---|---|
| A | 85.8 / 85.9% | **85.5 / 85.5%** | 72.1 / 72.2% | **69.1 / 69.9%** |
| B | 77.5 / 77.4% | **73.5 / 73.7%** | 52.8 / 52.7% | **48.1 / 48.4%** |
| C | 92.6 / 92.6% | **91.7 / 91.7%** | 79.2 / 79.2% | **77.3 / 78.0%** |
| D | 81.6 / 81.6% | **80.8 / 80.6%** | **59.6 / 59.4%** | 62.0 / 62.4% |
| E | 91.4 / 91.4% | **90.8 / 90.7%** | **50.5 / 50.6%** | 59.3 / 59.8% |
| F | 55.5 / 55.3% | **49.4 / 48.3%** | 6.3 / **6.1%** | **4.2** / 7.9% |
| G | 85.4 / 85.6% | **84.5 / 84.1%** | **37.0 / 36.5%** | 45.7 / 44.4% |

Observations (facts of these runs):
- At A-E and G the truth swings with each breath between tissue and vessel level (for B 0.008
  to 0.226 raw p0 before injection), because the 1-2 pixel vessels move in and out of the fixed
  pixel. The motion repeats every 50 frames (2.5 s, one breath; the 200 phases hold four nearly
  identical breaths): B's vessel centroid moves between columns 91.6 and 95.0 and rows 195.4 and
  196.9 in each breath, and B is outside it for about 15 of the 50 frames. Neither model follows this swing at any of these pixels; both reconstruct a level
  between the two. The truth's own mean over one 200-phase cycle (four breaths), as a reconstruction, would score
  70.5 / 51.9 / 75.8 / 56.1 / 35.5 / 27.5% at A / B / C / D / E / G (F 0.4%), so most of the
  37-93% RRMSE there is the missing breathing swing and the vessels' lowered level, not the time
  course.
- The relative time course is reproduced at the shallow pixels: mean over 40-50 s divided by the
  pre-injection mean, truth / POUnet / nested without a penalty: A 1.70 / 1.68 / 1.53, B 1.52 /
  1.47 / 1.44, C 1.64 / 1.57 / 1.43, D 1.45 / 1.42 / 1.44, E 1.37 / 1.38 / 1.31; with the
  penalty: A 1.70 / 1.73 / 1.70, B 1.52 / 1.53 / 1.45, C 1.64 / 1.65 / 1.58, D 1.45 / 1.56 / 1.55,
  E 1.37 / 1.45 / 1.38. Both models rise and peak with the truth (about 43 s).
- At the deep pixels nested rises where the truth does not: F 0.94 truth against 0.97 POUnet and
  1.11 nested (no penalty), 1.00 and 1.09 (penalty); G 1.01 against 1.05 and 1.19, 1.09 and 1.13
  (the 2026-12-03 diagnosis at F).
- Pre-injection mean level against the truth's at A-E and G: with the squared-gradient penalty
  10-37% for both models (B 0.33 POUnet / 0.37 nested, E 0.10 / 0.11), so the penalty nearly
  removes these vessels; without it 61-91% for POUnet and 48-83% for nested. At F: 0.44 / 0.48
  with the penalty, 1.05 / 0.98 without.
- Not done: replacing the 3.8 artery pixel in `inverse_evaluate.py`; a motion-following
  (partial-volume weighted) artery curve per segment, which would remove the breathing swing at
  A-E and G; the bright vessels without an artery indicator (e.g. row 118, col 138, 16 pixels),
  probably veins, are not evaluated.

### Penalty tuning by Morozov's discrepancy principle (2026-12-08): plan agreed, POUnet convergence check done

Asked by the user: tune the penalty (and the other hyperparameters) for a fair comparison. The
advisor suggested Morozov's discrepancy principle, the rule of both of Lozenski's papers (ProxNF,
arXiv 2403.03860 v3, Section IV-C: "Regularization weights for all reconstructions were chosen
using Morozov's discrepancy principle"; no weight values are given, and the other
hyperparameters are stated without a selection rule). The truth stays out of every choice.
- Why it cannot be applied to the existing runs: on the whole series every run ends above DF 1
  (POUnet 1e4 1.229, nested 1e4 1.212, POUnet 0 1.133, nested 0 1.126), so the rule would pick
  w = 0 from any grid; 1e4 was chosen on the window (check B; the DF = 1 crossing lies between
  3e3 and 1e4) and does not meet the rule on the whole series. The rule also needs each weight
  solved to convergence.
- Convergence in the saved records (`loss.csv`, `inner_loss.csv`): both no-penalty runs still
  lower DF at their last outer iteration (nested about 0.0015 per iteration, POUnet about
  0.0002); nested's monitor RRMSE still falls (36.5%), POUnet's rises after outer 31 (40.0% to
  41.2%) while its DF is still 1.14. The 1e4 runs' objectives have flattened (POUnet 0.651 to
  0.647 over outer 62-125) while their DF rises. Within each outer iteration POUnet's 100 psi
  steps (rate 1e-5, 10^4 points) change the inner loss by less than 1% (mean of the last tenth
  over the first: 0.99-1.01), so psi barely moves and only C (CG) changes; nested's 300 inner
  steps lower it by 20-30% in their first half, then flatten. The ProxNF paper's text gives
  10,000 psi iterations of 10^5 points per outer step; our runs follow its public code (100 of
  10^4, recorded above as ambiguous).
- Plan agreed (2026-12-08):
  1. Local convergence checks without a penalty, POUnet first (only psi's inner steps change),
     then nested (settings still to be agreed). Judged without the truth: final DF (= 2J at
     w = 0), its trend, and the inner loss within each outer step; truth RRMSE is monitored only.
  2. The solver settings found there are then fixed per model, and Morozov runs on Vista: a
     log-spaced weight grid per model, each weight from the same warm start and solved to
     convergence, the weight where DF crosses 1 (interpolated), and a final run at that weight.
     If DF at w = 0 stays above 1 after convergence, the rule gives w = 0. The same rule is to be
     used later in 3D.
  3. Main comparison: each model at its own Morozov weight; the same-weight pairs (1e4 and 0)
     stay as ablations.
- POUnet convergence check (done): `experiments/inverse/full_proximal_pou_time1_nopenalty_psi{1000,10000}.json`
  (commit 523ce85) are `full_proximal_pou_time1_nopenalty.json` with 1,000 and 10,000 psi steps
  per outer iteration (125 outer iterations, batch 10^4, rate 1e-5, the same warm start). On MPS
  one psi step takes 8.8 ms at 10^4 points and 106 ms at 10^5 (the paper's 10,000 x 10^5 would
  take about 37 h), so about 1.1 h and 3.9 h. Started 2026-12-08 14:36 CST, one after the other,
  detached; outputs `results/inverse_full_20261208_proximal_pou_time1_nopenalty_psi{1000,10000}/`
  (`inner_loss.csv` committed gzipped, 1.8 MB and 18 MB; no `model.pt`).
  - 1,000 psi steps: done (1.20 h, 14:36-15:51). Final all-frame DF 1.103 against 1.133 with 100
    steps; all-frame RRMSE 42.0% against 41.3%, SSIM 0.974. DF before the outer iteration at
    outer 25 / 50 / 100 / 125: 1.168 / 1.146 / 1.116 / 1.105 (100 steps: 1.171 / 1.158 / 1.141 /
    1.133). Monitor truth RRMSE lowest 40.0% at outer 25, 42.2% at the end (100 steps: 40.0% at
    outer 34, 41.2%). More psi steps fit the data better while DF is still above 1 and the truth
    error rises further.
  - 10,000 psi steps: done (5.81 h, 15:51-21:42; 167 s per outer iteration, not the estimated
    3.9 h). Final all-frame DF 1.084; all-frame RRMSE 42.8%, SSIM 0.972. DF before the outer
    iteration at outer 25 / 50 / 100 / 125: 1.164 / 1.130 / 1.092 / 1.088. Monitor truth RRMSE
    lowest 40.0% at outer 21, 42.9% at the end.
  - Reading of the three runs (100 / 1,000 / 10,000 psi steps, judged without the truth):
    - Final all-frame DF 1.133 / 1.103 / 1.084: more psi steps fit the data better at the same
      number of outer iterations; none reaches DF 1.
    - Not converged: DF before the step zigzags between odd and even outer iterations (about
      0.003; it rises in 52 / 42 / 47 of 124 steps for 100 / 1,000 / 10,000), and its low points
      still fall over outer 100-124 by 2.4e-4 / 4.9e-4 / 3.0e-4 per iteration.
    - The inner loss within an outer iteration stays flat at every setting: the mean of the last
      tenth over the first is 0.96-1.03 over all outer iterations (100 / 1,000 / 10,000 steps:
      0.96-1.02 / 0.98-1.03 / 0.99-1.01). In the 10,000-step run the 100-step block means of one
      outer iteration differ by 1.6% (median); mostly from outer 88 on, single steps jump to up to
      5 times the outer iteration's mean and are back at the next step (27 of 125 outer
      iterations, the first at 74, have block means more than 5% apart; cause not examined). So the inner loss does not show whether
      psi has converged; the first-batch and last-batch values in `loss.csv` (one batch of 10^4
      points each) differ by up to 10-24% without a trend.
    - Monitored only: the truth RRMSE is lowest (40.0%) at outer 21-34 in all three runs and
      then rises, faster with more psi steps, while DF is still above 1.
  - Not decided: whether POUnet's solver settings for the Morozov sweeps are 1,000 or 10,000
    psi steps or more outer iterations; none of the three runs is at convergence.
- Nested convergence check with every frame per outer iteration (100 outer iterations,
  `experiments/inverse/full_proximal_nested_outer100.json`, commit 2d4190a, about 31 h): queued,
  then cancelled before it started (2026-12-08 15:40) when the user chose to try frame subsets
  first. The config stays for later.
- Frame subsets (asked by the user 2026-12-08, as the ProxNF paper; nested spends about 1,040 of
  its 1,100 s per outer iteration rendering all 14,401 frames for the gradient step). Chosen by
  the user: J of K frames drawn anew every outer iteration without replacement (the paper's text;
  the code cycles nB fixed subsets), and ProxNF's code for the other frames (gradient zero there,
  the model before the iteration as their proximal target). `inverse.frames_per_outer`, commit
  29c2f47 (inverse/proximal.py docstring); refused with a penalty until the weight rule per outer
  iteration is decided (the code divides its weight by nB). Validated: 238 tests pass (6 new or
  extended); with every frame the new code gives HEAD's histories exactly (nested; POUnet with CG
  and a penalty), and the final nested parameters differ by at most 3e-11, as two runs of HEAD do
  (CPU hash-table backward).
  - Queued after the POUnet check (only if it ends cleanly): a window check, check C's inputs with
    J = 38 of 151 frames and 100 outer iterations (`experiments/inverse/window_proximal_nested_subsets.json`,
    25 passes over the frames as check C's 25 outer iterations), then, only if it ends cleanly, the
    whole series with J = 3,600 of 14,401 and 100 outer iterations (`full_proximal_nested_subsets.json`,
    25 passes as `inverse_full_20261119_proximal_nested`; estimated 8-9 h). Both keep 300 inner steps
    per outer iteration, so they take 4 times the inner steps per pass (about 9 s per outer
    iteration). To compare: DF against passes with the full-frame runs, and the final all-frame DF.
    Outputs `results/inverse_window_check_20261208_nested_subsets/`,
    `results/inverse_full_20261208_proximal_nested_subsets/`.
  - Window check: done (51 min, 21:43-22:34, exit 0). Monitor DF (all 151 frames) after the
    outer iteration, check C (every frame) against the subset run at equal passes over the
    frames (C outer p, subset outer 4p):

    | Passes | 1 | 5 | 10 | 15 | 20 | 25 |
    |---|---|---|---|---|---|---|
    | Check C, DF | 1.178 | 1.128 | 1.095 | 1.065 | 1.039 | 1.024 |
    | Subsets, DF | 1.168 | 1.077 | 1.023 | 0.980 | 0.944 | 0.907 |
    | Check C, monitor RRMSE | 45.0% | 44.4% | 44.0% | 43.8% | 43.7% | 43.6% |
    | Subsets, monitor RRMSE | 44.9% | 44.3% | 44.1% | 44.0% | 44.4% | 45.2% |

    - Final all-frame DF 0.907 against 1.024; all-frame RRMSE 45.2% against 43.6%, SSIM 0.947
      against 0.957. The subset run falls below DF 1 at outer 51 (12.75 passes) and keeps
      falling; its monitor RRMSE is lowest (43.9%) at outer 62 and rises after it (check C:
      lowest 43.6% at outer 19, 43.6% at the end).
    - At equal passes the subset run has 4 times the inner steps. At equal inner steps (subset
      outer 25, 6.25 passes, against C outer 25) its DF is 1.063 against 1.024.
    - Training time: 2,918 s against 780 s. On the window rendering is cheap and the inner steps
      dominate (100 x 300 against 25 x 300).
    - Each frame was drawn 9 to 36 times in 100 outer iterations (mean 25.2;
      `outer_frames.npy`).
    - The warm start's NF fit is not bitwise the same as check C's (fit MSE at step 1,000 2.146e-5
      against 2.133e-5; cause not examined), so the two runs start at DF 1.226 and 1.235.
    - For Morozov: without a penalty, the nested model reaches DF below 1 on the window, so a
      crossing exists there; whether it does on the whole series is open.
  - Whole series: done (7.78 h, 2026-12-08 22:34 to 2026-12-09 06:42, exit 0; 280 s per outer
    iteration). Against `inverse_full_20261119_proximal_nested` (every frame, 25 outer
    iterations, no penalty) at equal passes (outer p against subset outer 4p), monitor DF and
    monitor truth RRMSE (151 frames spread over the series):

    | Passes | 0 | 1 | 5 | 10 | 15 | 20 | 25 |
    |---|---|---|---|---|---|---|---|
    | Every frame, DF | 1.209 | 1.175 | 1.163 | 1.139 | 1.128 | 1.119 | 1.111 |
    | Subsets, DF | 1.203 | 1.152 | 1.128 | 1.107 | 1.088 | 1.073 | 1.063 |
    | Every frame, monitor RRMSE | 40.3% | 40.1% | 39.5% | 38.8% | 38.0% | 37.3% | 36.5% |
    | Subsets, monitor RRMSE | 40.3% | 40.1% | 39.5% | 38.4% | 36.9% | 35.2% | 34.0% |

    - Final all-frame DF 1.066 against 1.126; all-frame RRMSE 33.9% against 36.6%, SSIM 0.988
      against 0.985, PSNR 44.6 against 43.9 dB. Training time 28,023 s against 28,035 s: a pass
      costs the same (rendering a quarter of the frames 4 times), the subset run does 4 times
      the inner steps per pass.
    - At equal inner steps (subset outer 25, 6.25 passes) its DF is 1.123 against 1.111, as on
      the window: per inner step every frame is better, per pass and per second subsets are.
    - Not converged: monitor DF still falls by about 0.002 per pass at the end (means of
      outer 77-80 and 97-100: 1.073, 1.063; every frame over passes 20-25: 0.0017), and DF is
      still above 1. Monitor RRMSE is lowest at the last outer iteration in both runs.
    - Unlike the window, the truth error does not rise: on the window it rose only after DF
      fell below 1, which the whole series has not reached.
    - Each frame was drawn 10 to 42 times (mean 25.0, none missed). Start DF 1.203 against
      1.209: the warm start's NF fit again differs slightly between runs.
  - POUnet runs at equal time (monitor DF, mean of two consecutive outer iterations): at
    3,000 s, 100 / 1,000 / 10,000 psi steps reach 1.115 (outer 124) / 1.103 (outer 87) / 1.147
    (outer 18); at 1,500 s 1.136 / 1.129 / 1.149. Per second, 1,000 psi steps is the best of
    the three.
  - Open, for the user: the outer stopping rule (fixed count, or a tolerance on the smoothed DF
    or objective with a maximum count); whether the convergence checks continue at w = 0 or move
    to a positive weight (with w = 0 the fit can go on into the noise, as on the window); POUnet's
    psi steps (1,000 is the most efficient of the three tried); the weight rule per outer
    iteration if subsets are used with a penalty.

## 3D embedding of the new DCE-MOBY data (2026-12-16): readers, scores and data checks done; p0 and p0_ref of phases 35-38 damaged, left out for now

The user's plan of 2026-12-11 (Overleaf `zeyu_motionIntensityNF`,
`2026_12_11_Plan_3D_Embedding.tex`, commit `f27385e`), agreed on 2026-12-16 as stages A
(code, synthetic tests) and B (data checks on Vista) before any training: the new data
`/work/03453/villa13/vista/proj/dce-mobyx/pipeline2` (p0, p0_ref = the same frames in the
reference configuration, disp = u_i, current and reference indicators per respiratory phase),
the earlier whole-volume and box settings with only the data source changed, and the scores of
eqs. 6-11 (METRICS.md 3.11). Training of the box and the whole volume (stages C, D) waits for
the data checks and the user's choices below.

Data facts read from the h5 headers on the login node (metadata only, 2026-12-16):
- p0 and p0_ref: `p0` (248, 248, 200, 72 or 73) float32, chunks (62, 62, 50, 1), lzf, with the
  old attributes (`resp_phase`, `fov` [[0, 37.2], [0, 37.2], [26.25, 56.25]], `spacing` 0.15 mm,
  `wavelength` 800, `dt`, `num_phases`); `time` float32 per file. So the streamed reader of the
  earlier runs reads the new p0 unchanged.
- disp: `displacement` (248, 248, 200, 3) float32 mm, chunks (31, 31, 25, 1), attribute `phase`.
  The generator (`run_optical_model.py`, read as data) writes it from the displacement function
  on the reference mesh before the mesh moves, with the comment that the components follow the
  old `motion_vectors.h5` layout (stored there as (uy, ux, uz)); the order is fixed by the
  data check below before any motion score.
- indicator: 400 files in one folder, `indicator_XXXXX.h5` (current configuration) and
  `indicator_XXXXX_ref.h5` (reference), datasets artery, liver, tumor, tumor_core (x, y, z).
- `plot_TAC.py` (data folder): the box around the tumor-core centroid is slices int(c - 40) to
  int(c + 40); it does not define artery pieces.
- Five owner-only files `rerun_0030` ... `rerun_0190` are in the folder (not readable); all 200
  phase files of each kind exist, the last written 2026-12-09 21:09.

Links (plan, order of work 1): `$WORK/dce-mobyx-pipeline2/{p0,p0_ref,disp,indicator}` are
symbolic links to the data folders; nothing copied.

Code:
- [phantoms/moby_slice.py](phantoms/moby_slice.py) `find_phases` takes only files named
  `{prefix}_<digits>{suffix}.h5`, so `_ref` files are kept apart (old folders found as before).
- [phantoms/moby_source.py](phantoms/moby_source.py) `SourceFrames(kind="p0_ref")` reads p0_ref
  with the same frame order and region as p0.
- [phantoms/moby_truth.py](phantoms/moby_truth.py): `PhaseDisplacements` (u_i of a region,
  components reordered by `DISPLACEMENT_COMPONENTS`, provisionally (0, 1, 2) until the data
  check), the indicator readers and `reference_points` (eq. 10; artery connectivity 6 or 26 an
  input; ties to the first voxel in C order, counted).
- [evaluation/moby_truth_scores.py](evaluation/moby_truth_scores.py): E_fit, E_mot, E_int and the
  curve scores (eqs. 6-11) from a run's `model.pt`; `score` per process (respiratory phases split
  over processes, each u_i read once) writes partial sums, `merge` combines them (no collective
  call, so the NCCL timeout of the whole-volume run's final gather cannot occur). epsilon and the
  artery connectivity are required inputs.
- [evaluation/moby_truth_checks.py](evaluation/moby_truth_checks.py): the data checks (below).

Validated: [tests/test_moby_truth.py](tests/test_moby_truth.py) (8 tests, fake source folders in
the new layout): current and reference indicator files kept apart; p0_ref frames follow p0's;
displacement crop and component order; pooled nRMSE of any frame split equals the direct value;
the eq. 10 points of a ball, a shell and two rods, and 6- against 26-connected pieces; E_mot is 0
for the exact inverse and 1 for no motion, and displaced points outside the region are counted;
a tiny streamed run (motion branch given random weights) scored by one and by two processes
equals a direct whole-array computation to 1e-6 relative (float32 model) and one another to
1e-12; merge refuses missing or inconsistent partials; the warp check finds the component order
and signs of a known shift.
246 tests pass in this machine's `nf-crt` environment (2026-12-16).

**`p0/p0_00038.h5` does not open (found 2026-12-16).** The first data-check job (1238642, `gg`,
code `0aa1783`) stopped after 8 s: h5py raises "bad object header version number" for this one
file. Opening every file's header and attributes on the login node (metadata only): it is the
only failure among the 200 p0, 200 p0_ref, 200 disp and 400 indicator files. It has the size of
its neighbours (1,446,147,985 bytes, written 2026-12-09 18:05:38, the same second as
`p0_ref/p0_00038_ref.h5`, which opens) and a valid HDF5 signature. Its generator log
(`logs/run_optical_model_0038.log`, 55 KB against 60 KB for phase 37) is owner-only. Only the
data owner can regenerate it. Training reads all 200 phases (the scan opens every file), so the
box and whole-volume runs need it; the truth checks do not (they use phase 0's p0, p0_ref, disp
and the indicators). The checks now open every file first, list the failures, address p0 files
by name instead of through `find_phases` (which opens every file of the folder) and leave
unreadable p0 phases out (a test corrupts one fake p0 file and runs the whole check script).

**Every chunk of every file (job 1238810, `gg`, code `d8ad153`, 2.6 min, 48 processes):**
[evaluation/moby_file_scan.py](evaluation/moby_file_scan.py) reads p0 and p0_ref one entry at a
time and repeats failing reads chunk by chunk; records in
[results/mobyx_file_scan_20261216/](results/mobyx_file_scan_20261216/scan.json).
- p0: `p0_00038.h5` does not open (the root group's object header, bytes 96-111 after the
  superblock, are all zero; good files hold `01 00 01 00 01 00 00 00 18 ...`; the superblock's end
  address equals the file size). `p0_00035/36/37.h5`: 47 entries (15, 17, 15) cannot be read, 88
  chunks fail to decode ("filter returned failure during read").
- p0_ref: `p0_00035/36/37_ref.h5`: 58 entries (19, 22, 17), 115 chunks ("filter returned failure",
  and "wrong B-tree signature" for entry 0 of phases 35 and 36). `p0_00038_ref.h5` reads.
- Silent damage in the entries that do decode: non-finite values (p0 phase 37 entry 33; p0_ref
  phase 37 entry 4), maxima up to 1e38, and body counts that change within a phase file. The
  background is exactly 0 and a phase's geometry is fixed, so a phase file's positive-voxel
  count must be the same in every entry: true in all 196 other phase files of p0, and every
  p0_ref entry outside phases 35-37 has 4,856,793 (the phase-0 body); phases 35-37 break it in
  both kinds. So no entry of p0 or p0_ref of phases 35-38 can be trusted.
- disp (200) and indicator (400): every chunk decodes, no non-finite value, indicators in [0, 1].
- The damaged phases were written 2026-12-09 16:49-18:05, after a 3.5 h gap after phase 34
  (13:20); phase 39 (18:32) is sound. The cause is not visible (the generator's logs are
  owner-only); the folder also holds owner-only files `rerun_0030`, `_0130`, `_0170`, `_0180`,
  `_0190`. Only the data owner can regenerate phases 35-38.

**Data checks (job 1238828, `gg`, code `6fbb7c7`, 37 min; jobs 1238642 and 1238675 stopped at the
damaged files):** [results/mobyx_truth_checks_20261216_rerun/](results/mobyx_truth_checks_20261216_rerun/checks.json)
- Inventory: 14,401 frames, phases 0-199 cycling, 72 or 73 entries per file, t_j = -36 + 0.05 j
  (largest deviation 2.4e-5 s, float32); each readable p0 file has the times and geometry of its
  p0_ref file.
- Reference indicators: all 200 identical, and equal to phase 0's current indicators. Binary (0
  and 1 only; the plan's "partial volume" does not apply). tumor and tumor_core do not overlap
  (tumor is the shell): voxels artery 5,714, liver 174,146, tumor 5,346, tumor_core 1,621.
- Phase 0: p0_ref equals p0 exactly in all 73 entries; u_0 = 0.
- Displacement: four breaths of 50 phases; u = 0 at phases 0 and 50; body RMS at most 0.69 mm
  (phase 130), largest |u| 1.12 mm (component maxima 0.20, 0.65, 0.92 mm). The breaths are not
  exactly identical: several phases have the min and max of the phase before them (e.g. 162 and
  161, 86 and 85, 182 and 181; compared by range only, not voxel by voxel). A phase's p0, p0_ref
  and disp come from one displacement, so they stay consistent.
- Equation 1 (trilinear warp, every second voxel per axis): component order (0, 1, 2) with signs
  (+, +, +) is the best of 48 at phases 25 and 130, both entries (ratio 0.445-0.458; next x
  sign flipped 0.52-0.54; other orders >= 0.71); phases 50 and 100 carry almost no motion (all
  ratios 1.000). At phase 130 the residual is smallest at the nominal size (scale 1.0: 0.436 and
  0.447; 0.9 and 1.1 larger) and 86-91% of the squared residual lies in the body interior (p_ref
  > 0 eroded by 3 voxels; interior ratio 0.43, edge band 0.29). So the convention is fixed
  (`DISPLACEMENT_COMPONENTS` = (0, 1, 2), now confirmed), but p0 warped by u reproduces p_ref only
  to about 44% of the motion-induced difference at this resolution. Interpolation at voxel
  scale is the likely cause (not shown). The scores do not use this warp (E_mot uses u, E_int
  uses p_ref).
- Orientation (run locally, `orientation.json`: the old Vista folder `proj/moby-data` no longer
  exists; old file = the local copy `~/Data/dce-moby/indicator/indicator_00000.h5`): the new
  reference indicators equal the old phase-0 indicators with x and y swapped (Dice 1.000 for all
  four tissues, equal counts; as stored 0.00-0.48). The new lesion over all 200 phases spans x
  174-210, y 107-144, z 79-119, outside the old box (93, 161, 65); the box with x and y swapped,
  start (161, 93, 65), keeps the old margins (low 13, 14, 14; high 14, 12, 9 voxels).
- Background: exactly 0 outside the body; in the phase-0 frames 0, 1600 and 14400 the body is one
  connected part without holes for epsilon <= 1e-5 (4,856,793 voxels, 39.5%); epsilon 1e-3 drops
  1.5-7% of it and leaves holes. In every sound entry (scan) the smallest positive value is at
  least 2.0e-5 of the frame maximum (p0; p0_ref 3.4e-5), so any epsilon below that gives
  B_j = {p_j > 0}. The body has 4.82-4.89 M voxels over the phases (p0).
- Reference points (eq. 10): tumor core (196, 120, 98), 0.60 mm deep, 2 tied voxels; tumor
  shell (185, 118, 98), 0.37 mm, 10 tied. Artery box (plot_TAC): x 156-235, y 80-159, z 57-136
  around the core centroid (196.1, 120.0, 97.8). Pieces: 17 (6-connected) or 16 (26-connected);
  one of 631 voxels (point (193, 91, 77), 0.26 mm), two of 17-18 voxels cut by the box face
  x = 156, and 13-14 of 1-2 voxels: thin vessels sampled as isolated voxels (two diagonal rows,
  z = 80 and z = 119-125), each point 0.15 mm deep.
- p_ref curves at these points ([truth_curves.png](results/mobyx_truth_checks_20261216_rerun/truth_curves.png);
  13 entries of phases 35-37 unreadable, NaN): the tumor curves are smooth; every artery curve
  oscillates with the breath (std of the curve minus its one-breath moving average 0.8-1.5% of
  its mean), and the point at (156, 105, 57) dips below its baseline at the AIF peak (as pixel F
  in 2D). A model whose intensity cannot follow the breath cannot score below the nRMSE of the
  curve's one-breath moving average (scratch analysis of truth_curves.npz, script not kept):
  tumor core 1.2% (window 0.8%), shell 2.7% (1.6%), the 631-voxel artery 9.7% (6.2%), the other
  artery points 11-82% (7-65%).

Open, for the user (asked 2026-12-16): regeneration of phases 35-38 (or training without them);
the box start (161, 93, 65); epsilon (1e-6 gives B_j = {p_j > 0}); which artery pieces get
points (connectivity, a minimum size) and the tie rule (now the first voxel in C order); the
whole-volume run's built-in scoring (about 2.3 h on 64 nodes, RRMSE and the saturated SSIM).
Decided 2026-12-16: wait for the data owner to regenerate phases 35-38 (no training without
them); the user contacts the advisor. Once new files arrive: rescan them
(moby_file_scan), then settle the remaining choices above before the box run.

**Changed the same day (user): go on without phases 35-38 for now.** The damage is reported to
the data owner (message drafted for the user: p0_00038.h5 does not open; phases 35-37 have
frames that cannot be read, in p0 and p0_ref; please regenerate 35-38). Until the new files
arrive, the runs and scores leave all four phases out; they come back afterwards.
- Why whole phases, not only the unreadable entries: the entries of 35-37 that decode are
  also damaged (NaN, maxima up to 1e38, body counts that change within a file; scan above),
  and the `global_maximum` scale would take a 1e38 frame as the data's maximum.
- What is left out: 288 frames (phase 38: 72, 35-37: 72 each; frame j has phase j mod 200),
  2.0% of the 14,401. Every 10 s cycle loses its frames at 35-38 (0.2 s); the same
  respiratory positions recur in phases 85-88, 135-138 and 185-188 of the other breaths.
- Code: `data.excluded_phases` (run.py, [phantoms/moby_source.py](phantoms/moby_source.py),
  [evaluation/moby_truth_scores.py](evaluation/moby_truth_scores.py); experiments/README.md,
  "Streamed source data"). Excluded frames keep their place in the time-sorted series, so the
  window, its time bounds (-36 to 684 s) and every frame index stay those of the whole
  series, as in the earlier runs; they are not trained on, not scored, not counted in the
  scale, and their p0 files are never read (`read_raw` refuses them). Their times come from
  their own file if it opens, else from the same phase's p0_ref file (p0_00038.h5 does not
  open; the inventory check found every other pair's times equal). `config["frames"]` counts
  the other window frames (14,113 for the box); `data.excluded_window_frames` records the
  288. moby_truth_scores leaves the same frames out of every score and stores the scored
  frames in each partial, so merge checks the coverage of exactly those.
- To add them back: check the regenerated files with `evaluation/moby_file_scan.py`, then
  remove `excluded_phases` from the input; the run is then a new run (other frames, other
  scale).

User's choices (2026-12-16, asked together): box start (161, 93, 65), the old box with x and y
swapped (same tissue as the old box run); epsilon 1e-6 (B_j = {p_j > 0}); no artery points in
the box (`--artery-connectivity none`, added: tumor core and tumor only). Found while asking:
the main artery's point (631-voxel piece, (193, 91, 77)) lies 2 voxels outside this box in y;
only 215 of its 631 voxels are inside, and the artery points inside are 1-2-voxel pieces
(local check of the copied reference indicators, scratch script not kept). The whole
volume's artery points and its built-in scoring are still open (asked before stage D). The
box run is not to be submitted yet (user): the input
[experiments/dce_mobyx_box64_full_series.json](experiments/dce_mobyx_box64_full_series.json)
keeps every setting of the old box run (1,220,000 steps, batch 65,536; the old run took 21.5
ms per step on 32 nodes, about 7.3 h) with the new source (`$WORK/dce-mobyx-pipeline2`), the
new box start and `excluded_phases` [35, 36, 37, 38].

Validated (2026-12-16): [tests/test_moby_truth.py](tests/test_moby_truth.py), 12 tests. A fake
folder with one phase whose p0 does not open and one whose p0 and p0_ref read but hold values
1e6 times too large: the reader without exclusion fails; with it the series keeps every frame
index and time (from p0_ref for the broken file), refuses to read excluded frames, and a
tiny streamed run trains on the 11 other window frames with the scale of the kept phases
only; its scores by one and two processes equal a direct computation over those frames to
1e-6 relative; `--artery-connectivity none` gives the tumor points and the same E_int; an
extracted file refuses `excluded_phases`. Full suite: 250 tests pass (local `nf-crt`).

Dry run on Vista (2026-12-16, gg job 1242246, code 29d970e): failed while reading the input,
because the data files changed under it. The data owner began regenerating phases 35-38 at
22:51 CST that evening (their job; seen from the folder listing only). At 23:28 CST:
- phase 35: disp, indicator and indicator_ref rewritten (22:54-23:05), p0 and p0_ref written
  at 23:19 but with mode 600 (only the owner can read them; the old files are 604), so both
  give "Permission denied" and the reader finds no file for phase 35's times;
- phase 36: disp rewritten at 23:23; the old p0 and p0_ref files of 36, 37 and 38 are gone
  (197 files in each folder), so the dry run would fail on them too;
- nothing else in p0, p0_ref, disp or indicator changed since 2026-12-09.
About 28 min per phase so far, so the four phases may be done around 01:00 CST. The box
input is unchanged. Next: once the new files are there and readable (mode 604), scan p0,
p0_ref, disp and indicator of 35-38 with `evaluation/moby_file_scan.py` (disp and indicators
of 35 and 36 were rewritten too); if they are sound, the user decides whether to add the
phases back (remove `excluded_phases`) before the dry run is repeated.

Regeneration done (checked 2026-12-17 07:03 CST, folder listing): the last file, p0_00038.h5,
was written at 00:43; each folder has its 200 files again (indicator: 400); disp and
indicator of 35-38 were rewritten with mode 604, but all 8 new p0 and p0_ref files are mode
600, so we cannot read them (`test -r`); the user is asking the data owner for
`chmod o+r`. Scan of disp and indicator (gg job 1244741, `--kinds disp indicator`, 11 s;
[results/mobyx_file_scan_20261217_disp_indicator/](results/mobyx_file_scan_20261217_disp_indicator/scan.json)):
all 600 files open and read whole, no non-finite values, and every file's shape and range
equal those of the scan before the regeneration, to the last digit, for 35-38 too (e.g.
disp_00035 -0.08125 to 0.37836 mm). The scan stores only shapes, ranges and non-finite
counts, so this does not show that the files are bit-identical (disp_00037 and 38 differ in
size by under 100 bytes; indicators 36-38 have the old sizes). Still to scan: the new p0 and
p0_ref of 35-38, once readable.

The data owner made them readable (mode 604, checked 2026-12-17 21:35 CST; contents as written
at 23:19-00:43). Scan of p0 and p0_ref (gg job 1246568, `--kinds p0 p0_ref`, 2 min 24 s;
[results/mobyx_file_scan_20261217_p0/](results/mobyx_file_scan_20261217_p0/scan.json)),
compared with the scan before the regeneration (scratch script, not kept):
- all 400 files open and read whole: no failed entries, no non-finite values;
- every other phase has the same per-entry statistics and times as before;
- 35-38 have 72 entries in p0 and p0_ref; their times are equal in p0 and p0_ref, equal to
  the times the old p0_ref files gave (used for the exclusion), and equal to -36 + 0.05 j
  to 2.4e-5 s (float32);
- the positive-voxel count is constant within each file (the old damaged files changed it
  within a file); p0_ref keeps the 4,856,793 voxels of every phase, and its largest frame
  maximum falls smoothly with the phase (0.02795 at 34; 0.02791, 0.02787, 0.02783, 0.02779
  at 35-38; 0.02775 at 39);
- entry by entry, the maximum of 35-38 stays within the band of phases 34 and 39 widened by
  4 times the largest change between adjacent kept phases of 30-45 (the same test flags the
  damaged entries of the old files, 4 to 7 per phase);
- the series maxima do not change: p0 0.0281437 (phase 8, entry 8), p0_ref 0.0281285
  (phase 179, entry 7), with or without 35-38, so adding the phases back leaves the
  `global_maximum` scale as it is and only adds the 288 frames.
Not checked for 35-38: equation 1 (p0 warped by disp against p0_ref); the truth checks ran
it only at phases 25, 50, 100 and the largest motion.

**Phases 35-38 added back (user, 2026-12-17).** `excluded_phases` removed from
[experiments/dce_mobyx_box64_full_series.json](experiments/dce_mobyx_box64_full_series.json)
(commit 545414e; the option stays in the code for damaged files). Dry run on Vista from
545414e (gh-dev job 1246665, 53 s, exit 0; a copy on gg, 1246658, was cancelled before it
started): 14,401 frames, no excluded frames, box start (161, 93, 65), coordinate bounds x
24.15-33.75, y 13.95-23.55, z 36.0-45.6 mm and t -36 to 684 s. Every other resolved setting
equals the old box run's `config.json`
([results/dce_moby_box64_full_20261117_1220k_r3_s0_32node_long/](results/dce_moby_box64_full_20261117_1220k_r3_s0_32node_long/config.json)),
apart from the data root and the data-parallel split, which a one-process dry run always
shows as one shard.

**Box run submitted (user: "submit if the dry run is clean", 2026-12-17).** With the old box
run's final settings: job 1246669, submitted 2026-12-17 23:28:28 CST from the Vista checkout
at 545414e, `sbatch -p gh -N 32 -t 10:00:00 motion_static/experiments/vista/train_multinode.sbatch
motion_static/experiments/dce_mobyx_box64_full_series.json
dce_mobyx_box64_full_20261217_1220k_r3_s0_32node --continue --segment-minutes 570`; pending
(Priority), with 343 jobs pending on gh and 565 nodes allocated. The old run took 21.5 ms
per step on 32 nodes (about 7.3 h for 1,220,000 steps); the 570-minute segment pauses the
run cleanly if it is slower, and `--continue` resumes it. Vista's checkout stays at 545414e
until the job has started (it reads the code at start). Scores afterwards with
`--epsilon 1e-6 --artery-connectivity none` (sbatch for the scores still to write).

**The new box run is complete (checked 2026-12-22).** Job 1246669 waited 14 h 10 min 49 s
(submitted 12-17 23:28:28, started 12-18 13:39:17 CST) and ran 7 h 16 min (exit 0 on all
32 processes, status complete, one segment, stopped by the step limit): training 25,850 s
for 1,220,000 steps, 21.2 ms per step (old run 21.5). Code 545414e; 14,401 frames, no
excluded phase; scale s = 0.0182915, the box's maximum over all frames (old data: 0.467;
the new data's absolute scale differs, see the data note above). Peak host memory 6.2-6.6
GB per process, GPU memory up to 97,871 MiB. The log's only warning is torch's barrier
device notice. The loss falls smoothly to the end (fixed training samples 4.03e-7 at the last
step, in units of s^2, so not comparable with the old run's numbers). Built-in image fit
over all 14,401 frames (scaled data, METRICS.md as for the old run), new vs old run:
relative L2 2.467% vs 2.472%, PSNR 62.87 vs 62.99 dB, activity-curve rRMSE 0.51% vs 0.45%,
max abs error 0.543 vs 0.535. Records (no `model.pt`, checkpoints or `scan.npz`; those
stay on Vista):
[results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/metrics.json).
Not yet done: the truth scores (E_fit, E_mot, E_int, curves; METRICS.md 3.11), which need
a job script and the user's choice of resources.

**Truth scores: timing of one phase (user, 2026-12-22).** `moby_truth_scores score
--epsilon 1e-6 --artery-connectivity none --rank 1 --world-size 200 --device cuda` scores
phase 1 alone (72 frames; rank 0 would be phase 0, without motion), with
`evaluate.sbatch` on one gh-dev node: job 1261972 (waited 30 min; a copy on gh, 1262023,
was cancelled before it started), code f0fd5e7, 64 s in the scorer (model, files, B_0 and
the points included), 1 min 53 s in all with Python and CUDA start, 1.6 GB peak host
memory. Each frame reads the whole 248 x 248 x 200 frame for the body threshold's maximum.
Estimate for all 200 phases: 45-64 s each, 2.5-3.6 h in one process; split over 8
one-node processes about 20-30 min each. Record:
[results/mobyx_truth_scores_timing_20261222/](results/mobyx_truth_scores_timing_20261222/slurm-1261972.log)
(the partial of phase 1; not a score of the run).

First look at phase 1 only (not the run's scores; eqs. as METRICS.md 3.11, raw d and J):
B_0 has 198,524 voxels; points kept: tumor core and tumor, none outside; no displaced point
leaves the box. E_fit per frame median 2.45%, except frame 1 (t = -35.95 s) at 97%; the
run's own per-frame image score has the same start (frames 0-4: 80%, 76%, 51%, 40%, 31%
rRMSE; old box run 80%, 74%, 48%, ...), the known poor fit of the first frames. E_mot per
frame median 12.1 (pooled 12.0): the true motion of phase 1 is small (RMS |u| over B 31
um), while the RMS motion error is about 374 um in almost every frame (43 um at frame 1,
2.5 voxels otherwise). E_int per frame 1.03-1.25 (pooled 1.17). Tumor-core point curve
nRMSE 0.040, tumor point 1.38. A nearly constant motion error of 0.37 mm after the first
frame fits the earlier reference-frame (gauge) finding of the 2D runs (Section "Reference-
frame (gauge) finding": the anchor d(x, t0) = 0 holds only at t0, and the model's reference
configuration changes right after), so raw E_mot and E_int may mostly measure the offset
between the model's reference configuration and phase 0. Not tested beyond phase 1; how
(or whether) to align the reference configuration before eqs. 8-9 is for the user.

**Truth scores of the new box run (user, 2026-12-22; run 2026-12-23).** The raw scores as
METRICS.md 3.11 defines them (no alignment of the model's reference configuration), epsilon
1e-6, no artery points, all 14,401 frames: `vista/truth_scores.sbatch` as a job array of 8
one-node gh tasks (1262116_[0-7], code b79dc16, 25 phases each), merged locally with
`moby_truth_scores merge`. Each task: exit 0, 512-540 s in the scorer, 8 min 50 s to 9 min 42 s
in all, 1.6 GB peak host memory; 1,801 + 7 x 1,800 = 14,401 frames. The tasks waited 6 h 9 min
to 6 h 25 min and ran in parallel. About 21 s per phase, a third of the one-phase timing (64 s
there included the model, B_0 and the points, and the start). Records:
[results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/truth_scores/](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/truth_scores/truth_scores.json)
(scores, per-frame CSV, curves, figures, the 8 partials and task logs).

| Score | nRMSE, pooled | RRMSE, pooled | Per frame |
| --- | --- | --- | --- |
| E_fit (eq. 6) | 3.17% | 2.45% | nRMSE median 2.62%, p10-p90 1.94-3.57%, p99 7.08%; frames 0-4: 102%, 97%, 68%, 53%, 41%. RRMSE median 2.01%, p10-p90 1.46-2.76%, frame 0 79.7% |
| E_int (eq. 9) | 117.3% | 91.3% | nRMSE median 119%, 102-125%; RRMSE median 91.8%, 79.7-97.6% |
| Tumor-core curve (eq. 11) | 3.16% all frames, 3.17% in [-36, 150] s | 1.15%, 1.87% | |
| Tumor curve | 142% all frames, 83% in [-36, 150] s | 38.4%, 37.7% | |
| E_mot (eqs. 7-8) | 96.4% = \|e\| / \|u\|, no mean subtracted (the RRMSE form) | | median 116% (outside phase 0; see below) |

nRMSE divides by \|b - mean b\| (the plan's eq. 4; sqrt(1 - R^2), 100% = predicting the
mean), RRMSE by \|b\| (100% = predicting zero). Both are reported since 2026-12-27 at the
user's request (METRICS.md 3.11); the RRMSE values came from re-merging the same partials with
`moby_truth_scores merge` (code of that day), and every earlier value of `truth_scores.json`
stayed the same. Over B the two denominators differ by about 1.29 for both E_fit and E_int.
The run's built-in per-frame score of frame 0 (80% rRMSE over the box) and E_fit's RRMSE of
frame 0 over B_0 (79.7%) agree.

What the numbers show (verified from the partials and the curve file):

- Motion. The true motion repeats every 50 phases (four breaths per 200-phase cycle): u is zero
  at phases 0, 50, 100 and 150 (RMS |u| over B below 4e-8 mm; the disp files' range there is
  about 1e-6 mm or less) and largest near phases 25, 75, 125, 175 (RMS |u| 0.71 mm). The RMS
  motion error is 0.37 mm where u = 0 and 0.50 mm at the largest u (median over all frames
  0.43 mm, RMS 0.44 mm against RMS |u| 0.46 mm). At frame 0 the error is zero (the anchor
  d(x, t0) = 0) and in frames 0-4 its median is 0.09 mm; from frame 5 on it does not change
  over the series (median 0.445, 0.432, 0.431, 0.430 mm over frames 5-49, 50-199, 200-999,
  1000-14400).
- Per-frame E_mot is meaningless at phases 50, 100 and 150: the definition leaves out only
  phase 0 (u_0 = 0 exactly), and at those three phases |u| is about 1e-8 mm, so the ratio is
  about 4e8 (the per-frame p99 and maximum, and the spikes of `per_frame_scores.png`). Over the
  13,248 frames with RMS |u| above 0.05 mm, per-frame E_mot has median 1.05, p10-p90
  0.71-5.2. The pooled E_mot is not affected (it divides sums).
- In 164 of the 200 phases some displaced points X + u leave the box (up to 19,268 of the
  198,524 voxels of B in one phase); d is clamped there to the box edge, as METRICS.md 3.11
  says (counted, not removed).
- Image fit by phase. Besides the first frames (frames 0-22 and 31 above 5%), whole phases fit
  worse in every cycle: per-phase median E_fit 7.4% at phase 86, 7.2% at 187, 6.7% at 162,
  5.9% at 181 (every one of their 72 frames above 5%), against 1.45% at phase 100. These
  phases are not at one point of the breath (86, 162, 181, 187 are 36, 12, 31, 37 phases into
  it). Not looked into.
- Intensity. E_int is above 1 throughout: 1.25 before the contrast arrives, 1.11 near 100 s,
  then slowly back to 1.21 at the end. The tumor point (depth 0.37 mm from the tumor's edge,
  2.4 voxels) has the right curve shape but 60-75% of the true level (`tac_curves.png`);
  the tumor-core point (depth 0.6 mm) matches.
- The true p_ref curves at both points carry a small ripple at the breathing rate (RMS of the
  curve minus its 50-frame moving average: 0.46% of the curve for the tumor core, 0.72% for
  the tumor; the model's J: 0.19% and 0.14%). p_ref is the frame in the reference
  configuration, so this ripple comes from the data. Small next to the errors above.

Interpretation (not tested): the motion error that stays at 0.37 mm where u = 0 is the model's
displacement d at those times, so the model's reference configuration (the frame J describes)
differs from phase 0 by about 0.37 mm RMS over B, as in the 2D gauge finding (the anchor holds
only at t0, frames 0-4). The raw E_mot and E_int then mostly measure this offset: J is compared
with p_ref at the same X, and a 2.5-voxel shift on sharp edges alone can give nRMSE above 1; the
tumor point is about as deep as the offset is large. Whether to align the reference
configuration before eqs. 8-9 (and how), and whether per-frame E_mot should also leave out
phases 50, 100 and 150, are evaluation-protocol questions for the user; nothing was changed.

**Motion arrows of the new box run (user, 2026-12-27).** To see why the split scores so badly,
[evaluation/moby_motion_slices.py](evaluation/moby_motion_slices.py) draws, on planes through
the tumor-core point (region voxel [35, 27, 33]), the true u over p_ref, the model's forward
displacement u_hat(X) = -d(X + u, t) over s J (the model's reference image), and the error of
eq. 7, e = d(X + u, t) + u = u - u_hat, over |e|. `extract` ran on Vista (gh-dev job 1279597,
code aefc130, 1 min 24 s, 1.4 GB; a gg copy was cancelled) for frames 0, 5, 2010, 2025, 2040
and 2050 (phases 0, 5, 10, 25, 40, 50); `plot` drew the figures locally (gray scale to the
99.5th percentile of p_ref, display only). Tested on the tiny run: the plane values equal
direct model queries, and the whole-body |e|^2 and |u|^2 equal the scorer's motion sums. Records:
[results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/motion_slices/](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/motion_slices/motion_arrows_yz.png)
(`motion_arrows_yz.png`, `motion_arrows_xy.png`, `motion_summary.json`, `motion_slices.npz`, job log).

Whole-body numbers (B, 198,524 voxels; mm; "after mean" is the RMS left after removing the
frame's mean vector, i.e. the best uniform shift):

| Frame (phase) | true u: mean (x, y, z), RMS, after mean | model u_hat: mean, RMS, after mean | e: RMS, after mean |
| --- | --- | --- | --- |
| 5 (5) | (-0.010, +0.104, +0.144), 0.184, 0.046 | (+0.002, -0.019, -0.027), 0.130, 0.126 | 0.250, 0.134 |
| 2010 (10) | (-0.021, +0.226, +0.313), 0.400, 0.100 | (+0.008, +0.001, +0.003), 0.199, 0.198 | 0.438, 0.209 |
| 2025 (25) | (-0.038, +0.402, +0.557), 0.711, 0.177 | (-0.029, +0.143, +0.195), 0.315, 0.200 | 0.500, 0.226 |
| 2040 (40) | (+0.003, -0.029, -0.041), 0.052, 0.013 | (+0.052, -0.207, -0.276), 0.419, 0.233 | 0.378, 0.231 |
| 2050 (50) | 0, 0, 0 | (+0.043, -0.178, -0.239), 0.373, 0.220 | 0.373, 0.220 |

What the figures and numbers show (verified):

- The true motion in the box is nearly a uniform shift along (-0.05, 0.58, 0.81) (y and z; at
  phase 25 a mean of 0.688 mm against RMS 0.711, 0.177 mm left after the mean). So the yz plane
  shows it; on the xy plane it is mostly out of plane.
- Where the truth does not move (phase 50), the model's u_hat is a shift of 0.30 mm along minus
  that direction, plus 0.22 mm RMS that is not uniform. Its reference image J correspondingly
  shows the anatomy displaced: on the yz plane J's tumor sits up and to the right (+y, +z) of
  p_ref's by about 2-3 voxels, and J shows a thin bright line from the tumor toward +y, -z
  that p_ref does not show on this plane.
- From phase 50 to phase 25 the model's mean shift changes by (-0.072, +0.321, +0.434), 0.545
  mm, against 0.688 mm in the truth: about 79% of the true amplitude.
- e is not uniform in space: on the yz plane it is largest (0.6-0.85 mm) at the box's low-y edge,
  next to a bright vessel there, and in a band near z = 43-44 mm; small in the low-z, high-y
  part.
- The size of the offset at phase 50 (RMS 0.373 mm) equals the time-average of the true
  displacement over all frames (mean RMS |u| 0.373 mm).

Interpretation (not tested): the model has put its reference configuration near the mean
position of the breathing rather than at phase 0 (the gauge freedom: f = J(x + d) is unchanged
if J and d change together), and it under-represents the motion amplitude, leaving part of the
motion in J's time dependence. Raw E_mot and E_int then count the offset as error, and comparing
J with p_ref voxel by voxel turns a 2-3 voxel shift on sharp edges into E_int above 100%.
Whether and how to align before scoring is still the user's decision.

## Aligned truth scores of the new box run (2026-12-27): done

Asked by the user (2026-12-27): align the model's reference to the truth's at evaluation and
rescore, before any retraining. Agreed method (proposed 2026-12-27; METRICS.md 3.11, "Aligned
scores"): the per-voxel fixed map g_bar(X) = time mean of e_j(X) over all 14,401 frames (the
least-squares fixed reference map; fitted with the true motion, so simulation only), and the
translation g_c (mean of e over frames and B) for comparison. Reported beside the raw scores:
E_mot aligned (|e - g| / |u|) and reference-free (|e - g| / |u - u_bar|), the exact split of the
raw motion error into reference choice (N sum |g_bar|^2) and a time-varying part, E_int aligned
(s J(X + g(X), t) against p_ref(X, t); nRMSE and RRMSE) and the aligned point curves.

Code: [evaluation/moby_aligned_scores.py](evaluation/moby_aligned_scores.py) (steps `motion`,
`aligned`, `merge`; it reuses the scorer's inputs, which moved into
`moby_truth_scores.scoring_inputs` without a change of the raw scores) and
[experiments/vista/aligned_scores.sbatch](experiments/vista/aligned_scores.sbatch) (an array per
step; the aligned step depends on the motion step). Tests
([tests/test_moby_aligned_scores.py](tests/test_moby_aligned_scores.py)): a model that is the
truth seen from a fixed affine reference map gives g_bar = that map and zero aligned motion and
intensity error; on the tiny run, splits over 1, 2 and 3 processes give the scores of a direct
whole-array computation (relative 1e-5), the split adds up (1e-6), the raw E_mot equals the
scorer's, and incomplete or inconsistent partials are refused. Full suite: 254 tests pass.

Submitted 2026-12-27 from the Vista checkout at code 860f274 (epsilon 1e-6, no artery points, as
the raw scores): motion step array 1281731_[0-7] and aligned step array 1281732_[0-7]
(afterok on the first), 1 node each, 1 h, gh; output
`results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/aligned_scores/`. All 16 tasks exit 0
(motion step 50-62 s in the scorer, aligned step 254-542 s; at most 1.65 GB host memory); merged
locally. Records in
[results/.../aligned_scores/](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/aligned_scores/aligned_scores.json):
`aligned_scores.json`, `alignment.npz` (g_bar, g_c, u_bar on B), `per_frame_aligned.csv/png`,
`tac_curves_aligned.npz/png`, the aligned partials and the job logs. The motion partials (8 x 7.6
MB, needed by `merge`) are not in git; they are on Vista and in the local results folder.

| Score (all 14,401 frames, B) | Raw | Aligned, per voxel (g_bar) | Aligned, translation (g_c) |
| --- | --- | --- | --- |
| E_mot = \|e - g\| / \|u\| | 96.4% | 25.6% | 50.7% |
| \|e - g\| / \|u - u_bar\| (reference-free) | -- | 38.2% | 75.8% |
| RMS motion error (mm; RMS u 0.458, RMS u - u_bar 0.306) | 0.441 | 0.117 | 0.232 |
| E_int, nRMSE (RRMSE) | 117.3% (91.3%) | 14.7% (11.5%) | 58.9% (45.8%) |
| Tumor-core curve, nRMSE (RRMSE), all frames | 3.16% (1.15%) | 5.14% (1.87%) | 3.21% (1.17%) |
| Tumor curve, nRMSE (RRMSE), all frames | 142% (38.4%) | 6.44% (1.74%) | 4.94% (1.33%) |

Verified:
- The map: g_c = (-0.030, +0.221, +0.302) mm, 0.375 mm along the breathing direction (the shift
  of J seen on the yz plane, 0.37-0.41 mm). g_bar has RMS 0.426 mm, of which 0.200 mm RMS is not
  uniform; |g_bar| is 0.15-0.63 mm (p10-p90), at most 0.91 mm. X + g_bar leaves the box for 5,779
  of the 198,524 voxels (2.9%; 8,461 for g_c); they are counted.
- The split is exact: the reference choice (N sum |g_bar|^2) is 93.0% of the raw squared motion
  error, the time-varying part 7.0% (both steps give the same sum |e|^2 to all stored digits).
- The time-varying error follows u - u_bar: by breath position (frame mod 50, frames >= 200),
  median RMS |e - g_bar| is 0.030 and 0.037 mm at positions 10 and 35, where u is near its mean,
  and 0.07-0.16 mm elsewhere: 0.35-0.5 of RMS |u - u_bar| at each position (0.76 at position
  35, where both are small). It has no trend
  over the series (median 0.125 mm in each part from frame 5 on). Frames 0-4 fall from 0.43 to
  0.25 mm (frame 0 keeps the anchor's reference: e = 0, so e - g_bar = -g_bar).
- Aligned E_int is the same at every breath position (median 14.78-14.85% nRMSE, frames >= 200)
  and over the series (medians 14.6-15.2% after frame 5); frames 0-4 fall from 66% to 21%.
- At the two points the translation aligns better than the per-voxel map; per-voxel g_bar at the
  tumor-core point is (-0.045, +0.318, +0.432) mm.
- The model's reference against the average breathing position (ad hoc, from `alignment.npz`): a
  model in the time-average configuration with correct motion would give g_bar = u_bar. The mean
  vectors agree within 0.046 mm (g_bar (-0.030, +0.221, +0.302), u_bar (-0.018, +0.193, +0.267)),
  but the non-uniform parts do not: 0.200 mm RMS in g_bar against 0.085 mm in u_bar, correlation
  0.29-0.46 per component, RMS(g_bar - u_bar) 0.195 mm.

Interpretation (not tested):
- Most of the raw motion and intensity error was the model's choice of reference: one fixed map
  removes 93% of the squared motion error and brings E_int from 117% to 14.7%.
- The remaining motion error is a constant fraction of the motion around its mean, so the model's
  motion has roughly 50-65% of the true amplitude around the mean position (the earlier estimate
  from mean shifts between two frames was 79%).
- J shows no measurable breathing motion: a moving J would make aligned E_int change with the
  breath position, and it does not. This does not support the earlier estimate of 22% of the
  motion in J. A possible reason why the image still fits: the missed motion is where the image
  has little gradient, where motion does not change the image (not checked).
- The remaining 14.7% aligned E_int is constant in time: a static difference between J read
  through g_bar and p_ref (for example at edges, or at the 2.9% of voxels whose X + g_bar leaves
  the box), not a breathing leak.

## Best rank of the true intensity p_ref (2026-12-27): done, R = 3 confirmed

Asked by the user (2026-12-27): settle the intensity rank R before changing the model or the
loss. R = 3 was chosen on 2026-10-26 from a data-only stand-in on the old 2D slice (the SVD of
the frames of one respiratory phase). The new data's p_ref allows the direct check: the truncated
SVD of P = p_ref over B (198,524 voxels) and all 14,401 frames, no mean removed (R counts the
static part). By Eckart-Young it is the lowest pooled error any rank-R intensity can reach
against p_ref (RRMSE, and nRMSE as E_int), so it also shows whether rank can explain the aligned
E_int of 14.7%. Beside it, the data-only rule on the data p of single phases (0 and 25), as real
data would need, and the best rank-R curves at the tumor points.

Code: [evaluation/moby_rank_check.py](evaluation/moby_rank_check.py) (time Gram matrix in
float64, its eigenvalues; pooled and per-frame errors for R = 1-20). Tests
([tests/test_moby_rank_check.py](tests/test_moby_rank_check.py), 3): the Gram route equals
numpy's SVD (pooled and per frame), a rank-3 matrix leaves nothing at rank 3, and the whole check
on the fake source equals a direct SVD of p_ref read from the files.

Run: gh-dev job 1281982 (code fb02471; epsilon 1e-6, no artery points), 30 min (29 of them
reading the 14,401 p_ref frames), 13.9 GB host memory, exit 0. Records:
[results/.../rank_check/](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/rank_check/rank_check.json)
(`rank_check.json`, `rank_check.npz` with the eigenvalues and the top 20 time vectors,
`rank_check.png`, job log).

| R | sigma_R | Best rank-R error over B, all frames: RRMSE (nRMSE) | Per frame, max RRMSE | Tumor-core curve nRMSE (RRMSE) | Tumor curve nRMSE (RRMSE) | Data p, phase 0 only / phase 25 only: RRMSE |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 32.9 | 10.1% (13.0%) | 28.2% | 84.5% (30.8%) | 79.2% (21.4%) | 10.3% / 9.75% |
| 2 | 3.22 | 2.88% (3.70%) | 9.12% | 5.48% (2.00%) | 12.1% (3.27%) | 2.88% / 2.60% |
| 3 | 0.946 | 0.357% (0.459%) | 0.98% | 2.95% (1.08%) | 4.30% (1.16%) | 0.302% / 0.271% |
| 4 | 0.0922 | 0.223% (0.286%) | 0.58% | 1.25% (0.45%) | 0.90% (0.24%) | 0.103% / 0.097% |
| 5 | 0.0648 | 0.106% (0.137%) | 0.49% | 1.23% (0.45%) | 0.90% (0.24%) | 0.053% / 0.052% |
| 6 | 0.0291 | 0.059% (0.076%) | 0.17% | 0.72% (0.26%) | 0.69% (0.19%) | 0.007% / 0.005% |

Verified:
- The spectrum has one clear gap, after R = 3: sigma_3 / sigma_4 = 10.3 (sigma_1 / sigma_2 = 10.2,
  sigma_2 / sigma_3 = 3.4, then 1.4 and 2.2). Rank 3 leaves 0.36% (RRMSE) of p_ref; no frame
  above 1%.
- The data-only rule (the data p of one phase, 72-73 frames 10 s apart) has its knee at the same
  R = 3 for phases 0 and 25 (0.30% and 0.27%).
- The time vectors: v_1 is the mean enhancement, v_2 and v_3 the slower and faster kinetics,
  v_4 is slow too (0.6% of its energy above 0.2 Hz). v_5 is the breathing-rate ripple of p_ref
  (99% of its energy above 0.2 Hz, at the 0.4 Hz harmonics); it is why p_ref over all frames
  levels off near 0.005% while one phase falls to 1e-6.
- Rank 4 changes the pooled error little (0.36% -> 0.22%) but the tumor curves much
  (2.95% -> 1.25%, 4.30% -> 0.90% nRMSE).

Interpretation:
- R = 3 stays the right rank for this box: it is where the spectrum drops by a factor of 10,
  and the data-only rule, the one real data allow, finds the same R.
- Rank does not explain the model's aligned E_int (14.7% nRMSE, 11.5% RRMSE): the best rank-3
  intensity reaches 0.46% (0.36%), 30 times lower. The remaining intensity error comes from
  elsewhere (not tested: the per-voxel alignment, motion errors at edges, the 2.9% of voxels
  aligned outside the box, the networks' resolution).
- At the two points the model is near the rank-3 bound already (raw tumor-core curve 3.16%
  against 2.95%; aligned tumor curve 4.94% with g_c against 4.30%). R = 4 would lower that bound
  to about 1%, at the cost of a component 10 times weaker than the third.

## Error analysis of the new box run (2026-12-28): done

Asked by the user (2026-12-28): before the architecture or the loss changes, find the main error
sources of the trained box run from the existing model (static and dynamic intensity residual,
boundary and out-of-box parts, errors by image gradient, time subspace against the best rank 3,
breathing in the intensity residual, motion amplitude, correlation and direction). The user approved
the design with one added test (reference map: J read at the model's own position X + e_j, and a
map g_rest from the phases without motion). Definitions: METRICS.md 3.12. The scores of 3.11 do not
change; no training.

Checks on saved local files before the design (scratch, not kept):
- At phases 0, 50, 100 and 150 u = 0, so p = p_ref and E_fit is E_int with J read at X + e_j(X):
  1.46% nRMSE there (median), against 14.8% through g_bar. So at least 81% of the squared aligned
  E_int at these frames comes from reading J at g_bar (triangle inequality).
- The respiratory phase explains 98% of the variance of the per-frame |e - g_bar|^2; the position in
  a cell of the finest motion time level does not matter (relative error 37.8-38.6%).
- Three saved planes, frames 2010, 2025, 2040 and 2050: slope of the model motion on the true motion
  0.82, correlation 0.96. This corrects the earlier "50-65% of the true amplitude", which took all
  of the 38% motion error for amplitude loss.

Code: [evaluation/moby_error_sums.py](evaluation/moby_error_sums.py) (steps `sums`, one read of every
p_ref frame per process group, and `maps`, which adds the partials and samples the spatial bases),
[evaluation/moby_error_analysis.py](evaluation/moby_error_analysis.py) (local, from the sums only) and
[experiments/vista/error_sums.sbatch](experiments/vista/error_sums.sbatch). It reuses g_bar and u_bar
of the aligned scores and the time vectors of the rank check, so the work fits in one job array and
one short job. Tests ([tests/test_moby_error_analysis.py](tests/test_moby_error_analysis.py), 9): every
split on a case with a known answer; on the tiny run, 1 and 3 processes give the values of a direct
whole-array computation (1e-4 relative) and the saved aligned scores. Full suite: 266 tests pass (also after the last changes).

Submitted 2026-12-28 from the Vista checkout at code ea91b2b (gh, one node per task): sums array
1285815_[0-7] (30 min limit) and the dependent `maps` job 1285816 (20 min limit); output
`results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/error_analysis/`. Then copy
`error_sums.npz` and run `moby_error_analysis --out OUT --center 35 27 33` locally. All 8 tasks and the
`maps` job exit 0 (5.5-21.6 min per task, slower than the aligned step's 4-9 min; `maps` 1 min; at most
3.0 GB host memory). Records in
[results/.../error_analysis/](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/error_analysis/error_analysis.json)
(`error_analysis.json`, `intensity_errors.png`, `motion_errors.png`, `error_maps.png`, job logs).
`error_sums.npz` (190 MB, every number follows from it) is on Vista and in the local results folder,
not in git. The aligned scores are reproduced (E_int 14.72%, motion error 38.23%), and the exact
splits add up to 1.

| Question | Result (all 14,401 frames, B; 95% block-bootstrap interval) |
| --- | --- |
| 0 Reference map | E_int nRMSE: 117% at X, 58.9% (g_c), 14.7% [11.4, 18.2] (g_bar), **1.81% [1.61, 2.11] (g_rest)**. RMS(g_rest - g_bar) 0.130 mm |
| 1 Static, dynamic | g_bar: 97.3% static, 2.3% enhancement, 0.4% other. g_rest: 55%, 20%, 26% (of a squared error 66 times smaller) |
| 2 Regions, g_bar | share of squared error (voxels): outside the box 21% (2.9%), box face 29% (26%), body edge 10% (3.2%), interior 40% (68%). Without the outside voxels E_int is still 13.3%. g_rest: outside 0.8% |
| 2 Regions, motion | relative error (share): interior 34.8% (56%), box face, g_bar groups, 44.5% (35%), body edge 43.0% (3.6%), outside 47.6% (5.4%) |
| 3 Gradient | motion error falls with the image gradient: 41.9% in the flatter half of B, 27.6% at percentiles 95-99, 16.9% in the top 1%; interior: 39.5%, 15.1%, 15.6%. Slope 0.75 in the flatter half, 0.95 in the top 1%. The flatter 75% of B hold 75% of the squared motion error |
| 4 Time subspace | learned a_k(t) with the best spatial maps 1.10% nRMSE, best rank 3 0.46%; angles 0.09, 0.63 and 5.3 degrees. 34% of this error is in the first breath (the known bad first frames); after it 0.90% against 0.46%. Share of the g_bar error 0.6%, of the g_rest error 37% |
| 5 Spectrum | breathing lines hold 0.86% of the dynamic energy of p_ref and 0.007% of J's: no breathing in J. The lines in the residual are p_ref's own ripple, which J does not have |
| 6 Motion | slope 0.752 [0.728, 0.777], correlation 0.933; 90% of the squared error is a per-voxel amplitude error (one common slope explains 42%, so it varies in space: slope p10-p90 0.39-1.03); lag -3 ms; 95% along the breathing direction; 98% repeated in every breath |

What this shows (verified):
- J is right to about 2% once read through one fixed map (g_rest), for all frames. The 14.7% through
  g_bar is not an error of J: at the phases at rest T is 100.0% of the squared error and F 1.1%.
- g_bar is a poor map for J because the motion is too small: g_bar averages the motion error over the
  breath, so it is 0.130 mm RMS away from where the model holds the tissue at rest.
- No fixed map makes both branches right: with g_rest the motion error is 57.1% of |v|, with g_bar 38.2%.
- The motion error sits in smooth patches of homogeneous tissue away from edges (`error_maps.png`),
  and is small at the tumor.

Limits:
- At moving frames the split D = T + F does not separate the sources: X + u lies between voxel
  centers, where neither p nor f is observed (J at X + e_j gives 20.6% over all frames, and T and F
  almost cancel). Its reading above uses the phases at rest only.
- One run, one seed, one box. "Flat tissue gives no motion signal" is an interpretation: the error
  falls with the gradient, but no training run with a motion prior tests it.
- g_rest needs the phases without motion, which the truth gives; it is a diagnostic map.

Interpretation for the next step (decision for the user): keep the intensity branch and R = 3; the
target is the motion amplitude in flat tissue, where the image fit does not constrain d. That points
to a prior on the motion (for example spatial smoothness), not to a change of J. The proposed zero
time-average loss fixes the reference only; it does not address this amplitude error. The box face is
a second, smaller source for the motion.

## 3D page: truth against model (2026-12-28)

Asked by the user: a 3D comparison of truth and prediction for the image, the motion and the
intensity. [evaluation/moby_volume_view.py](evaluation/moby_volume_view.py) reads the model and the
data on Vista (`extract`, job 1285982, gh, 1 min 10 s, exit 0) and builds one self-contained page
locally (`html`, template `moby_volume_view_template.html`; needs a browser with WebGL 2, no network):
[volume_view/volume_view.html](results/dce_mobyx_box64_full_20261217_1220k_r3_s0_32node/volume_view/volume_view.html)
(8.8 MB). Rows image, intensity, motion; columns truth, model, difference; the nine views rotate
together. "One breath": frames 2750-2795 in steps of 5. "Contrast over time": nine frames at the phase at
rest, from frame 50 to 14400. The intensity is read through g_rest (METRICS.md 3.12), the motion is shown
around its time mean and does not depend on that map. `volumes.npz` (77 MB) is not in git.

Checked: at all 18 frames the image error, the motion error and the g_bar intensity error computed from
the extracted volumes equal the saved per-frame scores to 5 digits; both modes, rotation, cut-away and
playback work in the browser. Display choices only: truth and model share one gray range (99.9th
percentile); image and intensity differences are absolute and drawn 25 times brighter by default;
arrows show 412 of the 198,524 voxels.
