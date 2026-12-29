# Evaluation Metrics: Definitions and Implementation Status

Last reviewed: 2026-10-14. Implementation audit: local code at `9eec337`.

This is the central reference for metric definitions and their implementation
status. **Documenting a recommendation does not adopt a new evaluation protocol.**
Existing formulas, output files, and historical results are unchanged. Proposed
aggregation, units, and dynamic-intensity metrics below require agreement before
implementation or retrospective evaluation. See [PROGRESS.md](PROGRESS.md) for
experiment results and [evaluation/README.md](evaluation/README.md) for code usage.

## 1. What is evaluated

The two neural fields and their composed image are

$$
\hat{\boldsymbol d}(r,t)=\phi_{\mathrm{motion}}(r,t),\qquad
\hat J(q,t)=\phi_{\mathrm{intensity}}(q,t),
$$

$$
q=r+\hat{\boldsymbol d}(r,t),\qquad
\hat I(r,t)=\hat J\bigl(r+\hat{\boldsymbol d}(r,t),t\bigr).
$$

| Object | Prediction and reference | Interpretation |
|---|---|---|
| Full image | $\hat I(r,t)$ versus $I(r,t)$ | Accuracy of the complete reconstruction |
| Reference intensity | $\hat J(q,t)$ versus $J(q,t)$ at fixed reference coordinates | Accuracy of intensity independent of an applied motion warp |
| Motion | $\hat{\boldsymbol d}(r,t)$ versus $\boldsymbol d(r,t)$ | Accuracy of the backward displacement from current to reference coordinates |

The code names the displacement components `ux` and `uy`; they correspond to
$d_x$ and $d_y$ here. Displacement is not velocity or adjacent-frame optical flow.
Comparisons require the same coordinate system, reference time, and warp direction.
The current motion anchor is $\hat{\boldsymbol d}(r,t_0)=0$, with $t_0=-0.5$.

**Confirmed assessment rule, 2026-10-14:** quantitative motion accuracy compares
predicted and ground-truth displacement fields directly. Applying motion to the
true intensity is for visualizing its effect, not for measuring or ranking motion
accuracy through image error. The existing code and historical results still
contain predicted-motion/true-intensity image errors; those are retained as legacy
diagnostics, not adopted as motion-accuracy metrics. This decision does not change
the evaluator or remove saved results.

For low-rank intensity,

$$
\hat J(q,t)=\sum_{k=1}^{R}b_k(q)a_k(t).
$$

Evaluate the resulting intensity field, not individual bases or coefficients:
their factorization is not unique. Rank applies to the uncentered reference-space
intensity matrix, not the warped image sequence.

All accuracy metrics below require a corresponding reference. On real PACT data,
an image reference alone does not supply ground-truth motion or reference
intensity. No dense branch-accuracy claim can be made without those references.

## 2. Recommended metric set and current implementation

These roles are recommendations for discussion, not a new ranking rule.

| Metric | Full image | Reference intensity | Motion | Current implementation |
|---|---|---|---|---|
| RRMSE, lower is better | Primary | Primary | Joint vector RRMSE | Implemented and saved |
| PSNR, higher is better | Primary | Primary | Separate component maps; auxiliary | Implemented and saved for `ux` and `uy` as well as scalar images |
| SSIM, higher is better | Primary | Primary | Separate component maps; auxiliary | Implemented, but existing protocols use different temporal aggregation |
| Mean endpoint error (EPE), lower is better | Not applicable | Not applicable | Primary absolute displacement error | Implemented in pixels |
| Endpoint RMSE, lower is better | Not applicable | Not applicable | Retain for error sensitivity and historical comparison | Implemented in pixels |
| Motion errors in mm or percent of FOV | Not applicable | Not applicable | Proposed reporting units | No standard output or physical-calibration interface yet |
| Mean of per-frame spatial SSIM | Proposed summary | Proposed summary | Proposed component summaries | Per-frame scores exist; this is not the standard midpoint summary field |
| Dynamic RRMSE, lower is better | Not proposed here | Candidate diagnostic | Not proposed here | Not implemented in the evaluation pipeline |

Motion PSNR and SSIM compare signed component maps in a chosen coordinate system.
They are auxiliary image-style diagnostics, not substitutes for geometric vector
errors. Do not compute any numerical metric from a GIF, color map, or arrow plot.

## 3. Formulas

Let $\Omega$ be the selected set of space-time samples, $N=|\Omega|$, and let
$F_i,\hat F_i$ be reference and predicted values. All sums use this same selection.
For vector fields, squared Frobenius norms sum over components as well as samples.
The formulas below assume equally weighted samples, matching the current code.

### 3.1 Relative root mean squared error (RRMSE)

$$
\operatorname{RRMSE}(\hat F,F)
=\frac{\|\hat F-F\|_F}{\|F\|_F}.
$$

Report $100\operatorname{RRMSE}$ as a percentage. JSON stores the ratio, not the
percentage. In particular, motion uses

$$
\operatorname{RRMSE}_{\mathrm{motion}}
=\sqrt{\frac{\sum_{i\in\Omega}
\|\hat{\boldsymbol d}_i-\boldsymbol d_i\|_2^2}
{\sum_{i\in\Omega}\|\boldsymbol d_i\|_2^2}}.
$$

Both components enter one numerator and denominator; this is not the average of
component RRMSEs. If reference energy is zero, RRMSE is undefined, including when
both reference and prediction are zero. Near-zero energy can make it unstable.

### 3.2 Mean squared error and PSNR

For a scalar field or one displacement component,

$$
\operatorname{MSE}=\frac1N\sum_{i\in\Omega}(\hat F_i-F_i)^2,
\qquad \operatorname{RMSE}=\sqrt{\operatorname{MSE}},
$$

$$
\operatorname{PSNR}
=10\log_{10}\left(\frac{\Delta_F^2}{\operatorname{MSE}}\right)
\quad[\mathrm{dB}].
$$

$\Delta_F>0$ is the declared data range, with the same units as $F$. All methods
in a comparison must use the same range. Do not independently rescale predictions
or frames, and do not clip predictions before evaluation. Exact predictions have
PSNR $+\infty$. Displacement PSNR is reported separately for $d_x$ and $d_y$.

Current sequence PSNR uses the MSE pooled across all selected samples. It is not
the arithmetic mean of per-frame PSNR values. Sequence RRMSE is likewise computed
from pooled energies, not the mean of framewise RRMSEs.

### 3.3 Structural similarity (SSIM)

For a local spatial window, the standard SSIM form is

$$
\operatorname{SSIM}(F,\hat F)
=\frac{(2\mu_F\mu_{\hat F}+C_1)(2\sigma_{F\hat F}+C_2)}
{(\mu_F^2+\mu_{\hat F}^2+C_1)(\sigma_F^2+\sigma_{\hat F}^2+C_2)},
$$

$$
C_1=(0.01\Delta_F)^2,\qquad C_2=(0.03\Delta_F)^2.
$$

$\mu$ denotes local mean, $\sigma^2$ variance, and $\sigma_{F\hat F}$ covariance.
Average local scores over the declared valid window centers to obtain a frame
score. Window size, weighting, covariance convention, and boundary treatment are
part of the metric definition; specifying only "SSIM" is insufficient.

**Proposed sequence summary:** average spatial frame scores with equal time weights,

$$
\overline{\operatorname{SSIM}}_{\mathrm{spatial}}
=\frac1T\sum_{t=1}^{T}\operatorname{SSIM}_{\mathrm{spatial}}(F_t,\hat F_t).
$$

This has not replaced the existing midpoint SSIM. How to handle frames with no
valid windows must be agreed before applying this summary to masked evaluations.
Motion components remain separate; no combined vector SSIM is defined here.

### 3.4 Mean endpoint error and endpoint RMSE

Define the displacement error length at each selected point:

$$
e_i=\|\hat{\boldsymbol d}_i-\boldsymbol d_i\|_2
=\sqrt{(\hat d_{x,i}-d_{x,i})^2+(\hat d_{y,i}-d_{y,i})^2}.
$$

$$
\operatorname{Mean\ EPE}=\frac1N\sum_{i\in\Omega}e_i,
\qquad
\operatorname{Endpoint\ RMSE}=\sqrt{\frac1N\sum_{i\in\Omega}e_i^2}.
$$

Endpoint RMSE gives larger errors more weight. The historical "Motion RMSE"
means endpoint RMSE, not mean EPE. There is no additional division by the number
of displacement components: in 2D it equals $\sqrt{2}$ times scalar RMSE after
flattening both components over the same selected points.

Both measures have displacement units. For isotropic spacing $h$ in coordinate
units per image sample interval, $e_i^{\mathrm{px}}=e_i/h$. More generally,

$$
e_i^{\mathrm{px}}
=\sqrt{\left(\frac{\hat d_{x,i}-d_{x,i}}{h_x}\right)^2
+\left(\frac{\hat d_{y,i}-d_{y,i}}{h_y}\right)^2}.
$$

The current 64-sample grid spans $[-0.5,0.5]$, so $h=1/63$; GIF rendering size
and hash resolution do not enter this conversion. Pixel errors change when image
sampling changes, even for the same physical displacement error.

**Proposed reporting:** use mm when a physical coordinate calibration is available;
otherwise report a declared fixed FOV length $L_{\mathrm{FOV}}$ normalization:

$$
\operatorname{EPE}_{\mathrm{FOV}\%}
=100\frac{\operatorname{Mean\ EPE}}{L_{\mathrm{FOV}}},\qquad
\operatorname{RMSE}_{\mathrm{FOV}\%}
=100\frac{\operatorname{Endpoint\ RMSE}}{L_{\mathrm{FOV}}}.
$$

Numerator and denominator must use the same length units. The choice of FOV
length (for example, horizontal width) remains to be confirmed. This normalization
removes the pixel-unit dependence, not differences caused by sampling, ROI, or
temporal coverage. Compare models on a common physical evaluation grid and times.

### 3.5 Candidate: dynamic intensity RRMSE

Global intensity error can improve while temporal variation is suppressed. On a
fixed reference-coordinate grid with the same evaluated times at every point,
remove each field's own temporal mean:

$$
J'(q,t)=J(q,t)-\frac1T\sum_{s=1}^{T}J(q,t_s),\qquad
\hat J'(q,t)=\hat J(q,t)-\frac1T\sum_{s=1}^{T}\hat J(q,t_s).
$$

$$
\operatorname{Dynamic\ RRMSE}
=\frac{\|\hat J'-J'\|_F}{\|J'\|_F}.
$$

Report as a percentage. If the prediction is constant over time and the reference
has nonzero temporal variation, the score is 100%. If the reference has no temporal
variation, the score is undefined. This diagnostic ignores time-constant bias,
so it complements rather than replaces ordinary intensity RRMSE. It is a proposed
project diagnostic, not a metric reported by Tian et al. The definition above does
not specify changing spatial selections or missing times; those require a separate
agreement before use. No pipeline implementation or saved result is claimed.

### 3.6 Lesion activity curve RRMSE (DCE-MOBY, embedding protocol)

Adopted on 2026-10-30, following the LAC of Lozenski et al. 2024 (Table II). For a
region with partial volume $w(r,p)\in[0,1]$ at respiratory phase $p$, taken from the
slice file's indicators at each frame's own phase $p(t)$,

$$
\operatorname{LAC}_f(t)=\frac{\sum_r w(r,p(t))\,f(r,t)}{\sum_r w(r,p(t))},\qquad
\operatorname{LAC\ RRMSE}=\frac{\|\operatorname{LAC}_{\hat f}-\operatorname{LAC}_{f}\|_2}{\|\operatorname{LAC}_{f}\|_2},
$$

over all scored frames. The mask follows the breathing motion, and boundary pixels count
by their partial volume. Three regions: the whole lesion (`tumor` + `tumor_core`), its
shell (`tumor`) and its core (`tumor_core`); the two indicators are complementary partial
volumes of the lesion. The pre-injection mean uses the frames with $t<0$ (time 0 is the
injection). Curves are reported in raw p0 units; the RRMSE does not depend on the scale.
This is not the `activity_curve` of `metrics.json`, which averages over the rectangular
ROI. Defined for the embedding protocol and, since 2026-11-27, for 2D inverse runs
(Section 3.8).

### 3.7 Reference intensity on DCE-MOBY: reference-configuration frames

Agreed on 2026-11-04, including the tolerance. Written for any spatial dimension: $G$ is
the scored grid, the pixels of a 2D slice or the voxels of a 3D volume.

The phantom has no reference-intensity file, but the reference intensity is observed
whenever the body is in its configuration at the reference time $t_0$: the true
displacement is then the same as at $t_0$, so the observed frame is the reference
intensity, $J(q,t)=I(q,t)$.

**Frames.** Let $u(r,p)$ be the true displacement of respiratory phase $p$, all three
components (from `motion_vectors.h5`; layout and direction in PROGRESS.md, 2026-11-04),
and $p(t)$ the phase of frame $t$. The reference-configuration frames are

$$
T_{\mathrm{ref}}=\Bigl\{\,t\ \text{scored}:\ \max_{r\in G}\bigl|u(r,p(t))-u(r,p(t_0))\bigr|\le\tau\,\Bigr\},
\qquad \tau=10^{-3}\,h,
$$

where $|\cdot|$ is the length of the three-component difference and $h$ the smallest
grid spacing ($h=0.15$ mm, so $\tau=1.5\times10^{-4}$ mm). The tolerance only absorbs
rounding in the stored vectors: phases that repeat t0's configuration differ from it by
about $10^{-5}$ mm, the next closest by $6.5\times10^{-3}$ mm (z = 100 slice). The
source's $u$ is zero at phase 0, which is $t_0$'s phase in the current runs.

**Score.** At $t\in T_{\mathrm{ref}}$, the intensity branch is queried at fixed reference
coordinates (no motion) and compared with the observed frame: $\hat J(q,t)$ versus
$I(q,t)$ for $q\in G$, $t\in T_{\mathrm{ref}}$.

- RRMSE and PSNR (Sections 3.1 and 3.2), pooled over all selected samples.
- SSIM: the mean over $T_{\mathrm{ref}}$ of each frame's spatial SSIM (the equal-weight
  summary of Section 3.3, with the window settings of Section 4), because the frames of
  $T_{\mathrm{ref}}$ are not consecutive.
- On the full grid and on the run's image ROI, with the run's image normalization and
  data range.

Frames outside $T_{\mathrm{ref}}$ are neither scored nor interpolated.

**Reading the score.**

- A low score needs both a correct $\hat J$ and a learned motion that returns to $t_0$'s
  geometry at $T_{\mathrm{ref}}$. Where it does not, $\hat J$ is the observed frame
  warped by that motion, and the score rises.
- In 2D, through-plane motion changes the slice content in a way no in-plane warp
  reproduces. The model must put that change into $\hat J$, which can raise the score
  even when the in-plane separation is right. This does not occur in 3D.
- Which frames qualify depends on $G$. For the z = 100 slice, phases 0, 50, 100 and 150
  qualify (289 of 14,401 frames, every 2.5 s). In 3D, phase 50 differs
  from phase 0 elsewhere in the body by up to 0.64 mm, so a volume may give only the 73
  phase-0 frames (every 10 s).

The displacement of the scored planes, in p0's layout, comes from
[phantoms/moby_motion_slice.py](phantoms/moby_motion_slice.py).

### 3.8 2D inverse runs: two SSIM ranges and time-activity curves

Agreed with the user on 2026-11-27 for 2D inverse runs (protocol E1: every window frame is
reconstructed and scored), implemented in
[evaluation/inverse_evaluate.py](evaluation/inverse_evaluate.py).

- **SSIM with two data ranges.** The headline SSIM is the existing space-time SSIM over
  $(y,x,t)$ (Section 4, "Midpoint SSIM") with data range 1, the normalized truth's range,
  the same for every method. Also reported: the same SSIM with the data range of ProxNF's
  code, $\Delta=\max\hat F-\min\hat F$ over all frames of the reconstruction
  (`applications/proximal_splitting/create_animations.py`, skimage defaults on the whole
  space-time array; the paper, Lozenski et al. 2024, cites Wang et al. 2004 without
  settings). That range differs between methods, so the second SSIM does not put methods on
  one scale; it is reported for comparison with the paper's scoring. On the DCE-MOBY z = 100
  series the truth's range comes from a few pixels (normalized maximum 1, 99% of pixels
  below 0.047), so with range 1 the constant $C_2$ exceeds the local truth variance in most
  body windows (96% at frame 3000) and SSIM changes little between reconstructions.
- **Single-pixel time-activity curves** at one fixed pixel in each of the tumor core
  (`tumor_core`), the tumor shell (`tumor`) and the artery (`artery`). With $\Omega_p$ the
  pixels wholly inside the region (indicator 1) at respiratory phase $p$, over the phases
  of the scored frames,

$$
r^*=\arg\max_{r\in\bigcap_p\Omega_p}\ \min_p\ \operatorname{dist}\bigl(r,\ \Omega_p^{c}\bigr),
\qquad
\operatorname{RRMSE}_c=\frac{\|\hat f(r^*,\cdot)-f(r^*,\cdot)\|_2}{\|f(r^*,\cdot)\|_2},
$$

  dist being the Euclidean distance between pixel centers in pixels (1 next to the
  boundary); ties go to the first pixel in row-major order. The pixel does not follow the
  breathing motion, but lies in its region at every phase, so its truth curve has no
  partial volume and no frames outside the region. On the whole z = 100 series the pixels
  (row y, column x) are core (195, 121), shell (186, 118) and artery (129, 148), at depths
  3.0, 1.4 and 1.4 pixels. The artery's truth stays within about 6% of its pre-injection
  level after injection (about -6% at 40-50 s, +2% after 100 s), so its curve RRMSE mostly
  measures the static level. That pixel lies 7.7 mm below the body outline, where the
  phantom's p0 falls as contrast enters (Section 3.10); the shallower artery segments rise
  1.4-1.7 times.
- **Lesion LAC RRMSE** of Section 3.6 (whole lesion, shell, core) on all scored frames.
- Curves are saved and plotted in raw p0 units; the RRMSEs do not depend on the scale.
  ProxNF itself scores only the lesion LAC (relative L2), with a binary per-frame lesion
  mask; single-pixel curves are not part of its evaluation.

### 3.9 2D inverse runs: curve RRMSE over a time window

Agreed with the user on 2026-12-01 as an additional score next to the whole-series curve
RRMSE of Section 3.8 (single pixels) and 3.6 (lesion LACs), which stay the recorded scores;
implemented in [evaluation/inverse_window_curves.py](evaluation/inverse_window_curves.py)
from a saved `inverse_evaluate` output (no new rendering). With $W$ the frames whose time
lies in $[t_0, t_1]$,

$$
\operatorname{RRMSE}_c^{W}=\frac{\bigl(\sum_{k\in W}(\hat c_k-c_k)^2\bigr)^{1/2}}{\bigl(\sum_{k\in W}c_k^2\bigr)^{1/2}},
$$

the same curves $c$ as the whole-series score (fixed pixels; partial-volume weighted lesion
means). The window chosen by the user is $[-36, 150]$ s on the z = 100 series: the
pre-injection baseline from the series start, the wash-in, and the lesion peaks (97-103 s
in the truth) with the start of the washout; 3,721 frames. The script checks that the same
code over all frames reproduces the saved whole-series scores.

### 3.10 2D inverse runs: one pixel per artery segment

Agreed with the user on 2026-12-08 (all seven segments of the z = 100 slice) as curves next
to the artery pixel of Section 3.8, which stays the recorded artery score; implemented in
[evaluation/inverse_artery_points.py](evaluation/inverse_artery_points.py). Reason: only one
artery segment of the slice has a pixel inside it at every phase, 7.7 mm deep, and there the
phantom's $p_0=\mu_a\Phi(\mu_a)$ (fluence recomputed for each frame) dips below its
pre-injection level at the AIF peak while $\mu_a$ rises (PROGRESS.md, 2026-12-07/08).

- **Segments:** connected pieces (4-connected) of the pixels with artery indicator above 0 at
  some phase of the scored frames, after a one-pixel dilation that joins a moving vessel's
  pieces.
- **Pixel of a segment:** the highest mean indicator over the phases, $\bar w(r)=\frac1P\sum_p w(r,p)$
  (the time-averaged partial volume, phases being equally frequent); ties go to the most phases
  wholly inside ($w=1$), then to the largest worst-phase depth inside as in Section 3.8, then to
  row-major order. The pixel need not lie in the artery at every phase, so its truth curve
  mixes vessel and tissue as the vessel moves (on z = 100 the mean indicators are 0.15-1.00).
- **Names:** A, B, ... from the shallowest, by the distance (mm) to the body outline, the
  filled support ($p_0>10^{-4}\max p_0$) of the mean truth over the first 200 frames (one cycle of
  the respiratory phases, four breaths).
- **Score:** the curve RRMSE of Section 3.8 over all frames and of Section 3.9 over
  $[-36, 150]$ s, at every pixel.
- On z = 100 (row, col; depth; mean indicator; phases wholly inside of 200): A (56, 87), 2.5 mm,
  0.15, 0; B (196, 94), 3.0 mm, 0.69, 129; C (162, 60), 3.4 mm, 0.32, 39; D (109, 170), 4.4 mm,
  0.16, 0; E (112, 165), 5.2 mm, 0.75, 92; F (129, 148), 7.7 mm, 1.00, 200 (the Section 3.8
  pixel); G (117, 145), 8.3 mm, 0.72, 68.

### 3.11 3D runs on the new DCE-MOBY data: fit, motion and intensity against the truth

The user's plan of 2026-12-11 (Overleaf `zeyu_motionIntensityNF`,
`2026_12_11_Plan_3D_Embedding.tex`, eqs. 4-11), for the data in `dce-mobyx/pipeline2`
($p_j$ data, $p^{\mathrm{ref}}_j$ the same frame in the reference configuration, $u_i$ the
displacement of phase $i$: $X\mapsto X+u_i(X)$). Implemented (2026-12-16) in
[evaluation/moby_truth_scores.py](evaluation/moby_truth_scores.py), readers in
[phantoms/moby_truth.py](phantoms/moby_truth.py). The model is
$\hat f(x,t)=\hat J(x+\hat d(x,t),t)$ with $\hat d$ the motion branch (mm) and $\hat J$ the
intensity branch in units of the data divided by $s=\max_{j,x}p_j(x)$.

$$
\operatorname{nRMSE}(a,b)=\frac{\lVert a-b\rVert_2}{\lVert b-\bar b\rVert_2},
$$

with $\bar b$ the mean of $b$. Unlike the RRMSE of Section 3.1 the denominator subtracts the
mean, so the two are not comparable. $\operatorname{nRMSE}=\sqrt{1-R^2}$: 100% is the error
of predicting the constant $\bar b$, and values above 100% are possible.

Beside every nRMSE score ($E_{\mathrm{fit}}$, $E_{\mathrm{int}}$, $E_k$; pooled and per frame)
the merge also reports (user's request, 2026-12-27)
$\operatorname{RRMSE}(a,b)=\lVert a-b\rVert_2/\lVert b\rVert_2$ over the same samples, from the
same sums ($\sum b^2=m_2+n\bar b^2$): 100% is the error of predicting zero. $E_{\mathrm{mot}}$
(eq. 8) divides by $\lVert u\rVert$ itself, so it already has the RRMSE form; it has no nRMSE
counterpart in the records.

- **Body:** $B_j=\{x\in G: p_j(x)>\varepsilon\max_{G}p_j\}$, the maximum over the whole
  248 x 248 x 200 grid $G$ (a box run scores $B_j$ inside its box); $B=B_0$ (frame 0, $t_0$).
  $\varepsilon$ is an input; the user chose $10^{-6}$ (2026-12-16), which gives
  $B_j=\{p_j>0\}$ (every sound frame's smallest positive value is at least
  $2\times10^{-5}\max p_j$).
- **Fit (eq. 6):** $E_{\mathrm{fit}}=\operatorname{nRMSE}(s\hat f,p)$ over all frames $j$ and
  $x\in B_j$, one pooled mean; per frame over $B_j$.
- **Motion (eqs. 7-8):** $e_j(X)=\hat d(X+u_{i(j)}(X),t_j)+u_{i(j)}(X)$ and
  $E_{\mathrm{mot}}=\bigl(\sum_j\sum_{X\in B}\lvert e_j\rvert^2\bigr)^{1/2}/\bigl(\sum_j\sum_{X\in B}\lvert u_{i(j)}\rvert^2\bigr)^{1/2}$
  over all frames; $E_{\mathrm{mot}}(j)$ per frame outside phase 0 ($u_0=0$). Uses only $u$.
  $\hat d$ is queried at $X+u$, which can leave a box run's region; the motion grid then
  clamps the query to the region edge. These points are counted, not removed.
- **Intensity (eq. 9):** $E_{\mathrm{int}}=\operatorname{nRMSE}(s\hat J(X,t_j),p^{\mathrm{ref}}_j(X))$
  over all frames and $X\in B$; per frame.
- **Points (eq. 10):** for a region $c$, the voxel with $\chi^{\mathrm{ref}}_c=1$ (within
  $10^{-6}$) farthest from $\{\chi^{\mathrm{ref}}_c<1\}$ (Euclidean distance between voxel
  centers, on the whole volume); ties go to the first voxel in (x, y, z) C order and are
  counted. Tumor core and tumor: one point each. Artery: one point per connected piece of
  the wholly-inside artery voxels in the box of half width 40 voxels around the tumor-core
  centroid (`plot_TAC.py`: slices $\lfloor c-40\rfloor$ to $\lfloor c+40\rfloor$);
  connectivity 6 or 26, an input until the user chooses. A box run keeps the points inside
  its box; the box run on (161, 93, 65) has no artery points (`--artery-connectivity none`,
  user's choice of 2026-12-16: the main artery's point lies outside that box). The whole
  volume's artery points are still to be chosen.
- **Curves (eq. 11):** $E_k=\operatorname{nRMSE}(s\hat J(X_k,\cdot),p^{\mathrm{ref}}(X_k,\cdot))$
  over all frames and over $t\in[-36,150]$ s.

Frames of the run's excluded phases (`data.excluded_phases`, for damaged files) are left out
of every score: "all frames" means the other window frames. The box run's input excludes no
phase: phases 35-38 of the new data were excluded while damaged (2026-12-16) and added back
after their regeneration (2026-12-17).

Sums are float64 per frame: count, mean, the squared deviations from that mean and the squared
error. Frames pool by Chan et al.'s update of the mean and squared deviations, so the pooled
nRMSE does not depend on how frames are split over processes.

**Aligned scores (agreed with the user 2026-12-27; reported beside the raw scores above, which
do not change).** $\hat f=\hat J(x+\hat d,t)$ does not change when $\hat J$ and $\hat d$ are
reparameterized together by one invertible map of the reference space, and $\hat d(x,t_0)=0$
fixes that map at $t_0$ only, so the raw scores also count the model's choice of reference. The
model's reference holds the tissue point $X$ at $X+e_j(X)$; a fixed reference map
$X\mapsto X+g(X)$ gives $e_j=g$ at every frame. The least-squares fixed map, fitted with the
true motion (simulation only), is the time mean over the $N$ scored frames
$$
\bar g(X)=\frac1N\sum_j e_j(X),\qquad
\sum_j\sum_{X\in B}\lvert e_j\rvert^2=\sum_j\sum_{X\in B}\lvert e_j-\bar g\rvert^2+N\sum_{X\in B}\lvert\bar g\rvert^2
$$
(time-varying error plus reference choice, exactly). The translation-only map is the constant
$g_c$, the mean of $e_j(X)$ over all $j$ and $X\in B$. For $g=\bar g$ and $g=g_c$:
- $E_{\mathrm{mot}}^{\mathrm{al}}=\lVert e-g\rVert/\lVert u\rVert$ (the denominator of eq. 8) and
  the reference-free $\lVert e-g\rVert/\lVert u-\bar u\rVert$ with
  $\bar u(X)=\frac1N\sum_j u_{i(j)}(X)$; $u-\bar u$ is the same for every fixed reference of the
  truth, and it is not zero at the phases where $u\approx0$, so it also gives per-frame values there.
- $E_{\mathrm{int}}^{\mathrm{al}}$: nRMSE and RRMSE of $s\hat J(X+g(X),t_j)$ against
  $p^{\mathrm{ref}}_j(X)$ over all frames and $X\in B$; per frame.
- $E_k^{\mathrm{al}}$: the same at the points, $s\hat J(X_k+g(X_k),t)$ against
  $p^{\mathrm{ref}}(X_k,t)$, over all frames and the window. $\bar g$ exists on $B$ only, so a
  point outside $B$ is left out and listed.
Points $X+g(X)$ outside a box run's region are counted, not removed. Implemented in
[evaluation/moby_aligned_scores.py](evaluation/moby_aligned_scores.py) (a motion step for
$\sum_j e_j$ and $\sum_j u_{i(j)}$, then an aligned step, then a merge that also saves $\bar g$,
$g_c$ and $\bar u$ in `alignment.npz`).

### 3.12 Error analysis of a 3D run (diagnostics, not scores)

Agreed with the user on 2026-12-28, to find the main error sources of a trained 3D run before the
loss or the architecture changes. Everything uses the truth, so it applies to simulation only; the
scores of Section 3.11 do not change. Notation of Section 3.11, with $B=B_0$, all scored frames
$j$, $\delta_j=e_j-\bar g$ (motion error), $v_j=u_{i(j)}-\bar u$ (true motion around its mean),
$w_j=v_j-\delta_j$ (model motion around its mean), and the intensity residual of a fixed map $g$
$$D_g(X,t)=s\hat J(X+g(X),t)-p^{\mathrm{ref}}(X,t).$$
Every share is a share of a squared error summed over $B$ and all frames.

0. **Reference map.** $s\hat J(X+e_j(X),t_j)=s\hat f(X+u_{i(j)}(X),t_j)$, so
   $D_{\bar g}=T+F$ with $F=s\hat J(X+e_j)-p^{\mathrm{ref}}$ and
   $T=s\hat J(X+\bar g)-s\hat J(X+e_j)$; the shares of $T^2$, $F^2$ and $2TF$ add up to 1.
   Beside $\bar g$, $E_{\mathrm{int}}$ is given for
   $g_{\mathrm{rest}}(X)=$ the mean of $\hat d(X,t_j)$ over the frames of the phases at rest
   (RMS $\lvert u\rvert$ over $B$ below $10^{-4}$ mm: phases 0, 50, 100, 150) from frame 200 on.
   There $u=0$, so $e_j=\hat d$ and $X$ is a voxel center that the data observe.
   The motion error with $g$ in place of $\bar g$ is
   $\sum_j\lvert e_j-g\rvert^2=\sum_j\lvert\delta_j\rvert^2+N\lvert g-\bar g\rvert^2$ per voxel, given
   relative to $\sum_j\lvert v_j\rvert^2$.
1. **Static and dynamic.** $\sum_jD^2=N\bar D^2+\sum_j(D-\bar D)^2$ per voxel; the second part is
   split into the span of the top 3 time vectors of $p^{\mathrm{ref}}$ with their means removed
   ("enhancement") and the rest. A pure spatial shift also gives an enhancement part, because the
   contrast at an edge changes with time.
2. **Regions**, disjoint, first match: $X+g(X)$ outside the box; fewer than 4 voxels from a box
   face; at most 2 voxels from a voxel outside the body (distance on the whole volume); interior.
3. **Gradient strata** of $\lvert\nabla\bar p^{\mathrm{ref}}\rvert$ (time mean, central differences,
   divided by the mean of $p^{\mathrm{ref}}$ over $B$), at the percentiles 50, 75, 90, 95 and 99 of
   $B$; $\delta$ and $v$ along and across $\nabla\bar p^{\mathrm{ref}}$; for $B$ and for the interior.
4. **Time subspace.** With $A=(a_k(t_j))$ the learned time coefficients, $\Pi_A$ the projection onto
   their span and $W_g=(b_k(X+g))$,
   $\lVert D_g\rVert^2=\lVert P(I-\Pi_A)\rVert^2+\lVert sW_gA^\top-P\Pi_A\rVert^2$ exactly. The first
   term does not depend on $g$ and is compared with the best rank-3 error of $P$. Both are also
   given without the frames of the first breath in the numerator (the nRMSE denominator stays that
   of all frames).
5. **Spectrum** of $p^{\mathrm{ref}}$, $s\hat J$ and $D$ over whole breaths after the first one (mean
   removed, Hann window): below 0.2 Hz, at the breathing lines (0.4 Hz and harmonics, $\pm2$ bins),
   and elsewhere; "line excess" is the line energy above the median of the bins beside it.
   $p^{\mathrm{ref}}$ enters through its top 20 time vectors.
6. **Motion.** Per voxel $a=\langle w,v\rangle/\lVert v\rVert^2$ and
   $\lVert\delta\rVert^2=(1-a)^2\lVert v\rVert^2+\lVert w-av\rVert^2$ (amplitude, uncorrelated);
   pooled slope and correlation; the part along the breathing direction (first eigenvector of
   $\sum_jv_jv_j^\top$); the part repeated in every breath, $\sum_i\lvert\sum_{j\in i}\delta_j\rvert^2/N_i$
   over the respiratory phases $i$; gain and time lag of $w$ against $v$ at 0.4 and 0.8 Hz.

Intervals are 95% percentile intervals of 1,000 bootstrap draws over blocks of $8^3$ voxels. They
show spatial variation inside one run, not variation between runs or seeds. Implemented in
[evaluation/moby_error_sums.py](evaluation/moby_error_sums.py) (per-voxel sums, on Vista) and
[evaluation/moby_error_analysis.py](evaluation/moby_error_analysis.py) (local).

## 4. Existing evaluation conventions to preserve

- **Temporal domain:** midpoint experiments separately evaluate training-grid
  times and unseen midpoint times. One-cycle and three-cycle results cover
  different domains. Compare them only on explicitly shared evaluation times.
- **Embedding protocol (dce_moby, approved 2026-10-25):** `held_out_split = "none"`
  fits and scores the same, complete set of window frames (`all_window_frames`), as in
  Lozenski et al. 2022. It measures representation only and is reported separately from
  the held-out protocols; their scores are not interchangeable.
- **Alternate held-out split (dce_moby, approved 2026-10-23):** for plateau-schedule
  runs the midpoints are split into validation frames (window frames 1, 5, 9, ...),
  which steer the learning rate, stop and kept weights, and test frames (3, 7,
  11, ...), which are only scored. The test frames are the reported held-out result;
  compare other runs on them with `evaluation.moby_split_eval`, not with their
  all-midpoint `unseen_time_midpoints` scores.
- **Regions:** scalar reports include the full FOV and a rectangular ROI. Each
  image/intensity ROI is the bounding box of positive truth over training and
  midpoint frames, expanded by two pixels and clipped to the image bounds.
  Motion-component ROIs use the observed image's ROI. Motion vector scores
  separately use the full FOV or true observed-object foreground. These selections
  are not interchangeable. Truth-derived ROIs are toy evaluation conventions.
- **Aggregation:** global scalar errors and motion endpoint errors pool selected
  space-time samples. Changing foreground size therefore changes frame weights.
- **Ranges:** image and reference-intensity reports use `data_range=1`.
  Midpoint `ux`/`uy` reports use each component's ground-truth max minus min across
  training and midpoint arrays, with a unit-range fallback for a constant component.
  Cross-dataset component PSNR comparisons need an agreed range convention.
- **Midpoint SSIM:** the top-level `ssim` is computed on the entire space-time
  array with time treated as another windowed dimension. Spatial `per_frame_ssim`
  is saved separately. Current settings are window size 7, uniform weights,
  sample covariance, `K1=0.01`, and `K2=0.03`. Windows do not extend outside the
  evaluated full array or ROI. A too-short axis returns `null`. Arrays above 2^24
  voxels (approved 2026-10-26, for the whole DCE-MOBY series) are scored in time
  chunks with 3-frame halos; this is the same whole-array value up to floating-point
  rounding (relative difference 1.8e-15 on 1,000 DCE-MOBY frames) and is noted in
  `settings.ssim.computation`. Smaller arrays use the single whole-array call unchanged.
- **3D box runs (approved 2026-11-09):** the image metrics of 3D data are computed frame
  block by frame block (`evaluate_sequence_in_blocks`): pooled errors from sums over the
  blocks, per-frame scores unchanged, and the whole-array SSIM by the time-chunk scheme
  above, so the prediction is never held whole and the extra memory does not grow with
  the series (2.4 GiB for 64^3 voxels at 151 and at 600 frames, besides the data). The
  definitions are those of `evaluate_sequence`; tests require agreement to 1e-12, and
  the small 3D test run reproduces its saved metrics to 6e-15. Noted in
  `settings.computation`. 2D runs use the unchanged whole-array code. Since 2026-11-10
  3D runs may also use the midpoint protocol (`training_grid`, `unseen_time_midpoints`:
  even window frames observed, odd frames scored only, one ROI over both); each split
  is streamed the same way.
- **Block SSIM:** only spatial 7-by-7 windows entirely inside the selected mask
  are valid. Overall SSIM averages valid centers across all frames; it is not
  necessarily an equal-weight frame average. Do not mix it with midpoint SSIM.
- **Special values:** scalar RRMSE with zero truth energy is saved as `"undefined"`;
  infinite PSNR as `"Infinity"`; unavailable window scores as `null`. Near-zero
  motion-component frames are suppressed only in RRMSE plotting, not silently
  removed from global errors. Empty-selection handling differs across helpers;
  `motion_scores()` assumes nonempty pooled selections and is not a general
  empty-mask API.
- **No display processing:** metrics use raw predictions. Fixed display clipping
  and GIF interpolation are visualization choices only.

Existing GIF definitions remain in [PROGRESS.md](PROGRESS.md). In particular,
`reference_intensity.gif` queries fixed reference coordinates without motion;
`motion_effect.gif` applies true/predicted motion to true intensity frozen at the
model's reference time t0, with absolute image error in the third panel (definition
updated on 2026-10-15); `motion_only.gif` freezes learned intensity at that time.
The frozen-reference GIF does not replace the existing time-varying intensity
branch-replacement scores in `diagnostics`; numerical metrics are unchanged.
None of these image displays is the displacement vector itself.

## 5. Code and output map

Paths below are relative to `motion_static/`; output paths are relative to a run.
The compact layout changes storage only. Its `schema_version` is a file-format
version, not adoption of the proposed standardized metric protocol.

| Calculation | Implementation | Saved output / key |
|---|---|---|
| Scalar MSE, RMSE, RRMSE, PSNR | [metrics.py](evaluation/metrics.py): `error_metrics()` | `metrics.json`: `image`, `reference_intensity`, `motion_components.{ux,uy}`; `rrmse`, `psnr_db`, `mse`, `rmse` |
| Sequence, frame, ROI, and SSIM evaluation | [metrics.py](evaluation/metrics.py): `evaluate_sequence()`; for 3D data `evaluate_sequence_in_blocks()` via `streamed_image_report()` in [evaluate.py](evaluation/evaluate.py) | `{image,reference_intensity}.unseen_time_midpoints`, `roi`, `per_frame_ssim`, other `per_frame_*` |
| Populate image/intensity/component reports | [evaluate.py](evaluation/evaluate.py): `scalar_report()`, `evaluate()` | One `metrics.json` containing all scalar and branch reports |
| Mean EPE, endpoint RMSE, vector RRMSE | [evaluate.py](evaluation/evaluate.py): `motion_scores()` | `metrics.json`: `motion.midpoint.foreground` and `motion.midpoint.whole_fov`; `mean_endpoint_error_pixels`, `endpoint_rmse_pixels`, `vector_rrmse` |
| Motion diagnostics with per-axis pixel spacing | [branch_metrics.py](evaluation/branch_metrics.py): `motion_statistics()` | Branch-diagnostic summaries; component and endpoint RMSE in pixels |
| Selected-block errors and spatial-window SSIM | [masked_metrics.py](evaluation/masked_metrics.py): `evaluate_masked_sequence()` | Block-run reports, using their distinct mask protocol |
| Fixed-point and region-mean temporal curve errors | [metrics.py](evaluation/metrics.py): `evaluate_sequence()` | `point_curves`, `activity_curve`, including curve `rrmse` |
| DCE-MOBY lesion activity curves and LAC RRMSE (Section 3.6) | [moby_lesion_curves.py](evaluation/moby_lesion_curves.py): `curves_for()`, `scores()` | Separate output folder: `lesion_curves.json` (`scores`, `ss_check`), `lesion_curves.npz`, `lesion_curves.png` |
| 2D inverse runs: SSIM with both ranges, single-pixel curves, lesion LAC (Section 3.8) | [inverse_evaluate.py](evaluation/inverse_evaluate.py): `region_points()`, `render_frames()`, `evaluate_reconstruction()`, `lesion_curves()` | Separate output folder: `inverse_eval.json` (`points`, `runs.RUN.{rrmse, psnr_db, ssim, ssim_proxnf_convention, reconstruction_range, mean_per_frame_ssim, roi, point_curve_rrmse, lesion_lac_rrmse, check_against_saved_metrics}`), `inverse_eval.npz`, `point_curves.png`, `lesion_curves.png`, `per_frame_scores.png` |
| 2D inverse runs: curve RRMSE over a time window (Section 3.9) | [inverse_window_curves.py](evaluation/inverse_window_curves.py): `window_scores()` | Next to the evaluation it reads: `PREFIX_scores.json` (`window_s`, `frames`, `whole_series`, `window`, `whole_series_check_max_difference`), `PREFIX_point_curves.png`, `PREFIX_lesion_curves.png` |
| Error analysis of a 3D run (Section 3.12) | [moby_error_sums.py](evaluation/moby_error_sums.py): `motion_sums()`, `intensity_sums()`; [moby_error_analysis.py](evaluation/moby_error_analysis.py): `analyze()` | Folder `error_analysis/` of the run: `error_analysis.json`; `error_sums.npz` (not in git) |
| 2D inverse runs: one pixel per artery segment (Section 3.10) | [inverse_artery_points.py](evaluation/inverse_artery_points.py): `artery_segment_points()`, `name_by_depth()` | `PREFIX.json` (`points`, `curve_rrmse`, `window_curve_rrmse`, `check`), `PREFIX.npz`, `PREFIX_curves.png` |
| DCE-MOBY reference intensity at reference-configuration frames (Section 3.7) | [moby_reference_intensity.py](evaluation/moby_reference_intensity.py): `configuration_deviation()`, `reference_frames()`, `reference_intensity_scores()` | Separate output folder: `reference_intensity.json` (`qualifying_phases`, `frames`, `scores.RUN.{full_grid,roi}`; `rrmse`, `psnr_db`, `ssim_mean_of_frames`, per-frame lists) |

`motion_scores()` uses one scalar pixel spacing and is currently used on isotropic
toy grids. The separate branch diagnostic supports `(dx,dy)` spacing. Neither
function currently standardizes physical mm or FOV-percent output. Existing
point/mean curve RRMSE is not the demeaned dynamic-intensity metric in Section 3.5.

Implementation checks on 2026-10-14:

- Inspected the functions and their callers above; no metric code was changed.
- Before artifact cleanup, confirmed the early R=2 run stored all four scalar
  reports and motion vector scores. Those old files were subsequently deleted
  at the user's request; this is a historical implementation audit.
- Ran 11 existing focused tests: eight scalar/sequence metric tests, one endpoint
  pixel-unit/foreground test, and two branch motion tests. All passed. These do
  not validate unimplemented proposals or claim exhaustive coverage.
- No training or retrospective rewriting of experiment metrics was performed.

## 6. Decisions still needed before a new common protocol

1. Confirm per-frame spatial SSIM averaging, window settings, and missing-window
   handling; preserve old space-time and block SSIM under their original meanings.
2. Confirm the primary motion unit, physical calibration or FOV normalization,
   and the role/ranges of auxiliary component PSNR and SSIM.
3. Confirm the dynamic-intensity diagnostic, its spatial selection, and time set.
4. Fix common evaluation coordinates, times, regions, and output protocol metadata
   before comparing previously unmatched runs. Historical JSON files do not yet
   carry a unified protocol-version field; do not relabel them as compliant.

## 7. Literature context

- **Tian et al., "Unsupervised Motion-Compensated Decomposition for Cardiac MRI
  Reconstruction via Neural Representation," AAAI-26.** Reviewed the user-supplied
  `00592-AAAI26.TianX-CV.pdf`, especially PDF pages 5-7. Section 5.3/Table 1 report
  reconstructed-image PSNR, SSIM, and cardiac-ROI nRMSE. Section 6.3/Figure 5 and
  Section 6.5/Figure 7 assess DVFs qualitatively through deformation grids and
  arrows. This PDF does not report ground-truth DVF EPE/RMSE/RRMSE, and does not
  specify the nRMSE denominator. Its static canonical image does not address our
  time-varying reference-intensity target; intensity changes are mentioned as a
  future challenge. [Author code repository](https://github.com/MeijiTian/MoCo-INR).
- **Wang et al., "Image Quality Assessment: From Error Visibility to Structural
  Similarity," 2004.** Source for SSIM, not for the proposed temporal aggregation
  or signed-motion interpretation. [Paper](https://www.cns.nyu.edu/pub/Lcv/wang03-reprint.pdf).
- **Middlebury optical-flow evaluation.** Uses average endpoint error as a motion
  accuracy measure. This supports the metric family, not a claim that our backward
  reference-displacement task has the same protocol as optical flow or all PACT
  studies. [Official evaluation](https://vision.middlebury.edu/flow/eval/results/results-e1.php).
