"""Scores of a 3D dce_moby run against the motion and intensity ground truth of the new
DCE-MOBY data (plan of 2026-12-11, eqs. 6-11; METRICS.md Section 3.11). No training.

Model (run.py `nested_low_rank_hash_nf`): f(x, t) = J(x + d(x, t), t) with the backward
displacement d = model.motion (mm) and the intensity J = model.intensity, in units of the
data divided by s = intensity_scale_value (the training data's maximum). Truth: p0 (data),
p0_ref (the same frames in the reference configuration) and u_i (phase-0 position X moves
to X + u_i(X)), read by phantoms/moby_source.py and phantoms/moby_truth.py.

    nRMSE(a, b) = ||a - b||_2 / ||b - mean(b)||_2                              (eq. 4)
    E_fit = nRMSE(s f, p) over all frames j and x in B_j                       (eq. 6)
    e_j(X) = d(X + u_i(j)(X), t_j) + u_i(j)(X)                                 (eq. 7)
    E_mot = (sum_j sum_{X in B} |e_j|^2)^(1/2) / (sum_j sum_{X in B} |u|^2)^(1/2)   (eq. 8)
    E_int = nRMSE(s J(X, t_j), p_ref_j(X)) over all frames and X in B          (eq. 9)
    E_k = nRMSE(s J(X_k, t_j), p_ref_j(X_k)) over frames, at fixed points X_k  (eq. 11)

Beside each nRMSE (E_fit, E_int, E_k; pooled and per frame) the merge also reports
RRMSE(a, b) = ||a - b||_2 / ||b||_2 from the same sums (user's request, 2026-12-27). E_mot
already divides by |u| without subtracting a mean, so it has the RRMSE form.

B_j = {x in G : p_j(x) > epsilon max_G p_j} is the body of frame j, with the maximum over
the whole grid G (248 x 248 x 200), so a box run scores B_j restricted to its box; B = B_0
(frame 0, t0, respiratory phase 0). Per-frame scores use each frame's own sums; E_mot(j)
is not defined in phase 0 (u_0 = 0) and is stored as NaN, while the pooled E_mot sums over
all frames as eq. 8 does. Points X_k (eq. 10) come from the whole volume's reference
indicators (phantoms/moby_truth.reference_points); a box run keeps those inside its box.
`--artery-connectivity none` leaves out the artery points (tumor core and tumor only).
Frames of the run's excluded phases (data.excluded_phases, moby_source.observed_frames)
are left out of every score and never read.
d is queried at X + u, which may leave a box run's region; the motion grid then clamps the
query to the region's edge. Such points are counted, not removed.

Two steps, so no collective call can time out while processes finish unevenly:
    python -m motion_static.evaluation.moby_truth_scores score --run RUN --out OUT \
        --epsilon EPS --artery-connectivity {6,26,none} [--rank R --world-size W] [--device cuda]
writes OUT/partials/rank_R_of_W.npz for the respiratory phases of process R (default
RANK and WORLD_SIZE from the environment, else 0 and 1), and
    python -m motion_static.evaluation.moby_truth_scores merge --out OUT
checks that the partials cover every scored window frame once and writes truth_scores.json,
per_frame_scores.csv, tac_curves.npz and two figures.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .moby_gifs import git_commit
from .plots import pyplot
from ..phantoms import moby_source
from ..phantoms.moby import file_sha256
from ..phantoms.moby_truth import PhaseDisplacements, reference_indicators, reference_points
from ..run import build_model
from ..streaming import frame_shards


# Points per model call on the device.
BATCH_POINTS = 2 ** 18
# The time window of the wash-in and the tumor peak (plan Section 6b), seconds.
TAC_WINDOW = (-36.0, 150.0)
# Columns of the per-frame nRMSE sums: count, mean of the truth, sum of squared deviations
# of the truth from that mean, sum of squared errors.
STATS = ("count", "mean", "m2", "sse")


# ---------------------------------------------------------------------------------------
# nRMSE and RRMSE from mergeable sums
# ---------------------------------------------------------------------------------------

def frame_stats(prediction, truth):
    """(count, mean, m2, sse) of one set of values, in float64."""
    truth = np.asarray(truth, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    if truth.size == 0:
        return np.zeros(4)
    mean = truth.mean()
    return np.array([truth.size, mean, np.sum((truth - mean) ** 2), np.sum((prediction - truth) ** 2)])


def combine_stats(rows):
    """Pool (count, mean, m2, sse) rows: Chan et al.'s pairwise update of the mean and m2."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    rows = rows[rows[:, 0] > 0]
    if len(rows) == 0:
        return np.zeros(4)
    count = rows[:, 0].sum()
    mean = np.sum(rows[:, 0] * rows[:, 1]) / count
    m2 = np.sum(rows[:, 2]) + np.sum(rows[:, 0] * (rows[:, 1] - mean) ** 2)
    return np.array([count, mean, m2, rows[:, 3].sum()])


def nrmse_of(stats):
    """nRMSE = sqrt(sse / m2) of a stats row (NaN without truth variation)."""
    stats = np.asarray(stats, dtype=np.float64)
    return float(np.sqrt(stats[3] / stats[2])) if stats[2] > 0 else float("nan")


def rrmse_of(stats):
    """RRMSE = sqrt(sse / sum truth^2) of a stats row, with sum truth^2 = m2 + count mean^2
    (NaN for zero truth). Reported beside nRMSE at the user's request (2026-12-27)."""
    stats = np.asarray(stats, dtype=np.float64)
    energy = stats[2] + stats[0] * stats[1] ** 2
    return float(np.sqrt(stats[3] / energy)) if energy > 0 else float("nan")


def nrmse(prediction, truth):
    return nrmse_of(frame_stats(prediction, truth))


def rrmse(prediction, truth):
    return rrmse_of(frame_stats(prediction, truth))


# ---------------------------------------------------------------------------------------
# Model queries
# ---------------------------------------------------------------------------------------

class ModelQueries:
    """The model's image, motion and intensity at (N, 3) points (mm) and one time t."""

    def __init__(self, model, device, batch_points=BATCH_POINTS):
        self.model, self.device, self.batch = model.to(device).eval(), torch.device(device), int(batch_points)

    @torch.no_grad()
    def _query(self, function, points, t):
        points = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        outputs = []
        for start in range(0, len(points), self.batch):
            chunk = points[start:start + self.batch]
            rows = torch.cat([chunk, torch.full((len(chunk), 1), float(t), device=self.device)], dim=1)
            outputs.append(function(rows).reshape(len(chunk), -1).float().cpu())
        if not outputs:
            return np.zeros((0, 1), dtype=np.float32)
        return torch.cat(outputs).numpy()

    def image(self, points, t):
        return self._query(self.model, points, t)[:, 0]

    def intensity(self, points, t):
        return self._query(self.model.intensity, points, t)[:, 0]

    def motion(self, points, t):
        return self._query(self.model.motion, points, t)


def voxel_points(axes, shape, flat):
    """(N, 3) mm centers of the flat (x, y, z) C-order voxel indices `flat` of a region."""
    index = np.unravel_index(np.asarray(flat), shape)
    return np.stack([axes[k][index[k]] for k in range(3)], axis=1)


# ---------------------------------------------------------------------------------------
# One process: the frames of its respiratory phases
# ---------------------------------------------------------------------------------------

def score_phase(queries, scale, epsilon, frames, times, read_p0, read_ref, frame_maximum, u, axes,
                bounds, body, points):
    """Per-frame sums of one respiratory phase.

    frames: series frame indices of this phase; read_p0 / read_ref(frame) -> (x, y, z) raw values
    of the region; frame_maximum(frame, p0) -> max over the whole grid; u: (x, y, z, 3) mm of
    this phase; axes: the region's voxel centers along x, y, z; bounds: (3, 2) its extent (fov);
    body: flat region indices of B; points: flat region indices of the X_k.
    Returns a dict of arrays with one row per frame, and the count of displaced points
    outside the region.
    """
    shape = u.shape[:3]
    reference = voxel_points(axes, shape, body)
    u_body = u.reshape(-1, 3)[body].astype(np.float64)
    displaced = reference + u_body
    bounds = np.asarray(bounds, dtype=np.float64)
    outside = int(np.count_nonzero(np.any((displaced < bounds[:, 0]) | (displaced > bounds[:, 1]), axis=1)))
    point_coordinates = voxel_points(axes, shape, points)
    u2 = float(np.sum(u_body ** 2))
    rows = dict(fit=[], intensity=[], motion=[], body_voxels=[], tac_model=[], tac_truth=[])
    for frame in frames:
        t = times[frame]
        p0 = read_p0(frame)
        inside = np.flatnonzero(p0.reshape(-1) > epsilon * frame_maximum(frame, p0))
        fit = scale * queries.image(voxel_points(axes, shape, inside), t)
        rows["fit"].append(frame_stats(fit, p0.reshape(-1)[inside]))
        rows["body_voxels"].append(len(inside))
        ref = read_ref(frame).reshape(-1)
        intensity = scale * queries.intensity(reference, t)
        rows["intensity"].append(frame_stats(intensity, ref[body]))
        error = queries.motion(displaced, t).astype(np.float64) + u_body  # eq. 7
        rows["motion"].append([float(np.sum(error ** 2)), u2])
        rows["tac_model"].append(scale * queries.intensity(point_coordinates, t))
        rows["tac_truth"].append(ref[points])
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in rows.items()}
    arrays["body_voxels"] = arrays["body_voxels"].astype(np.int64)
    arrays["tac_model"] = arrays["tac_model"].reshape(len(frames), len(points))
    arrays["tac_truth"] = arrays["tac_truth"].reshape(len(frames), len(points))
    return arrays, outside


def run_identity(run):
    config = json.loads((run / "config.json").read_text())
    return dict(run=str(run.resolve()), started_at=config.get("started_at"), status=config.get("status"),
                model_sha256=file_sha256(run / "model.pt"))


def scoring_inputs(args):
    """Everything one scoring process needs, shared with evaluation/moby_aligned_scores.py:
    the model's queries, the p0 / p0_ref / whole-grid sources, the scored window, B = B_0, the
    points X_k (when args.artery_connectivity is given) and this process's respiratory phases.
    Close the three sources with `close_inputs` afterwards."""
    run = Path(args.run)
    rank = args.rank if args.rank is not None else int(os.environ.get("RANK", 0))
    world = args.world_size if args.world_size is not None else int(os.environ.get("WORLD_SIZE", 1))
    if not 0 <= rank < world:
        raise ValueError(f"rank {rank} outside world size {world}")
    checkpoint = torch.load(run / "model.pt", weights_only=True)
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    data = checkpoint["config"]["data"]
    del checkpoint
    if "source_root" not in data:
        raise ValueError("The run did not read the source phase files (data.source_root)")
    root = Path(args.source_root or data["source_root"])
    scale = float(data["intensity_scale_value"])
    box_start, box_shape = data.get("box_start"), data.get("box_shape")
    torch.set_num_threads(args.threads)
    queries = ModelQueries(model, args.device, args.batch_points)

    excluded = data.get("excluded_phases", [])
    p0 = moby_source.SourceFrames(root, box_start, box_shape, kind="p0", excluded_phases=excluded)
    ref = moby_source.SourceFrames(root, box_start, box_shape, kind="p0_ref", excluded_phases=excluded)
    whole = moby_source.SourceFrames(root, excluded_phases=excluded)
    is_box = tuple(p0.shape) != tuple(p0.source_shape)
    if not (np.array_equal(ref.times, p0.times) and np.array_equal(ref.phases, p0.phases)):
        raise ValueError("p0_ref frames do not have the times and phases of p0")
    window = moby_source.observed_frames(data, p0)  # without the frames of excluded phases
    if window[0] != 0:
        raise ValueError("B = B_0 needs frame 0 (t0) in the window")

    def frame_maximum(frame, values):
        return float(whole.read_raw(frame).max()) if is_box else float(values.max())

    # B = B_0: the body at t0, restricted to the region.
    first = p0.read_raw(0)
    body = np.flatnonzero(first.reshape(-1) > args.epsilon * frame_maximum(0, first))

    # X_k from the whole volume's reference indicators; keep those inside the region.
    kept, dropped, box_info = [], [], None
    connectivity_choice = getattr(args, "artery_connectivity", None)
    if connectivity_choice is not None:
        connectivity = None if connectivity_choice == "none" else int(connectivity_choice)
        all_points, box_info = reference_points(reference_indicators(root), p0.spacing[0], connectivity)
        region_start = np.array(p0.box_start)
        for point in all_points:
            local = np.array(point["voxel"]) - region_start
            (kept if np.all((local >= 0) & (local < np.array(p0.shape))) else dropped).append(dict(point, local=local.tolist()))
    point_flat = np.array([np.ravel_multi_index(point["local"], p0.shape) for point in kept], dtype=np.int64)

    window_phases = p0.phases[window]
    phases = np.unique(window_phases)
    return dict(
        run=run, rank=rank, world=world, queries=queries, root=root, scale=scale, excluded=list(excluded),
        p0=p0, ref=ref, whole=whole, axes=(p0.x, p0.y, p0.z), window=window, window_phases=window_phases,
        frame_maximum=frame_maximum, body=body, points=kept, points_dropped=dropped, artery_box=box_info,
        point_flat=point_flat, displacements=PhaseDisplacements(root, box_start, box_shape),
        mine=phases[frame_shards(len(phases), world)[rank]])  # at most one process per phase


def close_inputs(inputs):
    for source in (inputs["p0"], inputs["ref"], inputs["whole"]):
        source.close()


def input_meta(inputs, args):
    """The identity of a process's inputs: equal in every partial of one scoring."""
    p0 = inputs["p0"]
    return dict(
        **run_identity(inputs["run"]), source_root=str(inputs["root"].resolve()), scale=inputs["scale"],
        epsilon=args.epsilon, excluded_phases=inputs["excluded"],
        region=dict(box_start=list(p0.box_start), box_shape=list(p0.shape)),
        window_frames=[int(inputs["window"][0]), int(inputs["window"][-1])], body_voxels=int(len(inputs["body"])),
        world_size=inputs["world"], code_commit=git_commit())


def score(args):
    started = time.time()
    out = Path(args.out)
    inputs = scoring_inputs(args)
    p0, window, window_phases, rank = inputs["p0"], inputs["window"], inputs["window_phases"], inputs["rank"]
    pieces, outside = [], {}
    for done, phase in enumerate(inputs["mine"], 1):
        frames = window[window_phases == phase]
        arrays, outside[int(phase)] = score_phase(
            inputs["queries"], inputs["scale"], args.epsilon, frames, p0.times, p0.read_raw, inputs["ref"].read_raw,
            inputs["frame_maximum"], inputs["displacements"].read(int(phase)), inputs["axes"], p0.fov,
            inputs["body"], inputs["point_flat"])
        arrays["frames"] = frames
        pieces.append(arrays)
        print(f"rank {rank}: phase {phase} ({done}/{len(inputs['mine'])}), {len(frames)} frames, "
              f"{time.time() - started:.0f} s", flush=True)
    close_inputs(inputs)

    merged = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]} if pieces else {}
    meta = dict(
        **input_meta(inputs, args), artery_connectivity=args.artery_connectivity, points=inputs["points"],
        points_outside_region=inputs["points_dropped"], artery_box=inputs["artery_box"],
        phases=[int(p) for p in inputs["mine"]], displaced_outside_region=outside, rank=rank,
        device=args.device, batch_points=args.batch_points, seconds=time.time() - started)
    (out / "partials").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "partials" / f"rank_{rank}_of_{inputs['world']}.npz", meta=json.dumps(meta),
                        window=window, times=p0.times[window], phases=window_phases, **merged)
    print(f"rank {rank}: wrote {len(merged.get('frames', []))} frames in {time.time() - started:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------------------

SHARED_META = ("run", "started_at", "model_sha256", "source_root", "scale", "epsilon", "artery_connectivity",
               "excluded_phases", "region", "window_frames", "body_voxels", "points", "points_outside_region", "artery_box",
               "world_size", "code_commit")


def load_partials(out):
    files = sorted((Path(out) / "partials").glob("rank_*_of_*.npz"))
    if not files:
        raise FileNotFoundError(f"No partials in {Path(out) / 'partials'}")
    parts = []
    for path in files:
        with np.load(path) as f:
            parts.append(({key: f[key] for key in f.files if key != "meta"}, json.loads(str(f["meta"]))))
    world = parts[0][1]["world_size"]
    ranks = sorted(meta["rank"] for _, meta in parts)
    if ranks != list(range(world)):
        raise ValueError(f"Partials of ranks {ranks}, expected 0..{world - 1}")
    for arrays, meta in parts[1:]:
        for key in SHARED_META:
            if meta[key] != parts[0][1][key]:
                raise ValueError(f"Partials disagree on {key}")
        for key in ("window", "times", "phases"):
            if not np.array_equal(arrays[key], parts[0][0][key]):
                raise ValueError(f"Partials disagree on {key}")
    return parts


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {}
    p10, median, p90, p99 = np.percentile(values, [10, 50, 90, 99])
    return dict(frames=int(values.size), median=float(median), p10=float(p10), p90=float(p90), p99=float(p99),
                min=float(values.min()), max=float(values.max()))


def merge(args):
    out = Path(args.out)
    parts = load_partials(out)
    meta = parts[0][1]
    window = parts[0][0]["window"]  # the scored window frames, the same in every partial
    keys = [key for key in parts[0][0] if key not in ("window", "times", "phases")]
    combined = {key: np.concatenate([arrays[key] for arrays, _ in parts if key in arrays]) for key in keys}
    order = np.argsort(combined["frames"])
    combined = {key: value[order] for key, value in combined.items()}
    if not np.array_equal(combined["frames"], window):
        raise ValueError("The partials do not cover every scored window frame exactly once")
    times, phases = parts[0][0]["times"], parts[0][0]["phases"]  # every process stores the whole window's

    fit, intensity, motion = combined["fit"], combined["intensity"], combined["motion"]
    fit_frames = np.array([nrmse_of(row) for row in fit])
    intensity_frames = np.array([nrmse_of(row) for row in intensity])
    fit_frames_rrmse = np.array([rrmse_of(row) for row in fit])
    intensity_frames_rrmse = np.array([rrmse_of(row) for row in intensity])
    with np.errstate(invalid="ignore", divide="ignore"):
        motion_frames = np.sqrt(motion[:, 0] / motion[:, 1])
    motion_frames[motion[:, 1] == 0] = np.nan  # phase 0: u = 0
    motion_pooled = float(np.sqrt(motion[:, 0].sum() / motion[:, 1].sum()))

    in_window = (times >= TAC_WINDOW[0]) & (times <= TAC_WINDOW[1])
    curves = []
    for k, point in enumerate(meta["points"]):
        model_curve, truth_curve = combined["tac_model"][:, k], combined["tac_truth"][:, k]
        curves.append(dict(point, nrmse_all_frames=nrmse(model_curve, truth_curve),
                           nrmse_window=nrmse(model_curve[in_window], truth_curve[in_window]),
                           rrmse_all_frames=rrmse(model_curve, truth_curve),
                           rrmse_window=rrmse(model_curve[in_window], truth_curve[in_window])))

    worst = lambda values: [dict(frame=int(window[i]), time=float(times[i]), phase=int(phases[i]),
                                 value=float(values[i])) for i in np.argsort(np.nan_to_num(values, nan=-1))[::-1][:5]]
    report = dict(
        definitions="METRICS.md Section 3.11; plan of 2026-12-11, eqs. 4-11",
        **{key: meta[key] for key in ("run", "started_at", "model_sha256", "source_root", "scale", "epsilon",
                                      "artery_connectivity", "excluded_phases", "region", "window_frames",
                                      "code_commit")},
        scored_frames=int(len(window)),
        processes=meta["world_size"], score_seconds_per_process=[m["seconds"] for _, m in parts],
        body=dict(reference_voxels=meta["body_voxels"], frame_voxels=summary(combined["body_voxels"])),
        fit=dict(nrmse=nrmse_of(combine_stats(fit)), rrmse=rrmse_of(combine_stats(fit)), per_frame=summary(fit_frames),
                 per_frame_rrmse=summary(fit_frames_rrmse), worst_frames=worst(fit_frames)),
        # E_mot (eq. 8) divides by |u| itself, with no mean subtracted: it is of the RRMSE form.
        motion=dict(e_mot=motion_pooled, per_frame_outside_phase_0=summary(motion_frames),
                    worst_frames=worst(motion_frames),
                    rms_error_mm=float(np.sqrt(motion[:, 0].sum() / (len(window) * meta["body_voxels"]))),
                    rms_displacement_mm=float(np.sqrt(motion[:, 1].sum() / (len(window) * meta["body_voxels"]))),
                    displaced_points_outside_region=dict(
                        max_over_phases=max(max(m["displaced_outside_region"].values(), default=0) for _, m in parts),
                        phases_with_any=sum(sum(v > 0 for v in m["displaced_outside_region"].values()) for _, m in parts))),
        intensity=dict(e_int=nrmse_of(combine_stats(intensity)), rrmse=rrmse_of(combine_stats(intensity)),
                       per_frame=summary(intensity_frames), per_frame_rrmse=summary(intensity_frames_rrmse),
                       worst_frames=worst(intensity_frames)),
        time_activity_curves=dict(window_seconds=list(TAC_WINDOW), window_frames=int(in_window.sum()), points=curves,
                                  points_outside_region=meta["points_outside_region"], artery_box=meta["artery_box"]))
    (out / "truth_scores.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "per_frame_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time", "phase", "body_voxels", "e_fit", "e_fit_rrmse", "e_int", "e_int_rrmse",
                         "e_mot"])
        for i, frame in enumerate(window):
            writer.writerow([int(frame), f"{times[i]:.2f}", int(phases[i]), int(combined["body_voxels"][i]),
                             f"{fit_frames[i]:.6g}", f"{fit_frames_rrmse[i]:.6g}", f"{intensity_frames[i]:.6g}",
                             f"{intensity_frames_rrmse[i]:.6g}", f"{motion_frames[i]:.6g}"])
    np.savez_compressed(out / "tac_curves.npz", times=times, model=combined["tac_model"], truth=combined["tac_truth"],
                        names=np.array([point["name"] for point in meta["points"]]))
    plot_scores(out / "per_frame_scores.png", times, (fit_frames, fit_frames_rrmse),
                (intensity_frames, intensity_frames_rrmse), motion_frames)
    plot_curves(out / "tac_curves.png", times, combined["tac_model"], combined["tac_truth"], curves)
    print(f"nRMSE: E_fit {report['fit']['nrmse']:.4%}, E_int {report['intensity']['e_int']:.4%}; "
          f"RRMSE: E_fit {report['fit']['rrmse']:.4%}, E_int {report['intensity']['rrmse']:.4%}; "
          f"E_mot {motion_pooled:.4%}; wrote {out / 'truth_scores.json'}", flush=True)
    return report


def plot_scores(path, times, fit, intensity, motion):
    """fit and intensity: (nRMSE, RRMSE) per frame; motion: E_mot per frame."""
    plt = pyplot(path.parent)
    figure, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, (n_values, r_values), title in zip(axes[:2], (fit, intensity),
                                               ("E_fit(j), body B_j", "E_int(j), reference body B")):
        ax.plot(times, 100 * n_values, lw=0.4, label="nRMSE")
        ax.plot(times, 100 * r_values, lw=0.4, label="RRMSE")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylabel("%")
        ax.set_title(title, fontsize=9)
    axes[2].plot(times, 100 * motion, lw=0.4)
    axes[2].set_ylabel("%")
    axes[2].set_title("E_mot(j) = |e| / |u|, reference body B", fontsize=9)
    axes[-1].set_xlabel("time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_curves(path, times, model, truth, curves):
    plt = pyplot(path.parent)
    count = max(1, len(curves))
    figure, axes = plt.subplots(count, 2, figsize=(11, 2.0 * count), squeeze=False)
    in_window = (times >= TAC_WINDOW[0]) & (times <= TAC_WINDOW[1])
    for k, curve in enumerate(curves):
        for ax, selected in zip(axes[k], (slice(None), in_window)):
            ax.plot(times[selected], truth[selected, k], color="0.2", lw=0.6, label="p_ref")
            ax.plot(times[selected], model[selected, k], color="tab:red", lw=0.6, label="s J")
        axes[k, 0].set_title(f"{curve['name']} voxel {curve['voxel']}: nRMSE {curve['nrmse_all_frames']:.2%}, "
                             f"RRMSE {curve['rrmse_all_frames']:.2%}", fontsize=8)
        axes[k, 1].set_title(f"t in [{TAC_WINDOW[0]:g}, {TAC_WINDOW[1]:g}] s: nRMSE {curve['nrmse_window']:.2%}, "
                             f"RRMSE {curve['rrmse_window']:.2%}", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score", help="one process: the frames of its respiratory phases")
    scoring.add_argument("--run", required=True, help="run folder with model.pt and config.json")
    scoring.add_argument("--out", required=True)
    scoring.add_argument("--epsilon", type=float, required=True, help="body threshold: p_j > epsilon max p_j")
    scoring.add_argument("--artery-connectivity", choices=("6", "26", "none"), required=True,
                         help="artery pieces' connectivity, or none: no artery points")
    scoring.add_argument("--source-root", help="data folder (default: the run's data.source_root)")
    scoring.add_argument("--rank", type=int)
    scoring.add_argument("--world-size", type=int)
    scoring.add_argument("--device", default="cpu")
    scoring.add_argument("--batch-points", type=int, default=BATCH_POINTS)
    scoring.add_argument("--threads", type=int, default=8)
    merging = commands.add_parser("merge", help="combine every process's partial sums")
    merging.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return score(args) if args.command == "score" else merge(args)


if __name__ == "__main__":
    main()
