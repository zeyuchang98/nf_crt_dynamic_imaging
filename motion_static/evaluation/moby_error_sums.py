"""Per-voxel sums for the error analysis of a trained 3D dce_moby run (METRICS.md 3.12; agreed with
the user 2026-12-28). No training. The analysis itself, evaluation/moby_error_analysis.py, needs
only these sums and runs locally.

Notation, for X in B = B_0 and the scored frames j (as in moby_aligned_scores.py):
    e_j(X) = d(X + u_j(X), t_j) + u_j(X), g_bar = mean_j e_j, u_bar = mean_j u_j
    delta = e - g_bar (motion error), v = u - u_bar (true motion around its mean)
    P = p_ref_j(X), Q = s J(X + e_j(X), t_j) = s f(X + u_j(X), t_j), T = s J(X + g_bar(X), t_j) - Q

Two steps:
    python -m motion_static.evaluation.moby_error_sums sums --run RUN --out OUT --epsilon EPS \
        --aligned DIR --rank-check DIR [--rank R --world-size W] [--device cuda]
        one read of every p_ref frame, one query of d and one of J per frame
        -> OUT/partials/sums_rank_R_of_W.npz
    python -m motion_static.evaluation.moby_error_sums maps --run RUN --out OUT --epsilon EPS \
        --aligned DIR --rank-check DIR [--device cuda]
        adds the partials and samples the learned spatial bases b_k at X + g(X) for each fixed map g,
        with the learned time coefficients a_k(t_j) -> OUT/error_sums.npz

The intensity is s J(q, t) = s sum_k b_k(q) a_k(t), so for a fixed map g the residual is
D_g = s W_g A^T - P with W_g = b(X + g) (voxels x R) and A = a(t) (frames x R). Every sum of D_g
over time then follows from sum_j P, sum_j P^2 and P Phi for the time functions Phi = [V, A]; V
holds the top time vectors of P (moby_rank_check.py).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from .moby_aligned_scores import body_sha256, load_kind, write_partial
from .moby_truth_scores import BATCH_POINTS, close_inputs, input_meta, scoring_inputs, voxel_points


# A phase is "at rest" when RMS |u| over B is below this (mm); the data give below 4e-8 mm at
# phases 0, 50, 100 and 150, and 0.03 mm one phase later.
REST_RMS_MM = 1e-4
# Harmonics of the breathing frequency kept per voxel for the time lag.
HARMONICS = (1, 2)


# ---------------------------------------------------------------------------------------
# Sums of one respiratory phase, from arrays
# ---------------------------------------------------------------------------------------

def motion_sums(e, u, g_bar, u_bar, waves, at_rest):
    """Per-voxel motion sums of one phase. e: (F, n, 3); u: (n, 3), the same at the F frames;
    waves: (F, H) values exp(-i w_h t_j); at_rest: (F,) frames that define g_rest."""
    count = len(e)
    delta, v = e - g_bar, u - u_bar
    first = delta.sum(axis=0)
    voxel = dict(
        delta=first, v=count * v,
        delta_delta=np.einsum("fna,fnb->nab", delta, delta), v_v=count * v[:, :, None] * v[:, None, :],
        delta_v=first[:, :, None] * v[:, None, :],
        # Error repeated in every breath of this phase: |sum_j delta_j|^2 / F, against sum |delta|^2.
        delta_repeated=np.sum(first ** 2, axis=1) / count,
        delta_wave=np.einsum("fna,fh->nah", delta, waves), v_wave=v[:, :, None] * waves.sum(axis=0),
        e_rest=e[at_rest].sum(axis=0))
    frame = dict(delta_mean=delta.mean(axis=1), v_mean=np.broadcast_to(v.mean(axis=0), (count, 3)).copy(),
                 delta2=np.sum(delta ** 2, axis=(1, 2)), v2=np.full(count, np.sum(v ** 2)),
                 delta_dot_v=np.einsum("fna,na->f", delta, v))
    return voxel, frame


def intensity_sums(truth, moving, aligned, phi):
    """Per-voxel intensity sums of one phase; truth P, moving Q and aligned Q + T: (F, n);
    phi: (F, K) values of the time functions at these frames."""
    fit, shift = moving - truth, aligned - moving
    voxel = dict(p=truth.sum(axis=0), p2=np.sum(truth ** 2, axis=0), p_phi=truth.T @ phi,
                 fit=fit.sum(axis=0), fit2=np.sum(fit ** 2, axis=0), shift2=np.sum(shift ** 2, axis=0),
                 fit_shift=np.sum(fit * shift, axis=0))
    frame = dict(fit2=np.sum(fit ** 2, axis=1), shift2=np.sum(shift ** 2, axis=1),
                 fit_shift=np.sum(fit * shift, axis=1))
    return voxel, frame


def outside(points, bounds):
    """True where a point (last axis x, y, z) leaves the region's extent."""
    bounds = np.asarray(bounds, dtype=np.float64)
    return np.any((points < bounds[:, 0]) | (points > bounds[:, 1]), axis=-1)


def add(total, piece):
    for key, value in piece.items():
        total[key] = total[key] + value if key in total else value


# ---------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------

def saved_inputs(args, own, body):
    """g_bar and u_bar of the aligned scores and the time vectors of the rank check, both checked
    to belong to this model, data and body B."""
    aligned, rank_check = Path(args.aligned), Path(args.rank_check)
    for path in (aligned / "aligned_scores.json", rank_check / "rank_check.json"):
        record = json.loads(path.read_text())
        for key in ("model_sha256", "epsilon", "scale", "window_frames", "region"):
            if record[key] != own[key]:
                raise ValueError(f"{path} has another {key}")
    with np.load(aligned / "alignment.npz") as f:
        if not np.array_equal(f["body"], body):
            raise ValueError("The saved alignment has another body B")
        g_bar, g_c, u_bar = f["g_bar"], f["g_c"], f["u_bar"]
    with np.load(rank_check / "rank_check.npz") as f:
        return dict(g_bar=g_bar, g_c=g_c, u_bar=u_bar, time_vectors=f["time_vectors"])


@torch.no_grad()
def time_coefficients(queries, times):
    """A = a_k(t_j), (frames, R) float64."""
    rows = torch.as_tensor(np.asarray(times), dtype=torch.float32, device=queries.device)[:, None]
    return queries.model.intensity.temporal_coefficients(rows).double().cpu().numpy()


def spatial_basis(queries, points):
    """b_k at (N, 3) points (mm): (N, R) float64."""
    return queries._query(lambda rows: queries.model.intensity.spatial_basis(rows[:, :-1]), points, 0.0).astype(np.float64)


def breath_period(run, times):
    """Seconds per breath: the run's frames per cycle times the frame interval."""
    frames = int(json.loads((Path(run) / "config.json").read_text())["data"]["frames_per_cycle"])
    return frames, frames * float((times[-1] - times[0]) / (len(times) - 1))


def score_sums(args):
    started = time.time()
    inputs = scoring_inputs(args)
    window, window_phases, body, p0 = inputs["window"], inputs["window_phases"], inputs["body"], inputs["p0"]
    queries, scale = inputs["queries"], inputs["scale"]
    own = input_meta(inputs, args)
    saved = saved_inputs(args, own, body)
    times = p0.times[window]
    frames_per_breath, period = breath_period(inputs["run"], times)
    A = time_coefficients(queries, times)
    phi = np.concatenate([saved["time_vectors"], A], axis=1)
    waves = np.exp(-2j * np.pi * np.outer(times, HARMONICS) / period)
    reference = voxel_points(inputs["axes"], tuple(p0.shape), body)
    basis = scale * spatial_basis(queries, reference + saved["g_bar"])

    total, rows, rest_phases = dict(p_box=np.zeros(int(np.prod(p0.shape)))), [], []
    for done, phase in enumerate(inputs["mine"], 1):
        rows_j = np.flatnonzero(window_phases == phase)  # rows of the window, as in phi and waves
        u = inputs["displacements"].read(int(phase)).reshape(-1, 3)[body].astype(np.float64)
        displaced = reference + u
        at_rest = np.zeros(len(rows_j), dtype=bool)
        if np.sqrt(np.mean(np.sum(u ** 2, axis=1))) < REST_RMS_MM:
            rest_phases.append(int(phase))
            at_rest = window[rows_j] >= args.settle_frames
        e, truth, moving = np.empty((len(rows_j), len(body), 3)), [], []
        for k, j in enumerate(rows_j):
            e[k] = queries.motion(displaced, times[j]).astype(np.float64) + u  # eq. 7
            moving.append(scale * queries.intensity(reference + e[k], times[j]).astype(np.float64))
            box = inputs["ref"].read_raw(int(window[j])).reshape(-1).astype(np.float64)
            total["p_box"] += box
            truth.append(box[body])
        voxel, frame = motion_sums(e, u, saved["g_bar"], saved["u_bar"], waves[rows_j], at_rest)
        intensity_voxel, intensity_frame = intensity_sums(np.array(truth), np.array(moving), A[rows_j] @ basis.T,
                                                          phi[rows_j])
        voxel.update(intensity_voxel, rest_count=int(at_rest.sum()),
                     u_outside=len(rows_j) * outside(displaced, p0.fov).astype(np.int64),
                     e_outside=np.count_nonzero(outside(reference + e, p0.fov), axis=0))
        add(total, voxel)
        rows.append(dict(frame, **intensity_frame, frames=window[rows_j]))
        print(f"rank {inputs['rank']}: phase {phase} ({done}/{len(inputs['mine'])}), {len(rows_j)} frames, "
              f"{time.time() - started:.0f} s", flush=True)
    close_inputs(inputs)
    meta = dict(**own, body_sha256=body_sha256(body), rank=inputs["rank"], phases=[int(p) for p in inputs["mine"]],
                rest_phases=rest_phases, settle_frames=args.settle_frames, frames_per_breath=frames_per_breath,
                breath_period_s=period, harmonics=list(HARMONICS), device=args.device, seconds=time.time() - started)
    arrays = {f"voxel_{key}": value for key, value in total.items()}
    arrays.update({(key if key == "frames" else f"frame_{key}"): np.concatenate([row[key] for row in rows])
                   for key in rows[0]})
    path = write_partial(Path(args.out), "sums", inputs, meta, dict(arrays, body=body))
    print(f"rank {inputs['rank']}: wrote {path} in {time.time() - started:.0f} s", flush=True)


def score_maps(args):
    started = time.time()
    out = Path(args.out)
    parts = load_kind(out, "sums")
    args.rank, args.world_size = 0, 1
    inputs = scoring_inputs(args)
    p0, body, queries, scale = inputs["p0"], inputs["body"], inputs["queries"], inputs["scale"]
    own, meta = input_meta(inputs, args), parts[0][1]
    for key in ("model_sha256", "epsilon", "scale", "window_frames", "region"):
        if own[key] != meta[key]:
            raise ValueError(f"The partials have another {key}")
    saved = saved_inputs(args, own, body)
    merged = {}
    for arrays, _ in parts:
        add(merged, {key: value for key, value in arrays.items() if key.startswith("voxel_")})
    order = np.argsort(np.concatenate([arrays["frames"] for arrays, _ in parts]))
    for key in parts[0][0]:
        if key.startswith("frame_"):
            merged[key] = np.concatenate([arrays[key] for arrays, _ in parts])[order]

    reference = voxel_points(inputs["axes"], tuple(p0.shape), body)
    if merged["voxel_rest_count"] == 0:
        raise ValueError("No frame at rest after --settle-frames: g_rest is undefined")
    g_rest = merged["voxel_e_rest"] / merged["voxel_rest_count"]  # u = 0 there, so e = d
    maps = dict(zero=np.zeros_like(reference), g_c=np.broadcast_to(saved["g_c"], reference.shape),
                g_bar=saved["g_bar"], g_rest=g_rest)
    for name, g in maps.items():
        merged[f"basis_{name}"] = scale * spatial_basis(queries, reference + g)
        merged[f"outside_{name}"] = outside(reference + g, p0.fov)
    # Distance (voxels) to the nearest voxel outside the body, on the whole volume so that a box
    # face is not a body edge.
    whole = inputs["whole"].read_raw(0)
    depth = distance_transform_edt(whole > args.epsilon * whole.max())
    merged["body_depth"] = depth[p0.region].reshape(-1)[body]
    times = parts[0][0]["times"]
    merged.update(body=body, times=times, phases=parts[0][0]["phases"], window=parts[0][0]["window"],
                  time_vectors=saved["time_vectors"], A=time_coefficients(queries, times), g_bar=saved["g_bar"],
                  g_rest=g_rest, u_bar=saved["u_bar"])
    close_inputs(inputs)
    meta = dict({key: value for key, value in meta.items() if key not in ("rank", "phases", "rest_phases", "seconds")},
                rest_phases=sorted(p for _, m in parts for p in m["rest_phases"]), spacing_mm=float(p0.spacing[0]),
                maps_code_commit=own["code_commit"],
                seconds_per_process=[m["seconds"] for _, m in parts], maps_seconds=time.time() - started)
    np.savez(out / "error_sums.npz", meta=json.dumps(meta), **merged)
    print(f"wrote {out / 'error_sums.npz'} in {time.time() - started:.0f} s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("sums", "per-voxel sums over this process's phases"), ("maps", "add the partials, sample the bases")):
        step = commands.add_parser(name, help=text)
        step.add_argument("--run", required=True, help="run folder with model.pt and config.json")
        step.add_argument("--out", required=True)
        step.add_argument("--epsilon", type=float, required=True, help="body threshold: p_j > epsilon max p_j")
        step.add_argument("--aligned", required=True, help="folder of the run's aligned scores (alignment.npz)")
        step.add_argument("--rank-check", required=True, help="folder of the run's rank check (time vectors)")
        step.add_argument("--source-root", help="data folder (default: the run's data.source_root)")
        step.add_argument("--device", default="cpu")
        step.add_argument("--batch-points", type=int, default=BATCH_POINTS)
        step.add_argument("--threads", type=int, default=8)
        if name == "sums":
            step.add_argument("--rank", type=int)
            step.add_argument("--world-size", type=int)
            step.add_argument("--settle-frames", type=int, default=200,
                              help="g_rest leaves out the frames before this one (one 200-phase cycle)")
    args = parser.parse_args(argv)
    return dict(sums=score_sums, maps=score_maps)[args.command](args)


if __name__ == "__main__":
    main()
