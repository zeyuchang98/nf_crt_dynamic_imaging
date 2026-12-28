"""Best rank of the true motion-free intensity p_ref of a 3D dce_moby run's region (user's
request, 2026-12-27: settle the intensity rank R before other changes). No model is scored.

P holds p_ref_j(X) for X in B (B = B_0, as in the truth scores) and every scored frame j, with no
mean removed: the model's rank R counts the static intensity too. By Eckart-Young the truncated
SVD P_R is the best rank-R approximation in the Frobenius norm, so no rank-R intensity J can have
a lower pooled error against p_ref than P_R; this holds for RRMSE and for nRMSE, whose
denominator does not depend on the approximation. From the time Gram matrix G = P^T P (frames x
frames, float64) with eigenvalues sigma_k^2 and eigenvectors v_k:

    |P - P_R|^2 = trace G - sum_{k <= R} sigma_k^2
    RRMSE_R = |P - P_R| / |P|,   nRMSE_R = |P - P_R| / |P - mean P|   (pooled, as E_int, METRICS 3.11)
    frame j:  |P_j - (P_R)_j|^2 = G_jj - sum_{k <= R} sigma_k^2 v_k(j)^2
    point X_k: the curve P(X_k, .) against its projection P(X_k, .) V_R V_R^T   (as E_k)

The data-only rule, which real data allow (no p_ref there): the same for the data p over the
frames of one respiratory phase (fixed geometry; 72 or 73 frames 10 s apart), for each phase in
--phases. At phase 0, u = 0, so p = p_ref there.

    python -m motion_static.evaluation.moby_rank_check --run RUN --out OUT --epsilon 1e-6 \
        --artery-connectivity none [--max-rank 20] [--phases 0 25] [--device cuda]
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .moby_truth_scores import BATCH_POINTS, TAC_WINDOW, close_inputs, input_meta, nrmse, rrmse, scoring_inputs
from .plots import pyplot


# Voxel columns per block of the Gram product.
BLOCK = 8192


def gram(frames_by_voxels, device="cpu", block=BLOCK):
    """G = A A^T in float64 for A (frames, voxels) float32, accumulated over blocks of voxels."""
    count = frames_by_voxels.shape[0]
    result = torch.zeros((count, count), dtype=torch.float64, device=device)
    for start in range(0, frames_by_voxels.shape[1], block):
        piece = torch.as_tensor(np.ascontiguousarray(frames_by_voxels[:, start:start + block]), device=device).double()
        result += piece @ piece.T
    return result


def spectrum(gram_matrix):
    """Eigenvalues (descending, negatives from rounding set to 0) and eigenvectors of a Gram matrix."""
    values, vectors = torch.linalg.eigh(gram_matrix)
    values, vectors = values.flip(0).clamp(min=0), vectors.flip(1)
    return values.cpu().numpy(), vectors.cpu().numpy()


def rank_errors(gram_matrix, values, vectors, frame_sums, voxels, max_rank):
    """Pooled and per-frame errors of the best rank-R approximations, R = 1..max_rank.

    frame_sums: sum over the voxels of each frame (the column sums of P); voxels: rows of P.
    Returns a dict of arrays indexed by R - 1 (per frame: (max_rank, frames)).
    """
    diagonal = (torch.diagonal(gram_matrix).cpu().numpy() if torch.is_tensor(gram_matrix)
                else np.diag(gram_matrix)).astype(np.float64)
    energy = float(diagonal.sum())
    centered = energy - float(frame_sums.sum()) ** 2 / (voxels * len(diagonal))
    ranks = min(max_rank, len(values))
    residual = np.maximum(energy - np.cumsum(values[:ranks]), 0.0)
    frame_residual = np.maximum(diagonal[None, :] - np.cumsum(values[:ranks, None] * vectors[:, :ranks].T ** 2, axis=0), 0)
    frame_centered = diagonal - frame_sums ** 2 / voxels
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(rank=np.arange(1, ranks + 1), sigma=np.sqrt(values[:ranks]), rrmse=np.sqrt(residual / energy),
                    nrmse=np.sqrt(residual / centered), frame_rrmse=np.sqrt(frame_residual / diagonal),
                    frame_nrmse=np.sqrt(frame_residual / frame_centered))


def read_matrix(source, frames, body, label, started):
    """(frames, |B|) float32 of one source over B, and the column sums in float64."""
    matrix = np.empty((len(frames), len(body)), dtype=np.float32)
    for k, frame in enumerate(frames):
        matrix[k] = source.read_raw(int(frame)).reshape(-1)[body]
        if (k + 1) % 1000 == 0:
            print(f"{label}: read {k + 1}/{len(frames)} frames, {time.time() - started:.0f} s", flush=True)
    return matrix, matrix.sum(axis=1, dtype=np.float64)


def table_rows(errors):
    return [dict(rank=int(r), sigma=float(s), rrmse=float(a), nrmse=float(b),
                 frame_rrmse_median=float(np.nanmedian(fa)), frame_rrmse_max=float(np.nanmax(fa)),
                 frame_nrmse_median=float(np.nanmedian(fb)), frame_nrmse_max=float(np.nanmax(fb)))
            for r, s, a, b, fa, fb in zip(errors["rank"], errors["sigma"], errors["rrmse"], errors["nrmse"],
                                          errors["frame_rrmse"], errors["frame_nrmse"])]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run folder: its data settings give the region and frames")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epsilon", type=float, required=True, help="body threshold of B = B_0, as the truth scores")
    parser.add_argument("--artery-connectivity", choices=("6", "26", "none"), required=True)
    parser.add_argument("--max-rank", type=int, default=20)
    parser.add_argument("--phases", type=int, nargs="*", default=[0, 25], help="phases for the data-only rule")
    parser.add_argument("--source-root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    args.rank, args.world_size, args.batch_points = 0, 1, BATCH_POINTS
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    inputs = scoring_inputs(args)
    window, body, times = inputs["window"], inputs["body"], inputs["p0"].times
    matrix, frame_sums = read_matrix(inputs["ref"], window, body, "p_ref", started)
    read_seconds = time.time() - started
    gram_matrix = gram(matrix, args.device)
    values, vectors = spectrum(gram_matrix)
    errors = rank_errors(gram_matrix, values, vectors, frame_sums, len(body), args.max_rank)
    del gram_matrix

    # The point curves and their best rank-R curves: the projection onto the top R time vectors.
    point_rows = np.searchsorted(body, inputs["point_flat"])
    in_window = (times[window] >= TAC_WINDOW[0]) & (times[window] <= TAC_WINDOW[1])
    curves = []
    for point, row in zip(inputs["points"], point_rows):
        if row >= len(body) or body[row] != np.ravel_multi_index(point["local"], inputs["p0"].shape):
            continue  # not in B
        truth = matrix[:, row].astype(np.float64)
        rows = []
        for rank in errors["rank"]:
            basis = vectors[:, :rank]
            model = basis @ (basis.T @ truth)
            rows.append(dict(rank=int(rank), nrmse_all_frames=nrmse(model, truth), rrmse_all_frames=rrmse(model, truth),
                             nrmse_window=nrmse(model[in_window], truth[in_window]),
                             rrmse_window=rrmse(model[in_window], truth[in_window])))
        curves.append(dict(point, by_rank=rows))
    del matrix

    # The data-only rule: the data p over the frames of one respiratory phase.
    phases = {}
    for phase in args.phases:
        frames = window[inputs["window_phases"] == phase]
        if len(frames) == 0:
            continue
        data, sums = read_matrix(inputs["p0"], frames, body, f"p, phase {phase}", started)
        phase_gram = gram(data, args.device)
        phase_values, phase_vectors = spectrum(phase_gram)
        phases[int(phase)] = dict(frames=int(len(frames)), values=phase_values, rows=table_rows(
            rank_errors(phase_gram, phase_values, phase_vectors, sums, len(body), args.max_rank)))
    close_inputs(inputs)

    report = dict(
        definitions=__doc__.split("\n\n")[1].replace("\n", " "),
        **input_meta(inputs, args), artery_connectivity=args.artery_connectivity, device=args.device,
        frames=int(len(window)), seconds=dict(read=read_seconds, total=time.time() - started),
        p_ref_all_frames=table_rows(errors), points=curves,
        data_one_phase={str(p): dict(frames=v["frames"], rows=v["rows"]) for p, v in phases.items()})
    (out / "rank_check.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out / "rank_check.npz", eigenvalues=values, time_vectors=vectors[:, :args.max_rank],
                        times=times[window], frame_rrmse=errors["frame_rrmse"], frame_nrmse=errors["frame_nrmse"],
                        **{f"phase_{p}_eigenvalues": v["values"] for p, v in phases.items()})
    plot(out / "rank_check.png", errors, phases, times[window], vectors, values)
    for row in report["p_ref_all_frames"][:8]:
        print(f"R = {row['rank']}: RRMSE {row['rrmse']:.4%}, nRMSE {row['nrmse']:.4%}", flush=True)
    print(f"wrote {out / 'rank_check.json'} in {time.time() - started:.0f} s", flush=True)
    return report


def plot(path, errors, phases, times, vectors, values, shown=6):
    plt = pyplot(path.parent)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].semilogy(errors["rank"], 100 * errors["rrmse"], "o-", ms=3, label="p_ref, all frames: RRMSE")
    axes[0].semilogy(errors["rank"], 100 * errors["nrmse"], "s-", ms=3, label="p_ref, all frames: nRMSE")
    for phase, entry in phases.items():
        ranks = [row["rank"] for row in entry["rows"]]
        axes[0].semilogy(ranks, [100 * row["rrmse"] for row in entry["rows"]], "--", lw=0.9,
                         label=f"data p, phase {phase} only ({entry['frames']} frames): RRMSE")
    axes[0].set_xlabel("rank R")
    axes[0].set_ylabel("best rank-R error (%)")
    axes[0].set_title("Error of the truncated SVD over B", fontsize=9)
    axes[0].grid(True, which="both", lw=0.3)
    axes[0].legend(fontsize=7)
    for k in range(min(shown, vectors.shape[1])):
        axes[1].plot(times, np.sqrt(values[k]) * vectors[:, k] / np.sqrt(values[0]), lw=0.6, label=f"k = {k + 1}")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("Time vectors sigma_k v_k(t) / sigma_1", fontsize=9)
    axes[1].legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
