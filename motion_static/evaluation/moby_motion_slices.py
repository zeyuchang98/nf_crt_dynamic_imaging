"""True and learned motion of a 3D dce_moby run as arrows on three planes through one voxel
(METRICS.md 3.11, eq. 7). A picture of the motion/intensity split; no training, no new score.

The truth moves the phase-0 position X to X + u_i(X) (disp files, mm). The model's d is a
backward map, f(x, t) = J(x + d(x, t), t): the voxel at x shows the reference point x + d(x, t).
Its forward displacement of X is therefore u_hat(X) = -d(X + u(X), t), queried where the truth
puts X, and the motion error of eq. 7 is e = d(X + u, t) + u = u - u_hat. The figure draws, per
frame, u over p_ref (the true reference image), u_hat over s J (the model's reference image,
same gray scale) and e over |e|, with the plane's two components as arrows.

    python -m motion_static.evaluation.moby_motion_slices extract --run RUN --out OUT \
        --frames F [F ...] --center X Y Z [--epsilon 1e-6] [--device cuda]
reads the model and the data (on Vista: in a Slurm job) and writes OUT/motion_slices.npz and
OUT/motion_summary.json (per frame, over the whole body B = B_0 of the region: mean vector,
per-component RMS and RMS magnitude of u, u_hat and e, and the RMS of e minus its mean, i.e.
what is left of e after the best uniform translation). --center is a voxel of the region
(local indices). Then
    python -m motion_static.evaluation.moby_motion_slices plot --out OUT [--frames F ...] [--plane xz]
draws OUT/motion_arrows_<plane>.png from that file, anywhere.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .moby_gifs import git_commit
from .moby_truth_scores import ModelQueries, run_identity, voxel_points
from .plots import pyplot
from ..phantoms import moby_source
from ..phantoms.moby_truth import PhaseDisplacements
from ..run import build_model

AXES = "xyz"
PLANES = ("xy", "xz", "yz")  # each fixes the remaining axis at the center voxel


def plane_index(plane, center, shape):
    """Flat C-order region indices of one plane through `center`, as an (n_a, n_b) array."""
    a, b = AXES.index(plane[0]), AXES.index(plane[1])
    fixed = ({0, 1, 2} - {a, b}).pop()
    grids = [None, None, None]
    grids[a], grids[b] = np.meshgrid(np.arange(shape[a]), np.arange(shape[b]), indexing="ij")
    grids[fixed] = np.full(grids[a].shape, center[fixed])
    return np.ravel_multi_index(grids, shape)


def vector_summary(v):
    """Mean vector, per-component RMS, RMS magnitude, and RMS of v minus its mean (mm)."""
    v = np.asarray(v, dtype=np.float64)
    mean = v.mean(axis=0)
    return dict(mean=mean.tolist(), rms_components=np.sqrt(np.mean(v ** 2, axis=0)).tolist(),
                rms=float(np.sqrt(np.mean(np.sum(v ** 2, axis=1)))),
                rms_after_mean=float(np.sqrt(np.mean(np.sum((v - mean) ** 2, axis=1)))))


def extract(args):
    run, out = Path(args.run), Path(args.out)
    checkpoint = torch.load(run / "model.pt", weights_only=True)
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    data = checkpoint["config"]["data"]
    del checkpoint
    root = Path(args.source_root or data["source_root"])
    scale = float(data["intensity_scale_value"])
    box_start, box_shape = data.get("box_start"), data.get("box_shape")
    torch.set_num_threads(args.threads)
    queries = ModelQueries(model, args.device)

    excluded = data.get("excluded_phases", [])
    p0 = moby_source.SourceFrames(root, box_start, box_shape, kind="p0", excluded_phases=excluded)
    ref = moby_source.SourceFrames(root, box_start, box_shape, kind="p0_ref", excluded_phases=excluded)
    whole = moby_source.SourceFrames(root, excluded_phases=excluded)
    is_box = tuple(p0.shape) != tuple(p0.source_shape)
    shape, axes = tuple(p0.shape), (p0.x, p0.y, p0.z)
    center = [int(c) for c in args.center]
    if not all(0 <= c < n for c, n in zip(center, shape)):
        raise ValueError(f"center {center} outside the region {shape}")
    if any(int(p0.phases[f]) in excluded for f in args.frames):
        raise ValueError("A requested frame belongs to an excluded phase")

    # B = B_0, as in moby_truth_scores (eq. 5 with frame 0).
    first = p0.read_raw(0)
    maximum = float(whole.read_raw(0).max()) if is_box else float(first.max())
    body_mask = first > args.epsilon * maximum
    body = np.flatnonzero(body_mask.reshape(-1))
    body_points = voxel_points(axes, shape, body)
    planes = {plane: plane_index(plane, center, shape) for plane in PLANES}

    displacements = PhaseDisplacements(root, box_start, box_shape)
    arrays = {f"{plane}_{name}": [] for plane in PLANES for name in ("u", "u_hat", "p_ref", "J", "p", "f")}
    summaries = []
    for frame in args.frames:
        phase, t = int(p0.phases[frame]), float(p0.times[frame])
        u = displacements.read(phase).reshape(-1, 3).astype(np.float64)
        p_ref, p = ref.read_raw(frame).reshape(-1), p0.read_raw(frame).reshape(-1)
        d_body = queries.motion(body_points + u[body], t).astype(np.float64)
        summaries.append(dict(frame=int(frame), time=t, phase=phase, u=vector_summary(u[body]),
                              u_hat=vector_summary(-d_body), e=vector_summary(d_body + u[body])))
        for plane, index in planes.items():
            flat = index.reshape(-1)
            points = voxel_points(axes, shape, flat)
            arrays[f"{plane}_u"].append(u[flat].reshape(*index.shape, 3))
            arrays[f"{plane}_u_hat"].append(-queries.motion(points + u[flat], t).reshape(*index.shape, 3))
            arrays[f"{plane}_p_ref"].append(p_ref[flat].reshape(index.shape))
            arrays[f"{plane}_p"].append(p[flat].reshape(index.shape))
            arrays[f"{plane}_J"].append(scale * queries.intensity(points, t).reshape(index.shape))
            arrays[f"{plane}_f"].append(scale * queries.image(points, t).reshape(index.shape))
        print(f"frame {frame} (phase {phase}, t {t:.2f} s): RMS |u| {summaries[-1]['u']['rms']:.3f} mm, "
              f"RMS |e| {summaries[-1]['e']['rms']:.3f} mm, mean e {np.round(summaries[-1]['e']['mean'], 3)} mm",
              flush=True)
    for source in (p0, ref, whole):
        source.close()

    meta = dict(**run_identity(run), source_root=str(root.resolve()), scale=scale, epsilon=args.epsilon,
                region=dict(box_start=list(p0.box_start), box_shape=list(shape)), center=center,
                body_voxels=int(len(body)), code_commit=git_commit(), frames=summaries)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "motion_slices.npz", meta=json.dumps(meta), frames=np.array(args.frames),
                        x=p0.x, y=p0.y, z=p0.z, **{f"{plane}_body": body_mask.reshape(-1)[index]
                                                   for plane, index in planes.items()},
                        **{key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()})
    (out / "motion_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def plot(args):
    out = Path(args.out)
    with np.load(out / "motion_slices.npz") as f:
        saved = {key: f[key] for key in f.files}
    meta = json.loads(str(saved["meta"]))
    frames = list(saved["frames"])
    rows = [frames.index(frame) for frame in (args.frames or frames)]
    summaries = [meta["frames"][k] for k in rows]
    plane = args.plane
    if plane == "auto":  # the two components in which the true motion is largest
        strongest = max(summaries, key=lambda s: s["u"]["rms"])["u"]["rms_components"]
        plane = "".join(sorted((AXES[k] for k in np.argsort(strongest)[-2:]), key=AXES.index))
    a, b = AXES.index(plane[0]), AXES.index(plane[1])
    fixed = ({0, 1, 2} - {a, b}).pop()
    coords = [saved["x"], saved["y"], saved["z"]]
    extent = [coords[a][0], coords[a][-1], coords[b][0], coords[b][-1]]
    body = saved[f"{plane}_body"]
    step = args.step
    grid_a, grid_b = np.meshgrid(coords[a], coords[b], indexing="ij")
    keep = np.zeros_like(body)
    keep[::step, ::step] = True
    keep &= body
    fields = {name: saved[f"{plane}_{name}"][rows] for name in ("u", "u_hat", "p_ref", "J")}
    error = fields["u"] - fields["u_hat"]  # e = d(X + u) + u = u - u_hat
    # One arrow scale for every panel: the longest in-plane arrow drawn spans `step` voxels.
    longest = max(np.hypot(v[..., a], v[..., b])[:, keep].max() for v in (fields["u"], fields["u_hat"], error))
    spacing = coords[a][1] - coords[a][0]
    magnify = step * spacing / longest if longest > 0 else 1.0

    magnitudes = np.linalg.norm(error, axis=-1)
    error_max = max(float(magnitudes[:, body].max()), 1e-9)  # one |e| color scale for every row

    plt = pyplot(out)
    figure, axes = plt.subplots(len(rows), 3, figsize=(13.5, 4.2 * len(rows)), squeeze=False)
    for k, summary in enumerate(summaries):
        # Display only: the gray scale ends at the 99.5th percentile of p_ref in the plane's body,
        # so a few bright vessel voxels do not hide the anatomy; p_ref and s J share it.
        gray = dict(cmap="gray", vmin=0, vmax=max(float(np.percentile(fields["p_ref"][k][body], 99.5)), 1e-12),
                    origin="lower", extent=extent)
        panels = (("true u over p_ref", fields["u"][k], fields["p_ref"][k], gray, "tab:cyan", "u"),
                  ("model u_hat = -d(X + u, t) over s J", fields["u_hat"][k], fields["J"][k], gray, "tab:orange",
                   "u_hat"),
                  ("error e = d(X + u, t) + u over |e| (mm)", error[k], magnitudes[k],
                   dict(cmap="magma", vmin=0, vmax=error_max, origin="lower", extent=extent), "white", "e"))
        for ax, (title, vectors, background, style, color, name) in zip(axes[k], panels):
            image = ax.imshow(background.T, **style)
            if name == "e":
                figure.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
            arrows = ax.quiver(grid_a[keep], grid_b[keep], magnify * vectors[..., a][keep],
                               magnify * vectors[..., b][keep], color=color, angles="xy", scale_units="xy",
                               scale=1, width=0.004)
            ax.quiverkey(arrows, 0.80, 1.015, magnify * 0.5, "0.5 mm", labelpos="E", coordinates="axes",
                         fontproperties=dict(size=7))
            stats = summary[name]
            ax.set_title(f"{title}\nbody B: RMS {stats['rms']:.3f} mm, mean ("
                         + ", ".join(f"{m:+.3f}" for m in stats["mean"])
                         + f") mm,\nafter mean {stats['rms_after_mean']:.3f} mm", fontsize=8, loc="left")
            ax.set_xlabel(f"{plane[0]} (mm)")
            ax.set_ylabel(f"{plane[1]} (mm)")
        axes[k, 0].set_ylabel(f"frame {summary['frame']}, phase {summary['phase']}, t = {summary['time']:.2f} s\n"
                              f"{plane[1]} (mm)", fontsize=9)
    figure.suptitle(f"Motion on the {plane} plane through region voxel {meta['center']} "
                    f"({AXES[fixed]} = {coords[fixed][meta['center'][fixed]]:.2f} mm); arrows every {step} voxels "
                    f"inside B, x{magnify:.1f} (key 0.5 mm); means and RMS over the whole body B in 3D (x, y, z)",
                    fontsize=9)
    figure.tight_layout()
    path = out / f"motion_arrows_{plane}.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print(f"wrote {path}", flush=True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    extracting = commands.add_parser("extract", help="model and data on three planes (reads the data)")
    extracting.add_argument("--run", required=True)
    extracting.add_argument("--out", required=True)
    extracting.add_argument("--frames", type=int, nargs="+", required=True, help="frame indices of the series, as in per_frame_scores.csv")
    extracting.add_argument("--center", type=int, nargs=3, required=True, help="voxel of the region (local)")
    extracting.add_argument("--epsilon", type=float, default=1e-6, help="body threshold, as the scores")
    extracting.add_argument("--source-root", help="data folder (default: the run's data.source_root)")
    extracting.add_argument("--device", default="cpu")
    extracting.add_argument("--threads", type=int, default=8)
    plotting = commands.add_parser("plot", help="arrows from motion_slices.npz (no data needed)")
    plotting.add_argument("--out", required=True)
    plotting.add_argument("--frames", type=int, nargs="+", help="a subset of the extracted frames")
    plotting.add_argument("--plane", choices=("auto",) + PLANES, default="auto")
    plotting.add_argument("--step", type=int, default=4, help="arrow spacing in voxels")
    args = parser.parse_args(argv)
    return extract(args) if args.command == "extract" else plot(args)


if __name__ == "__main__":
    main()
