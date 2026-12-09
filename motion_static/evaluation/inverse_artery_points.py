"""Single-pixel time-activity curves of 2D inverse reconstructions at one pixel per artery segment.

The slice's artery indicator splits into segments: connected pieces (4-connected, after a
one-pixel dilation that joins a vessel's pieces across phases) of the pixels inside the artery
at some respiratory phase. Each segment gets one fixed pixel: the highest mean indicator over
the window's phases (time-averaged partial volume), ties broken by the number of phases wholly
inside (indicator 1), then by the worst-phase depth inside (as inverse_evaluate.deepest_inside_pixel),
then row-major order. Unlike METRICS.md 3.8, the pixel need not be inside at every phase: only one
segment of the z = 100 slice has such a pixel, 7.7 mm deep, where the truth dips below its
pre-injection level at the AIF peak (PROGRESS.md, artery pixel diagnosis, 2026-12-08). Points are
named A, B, ... from the shallowest, by depth below the body outline (filled support of the mean
truth over the first cycle of respiratory phases). Curve RRMSE = ||c - c_truth||_2 / ||c_truth||_2 over all frames and over the
frames start <= t <= end (METRICS.md 3.8, 3.9). Each run is rendered at these pixels only. Usage:
    python -m motion_static.evaluation.inverse_artery_points --runs RUN [RUN ...] --out PREFIX
        [--labels ...] [--colors ...] [--device mps] [--data-file FILE] [--check-eval EVAL_DIR]
writes PREFIX_curves.png, PREFIX.json and PREFIX.npz.
"""
import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, label
import torch

from .inverse_evaluate import curve_rrmse, indicator_maps, render_frames, styles_for
from .moby_embedding_figures import load_model
from .moby_gifs import git_commit
from .moby_lesion_curves import TRUTH
from .plots import pyplot
from ..phantoms import moby

FULL = 1 - 1e-6  # indicators are means over 7 Gauss points (values k/7): wholly inside means 7/7


def artery_segment_points(artery):
    """One fixed pixel per artery segment, as described in the module docstring.

    artery: (y, x, phase) indicator over the window's phases. Returns a list of dicts with row,
    col, segment (label), segment_pixels, mean_indicator, phases_wholly_inside and depth_inside_px.
    """
    present = artery.max(axis=-1) > 0
    segments, count = label(binary_dilation(present))
    mean = artery.mean(axis=-1)
    full = artery >= FULL
    wholly = full.sum(axis=-1)
    depth = np.min([distance_transform_edt(full[..., p]) for p in range(full.shape[-1])], axis=0)
    points = []
    for segment in range(1, count + 1):
        rows, cols = np.nonzero((segments == segment) & present)  # row-major order
        best = min(range(len(rows)), key=lambda i: (-mean[rows[i], cols[i]], -wholly[rows[i], cols[i]],
                                                    -depth[rows[i], cols[i]], i))
        row, col = int(rows[best]), int(cols[best])
        points.append(dict(row=row, col=col, segment=segment, segment_pixels=len(rows),
                           mean_indicator=float(mean[row, col]), phases_wholly_inside=int(wholly[row, col]),
                           depth_inside_px=float(depth[row, col])))
    return points


def name_by_depth(points, depth_mm):
    """{"A": point, ...} from the shallowest point, with its depth below the body outline."""
    for point in points:
        point["depth_mm"] = float(depth_mm[point["row"], point["col"]])
    ordered = sorted(points, key=lambda p: (p["depth_mm"], p["row"], p["col"]))
    return {chr(ord("A") + i): point for i, point in enumerate(ordered)}


def render_pixels(model, x, y, rows, cols, times, device):
    """(frames, points) values at the pixels (rows[i], cols[i]). POUnet renders whole frames; a
    pointwise field is queried at the needed rows and columns only."""
    if hasattr(model, "frames"):
        return render_frames(model, x, y, times, device)[:, rows, cols]
    use_rows, use_cols = np.unique(rows), np.unique(cols)
    images = render_frames(model, x[use_cols], y[use_rows], times, device, chunk=512)
    return images[:, np.searchsorted(use_rows, rows), np.searchsorted(use_cols, cols)]


def read_truth(path, frames, rows, cols, period, block=400):
    """Raw p0 at the pixels, (frames, points), and the mean image (y, x) over the first `period` frames."""
    with h5py.File(path, "r") as f:
        p0 = f["p0"]  # (x, y, t)
        values = np.empty((len(frames), len(rows)), np.float64)
        for start in range(frames[0], frames[-1] + 1, block):
            stop = min(start + block, frames[-1] + 1)
            values[start - frames[0]:stop - frames[0]] = p0[:, :, start:stop][cols, rows, :].T
        first_cycle = p0[:, :, frames[0]:frames[0] + period].mean(axis=-1).T
    return values, first_cycle


def breath_mean(curve, period):
    """Mean over one cycle of the respiratory phases (`period` frames) centred on each frame, NaN within
    half a cycle of the ends. On DCE-MOBY a cycle is 200 frames, 10 s, holding four 2.5 s breaths."""
    smooth = np.full(len(curve), np.nan)
    smooth[period // 2:len(curve) - period // 2 + 1] = np.convolve(curve, np.ones(period) / period, mode="valid")
    return smooth


def plot_points(path, named, times, curves, whole, window, styles, start, end, period, title):
    """Rows: points. Left: whole series, mean over one phase cycle; right: start..end, every frame."""
    plt = pyplot(path.parent)
    fig, axes = plt.subplots(len(named), 2, figsize=(14, 2.5 * len(named)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[3, 2]), layout="constrained")
    inside = (times >= start) & (times <= end)
    for row, (name, point) in enumerate(named.items()):
        for column, ax in enumerate(axes[row]):
            for run, (label, color) in styles.items():
                curve = curves[name][run]
                if column == 0:
                    ax.plot(times, breath_mean(curve, period), color=color, lw=1.4,
                            label=f"{label}: {100 * whole[name][run]:.1f}% / {100 * window[name][run]:.1f}%")
                else:
                    ax.plot(times[inside], curve[inside], color=color, lw=0.7, alpha=0.9)
            truth = curves[name][TRUTH]
            if column == 0:
                ax.plot(times, breath_mean(truth, period), color="black", lw=1.4, label="Truth")
                ax.set_title(f"{name}: row {point['row']}, col {point['col']}, {point['depth_mm']:.1f} mm deep; "
                             f"mean indicator {point['mean_indicator']:.2f}, wholly inside "
                             f"{point['phases_wholly_inside']}/{period} phases", fontsize=9.5, loc="left")
                ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9,
                          title=f"curve RRMSE: series / {start:g} to {end:g} s", title_fontsize=7.5)
                ax.set_ylabel("raw p0")
            else:
                ax.plot(times[inside], truth[inside], color="black", lw=1.0)
                ax.axvline(0, color="#52514e", lw=0.6, ls=":")
                ax.set_title(f"{name}: every frame, {start:g} to {end:g} s", fontsize=9.5, loc="left")
            ax.grid(alpha=0.25)
            if row == len(named) - 1:
                ax.set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="2D inverse run folders with model.pt")
    parser.add_argument("--labels", nargs="*", default=[], help="display labels for --runs, in order")
    parser.add_argument("--colors", nargs="*", default=[], help="line colours (hex) for --runs, in order")
    parser.add_argument("--out", type=Path, required=True, help="output prefix (new files)")
    parser.add_argument("--device", default="cpu", help="device for rendering (cpu, mps, cuda)")
    parser.add_argument("--data-file", type=Path, help="local copy of the slice file, checked by its sha256")
    parser.add_argument("--start", type=float, default=-36., help="window start (s) for the right column and RRMSE")
    parser.add_argument("--end", type=float, default=150., help="window end (s)")
    parser.add_argument("--check-eval", type=Path, help="inverse_evaluate folder: compare its artery pixel's curves")
    parser.add_argument("--title", default="Single-pixel time-activity curves, one pixel per artery segment")
    args = parser.parse_args(argv)
    outputs = [Path(f"{args.out}{suffix}") for suffix in ("_curves.png", ".json", ".npz")]
    if any(path.exists() for path in outputs):
        parser.error("Output already exists; choose a new --out")

    configs = {run.name: json.loads((run / "config.json").read_text()) for run in args.runs}
    data = dict(next(iter(configs.values()))["data"])
    window_keys = ("sha256", "first_frame", "cycles", "frames_per_cycle", "intensity_scale_value")
    for name, config in configs.items():
        if "inverse" not in config or config.get("status") != "complete":
            parser.error(f"{name} is not a complete inverse run")
        if any(config["data"].get(key) != data.get(key) for key in window_keys):
            parser.error(f"{name} uses a different data window or intensity scale")
    if args.data_file is not None:
        data["file"] = str(args.data_file.resolve())
    if moby.file_sha256(data["file"]) != data["sha256"]:
        parser.error(f"{data['file']} does not have the sha256 recorded by the runs")

    frames = moby.window_frames(data)
    with h5py.File(data["file"], "r") as f:
        times = f["time"][frames[0]:frames[-1] + 1].astype(float)
        phases = f["resp_phase"][frames[0]:frames[-1] + 1].astype(int)
        fov, spacing = np.asarray(f.attrs["fov"], dtype=float), np.asarray(f.attrs["spacing"], dtype=float)
        shape = f["p0"].shape
    period = len(np.unique(phases))
    if not np.array_equal(phases[period:], phases[:-period]):
        parser.error("Respiratory phases must repeat with one period of distinct phases")
    x, y = moby.pixel_centers(fov[0], spacing[0], shape[0]), moby.pixel_centers(fov[1], spacing[1], shape[1])
    artery = indicator_maps(data["file"], ["artery"])["artery"][..., np.unique(phases)]
    points = artery_segment_points(artery)
    rows, cols = np.array([p["row"] for p in points]), np.array([p["col"] for p in points])
    truth, first_cycle = read_truth(data["file"], frames, rows, cols, period)
    body = binary_fill_holes(first_cycle > 1e-4 * first_cycle.max())
    named = name_by_depth(points, distance_transform_edt(body) * spacing[0])
    for point in named.values():
        point.update(x_mm=float(x[point["col"]]), y_mm=float(y[point["row"]]))
    print("Points:", {name: (p["row"], p["col"], round(p["depth_mm"], 2), round(p["mean_indicator"], 2),
                             p["phases_wholly_inside"]) for name, p in named.items()}, flush=True)

    column_of = {(p["row"], p["col"]): i for i, p in enumerate(points)}
    curves = {name: {TRUTH: truth[:, column_of[(p["row"], p["col"])]]} for name, p in named.items()}
    scale, device, render_seconds = data["intensity_scale_value"], torch.device(args.device), {}
    for run in args.runs:
        start = time.perf_counter()
        model = load_model(run).to(device)
        with torch.no_grad():
            values = render_pixels(model, x, y, rows, cols, times, device).astype(np.float64) * scale
        render_seconds[run.name] = time.perf_counter() - start
        for name, p in named.items():
            curves[name][run.name] = values[:, column_of[(p["row"], p["col"])]]
        print(f"{run.name}: rendered in {render_seconds[run.name]:.0f} s", flush=True)

    inside = (times >= args.start) & (times <= args.end)
    whole = {name: {run.name: curve_rrmse(entry[run.name], entry[TRUTH]) for run in args.runs}
             for name, entry in curves.items()}
    window = {name: {run.name: curve_rrmse(entry[run.name][inside], entry[TRUTH][inside]) for run in args.runs}
              for name, entry in curves.items()}
    check = None
    if args.check_eval is not None:
        saved, record = np.load(args.check_eval / "inverse_eval.npz"), json.loads((args.check_eval / "inverse_eval.json").read_text())
        pixel = (record["points"]["artery"]["row"], record["points"]["artery"]["col"])
        name = next(name for name, p in named.items() if (p["row"], p["col"]) == pixel)
        check = dict(point=name, pixel=list(pixel), max_relative_difference={
            key: float(np.max(np.abs(curves[name][key] - saved[f"point|artery|{key}"])) / np.max(np.abs(saved[f"point|artery|{key}"])))
            for key in [TRUTH, *[run.name for run in args.runs]]})
        print("Check against", args.check_eval, check, flush=True)
    for name in named:
        print(f"{name}: " + ", ".join(f"{run.name} {100 * whole[name][run.name]:.2f}% / {100 * window[name][run.name]:.2f}%"
                                      for run in args.runs), flush=True)

    missing = [None] * len(args.runs)
    styles = styles_for(args.runs, (args.labels + missing)[:len(args.runs)], (args.colors + missing)[:len(args.runs)])
    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    plot_points(outputs[0], named, times, curves, whole, window, styles, args.start, args.end, period, args.title)
    outputs[1].write_text(json.dumps(dict(
        definitions=dict(points=__doc__.split("Usage:")[0].strip(), units="raw p0 (normalized values times intensity_scale_value)",
                         left_column="mean over one cycle of the respiratory phases (four breaths on DCE-MOBY) for display; RRMSEs use every frame"),
        points=named, window_seconds=[args.start, args.end], window_frames=int(inside.sum()), data=data,
        device=args.device, code_commit=git_commit(), labels={name: styles[name][0] for name in styles},
        render_seconds=render_seconds, curve_rrmse=whole, window_curve_rrmse=window, check=check), indent=2))
    np.savez_compressed(outputs[2], times=times, **{f"{name}|{key}": c for name, entry in curves.items() for key, c in entry.items()})
    print("wrote", *outputs)


if __name__ == "__main__":
    main()
