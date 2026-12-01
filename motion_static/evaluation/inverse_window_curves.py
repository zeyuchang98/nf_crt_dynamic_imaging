"""Time-activity curves of a 2D inverse evaluation over one time window, with a window RRMSE.

Reads an `inverse_evaluate` output folder (inverse_eval.npz: the single-pixel and lesion curves
in raw p0 over all frames; inverse_eval.json: labels and whole-series scores); renders nothing.
The window curve RRMSE is the whole-series curve RRMSE (METRICS.md 3.8 and 3.6,
||c - c_truth||_2 / ||c_truth||_2) restricted to the frames with start <= t <= end (METRICS.md
3.9). As a consistency check the same code over all frames must reproduce the saved
whole-series scores. Usage:
    python -m motion_static.evaluation.inverse_window_curves EVAL_DIR OUT_PREFIX
        [--start -36] [--end 150] [--colors HEX ...]
writes OUT_PREFIX_point_curves.png, OUT_PREFIX_lesion_curves.png and OUT_PREFIX_scores.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .inverse_evaluate import FALLBACK_COLORS, curve_rrmse
from .moby_gifs import git_commit
from .moby_lesion_curves import TRUTH
from .plots import pyplot

KINDS = {"point": ("Single-pixel time-activity curves", "raw p0", "point_curve_rrmse"),
         "lesion": ("Lesion activity curves (partial-volume weighted mean over each frame's phase mask)",
                    "mean raw p0", "lesion_lac_rrmse")}


def load_curves(npz):
    """{kind: {region: {name: curve}}} from inverse_eval.npz keys 'kind|region|name'."""
    curves = {}
    for key in npz.files:
        parts = key.split("|")
        if len(parts) == 3 and parts[0] in KINDS:
            curves.setdefault(parts[0], {}).setdefault(parts[1], {})[parts[2]] = np.asarray(npz[key], np.float64)
    return curves


def window_scores(curves, times, start, end):
    """Curve RRMSE per kind, region and run over the frames with start <= t <= end."""
    inside = (times >= start) & (times <= end)
    if not inside.any():
        raise ValueError("No frames in the window")
    return {kind: {region: {name: curve_rrmse(curve[inside], entry[TRUTH][inside])
                            for name, curve in entry.items() if name != TRUTH}
                   for region, entry in regions.items()}
            for kind, regions in curves.items()}, int(inside.sum())


def plot_window(path, regions, times, inside, styles, whole, window, title, ylabel):
    """One row per region, the window only; legend: whole-series and window RRMSE."""
    plt = pyplot(path.parent)
    fig, axes = plt.subplots(len(regions), 1, figsize=(9, 2.8 * len(regions)), squeeze=False, layout="constrained")
    for ax, (region, entry) in zip(axes[:, 0], regions.items()):
        for name, (label, color) in styles.items():
            ax.plot(times[inside], entry[name][inside], color=color, lw=0.8, alpha=0.9,
                    label=f"{label}: RRMSE {100 * whole[region][name]:.1f}% (series), "
                          f"{100 * window[region][name]:.1f}% (window)")
        ax.plot(times[inside], entry[TRUTH][inside], color="black", lw=1.2, label="Truth")
        ax.axvline(0, color="#52514e", lw=0.6, ls=":")
        ax.grid(alpha=0.25)
        ax.set_title(region, fontsize=10, loc="left")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5, loc="best", framealpha=0.9)
    axes[-1, 0].set_xlabel("Time (s; dotted line: injection at 0 s)")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("eval_dir", type=Path, help="inverse_evaluate output folder")
    parser.add_argument("prefix", help="output prefix")
    parser.add_argument("--start", type=float, default=-36., help="window start (s)")
    parser.add_argument("--end", type=float, default=150., help="window end (s)")
    parser.add_argument("--colors", nargs="*", default=[], help="line colours (hex), in the evaluation's run order")
    args = parser.parse_args(argv)

    report = json.loads((args.eval_dir / "inverse_eval.json").read_text())
    names = list(report["runs"])
    if len(args.colors) > len(names):
        parser.error("More colours than runs")
    colors = args.colors + list(FALLBACK_COLORS[len(args.colors):len(names)])
    styles = {name: (report["labels"][name], color) for name, color in zip(names, colors)}
    with np.load(args.eval_dir / "inverse_eval.npz") as npz:
        times = np.asarray(npz["times"], np.float64)
        curves = load_curves(npz)

    whole = {kind: {region: {name: report["runs"][name][KINDS[kind][2]][region] for name in names}
                    for region in curves[kind]} for kind in curves}
    # Consistency: the window code over all frames reproduces the saved whole-series scores.
    check, _ = window_scores(curves, times, -np.inf, np.inf)
    difference = max(abs(check[k][r][n] - whole[k][r][n]) for k in whole for r in whole[k] for n in names)
    if difference > 1e-12:
        raise RuntimeError(f"Whole-series curve RRMSE differs from inverse_eval.json by {difference}")
    window, frames = window_scores(curves, times, args.start, args.end)
    inside = (times >= args.start) & (times <= args.end)
    span = f"{args.start:g} to {args.end:g} s"
    for kind, (title, ylabel, _) in KINDS.items():
        plot_window(Path(f"{args.prefix}_{kind}_curves.png"), curves[kind], times, inside, styles, whole[kind],
                    window[kind], f"{title}, {span}", ylabel)
    out = Path(f"{args.prefix}_scores.json")
    out.write_text(json.dumps(dict(
        definition="window curve RRMSE = ||c - c_truth||_2 / ||c_truth||_2 over the frames with start <= t <= end "
                   "(METRICS.md 3.9); whole-series values from inverse_eval.json",
        window_s=[args.start, args.end], frames=frames, evaluation=str(args.eval_dir), labels=report["labels"],
        whole_series=whole, window=window, whole_series_check_max_difference=difference,
        code_commit=git_commit()), indent=2) + "\n")
    for kind in KINDS:
        for region in window[kind]:
            print(kind, region, {styles[n][0]: f"{100 * whole[kind][region][n]:.2f}% / {100 * window[kind][region][n]:.2f}%"
                                 for n in names})
    print(f"window {span}: {frames} frames; whole-series check max difference {difference:.2e}; wrote {out}")


if __name__ == "__main__":
    main()
