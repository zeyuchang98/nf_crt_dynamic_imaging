"""Rank components of a nested low-rank reconstruction at one fixed pixel of a 2D inverse evaluation.

The nested model is f(r, t) = sum_k b_k(r + u(r, t)) a_k(t) (models/nested_low_rank_hash_nf).
At the evaluation's fixed pixel of a region (inverse_evaluate.region_points) this reports:
- the model's own curve there, which must reproduce the saved curve in inverse_eval.npz;
- the motion u at the pixel (in pixels) and the spatial weights b_k it reads (raw p0 units);
- the least-squares weights c that write the truth curve with the model's own a_k(t), and
  the RRMSE of that fit: a small value means the K temporal curves can express the truth
  there, so any error is in the weights;
- per component, the change between the pre-injection frames (t < 0) and a later window,
  c_k * delta a_k (needed) against mean(b_k) * delta a_k (the model's), and the level before
  injection;
- for every run of the evaluation, the correlation of its curve's change with the truth's
  over the fit window, its change in the later window and its pre-injection level error.
Reads saved records only (model.pt, inverse_eval.npz / .json); renders on the CPU. Usage:
    python -m motion_static.evaluation.inverse_pixel_components EVAL_DIR NESTED_RUN OUT_PREFIX
        [--region artery] [--fit-window -36 150] [--change-window 40 50]
writes OUT_PREFIX.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .inverse_figures import load
from .moby_gifs import git_commit
from .moby_lesion_curves import TRUTH


def rrmse(curve, truth):
    return float(np.linalg.norm(curve - truth) / np.linalg.norm(truth))


@torch.no_grad()
def pixel_components(model, x, y, times, scale):
    """Temporal curves a_k(t), motion u(t) and weights b_k(r + u(t)) x scale at one pixel center."""
    t = torch.as_tensor(times, dtype=torch.float32)[:, None]
    r = torch.tensor([[x, y]], dtype=torch.float32).repeat(len(t), 1)
    u = model.motion(torch.cat([r, t], 1))
    b = model.intensity.spatial_basis(r + u).double().numpy() * scale
    a = model.intensity.temporal_coefficients(t).double().numpy()
    return a, u.double().numpy(), b


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("eval_dir", type=Path, help="inverse_evaluate output folder that includes NESTED_RUN")
    parser.add_argument("run", type=Path, help="nested low-rank run folder with model.pt")
    parser.add_argument("prefix", help="output prefix: writes PREFIX.json")
    parser.add_argument("--region", default="artery", help="fixed-pixel region of the evaluation")
    parser.add_argument("--fit-window", type=float, nargs=2, default=(-36., 150.), help="times (s) of the fit")
    parser.add_argument("--change-window", type=float, nargs=2, default=(40., 50.),
                        help="times (s) compared with the pre-injection frames (t < 0)")
    args = parser.parse_args(argv)

    report = json.loads((args.eval_dir / "inverse_eval.json").read_text())
    if args.run.name not in report["runs"]:
        parser.error(f"{args.run.name} is not in {args.eval_dir}")
    point = report["points"][args.region]
    with np.load(args.eval_dir / "inverse_eval.npz") as npz:
        times = np.asarray(npz["times"], np.float64)
        curves = {name: np.asarray(npz[f"point|{args.region}|{name}"], np.float64)
                  for name in [TRUTH, *report["runs"]]}
    config, model, _ = load(args.run)
    if not hasattr(model, "intensity") or not hasattr(model.intensity, "temporal_coefficients"):
        parser.error("run is not a nested low-rank model")
    # The evaluation stores the pixel's center in mm, the model's spatial units.
    spacing = report["data"]["spacing_mm"]
    a, u, b = pixel_components(model, point["x_mm"], point["y_mm"], times, config["data"]["intensity_scale_value"])

    truth, model_curve = curves[TRUTH], (a * b).sum(1)
    saved_difference = float(np.abs(model_curve - curves[args.run.name]).max())
    if saved_difference > 1e-4 * np.abs(truth).max():
        raise RuntimeError(f"The model at the pixel differs from the saved curve by {saved_difference}")
    fit = (times >= args.fit_window[0]) & (times <= args.fit_window[1])
    before, later = times < 0, (times >= args.change_window[0]) & (times <= args.change_window[1])
    needed, *_ = np.linalg.lstsq(a[fit], truth[fit], rcond=None)
    weights = b[fit].mean(0)
    delta_a = a[later].mean(0) - a[before].mean(0)
    runs = {}
    for name in report["runs"]:
        change, truth_change = curves[name] - curves[name][before].mean(), truth - truth[before].mean()
        runs[name] = dict(label=report["labels"][name],
                          change_correlation_with_truth=float(np.corrcoef(change[fit], truth_change[fit])[0, 1]),
                          change_in_window=float(change[later].mean()),
                          pre_injection_level_error=float(curves[name][before].mean() - truth[before].mean()),
                          fit_window_rrmse=rrmse(curves[name][fit], truth[fit]), series_rrmse=rrmse(curves[name], truth))
    result = dict(
        definitions="f = sum_k b_k(r + u) a_k(t); b in raw p0 (b x intensity_scale_value); needed = least-squares "
                    "weights of the truth curve on the model's a_k over the fit window; change = mean over the "
                    "change window minus the mean over t < 0",
        evaluation=str(args.eval_dir), run=str(args.run), region=args.region, pixel=point,
        fit_window_s=list(args.fit_window), change_window_s=list(args.change_window),
        model_curve_vs_saved_max_difference=saved_difference,
        motion_pixels=dict(max_abs_x=float(np.abs(u[fit, 0]).max() / spacing),
                           max_abs_y=float(np.abs(u[fit, 1]).max() / spacing)),
        weights_relative_std_over_fit_window=(b[fit].std(0) / np.abs(weights)).tolist(),
        temporal_curves=dict(pre_injection_mean=a[before].mean(0).tolist(), change_window_mean=a[later].mean(0).tolist()),
        needed_weights=needed.tolist(), model_weights=weights.tolist(),
        truth_fit_with_model_curves=dict(fit_window_rrmse=rrmse(a[fit] @ needed, truth[fit]),
                                         series_rrmse=rrmse(a @ needed, truth)),
        change_by_component=dict(needed=(needed * delta_a).tolist(), model=(weights * delta_a).tolist()),
        change=dict(truth=float(truth[later].mean() - truth[before].mean()),
                    model=float(model_curve[later].mean() - model_curve[before].mean())),
        pre_injection_level=dict(truth=float(truth[before].mean()), needed=float(a[before].mean(0) @ needed),
                                 model=float(a[before].mean(0) @ weights)),
        runs=runs, code_commit=git_commit())
    Path(f"{args.prefix}.json").write_text(json.dumps(result, indent=2) + "\n")
    np.set_printoptions(precision=4, suppress=True)
    print(f"{args.region} pixel {point}; model vs saved curve max difference {saved_difference:.2e}; "
          f"motion max |u| {result['motion_pixels']['max_abs_x']:.2f} / {result['motion_pixels']['max_abs_y']:.2f} px")
    print("a_k pre-injection", a[before].mean(0), "change window", a[later].mean(0))
    print("weights needed", needed, "model", weights, "(relative std over time", np.round(result["weights_relative_std_over_fit_window"], 4), ")")
    print("truth fit with the model's a_k: RRMSE %.2f%% (fit window), %.2f%% (series)" % (
        100 * result["truth_fit_with_model_curves"]["fit_window_rrmse"], 100 * result["truth_fit_with_model_curves"]["series_rrmse"]))
    print("change by component x1e3: needed", needed * delta_a * 1e3, "model", weights * delta_a * 1e3)
    print("change x1e3: truth %.1f model %.1f; pre-injection level x1e3: truth %.1f needed %.1f model %.1f" % (
        1e3 * result["change"]["truth"], 1e3 * result["change"]["model"], *(1e3 * v for v in result["pre_injection_level"].values())))
    for name, entry in runs.items():
        print(f"{entry['label']}: change correlation {entry['change_correlation_with_truth']:+.2f}, change x1e3 "
              f"{1e3 * entry['change_in_window']:+.1f}, pre-injection level error x1e3 {1e3 * entry['pre_injection_level_error']:+.1f}")
    print("wrote", f"{args.prefix}.json")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
