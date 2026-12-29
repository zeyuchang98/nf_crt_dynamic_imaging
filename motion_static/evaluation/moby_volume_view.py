"""3D comparison of truth and model for a 3D dce_moby run (user's request, 2026-12-28): the image,
the reference intensity and the motion, each as truth, prediction and difference, in one
interactive page. A picture of METRICS.md 3.11 and 3.12; no training, no new score.

What each row shows, at the selected frames j (region of the run, raw p0 units):
    image       p_j(x)            | s f(x, t_j)
    intensity   p_ref_j(X)        | s J(X + g(X), t_j), X in B
    motion      u_j(X) - u_bar(X) | u_hat_j(X) - mean_j u_hat(X), u_hat_j(X) = -d(X + u_j(X), t_j)
The model fixes its reference configuration only at t0, so raw J and raw u_hat sit in another
reference than the truth. The intensity is therefore read through a fixed map g (g_bar or g_rest
of METRICS.md 3.12), and both motions are shown around their time means (u_bar - g_bar is the
model's mean), which do not depend on the reference.

    python -m motion_static.evaluation.moby_volume_view extract --run RUN --out OUT --epsilon 1e-6 \
        --sums RUN/error_analysis/error_sums.npz --frames F [F ...] [--device cuda]
reads the model and the data (on Vista: in a Slurm job) and writes OUT/volumes.npz.
    python -m motion_static.evaluation.moby_volume_view html --out OUT --breath F [F ...] \
        --series F [F ...] --map g_rest
builds OUT/volume_view.html from that file, anywhere: no network, opens from disk.
"""
import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from .moby_truth_scores import BATCH_POINTS, close_inputs, input_meta, nrmse, scoring_inputs, voxel_points

MAPS = ("g_bar", "g_rest")
ARROW_STEP = 2  # voxels between the stored motion samples; the page draws a subset


def extract(args):
    args.rank, args.world_size = 0, 1
    inputs = scoring_inputs(args)
    p0, body, queries, scale = inputs["p0"], inputs["body"], inputs["queries"], inputs["scale"]
    own, shape = input_meta(inputs, args), tuple(p0.shape)
    with np.load(args.sums) as f:
        meta = json.loads(str(f["meta"]))
        for key in ("model_sha256", "epsilon", "scale", "window_frames", "region"):
            if meta[key] != own[key]:
                raise ValueError(f"{args.sums} has another {key}")
        if not np.array_equal(f["body"], body):
            raise ValueError(f"{args.sums} has another body B")
        maps, u_bar = {name: f[name] for name in MAPS}, f["u_bar"]
    everywhere = voxel_points(inputs["axes"], shape, np.arange(int(np.prod(shape))))
    reference = everywhere[body]
    index = np.stack(np.unravel_index(body, shape), axis=1)
    rows = np.flatnonzero(np.all(index % ARROW_STEP == ARROW_STEP // 2, axis=1))  # samples of the motion
    mean_model_motion = u_bar - maps["g_bar"]  # e = u - u_hat, so mean u_hat = u_bar - g_bar
    volumes = {key: [] for key in ("p", "f", "p_ref", *(f"J_{name}" for name in MAPS), "v", "w")}
    scores = []
    for frame in args.frames:
        phase, t = int(p0.phases[frame]), float(p0.times[frame])
        u = inputs["displacements"].read(phase).reshape(-1, 3)[body].astype(np.float64)
        v, w = u - u_bar, -queries.motion(reference + u, t).astype(np.float64) - mean_model_motion
        p_ref = inputs["ref"].read_raw(frame).reshape(-1)
        volumes["p"].append(p0.read_raw(frame).reshape(-1))
        volumes["f"].append(scale * queries.image(everywhere, t))
        volumes["p_ref"].append(p_ref)
        for name in MAPS:
            aligned = np.zeros(len(p_ref), dtype=np.float32)
            aligned[body] = scale * queries.intensity(reference + maps[name], t)
            volumes[f"J_{name}"].append(aligned)
        volumes["v"].append(v[rows].astype(np.float32))
        volumes["w"].append(w[rows].astype(np.float32))
        scores.append(dict(frame=int(frame), time=t, phase=phase,
                           motion_relative_error=float(np.linalg.norm(w - v) / np.linalg.norm(v))))
        print(f"frame {frame} (phase {phase}, t {t:.2f} s)", flush=True)
    close_inputs(inputs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "volumes.npz", meta=json.dumps(dict(own, frames=scores, arrow_step=ARROW_STEP,
                                                                  spacing_mm=float(p0.spacing[0]))),
                        body=body, arrows=index[rows].astype(np.int16),
                        **{key: np.array(value, dtype=np.float32) for key, value in volumes.items()})
    print(f"wrote {out / 'volumes.npz'}", flush=True)


def packed(values):
    """Base64 of the gzip-compressed bytes; the page unpacks it with the browser's own gzip."""
    return base64.b64encode(gzip.compress(np.ascontiguousarray(values).tobytes(), 6)).decode()


def build_page(args):
    out = Path(args.out)
    with np.load(out / "volumes.npz") as f:
        meta = json.loads(str(f["meta"]))
        arrays = {key: f[key] for key in f.files if key != "meta"}
    shape, body = meta["region"]["box_shape"], arrays["body"]
    frame_of = {info["frame"]: k for k, info in enumerate(meta["frames"])}
    sets = {name: [frame_of[frame] for frame in frames] for name, frames in (("breath", args.breath), ("series", args.series))}
    truth = dict(image=arrays["p"], intensity=arrays["p_ref"])
    model = dict(image=arrays["f"], intensity=arrays[f"J_{args.map}"])
    # Outside B the reference intensity is 0 and the model is not read (no aligned position there).
    outside = np.ones(int(np.prod(shape)), dtype=bool)
    outside[body] = False
    truth["intensity"] = np.where(outside, 0, truth["intensity"])
    difference = {key: np.abs(model[key].astype(np.float64) - truth[key]) for key in truth}
    # Display ranges only: truth and model share one range, both differences share another.
    display_max = float(np.percentile(truth["image"][:, body], 99.9))
    difference_max = float(max(np.percentile(d[:, body], 99.9) for d in difference.values()))
    quantized = lambda values, top: np.clip(np.round(255 * values / top), 0, 255).astype(np.uint8)
    volumes = np.stack([part for key in ("image", "intensity") for part in (
        quantized(truth[key], display_max), quantized(model[key], display_max),
        quantized(difference[key], difference_max))], axis=1)  # (frames, 6, voxels)
    first = meta["arrow_step"] // 2  # the stored samples start here, arrow_step apart
    if args.arrow_step % meta["arrow_step"]:
        raise ValueError(f"--arrow-step must be a multiple of {meta['arrow_step']}")
    drawn = np.all((arrays["arrows"] - first) % args.arrow_step == 0, axis=1)
    longest = max(shape)
    base = (2 * arrays["arrows"][drawn] + 1 - np.array(shape)) / longest  # voxel centers in view units
    v, w = arrays["v"][:, drawn], arrays["w"][:, drawn]
    frames = []
    for k, info in enumerate(meta["frames"]):
        in_body = truth["image"][k] > 0
        frames.append(dict(info, error=[nrmse(model["image"][k][in_body], truth["image"][k][in_body]),
                                        nrmse(model["intensity"][k][body], truth["intensity"][k][body]),
                                        info["motion_relative_error"]]))
    about = (f"Run {Path(meta['run']).name}. Image and intensity are maximum-intensity projections; truth and model share one "
             f"gray range. The intensity is read through the fixed map {args.map}, because the model chooses its own reference "
             f"position. The third column shows absolute differences for image and intensity, brighter by the difference gain, "
             f"and difference vectors for the motion. Arrows show {int(drawn.sum())} of {len(body)} voxels. "
             f"Drag to rotate, scroll to zoom.")
    page = dict(about=about, shape=list(shape), spacing_mm=meta["spacing_mm"], display_max=display_max,
                difference_max=difference_max, sets=sets, frames=frames, volumes=packed(volumes),
                arrow_base=packed(base.astype(np.float32)),
                arrow_vectors=packed(np.stack([v, w, w - v], axis=1).astype(np.float32)))
    template = Path(__file__).with_name("moby_volume_view_template.html").read_text(encoding="utf-8")
    path = out / "volume_view.html"
    path.write_text(template.replace("/*DATA*/", json.dumps(page)), encoding="utf-8")
    (out / "volume_view.json").write_text(json.dumps(dict(
        {key: value for key, value in meta.items() if key != "frames"}, map=args.map, sets=dict(breath=args.breath, series=args.series),
        display_max=display_max, difference_max=difference_max, arrows=int(drawn.sum()), frames=frames), indent=2) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("extract", help="truth and model volumes of the selected frames")
    step.add_argument("--run", required=True, help="run folder with model.pt and config.json")
    step.add_argument("--out", required=True)
    step.add_argument("--epsilon", type=float, required=True)
    step.add_argument("--sums", required=True, help="error_sums.npz of the run (g_bar, g_rest, u_bar)")
    step.add_argument("--frames", type=int, nargs="+", required=True, help="series frame indices")
    step.add_argument("--source-root", help="data folder (default: the run's data.source_root)")
    step.add_argument("--device", default="cpu")
    step.add_argument("--batch-points", type=int, default=BATCH_POINTS)
    step.add_argument("--threads", type=int, default=8)
    step = commands.add_parser("html", help="the interactive page, from OUT/volumes.npz")
    step.add_argument("--out", required=True)
    step.add_argument("--breath", type=int, nargs="+", required=True, help="extracted frames of one breath")
    step.add_argument("--series", type=int, nargs="+", required=True, help="extracted frames over the series")
    step.add_argument("--map", choices=MAPS, required=True, help="fixed map through which J is read")
    step.add_argument("--arrow-step", type=int, default=8, help="voxels between drawn arrows")
    args = parser.parse_args(argv)
    return dict(extract=extract, html=build_page)[args.command](args)


if __name__ == "__main__":
    main()
