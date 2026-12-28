"""Truth scores of a 3D dce_moby run after one fixed alignment of the model's reference
configuration (METRICS.md 3.11, "Aligned scores"; agreed with the user 2026-12-27). No training.

Why: f(x, t) = J(x + d(x, t), t) does not change when J and d are reparameterized together by
one invertible map of the reference space, and the anchor d(x, t0) = 0 fixes that map only at
t0. The raw scores (moby_truth_scores.py) compare J and d with the truth's reference
configuration (phase 0), so they also count the model's choice of reference.

With the motion error of eq. 7, e_j(X) = d(X + u_i(j)(X), t_j) + u_i(j)(X), the model's
reference configuration holds the tissue point X at X + e_j(X). A fixed reference map
X -> X + g(X) gives e_j = g for every frame, so the least-squares fixed map is the time mean

    g_bar(X) = (1/N) sum_j e_j(X),          X in B, N = number of scored frames,

fitted with the true motion (simulation only). Exactly (time-varying part + reference choice):

    sum_j sum_X |e_j|^2 = sum_j sum_X |e_j - g_bar|^2 + N sum_X |g_bar|^2.

The translation-only alignment uses the constant g_c = mean over j and X of e_j(X).
For g = g_bar (per voxel) and g = g_c (translation):

    E_mot,aligned  = ||e - g|| / ||u||                        (denominator of E_mot, eq. 8)
    E_mot,ref-free = ||e - g|| / ||u - u_bar||, u_bar(X) = (1/N) sum_j u_i(j)(X)
                     (u - u_bar is the same for every fixed reference of the truth)
    E_int,aligned  = nRMSE and RRMSE of s J(X + g(X), t_j) against p_ref_j(X), X in B (eq. 9)
    E_k,aligned    = the same at the points X_k: s J(X_k + g(X_k), t) against p_ref(X_k, t)

Norms run over all scored frames and X in B; per-frame values use one frame's sums. The raw
scores stay as they are. X + g(X) can leave a box run's region; such points are counted, not
removed (the intensity grid does not clamp its queries).

Three steps (g_bar needs every frame first):
    python -m motion_static.evaluation.moby_aligned_scores motion --run RUN --out OUT --epsilon EPS \
        [--rank R --world-size W] [--device cuda]
        per-voxel sum_j e_j and sum_j u_i(j) over this process's phases -> OUT/partials/motion_rank_R_of_W.npz
    python -m motion_static.evaluation.moby_aligned_scores aligned --run RUN --out OUT --epsilon EPS \
        --artery-connectivity {6,26,none} [--rank R --world-size W] [--device cuda]
        g_bar, g_c and u_bar from every motion partial; per-frame aligned sums -> OUT/partials/aligned_rank_R_of_W.npz
    python -m motion_static.evaluation.moby_aligned_scores merge --out OUT
        alignment.npz, aligned_scores.json, per_frame_aligned.csv and two figures
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .moby_truth_scores import (BATCH_POINTS, TAC_WINDOW, close_inputs, combine_stats, frame_stats, input_meta,
                                nrmse, nrmse_of, rrmse, rrmse_of, scoring_inputs, summary, voxel_points)
from .plots import pyplot


# Keys that every partial of one scoring must share (input_meta).
SHARED_META = ("run", "started_at", "model_sha256", "source_root", "scale", "epsilon", "excluded_phases", "region",
               "window_frames", "body_voxels", "world_size", "code_commit")
# Columns of the per-frame motion sums of the aligned step.
MOTION_COLUMNS = ("e_minus_gbar2", "e_minus_gc2", "e2", "u_minus_ubar2", "u2")


def body_sha256(body):
    return hashlib.sha256(np.asarray(body, dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------
# Per-phase sums (any object with motion(points, t) and intensity(points, t) as queries)
# ---------------------------------------------------------------------------------------

def motion_phase_sums(queries, frames, times, u, axes, body):
    """Sums of one respiratory phase for g_bar and u_bar.

    u: (x, y, z, 3) mm of this phase; body: flat region indices of B.
    Returns sum_j e_j and sum_j u (|B|, 3) and the totals sum |e|^2 and sum |u|^2, all float64.
    """
    u_body = u.reshape(-1, 3)[body].astype(np.float64)
    displaced = voxel_points(axes, u.shape[:3], body) + u_body
    sum_e, sum_e2 = np.zeros_like(u_body), 0.0
    for frame in frames:
        error = queries.motion(displaced, times[frame]).astype(np.float64) + u_body  # eq. 7
        sum_e += error
        sum_e2 += float(np.sum(error ** 2))
    return sum_e, len(frames) * u_body, sum_e2, len(frames) * float(np.sum(u_body ** 2))


def aligned_phase(queries, scale, frames, times, read_ref, u, axes, body, g_bar, g_c, u_bar, point_rows):
    """Per-frame aligned sums of one respiratory phase.

    g_bar, u_bar: (|B|, 3) mm; g_c: (3,) mm; point_rows: rows of the X_k in B.
    Returns one row per frame: motion sums (MOTION_COLUMNS), intensity stats for g_bar and
    g_c, and the curves s J(X_k + g, t) for both maps with p_ref(X_k, t).
    """
    shape = u.shape[:3]
    reference = voxel_points(axes, shape, body)
    u_body = u.reshape(-1, 3)[body].astype(np.float64)
    displaced = reference + u_body
    per_voxel, translated = reference + g_bar, reference + np.asarray(g_c, dtype=np.float64)
    u_minus_ubar2, u2 = float(np.sum((u_body - u_bar) ** 2)), float(np.sum(u_body ** 2))
    rows = dict(motion=[], intensity_voxel=[], intensity_translation=[], tac_voxel=[], tac_translation=[], tac_truth=[])
    for frame in frames:
        t = times[frame]
        error = queries.motion(displaced, t).astype(np.float64) + u_body  # eq. 7
        rows["motion"].append([float(np.sum((error - g_bar) ** 2)), float(np.sum((error - g_c) ** 2)),
                               float(np.sum(error ** 2)), u_minus_ubar2, u2])
        ref = read_ref(frame).reshape(-1)[body]
        voxel = scale * queries.intensity(per_voxel, t)
        translation = scale * queries.intensity(translated, t)
        rows["intensity_voxel"].append(frame_stats(voxel, ref))
        rows["intensity_translation"].append(frame_stats(translation, ref))
        rows["tac_voxel"].append(voxel[point_rows])
        rows["tac_translation"].append(translation[point_rows])
        rows["tac_truth"].append(ref[point_rows])
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in rows.items()}
    for key in ("tac_voxel", "tac_translation", "tac_truth"):
        arrays[key] = arrays[key].reshape(len(frames), len(point_rows))
    return arrays


# ---------------------------------------------------------------------------------------
# Partials
# ---------------------------------------------------------------------------------------

def load_kind(out, kind):
    """The partials of one step ("motion" or "aligned"), checked to be one complete set."""
    files = sorted((Path(out) / "partials").glob(f"{kind}_rank_*_of_*.npz"))
    if not files:
        raise FileNotFoundError(f"No {kind} partials in {Path(out) / 'partials'}")
    parts = []
    for path in files:
        with np.load(path) as f:
            parts.append(({key: f[key] for key in f.files if key != "meta"}, json.loads(str(f["meta"]))))
    first = parts[0][1]
    if sorted(meta["rank"] for _, meta in parts) != list(range(first["world_size"])):
        raise ValueError(f"{kind} partials of ranks {sorted(m['rank'] for _, m in parts)}, "
                         f"expected 0..{first['world_size'] - 1}")
    for arrays, meta in parts[1:]:
        for key in SHARED_META + ("body_sha256",):
            if meta[key] != first[key]:
                raise ValueError(f"{kind} partials disagree on {key}")
        for key in ("window", "times", "phases"):
            if not np.array_equal(arrays[key], parts[0][0][key]):
                raise ValueError(f"{kind} partials disagree on {key}")
    frames = np.sort(np.concatenate([arrays["frames"] for arrays, _ in parts]))
    if not np.array_equal(frames, parts[0][0]["window"]):
        raise ValueError(f"The {kind} partials do not cover every scored window frame exactly once")
    return parts


def alignment(out):
    """g_bar, u_bar and g_c from every motion partial, with the pooled motion sums."""
    parts = load_kind(out, "motion")
    meta = parts[0][1]
    count = len(parts[0][0]["window"])
    sum_e = np.sum([arrays["sum_e"] for arrays, _ in parts], axis=0)
    sum_u = np.sum([arrays["sum_u"] for arrays, _ in parts], axis=0)
    g_bar, u_bar = sum_e / count, sum_u / count
    return dict(meta=meta, frames=count, body=parts[0][0]["body"], g_bar=g_bar, u_bar=u_bar,
                g_c=g_bar.mean(axis=0), sum_e2=float(sum(float(a["sum_e2"]) for a, _ in parts)),
                sum_u2=float(sum(float(a["sum_u2"]) for a, _ in parts)), window=parts[0][0]["window"],
                times=parts[0][0]["times"], phases=parts[0][0]["phases"],
                seconds=[m["seconds"] for _, m in parts])


def alignment_sha256(g_bar, g_c):
    return hashlib.sha256(np.ascontiguousarray(g_bar).tobytes() + np.asarray(g_c).tobytes()).hexdigest()


def write_partial(out, kind, inputs, meta, arrays):
    p0, window = inputs["p0"], inputs["window"]
    (out / "partials").mkdir(parents=True, exist_ok=True)
    path = out / "partials" / f"{kind}_rank_{inputs['rank']}_of_{inputs['world']}.npz"
    np.savez_compressed(path, meta=json.dumps(meta), window=window, times=p0.times[window],
                        phases=inputs["window_phases"], **arrays)
    return path


def score_motion(args):
    started = time.time()
    out = Path(args.out)
    inputs = scoring_inputs(args)
    window, window_phases, body = inputs["window"], inputs["window_phases"], inputs["body"]
    sum_e, sum_u = np.zeros((len(body), 3)), np.zeros((len(body), 3))
    sum_e2 = sum_u2 = 0.0
    frames = []
    for done, phase in enumerate(inputs["mine"], 1):
        phase_frames = window[window_phases == phase]
        pieces = motion_phase_sums(inputs["queries"], phase_frames, inputs["p0"].times,
                                   inputs["displacements"].read(int(phase)), inputs["axes"], body)
        sum_e += pieces[0]
        sum_u += pieces[1]
        sum_e2 += pieces[2]
        sum_u2 += pieces[3]
        frames.append(phase_frames)
        print(f"rank {inputs['rank']}: phase {phase} ({done}/{len(inputs['mine'])}), {len(phase_frames)} frames, "
              f"{time.time() - started:.0f} s", flush=True)
    close_inputs(inputs)
    meta = dict(**input_meta(inputs, args), body_sha256=body_sha256(body), phases=[int(p) for p in inputs["mine"]],
                rank=inputs["rank"], device=args.device, batch_points=args.batch_points,
                seconds=time.time() - started)
    path = write_partial(out, "motion", inputs, meta, dict(
        frames=np.concatenate(frames) if frames else np.zeros(0, dtype=np.int64), body=body, sum_e=sum_e,
        sum_u=sum_u, sum_e2=sum_e2, sum_u2=sum_u2))
    print(f"rank {inputs['rank']}: wrote {path} in {time.time() - started:.0f} s", flush=True)


def score_aligned(args):
    started = time.time()
    out = Path(args.out)
    fitted = alignment(out)
    inputs = scoring_inputs(args)
    window, window_phases, body = inputs["window"], inputs["window_phases"], inputs["body"]
    own = input_meta(inputs, args)
    for key in SHARED_META:
        if key not in ("world_size", "code_commit") and own[key] != fitted["meta"][key]:
            raise ValueError(f"The motion partials were scored with another {key}")
    if not np.array_equal(fitted["body"], body):
        raise ValueError("The motion partials have another body B")
    # g_bar is defined on B only: a point X_k outside B has no aligned position and is left out.
    rows = np.searchsorted(body, inputs["point_flat"])
    in_body = body[np.minimum(rows, len(body) - 1)] == inputs["point_flat"] if len(body) else np.zeros(len(rows), bool)
    points = [point for point, inside in zip(inputs["points"], in_body) if inside]
    points_not_in_body = [point for point, inside in zip(inputs["points"], in_body) if not inside]
    point_rows = rows[in_body]
    reference = voxel_points(inputs["axes"], tuple(inputs["p0"].shape), body)
    outside = dict(per_voxel=outside_count(reference + fitted["g_bar"], inputs["p0"].fov),
                   translation=outside_count(reference + fitted["g_c"], inputs["p0"].fov))
    pieces = []
    for done, phase in enumerate(inputs["mine"], 1):
        phase_frames = window[window_phases == phase]
        arrays = aligned_phase(inputs["queries"], inputs["scale"], phase_frames, inputs["p0"].times,
                               inputs["ref"].read_raw, inputs["displacements"].read(int(phase)), inputs["axes"],
                               body, fitted["g_bar"], fitted["g_c"], fitted["u_bar"], point_rows)
        arrays["frames"] = phase_frames
        pieces.append(arrays)
        print(f"rank {inputs['rank']}: phase {phase} ({done}/{len(inputs['mine'])}), {len(phase_frames)} frames, "
              f"{time.time() - started:.0f} s", flush=True)
    close_inputs(inputs)
    merged = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]} if pieces else {}
    meta = dict(**own, body_sha256=body_sha256(body), alignment_sha256=alignment_sha256(fitted["g_bar"], fitted["g_c"]),
                motion_code_commit=fitted["meta"]["code_commit"], artery_connectivity=args.artery_connectivity,
                points=points, points_not_in_body=points_not_in_body, points_outside_region=inputs["points_dropped"],
                aligned_points_outside_region=outside, phases=[int(p) for p in inputs["mine"]], rank=inputs["rank"], device=args.device,
                batch_points=args.batch_points, seconds=time.time() - started)
    path = write_partial(out, "aligned", inputs, meta, merged)
    print(f"rank {inputs['rank']}: wrote {path} in {time.time() - started:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------------------

def outside_count(points, bounds):
    bounds = np.asarray(bounds, dtype=np.float64)
    return int(np.count_nonzero(np.any((points < bounds[:, 0]) | (points > bounds[:, 1]), axis=1)))


def merge(args):
    out = Path(args.out)
    fitted = alignment(out)
    parts = load_kind(out, "aligned")
    meta = parts[0][1]
    if meta["alignment_sha256"] != alignment_sha256(fitted["g_bar"], fitted["g_c"]):
        raise ValueError("The aligned partials used another alignment than the motion partials give")
    for key in SHARED_META:
        if key not in ("world_size", "code_commit") and meta[key] != fitted["meta"][key]:
            raise ValueError(f"The aligned and motion partials disagree on {key}")
    window, times, phases = parts[0][0]["window"], parts[0][0]["times"], parts[0][0]["phases"]
    keys = [key for key in parts[0][0] if key not in ("window", "times", "phases")]
    combined = {key: np.concatenate([arrays[key] for arrays, _ in parts]) for key in keys}
    order = np.argsort(combined["frames"])
    combined = {key: value[order] for key, value in combined.items()}

    count, voxels = fitted["frames"], len(fitted["body"])
    g_bar, g_c, u_bar = fitted["g_bar"], fitted["g_c"], fitted["u_bar"]
    motion = dict(zip(MOTION_COLUMNS, combined["motion"].T))
    totals = {key: float(value.sum()) for key, value in motion.items()}
    rms = lambda total: float(np.sqrt(total / (count * voxels)))
    with np.errstate(invalid="ignore", divide="ignore"):
        per_frame = dict(
            aligned_reference_free=np.sqrt(motion["e_minus_gbar2"] / motion["u_minus_ubar2"]),
            translation_reference_free=np.sqrt(motion["e_minus_gc2"] / motion["u_minus_ubar2"]),
            aligned=np.where(motion["u2"] > 0, np.sqrt(motion["e_minus_gbar2"] / motion["u2"]), np.nan))
    rms_frames = {key: np.sqrt(motion[key] / voxels) for key in MOTION_COLUMNS}
    # The split of eq. 8's numerator: the same total from the motion step (sum |e|^2) and from
    # the aligned step (sum |e - g_bar|^2 + N sum |g_bar|^2), to float32 rounding of the model.
    reference_choice = count * float(np.sum(g_bar ** 2))
    region = meta["region"]

    voxel_stats, translation_stats = combined["intensity_voxel"], combined["intensity_translation"]
    in_window = (times >= TAC_WINDOW[0]) & (times <= TAC_WINDOW[1])
    curves = []
    for k, point in enumerate(meta["points"]):
        truth = combined["tac_truth"][:, k]
        scores_k = {}
        for name in ("voxel", "translation"):
            model = combined[f"tac_{name}"][:, k]
            scores_k[name] = dict(nrmse_all_frames=nrmse(model, truth), nrmse_window=nrmse(model[in_window], truth[in_window]),
                                  rrmse_all_frames=rrmse(model, truth), rrmse_window=rrmse(model[in_window], truth[in_window]))
        row = int(np.searchsorted(fitted["body"], np.ravel_multi_index(point["local"], region["box_shape"])))
        curves.append(dict(point, g_bar_mm=g_bar[row].tolist(), per_voxel=scores_k["voxel"],
                           translation=scores_k["translation"]))

    report = dict(
        definitions="METRICS.md Section 3.11, aligned scores; raw scores in truth_scores.json",
        **{key: meta[key] for key in ("run", "started_at", "model_sha256", "source_root", "scale", "epsilon",
                                      "excluded_phases", "region", "window_frames", "artery_connectivity")},
        code_commit=dict(motion=fitted["meta"]["code_commit"], aligned=meta["code_commit"]),
        scored_frames=int(count), body_voxels=voxels,
        seconds_per_process=dict(motion=fitted["seconds"], aligned=[m["seconds"] for _, m in parts]),
        alignment=dict(
            g_c_mm=g_c.tolist(), g_c_length_mm=float(np.linalg.norm(g_c)),
            g_bar_rms_mm=float(np.sqrt(np.mean(np.sum(g_bar ** 2, axis=1)))),
            g_bar_minus_g_c_rms_mm=float(np.sqrt(np.mean(np.sum((g_bar - g_c) ** 2, axis=1)))),
            g_bar_length_percentiles_mm=dict(zip(("p10", "p50", "p90", "p99", "max"), np.percentile(
                np.linalg.norm(g_bar, axis=1), [10, 50, 90, 99, 100]).tolist())),
            points_outside_region=meta["aligned_points_outside_region"]),
        motion=dict(
            e_mot_raw=float(np.sqrt(fitted["sum_e2"] / fitted["sum_u2"])),
            e_mot_aligned=float(np.sqrt(totals["e_minus_gbar2"] / totals["u2"])),
            e_mot_aligned_reference_free=float(np.sqrt(totals["e_minus_gbar2"] / totals["u_minus_ubar2"])),
            e_mot_translation=float(np.sqrt(totals["e_minus_gc2"] / totals["u2"])),
            e_mot_translation_reference_free=float(np.sqrt(totals["e_minus_gc2"] / totals["u_minus_ubar2"])),
            rms_mm=dict(e=rms(totals["e2"]), e_minus_g_bar=rms(totals["e_minus_gbar2"]),
                        g_bar=float(np.sqrt(reference_choice / (count * voxels))),
                        e_minus_g_c=rms(totals["e_minus_gc2"]), u=rms(totals["u2"]),
                        u_minus_u_bar=rms(totals["u_minus_ubar2"])),
            share_of_squared_error=dict(reference_choice=reference_choice / totals["e2"],
                                        time_varying=totals["e_minus_gbar2"] / totals["e2"]),
            split_check=dict(motion_step_sum_e2=fitted["sum_e2"], aligned_step_sum_e2=totals["e2"],
                             sum_parts=totals["e_minus_gbar2"] + reference_choice),
            per_frame_aligned_reference_free=summary(per_frame["aligned_reference_free"]),
            per_frame_aligned=summary(per_frame["aligned"]),
            per_frame_rms_e_minus_g_bar_mm=summary(rms_frames["e_minus_gbar2"])),
        intensity=dict(
            per_voxel=dict(nrmse=nrmse_of(combine_stats(voxel_stats)), rrmse=rrmse_of(combine_stats(voxel_stats)),
                           per_frame=summary([nrmse_of(r) for r in voxel_stats]),
                           per_frame_rrmse=summary([rrmse_of(r) for r in voxel_stats])),
            translation=dict(nrmse=nrmse_of(combine_stats(translation_stats)),
                             rrmse=rrmse_of(combine_stats(translation_stats)),
                             per_frame=summary([nrmse_of(r) for r in translation_stats]),
                             per_frame_rrmse=summary([rrmse_of(r) for r in translation_stats]))),
        time_activity_curves=dict(window_seconds=list(TAC_WINDOW), window_frames=int(in_window.sum()), points=curves,
                                  points_not_in_body=meta["points_not_in_body"],
                                  points_outside_region=meta["points_outside_region"]))
    (out / "aligned_scores.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out / "alignment.npz", body=fitted["body"], g_bar=g_bar, g_c=g_c, u_bar=u_bar,
                        box_start=np.array(region["box_start"]), box_shape=np.array(region["box_shape"]),
                        frames=count)
    np.savez_compressed(out / "tac_curves_aligned.npz", times=times, voxel=combined["tac_voxel"],
                        translation=combined["tac_translation"], truth=combined["tac_truth"],
                        names=np.array([point["name"] for point in meta["points"]]))
    with (out / "per_frame_aligned.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time", "phase", "e_int_voxel", "e_int_voxel_rrmse", "e_int_translation",
                         "e_int_translation_rrmse", "e_mot_aligned_reference_free", "rms_e_mm", "rms_e_minus_g_bar_mm",
                         "rms_e_minus_g_c_mm", "rms_u_mm", "rms_u_minus_u_bar_mm"])
        for i, frame in enumerate(window):
            writer.writerow([int(frame), f"{times[i]:.2f}", int(phases[i])] + [
                f"{value:.6g}" for value in (
                    nrmse_of(voxel_stats[i]), rrmse_of(voxel_stats[i]), nrmse_of(translation_stats[i]),
                    rrmse_of(translation_stats[i]), per_frame["aligned_reference_free"][i], rms_frames["e2"][i],
                    rms_frames["e_minus_gbar2"][i], rms_frames["e_minus_gc2"][i], rms_frames["u2"][i],
                    rms_frames["u_minus_ubar2"][i])])
    plot_frames(out / "per_frame_aligned.png", times, voxel_stats, translation_stats, rms_frames)
    plot_curves(out / "tac_curves_aligned.png", times, combined, curves)
    print(f"E_mot raw {report['motion']['e_mot_raw']:.2%}, aligned {report['motion']['e_mot_aligned']:.2%} "
          f"(reference-free {report['motion']['e_mot_aligned_reference_free']:.2%}), translation "
          f"{report['motion']['e_mot_translation']:.2%}; E_int aligned nRMSE {report['intensity']['per_voxel']['nrmse']:.2%} "
          f"RRMSE {report['intensity']['per_voxel']['rrmse']:.2%}; wrote {out / 'aligned_scores.json'}", flush=True)
    return report


def plot_frames(path, times, voxel_stats, translation_stats, rms_frames):
    plt = pyplot(path.parent)
    figure, axes = plt.subplots(2, 1, figsize=(10, 6.5))
    for stats, name in ((voxel_stats, "per-voxel g_bar"), (translation_stats, "translation g_c")):
        axes[0].plot(times, [100 * nrmse_of(r) for r in stats], lw=0.4, label=f"nRMSE, {name}")
        axes[0].plot(times, [100 * rrmse_of(r) for r in stats], lw=0.4, label=f"RRMSE, {name}")
    axes[0].set_ylabel("%")
    axes[0].set_title("Aligned E_int(j): s J(X + g(X), t_j) against p_ref_j(X), X in B", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_xlabel("time (s)")
    # Breathing is fast against the series: show the motion over a short window after the first
    # frames (display only; the CSV holds every frame).
    shown = slice(min(200, len(times) - 1), min(350, len(times)))
    for key, label in (("e2", "e (raw)"), ("e_minus_gbar2", "e - g_bar"), ("e_minus_gc2", "e - g_c"),
                       ("u2", "u"), ("u_minus_ubar2", "u - u_bar")):
        axes[1].plot(times[shown], rms_frames[key][shown], lw=0.9, label=label)
    axes[1].set_ylabel("RMS over B (mm)")
    axes[1].set_title(f"Motion error and true motion per frame, t in [{times[shown][0]:g}, {times[shown][-1]:g}] s",
                      fontsize=9)
    axes[1].legend(fontsize=7, loc="upper right", ncol=5)
    axes[1].set_xlabel("time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_curves(path, times, combined, curves):
    plt = pyplot(path.parent)
    count = max(1, len(curves))
    figure, axes = plt.subplots(count, 2, figsize=(11, 2.0 * count), squeeze=False)
    in_window = (times >= TAC_WINDOW[0]) & (times <= TAC_WINDOW[1])
    for k, curve in enumerate(curves):
        for ax, selected in zip(axes[k], (slice(None), in_window)):
            ax.plot(times[selected], combined["tac_truth"][selected, k], color="0.2", lw=0.6, label="p_ref")
            ax.plot(times[selected], combined["tac_voxel"][selected, k], color="tab:red", lw=0.6,
                    label="s J(X + g_bar)")
            ax.plot(times[selected], combined["tac_translation"][selected, k], color="tab:blue", lw=0.6,
                    label="s J(X + g_c)")
        v, c = curve["per_voxel"], curve["translation"]
        axes[k, 0].set_title(f"{curve['name']}: g_bar nRMSE {v['nrmse_all_frames']:.2%} RRMSE {v['rrmse_all_frames']:.2%}; "
                             f"g_c nRMSE {c['nrmse_all_frames']:.2%} RRMSE {c['rrmse_all_frames']:.2%}", fontsize=7)
        axes[k, 1].set_title(f"t in [{TAC_WINDOW[0]:g}, {TAC_WINDOW[1]:g}] s: g_bar nRMSE {v['nrmse_window']:.2%} "
                             f"RRMSE {v['rrmse_window']:.2%}; g_c nRMSE {c['nrmse_window']:.2%}", fontsize=7)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("motion", "step 1: sums for g_bar and u_bar"), ("aligned", "step 2: per-frame aligned sums")):
        step = commands.add_parser(name, help=text)
        step.add_argument("--run", required=True, help="run folder with model.pt and config.json")
        step.add_argument("--out", required=True)
        step.add_argument("--epsilon", type=float, required=True, help="body threshold: p_j > epsilon max p_j")
        if name == "aligned":
            step.add_argument("--artery-connectivity", choices=("6", "26", "none"), required=True,
                              help="artery pieces' connectivity, or none: no artery points")
        step.add_argument("--source-root", help="data folder (default: the run's data.source_root)")
        step.add_argument("--rank", type=int)
        step.add_argument("--world-size", type=int)
        step.add_argument("--device", default="cpu")
        step.add_argument("--batch-points", type=int, default=BATCH_POINTS)
        step.add_argument("--threads", type=int, default=8)
    merging = commands.add_parser("merge", help="step 3: combine every process's partial sums")
    merging.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return dict(motion=score_motion, aligned=score_aligned, merge=merge)[args.command](args)


if __name__ == "__main__":
    main()
