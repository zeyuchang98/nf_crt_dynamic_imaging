"""Data checks of the new DCE-MOBY truth (dce-mobyx/pipeline2) before any score uses it.
Reads the data only; no model. Run on a compute node (Vista: evaluate.sbatch on gg):

    python -m motion_static.evaluation.moby_truth_checks --data-root ROOT --out OUT

Checks, written to OUT/checks.json (and printed):
0. Every file of p0, p0_ref, disp and indicator opens (header and attributes); the files that do
   not are listed and left out of the checks below (training needs all of them).
1. Inventory: 200 phases of p0, p0_ref, disp and both indicator kinds; p0_ref's frames, 14,401 in
   all, at t_j = -36 + 0.05 j s; every readable p0 file has the times and geometry of its p0_ref.
2. Reference indicators: every indicator_i_ref equals phase 0's (the plan assumes so); the
   phase-0 current indicators equal them too (u_0 = 0); the values the indicators take; how
   tumor and tumor_core overlap.
3. Phase 0: p0_ref equals p0 in every frame and u_0 = 0.
4. Displacement size per phase (RMS and maximum |u| over the grid and over the body of frame 0).
5. Equation 1, p_j(X + u_i(X)) = p_ref_j(X): the warped p0 (trilinear interpolation, every
   second voxel per axis) against p_ref, relative to the unwarped difference, for every order
   and sign of the three file components; the order that fits best fixes how disp maps to the
   model's x, y and z (phantoms/moby_truth.DISPLACEMENT_COMPONENTS).
6. The lesion over all 200 phases (current indicators) against the 64^3 box of the earlier box
   runs (start 93, 161, 65): margins to the box faces.
7. Background: per-frame maximum, exact zeros, and for a range of epsilon the body
   {p > epsilon max p}: voxels, connected parts (26-connected), the largest part's share and
   its enclosed holes. For the choice of epsilon.
8. Reference points of eq. 10 with 6- and 26-connected artery pieces, and p_ref at those
   points over all frames (OUT/truth_curves.npz, OUT/truth_curves.png).
"""
import argparse
from itertools import permutations, product
import json
from pathlib import Path
import time

import re

import h5py
import numpy as np
from scipy.ndimage import binary_fill_holes, generate_binary_structure, label, map_coordinates

from .moby_gifs import git_commit
from .plots import pyplot
from ..phantoms.moby_slice import INDICATOR_TISSUES, find_phases
from ..phantoms.moby_source import SourceFrames
from ..phantoms.moby_truth import FULL, PhaseDisplacements, indicator_files, read_indicators, reference_points


OLD_BOX = dict(start=[93, 161, 65], shape=[64, 64, 64])
EPSILONS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
WARP_STRIDE = 2
# Entries of a phase file for the warp check: before injection and near the AIF peak (t about 44 s).
WARP_ENTRIES = (0, 8)
# The phase-0 body of these frames (t0, the AIF peak of phase 0, the last frame).
BACKGROUND_FRAMES = [0, 1600, 14400]


def log(message, started):
    print(f"[{time.time() - started:7.0f} s] {message}", flush=True)


FILE_KINDS = {  # folder: file-name pattern
    "p0": r"p0_\d+\.h5", "p0_ref": r"p0_\d+_ref\.h5", "disp": r"disp_\d+\.h5",
    "indicator": r"indicator_\d+(_ref)?\.h5"}


def file_health(root):
    """Open every file of each kind (header and attributes only); list the ones that fail."""
    result = {}
    for folder, pattern in FILE_KINDS.items():
        paths = sorted(p for p in (Path(root) / folder).glob("*.h5") if re.fullmatch(pattern, p.name))
        failed = []
        for path in paths:
            try:
                with h5py.File(path, "r") as f:
                    for name in f:
                        f[name].shape, dict(f[name].attrs)
            except OSError as error:
                failed.append(dict(file=path.name, error=str(error)))
        result[folder] = dict(files=len(paths), failed=failed)
    return result


def unreadable_p0_phases(health):
    return sorted(int(re.fullmatch(r"p0_(\d+)\.h5", item["file"]).group(1)) for item in health["p0"]["failed"])


def inventory(root, skip_p0):
    """p0_ref's frame order, and every readable p0 file against the p0_ref file of its phase."""
    ref = SourceFrames(root, kind="p0_ref")
    frames = len(ref.times)
    expected = -36 + 0.05 * np.arange(frames)
    mismatched = []
    for k, path in enumerate(ref.paths):
        phase = int(ref.phases[np.flatnonzero(ref.file_of_frame == k)[0]])
        if phase in skip_p0:
            continue
        with h5py.File(Path(root) / "p0" / f"p0_{phase:05d}.h5", "r") as a, h5py.File(path, "r") as b:
            same = (np.array_equal(a["time"][:], b["time"][:]) and a["p0"].shape == b["p0"].shape
                    and int(a["p0"].attrs["resp_phase"]) == phase
                    and all(np.array_equal(a["p0"].attrs[n], b["p0"].attrs[n]) for n in ("fov", "spacing")))
        if not same:
            mismatched.append(phase)
    result = dict(
        p0_ref_phases=len(ref.paths), frames=frames, p0_phases_unreadable=skip_p0,
        p0_phases_differing_from_p0_ref=mismatched,
        largest_time_deviation_s=float(np.max(np.abs(ref.times - expected))),
        phases_cycle=bool(np.array_equal(ref.phases, np.arange(frames) % len(ref.paths))),
        frames_per_phase=sorted({int(np.count_nonzero(ref.phases == k)) for k in range(len(ref.paths))}),
        shape=list(ref.source_shape), spacing=ref.spacing.tolist(), fov=ref.fov.tolist(),
        disp_phases=len(find_phases(Path(root) / "disp", "disp", "displacement", "phase", None)),
        indicator_phases=len(indicator_files(root, reference=False)),
        indicator_ref_phases=len(indicator_files(root, reference=True)))
    ref.close()
    return result


def phase_file(root, phase, reference=False):
    """p0/p0_XXXXX.h5 or p0_ref/p0_XXXXX_ref.h5 by name, checked against its stored phase.

    By name, because find_phases opens every file of the folder and one unreadable file
    would stop it."""
    path = Path(root) / ("p0_ref" if reference else "p0") / f"p0_{phase:05d}{'_ref' if reference else ''}.h5"
    with h5py.File(path, "r") as f:
        if int(f["p0"].attrs["resp_phase"]) != phase:
            raise ValueError(f"{path} stores phase {int(f['p0'].attrs['resp_phase'])}")
    return path


def read_phase_entry(root, phase, entry):
    """p0 (x, y, z) of one entry of one phase file, read directly (no frame order needed)."""
    with h5py.File(phase_file(root, phase), "r") as f:
        return f["p0"][..., entry:entry + 1][..., 0], float(f["time"][entry])


def indicator_checks(root, started):
    reference_files, current_files = indicator_files(root, True), indicator_files(root, False)
    tissues = INDICATOR_TISSUES
    base = read_indicators(reference_files[0], tissues)
    differing = {tissue: [] for tissue in tissues}
    largest = {tissue: 0.0 for tissue in tissues}
    for phase, path in reference_files.items():
        if phase == 0:
            continue
        other = read_indicators(path, tissues)
        for tissue in tissues:
            difference = float(np.max(np.abs(other[tissue] - base[tissue])))
            largest[tissue] = max(largest[tissue], difference)
            if difference > 0:
                differing[tissue].append(phase)
        if phase % 50 == 0:
            log(f"reference indicators: phase {phase}", started)
    current = read_indicators(current_files[0], tissues)
    values = {tissue: np.unique(base[tissue]) for tissue in tissues}
    tumor, core = base["tumor"], base["tumor_core"]
    return dict(
        reference_phases_differing_from_phase_0={t: v[:20] for t, v in differing.items()},
        reference_phases_differing_count={t: len(v) for t, v in differing.items()},
        reference_largest_difference=largest,
        current_phase_0_minus_reference={t: float(np.max(np.abs(current[t] - base[t]))) for t in tissues},
        values={t: dict(count=int(len(v)), smallest=[float(x) for x in v[:9]], largest=float(v[-1]))
                for t, v in values.items()},
        wholly_inside_voxels={t: int(np.count_nonzero(base[t] >= FULL)) for t in tissues},
        any_part_voxels={t: int(np.count_nonzero(base[t] > 0)) for t in tissues},
        tumor_and_core_both_positive=int(np.count_nonzero((tumor > 0) & (core > 0))),
        tumor_plus_core_above_1=int(np.count_nonzero(tumor + core > 1 + 1e-6)),
    ), base


def phase_zero_checks(root, displacements):
    p0, ref = phase_file(root, 0), phase_file(root, 0, reference=True)
    largest, relative = 0.0, 0.0
    with h5py.File(p0, "r") as a, h5py.File(ref, "r") as b:
        count = a["p0"].shape[3]
        for m in range(count):
            x, y = a["p0"][..., m:m + 1], b["p0"][..., m:m + 1]
            difference = float(np.max(np.abs(x - y)))
            largest = max(largest, difference)
            relative = max(relative, difference / max(float(np.max(np.abs(x))), 1e-30))
    u0 = displacements.read(0)
    return dict(frames=int(count), p0_ref_minus_p0_largest=largest, relative_to_frame_max=relative,
                u0_largest_mm=float(np.max(np.abs(u0))))


def displacement_sizes(displacements, body, started):
    rows = []
    for phase in displacements.phases:
        u = displacements.read(phase)
        length = np.sqrt(np.sum(u.astype(np.float64) ** 2, axis=-1))
        rows.append(dict(phase=int(phase), rms_mm=float(np.sqrt(np.mean(length ** 2))),
                         max_mm=float(length.max()), body_rms_mm=float(np.sqrt(np.mean(length[body] ** 2))),
                         body_max_mm=float(length[body].max()),
                         component_max_abs_mm=np.max(np.abs(u.reshape(-1, 3)), axis=0).tolist()))
        if phase % 50 == 0:
            log(f"displacement sizes: phase {phase}", started)
    return rows


def warp_ratios(p, p_ref, u_file, spacing, stride=WARP_STRIDE):
    """||p(X + u(X)) - p_ref|| / ||p - p_ref|| over every `stride`-th voxel, for every order and
    sign of the file components (model axis k takes file component order[k] times signs[k])."""
    sub = (slice(None, None, stride),) * 3
    grid = np.meshgrid(*[np.arange(0, n, stride, dtype=np.float64) for n in p.shape], indexing="ij")
    truth = p_ref[sub].astype(np.float64)
    unwarped = float(np.linalg.norm(p[sub] - truth))
    results = []
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            shift = u_file[sub][..., list(order)] * np.array(signs) / spacing  # voxels
            coordinates = [grid[k] + shift[..., k] for k in range(3)]
            warped = map_coordinates(p.astype(np.float64), coordinates, order=1, mode="nearest")
            results.append(dict(order=list(order), signs=list(signs),
                                ratio=float(np.linalg.norm(warped - truth) / unwarped)))
    results.sort(key=lambda r: r["ratio"])
    return unwarped, results


def warp_checks(root, sizes, started, skip_p0):
    displacements = PhaseDisplacements(root, components=(0, 1, 2))  # raw file order
    readable = [r for r in sizes if r["phase"] not in skip_p0]
    largest = max(readable, key=lambda r: r["body_rms_mm"])["phase"]
    phases = sorted({largest, 25, 50, 100} & set(displacements.phases) - {0} - set(skip_p0))
    files = {phase: phase_file(root, phase) for phase in phases}
    reference = {phase: phase_file(root, phase, reference=True) for phase in phases}
    spacing = float(displacements.geometry["spacing"][0])
    checks = []
    for phase in phases:
        u = displacements.read(phase)
        with h5py.File(files[phase], "r") as a, h5py.File(reference[phase], "r") as b:
            for m in [m for m in WARP_ENTRIES if m < a["p0"].shape[3]]:
                p, p_ref = a["p0"][..., m:m + 1][..., 0], b["p0"][..., m:m + 1][..., 0]
                time_s = float(a["time"][m])
                unwarped, results = warp_ratios(p, p_ref, u, spacing)
                identity = next(r for r in results if r["order"] == [0, 1, 2] and r["signs"] == [1, 1, 1])
                checks.append(dict(phase=int(phase), entry=m, time=time_s, unwarped_difference=unwarped,
                                   best=results[:6], identity=identity, worst=results[-1]))
                log(f"warp phase {phase} entry {m}: best {results[0]['order']} {results[0]['signs']} "
                    f"ratio {results[0]['ratio']:.3f}; identity {identity['ratio']:.3f}", started)
    best_counts = {}
    for check in checks:
        key = f"order {check['best'][0]['order']} signs {check['best'][0]['signs']}"
        best_counts[key] = best_counts.get(key, 0) + 1
    return dict(stride=WARP_STRIDE, phases=phases, checks=checks, best_convention_counts=best_counts)


def lesion_margins(root, started):
    files = indicator_files(root, reference=False)
    union = None
    for phase, path in files.items():
        values = read_indicators(path, ("tumor", "tumor_core"))
        present = (values["tumor"] > 0) | (values["tumor_core"] > 0)
        union = present if union is None else union | present
    indices = np.nonzero(union)
    low, high = np.array([a.min() for a in indices]), np.array([a.max() for a in indices])
    start, shape = np.array(OLD_BOX["start"]), np.array(OLD_BOX["shape"])
    log("lesion margins done", started)
    return dict(lesion_union_low=low.tolist(), lesion_union_high=high.tolist(), old_box=OLD_BOX,
                margin_low=(low - start).tolist(), margin_high=(start + shape - 1 - high).tolist())


def background(root, started, phase_count, frames_to_check=BACKGROUND_FRAMES):
    structure = generate_binary_structure(3, 3)
    frames = []
    for frame in frames_to_check:
        # Frame j is entry j // P of respiratory phase j mod P (P = 200 phases).
        phase, entry = frame % phase_count, frame // phase_count
        p, time_s = read_phase_entry(root, phase, entry)
        top = float(p.max())
        positive = p[p > 0]
        histogram, edges = np.histogram(np.log10(positive / top), bins=np.arange(-12, 0.5, 1.0))
        bodies = []
        for epsilon in EPSILONS:
            mask = p > epsilon * top
            parts, count = label(mask, structure=structure)
            sizes = np.bincount(parts.ravel())[1:]
            largest = parts == (int(np.argmax(sizes)) + 1) if count else np.zeros_like(mask)
            holes = int(np.count_nonzero(binary_fill_holes(largest) & ~largest)) if count else 0
            bodies.append(dict(epsilon=epsilon, voxels=int(mask.sum()), parts=int(count),
                               largest_part_share=float(sizes.max() / mask.sum()) if count else 0.0,
                               second_part_voxels=int(np.sort(sizes)[-2]) if count > 1 else 0,
                               holes_in_largest=holes))
        frames.append(dict(frame=frame, time=time_s, phase=phase,
                           maximum=top, minimum=float(p.min()), exact_zeros=int(np.count_nonzero(p == 0)),
                           negatives=int(np.count_nonzero(p < 0)), voxels=int(p.size),
                           smallest_positive_over_max=float(positive.min() / top) if positive.size else None,
                           log10_value_over_max_histogram=dict(edges=edges.tolist(), counts=histogram.tolist()),
                           bodies=bodies))
        log(f"background frame {frame}", started)
    return frames


def point_curves(root, points, started):
    """p_ref at the points over all frames: per phase file, the points' bounding box, all entries."""
    reference = SourceFrames(root, kind="p0_ref")
    voxels = np.array([point["voxel"] for point in points])
    low, high = voxels.min(axis=0), voxels.max(axis=0) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    local = voxels - low
    curves = np.empty((len(reference.times), len(points)), dtype=np.float32)
    for k, path in enumerate(reference.paths):
        with h5py.File(path, "r") as f:
            values = f["p0"][box + (slice(None),)]  # (bx, by, bz, entries)
        frames = np.flatnonzero(reference.file_of_frame == k)
        entries = reference.index_in_file[frames]
        curves[frames] = values[local[:, 0], local[:, 1], local[:, 2]][:, entries].T
        if (k + 1) % 50 == 0:
            log(f"point curves: {k + 1} phase files", started)
    times = reference.times.copy()
    reference.close()
    return times, curves


def plot_point_curves(path, times, curves, points):
    plt = pyplot(path.parent)
    figure, axes = plt.subplots(len(points), 1, figsize=(10, 1.6 * len(points)), sharex=True, squeeze=False)
    for k, point in enumerate(points):
        ax = axes[k, 0]
        ax.plot(times, curves[:, k], lw=0.4, color="0.2")
        ax.set_title(f"{point['name']} voxel {point['voxel']}, depth {point['depth_mm']:.2f} mm, "
                     f"{point['region_voxels']} voxels", fontsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--background-frames", type=int, nargs="+", default=BACKGROUND_FRAMES,
                        help="series frames of phase 0 whose background is examined")
    args = parser.parse_args(argv)
    started = time.time()
    root, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(data_root=str(root.resolve()), code_commit=git_commit())

    def save():
        (out / "checks.json").write_text(json.dumps(report, indent=2) + "\n")

    report["files"] = file_health(root)
    skip_p0 = unreadable_p0_phases(report["files"])
    log(f"files: {report['files']}", started)
    save()
    report["inventory"] = inventory(root, skip_p0)
    log(f"inventory: {report['inventory']}", started)
    save()
    report["indicators"], indicators = indicator_checks(root, started)
    log(f"indicators: {report['indicators']['reference_phases_differing_count']}", started)
    save()
    displacements = PhaseDisplacements(root, components=(0, 1, 2))
    report["phase_0"] = phase_zero_checks(root, displacements)
    log(f"phase 0: {report['phase_0']}", started)
    save()
    report["background"] = background(root, started, report["inventory"]["p0_ref_phases"], args.background_frames)
    save()
    first, _ = read_phase_entry(root, 0, 0)
    body = first > 0  # for the displacement summary only; the scores take epsilon as an input
    report["displacement_sizes"] = displacement_sizes(displacements, body, started)
    save()
    report["equation_1"] = warp_checks(root, report["displacement_sizes"], started, skip_p0)
    save()
    report["lesion_margins"] = lesion_margins(root, started)
    save()
    report["reference_points"] = {}
    union = []
    for connectivity in (6, 26):
        points, box = reference_points(indicators, float(report["inventory"]["spacing"][0]), connectivity)
        report["reference_points"][str(connectivity)] = dict(points=points, artery_box=box)
        for point in points:
            if all(point["voxel"] != other["voxel"] for other in union):
                union.append(dict(point, name=f"{point['name']} ({connectivity})"))
    save()
    times, curves = point_curves(root, union, started)
    np.savez_compressed(out / "truth_curves.npz", times=times, curves=curves,
                        names=np.array([p["name"] for p in union]), voxels=np.array([p["voxel"] for p in union]))
    plot_point_curves(out / "truth_curves.png", times, curves, union)
    report["seconds"] = time.time() - started
    save()
    log(f"done: {out / 'checks.json'}", started)


if __name__ == "__main__":
    main()
