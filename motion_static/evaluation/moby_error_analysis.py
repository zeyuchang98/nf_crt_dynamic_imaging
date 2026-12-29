"""Error analysis of a trained 3D dce_moby run from its per-voxel sums (METRICS.md 3.12; agreed with
the user 2026-12-28). Local, no model and no data files: it reads OUT/error_sums.npz of
evaluation/moby_error_sums.py (notation there).

    python -m motion_static.evaluation.moby_error_analysis --out OUT

Intensity residual for a fixed reference map g: D_g(X, t) = s J(X + g(X), t) - p_ref(X, t).
  0 reference map    D_gbar = T + F, F = s J(X + e_j) - p_ref (J read at the model's own position)
                     and T = s J(X + g_bar) - s J(X + e_j); and the scores of g_rest = mean of d
                     over the phases without motion.
  1 static, dynamic  sum_j D^2 = N mean(D)^2 + sum_j (D - mean D)^2; the second part inside the span
                     of the top 3 time vectors of p_ref (centered) and outside it.
  2 regions          outside the box, near a box face, body edge, interior (disjoint, in this order).
  3 gradient         strata of |grad mean_t p_ref|; motion error along and across that gradient.
  4 time subspace    |D|^2 = |P (I - Pi_A)|^2 + |s W_g A^T - P Pi_A|^2, exact because s J lies in the
                     span of the learned a_k(t); the first part does not depend on g.
  5 spectrum         energy of p_ref, s J and D below 0.2 Hz, at the breathing lines, and elsewhere.
  6 motion           model motion w = v - delta against v: |delta|^2 = (1 - a)^2 |v|^2 + |w - a v|^2 per
                     voxel with a = <w, v> / |v|^2; lag; direction; part repeated in every breath.

Writes error_analysis.json and three figures. Intervals are 95% percentile intervals of a bootstrap
over blocks of 8^3 voxels: spatial variation inside this one run, not between runs or seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MAPS = ("zero", "g_c", "g_bar", "g_rest")
SIGNAL_RANK = 3  # the intensity rank R of the runs, and the gap of p_ref's spectrum
FACE_VOXELS = 4  # "near a box face": fewer than this many voxels from a face
EDGE_VOXELS = 2  # "body edge": at most this many voxels from a voxel outside the body
GRADIENT_PERCENTILES = (0, 50, 75, 90, 95, 99, 100)
SLOW_HZ = 0.2  # half the breathing frequency: the enhancement lies below it
LINE_BINS = 2  # half width of a breathing line in bins (main lobe of the Hann window)
BLOCK_VOXELS, BOOTSTRAP_DRAWS = 8, 1000


def dot(a, b):
    return np.einsum("nk,nk->n", a, b)


def trace(matrices):
    return np.einsum("naa->n", matrices)


def quadratic(matrices, vectors):
    """vectors^T matrices vectors, per voxel."""
    return np.einsum("na,nab,nb->n", vectors, matrices, vectors)


class ErrorSums:
    """error_sums.npz, and block-bootstrap estimates of ratios of voxel sums."""

    def __init__(self, arrays, meta, seed=0):
        self.arrays, self.meta = arrays, meta
        shape = meta["region"]["box_shape"]
        self.index = np.stack(np.unravel_index(arrays["body"], shape), axis=1)
        block_shape = [int(np.ceil(n / BLOCK_VOXELS)) for n in shape]
        blocks = np.ravel_multi_index((self.index // BLOCK_VOXELS).T, block_shape)
        _, self.block = np.unique(blocks, return_inverse=True)
        self.blocks = int(self.block.max()) + 1
        self.draws = np.random.default_rng(seed).multinomial(self.blocks, np.full(self.blocks, 1 / self.blocks),
                                                             size=BOOTSTRAP_DRAWS).astype(np.float64)
        self.frames = len(arrays["times"])
        self.rank_v = arrays["time_vectors"].shape[1]
        self.gram = arrays["A"].T @ arrays["A"]

    def __getitem__(self, key):
        return self.arrays[key]

    def estimate(self, statistic, *columns):
        """statistic(*sums over voxels) with its 95% interval; columns: per-voxel values."""
        by_block = np.stack([np.bincount(self.block, weights=np.asarray(c, dtype=np.float64), minlength=self.blocks)
                             for c in columns])
        with np.errstate(invalid="ignore", divide="ignore"):
            value = float(statistic(*by_block.sum(axis=1)))
            draws = statistic(*(by_block @ self.draws.T))
        return dict(value=value, ci95=np.nanpercentile(draws, [2.5, 97.5]).tolist())

    def share(self, part, whole):
        return self.estimate(lambda a, b: a / b, part, whole)

    def relative(self, error2, truth2):
        return self.estimate(lambda a, b: np.sqrt(np.maximum(a, 0) / b), error2, truth2)

    def nrmse(self, error2, mask=None):
        """nRMSE and RRMSE over the voxels of `mask` and all frames, from per-voxel squared errors."""
        keep = np.ones(len(error2)) if mask is None else mask.astype(np.float64)
        p, p2 = self["voxel_p"] * keep, self["voxel_p2"] * keep
        return dict(
            nrmse=self.estimate(lambda s, a, b, n: np.sqrt(np.maximum(s, 0) / (b - a ** 2 / (n * self.frames))),
                                error2 * keep, p, p2, keep),
            rrmse=self.relative(error2 * keep, p2))

    def residual(self, name):
        """Per-voxel sums of D_g over time: D^2, D, D V and D's spatial coefficients W_g."""
        W, projections = self["basis_" + name], self["voxel_p_phi"]
        PV, PA = projections[:, :self.rank_v], projections[:, self.rank_v:]
        return dict(W=W, squared=self["voxel_p2"] - 2 * dot(W, PA) + dot(W @ self.gram, W),
                    total=W @ self["A"].sum(axis=0) - self["voxel_p"],
                    on_vectors=W @ (self["A"].T @ self["time_vectors"]) - PV)


# ---------------------------------------------------------------------------------------
# Intensity
# ---------------------------------------------------------------------------------------

def reference_map_report(sums):
    squared = sums.residual("g_bar")["squared"]
    fit2, shift2, cross = sums["voxel_fit2"], sums["voxel_shift2"], sums["voxel_fit_shift"]
    rest = np.isin(sums["phases"], sums.meta["rest_phases"]) & (sums["window"] >= sums.meta["settle_frames"])
    frame_total = sums["frame_fit2"] + sums["frame_shift2"] + 2 * sums["frame_fit_shift"]

    def frame_shares(chosen):
        whole = frame_total[chosen].sum()
        return dict(frames=int(chosen.sum()), shift=float(sums["frame_shift2"][chosen].sum() / whole),
                    fit=float(sums["frame_fit2"][chosen].sum() / whole),
                    cross=float(2 * sums["frame_fit_shift"][chosen].sum() / whole))

    distance = np.linalg.norm(sums["g_rest"] - sums["g_bar"], axis=1)
    return dict(
        intensity_by_map={name: sums.nrmse(sums.residual(name)["squared"]) for name in MAPS},
        intensity_at_own_position=sums.nrmse(fit2),
        shares_of_g_bar_error=dict(shift=sums.share(shift2, squared), fit=sums.share(fit2, squared),
                                   cross=sums.share(2 * cross, squared)),
        shares_at_rest=frame_shares(rest), shares_moving=frame_shares(~rest),
        g_rest_minus_g_bar_rms_mm=float(np.sqrt(np.mean(distance ** 2))),
        check_sum=float(np.sum(fit2 + shift2 + 2 * cross) / np.sum(squared)))


def static_dynamic_report(sums, name):
    residual, frames = sums.residual(name), sums.frames
    static = residual["total"] ** 2 / frames
    dynamic = residual["squared"] - static
    vectors = sums["time_vectors"][:, :SIGNAL_RANK]
    # D on an orthonormal basis U of the centered vectors C = U S R^T: D U = (D C) R S^-1, and D C
    # takes out the vectors' means. If the span holds a constant curve, C loses one dimension.
    _, size, directions = np.linalg.svd(vectors - vectors.mean(axis=0), full_matrices=False)
    kept = size > 1e-6 * size[0]
    on_centered = residual["on_vectors"][:, :SIGNAL_RANK] - np.outer(residual["total"], vectors.mean(axis=0))
    enhancement = np.sum((on_centered @ directions[kept].T / size[kept]) ** 2, axis=1)
    truth_static = sums["voxel_p"] ** 2 / frames
    truth_dynamic = sums["voxel_p2"] - truth_static
    squared = residual["squared"]
    return dict(share_static=sums.share(static, squared), share_enhancement=sums.share(enhancement, squared),
                share_other=sums.share(dynamic - enhancement, squared),
                static_error_over_static_truth=sums.relative(static, truth_static),
                dynamic_error_over_dynamic_truth=sums.relative(dynamic, truth_dynamic),
                truth_share_static=sums.share(truth_static, sums["voxel_p2"]))


def subspace_report(sums):
    projections = sums["voxel_p_phi"]
    PV, PA = projections[:, :sums.rank_v], projections[:, sums.rank_v:]
    best = np.linalg.solve(sums.gram, PA.T).T  # best spatial maps for the learned a_k(t)
    outside = sums["voxel_p2"] - dot(best, PA)
    optimal = sums["voxel_p2"] - np.sum(PV[:, :SIGNAL_RANK] ** 2, axis=1)
    basis = np.linalg.qr(sums["A"])[0]
    cosines = np.linalg.svd(basis.T @ sums["time_vectors"][:, :SIGNAL_RANK], compute_uv=False)
    by_map = {}
    for name in MAPS:
        residual = sums.residual(name)
        difference = residual["W"] - best
        spatial = dot(difference @ sums.gram, difference)
        by_map[name] = dict(share_time_subspace=sums.share(outside, residual["squared"]),
                            share_spatial_maps=sums.share(spatial, residual["squared"]),
                            check_sum=float(np.sum(outside + spatial) / np.sum(residual["squared"])))
    return dict(learned_subspace=sums.nrmse(outside), optimal_rank_3=sums.nrmse(optimal),
                principal_angles_degrees=np.degrees(np.arccos(np.clip(cosines, 0, 1))).tolist(),
                captured_share_of_time_vectors=np.sum((basis.T @ sums["time_vectors"]) ** 2, axis=0)[:6].tolist(),
                by_map=by_map)


def spectra(sums, name):
    """One-sided energy spectra (Hann window, mean removed) of p_ref, s J and D summed over B, from
    whole breaths after the first one. None for a series too short to separate the lines."""
    per_breath, times = sums.meta["frames_per_breath"], sums["times"]
    breaths = (sums.frames - per_breath) // per_breath
    if breaths < 8 * LINE_BINS:
        return None
    chosen = slice(per_breath, per_breath * (1 + breaths))
    functions = np.concatenate([sums["time_vectors"], sums["A"]], axis=1)[chosen]
    window = np.hanning(len(functions) + 1)[:-1, None]  # periodic Hann
    transform = np.fft.rfft((functions - functions.mean(axis=0)) * window, axis=0)
    frequency = np.fft.rfftfreq(len(functions), float(times[-1] - times[0]) / (len(times) - 1))
    PV, W = sums["voxel_p_phi"][:, :sums.rank_v], sums["basis_" + name]
    zero_v, zero_a = np.zeros_like(PV), np.zeros_like(W)
    energy = {}
    for key, coefficients in (("p_ref", np.hstack([PV, zero_a])), ("sJ", np.hstack([zero_v, W])),
                              ("D", np.hstack([-PV, W]))):
        gram = coefficients.T @ coefficients
        energy[key] = np.einsum("fa,ab,fb->f", transform.conj(), gram, transform).real
    line_of_bin = np.arange(len(frequency)) / breaths  # the breathing frequency is bin `breaths`
    nearest = np.round(line_of_bin)
    on_line = (nearest >= 1) & (np.abs(line_of_bin - nearest) * breaths <= LINE_BINS)
    return dict(frequency=frequency, energy=energy, on_line=on_line, breaths=breaths)


def spectrum_report(sums, name):
    result = spectra(sums, name)
    if result is None:
        return None
    frequency, on_line, breaths = result["frequency"], result["on_line"], result["breaths"]
    slow = (frequency < SLOW_HZ) & ~on_line
    report = dict(breaths=int(breaths), breathing_hz=float(frequency[breaths]),
                  p_ref_energy_outside_time_vectors=float(1 - np.sum(sums["voxel_p_phi"][:, :sums.rank_v] ** 2)
                                                          / np.sum(sums["voxel_p2"])))
    truth_total = result["energy"]["p_ref"].sum()
    for key, energy in result["energy"].items():
        # Continuous spectrum under a line: the median of the bins beside it.
        excess = 0.0
        for center in range(breaths, len(energy), breaths):
            beside = [b for b in range(center - 6 * LINE_BINS, center + 6 * LINE_BINS + 1)
                      if abs(b - center) > LINE_BINS and b < len(energy)]
            line = energy[max(center - LINE_BINS, 0):center + LINE_BINS + 1]
            excess += line.sum() - len(line) * np.median(energy[beside])
        total = energy.sum()
        report[key] = dict(share_slow=float(energy[slow].sum() / total), share_lines=float(energy[on_line].sum() / total),
                           share_other=float(energy[~slow & ~on_line].sum() / total),
                           share_line_excess=float(excess / total),
                           line_excess_over_dynamic_truth=float(np.sqrt(max(excess, 0) / truth_total)))
    return report


# ---------------------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------------------

def breathing_direction(sums):
    """Unit vector of the largest true motion at each voxel, and the share of |v|^2 along it."""
    values, vectors = np.linalg.eigh(sums["voxel_v_v"])
    return vectors[:, :, -1], values[:, -1] / np.maximum(values.sum(axis=1), 1e-300)


def motion_report(sums):
    delta2, v2 = trace(sums["voxel_delta_delta"]), trace(sums["voxel_v_v"])
    w_v = v2 - trace(sums["voxel_delta_v"])
    w2 = 2 * w_v - v2 + delta2
    slope = w_v / v2
    amplitude = (1 - slope) ** 2 * v2
    direction, _ = breathing_direction(sums)
    along = quadratic(sums["voxel_delta_delta"], direction)
    # Complex gain of w against v along the breathing direction, at each harmonic of the breath:
    # w(t) = v(t - lag) multiplies the wave exp(-i w t) sum by exp(-i w lag).
    v_wave = np.einsum("na,nah->nh", direction, sums["voxel_v_wave"])
    w_wave = v_wave - np.einsum("na,nah->nh", direction, sums["voxel_delta_wave"])
    period, harmonics = sums.meta["breath_period_s"], []
    wave_energy = np.sum(np.abs(v_wave) ** 2)
    for h, harmonic in enumerate(sums.meta["harmonics"]):
        cross, power = w_wave[:, h] * v_wave[:, h].conj(), np.abs(v_wave[:, h]) ** 2
        omega = 2 * np.pi * harmonic / period
        harmonics.append(dict(
            harmonic=harmonic,
            gain=sums.estimate(lambda a, b, c: np.hypot(a, b) / c, cross.real, cross.imag, power),
            lag_ms=sums.estimate(lambda a, b: -1000 * np.arctan2(b, a) / omega, cross.real, cross.imag),
            share_of_v=float(power.sum() / wave_energy)))
    order = np.argsort(slope)
    weight = np.cumsum(v2[order]) / v2.sum()
    return dict(
        relative_error=sums.relative(delta2, v2), slope=sums.share(w_v, v2),
        correlation=sums.estimate(lambda a, b, c: a / np.sqrt(b * c), w_v, w2, v2),
        share_amplitude=sums.share(amplitude, delta2), share_uncorrelated=sums.share(delta2 - amplitude, delta2),
        share_amplitude_one_slope=sums.estimate(lambda a, b, c: (1 - a / b) ** 2 * b / c, w_v, v2, delta2),
        slope_percentiles={f"p{q}": float(slope[order][np.searchsorted(weight, q / 100)]) for q in (10, 25, 50, 75, 90)},
        true_motion_along_breathing=sums.share(quadratic(sums["voxel_v_v"], direction), v2),
        share_along_breathing=sums.share(along, delta2),
        share_repeated_every_breath=sums.share(sums["voxel_delta_repeated"], delta2), harmonics=harmonics)


# ---------------------------------------------------------------------------------------
# Strata
# ---------------------------------------------------------------------------------------

def region_groups(sums, name):
    """Disjoint groups of B; a voxel belongs to the first that applies."""
    shape = np.array(sums.meta["region"]["box_shape"])
    outside = sums["outside_" + name].astype(bool)
    face = np.minimum(sums.index, shape - 1 - sums.index).min(axis=1) < FACE_VOXELS
    edge = sums["body_depth"] <= EDGE_VOXELS
    return {"outside box": outside, "box face": face & ~outside, "body edge": edge & ~face & ~outside,
            "interior": ~edge & ~face & ~outside}


def gradient_strata(sums):
    """|grad mean_t p_ref| over B's mean intensity (1/mm), its unit direction, and strata of B."""
    shape = sums.meta["region"]["box_shape"]
    mean = (sums["voxel_p_box"] / sums.frames).reshape(shape)
    gradient = np.stack([part.reshape(-1)[sums["body"]] for part in np.gradient(mean, sums.meta["spacing_mm"])], axis=1)
    size = np.linalg.norm(gradient, axis=1)
    unit = gradient / np.maximum(size, 1e-300)[:, None]
    size = size / (sums["voxel_p"].mean() / sums.frames)
    edges = np.percentile(size, GRADIENT_PERCENTILES)
    stratum = np.clip(np.searchsorted(edges, size, side="right") - 1, 0, len(edges) - 2)
    names = [f"{a}-{b}%" for a, b in zip(GRADIENT_PERCENTILES[:-1], GRADIENT_PERCENTILES[1:])]
    return size, unit, edges, {name: stratum == k for k, name in enumerate(names)}


def strata_report(sums, strata, intensity_maps, unit=None):
    """Intensity and motion errors of each stratum: its share of voxels and of the squared error, and
    its own relative error; with `unit`, the motion error along and across that direction."""
    delta2, v2 = trace(sums["voxel_delta_delta"]), trace(sums["voxel_v_v"])
    w_v = v2 - trace(sums["voxel_delta_v"])
    if unit is not None:
        delta_along, v_along = quadratic(sums["voxel_delta_delta"], unit), quadratic(sums["voxel_v_v"], unit)
    residuals = {name: sums.residual(name)["squared"] for name in intensity_maps}
    inside_any = np.any(list(strata.values()), axis=0)
    report = {}
    for key, mask in strata.items():
        row = dict(voxels=int(mask.sum()), share_voxels=float(mask.sum() / max(inside_any.sum(), 1)))
        if mask.any():
            row["motion"] = dict(share_error=sums.share(delta2 * mask, delta2 * inside_any),
                                 relative_error=sums.relative(delta2 * mask, v2 * mask),
                                 slope=sums.share(w_v * mask, v2 * mask))
            if unit is not None:
                row["motion"].update(
                    relative_error_along=sums.relative(delta_along * mask, v_along * mask),
                    relative_error_across=sums.relative((delta2 - delta_along) * mask, (v2 - v_along) * mask),
                    share_along=sums.share(delta_along * mask, delta2 * mask),
                    truth_share_along=sums.share(v_along * mask, v2 * mask))
            row["intensity"] = {name: dict(share_error=sums.share(squared * mask, squared * inside_any),
                                           **sums.nrmse(squared, mask),
                                           nrmse_without=sums.nrmse(squared, inside_any & ~mask)["nrmse"]
                                           if (inside_any & ~mask).any() else None)
                                for name, squared in residuals.items()}
        report[key] = row
    return report


# ---------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------

def analyze(sums):
    size, unit, edges, strata = gradient_strata(sums)
    interior = region_groups(sums, "g_bar")["interior"]
    return dict(
        definitions="METRICS.md Section 3.12", **sums.meta, frames=sums.frames,
        settings=dict(face_voxels=FACE_VOXELS, edge_voxels=EDGE_VOXELS, gradient_percentiles=GRADIENT_PERCENTILES,
                      slow_hz=SLOW_HZ, line_bins=LINE_BINS, block_voxels=BLOCK_VOXELS, blocks=sums.blocks,
                      bootstrap_draws=BOOTSTRAP_DRAWS),
        reference_map=reference_map_report(sums),
        static_dynamic={name: static_dynamic_report(sums, name) for name in ("g_bar", "g_rest")},
        regions={name: strata_report(sums, region_groups(sums, name), (name,)) for name in ("g_bar", "g_rest")},
        gradient=dict(edges_per_mm=edges.tolist(), all=strata_report(sums, strata, ("g_bar", "g_rest"), unit),
                      interior=strata_report(sums, {key: mask & interior for key, mask in strata.items()},
                                             ("g_bar", "g_rest"), unit)),
        time_subspace=subspace_report(sums),
        spectrum={name: spectrum_report(sums, name) for name in ("g_bar", "g_rest")},
        motion=dict(all=motion_report(sums)))


def load_sums(out):
    with np.load(Path(out) / "error_sums.npz") as f:
        return ErrorSums({key: f[key] for key in f.files if key != "meta"}, json.loads(str(f["meta"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="folder with error_sums.npz")
    out = Path(parser.parse_args(argv).out)
    sums = load_sums(out)
    report = analyze(sums)
    (out / "error_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out / 'error_analysis.json'}", flush=True)
    return report


if __name__ == "__main__":
    main()
