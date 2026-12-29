"""Error analysis of a dce_moby run (evaluation/moby_error_sums.py, moby_error_analysis.py): cases
with a known answer for every split, and on the tiny run the sums of any process split give the
values of a direct whole-array computation."""
import unittest

import numpy as np

from motion_static.evaluation import (moby_aligned_scores as aligned, moby_error_analysis as analysis,
                                      moby_error_sums as sums_module, moby_rank_check as rank_check,
                                      moby_truth_scores as scores, moby_volume_view as volume_view)
from motion_static.tests import test_moby_truth as truth_tests  # module access: its tests are not collected here


BREATH, DT = 20, 0.05  # frames per breath, seconds per frame


def error_sums(e, u, truth, moving, A, bases, shape, outside=None, vectors=6):
    """An ErrorSums from whole arrays: e, u (F, n, 3), truth and moving (F, n), A (F, R), bases
    {map: W}; B is the whole box. One pass over single-frame "phases", as the module adds them."""
    frames, n = truth.shape
    times = DT * np.arange(frames)
    period = BREATH * DT
    V = np.linalg.svd(truth, full_matrices=False)[0][:, :vectors]
    g_bar, u_bar = e.mean(axis=0), u.mean(axis=0)
    phi = np.concatenate([V, A], axis=1)
    waves = np.exp(-2j * np.pi * np.outer(times, sums_module.HARMONICS) / period)
    total, rows = dict(p_box=truth.sum(axis=0)), []
    for phase in range(BREATH):  # u is the same at every frame of a phase
        j = np.arange(phase, frames, BREATH)
        voxel, frame = sums_module.motion_sums(e[j], u[phase], g_bar, u_bar, waves[j], np.zeros(len(j), bool))
        voxel_i, frame_i = sums_module.intensity_sums(truth[j], moving[j], A[j] @ bases["g_bar"].T, phi[j])
        sums_module.add(total, dict(voxel, **voxel_i))
        rows.append(dict(frame, **frame_i, j=j))
    order = np.argsort(np.concatenate([row["j"] for row in rows]))
    arrays = {f"voxel_{key}": value for key, value in total.items()}
    arrays.update({f"frame_{key}": np.concatenate([row[key] for row in rows])[order] for key in rows[0] if key != "j"})
    for name in analysis.MAPS:
        arrays["basis_" + name] = bases.get(name, bases["g_bar"])
        arrays["outside_" + name] = np.zeros(n, bool) if outside is None else outside
    arrays.update(body=np.arange(n), body_depth=np.full(n, 99.0), times=times, phases=np.arange(frames) % BREATH,
                  window=np.arange(frames), time_vectors=V, A=A, g_bar=g_bar, g_rest=g_bar, u_bar=u_bar)
    meta = dict(region=dict(box_shape=list(shape)), rest_phases=[0], settle_frames=0, frames_per_breath=BREATH,
                breath_period_s=period, harmonics=list(sums_module.HARMONICS), spacing_mm=0.15)
    return analysis.ErrorSums(arrays, meta)


class KnownAnswerTests(unittest.TestCase):
    shape, frames = (12, 12, 12), 20 * BREATH

    def setUp(self):
        rng = np.random.default_rng(3)
        n = int(np.prod(self.shape))
        t = DT * np.arange(self.frames) / (DT * self.frames)  # 0..1 over the series: slow curves
        self.A = np.stack([np.ones_like(t), np.exp(-3 * t), t * np.exp(-6 * t) * 6], axis=1)
        self.W = np.abs(rng.normal(1.0, 0.3, (n, 3)))
        self.truth = self.A @ self.W.T
        self.t = DT * np.arange(self.frames)
        self.omega = 2 * np.pi / (BREATH * DT)
        self.direction = np.array([0.0, 0.6, 0.8])
        self.u = (0.3 * np.sin(self.omega * self.t))[:, None, None] * self.direction * np.ones((1, n, 1))
        self.n, self.rng = n, rng

    def build(self, e=None, W=None, A=None, moving=None, truth=None, **options):
        truth = self.truth if truth is None else truth
        A, W = self.A if A is None else A, self.W if W is None else W
        e = np.zeros_like(self.u) if e is None else e
        return error_sums(e, self.u, truth, truth if moving is None else moving, A, {"g_bar": W}, self.shape, **options)

    def test_motion_that_is_too_small_and_late(self):
        # w(t) = 0.8 v(t - lag) along the breath, and 0.05 mm across it at twice the frequency.
        lag = 0.04
        across = np.array([1.0, 0.0, 0.0])
        w = (0.8 * 0.3 * np.sin(self.omega * (self.t - lag)))[:, None, None] * self.direction
        w = w + (0.05 * np.sin(2 * self.omega * self.t))[:, None, None] * across
        report = analysis.motion_report(self.build(e=self.u - w * np.ones((1, self.n, 1))))
        in_phase = 0.8 * np.cos(self.omega * lag)
        self.assertAlmostEqual(report["slope"]["value"], in_phase, places=9)
        self.assertAlmostEqual(report["harmonics"][0]["gain"]["value"], 0.8, places=9)
        self.assertAlmostEqual(report["harmonics"][0]["lag_ms"]["value"], 40.0, places=6)
        v2, late, side = 0.3 ** 2, (0.8 * 0.3 * np.sin(self.omega * lag)) ** 2, 0.05 ** 2
        error = (1 - in_phase) ** 2 * v2 + late + side
        self.assertAlmostEqual(report["relative_error"]["value"], np.sqrt(error / v2), places=9)
        self.assertAlmostEqual(report["share_amplitude"]["value"], (1 - in_phase) ** 2 * v2 / error, places=9)
        self.assertAlmostEqual(report["share_uncorrelated"]["value"], (late + side) / error, places=9)
        self.assertAlmostEqual(report["share_along_breathing"]["value"], 1 - side / error, places=9)
        self.assertAlmostEqual(report["share_repeated_every_breath"]["value"], 1.0, places=9)
        self.assertAlmostEqual(report["true_motion_along_breathing"]["value"], 1.0, places=9)

    def test_error_that_differs_between_breaths_is_not_repeated(self):
        sign = np.where((np.arange(self.frames) // BREATH) % 2 == 0, 1.0, -1.0)
        e = (0.1 * sign)[:, None, None] * self.direction * np.ones((1, self.n, 1))
        report = analysis.motion_report(self.build(e=e))
        self.assertLess(report["share_repeated_every_breath"]["value"], 1e-12)

    def test_wrong_spatial_maps_leave_no_time_subspace_error(self):
        # The learned a_k span the true curves (another basis of the same space): all error is spatial.
        mix = np.array([[1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [0.0, -0.2, 1.0]])
        W = np.linalg.solve(mix, (self.W + self.rng.normal(0, 0.1, self.W.shape)).T).T
        sums = self.build(A=self.A @ mix, W=W)
        report = analysis.subspace_report(sums)
        self.assertLess(report["learned_subspace"]["nrmse"]["value"], 1e-6)
        self.assertAlmostEqual(report["by_map"]["g_bar"]["share_spatial_maps"]["value"], 1.0, places=9)
        self.assertLess(max(report["principal_angles_degrees"]), 1e-4)

    def test_a_wrong_time_curve_is_a_time_subspace_error(self):
        # Third curve replaced by noise: with the best maps for these curves nothing spatial is left.
        A = self.A.copy()
        A[:, 2] = self.rng.normal(size=self.frames)
        W = np.linalg.lstsq(A, self.truth, rcond=None)[0].T
        report = analysis.subspace_report(self.build(A=A, W=W))
        self.assertAlmostEqual(report["by_map"]["g_bar"]["share_time_subspace"]["value"], 1.0, places=9)
        residual = self.truth - A @ W.T
        spread = np.linalg.norm(self.truth - self.truth.mean())
        self.assertAlmostEqual(report["learned_subspace"]["nrmse"]["value"], np.linalg.norm(residual) / spread, places=9)
        self.assertAlmostEqual(report["by_frame"]["learned"]["nrmse_after_first_breath"],
                               np.linalg.norm(residual[BREATH:]) / spread, places=9)
        self.assertLess(report["optimal_rank_3"]["nrmse"]["value"], 1e-6)

    def test_static_and_enhancement_residuals(self):
        W = self.W.copy()
        W[:, 0] += self.rng.normal(0, 0.1, self.n)  # the constant curve: a static error
        report = analysis.static_dynamic_report(self.build(W=W), "g_bar")
        self.assertAlmostEqual(report["share_static"]["value"], 1.0, places=9)
        W = self.W * 1.1  # the same relative error everywhere: static and enhancement, nothing else
        report = analysis.static_dynamic_report(self.build(W=W), "g_bar")
        self.assertAlmostEqual(report["static_error_over_static_truth"]["value"], 0.1, places=6)
        self.assertAlmostEqual(report["dynamic_error_over_dynamic_truth"]["value"], 0.1, places=6)
        self.assertAlmostEqual(report["share_other"]["value"], 0.0, places=6)
        self.assertGreater(report["share_enhancement"]["value"], 0.05)

    def test_breathing_in_the_learned_curves_is_found_at_the_breathing_lines(self):
        leak = 0.05
        A = self.A.copy()
        A[:, 0] += leak * np.cos(self.omega * self.t)
        report = analysis.spectrum_report(self.build(A=A), "g_bar")
        self.assertAlmostEqual(report["breathing_hz"], 1 / (BREATH * DT), places=9)
        self.assertGreater(report["D"]["share_line_excess"], 0.99)
        self.assertLess(report["p_ref"]["share_line_excess"], 1e-3)
        self.assertLess(report["p_ref_energy_outside_time_vectors"], 1e-9)

    def test_error_in_one_region_only(self):
        outside = np.zeros(self.n, bool)
        outside[:50] = True
        W = self.W.copy()
        W[outside] *= 1.5
        sums = self.build(W=W, outside=outside)
        report = analysis.strata_report(sums, analysis.region_groups(sums, "g_bar"), ("g_bar",))
        self.assertAlmostEqual(report["outside box"]["intensity"]["g_bar"]["share_error"]["value"], 1.0, places=9)
        self.assertAlmostEqual(report["outside box"]["intensity"]["g_bar"]["rrmse"]["value"], 0.5, places=9)
        self.assertLess(report["outside box"]["intensity"]["g_bar"]["nrmse_without"]["value"], 1e-6)
        self.assertEqual(sum(row["voxels"] for row in report.values()), self.n)

    def test_motion_error_across_the_image_gradient(self):
        # p_ref is a ramp along y; the model misses only the z part of the motion.
        y = np.unravel_index(np.arange(self.n), self.shape)[1]
        truth = np.outer(1 + self.A[:, 1], 1 + 0.1 * y)
        e = self.u * np.array([0.0, 0.0, 1.0])
        sums = self.build(e=e, truth=truth, W=np.zeros_like(self.W))
        size, unit, _, _ = analysis.gradient_strata(sums)
        self.assertTrue(np.allclose(np.abs(unit[:, 1]), 1))
        self.assertTrue(np.allclose(size, size[0]))
        row = analysis.strata_report(sums, {"all": np.ones(self.n, bool)}, ("g_bar",), unit)["all"]["motion"]
        self.assertLess(row["relative_error_along"]["value"], 1e-9)
        self.assertAlmostEqual(row["relative_error_across"]["value"], 1.0, places=9)
        self.assertAlmostEqual(row["truth_share_along"]["value"], 0.36, places=9)


class EndToEndTests(truth_tests.TruthFolder):
    tiny_run = truth_tests.EndToEndTests.tiny_run
    epsilon = 0.2

    def analysis_of(self, run, out, world):
        shared = ["--run", str(run), "--out", str(out), "--epsilon", str(self.epsilon), "--aligned",
                  str(self.root / "aligned"), "--rank-check", str(self.root / "rank"), "--batch-points", "60"]
        for rank in range(world):
            sums_module.main(["sums", *shared, "--rank", str(rank), "--world-size", str(world), "--settle-frames", "4"])
        sums_module.main(["maps", *shared])
        return analysis.main(["--out", str(out)])

    def test_any_process_split_gives_the_direct_values(self):
        run = self.tiny_run()
        common = ["--run", str(run), "--epsilon", str(self.epsilon)]
        for step in ("motion", "aligned"):
            aligned.main([step, *common, "--out", str(self.root / "aligned")]
                         + (["--artery-connectivity", "none"] if step == "aligned" else []))
        saved = aligned.main(["merge", "--out", str(self.root / "aligned")])
        rank_check.main([*common, "--out", str(self.root / "rank"), "--artery-connectivity", "none"])
        one = self.analysis_of(run, self.root / "one", 1)
        three = self.analysis_of(run, self.root / "three", 3)

        # Direct computation from the scorer's inputs: whole arrays, no sums.
        args = type("Args", (), dict(run=run, epsilon=self.epsilon, rank=0, world_size=1, source_root=None,
                                     device="cpu", batch_points=1000, threads=1))()
        inputs = scores.scoring_inputs(args)
        body, window, times = inputs["body"], inputs["window"], inputs["p0"].times
        X = scores.voxel_points(inputs["axes"], tuple(inputs["p0"].shape), body)
        queries, scale = inputs["queries"], inputs["scale"]
        u = np.array([inputs["displacements"].read(int(p)).reshape(-1, 3)[body] for p in inputs["window_phases"]], float)
        e = np.array([queries.motion(X + u[k], times[j]) for k, j in enumerate(window)], float) + u
        P = np.array([inputs["ref"].read_raw(int(j)).reshape(-1)[body] for j in window], float)
        J = lambda points: scale * np.array([queries.intensity(points, times[j]) for j in window], float)
        own = scale * np.array([queries.intensity(X + e[k], times[j]) for k, j in enumerate(window)], float)
        rest = (inputs["window_phases"] == 0) & (window >= 4)  # only phase 0 has u = 0 here
        g_bar, g_rest, u_bar = e.mean(axis=0), e[rest].mean(axis=0), u.mean(axis=0)
        scores.close_inputs(inputs)
        norm, spread = np.linalg.norm, np.linalg.norm(P - P.mean())
        D = {"zero": J(X) - P, "g_bar": J(X + g_bar) - P, "g_rest": J(X + g_rest) - P}
        A = sums_module.time_coefficients(queries, times[window])
        delta, v = e - g_bar, u - u_bar
        w = v - delta
        centered = D["g_rest"] - D["g_rest"].mean(axis=0)
        slope = np.sum(w * v, axis=(0, 2)) / np.sum(v ** 2, axis=(0, 2))
        expected = [
            (lambda r: r["reference_map"]["intensity_at_own_position"]["nrmse"], norm(own - P) / spread),
            (lambda r: r["reference_map"]["shares_of_g_bar_error"]["shift"],
             norm(J(X + g_bar) - own) ** 2 / norm(D["g_bar"]) ** 2),
            (lambda r: r["static_dynamic"]["g_rest"]["share_static"],
             1 - norm(centered) ** 2 / norm(D["g_rest"]) ** 2),
            (lambda r: r["time_subspace"]["learned_subspace"]["nrmse"],
             norm(P - A @ np.linalg.lstsq(A, P, rcond=None)[0]) / spread),
            (lambda r: r["motion"]["all"]["relative_error"], norm(delta) / norm(v)),
            (lambda r: r["reference_map"]["motion_error_by_map"]["g_rest"], norm(e - g_rest) / norm(v)),
            (lambda r: r["motion"]["all"]["slope"], np.sum(w * v) / np.sum(v ** 2)),
            (lambda r: r["motion"]["all"]["share_amplitude"],
             np.sum((1 - slope) ** 2 * np.sum(v ** 2, axis=(0, 2))) / norm(delta) ** 2)]
        expected += [(lambda r, k=k: r["reference_map"]["intensity_by_map"][k]["nrmse"], norm(d) / spread)
                     for k, d in D.items()]
        for report in (one, three):
            for read, value in expected:
                self.assertLess(abs(read(report)["value"] / value - 1), 1e-4)
            self.assertAlmostEqual(report["reference_map"]["check_sum"], 1.0, places=5)
            for row in report["time_subspace"]["by_map"].values():
                self.assertAlmostEqual(row["check_sum"], 1.0, places=5)
            self.assertAlmostEqual(report["reference_map"]["intensity_by_map"]["g_bar"]["nrmse"]["value"],
                                   saved["intensity"]["per_voxel"]["nrmse"], places=5)
            self.assertLess(abs(report["motion"]["all"]["relative_error"]["value"]
                                / saved["motion"]["e_mot_aligned_reference_free"] - 1), 1e-6)  # float32 model
            self.assertEqual(report["rest_phases"], [0])
            self.assertIsNone(report["spectrum"]["g_bar"])  # 5 breaths: too short for the lines
        # Shares over disjoint groups add up to 1.
        for groups in (*one["regions"].values(), one["gradient"]["all"]):
            self.assertAlmostEqual(sum(row["share_voxels"] for row in groups.values()), 1.0, places=9)
            self.assertAlmostEqual(sum(row["motion"]["share_error"]["value"] for row in groups.values()
                                       if "motion" in row), 1.0, places=9)
        for name in ("error_analysis.json", "intensity_errors.png", "motion_errors.png", "error_maps.png"):
            self.assertTrue((self.root / "three" / name).exists(), name)
        # The 3D view's volumes (moby_volume_view.py) are the same model and truth, frame by frame.
        volume_view.main(["extract", "--run", str(run), "--out", str(self.root / "view"), "--epsilon", str(self.epsilon),
                          "--sums", str(self.root / "one" / "error_sums.npz"), "--frames", "3", "8"])
        with np.load(self.root / "view" / "volumes.npz") as f:
            rows = np.flatnonzero(np.isin(body, np.ravel_multi_index(f["arrows"].T, inputs["p0"].shape)))
            for k, j in enumerate((3, 8)):
                self.assertTrue(np.array_equal(f["p_ref"][k][body], P[j].astype(np.float32)))
                self.assertTrue(np.allclose(f["J_g_rest"][k][body], (D["g_rest"] + P)[j], atol=1e-5))
                self.assertTrue(np.allclose(f["v"][k], v[j][rows], atol=1e-5))
                self.assertTrue(np.allclose(f["w"][k], w[j][rows], atol=1e-5))
        frames = volume_view.main(["html", "--out", str(self.root / "view"), "--breath", "3", "--series", "3", "8",
                                   "--map", "g_rest"])
        self.assertAlmostEqual(frames[1]["error"][1], norm(D["g_rest"][8]) / norm(P[8] - P[8].mean()), places=4)
        self.assertAlmostEqual(frames[1]["error"][2], norm(delta[8]) / norm(v[8]), places=4)
        # Inputs of another model are refused.
        record = self.root / "rank" / "rank_check.json"
        record.write_text(record.read_text().replace(one["model_sha256"], "0" * 64))
        with self.assertRaises(ValueError):
            self.analysis_of(run, self.root / "other", 1)


if __name__ == "__main__":
    unittest.main()
