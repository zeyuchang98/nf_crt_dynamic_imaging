"""Aligned truth scores (evaluation/moby_aligned_scores.py): a model that is the truth seen from a
fixed, shifted reference scores 0 after alignment; on the tiny run, any split over processes gives
the scores of a direct computation."""
import json
import unittest

import h5py
import numpy as np
import torch

from motion_static.evaluation import moby_aligned_scores as aligned, moby_truth_scores as scores
from motion_static.run import build_model
from motion_static.tests import test_moby_truth as truth_tests  # module access: its tests are not collected here
from motion_static.tests.test_streamed_training import BOX_SHAPE, BOX_START, FRAMES_PER_PHASE, GEOMETRY, PHASES


SHAPE = (6, 5, 4)
AXES = tuple(0.15 * (np.arange(n) + 0.5) for n in SHAPE)
OFFSET = np.array([0.04, -0.03, 0.02])
LINEAR = np.array([[0.05, 0.01, 0.0], [0.0, -0.04, 0.02], [0.01, 0.0, 0.03]])  # g(X) = OFFSET + LINEAR X


def reference_map(points):
    """g(X): the fixed map from the truth's reference (phase 0) to the model's reference."""
    return OFFSET + points @ LINEAR.T


def true_reference_intensity(points, t):
    """A smooth p_ref(X, t), positive, with a time course."""
    return (1 + 0.1 * t) * (1 + points @ np.array([0.7, -0.4, 0.5])) + 0.5


class ShiftedReferenceQueries:
    """The exact model seen from the reference X + g(X): d(x, t) = -u + g(x - u) for the
    uniform displacement u of the current phase, and J(q, t) = p_ref(phi^-1(q), t) / s with
    phi(X) = X + g(X). Then e_j(X) = g(X) and s J(X + g(X), t) = p_ref(X, t) exactly."""

    def __init__(self, scale):
        self.scale, self.u = scale, np.zeros(3)

    def motion(self, points, t):
        return -self.u + reference_map(points - self.u)

    def intensity(self, points, t):
        reference = np.linalg.solve(np.eye(3) + LINEAR, (points - OFFSET).T).T
        return true_reference_intensity(reference, t) / self.scale


class ExactAlignmentTests(unittest.TestCase):
    def test_a_fixed_reference_map_is_found_and_leaves_no_aligned_error(self):
        scale = 2.0
        queries = ShiftedReferenceQueries(scale)
        body = np.arange(int(np.prod(SHAPE)))
        points = scores.voxel_points(AXES, SHAPE, body)
        times = np.arange(12) * 0.5
        phase_shifts = {0: np.zeros(3), 1: np.array([0.05, 0.02, -0.03]), 2: np.array([-0.02, 0.06, 0.04])}
        phase_frames = {phase: np.arange(phase, 12, 3) for phase in phase_shifts}  # frame j in phase j % 3

        # Step 1: g_bar = mean_j e_j = g, since e_j = g at every frame.
        sum_e, sum_u = np.zeros((len(body), 3)), np.zeros((len(body), 3))
        for phase, shift in phase_shifts.items():
            queries.u = shift
            piece = aligned.motion_phase_sums(queries, phase_frames[phase], times, np.broadcast_to(shift, (*SHAPE, 3)),
                                              AXES, body)
            sum_e += piece[0]
            sum_u += piece[1]
        g_bar, u_bar = sum_e / 12, sum_u / 12
        self.assertTrue(np.allclose(g_bar, reference_map(points), atol=1e-12))
        self.assertTrue(np.allclose(u_bar, np.mean(list(phase_shifts.values()), axis=0), atol=1e-12))
        g_c = g_bar.mean(axis=0)

        # Step 2: no aligned motion or intensity error with g_bar; the raw error is |g|.
        for phase, shift in phase_shifts.items():
            queries.u = shift
            frames = phase_frames[phase]
            arrays = aligned.aligned_phase(
                queries, scale, frames, times, lambda frame: true_reference_intensity(points, times[frame]).reshape(SHAPE),
                np.broadcast_to(shift, (*SHAPE, 3)), AXES, body, g_bar, g_c, u_bar, np.array([0, 7]))
            motion = dict(zip(aligned.MOTION_COLUMNS, arrays["motion"].T))
            self.assertTrue(np.allclose(motion["e_minus_gbar2"], 0, atol=1e-20))
            self.assertTrue(np.allclose(motion["e2"], np.sum(reference_map(points) ** 2)))
            # g is not a translation: g_c leaves the non-uniform part, sum |g - g_c|^2.
            self.assertTrue(np.allclose(motion["e_minus_gc2"], np.sum((reference_map(points) - g_c) ** 2)))
            self.assertTrue(np.allclose(motion["u_minus_ubar2"], np.sum((shift - u_bar) ** 2)))
            for row in arrays["intensity_voxel"]:
                self.assertLess(scores.nrmse_of(row), 1e-12)
            self.assertTrue(all(scores.nrmse_of(row) > 1e-3 for row in arrays["intensity_translation"]))
            self.assertTrue(np.allclose(arrays["tac_voxel"], arrays["tac_truth"], atol=1e-12))


class EndToEndTests(truth_tests.TruthFolder):
    tiny_run = truth_tests.EndToEndTests.tiny_run

    def steps(self, run, out, motion_world, aligned_world, epsilon=0.2):
        for rank in range(motion_world):
            aligned.main(["motion", "--run", str(run), "--out", str(out), "--epsilon", str(epsilon),
                          "--rank", str(rank), "--world-size", str(motion_world), "--batch-points", "50"])
        for rank in range(aligned_world):
            aligned.main(["aligned", "--run", str(run), "--out", str(out), "--epsilon", str(epsilon),
                          "--artery-connectivity", "6", "--rank", str(rank), "--world-size", str(aligned_world),
                          "--batch-points", "70"])
        return aligned.main(["merge", "--out", str(out)])

    def direct(self, run, epsilon):
        """The aligned scores from whole arrays, without moby_aligned_scores or moby_truth_scores."""
        checkpoint = torch.load(run / "model.pt", weights_only=True)
        model = build_model(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        data = checkpoint["config"]["data"]
        scale = data["intensity_scale_value"]
        region = tuple(slice(a, a + n) for a, n in zip(BOX_START, BOX_SHAPE))
        frames = sorted((-36 + 0.05 * phase + 10.0 * entry, phase, entry)
                        for phase in range(PHASES) for entry in range(FRAMES_PER_PHASE))
        window = range(data["first_frame"], data["first_frame"] + data["cycles"] * data["frames_per_cycle"] + 1)
        lower = np.array(GEOMETRY["fov"])[:, 0] + np.array(BOX_START) * 0.15
        axes = [lower[k] + (np.arange(BOX_SHAPE[k]) + 0.5) * 0.15 for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

        def read(folder, suffix, phase, entry):
            with h5py.File(self.root / folder / f"p0_{phase:05d}{suffix}.h5", "r") as f:
                return f["p0"][..., entry]

        def query(function, points, t):
            rows = torch.as_tensor(np.column_stack([points, np.full(len(points), t)]), dtype=torch.float32)
            with torch.no_grad():
                return function(rows).reshape(len(points), -1).numpy().astype(np.float64)

        first = read("p0", "", 0, 0)
        body = first[region] > epsilon * first.max()
        X = grid[body]
        e, u, refs = [], [], []
        for frame in window:
            t, phase, entry = frames[frame]
            with h5py.File(self.root / "disp" / f"disp_{phase:05d}.h5", "r") as f:
                u_frame = f["displacement"][:][region][body].astype(np.float64)
            e.append(query(model.motion, X + u_frame, t) + u_frame)
            u.append(u_frame)
            refs.append((t, read("p0_ref", "_ref", phase, entry)[region][body].astype(np.float64)))
        e, u = np.array(e), np.array(u)
        g_bar, u_bar = e.mean(axis=0), u.mean(axis=0)
        g_c = g_bar.mean(axis=0)
        model_v = np.concatenate([scale * query(model.intensity, X + g_bar, t)[:, 0] for t, _ in refs])
        model_c = np.concatenate([scale * query(model.intensity, X + g_c, t)[:, 0] for t, _ in refs])
        truth = np.concatenate([ref for _, ref in refs])
        norm = np.linalg.norm
        return dict(e_mot_raw=norm(e) / norm(u), e_mot_aligned=norm(e - g_bar) / norm(u),
                    e_mot_aligned_reference_free=norm(e - g_bar) / norm(u - u_bar),
                    e_mot_translation=norm(e - g_c) / norm(u),
                    int_voxel=norm(model_v - truth) / norm(truth - truth.mean()),
                    int_voxel_rrmse=norm(model_v - truth) / norm(truth),
                    int_translation=norm(model_c - truth) / norm(truth - truth.mean()), g_bar=g_bar, g_c=g_c)

    def test_any_process_split_gives_the_direct_aligned_scores(self):
        run = self.tiny_run()
        one = self.steps(run, self.root / "aligned1", 1, 1)
        mixed = self.steps(run, self.root / "aligned2", 2, 3)
        expected = self.direct(run, 0.2)
        for report in (one, mixed):
            m, i = report["motion"], report["intensity"]
            for value, reference in ((m["e_mot_raw"], expected["e_mot_raw"]),
                                     (m["e_mot_aligned"], expected["e_mot_aligned"]),
                                     (m["e_mot_aligned_reference_free"], expected["e_mot_aligned_reference_free"]),
                                     (m["e_mot_translation"], expected["e_mot_translation"]),
                                     (i["per_voxel"]["nrmse"], expected["int_voxel"]),
                                     (i["per_voxel"]["rrmse"], expected["int_voxel_rrmse"]),
                                     (i["translation"]["nrmse"], expected["int_translation"])):
                self.assertLess(abs(value / reference - 1), 1e-5)
            # The split: sum |e|^2 = sum |e - g_bar|^2 + N sum |g_bar|^2, the same in both steps.
            check = m["split_check"]
            self.assertLess(abs(check["sum_parts"] / check["motion_step_sum_e2"] - 1), 1e-6)
            self.assertLess(abs(check["aligned_step_sum_e2"] / check["motion_step_sum_e2"] - 1), 1e-6)
            self.assertAlmostEqual(sum(m["share_of_squared_error"].values()), 1.0, places=6)
            # Aligning can only lower the motion error: g_bar is the least-squares fixed map.
            self.assertLessEqual(m["e_mot_aligned"], m["e_mot_translation"] + 1e-12)
            self.assertLessEqual(m["e_mot_translation"], m["e_mot_raw"] + 1e-12)
        self.assertAlmostEqual(one["motion"]["e_mot_aligned"], mixed["motion"]["e_mot_aligned"], places=12)
        self.assertEqual(one["intensity"]["per_voxel"]["nrmse"], mixed["intensity"]["per_voxel"]["nrmse"])
        # The raw E_mot equals moby_truth_scores' E_mot.
        raw = truth_tests.EndToEndTests.score(self, run, self.root / "raw", 1)
        self.assertLess(abs(one["motion"]["e_mot_raw"] / raw["motion"]["e_mot"] - 1), 1e-9)
        with np.load(self.root / "aligned2" / "alignment.npz") as f:
            self.assertTrue(np.allclose(f["g_bar"], expected["g_bar"], atol=1e-6))
            self.assertTrue(np.allclose(f["g_c"], expected["g_c"], atol=1e-6))
        rows = (self.root / "aligned2" / "per_frame_aligned.csv").read_text().splitlines()
        self.assertEqual(len(rows), 1 + 21)
        for name in ("aligned_scores.json", "tac_curves_aligned.npz", "per_frame_aligned.png", "tac_curves_aligned.png"):
            self.assertTrue((self.root / "aligned2" / name).exists(), name)
        # Points outside B (epsilon 0.2 on random data) have no aligned position and are listed apart.
        curves = mixed["time_activity_curves"]
        self.assertEqual(sorted(p["name"] for p in curves["points"] + curves["points_not_in_body"]),
                         sorted(p["name"] for p in raw["time_activity_curves"]["points"]))
        self.assertGreater(len(curves["points"]), 0)
        with np.load(self.root / "aligned2" / "tac_curves_aligned.npz") as f:
            self.assertEqual(f["voxel"].shape, (21, len(curves["points"])))
            raw_curves = np.load(self.root / "raw" / "tac_curves.npz")
            names = list(raw_curves["names"])
            for k, point in enumerate(curves["points"]):  # the same truth curves as the raw scores
                self.assertTrue(np.array_equal(f["truth"][:, k], raw_curves["truth"][:, names.index(point["name"])]))

        # The aligned step refuses incomplete motion partials, and the merge refuses a changed alignment.
        (self.root / "aligned2" / "partials" / "motion_rank_1_of_2.npz").unlink()
        with self.assertRaises(ValueError):
            aligned.main(["merge", "--out", str(self.root / "aligned2")])
        self.steps(run, self.root / "aligned3", 2, 2)
        aligned.main(["motion", "--run", str(run), "--out", str(self.root / "aligned3"), "--epsilon", "0.2",
                      "--rank", "0", "--world-size", "2", "--device", "cpu", "--batch-points", "11"])
        with h5py.File(self.root / "disp" / "disp_00001.h5", "r+") as f:  # another truth: another alignment
            f["displacement"][...] = f["displacement"][...] * 2
        aligned.main(["motion", "--run", str(run), "--out", str(self.root / "aligned3"), "--epsilon", "0.2",
                      "--rank", "1", "--world-size", "2"])
        with self.assertRaises(ValueError):
            aligned.main(["merge", "--out", str(self.root / "aligned3")])
        self.assertTrue(json.loads((self.root / "aligned1" / "aligned_scores.json").read_text())["scored_frames"] == 21)


if __name__ == "__main__":
    unittest.main()
