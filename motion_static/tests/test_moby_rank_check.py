"""Best-rank check of p_ref (evaluation/moby_rank_check.py): the Gram route gives the errors of a
direct SVD, a matrix of known rank leaves nothing at that rank, and the whole check on the small
fake source equals a direct SVD of p_ref read from the files."""
import json
import unittest

import h5py
import numpy as np
import torch

from motion_static.evaluation import moby_rank_check as check
from motion_static.tests import test_moby_truth as truth_tests  # module access: its tests are not collected here
from motion_static.tests.test_streamed_training import BOX_SHAPE, BOX_START, FRAMES_PER_PHASE, PHASES


def direct_errors(frames_by_voxels, max_rank):
    """Pooled and per-frame best rank-R errors from numpy's SVD of P = A^T (voxels x frames)."""
    P = frames_by_voxels.astype(np.float64).T
    U, s, Vt = np.linalg.svd(P, full_matrices=False)
    rows = []
    for rank in range(1, max_rank + 1):
        approximation = (U[:, :rank] * s[:rank]) @ Vt[:rank]
        error = P - approximation
        rows.append(dict(rrmse=np.linalg.norm(error) / np.linalg.norm(P),
                         nrmse=np.linalg.norm(error) / np.linalg.norm(P - P.mean()),
                         frame_rrmse=np.linalg.norm(error, axis=0) / np.linalg.norm(P, axis=0),
                         frame_nrmse=np.linalg.norm(error, axis=0) / np.linalg.norm(P - P.mean(axis=0), axis=0)))
    return s, rows


class GramRouteTests(unittest.TestCase):
    def errors(self, frames_by_voxels, max_rank):
        gram = check.gram(frames_by_voxels, block=7)  # several blocks
        values, vectors = check.spectrum(gram)
        return check.rank_errors(gram, values, vectors, frames_by_voxels.sum(axis=1, dtype=np.float64),
                                 frames_by_voxels.shape[1], max_rank)

    def test_the_gram_route_equals_a_direct_svd(self):
        rng = np.random.default_rng(4)
        A = (rng.random((12, 40)) + 0.5).astype(np.float32)  # 12 frames, 40 voxels
        errors = self.errors(A, 6)
        singular, rows = direct_errors(A, 6)
        self.assertTrue(np.allclose(errors["sigma"], singular[:6], rtol=1e-9))
        for k, row in enumerate(rows):
            self.assertAlmostEqual(errors["rrmse"][k], row["rrmse"], places=9)
            self.assertAlmostEqual(errors["nrmse"][k], row["nrmse"], places=9)
            self.assertTrue(np.allclose(errors["frame_rrmse"][k], row["frame_rrmse"], atol=1e-7))
            self.assertTrue(np.allclose(errors["frame_nrmse"][k], row["frame_nrmse"], atol=1e-7))

    def test_a_matrix_of_rank_three_leaves_nothing_at_rank_three(self):
        rng = np.random.default_rng(5)
        A = (rng.random((15, 3)) @ rng.random((3, 50))).astype(np.float32)
        errors = self.errors(A, 5)
        self.assertGreater(errors["rrmse"][1], 1e-3)  # rank 2 is not enough
        self.assertLess(errors["rrmse"][2], 1e-6)  # float32 entries: the rest is rounding
        self.assertLess(float(np.nanmax(errors["frame_rrmse"][2])), 1e-5)


class EndToEndTests(truth_tests.TruthFolder):
    tiny_run = truth_tests.EndToEndTests.tiny_run

    def test_the_check_equals_a_direct_svd_of_p_ref(self):
        run = self.tiny_run()
        epsilon, max_rank = 0.2, 5
        report = check.main(["--run", str(run), "--out", str(self.root / "rank"), "--epsilon", str(epsilon),
                             "--artery-connectivity", "6", "--max-rank", str(max_rank), "--phases", "0", "3"])
        data = json.loads((run / "config.json").read_text())["data"]
        region = tuple(slice(a, a + n) for a, n in zip(BOX_START, BOX_SHAPE))
        frames = sorted((-36 + 0.05 * phase + 10.0 * entry, phase, entry)
                        for phase in range(PHASES) for entry in range(FRAMES_PER_PHASE))
        window = list(range(data["first_frame"], data["first_frame"] + data["cycles"] * data["frames_per_cycle"] + 1))

        def read(folder, suffix, phase, entry):
            with h5py.File(self.root / folder / f"p0_{phase:05d}{suffix}.h5", "r") as f:
                return f["p0"][..., entry]

        first = read("p0", "", 0, 0)
        body = (first[region] > epsilon * first.max()).reshape(-1)
        A = np.array([read("p0_ref", "_ref", *frames[j][1:])[region].reshape(-1)[body] for j in window])
        singular, rows = direct_errors(A, max_rank)
        for k, (row, expected) in enumerate(zip(report["p_ref_all_frames"], rows)):
            self.assertLess(abs(row["sigma"] / singular[k] - 1), 1e-6)
            self.assertAlmostEqual(row["rrmse"], expected["rrmse"], places=6)
            self.assertAlmostEqual(row["nrmse"], expected["nrmse"], places=6)
            self.assertAlmostEqual(row["frame_rrmse_max"], float(expected["frame_rrmse"].max()), places=5)
        # One phase of the data p: the frames of phase 3 in the window, at fixed geometry.
        phase_frames = [j for j in window if frames[j][1] == 3]
        D = np.array([read("p0", "", 3, frames[j][2])[region].reshape(-1)[body] for j in phase_frames])
        _, phase_rows = direct_errors(D, min(max_rank, len(phase_frames)))
        self.assertEqual(report["data_one_phase"]["3"]["frames"], len(phase_frames))
        for row, expected in zip(report["data_one_phase"]["3"]["rows"], phase_rows):
            self.assertAlmostEqual(row["rrmse"], expected["rrmse"], places=6)
        # A point curve: its projection on the top time vectors, at the point's row of B.
        with np.load(self.root / "rank" / "rank_check.npz") as f:
            vectors = f["time_vectors"]
        point = report["points"][0]
        row = int(np.flatnonzero(np.flatnonzero(body) == np.ravel_multi_index(point["local"], BOX_SHAPE))[0])
        truth = A[:, row].astype(np.float64)
        model = vectors[:, :2] @ (vectors[:, :2].T @ truth)
        self.assertAlmostEqual(point["by_rank"][1]["rrmse_all_frames"],
                               np.linalg.norm(model - truth) / np.linalg.norm(truth), places=6)
        self.assertTrue((self.root / "rank" / "rank_check.png").exists())


if __name__ == "__main__":
    unittest.main()
