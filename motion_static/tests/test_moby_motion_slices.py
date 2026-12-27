"""Motion arrows of a 3D dce_moby run (evaluation/moby_motion_slices.py) on the small fake source
folder and tiny run of test_moby_truth."""
import json
import unittest

import numpy as np
import torch

from motion_static.evaluation import moby_motion_slices as slices, moby_truth_scores as scores
from motion_static.phantoms import moby_source
from motion_static.phantoms.moby_truth import PhaseDisplacements
from motion_static.run import build_model
from motion_static.tests import test_moby_truth as truth_tests  # module access: its tests are not collected here
from motion_static.tests.test_streamed_training import BOX_SHAPE


class PlaneTests(unittest.TestCase):
    def test_each_plane_fixes_the_third_axis_at_the_center(self):
        shape, center = (4, 5, 6), (1, 3, 2)
        for plane, fixed in (("xy", 2), ("xz", 1), ("yz", 0)):
            index = np.unravel_index(slices.plane_index(plane, center, shape), shape)
            self.assertTrue(np.all(index[fixed] == center[fixed]))
            a, b = (k for k in range(3) if k != fixed)
            self.assertEqual(index[a].shape, (shape[a], shape[b]))
            self.assertTrue(np.array_equal(index[a][:, 0], np.arange(shape[a])))
            self.assertTrue(np.array_equal(index[b][0], np.arange(shape[b])))


class ExtractTests(truth_tests.TruthFolder):
    tiny_run = truth_tests.EndToEndTests.tiny_run

    def test_arrows_are_the_scores_motion_and_the_plot_is_drawn(self):
        run = self.tiny_run()
        out = self.root / "slices"
        frames, center, epsilon = [5, 6], [8, 7, 4], 0.2
        meta = slices.main(["extract", "--run", str(run), "--out", str(out), "--epsilon", str(epsilon),
                            "--frames", *map(str, frames), "--center", *map(str, center)])
        with np.load(out / "motion_slices.npz") as f:
            saved = {key: f[key] for key in f.files}
        self.assertEqual(saved["xz_u"].shape, (2, BOX_SHAPE[0], BOX_SHAPE[2], 3))
        self.assertEqual(saved["yz_J"].shape, (2, BOX_SHAPE[1], BOX_SHAPE[2]))

        # The plane values are u from the disp files, u_hat = -d(X + u, t) and s J(X, t).
        checkpoint = torch.load(run / "model.pt", weights_only=True)
        model = build_model(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        data = checkpoint["config"]["data"]
        p0 = moby_source.SourceFrames(self.root, data["box_start"], data["box_shape"], kind="p0")
        queries = scores.ModelQueries(model, "cpu")
        index = slices.plane_index("xy", center, p0.shape).reshape(-1)
        points = scores.voxel_points((p0.x, p0.y, p0.z), p0.shape, index)
        for k, frame in enumerate(frames):
            t = p0.times[frame]
            u = PhaseDisplacements(self.root, data["box_start"], data["box_shape"]).read(int(p0.phases[frame]))
            u = u.reshape(-1, 3)[index]
            self.assertTrue(np.allclose(saved["xy_u"][k].reshape(-1, 3), u))
            self.assertTrue(np.allclose(saved["xy_u_hat"][k].reshape(-1, 3), -queries.motion(points + u, t), atol=1e-6))
            self.assertTrue(np.allclose(saved["xy_J"][k].reshape(-1),
                                        data["intensity_scale_value"] * queries.intensity(points, t), atol=1e-6))
        p0.close()

        # Over the body, |e|^2 summed is the motion sum of moby_truth_scores for the same frame.
        scores.main(["score", "--run", str(run), "--out", str(self.root / "scores"), "--epsilon", str(epsilon),
                     "--artery-connectivity", "none", "--rank", "0", "--world-size", "1"])
        with np.load(self.root / "scores" / "partials" / "rank_0_of_1.npz") as f:
            motion, scored = f["motion"], list(f["frames"])
        for summary in meta["frames"]:
            row = motion[scored.index(summary["frame"])]
            self.assertAlmostEqual(summary["e"]["rms"] ** 2 * meta["body_voxels"] / row[0], 1, places=5)
            self.assertAlmostEqual(summary["u"]["rms"] ** 2 * meta["body_voxels"] / row[1], 1, places=5)
            # e = u - u_hat, so their means differ by the same vector.
            self.assertTrue(np.allclose(np.subtract(summary["u"]["mean"], summary["u_hat"]["mean"]),
                                        summary["e"]["mean"], atol=1e-6))
        self.assertEqual(json.loads((out / "motion_summary.json").read_text())["center"], center)

        path = slices.main(["plot", "--out", str(out)])
        self.assertTrue(path.exists())
        self.assertTrue(slices.main(["plot", "--out", str(out), "--frames", "6", "--plane", "yz"]).exists())


if __name__ == "__main__":
    unittest.main()
