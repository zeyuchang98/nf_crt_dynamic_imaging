"""Truth readers and scores of the new DCE-MOBY data (phantoms/moby_truth.py,
evaluation/moby_truth_scores.py, evaluation/moby_truth_checks.py) on small fake source folders."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from motion_static.evaluation import moby_file_scan, moby_truth_checks, moby_truth_scores as scores
from motion_static.evaluation.moby_truth_checks import warp_ratios
from motion_static.phantoms import moby_source
from motion_static.phantoms.moby_slice import find_phases
from motion_static.phantoms.moby_truth import (FULL, PhaseDisplacements, indicator_files, reference_indicators,
                                               reference_points)
from motion_static.run import build_model, main
from motion_static.tests.test_streamed_training import (BOX_SHAPE, BOX_START, CHUNKS, FRAMES_PER_PHASE, GEOMETRY,
                                                        PHASES, SHAPE, source_config, write_source)


def write_truth(root):
    """Add the new data's truth files to a write_source folder: p0_ref, disp and reference indicators."""
    rng = np.random.default_rng(1)
    for folder in ("p0_ref", "disp"):
        (root / folder).mkdir()
    indicators = designed_indicators(SHAPE)
    for phase in range(PHASES):
        p0_ref = rng.random((*SHAPE, FRAMES_PER_PHASE), dtype=np.float32) * 0.3
        with h5py.File(root / "p0_ref" / f"p0_{phase:05d}_ref.h5", "w") as f:
            f.create_dataset("p0", data=p0_ref, chunks=CHUNKS, compression="lzf")
            f["time"] = -36 + 0.05 * phase + 10.0 * np.arange(FRAMES_PER_PHASE)
            f["p0"].attrs.update(dict(GEOMETRY, resp_phase=phase, wavelength=800))
        u = np.zeros((*SHAPE, 3), dtype=np.float32)
        if phase:
            u = (rng.random((*SHAPE, 3), dtype=np.float32) - 0.5) * 0.2  # up to 0.1 mm, below one voxel
        with h5py.File(root / "disp" / f"disp_{phase:05d}.h5", "w") as f:
            f.create_dataset("displacement", data=u, chunks=(10, 10, 6, 1), compression="lzf")
            f["displacement"].attrs.update(dict(GEOMETRY, phase=phase, units="mm", dt=0.05))
        with h5py.File(root / "indicator" / f"indicator_{phase:05d}_ref.h5", "w") as f:
            for tissue, values in indicators.items():
                f[tissue] = values
                f[tissue].attrs.update(dict(GEOMETRY, phase=phase, dt=0.05))


def designed_indicators(shape):
    """Tumor core: a ball; tumor: the shell around it; artery: two straight rods (x and y)."""
    grid = np.indices(shape)
    center = np.array([10, 10, 6])[:, None, None, None]
    radius = np.sqrt(np.sum((grid - center) ** 2, axis=0))
    core = (radius <= 2).astype(np.float32)
    tumor = ((radius > 2) & (radius <= 4.5)).astype(np.float32)
    artery = np.zeros(shape, dtype=np.float32)
    artery[2:18, 2:5, 1:4] = 1  # rod along x
    artery[15:18, 7:18, 7:10] = 1  # rod along y, apart from the first
    liver = np.zeros(shape, dtype=np.float32)
    return dict(artery=artery, liver=liver, tumor=tumor, tumor_core=core)


def corrupt_chunk(path, coordinate):
    """Make the p0 chunk holding `coordinate` undecodable.

    Random floats do not compress, so HDF5 stores those chunks without lzf (an optional filter);
    the file first gets compressible values (a few levels). Then the chunk starts with the LZF
    control byte 0x3F, a back reference 8,192 bytes before the output, which the decoder rejects
    ("filter returned failure during read")."""
    with h5py.File(path, "r+") as f:
        attributes = dict(f["p0"].attrs)
        values = (np.round(f["p0"][:] * 4) / 4).astype(np.float32)
        del f["p0"]
        f.create_dataset("p0", data=values, chunks=CHUNKS, compression="lzf").attrs.update(attributes)
    with h5py.File(path, "r") as f:
        info = f["p0"].id.get_chunk_info_by_coord(coordinate)
    assert info.filter_mask == 0  # stored compressed
    with path.open("r+b") as f:
        f.seek(info.byte_offset)
        f.write(bytes([0x3F, 0xFF]))


def break_header(path):
    """A file that does not open, like p0_00038.h5: a valid signature, nothing else."""
    path.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(4096))


def damage_values(path, factor=1e6):
    """A file that reads but holds wrong values, like the silent damage of phases 35-37."""
    with h5py.File(path, "r+") as f:
        f["p0"][...] = f["p0"][...] * np.float32(factor)


class TruthFolder(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        write_source(self.root)
        write_truth(self.root)

    def tearDown(self):
        self.folder.cleanup()


class ReaderTests(TruthFolder):
    def test_current_and_reference_indicator_files_are_kept_apart(self):
        current, reference = indicator_files(self.root, False), indicator_files(self.root, True)
        self.assertEqual(sorted(current), list(range(PHASES)))
        self.assertEqual([path.name for path in current.values()], [f"indicator_{p:05d}.h5" for p in range(PHASES)])
        self.assertEqual([path.name for path in reference.values()],
                         [f"indicator_{p:05d}_ref.h5" for p in range(PHASES)])
        # The old layout (no _ref files) is found as before.
        p0 = find_phases(self.root / "p0", "p0", "p0", "resp_phase", None)
        self.assertEqual([path.name for path in p0.values()], [f"p0_{p:05d}.h5" for p in range(PHASES)])
        self.assertTrue(np.array_equal(reference_indicators(self.root)["tumor_core"],
                                       designed_indicators(SHAPE)["tumor_core"]))

    def test_reference_frames_follow_the_frames_of_p0(self):
        with moby_source.SourceFrames(self.root, BOX_START, BOX_SHAPE) as p0, \
                moby_source.SourceFrames(self.root, BOX_START, BOX_SHAPE, kind="p0_ref") as ref:
            self.assertTrue(np.array_equal(p0.times, ref.times))
            self.assertTrue(np.array_equal(p0.phases, ref.phases))
            frame = 9
            phase, entry = int(ref.phases[frame]), int(ref.index_in_file[frame])
            with h5py.File(self.root / "p0_ref" / f"p0_{phase:05d}_ref.h5", "r") as f:
                expected = f["p0"][..., entry][tuple(slice(a, a + n) for a, n in zip(BOX_START, BOX_SHAPE))]
            self.assertTrue(np.array_equal(ref.read_raw(frame), expected))
        with self.assertRaises(ValueError):
            moby_source.SourceFrames(self.root, kind="p1")

    def test_excluded_phases_keep_the_frame_indices_and_are_never_read(self):
        with moby_source.SourceFrames(self.root, BOX_START, BOX_SHAPE) as intact:
            expected = intact.read_raw(4)
        break_header(self.root / "p0" / "p0_00002.h5")
        with self.assertRaises(OSError):
            moby_source.SourceFrames(self.root)
        with moby_source.SourceFrames(self.root, BOX_START, BOX_SHAPE, excluded_phases=[2]) as p0, \
                moby_source.SourceFrames(self.root, kind="p0_ref", excluded_phases=[2]) as ref:
            # Phase 2's times come from p0_ref (its p0 file does not open), so the series is whole.
            self.assertEqual(p0.time_files[2].name, "p0_00002_ref.h5")
            self.assertEqual(ref.time_files[2].name, "p0_00002_ref.h5")  # its own file opens
            self.assertTrue(np.array_equal(p0.times, ref.times))
            self.assertTrue(np.array_equal(p0.phases, np.arange(PHASES * FRAMES_PER_PHASE) % PHASES))
            self.assertEqual([path.name for path in p0.paths], ["p0_00000.h5", "p0_00001.h5", "p0_00003.h5"])
            self.assertTrue(np.array_equal(p0.read_raw(4), expected))
            with self.assertRaises(ValueError):
                p0.read_raw(6)  # phase 2
            data = dict(first_frame=0, cycles=5, frames_per_cycle=4, excluded_phases=[2])
            self.assertEqual(moby_source.observed_frames(data, p0).tolist(),
                             [k for k in range(21) if k % PHASES != 2])
        break_header(self.root / "p0_ref" / "p0_00002_ref.h5")
        with self.assertRaises(FileNotFoundError):  # no file gives phase 2's times
            moby_source.SourceFrames(self.root, excluded_phases=[2])

    def test_displacements_are_cropped_and_reordered_to_x_y_z(self):
        with h5py.File(self.root / "disp" / "disp_00002.h5", "r") as f:
            raw = f["displacement"][:]
        region = tuple(slice(a, a + n) for a, n in zip(BOX_START, BOX_SHAPE))
        self.assertTrue(np.array_equal(PhaseDisplacements(self.root, BOX_START, BOX_SHAPE).read(2), raw[region]))
        swapped = PhaseDisplacements(self.root, components=(1, 0, 2)).read(2)
        self.assertTrue(np.array_equal(swapped, raw[..., [1, 0, 2]]))
        self.assertTrue(np.all(PhaseDisplacements(self.root).read(0) == 0))
        with self.assertRaises(ValueError):
            PhaseDisplacements(self.root, components=(0, 0, 2))


class NrmseTests(unittest.TestCase):
    def test_pooled_sums_of_any_split_give_the_direct_nrmse(self):
        rng = np.random.default_rng(3)
        truth, prediction = rng.random(1000) + 5, rng.random(1000) + 5
        direct = np.linalg.norm(prediction - truth) / np.linalg.norm(truth - truth.mean())
        cuts = np.sort(rng.choice(np.arange(1, 1000), 7, replace=False))
        rows = [scores.frame_stats(p, t) for p, t in zip(np.split(prediction, cuts), np.split(truth, cuts))]
        rows.append(scores.frame_stats(np.array([]), np.array([])))  # an empty frame adds nothing
        self.assertAlmostEqual(scores.nrmse_of(scores.combine_stats(rows)), direct, places=12)
        self.assertAlmostEqual(scores.nrmse(prediction, truth), direct, places=12)
        self.assertTrue(np.isnan(scores.nrmse(np.ones(3), np.ones(3))))
        # RRMSE divides by |truth| itself, from the same pooled sums.
        relative = np.linalg.norm(prediction - truth) / np.linalg.norm(truth)
        self.assertAlmostEqual(scores.rrmse_of(scores.combine_stats(rows)), relative, places=12)
        self.assertAlmostEqual(scores.rrmse(prediction, truth), relative, places=12)
        self.assertAlmostEqual(scores.rrmse(np.ones(3), np.ones(3)), 0.0, places=15)
        self.assertTrue(np.isnan(scores.rrmse(np.ones(3), np.zeros(3))))


class PointTests(unittest.TestCase):
    def test_points_are_the_deepest_voxels_and_artery_pieces_follow_connectivity(self):
        indicators = designed_indicators(SHAPE)
        points, box = reference_points(indicators, 0.15, 6)
        named = {point["name"]: point for point in points}
        self.assertEqual(named["tumor_core"]["voxel"], [10, 10, 6])  # the ball's center, the only deepest voxel
        self.assertEqual(named["tumor_core"]["ties"], 1)
        # Nearest voxel outside the radius-2 ball: offset (2, 1, 0), at sqrt(5) voxels.
        self.assertAlmostEqual(named["tumor_core"]["depth_mm"], np.sqrt(5) * 0.15)
        # Deepest shell voxels lie on a sphere: ties go to the first in C order.
        shell = indicators["tumor"] >= FULL
        self.assertGreater(named["tumor"]["ties"], 1)
        self.assertTrue(shell[tuple(named["tumor"]["voxel"])])
        self.assertEqual(box["pieces"], 2)
        rods = [named["artery_1"]["voxel"], named["artery_2"]["voxel"]]
        self.assertEqual(rods[0][1:], [3, 2])  # middle of the 3 x 3 cross-section of the x rod
        self.assertEqual(rods[1][0], 16)
        self.assertEqual(rods[1][2], 8)
        # Two cubes that touch only at an edge: two pieces with faces, one with 26 neighbors.
        touching = dict(indicators, artery=np.zeros(SHAPE, dtype=np.float32))
        touching["artery"][2:5, 2:5, 2:5] = 1
        touching["artery"][5:8, 5:8, 2:5] = 1
        self.assertEqual(reference_points(touching, 0.15, 6)[1]["pieces"], 2)
        self.assertEqual(reference_points(touching, 0.15, 26)[1]["pieces"], 1)
        with self.assertRaises(ValueError):
            reference_points(indicators, 0.15, 18)
        # No artery points: the tumor points alone, the same as with them.
        without, box = reference_points(indicators, 0.15, None)
        self.assertIsNone(box)
        self.assertEqual(without, points[:2])


class FixedQueries:
    """Queries with a constant backward displacement `motion` and a zero image and intensity."""

    def __init__(self, motion):
        self.value = np.asarray(motion, dtype=np.float32)

    def image(self, points, t):
        return np.zeros(len(points), dtype=np.float32)

    intensity = image

    def motion(self, points, t):
        return np.broadcast_to(self.value, (len(points), 3)).copy()


class MotionScoreTests(unittest.TestCase):
    def test_motion_error_vanishes_for_the_exact_inverse_and_equals_u_for_no_motion(self):
        shape = (6, 5, 4)
        axes = tuple(0.15 * (np.arange(n) + 0.5) for n in shape)
        bounds = np.array([[0, 0.15 * n] for n in shape])
        shift = np.array([0.05, -0.02, 0.03], dtype=np.float32)
        u = np.broadcast_to(shift, (*shape, 3)).copy()
        values = np.random.default_rng(0).random(shape).astype(np.float32) + 0.1
        body = np.arange(int(np.prod(shape)))
        arguments = dict(scale=1.0, epsilon=0.0, frames=np.array([3, 7]), times=np.arange(10.0),
                         read_p0=lambda frame: values, read_ref=lambda frame: values,
                         frame_maximum=lambda frame, p: float(p.max()), u=u, axes=axes, bounds=bounds,
                         body=body, points=np.array([0, 5]))
        exact, outside = scores.score_phase(FixedQueries(-shift), **arguments)
        u2 = len(body) * float(np.sum(shift.astype(np.float64) ** 2))
        self.assertTrue(np.allclose(exact["motion"], [[0, u2], [0, u2]], atol=1e-12))
        none, _ = scores.score_phase(FixedQueries([0, 0, 0]), **arguments)
        self.assertTrue(np.allclose(none["motion"], [[u2, u2], [u2, u2]]))
        # Shifts below half a voxel keep every displaced center inside; -0.2 mm on every axis
        # moves the first voxel layer of each axis (centers at 0.075 mm) past the low faces.
        self.assertEqual(outside, 0)
        _, outside = scores.score_phase(FixedQueries(-shift), **dict(arguments, u=np.full((*shape, 3), -0.2)))
        first_layer = np.zeros(shape, dtype=bool)
        first_layer[0], first_layer[:, 0], first_layer[:, :, 0] = True, True, True
        self.assertEqual(outside, int(first_layer.sum()))
        # A zero image against the data: E_fit = ||p|| / ||p - mean p|| per frame.
        self.assertAlmostEqual(scores.nrmse_of(exact["fit"][0]),
                               np.linalg.norm(values) / np.linalg.norm(values - values.mean()), places=6)


class EndToEndTests(TruthFolder):
    def tiny_run(self, **data):
        config = source_config(self.root, steps=3)
        config["data"].update(data)
        path = self.root / "config.json"
        path.write_text(json.dumps(config))
        out = self.root / "results" / "tiny"
        main(["--config", str(path), "--out", str(out)])
        # A trained 3-step motion branch is almost zero: give its hash tables and MLP random
        # values, so the motion score sees a real displacement field.
        checkpoint = torch.load(out / "model.pt", weights_only=True)
        torch.manual_seed(5)
        for name, value in checkpoint["state_dict"].items():
            if name.startswith("motion.field.") and value.is_floating_point():
                checkpoint["state_dict"][name] = torch.randn_like(value) * 0.3
        torch.save(checkpoint, out / "model.pt")
        return out

    def score(self, run, out, world, epsilon=0.2, connectivity="6"):
        for rank in range(world):
            scores.main(["score", "--run", str(run), "--out", str(out), "--epsilon", str(epsilon),
                         "--artery-connectivity", connectivity, "--rank", str(rank), "--world-size", str(world),
                         "--batch-points", "50"])
        return scores.main(["merge", "--out", str(out)])

    def direct(self, run, epsilon, excluded=()):
        """The scores computed without moby_truth_scores: whole arrays, the model on its own grid."""
        checkpoint = torch.load(run / "model.pt", weights_only=True)
        model = build_model(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        data = checkpoint["config"]["data"]
        scale = data["intensity_scale_value"]
        region = tuple(slice(a, a + n) for a, n in zip(BOX_START, BOX_SHAPE))
        frames = []  # (time, phase, entry) of every source frame, sorted by time
        for phase in range(PHASES):
            for entry in range(FRAMES_PER_PHASE):
                frames.append((-36 + 0.05 * phase + 10.0 * entry, phase, entry))
        frames.sort()
        window = np.arange(data["first_frame"], data["first_frame"] + data["cycles"] * data["frames_per_cycle"] + 1)
        spacing = 0.15
        lower = np.array(GEOMETRY["fov"])[:, 0] + np.array(BOX_START) * spacing
        axes = [lower[k] + (np.arange(BOX_SHAPE[k]) + 0.5) * spacing for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)  # (x, y, z, 3)

        def read(folder, suffix, phase, entry, whole=False):
            with h5py.File(self.root / folder / f"p0_{phase:05d}{suffix}.h5", "r") as f:
                volume = f["p0"][..., entry]
            return volume if whole else volume[region]

        def query(function, points, t):
            rows = torch.as_tensor(np.column_stack([points, np.full(len(points), t)]), dtype=torch.float32)
            with torch.no_grad():
                return function(rows).reshape(len(points), -1).numpy().astype(np.float64)

        first = read("p0", "", 0, 0, whole=True)
        body = first[region] > epsilon * first.max()
        fit_p, fit_t, int_p, int_t, e2, u2 = [], [], [], [], 0.0, 0.0
        for frame in window:
            t, phase, entry = frames[frame]
            if phase in excluded:
                continue
            whole = read("p0", "", phase, entry, whole=True)
            p = whole[region]
            inside = p > epsilon * whole.max()
            fit_p.append(scale * query(model, grid[inside], t)[:, 0])
            fit_t.append(p[inside])
            int_p.append(scale * query(model.intensity, grid[body], t)[:, 0])
            int_t.append(read("p0_ref", "_ref", phase, entry)[body])
            with h5py.File(self.root / "disp" / f"disp_{phase:05d}.h5", "r") as f:
                u = f["displacement"][:][region][body].astype(np.float64)
            e = query(model.motion, grid[body] + u, t) + u
            e2 += float(np.sum(e ** 2))
            u2 += float(np.sum(u ** 2))
        nrmse = lambda p, t: np.linalg.norm(np.concatenate(p) - np.concatenate(t)) / np.linalg.norm(
            np.concatenate(t) - np.concatenate(t).mean())
        rrmse = lambda p, t: np.linalg.norm(np.concatenate(p) - np.concatenate(t)) / np.linalg.norm(np.concatenate(t))
        return dict(fit=nrmse(fit_p, fit_t), intensity=nrmse(int_p, int_t), motion=np.sqrt(e2 / u2),
                    fit_rrmse=rrmse(fit_p, fit_t), intensity_rrmse=rrmse(int_p, int_t))

    def test_scores_of_two_processes_equal_one_process_and_a_direct_computation(self):
        run = self.tiny_run()
        one = self.score(run, self.root / "scores1", 1)
        two = self.score(run, self.root / "scores2", 2)
        expected = self.direct(run, 0.2)
        # The float32 model, evaluated in other batches: agreement to float32 rounding.
        for report in (one, two):
            for value, reference in ((report["fit"]["nrmse"], expected["fit"]),
                                     (report["intensity"]["e_int"], expected["intensity"]),
                                     (report["motion"]["e_mot"], expected["motion"]),
                                     (report["fit"]["rrmse"], expected["fit_rrmse"]),
                                     (report["intensity"]["rrmse"], expected["intensity_rrmse"])):
                self.assertLess(abs(value / reference - 1), 1e-6)
        self.assertGreater(abs(one["motion"]["e_mot"] - 1), 1e-3)  # the motion branch is not zero
        # Positive truth: RRMSE is below nRMSE (|b| > |b - mean b|).
        self.assertLess(one["intensity"]["rrmse"], one["intensity"]["e_int"])
        for point in one["time_activity_curves"]["points"]:
            self.assertLess(point["rrmse_all_frames"], point["nrmse_all_frames"])
        for section, key in (("fit", "nrmse"), ("intensity", "e_int"), ("motion", "e_mot")):
            self.assertAlmostEqual(one[section][key], two[section][key], places=12)
        self.assertEqual(one["time_activity_curves"]["points"], two["time_activity_curves"]["points"])
        # Phase 0 has no per-frame motion score; every other frame has one.
        rows = (self.root / "scores2" / "per_frame_scores.csv").read_text().splitlines()[1:]
        phase_zero = [row.split(",")[-1] for row in rows if row.split(",")[2] == "0"]
        self.assertTrue(all(value == "nan" for value in phase_zero))
        self.assertEqual(len(rows), 21)
        for name in ("truth_scores.json", "tac_curves.npz", "per_frame_scores.png", "tac_curves.png"):
            self.assertTrue((self.root / "scores2" / name).exists(), name)
        # The curves are s J and p_ref at the kept points.
        with np.load(self.root / "scores2" / "tac_curves.npz") as f:
            self.assertEqual(f["model"].shape, (21, len(two["time_activity_curves"]["points"])))

        # Missing or inconsistent partials are refused.
        (self.root / "scores2" / "partials" / "rank_1_of_2.npz").unlink()
        with self.assertRaises(ValueError):
            scores.main(["merge", "--out", str(self.root / "scores2")])
        self.score(run, self.root / "scores3", 2, epsilon=0.2)
        scores.main(["score", "--run", str(run), "--out", str(self.root / "scores3"), "--epsilon", "0.3",
                     "--artery-connectivity", "6", "--rank", "1", "--world-size", "2"])
        with self.assertRaises(ValueError):
            scores.main(["merge", "--out", str(self.root / "scores3")])


class ExcludedPhaseTests(EndToEndTests):
    """Phases 1 (reads, wrong values) and 2 (does not open) left out, as 35-37 and 38 of the new data."""

    test_scores_of_two_processes_equal_one_process_and_a_direct_computation = None

    def test_training_and_scores_leave_out_the_excluded_phases(self):
        damage_values(self.root / "p0" / "p0_00001.h5")
        damage_values(self.root / "p0_ref" / "p0_00001_ref.h5")
        break_header(self.root / "p0" / "p0_00002.h5")
        corrupt_chunk(self.root / "p0_ref" / "p0_00002_ref.h5", (10, 10, 6, 1))
        run = self.tiny_run(excluded_phases=[2, 1])
        config = json.loads((run / "config.json").read_text())
        # Window frames 0-20 hold phase k % 4; phases 1 and 2 have 5 of them each.
        self.assertEqual(config["data"]["excluded_phases"], [1, 2])
        self.assertEqual(config["data"]["excluded_window_frames"], 10)
        self.assertEqual(config["frames"], 11)
        self.assertEqual(config["coordinate_bounds"][-1], [-36.0, -36.0 + 50.0])  # the whole window's
        # The scale is the maximum over the box in every frame of the kept phases only.
        region = tuple(slice(a, a + n) for a, n in zip(BOX_START, BOX_SHAPE))
        maximum = 0.0
        for phase in (0, 3):
            with h5py.File(self.root / "p0" / f"p0_{phase:05d}.h5", "r") as f:
                maximum = max(maximum, float(f["p0"][region].max()))
        self.assertEqual(config["data"]["intensity_scale_value"], maximum)

        one = self.score(run, self.root / "scores1", 1)
        two = self.score(run, self.root / "scores2", 2)
        expected = self.direct(run, 0.2, excluded=(1, 2))
        for report in (one, two):
            self.assertEqual(report["excluded_phases"], [1, 2])
            self.assertEqual(report["scored_frames"], 11)
            for value, reference in ((report["fit"]["nrmse"], expected["fit"]),
                                     (report["intensity"]["e_int"], expected["intensity"]),
                                     (report["motion"]["e_mot"], expected["motion"])):
                self.assertLess(abs(value / reference - 1), 1e-6)
        rows = (self.root / "scores2" / "per_frame_scores.csv").read_text().splitlines()[1:]
        self.assertEqual([int(row.split(",")[0]) for row in rows], [k for k in range(21) if k % 4 in (0, 3)])

        # Without artery points: the tumor core and tumor curves only, the same values.
        tumors = self.score(run, self.root / "scores3", 2, connectivity="none")
        self.assertEqual([point["name"] for point in tumors["time_activity_curves"]["points"]], ["tumor_core", "tumor"])
        self.assertIsNone(tumors["time_activity_curves"]["artery_box"])
        self.assertEqual(tumors["time_activity_curves"]["points"], two["time_activity_curves"]["points"][:2])
        self.assertEqual(tumors["intensity"]["e_int"], two["intensity"]["e_int"])

        # An extracted file cannot leave phases out.
        from motion_static.phantoms import moby
        with self.assertRaises(ValueError):
            moby.resolve_settings(dict(file="unused.h5", excluded_phases=[1]))


class DataCheckTests(TruthFolder):
    def test_checks_run_through_and_leave_out_an_unreadable_p0_file(self):
        broken = self.root / "p0" / "p0_00002.h5"
        broken.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(4096))  # a valid signature, nothing else
        corrupt_chunk(self.root / "p0_ref" / "p0_00001_ref.h5", (10, 10, 6, 1))  # frame 5, at the core point
        old = self.root / "old" / "indicator"
        old.mkdir(parents=True)
        with h5py.File(old / "indicator_00000.h5", "w") as f:  # the old data: x and y swapped
            for tissue, values in designed_indicators(SHAPE).items():
                f[tissue] = values.transpose(1, 0, 2)
        out = self.root / "checks"
        moby_truth_checks.main(["--data-root", str(self.root), "--out", str(out), "--background-frames", "0", "4",
                                "--old-data-root", str(self.root / "old")])
        report = json.loads((out / "checks.json").read_text())
        self.assertEqual(report["step_errors"], {})
        self.assertEqual(report["orientation"]["tissues"]["tumor"]["dice_x_and_y_swapped"], 1.0)
        self.assertLess(report["orientation"]["tissues"]["artery"]["dice_as_stored"], 0.5)
        self.assertEqual([(e["file"], e["frame"]) for e in report["point_curves_unreadable_entries"]],
                         [("p0_00001_ref.h5", 5)])
        self.assertIn("old_with_x_and_y_swapped", report["lesion_margins"]["boxes"])
        scales = [row["scale"] for row in report["equation_1_diagnostics"]["rows"]]
        self.assertEqual(scales[:8], moby_truth_checks.WARP_SCALES)
        self.assertEqual([item["file"] for item in report["files"]["p0"]["failed"]], ["p0_00002.h5"])
        self.assertEqual(report["inventory"]["p0_phases_unreadable"], [2])
        self.assertEqual(report["inventory"]["p0_phases_differing_from_p0_ref"], [])
        self.assertEqual(report["inventory"]["frames"], PHASES * FRAMES_PER_PHASE)
        self.assertEqual(report["indicators"]["reference_phases_differing_count"]["tumor"], 0)
        self.assertEqual(report["phase_0"]["u0_largest_mm"], 0.0)
        self.assertNotIn(2, report["equation_1"]["phases"])
        self.assertEqual(len(report["equation_1"]["checks"][0]["best"]), 6)
        self.assertEqual([frame["frame"] for frame in report["background"]], [0, 4])
        self.assertEqual(report["reference_points"]["6"]["artery_box"]["pieces"], 2)
        with np.load(out / "truth_curves.npz") as f:
            self.assertEqual(f["curves"].shape[0], PHASES * FRAMES_PER_PHASE)
            self.assertTrue(np.all(np.isnan(f["curves"][5])))  # the unreadable entry
            self.assertEqual(int(np.isnan(f["curves"]).sum()), f["curves"].shape[1])
            # The curves are p_ref at the points: frame 9 is entry 2 of phase 1.
            voxel = f["voxels"][0]
            with h5py.File(self.root / "p0_ref" / "p0_00001_ref.h5", "r") as g:
                self.assertEqual(f["curves"][9, 0], g["p0"][voxel[0], voxel[1], voxel[2], 2])


class FileScanTests(TruthFolder):
    def test_scan_finds_a_broken_header_and_a_chunk_that_does_not_decode(self):
        (self.root / "p0" / "p0_00002.h5").write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(4096))
        # The chunk holding voxels x 10-19, y 0-9, z 6-11 of entry 3.
        corrupt_chunk(self.root / "p0_ref" / "p0_00001_ref.h5", (10, 0, 6, 3))
        out = self.root / "scan"
        moby_file_scan.main(["--data-root", str(self.root), "--out", str(out), "--workers", "2"])
        report = json.loads((out / "scan.json").read_text())
        summary = report["summary"]
        self.assertEqual(summary["p0"]["header_errors"], ["p0_00002.h5"])
        self.assertEqual(summary["p0_ref"]["files_with_failed_reads"], ["p0_00001_ref.h5"])
        self.assertEqual(summary["p0_ref"]["failed_entries"], 1)
        self.assertEqual(summary["p0_ref"]["bad_chunks"], 1)
        failure = next(p for p in report["problems"] if p["file"] == "p0_00001_ref.h5")["failures"][0]
        self.assertEqual(failure["entry"], 3)
        self.assertEqual(failure["chunks"][0]["start"], [10, 0, 6, 3])
        self.assertEqual(summary["disp"]["files_with_failed_reads"], [])
        self.assertEqual(summary["indicator"]["files"], 2 * PHASES)
        with np.load(out / "frame_stats.npz") as f:
            self.assertEqual(len(f["p0_ref_maximum"]), PHASES * FRAMES_PER_PHASE)
            self.assertEqual(int(np.isnan(f["p0_ref_maximum"]).sum()), 1)  # the entry with the bad chunk
            self.assertEqual(len(f["p0_maximum"]), (PHASES - 1) * FRAMES_PER_PHASE)  # p0_00002 left out


class WarpCheckTests(unittest.TestCase):
    def test_the_component_order_and_sign_of_a_known_shift_fit_best(self):
        rng = np.random.default_rng(2)
        shape = (16, 14, 12)
        p_ref = np.zeros(shape)
        p_ref[3:13, 3:11, 3:9] = rng.random((10, 8, 6)) + 1
        # The reference point X moves to X + (2, 0, -1) voxels: p(X + u) = p_ref(X).
        p = np.roll(p_ref, shift=(2, 0, -1), axis=(0, 1, 2))
        spacing = 0.15
        u_model = np.broadcast_to(np.array([2, 0, -1]) * spacing, (*shape, 3))
        u_file = u_model[..., [1, 0, 2]]  # stored as (uy, ux, uz)
        _, results = warp_ratios(p, p_ref, u_file, spacing, stride=1)
        self.assertEqual(results[0]["order"], [1, 0, 2])
        self.assertEqual(results[0]["signs"][0], 1)
        self.assertEqual(results[0]["signs"][2], 1)
        self.assertLess(results[0]["ratio"], 1e-12)


if __name__ == "__main__":
    unittest.main()
