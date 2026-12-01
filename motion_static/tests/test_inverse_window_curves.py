"""Window curve RRMSE of a 2D inverse evaluation: definition, whole-series check and a complete run."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from motion_static.evaluation import inverse_window_curves as iw
from motion_static.evaluation.inverse_evaluate import curve_rrmse
from motion_static.evaluation.moby_lesion_curves import TRUTH


def synthetic(rng, times):
    truth = 1 + np.exp(-((times - 50) / 30) ** 2)
    return {kind: {region: {TRUTH: truth, "a": truth + 0.05 * rng.standard_normal(len(times)),
                            "b": truth * (1 + 0.1 * (times > 100))}
                   for region in regions}
            for kind, regions in (("point", ("core", "artery")), ("lesion", ("whole lesion",)))}


class WindowCurveTest(unittest.TestCase):
    def setUp(self):
        self.times = np.linspace(-36, 300, 337)
        self.curves = synthetic(np.random.default_rng(0), self.times)

    def test_window_is_the_curve_rrmse_on_the_window_frames(self):
        scores, frames = iw.window_scores(self.curves, self.times, -36, 150)
        inside = self.times <= 150
        self.assertEqual(frames, inside.sum())
        entry = self.curves["point"]["core"]
        expected = np.linalg.norm(entry["a"][inside] - entry[TRUTH][inside]) / np.linalg.norm(entry[TRUTH][inside])
        self.assertAlmostEqual(scores["point"]["core"]["a"], expected, places=12)
        # "b" differs from the truth only after 100 s, so a window ending before it scores 0.
        early, _ = iw.window_scores(self.curves, self.times, -36, 99)
        self.assertEqual(early["lesion"]["whole lesion"]["b"], 0.0)

    def test_unbounded_window_equals_the_whole_series_score(self):
        scores, frames = iw.window_scores(self.curves, self.times, -np.inf, np.inf)
        self.assertEqual(frames, len(self.times))
        entry = self.curves["lesion"]["whole lesion"]
        self.assertEqual(scores["lesion"]["whole lesion"]["b"], curve_rrmse(entry["b"], entry[TRUTH]))

    def test_empty_window_is_refused(self):
        with self.assertRaises(ValueError):
            iw.window_scores(self.curves, self.times, 400, 500)

    def test_complete_run_writes_figures_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "eval"
            folder.mkdir()
            np.savez(folder / "inverse_eval.npz", times=self.times,
                     **{f"{kind}|{region}|{name}": c for kind, regions in self.curves.items()
                        for region, entry in regions.items() for name, c in entry.items()})
            whole, _ = iw.window_scores(self.curves, self.times, -np.inf, np.inf)
            runs = {name: dict(point_curve_rrmse={r: whole["point"][r][name] for r in whole["point"]},
                               lesion_lac_rrmse={r: whole["lesion"][r][name] for r in whole["lesion"]})
                    for name in ("a", "b")}
            (folder / "inverse_eval.json").write_text(json.dumps(dict(runs=runs, labels=dict(a="A", b="B"))))
            prefix = Path(tmp) / "pair"
            iw.main([str(folder), str(prefix), "--colors", "#2a78d6", "#eb6834"])
            for suffix in ("point_curves.png", "lesion_curves.png", "scores.json"):
                self.assertTrue(Path(f"{prefix}_{suffix}").exists())
            saved = json.loads(Path(f"{prefix}_scores.json").read_text())
            self.assertEqual(saved["window_s"], [-36.0, 150.0])
            self.assertEqual(saved["whole_series_check_max_difference"], 0.0)
            expected, _ = iw.window_scores(self.curves, self.times, -36, 150)
            self.assertEqual(saved["window"], expected)

            # A saved whole-series score that does not match the curves is reported, not drawn over.
            runs["a"]["point_curve_rrmse"]["core"] += 0.01
            (folder / "inverse_eval.json").write_text(json.dumps(dict(runs=runs, labels=dict(a="A", b="B"))))
            with self.assertRaises(RuntimeError):
                iw.main([str(folder), str(prefix)])


if __name__ == "__main__":
    unittest.main()
