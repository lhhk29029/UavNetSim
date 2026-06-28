import csv
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from graphsim.plot_convergence import build_figure


class ConvergencePlotTests(unittest.TestCase):
    def test_builds_two_panel_figure_without_error_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv = root / "train.csv"
            eval_csv = root / "eval.csv"
            output = root / "figure"

            with train_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "algorithm", "seed", "episode", "avg_step_reward",
                        "epsilon",
                    ],
                )
                writer.writeheader()
                for algorithm in ("dqn", "ddqn", "ddqn_slrf"):
                    for seed in (1, 2):
                        for episode in range(1, 81):
                            writer.writerow({
                                "algorithm": algorithm,
                                "seed": seed,
                                "episode": episode,
                                "avg_step_reward": min(episode / 50.0, 1.0),
                                "epsilon": max(0.05, 0.9 - episode / 70.0),
                            })

            with eval_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["algorithm", "seed", "episode", "eval_pdr"],
                )
                writer.writeheader()
                for algorithm in ("dqn", "ddqn", "ddqn_slrf"):
                    for seed in (1, 2):
                        for episode in (1, 20, 40, 60, 80):
                            writer.writerow({
                                "algorithm": algorithm,
                                "seed": seed,
                                "episode": episode,
                                "eval_pdr": 40.0 + min(episode, 60) / 3.0,
                            })

            figure, _ = build_figure(train_csv, eval_csv, output, smooth_window=10)

            self.assertEqual(len(figure.axes), 2)
            self.assertIn("平均每步奖励", figure.axes[0].get_ylabel())
            self.assertIn("独立评估", figure.axes[1].get_ylabel())
            self.assertTrue(all(not axis.collections for axis in figure.axes))
            for suffix in (".png", ".svg", ".pdf", ".tiff"):
                self.assertGreater(output.with_suffix(suffix).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
