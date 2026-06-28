import math
import unittest

import numpy as np

from graphsim.convergence import convergence_metrics, epsilon_at


class EpsilonScheduleTests(unittest.TestCase):
    def test_linear_decay_reaches_floor_at_decay_boundary(self):
        self.assertAlmostEqual(epsilon_at(0, 100), 0.9)
        self.assertAlmostEqual(epsilon_at(35, 100), 0.475)
        self.assertAlmostEqual(epsilon_at(70, 100), 0.05)
        self.assertAlmostEqual(epsilon_at(100, 100), 0.05)


class ConvergenceMetricTests(unittest.TestCase):
    def test_detects_rising_then_stable_curve(self):
        episodes = np.arange(1, 501)
        rising = np.linspace(-2.0, 1.0, 250)
        stable = np.full(250, 1.0)

        metrics = convergence_metrics(
            episodes,
            np.concatenate([rising, stable]),
            stable_tail=100,
            e90_hold=10,
            stable_window=30,
        )

        self.assertTrue(math.isfinite(metrics["e90_episode"]))
        self.assertTrue(math.isfinite(metrics["estable_episode"]))
        self.assertLess(metrics["e90_episode"], metrics["estable_episode"])

    def test_reports_no_stable_episode_for_continuing_trend(self):
        episodes = np.arange(1, 501)
        rewards = np.linspace(-2.0, 2.0, 500)

        metrics = convergence_metrics(
            episodes,
            rewards,
            stable_tail=100,
            e90_hold=10,
            stable_window=30,
        )

        self.assertTrue(math.isnan(metrics["estable_episode"]))


if __name__ == "__main__":
    unittest.main()
