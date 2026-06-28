import csv
import tempfile
import unittest
from pathlib import Path

import torch

from graphsim.ddqn import DDQNAgent, bootstrap_values
from graphsim.drl import PolicyNet
from graphsim.train_ddqn import run_experiment


class BootstrapTargetTests(unittest.TestCase):
    def test_dqn_uses_target_network_maximum(self):
        online = torch.tensor([[9.0, 1.0], [1.0, 8.0]])
        target = torch.tensor([[2.0, 7.0], [6.0, 3.0]])

        result = bootstrap_values(online, target, double_q=False)

        torch.testing.assert_close(result, torch.tensor([7.0, 6.0]))

    def test_ddqn_selects_online_action_and_evaluates_with_target(self):
        online = torch.tensor([[9.0, 1.0], [1.0, 8.0]])
        target = torch.tensor([[2.0, 7.0], [6.0, 3.0]])

        result = bootstrap_values(online, target, double_q=True)

        torch.testing.assert_close(result, torch.tensor([2.0, 3.0]))


class AgentStatisticsTests(unittest.TestCase):
    def test_transition_rewards_are_reported_and_reset(self):
        online = PolicyNet()
        target = PolicyNet()
        agent = DDQNAgent(online, target, training=True)
        agent._push([0.0] * 7, 1.25, None, done=True)
        agent._push([0.0] * 7, -0.25, None, done=True)

        stats = agent.drain_episode_stats()

        self.assertEqual(stats["transition_count"], 2)
        self.assertAlmostEqual(stats["reward_sum"], 1.0)
        self.assertEqual(agent.drain_episode_stats()["transition_count"], 0)


class ExperimentRunnerTests(unittest.TestCase):
    def test_runner_writes_separate_training_and_evaluation_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "convergence"
            result = run_experiment(
                episodes=1,
                train_seeds=[2025],
                eval_seeds=[9001],
                algorithms=["dqn", "ddqn", "ddqn_slrf"],
                eval_every=1,
                updates=0,
                batch=8,
                sim_time=2.0,
                eval_sim_time=3.0,
                output_prefix=prefix,
                save_model=False,
            )

            with result.train_csv.open(encoding="utf-8", newline="") as handle:
                train_rows = list(csv.DictReader(handle))
            with result.eval_csv.open(encoding="utf-8", newline="") as handle:
                eval_rows = list(csv.DictReader(handle))

            self.assertEqual(len(train_rows), 3)
            self.assertEqual(len(eval_rows), 3)
            self.assertIn("avg_step_reward", train_rows[0])
            self.assertIn("epsilon", train_rows[0])
            self.assertIn("eval_pdr", eval_rows[0])
            self.assertEqual(train_rows[0]["epsilon"], "0.9")
            self.assertTrue(all(row["replay_size_before"] == row["replay_size_after"] for row in eval_rows))


if __name__ == "__main__":
    unittest.main()
