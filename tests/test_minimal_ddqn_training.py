import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_minimal_ddqn_training import MinimalRoutingEnv, exploration_rate, transform_state_for_algorithm, train_many


class MinimalDdqnTrainingTests(unittest.TestCase):
    def test_valid_action_mask_matches_candidate_padding(self):
        env = MinimalRoutingEnv(seed=2025, top_k=6)
        env.reset()
        env.candidates = [1, 2, -1, -1, -1, -1]

        self.assertEqual(env.valid_action_mask(), [True, True, False, False, False, False])

    def test_train_many_adds_seed_column_for_each_episode(self):
        rows = train_many(episodes=2, seeds=[2025, 2026], algorithms=["ddqn_slrf"], save_model=False)

        self.assertEqual(len(rows), 4)
        self.assertEqual(sorted({row["seed"] for row in rows}), [2025, 2026])
        self.assertEqual([row["episode"] for row in rows[:2]], [1, 2])
        self.assertIn("avg_step_reward", rows[0])
        self.assertEqual({row["algorithm"] for row in rows}, {"ddqn_slrf"})

    def test_train_many_supports_multiple_algorithm_curves(self):
        rows = train_many(
            episodes=1,
            seeds=[2025],
            algorithms=["ddqn_slrf", "dqn"],
            save_model=False,
        )

        self.assertEqual({row["algorithm"] for row in rows}, {"ddqn_slrf", "dqn"})

    def test_fixed_training_env_uses_fixed_route_set_and_dynamic_los(self):
        env = MinimalRoutingEnv(seed=2025, fixed_training=True)
        env.reset()
        first_pair = (env.current, env.destination)
        first_los = env._dynamic_los(env.destination)

        env.reset()
        second_pair = (env.current, env.destination)
        second_los = env._dynamic_los(env.destination)

        self.assertIn(first_pair, env.fixed_route_pairs)
        self.assertIn(second_pair, env.fixed_route_pairs)
        self.assertEqual(first_los, 1.0)
        self.assertEqual(second_los, 1.0)

    def test_fixed_training_queue_randomness_is_weak(self):
        env = MinimalRoutingEnv(seed=2025, fixed_training=True)
        env.reset()

        self.assertLessEqual(max(env.queue_load), 0.45)

    def test_exploration_rate_decays_to_low_final_value(self):
        self.assertAlmostEqual(exploration_rate(0, 6000), 0.95)
        self.assertAlmostEqual(exploration_rate(4800, 6000), 0.01)
        self.assertAlmostEqual(exploration_rate(5999, 6000), 0.01)

    def test_no_slrf_algorithm_masks_link_state_features(self):
        env = MinimalRoutingEnv(seed=2025, fixed_training=True)
        state = env.reset()
        slrf_state = transform_state_for_algorithm(state, "ddqn_slrf", top_k=env.top_k)
        no_slrf_state = transform_state_for_algorithm(state, "ddqn", top_k=env.top_k)

        self.assertEqual(slrf_state[4], state[4])
        self.assertEqual(slrf_state[5], state[5])
        self.assertEqual(no_slrf_state[4], 0.0)
        self.assertEqual(no_slrf_state[5], 0.6)

    def test_slrf_safety_mask_filters_high_queue_candidate(self):
        env = MinimalRoutingEnv(seed=2025, fixed_training=True)
        env.reset()
        env.candidates = [1, 2, -1, -1, -1, -1]
        env.destination = 3
        env.queue_load[1] = 0.43
        env.queue_load[2] = 0.01

        mask = env.slrf_action_mask()

        self.assertEqual(mask[:3], [False, True, False])

    def test_fixed_training_adds_hotspot_queue_bias(self):
        env = MinimalRoutingEnv(seed=2025, fixed_training=True)
        env.reset()

        hotspot_loads = [env.queue_load[idx] for idx in env.hotspot_queue_nodes]
        normal_loads = [
            load
            for idx, load in enumerate(env.queue_load)
            if idx not in env.hotspot_queue_nodes
        ]

        self.assertGreater(min(hotspot_loads), max(normal_loads))

    def test_fixed_training_link_degradation_reduces_success_probability(self):
        env = MinimalRoutingEnv(seed=2025, fixed_training=True)
        env.reset()
        degraded = env.degraded_links[0]
        env.current = degraded[0]
        normal = next(
            idx for idx in range(env.top_k)
            if idx != degraded[0] and idx != degraded[1] and (degraded[0], idx) not in env.degraded_links
        )
        env.queue_load[degraded[1]] = 0.01
        env.queue_load[normal] = 0.01

        degraded_prob = env._success_probability(degraded[1])
        normal_prob = env._success_probability(normal)

        self.assertLess(degraded_prob, normal_prob)


if __name__ == "__main__":
    unittest.main()
