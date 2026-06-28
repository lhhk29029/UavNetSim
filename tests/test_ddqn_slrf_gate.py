import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routing.slrf.ddqn_slrf import build_safety_mask


class DummyMetrics:
    def __init__(self, rates):
        self.rates = rates

    def get_link_success_rate(self, src_id, dst_id, default=0.6):
        return self.rates.get((src_id, dst_id), default)


def queue(size):
    return SimpleNamespace(qsize=lambda: size)


class DdqnSlrfGateTests(unittest.TestCase):
    """Contract for the *softened* safety gate.

    By design the gate only removes invalid / fatal candidates (no forward
    progress, or a dynamically blacked-out link). Queue load, static LoS and
    historical link-success rate are deliberately NOT hard-filtered: they are
    exposed to the Q-network as state features so the agent learns the
    reliability / congestion trade-off itself. Hard-filtering them previously
    collapsed the action set down to "nearest safe node" (i.e. distance-greedy),
    which is exactly what we want the learned policy to be free to deviate from.
    """

    def test_keeps_low_link_candidate_for_agent_to_decide(self):
        # A candidate with poor link history but real forward progress must stay
        # selectable -- the agent, not a hand-crafted threshold, weighs the risk.
        current = SimpleNamespace(identifier=0, coords=[0, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        destination = SimpleNamespace(identifier=3, coords=[300, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        risky = SimpleNamespace(identifier=1, coords=[100, 0, 50], transmitting_queue=queue(9), max_queue_size=10)
        safe = SimpleNamespace(identifier=2, coords=[120, 0, 50], transmitting_queue=queue(1), max_queue_size=10)
        simulator = SimpleNamespace(
            obstacles=[],
            dynamic_link_obstruction=None,
            metrics=DummyMetrics({(0, 1): 0.15, (0, 2): 0.9}),
            env=SimpleNamespace(now=0),
        )

        mask = build_safety_mask(
            simulator,
            current,
            [risky, safe, None],
            [True, True, False],
            destination,
        )

        # both progressing candidates remain; padding slot stays masked off
        self.assertEqual(mask, [True, True, False])

    def test_filters_candidate_with_no_forward_progress(self):
        # A candidate that moves away from the destination is fatal and removed.
        current = SimpleNamespace(identifier=0, coords=[150, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        destination = SimpleNamespace(identifier=3, coords=[300, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        backward = SimpleNamespace(identifier=1, coords=[0, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        forward = SimpleNamespace(identifier=2, coords=[220, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        simulator = SimpleNamespace(
            obstacles=[],
            dynamic_link_obstruction=None,
            metrics=DummyMetrics({(0, 1): 0.9, (0, 2): 0.9}),
            env=SimpleNamespace(now=0),
        )

        mask = build_safety_mask(
            simulator,
            current,
            [backward, forward, None],
            [True, True, False],
            destination,
        )

        self.assertEqual(mask, [False, True, False])

    def test_keeps_destination_candidate_even_when_link_history_is_sparse(self):
        current = SimpleNamespace(identifier=0, coords=[0, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        destination = SimpleNamespace(identifier=1, coords=[120, 0, 50], transmitting_queue=queue(9), max_queue_size=10)
        simulator = SimpleNamespace(
            obstacles=[],
            dynamic_link_obstruction=None,
            metrics=DummyMetrics({(0, 1): 0.1}),
            env=SimpleNamespace(now=0),
        )

        mask = build_safety_mask(
            simulator,
            current,
            [destination, None],
            [True, False],
            destination,
        )

        self.assertEqual(mask, [True, False])

    def test_filters_dynamically_blocked_link(self):
        # A link under an active dynamic blackout is fatal and removed even if it
        # would otherwise progress toward the destination.
        current = SimpleNamespace(identifier=0, coords=[0, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        destination = SimpleNamespace(identifier=3, coords=[300, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        blocked = SimpleNamespace(identifier=1, coords=[120, 0, 50], transmitting_queue=queue(0), max_queue_size=10)
        clear = SimpleNamespace(identifier=2, coords=[130, 0, 50], transmitting_queue=queue(0), max_queue_size=10)

        class DynObstruction:
            def extra_loss_db(self, _src_id, dst_id, _now):
                return 14 if dst_id == 1 else 0

        simulator = SimpleNamespace(
            obstacles=[],
            dynamic_link_obstruction=DynObstruction(),
            metrics=DummyMetrics({(0, 1): 0.9, (0, 2): 0.9}),
            env=SimpleNamespace(now=0),
        )

        mask = build_safety_mask(
            simulator,
            current,
            [blocked, clear, None],
            [True, True, False],
            destination,
        )

        self.assertEqual(mask, [False, True, False])


if __name__ == "__main__":
    unittest.main()
