"""Robustness bridge: run the graphsim-trained DRL policy inside the full-stack
UavNetSim simulator.

The policy was trained on the routing-dominant graph sim. Here we recompute the
*same 7 candidate features* from UavNetSim drone state and let the trained
network pick the next hop -- with no retraining. If it still beats greedy/SLRF
despite the full MAC stack (CSMA/SINR/ACK), that answers the reviewer concern
that the graphsim advantage is an artifact of abstracting the MAC away.

Feature order MUST match graphsim.drl.candidate_features:
  [progress, margin, rvel, fragile, ge_bad, cong, is_dst]
"""
import copy

import torch

from routing.slrf.slrf_greedy import SlrfGreedy
from utils import config
from utils.util_function import euclidean_distance_3d

_SPEED_CAP = 25.0          # same normalisation constant used in graphsim training
_FRAGILE_FRAC = 0.85

_POLICY = None             # loaded once, shared across drones


def _load_policy(path="graphsim/drl_policy.pt"):
    global _POLICY
    if _POLICY is None:
        from graphsim.drl import PolicyNet
        net = PolicyNet()
        net.load_state_dict(torch.load(path, map_location="cpu"))
        net.eval()
        _POLICY = net
    return _POLICY


def _radial_velocity(a, b):
    ax, ay, az = a.coords
    bx, by, bz = b.coords
    dx, dy, dz = bx - ax, by - ay, bz - az
    dist = (dx * dx + dy * dy + dz * dz) ** 0.5
    if dist <= 1e-6:
        return 0.0, 0.0
    avx, avy, avz = a.velocity
    bvx, bvy, bvz = b.velocity
    rv = (dx * (bvx - avx) + dy * (bvy - avy) + dz * (bvz - avz)) / dist
    return rv, dist


def _obstructed(simulator, a_id, b_id):
    dyn = getattr(simulator, "dynamic_link_obstruction", None)
    if dyn is None:
        return 0.0
    try:
        loss = dyn.extra_loss_db(a_id, b_id, simulator.env.now)
        return 1.0 if loss else 0.0
    except Exception:
        return 0.0


class GraphsimDrl(SlrfGreedy):
    def __init__(self, simulator, my_drone):
        super().__init__(simulator, my_drone)
        self.policy = _load_policy()

    def _features(self, cand, packet):
        cr = config.COMMUNICATION_RANGE
        node = self.my_drone
        dst = packet.dst_drone
        d_self = euclidean_distance_3d(node.coords, dst.coords)
        d_cand = euclidean_distance_3d(cand.coords, dst.coords)
        progress = (d_self - d_cand) / cr if d_self > 1e-9 else 0.0
        rvel_raw, dist_nc = _radial_velocity(node, cand)
        margin = (cr - dist_nc) / cr
        rvel = rvel_raw / _SPEED_CAP
        fragile = 1.0 if (dist_nc > _FRAGILE_FRAC * cr and rvel_raw > 0.0) else 0.0
        ge_bad = _obstructed(self.simulator, node.identifier, cand.identifier)
        cong = min(1.0, cand.transmitting_queue.qsize() / max(cand.max_queue_size, 1))
        is_dst = 1.0 if cand.identifier == dst.identifier else 0.0
        return [progress, margin, rvel, fragile, ge_bad, cong, is_dst]

    def next_hop_selection(self, packet):
        if self.my_drone.identifier not in packet.intermediate_drones:
            packet.intermediate_drones.append(self.my_drone.identifier)

        candidates = self._candidate_neighbors(packet)
        if not candidates:
            return False, packet, False

        # direct delivery if destination is a neighbour
        for cand in candidates:
            if cand.identifier == packet.dst_drone.identifier:
                packet.next_hop_id = cand.identifier
                return True, packet, False

        # link-state aware: drop currently-obstructed candidates (match graphsim
        # "up" definition); fall back to all if that empties the set.
        usable = [c for c in candidates
                  if not _obstructed(self.simulator, self.my_drone.identifier, c.identifier)]
        if usable:
            candidates = usable

        feats = [self._features(c, packet) for c in candidates]
        x = torch.tensor(feats, dtype=torch.float32)
        with torch.no_grad():
            scores = self.policy(x)
            a = int(torch.argmax(scores).item())
        packet.next_hop_id = candidates[a].identifier
        return True, packet, False
