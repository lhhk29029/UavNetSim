"""Predictive DRL routing (#4): a history-aware policy that anticipates near-future
link blockage from the recent Gilbert-Elliott state sequence, and routes around
links that are likely to go BAD -- something a memoryless greedy cannot do.

The STATE layout MUST match experiments/train_predictive_drl.py::PredictiveEnv._state
exactly (10 features per candidate = 6 SLRF-ish + K_HISTORY link-state history),
otherwise the loaded weights are meaningless. At inference we only ever read PAST
and CURRENT link states (history); the future is never queried (that would cheat).
"""
from pathlib import Path

import numpy as np

from routing.slrf.slrf_greedy import SlrfGreedy
from routing.slrf.slrf import compute_slrf, destination_progress, is_obstructed, normalized_queue
from utils import config
from utils.util_function import euclidean_distance_3d

try:
    import torch
    from torch import nn
    _TORCH = True
except Exception:
    _TORCH = False

K_HISTORY = 4
TOP_K = 6
FEATURES_PER_CAND = 6 + K_HISTORY


class _QNet(nn.Module if _TORCH else object):
    def __init__(self, sd, ad):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sd, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, ad),
        )

    def forward(self, x):
        return self.net(x)


class PredictiveDrlRouting(SlrfGreedy):
    _model = None
    _meta = None

    def __init__(self, simulator, my_drone):
        super().__init__(simulator, my_drone)
        self.top_k = TOP_K
        if PredictiveDrlRouting._model is None and _TORCH:
            path = Path(__file__).resolve().parents[2] / "predictive_drl_model.pt"
            if path.exists():
                ckpt = torch.load(path, map_location="cpu")
                net = _QNet(ckpt["state_dim"], ckpt["action_dim"])
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                PredictiveDrlRouting._model = net
                PredictiveDrlRouting._meta = ckpt

    def _link_state(self, cand_id, slot_offset):
        """BAD(1)/GOOD(0) state of link (me -> cand) at now + slot_offset*interval.
        slot_offset must be <= 0 at inference (history/current only)."""
        dyn = getattr(self.simulator, "dynamic_link_obstruction", None)
        if dyn is None:
            return 0
        now = self.simulator.env.now + slot_offset * config.DYNAMIC_OBSTRUCTION_INTERVAL
        if now < 0:
            return 0
        return dyn.link_state(self.my_drone.identifier, cand_id, now)

    def _build_state(self, candidates):
        feats = []
        dst = None  # filled by caller context via compute over candidates
        cur = self.my_drone
        for c in candidates:
            if c is None:
                feats.extend([0, 1, 0, 0, 1, 0] + [0] * K_HISTORY)
                continue
            now_bad = self._link_state(c.identifier, 0)
            obstacles = getattr(self.simulator, "obstacles", [])
            static_los = 0.0 if is_obstructed(cur.coords, c.coords, obstacles) else 1.0
            link_q = self.simulator.metrics.get_link_success_rate(cur.identifier, c.identifier, default=0.6)
            feats.extend([
                self._progress_to_dst(c),
                min(euclidean_distance_3d(cur.coords, c.coords) / config.COMMUNICATION_RANGE, 1.0),
                static_los,                     # real static LoS (matches realistic training env)
                0.0 if now_bad else 1.0,
                normalized_queue(c),            # real queue load (matches training)
                link_q,                         # real observed link success (matches training)
            ])
            # k-step history (oldest -> newest), only past/current slots
            hist = [float(self._link_state(c.identifier, -j)) for j in range(K_HISTORY, 0, -1)]
            feats.extend(hist)
        feats.append(self._cur_dist)
        return np.asarray(feats, dtype=np.float32)

    def _progress_to_dst(self, cand):
        return destination_progress(self.my_drone, cand, self._dst)

    def next_hop_selection(self, packet):
        if self.my_drone.identifier not in packet.intermediate_drones:
            packet.intermediate_drones.append(self.my_drone.identifier)

        candidates = self._candidate_neighbors(packet)
        if not candidates:
            return False, packet, False
        for c in candidates:
            if c.identifier == packet.dst_drone.identifier:
                packet.next_hop_id = c.identifier
                return True, packet, False

        # order by distance to dst and pad to top_k (matches training candidate order)
        self._dst = packet.dst_drone
        self._cur_dist = euclidean_distance_3d(self.my_drone.coords, packet.dst_drone.coords) / max(config.MAP_LENGTH, 1)
        candidates = sorted(candidates, key=lambda d: euclidean_distance_3d(d.coords, packet.dst_drone.coords))
        padded = candidates[:self.top_k] + [None] * max(0, self.top_k - len(candidates))

        if PredictiveDrlRouting._model is not None:
            state = self._build_state(padded)
            with torch.no_grad():
                q = PredictiveDrlRouting._model(torch.tensor(state).unsqueeze(0)).squeeze(0).numpy()
            order = np.argsort(-q)
            for a in order:
                if a < len(padded) and padded[a] is not None:
                    packet.next_hop_id = padded[a].identifier
                    return True, packet, False

        # fallback: SLRF greedy
        best = max(candidates, key=lambda d: compute_slrf(self.simulator, self.my_drone, d, packet.dst_drone))
        packet.next_hop_id = best.identifier
        return True, packet, False
