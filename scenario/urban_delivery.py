import random

from entities.obstacle import CubeObstacle
from utils import config


class DynamicLinkObstruction:
    """Gilbert-Elliott two-state (GOOD/BAD) Markov model of dynamic link blockage.

    Each link independently evolves over fixed-length time slots between a GOOD
    state (no extra loss) and a BAD state (blocked, ``extra_loss_db``). Unlike the
    previous memoryless model (which re-seeded an independent RNG per slot and was
    therefore statistically unpredictable), the GE model has *temporal
    correlation*: the next state depends on the current one through the transition
    probabilities. This makes the blockage process learnable from history -- a
    policy that observes recent link states can anticipate near-future blockage,
    while a memoryless greedy that only sees the current instant cannot. That gap
    is exactly what a predictive (history-aware) routing policy can exploit.

    Parameters
    ----------
    p_g2b : probability of GOOD -> BAD per slot (lower => longer good runs)
    p_b2g : probability of BAD -> GOOD per slot (lower => longer bad runs / more
            persistent, hence more predictable, blockage)

    Steady-state BAD probability = p_g2b / (p_g2b + p_b2g). The defaults are
    chosen so this matches the old ``link_probability`` while giving the chain
    real memory (mean bad-run length = 1 / p_b2g slots).
    """

    GOOD = 0
    BAD = 1

    def __init__(self, seed, interval_us, duration_us, link_probability, extra_loss_db,
                 p_g2b=None, p_b2g=None):
        self.seed = seed
        self.interval_us = interval_us
        self.duration_us = duration_us  # kept for backward-compat of the ctor signature
        self.link_probability = link_probability
        self.extra_loss_db_value = extra_loss_db

        # Default transition probabilities give the same long-run BAD fraction as
        # link_probability, but with persistence (mean bad run ~ 1/p_b2g slots).
        if p_b2g is None:
            p_b2g = getattr(config, "DYNAMIC_OBSTRUCTION_P_B2G", 0.5)
        if p_g2b is None:
            pb = max(min(link_probability, 0.999), 0.0)
            # solve p_g2b from steady state pb = p_g2b / (p_g2b + p_b2g)
            p_g2b = (pb * p_b2g) / max(1.0 - pb, 1e-6)
        self.p_g2b = p_g2b
        self.p_b2g = p_b2g

        # per-link cached state trajectory: (lo,hi) -> list of states indexed by slot
        self._traj = {}

    def _slot(self, now_us):
        if self.interval_us <= 0:
            return 0
        return int(now_us // self.interval_us)

    def _link_rng(self, lo, hi):
        return random.Random(self.seed + lo * 100003 + hi * 1009)

    def link_state(self, src_id, dst_id, now_us):
        """Return GOOD/BAD state of the link at the slot containing now_us.

        Deterministic & reproducible: the same (link, slot) always yields the
        same state for a given seed, by extending a cached per-link trajectory.
        """
        if self.interval_us <= 0:
            return self.GOOD
        lo, hi = sorted((src_id, dst_id))
        slot = self._slot(now_us)
        traj = self._traj.get((lo, hi))
        if traj is None:
            rng = self._link_rng(lo, hi)
            # start in steady state
            pb = self.p_g2b / (self.p_g2b + self.p_b2g) if (self.p_g2b + self.p_b2g) > 0 else 0
            start = self.BAD if rng.random() < pb else self.GOOD
            traj = [start]
            self._traj[(lo, hi)] = traj
        # extend trajectory deterministically up to the requested slot
        if slot >= len(traj):
            rng = self._link_rng(lo, hi)
            # advance rng to the point matching current length (replay)
            for _ in range(len(traj)):
                rng.random()
            while len(traj) <= slot:
                cur = traj[-1]
                r = rng.random()
                if cur == self.GOOD:
                    traj.append(self.BAD if r < self.p_g2b else self.GOOD)
                else:
                    traj.append(self.GOOD if r < self.p_b2g else self.BAD)
        return traj[slot]

    def extra_loss_db(self, src_id, dst_id, now_us):
        if self.interval_us <= 0:
            return 0
        return self.extra_loss_db_value if self.link_state(src_id, dst_id, now_us) == self.BAD else 0


def select_hotspot_destination(rng, src_id, n_drones, hotspot_ids, hotspot_probability):
    candidates = [i for i in range(n_drones) if i != src_id]
    available_hotspots = [i for i in hotspot_ids if i in candidates]
    if available_hotspots and rng.random() < hotspot_probability:
        return rng.choice(available_hotspots)
    return rng.choice(candidates)


def build_urban_obstacles(seed=None, density=None):
    rng = random.Random(config.URBAN_RANDOM_SEED if seed is None else seed)
    density = density or config.BUILDING_OBSTACLE_DENSITY
    counts = {"low": 4, "medium": 8, "high": 12}
    count = counts.get(density, counts["medium"])
    obstacles = []
    for idx in range(count):
        length = rng.randint(40, 90)
        width = rng.randint(40, 90)
        height = rng.randint(30, min(90, config.MAP_HEIGHT))
        x = rng.randint(length // 2, config.MAP_LENGTH - length // 2)
        y = rng.randint(width // 2, config.MAP_WIDTH - width // 2)
        z = height // 2
        obstacles.append(CubeObstacle([x, y, z], length, width, height, obstacle_id=idx + 10))
    return obstacles


def build_dynamic_link_obstruction(seed=None):
    return DynamicLinkObstruction(
        seed=config.URBAN_RANDOM_SEED if seed is None else seed,
        interval_us=config.DYNAMIC_OBSTRUCTION_INTERVAL,
        duration_us=config.DYNAMIC_OBSTRUCTION_DURATION,
        link_probability=config.DYNAMIC_OBSTRUCTION_LINK_PROBABILITY,
        extra_loss_db=config.DYNAMIC_OBSTRUCTION_EXTRA_LOSS_DB,
    )
