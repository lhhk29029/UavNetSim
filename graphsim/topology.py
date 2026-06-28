"""Topology: node mobility + dynamic links.

- Mobility: Gauss-Markov 3D (temporally correlated velocity), reflected at the
  box boundary. City-logistics speeds (mean ~12 m/s, capped low).
- Links: a pair (a,b) is a *candidate* link when within COMM_RANGE. Each
  candidate link carries a Gilbert-Elliott (GE) two-state Markov state
  (GOOD/BAD) modelling temporally-correlated obstruction (buildings). A link
  is "up" iff in range AND GE state == GOOD.
- GE history is queryable (link_state_history) so a predictive router can use
  the recent past -- the structural opening for a foresighted DRL policy.
"""
import math
import random

GOOD = 0
BAD = 1


def density_side(n, ref_n=20, ref_side=600.0):
    """Box side length that keeps node density ~ constant vs the reference."""
    return math.sqrt(ref_side * ref_side * (n / ref_n))


class Topology:
    def __init__(self, n, seed,
                 comm_range=220.0,
                 side=None,
                 z_max=100.0,
                 speed_mean=12.0, speed_std=4.0, speed_cap=25.0,
                 gm_alpha=0.85,
                 dt=0.5,
                 ge_p_g2b=0.05, ge_p_b2g=0.15,
                 history_len=8):
        self.n = n
        self.rng = random.Random(seed)
        self.comm_range = comm_range
        self.side = side if side is not None else density_side(n)
        self.z_max = z_max
        self.dt = dt
        self.speed_mean = speed_mean
        self.speed_std = speed_std
        self.speed_cap = speed_cap
        self.gm_alpha = gm_alpha
        self.ge_p_g2b = ge_p_g2b
        self.ge_p_b2g = ge_p_b2g
        self.history_len = history_len

        self.pos = []          # [(x,y,z)]
        self.vel = []          # [(vx,vy,vz)] m/s
        for _ in range(n):
            self.pos.append((self.rng.uniform(0, self.side),
                             self.rng.uniform(0, self.side),
                             self.rng.uniform(0, z_max)))
            sp = max(0.0, self.rng.gauss(speed_mean, speed_std))
            ang = self.rng.uniform(0, 2 * math.pi)
            elev = self.rng.uniform(-0.2, 0.2)
            self.vel.append((sp * math.cos(ang), sp * math.sin(ang), sp * elev))

        # GE state per unordered candidate pair, created lazily when in range.
        self.ge = {}                 # (a,b) -> GOOD/BAD  (a<b)
        self.hist = {}               # (a,b) -> deque-like list of recent states

    # ---- mobility -------------------------------------------------------
    def _gm_axis(self, v, mean):
        a = self.gm_alpha
        return a * v + (1 - a) * mean + math.sqrt(1 - a * a) * self.rng.gauss(0, self.speed_std)

    def step_mobility(self):
        new_pos, new_vel = [], []
        for (x, y, z), (vx, vy, vz) in zip(self.pos, self.vel):
            vx = self._gm_axis(vx, 0.0)
            vy = self._gm_axis(vy, 0.0)
            vz = self._gm_axis(vz, 0.0) * 0.1
            # cap horizontal speed
            sp = math.hypot(vx, vy)
            if sp > self.speed_cap:
                k = self.speed_cap / sp
                vx, vy = vx * k, vy * k
            nx, ny, nz = x + vx * self.dt, y + vy * self.dt, z + vz * self.dt
            # reflect at walls
            if nx < 0 or nx > self.side:
                vx = -vx; nx = min(max(nx, 0), self.side)
            if ny < 0 or ny > self.side:
                vy = -vy; ny = min(max(ny, 0), self.side)
            if nz < 0 or nz > self.z_max:
                vz = -vz; nz = min(max(nz, 0), self.z_max)
            new_pos.append((nx, ny, nz))
            new_vel.append((vx, vy, vz))
        self.pos, self.vel = new_pos, new_vel

    # ---- links ----------------------------------------------------------
    @staticmethod
    def _key(a, b):
        return (a, b) if a < b else (b, a)

    def distance(self, a, b):
        ax, ay, az = self.pos[a]
        bx, by, bz = self.pos[b]
        return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)

    def in_range(self, a, b):
        return self.distance(a, b) <= self.comm_range

    def step_links(self):
        """Advance GE Markov state for all currently in-range candidate pairs.

        Pairs that drift out of range keep their last state frozen (history is
        preserved) but are not "up" regardless.
        """
        n = self.n
        for a in range(n):
            for b in range(a + 1, n):
                if not self.in_range(a, b):
                    continue
                k = (a, b)
                s = self.ge.get(k, GOOD)
                if s == GOOD:
                    if self.rng.random() < self.ge_p_g2b:
                        s = BAD
                else:
                    if self.rng.random() < self.ge_p_b2g:
                        s = GOOD
                self.ge[k] = s
                h = self.hist.setdefault(k, [])
                h.append(s)
                if len(h) > self.history_len:
                    del h[0]

    def link_up(self, a, b):
        return self.in_range(a, b) and self.ge.get(self._key(a, b), GOOD) == GOOD

    def up_neighbors(self, a):
        return [b for b in range(self.n) if b != a and self.link_up(a, b)]

    def build_adjacency(self):
        """One O(n^2) pass: up-link adjacency list for every node this step.
        Callers cache it for the duration of a step to avoid recomputation."""
        n = self.n
        adj = [[] for _ in range(n)]
        cr2 = self.comm_range * self.comm_range
        pos = self.pos
        ge = self.ge
        for a in range(n):
            ax, ay, az = pos[a]
            for b in range(a + 1, n):
                bx, by, bz = pos[b]
                if (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2 <= cr2:
                    if ge.get((a, b), GOOD) == GOOD:
                        adj[a].append(b)
                        adj[b].append(a)
        return adj

    def in_range_neighbors(self, a):
        return [b for b in range(self.n) if b != a and self.in_range(a, b)]

    def radial_velocity(self, a, b):
        """Rate of change of distance between a and b (m/s); >0 means separating.
        Locally observable (a node can estimate a neighbour's velocity). This is
        the 'relative velocity' signal that predicts link breakage from mobility.
        """
        ax, ay, az = self.pos[a]
        bx, by, bz = self.pos[b]
        dx, dy, dz = bx - ax, by - ay, bz - az
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= 1e-6:
            return 0.0
        avx, avy, avz = self.vel[a]
        bvx, bvy, bvz = self.vel[b]
        rvx, rvy, rvz = bvx - avx, bvy - avy, bvz - avz
        return (dx * rvx + dy * rvy + dz * rvz) / dist

    def link_fragile(self, a, b, dist_frac=0.85):
        """True if the link is near the range edge AND the nodes are separating,
        i.e. about to break from mobility. Greedy-to-destination tends to pick
        exactly these (longest-progress) links; a predictive policy avoids them.
        """
        d = self.distance(a, b)
        return d > dist_frac * self.comm_range and self.radial_velocity(a, b) > 0.0

    def link_state_history(self, a, b):
        """Recent GE states (oldest..newest) for a candidate link; [] if never
        seen in range. Used by predictive routers -- past only, never future."""
        return list(self.hist.get(self._key(a, b), []))
