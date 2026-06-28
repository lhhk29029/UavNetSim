"""Recognised, citable baseline routing algorithms (properly implemented, not
relabelled), for fair comparison against the proposed DRL router:

- GPSR  : Greedy Perimeter Stateless Routing (Karp & Kung, 2000). Greedy
          geographic forwarding with perimeter (face) routing recovery on the
          Gabriel-graph planarization when greedy reaches a local minimum.
- DSDV  : Destination-Sequenced Distance-Vector (Perkins & Bhagwat, 1994).
          Proactive shortest-hop routing; next hop on the min-hop path over the
          current topology (idealised full convergence).
- OLSR  : Optimized Link State Routing (Clausen & Jacquet, 2003). Proactive
          shortest-hop, but the global routing table is refreshed only every
          `update_interval` s; between refreshes nodes use a STALE table, so a
          cached next hop that has since drifted out of range fails -- modelling
          the route-staleness cost of proactive protocols under mobility.
- AODV  : Ad hoc On-demand Distance Vector (Perkins & Royer, 1999). On-demand:
          a route to a destination is discovered (shortest path over the current
          topology) and cached until a hop on it breaks, then re-discovered; the
          break + re-discovery costs the packet a step (discovery latency). Also
          represents DSR (source routing) at this abstraction level.
- QRouting: Q-Routing (Boyan & Littman, 1994). Classic reinforcement-learning
          routing; each node learns Q(dst, neighbour) ~ estimated delivery cost
          online and forwards to the min-Q neighbour.

All expose: select(node, packet, topo, env) -> next_hop_id | None
and read the per-step cached adjacency env.adj / env.adj_set.
"""
import math
from collections import deque


# ----------------------------------------------------------------------
# DSDV : proactive shortest-hop
# ----------------------------------------------------------------------
class DSDVRouter:
    name = "dsdv"

    def _tree(self, dst, env):
        cache = env.rcache.setdefault("dsdv", {})
        if dst in cache:
            return cache[dst]
        adj = env.adj
        nxt = [None] * env.n
        nxt[dst] = dst
        q = deque([dst])
        seen = {dst}
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    nxt[v] = u
                    q.append(v)
        cache[dst] = nxt
        return nxt

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        if dst in env.adj_set[node]:
            return dst
        nxt = self._tree(dst, env)[node]
        return nxt if (nxt is not None and nxt != node) else None


# ----------------------------------------------------------------------
# OLSR : proactive shortest-hop with a periodically-refreshed (stale) table
# ----------------------------------------------------------------------
class OLSRRouter:
    name = "olsr"
    update_interval = 3.0       # seconds between global topology refreshes

    def __init__(self):
        self.frozen_adj = None
        self.last_update = -1e9
        self.tables = {}        # dst -> next-hop array (from the frozen topology)

    def _maybe_update(self, env):
        if self.frozen_adj is None or env.t - self.last_update >= self.update_interval:
            self.frozen_adj = [list(nb) for nb in env.adj]
            self.tables = {}
            self.last_update = env.t

    def _tree(self, dst):
        if dst in self.tables:
            return self.tables[dst]
        adj = self.frozen_adj
        nxt = [None] * len(adj)
        nxt[dst] = dst
        q = deque([dst]); seen = {dst}
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); nxt[v] = u; q.append(v)
        self.tables[dst] = nxt
        return nxt

    def select(self, node, pkt, topo, env):
        self._maybe_update(env)
        dst = pkt.dst
        if dst in env.adj_set[node]:
            return dst
        nh = self._tree(dst)[node]
        if nh is None or nh == node:
            return None
        # stale route: cached next hop drifted out of range -> route invalid
        if nh not in env.adj_set[node]:
            return None
        return nh


# ----------------------------------------------------------------------
# AODV : on-demand cached route, re-discovered on break (discovery latency)
# ----------------------------------------------------------------------
class AODVRouter:
    name = "aodv"

    def __init__(self):
        self.disc = {}          # dst -> next-hop array from last discovery

    def _discover(self, dst, env):
        adj = env.adj
        nxt = [None] * env.n
        nxt[dst] = dst
        q = deque([dst]); seen = {dst}
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); nxt[v] = u; q.append(v)
        self.disc[dst] = nxt
        return nxt

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        if dst in env.adj_set[node]:
            return dst
        tbl = self.disc.get(dst)
        if tbl is None:                      # first request -> discover, use now
            tbl = self._discover(dst, env)
            nh = tbl[node]
            return nh if (nh is not None and nh != node and nh in env.adj_set[node]) else None
        nh = tbl[node]
        if nh is not None and nh != node and nh in env.adj_set[node]:
            return nh                        # cached route still valid
        self._discover(dst, env)             # route broke -> re-discover ...
        return None                          # ... and pay one step of latency


# ----------------------------------------------------------------------
# SDN-Dijkstra : controller computes global shortest path; under control-aux
# loss a node keeps its last received route table (stale) -> may point to a
# link that has since gone down, causing a forwarding stall.
# ----------------------------------------------------------------------
class SDNDijkstraRouter:
    name = "sdn_dijkstra"

    def __init__(self):
        self.frozen = {}     # node -> adjacency snapshot reference (last received)
        self.tbl = {}        # node -> {dst: next-hop array} over the frozen snapshot

    @staticmethod
    def _bfs(dst, adj):
        nxt = [None] * len(adj)
        nxt[dst] = dst
        q = deque([dst]); seen = {dst}
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); nxt[v] = u; q.append(v)
        return nxt

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        if dst in env.adj_set[node]:
            return dst
        # refresh route table only when this node currently has control assistance
        if env.ctrl_avail[node] or node not in self.frozen:
            self.frozen[node] = env.adj          # env rebuilds adj each step -> safe ref
            self.tbl[node] = {}
        cache = self.tbl[node]
        if dst not in cache:
            cache[dst] = self._bfs(dst, self.frozen[node])
        nxt = cache[dst][node]
        if nxt is None or nxt == node:
            return None
        if nxt not in env.adj_set[node]:         # stale route: chosen link is down now
            return None
        return nxt


# ----------------------------------------------------------------------
# GPSR : greedy + perimeter (Gabriel graph + right-hand rule)
# ----------------------------------------------------------------------
class GPSRRouter:
    name = "gpsr"

    def __init__(self):
        self.pstate = {}     # pid -> {'lp_dist':..., 'prev':...} perimeter state

    @staticmethod
    def _d2(p, a, b):
        ax, ay, _ = p[a]; bx, by, _ = p[b]
        dx, dy = ax - bx, ay - by
        return math.hypot(dx, dy)

    def _gabriel(self, node, nbrs, topo):
        """Gabriel-graph neighbours of `node` (planarization): keep v iff no
        other neighbour w lies inside the disk with diameter (node,v)."""
        p = topo.pos
        keep = []
        for v in nbrs:
            duv = self._d2(p, node, v)
            ok = True
            for w in nbrs:
                if w == v:
                    continue
                # w inside disk with diameter node-v  <=>  d(node,w)^2+d(v,w)^2 < d(node,v)^2
                if self._d2(p, node, w) ** 2 + self._d2(p, v, w) ** 2 < duv * duv - 1e-9:
                    ok = False
                    break
            if ok:
                keep.append(v)
        return keep

    def _right_hand(self, node, ref, planar, topo):
        """Next edge counter-clockwise from the edge (node->ref) — right-hand
        rule face traversal."""
        p = topo.pos
        nx, ny, _ = p[node]
        rx, ry, _ = p[ref]
        ang_ref = math.atan2(ry - ny, rx - nx)
        best, best_delta = None, 10.0
        for v in planar:
            vx, vy, _ = p[v]
            ang = math.atan2(vy - ny, vx - nx)
            delta = (ang - ang_ref) % (2 * math.pi)
            if delta < 1e-9:
                delta += 2 * math.pi          # skip the edge back to ref itself
            if delta < best_delta:
                best_delta, best = delta, v
        return best

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        if dst in env.adj_set[node]:
            self.pstate.pop(pkt.pid, None)
            return dst
        nbrs = env.adj[node]
        if not nbrs:
            return None
        p = topo.pos
        d_node = self._d2(p, node, dst)

        # greedy mode
        best, bd = None, d_node
        for v in nbrs:
            d = self._d2(p, v, dst)
            if d < bd:
                bd, best = d, v
        if best is not None:
            self.pstate.pop(pkt.pid, None)     # greedy progress -> leave perimeter
            return best

        # local minimum -> perimeter mode
        if len(self.pstate) > 40000:
            self.pstate.clear()
        planar = self._gabriel(node, nbrs, topo)
        if not planar:
            return None
        st = self.pstate.get(pkt.pid)
        if st is None:
            st = {"lp_dist": d_node, "prev": None}
        ref = st["prev"] if st["prev"] is not None else dst
        nxt = self._right_hand(node, ref, planar, topo)
        if nxt is None:
            return None
        self.pstate[pkt.pid] = {"lp_dist": st["lp_dist"], "prev": node}
        return nxt


# ----------------------------------------------------------------------
# Q-Routing : classic online RL routing (Boyan & Littman, 1994)
# ----------------------------------------------------------------------
class QRoutingRouter:
    name = "qrouting"
    alpha = 0.5
    init_q = 5.0
    eps = 0.05
    cong_w = 0.1

    def __init__(self, rng_seed=12345):
        import random
        self.rng = random.Random(rng_seed)
        self.Q = {}    # (node, dst) -> {neighbour: q}

    def _row(self, node, dst):
        return self.Q.setdefault((node, dst), {})

    def _minq(self, node, dst, nbrs):
        row = self._row(node, dst)
        return min((row.get(v, self.init_q) for v in nbrs), default=self.init_q)

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        nbrs = env.adj[node]
        if not nbrs:
            return None
        if dst in env.adj_set[node]:
            chosen = dst
        else:
            row = self._row(node, dst)
            if self.rng.random() < self.eps:
                chosen = self.rng.choice(nbrs)
            else:
                chosen = min(nbrs, key=lambda v: row.get(v, self.init_q))

        # Q-Routing update: estimate via chosen's own best estimate + link cost
        cost = 1.0 + self.cong_w * len(env.queues[chosen])
        if chosen == dst:
            target = cost
        else:
            target = cost + self._minq(chosen, dst, env.adj[chosen] or [chosen])
        row = self._row(node, dst)
        old = row.get(chosen, self.init_q)
        row[chosen] = old + self.alpha * (target - old)
        return chosen
