"""Baseline routers for the graph sim.

Router API:  select(node, packet, topo, env) -> next_hop_id | None
A return of None means "no good next hop this step" (the packet waits).

Routers read the per-step cached adjacency `env.adj` (up-link neighbour lists)
and may stash per-step scratch in `env.rcache` to avoid recomputation.
"""
from collections import deque


class GreedyRouter:
    """Classic greedy geographic forwarding: among UP neighbours, pick the one
    closest to the destination, but only if it makes positive progress. At a
    local minimum (no neighbour closer than self) it gets stuck -> None. This
    is the behaviour that creates routing holes."""
    name = "greedy"

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        nbrs = env.adj[node]
        if not nbrs:
            return None
        if dst in env.adj_set[node]:
            return dst
        d_self = topo.distance(node, dst)
        best, best_d = None, d_self
        for b in nbrs:
            d = topo.distance(b, dst)
            if d < best_d:
                best_d, best = d, b
        return best  # None if no neighbour is closer (local minimum)


class GlobalShortestRouter:
    """Oracle: shortest path (hop count) over the *current up-link* graph.
    A global-view upper bound a local policy cannot exceed on reachability.

    One reverse-BFS from each destination per step (cached) yields the next hop
    for every source toward that destination -- O(n+E) per distinct dst rather
    than per packet."""
    name = "global_shortest"

    def _next_hop_tree(self, dst, env):
        cache = env.rcache.setdefault("oracle", {})
        if dst in cache:
            return cache[dst]
        adj = env.adj
        nxt = [None] * env.n            # nxt[src] = first hop toward dst
        # reverse BFS from dst; since links are symmetric, predecessors in the
        # BFS tree point back toward dst, i.e. the next hop for each node.
        nxt[dst] = dst
        q = deque([dst])
        seen = {dst}
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    nxt[v] = u           # from v, step to u (closer to dst)
                    q.append(v)
        cache[dst] = nxt
        return nxt

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        if dst in env.adj_set[node]:
            return dst
        nxt = self._next_hop_tree(dst, env)
        h = nxt[node]
        return h if (h is not None and h != node) else None


class SmartOracleRouter:
    """Congestion-aware global oracle: Dijkstra over up-links with edge weight
    w(u,v) = 1 + q_w * queue_len(v) + b_w * recently_bad(u,v). Penalises hops
    into congested queues and onto links that were BAD in recent history. This
    is the multi-objective upper bound a local DRL policy targets (it has global
    queue + full history visibility a local agent only partially observes)."""
    name = "smart_oracle"
    q_w = 0.30
    b_w = 1.0

    def _next_hop_tree(self, dst, env, topo):
        cache = env.rcache.setdefault("smart", {})
        if dst in cache:
            return cache[dst]
        import heapq
        adj = env.adj
        n = env.n
        dist = [float("inf")] * n
        nxt = [None] * n
        dist[dst] = 0.0
        nxt[dst] = dst
        pq = [(0.0, dst)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v in adj[u]:
                hist = topo.hist.get((v, u) if v < u else (u, v), ())
                recent_bad = sum(hist[-3:]) / 3.0 if hist else 0.0
                w = 1.0 + self.q_w * len(env.queues[u]) + self.b_w * recent_bad
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    nxt[v] = u
                    heapq.heappush(pq, (nd, v))
        cache[dst] = nxt
        return nxt

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        if dst in env.adj_set[node]:
            return dst
        nxt = self._next_hop_tree(dst, env, topo)
        h = nxt[node]
        return h if (h is not None and h != node) else None


class ForesightGreedyRouter:
    """Local greedy with link foresight + congestion avoidance -- a hand-built
    stand-in for what a DRL policy could learn from local observations only.
    Scores each up-neighbour by progress, recent link stability (GE history),
    and the neighbour's queue occupancy. No global view; history is past-only."""
    name = "foresight_greedy"
    w_prog = 1.0
    w_stab = 0.4
    w_cong = 0.4
    w_dur = 1.0     # link durability (avoid soon-to-break links)

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        nbrs = env.adj[node]
        if not nbrs:
            return None
        if dst in env.adj_set[node]:
            return dst
        d_self = topo.distance(node, dst)
        if d_self <= 0:
            return None
        cr = topo.comm_range
        best, best_score = None, -1e9
        for b in nbrs:
            prog = (d_self - topo.distance(b, dst)) / d_self        # in (-inf,1]
            if prog <= 0:
                continue                                           # no progress
            hist = topo.link_state_history(node, b)
            stab = 1.0 - (sum(hist[-3:]) / 3.0 if hist else 0.0)   # 1=stable good
            cong = 1.0 - min(1.0, len(env.queues[b]) / env.max_queue)
            # durability: penalise links near the range edge that are separating
            margin = (cr - topo.distance(node, b)) / cr            # 1=close, 0=edge
            sep = topo.radial_velocity(node, b)                    # >0 separating
            dur = margin - (0.15 * sep if sep > 0 else 0.0)
            score = (self.w_prog * prog + self.w_stab * stab
                     + self.w_cong * cong + self.w_dur * dur)
            if score > best_score:
                best_score, best = score, b
        return best


class GreedyInRangeRouter:
    """Greedy over IN-RANGE neighbours ignoring GE state (i.e. unaware the link
    is currently obstructed). Models a router that can't see/predict obstruction
    -- its picks may hit BAD (down) links and waste the step. The 'no foresight'
    contrast: the gap to GE-aware greedy is the value of seeing link state."""
    name = "greedy_inrange"

    def select(self, node, pkt, topo, env):
        dst = pkt.dst
        nbrs = topo.in_range_neighbors(node)
        if not nbrs:
            return None
        if dst in nbrs:
            return dst
        d_self = topo.distance(node, dst)
        best, best_d = None, d_self
        for b in nbrs:
            d = topo.distance(b, dst)
            if d < best_d:
                best_d, best = d, b
        return best
