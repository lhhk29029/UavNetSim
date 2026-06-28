"""Time-stepped routing simulator.

Each step (dt seconds):
  1. nodes move (Gauss-Markov)
  2. GE link states advance
  3. new packets are generated (Poisson, optional hotspot destinations) and
     enqueued at their source
  4. each node forwards up to SERVICE_RATE head-of-queue packets: the router
     picks a next hop among up-neighbours; the hop succeeds iff the link is up
     and the next hop's queue has space. NO random per-hop loss -- delivery is
     governed by routing, link dynamics, and congestion only.

A packet is delivered when it reaches its destination; dropped when its hop
count exceeds MAX_HOPS or its age exceeds DEADLINE, or (at generation) if the
source queue is full.
"""
import random

from graphsim.topology import Topology


class Packet:
    __slots__ = ("pid", "src", "dst", "node", "hops", "gen_t", "prev")

    def __init__(self, pid, src, dst, gen_t):
        self.pid = pid
        self.src = src
        self.dst = dst
        self.node = src
        self.hops = 0
        self.gen_t = gen_t
        self.prev = -1   # node it arrived from (for loop-avoidance hints)


class GraphEnv:
    def __init__(self, n, seed,
                 dt=0.5,
                 sim_time=300.0,
                 packet_rate=0.6,        # packets/sec/node (Poisson)
                 service_rate=4,         # packets a node forwards per step
                 max_queue=50,
                 deadline=20.0,          # seconds before a packet expires
                 max_hops=None,
                 n_hotspots=3,
                 hotspot_share=0.6,      # fraction of traffic to hotspots
                 break_loss_prob=0.7,    # P(packet lost) when sent over a fragile link
                 break_dist_frac=0.85,   # link is "fragile" beyond this * comm_range
                 independent_traffic=False,  # use a routing-independent traffic RNG
                 ctrl_unavail_prob=0.0,  # P(a node's control-plane assistance is down) per step
                 topo_kwargs=None):
        self.n = n
        self.ctrl_unavail_prob = ctrl_unavail_prob
        self.dt = dt
        self.sim_time = sim_time
        self.packet_rate = packet_rate
        self.service_rate = service_rate
        self.max_queue = max_queue
        self.deadline = deadline
        self.max_hops = max_hops if max_hops is not None else n + 2
        self.break_loss_prob = break_loss_prob
        self.break_dist_frac = break_dist_frac
        self.rng = random.Random(seed + 7777)
        # traffic RNG: when independent, packet stream (count/dst/timing) is
        # identical across routers for a given seed -> enables matched (fair)
        # per-packet delay comparison. Default reuses self.rng (unchanged behaviour).
        self._independent = independent_traffic
        self.traffic_rng = random.Random(seed + 4242) if independent_traffic else self.rng
        # control-plane availability per node (for the dual-mode / control-aux study)
        self.ctrl_rng = random.Random(seed + 9090)
        self.ctrl_avail = [True] * n

        tk = dict(topo_kwargs or {})
        tk.setdefault("dt", dt)
        self.topo = Topology(n, seed, **tk)

        # hotspot destinations
        self.hotspots = self.rng.sample(range(n), min(n_hotspots, n))
        self.hotspot_share = hotspot_share

        self.queues = [[] for _ in range(n)]
        self.t = 0.0
        self._pid = 0
        self.delivered_delay = {}    # pid -> end-to-end delay (for matched analysis)

        # metrics
        self.generated = 0
        self.delivered = 0
        self.drop_ttl = 0
        self.drop_deadline = 0
        self.drop_qfull = 0
        self.drop_break = 0
        self.delay_sum = 0.0
        self.hop_sum = 0
        self.stuck_events = 0     # router returned None / no progress
        self.max_queue_obs = 0    # peak queue length observed at any node/time
        self.q_area = 0.0         # sum of total queued packets over steps
        self.q_steps = 0          # number of sampling steps

        # optional learner hook: hook.on_event(pid, kind) for kind in
        # {'deliver','break','deadline','ttl'} -- used for RL credit assignment.
        self.hook = None

    # ---- traffic --------------------------------------------------------
    def _pick_dst(self, src):
        rng = self.traffic_rng
        if self.hotspots and rng.random() < self.hotspot_share:
            d = rng.choice(self.hotspots)
        else:
            d = rng.randrange(self.n)
        if d == src:
            d = (d + 1) % self.n
        return d

    def _generate(self):
        lam = self.packet_rate * self.dt
        for src in range(self.n):
            k = self._poisson(lam)
            for _ in range(k):
                if self._independent:
                    # draw pid + dst from the traffic stream regardless of queue
                    # state, so the packet stream is identical across routers
                    pid = self._pid
                    self._pid += 1
                    self.generated += 1
                    dst = self._pick_dst(src)
                    if len(self.queues[src]) >= self.max_queue:
                        self.drop_qfull += 1
                        continue
                    self.queues[src].append(Packet(pid, src, dst, self.t))
                else:
                    self.generated += 1
                    if len(self.queues[src]) >= self.max_queue:
                        self.drop_qfull += 1
                        continue
                    dst = self._pick_dst(src)
                    self.queues[src].append(Packet(self._pid, src, dst, self.t))
                    self._pid += 1

    def _poisson(self, lam):
        # Knuth
        L = pow(2.718281828459045, -lam)
        k, p = 0, 1.0
        while True:
            p *= self.traffic_rng.random()
            if p <= L:
                return k
            k += 1

    # ---- one simulation step -------------------------------------------
    def step(self, router):
        self.topo.step_mobility()
        self.topo.step_links()
        self._generate()

        # per-step caches: adjacency (up-links) and a router scratch dict
        self.adj = self.topo.build_adjacency()
        self.adj_set = [set(nb) for nb in self.adj]
        self.rcache = {}
        # refresh per-node control-plane availability for this step as a 2-state
        # Markov chain (temporally-correlated outages: a node stays unavailable
        # for several steps, e.g. while the control link is blocked by a building).
        # Steady-state unavailable fraction = ctrl_unavail_prob; mean outage ~ 1/p_rec steps.
        if self.ctrl_unavail_prob > 0.0:
            p = self.ctrl_unavail_prob
            p_rec = 0.2
            p_drop = p * p_rec / (1.0 - p) if p < 1.0 else 1.0
            for i in range(self.n):
                if self.ctrl_avail[i]:
                    if self.ctrl_rng.random() < p_drop:
                        self.ctrl_avail[i] = False
                else:
                    if self.ctrl_rng.random() < p_rec:
                        self.ctrl_avail[i] = True

        order = list(range(self.n))
        self.rng.shuffle(order)
        for node in order:
            q = self.queues[node]
            forwarded = 0
            i = 0
            while i < len(q) and forwarded < self.service_rate:
                pkt = q[i]
                # expiry checks
                if self.t - pkt.gen_t > self.deadline:
                    self.drop_deadline += 1
                    if self.hook: self.hook.on_event(pkt.pid, "deadline")
                    q.pop(i); continue
                if pkt.hops > self.max_hops:
                    self.drop_ttl += 1
                    if self.hook: self.hook.on_event(pkt.pid, "ttl")
                    q.pop(i); continue
                # delivered already? (shouldn't be queued at dst)
                if node == pkt.dst:
                    self._deliver(pkt); q.pop(i); continue

                nh = router.select(node, pkt, self.topo, self)
                if nh is None:
                    self.stuck_events += 1
                    i += 1                      # leave in queue, try later
                    continue
                if nh != node and nh not in self.adj_set[node]:
                    i += 1                      # chosen link not up this step
                    continue
                if nh != pkt.dst and len(self.queues[nh]) >= self.max_queue:
                    i += 1                      # next hop congested
                    continue
                # fragile-link breakage: committing a packet to a link that is
                # about to break (range edge + separating) risks losing it.
                if (self.break_loss_prob > 0.0
                        and self.topo.link_fragile(node, nh, self.break_dist_frac)
                        and self.rng.random() < self.break_loss_prob):
                    q.pop(i)
                    self.drop_break += 1
                    if self.hook: self.hook.on_event(pkt.pid, "break")
                    continue
                # move the packet
                q.pop(i)
                pkt.prev = node
                pkt.node = nh
                pkt.hops += 1
                forwarded += 1
                if nh == pkt.dst:
                    self._deliver(pkt)
                else:
                    self.queues[nh].append(pkt)
        # sample queue occupancy (after forwarding -> residual backlog)
        lens = [len(q) for q in self.queues]
        self.max_queue_obs = max(self.max_queue_obs, max(lens))
        self.q_area += sum(lens)
        self.q_steps += 1
        self.t += self.dt

    def _deliver(self, pkt):
        self.delivered += 1
        d = self.t - pkt.gen_t
        self.delay_sum += d
        self.hop_sum += pkt.hops
        self.delivered_delay[pkt.pid] = d
        if self.hook: self.hook.on_event(pkt.pid, "deliver")

    # ---- run ------------------------------------------------------------
    def run(self, router):
        steps = int(self.sim_time / self.dt)
        for _ in range(steps):
            self.step(router)
        return self.metrics()

    def metrics(self):
        pdr = 100.0 * self.delivered / self.generated if self.generated else 0.0
        delay = self.delay_sum / self.delivered if self.delivered else 0.0
        hops = self.hop_sum / self.delivered if self.delivered else 0.0
        avg_q = self.q_area / (self.q_steps * self.n) if self.q_steps else 0.0
        return {
            "pdr": pdr,
            "delay": delay,
            "hops": hops,
            "max_queue": self.max_queue_obs,
            "avg_queue": avg_q,
            "generated": self.generated,
            "delivered": self.delivered,
            "drop_ttl": self.drop_ttl,
            "drop_deadline": self.drop_deadline,
            "drop_qfull": self.drop_qfull,
            "drop_break": self.drop_break,
            "stuck_events": self.stuck_events,
        }
