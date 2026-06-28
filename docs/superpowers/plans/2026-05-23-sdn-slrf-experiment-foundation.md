# SDN-SLRF Experiment Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the non-DDQN experiment foundation needed to support the thesis experiments: robust metrics, urban obstacles, SLRF features, SLRF baseline routing, and CSV result export.

**Architecture:** This phase deliberately avoids neural network training. It first proves that the simulator can express the paper's urban routing problem and that SLRF contains useful signal. DDQN should only be implemented after this phase shows SLRF-Greedy or SLRF-Dijkstra can outperform pure distance routing in high-obstruction or high-load settings.

**Tech Stack:** Python, SimPy, NumPy, existing UavNetSim routing/MAC/PHY modules, standard-library CSV, pytest-compatible test scripts.

---

## Scope

本计划是第一阶段开发计划，只实现论文实验底座，不实现 DDQN 网络。

第一阶段完成后，应能回答：

- 当前仿真指标是否稳定，不会因为空到达数据包崩溃；
- 是否能生成城市楼宇遮挡场景；
- 是否能计算候选链路的 SLRF；
- 是否能运行一个无需学习的 SLRF baseline；
- 是否能导出后续画图需要的 CSV 指标。

## File Structure

- Create: `scenario/__init__.py`
  - 场景包入口。
- Create: `scenario/urban_delivery.py`
  - 生成城市楼宇、配送热点、基础场景配置。
- Create: `routing/slrf/__init__.py`
  - SLRF 路由包入口。
- Create: `routing/slrf/slrf.py`
  - 计算遮挡、链路生存时间、区域负载、目的推进和综合 SLRF。
- Create: `routing/slrf/slrf_greedy.py`
  - 基于 SLRF 的逐跳 greedy baseline。
- Create: `experiments/__init__.py`
  - 实验包入口。
- Create: `experiments/result_exporter.py`
  - 将仿真指标导出为 CSV。
- Create: `experiments/run_baseline_once.py`
  - 单次 baseline smoke run，用于验证实验链路打通。
- Modify: `simulator/metrics.py`
  - 增加空样本保护、最大队列长度、平均队列长度、ACK 超时或丢包辅助统计字段。
- Modify: `simulator/simulator.py`
  - 可选接入城市障碍物场景，保留默认行为。
- Modify: `entities/drone.py`
  - 记录队列长度采样；为后续 SLRF 和指标导出提供队列状态。
- Modify: `utils/config.py`
  - 增加城市配送、SLRF 和实验导出相关配置项，默认不破坏原运行方式。

## Task 1: Metrics Guard And Queue Statistics

**Files:**
- Modify: `simulator/metrics.py`
- Modify: `entities/drone.py`
- Test: `experiments/run_baseline_once.py`

- [ ] **Step 1: Add safe mean helper to `simulator/metrics.py`**

Add a private helper in `Metrics`:

```python
    @staticmethod
    def _safe_mean(values, default=0.0):
        values = list(values)
        if not values:
            return default
        return float(np.mean(values))
```

- [ ] **Step 2: Add queue and failure counters in `Metrics.__init__`**

Add fields:

```python
        self.queue_length_samples = []
        self.max_queue_length_observed = 0
        self.packet_drop_num = 0
        self.ack_timeout_num = 0
        self.link_break_num = 0
```

- [ ] **Step 3: Add queue recorder method**

Add:

```python
    def record_queue_length(self, queue_length):
        self.queue_length_samples.append(queue_length)
        if queue_length > self.max_queue_length_observed:
            self.max_queue_length_observed = queue_length
```

- [ ] **Step 4: Make `print_metrics` safe for empty arrivals**

Change calculations to:

```python
        e2e_delay = self._safe_mean(self.deliver_time_dict.values()) / 1e3
        generated = max(self.datapacket_generated_num, 1)
        arrived = len(self.datapacket_arrived)
        pdr = arrived / generated * 100
        throughput = self._safe_mean(self.throughput_dict.values()) / 1e3
        hop_cnt = self._safe_mean(self.hop_cnt_dict.values())
        rl = self.control_packet_num / arrived if arrived else 0
        average_mac_delay = self._safe_mean(self.mac_delay)
        average_queue_length = self._safe_mean(self.queue_length_samples)
```

Print `average_queue_length`, `max_queue_length_observed`, `packet_drop_num`, `ack_timeout_num`, and `link_break_num`.

- [ ] **Step 5: Record queue samples in `Drone.feed_packet`**

Near the top of the non-sleep branch after `yield self.env.timeout(10)`, add:

```python
                self.simulator.metrics.record_queue_length(self.transmitting_queue.qsize())
```

- [ ] **Step 6: Count ACK timeout in `mac/csma_ca.py`**

In `CsmaCa.wait_ack`, when timeout occurs, increment:

```python
            self.simulator.metrics.ack_timeout_num += 1
```

- [ ] **Step 7: Run syntax check**

Run:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; python -m py_compile simulator\metrics.py entities\drone.py mac\csma_ca.py
```

Expected: command exits with code 0.

## Task 2: Urban Delivery Scenario Module

**Files:**
- Create: `scenario/__init__.py`
- Create: `scenario/urban_delivery.py`
- Modify: `simulator/simulator.py`
- Modify: `utils/config.py`

- [ ] **Step 1: Add config flags**

Append to `utils/config.py`:

```python
# ---------------- urban delivery experiment ---------------- #
ENABLE_URBAN_SCENARIO = False
BUILDING_OBSTACLE_DENSITY = "medium"  # low, medium, high
URBAN_HOTSPOT_COUNT = 3
URBAN_RANDOM_SEED = 2025
```

- [ ] **Step 2: Create `scenario/__init__.py`**

```python
"""Scenario builders for reproducible simulation experiments."""
```

- [ ] **Step 3: Create `scenario/urban_delivery.py` with building generation**

Implement:

```python
import random
from entities.obstacle import CubeObstacle
from utils import config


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
```

- [ ] **Step 4: Attach obstacles in `Simulator.__init__`**

After `self.channel = Channel(self.env)`, add:

```python
        self.obstacles = []
        if config.ENABLE_URBAN_SCENARIO:
            from scenario.urban_delivery import build_urban_obstacles
            self.obstacles = build_urban_obstacles(seed=seed)
```

- [ ] **Step 5: Run import smoke test**

Run:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; python -c "from scenario.urban_delivery import build_urban_obstacles; print(len(build_urban_obstacles()))"
```

Expected: prints a positive integer.

## Task 3: SLRF Feature Computation

**Files:**
- Create: `routing/slrf/__init__.py`
- Create: `routing/slrf/slrf.py`
- Modify: `utils/config.py`

- [ ] **Step 1: Add SLRF config weights**

Append to `utils/config.py`:

```python
# ---------------- SLRF parameters ---------------- #
SLRF_WEIGHT_LIFETIME = 0.25
SLRF_WEIGHT_LOS = 0.25
SLRF_WEIGHT_QUEUE = 0.20
SLRF_WEIGHT_LOAD = 0.15
SLRF_WEIGHT_PROGRESS = 0.15
SLRF_PREDICTION_HORIZON = 5
SLRF_PREDICTION_STEP = 0.2 * 1e6  # us
```

- [ ] **Step 2: Create `routing/slrf/__init__.py`**

```python
"""SLRF utilities and routing baselines."""
```

- [ ] **Step 3: Implement line-cuboid obstruction in `routing/slrf/slrf.py`**

Create functions:

```python
from utils import config
from utils.util_function import euclidean_distance_3d


def line_intersects_cube(p1, p2, obstacle):
    cx, cy, cz = obstacle.center
    half = [obstacle.length / 2, obstacle.width / 2, obstacle.height / 2]
    bounds = [
        (cx - half[0], cx + half[0]),
        (cy - half[1], cy + half[1]),
        (cz - half[2], cz + half[2]),
    ]
    t_min, t_max = 0.0, 1.0
    for axis in range(3):
        delta = p2[axis] - p1[axis]
        if abs(delta) < 1e-9:
            if p1[axis] < bounds[axis][0] or p1[axis] > bounds[axis][1]:
                return False
        else:
            inv = 1.0 / delta
            t1 = (bounds[axis][0] - p1[axis]) * inv
            t2 = (bounds[axis][1] - p1[axis]) * inv
            low, high = min(t1, t2), max(t1, t2)
            t_min = max(t_min, low)
            t_max = min(t_max, high)
            if t_min > t_max:
                return False
    return True
```

- [ ] **Step 4: Implement SLRF calculator**

Add:

```python
def is_obstructed(p1, p2, obstacles):
    return any(line_intersects_cube(p1, p2, obstacle) for obstacle in obstacles)


def destination_progress(current, candidate, destination):
    before = euclidean_distance_3d(current.coords, destination.coords)
    after = euclidean_distance_3d(candidate.coords, destination.coords)
    if before <= 1e-9:
        return 1.0
    return max(min((before - after) / before, 1.0), -1.0)


def normalized_queue(drone):
    return min(drone.transmitting_queue.qsize() / max(drone.max_queue_size, 1), 1.0)


def compute_slrf(simulator, current, candidate, destination):
    obstacles = getattr(simulator, "obstacles", [])
    obstructed = is_obstructed(current.coords, candidate.coords, obstacles)
    los_score = 0.0 if obstructed else 1.0
    distance = euclidean_distance_3d(current.coords, candidate.coords)
    lifetime_score = max(0.0, 1.0 - distance / max(config.SENSING_RANGE, 1))
    queue_score = 1.0 - normalized_queue(candidate)
    load_score = queue_score
    progress_score = (destination_progress(current, candidate, destination) + 1.0) / 2.0
    return (
        config.SLRF_WEIGHT_LIFETIME * lifetime_score
        + config.SLRF_WEIGHT_LOS * los_score
        + config.SLRF_WEIGHT_QUEUE * queue_score
        + config.SLRF_WEIGHT_LOAD * load_score
        + config.SLRF_WEIGHT_PROGRESS * progress_score
    )
```

- [ ] **Step 5: Run SLRF import smoke test**

Run:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; python -c "from routing.slrf.slrf import line_intersects_cube; print('ok')"
```

Expected: prints `ok`.

## Task 4: SLRF-Greedy Routing Baseline

**Files:**
- Create: `routing/slrf/slrf_greedy.py`
- Modify: `entities/drone.py`

- [ ] **Step 1: Implement `SlrfGreedy` route selector**

Create `routing/slrf/slrf_greedy.py`:

```python
import copy
from entities.packet import DataPacket, AckPacket
from routing.slrf.slrf import compute_slrf
from utils import config
from utils.util_function import euclidean_distance_3d


class SlrfGreedy:
    def __init__(self, simulator, my_drone):
        self.simulator = simulator
        self.my_drone = my_drone

    def _candidate_neighbors(self):
        candidates = []
        for drone in self.simulator.drones:
            if drone.identifier == self.my_drone.identifier:
                continue
            distance = euclidean_distance_3d(self.my_drone.coords, drone.coords)
            if distance <= config.SENSING_RANGE:
                candidates.append(drone)
        return candidates

    def next_hop_selection(self, packet):
        candidates = self._candidate_neighbors()
        if not candidates:
            return False, packet, False
        best = max(candidates, key=lambda d: compute_slrf(self.simulator, self.my_drone, d, packet.dst_drone))
        packet.next_hop_id = best.identifier
        return True, packet, False

    def packet_reception(self, packet, src_drone_id):
        from routing.dsdv.dsdv import Dsdv
        if not hasattr(self, "_delegate"):
            self._delegate = Dsdv(self.simulator, self.my_drone)
        return self._delegate.packet_reception(packet, src_drone_id)

    def check_waiting_list(self):
        while True:
            yield self.simulator.env.timeout(0.6 * 1e6)

    def penalize(self, packet):
        pass
```

Note: this first version delegates packet reception to DSDV to avoid duplicating ACK mechanics. Later phases should replace this with a shared base reception helper.

- [ ] **Step 2: Add routing config switch**

Append to `utils/config.py`:

```python
ROUTING_PROTOCOL = "dsdv"  # dsdv, slrf_greedy
```

- [ ] **Step 3: Switch routing protocol in `Drone.__init__`**

Replace:

```python
        self.routing_protocol = Dsdv(self.simulator, self)
```

with:

```python
        if config.ROUTING_PROTOCOL == "slrf_greedy":
            from routing.slrf.slrf_greedy import SlrfGreedy
            self.routing_protocol = SlrfGreedy(self.simulator, self)
        else:
            self.routing_protocol = Dsdv(self.simulator, self)
```

- [ ] **Step 4: Run import smoke test**

Run:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; python -c "from routing.slrf.slrf_greedy import SlrfGreedy; print('ok')"
```

Expected: prints `ok`.

## Task 5: CSV Result Export

**Files:**
- Create: `experiments/__init__.py`
- Create: `experiments/result_exporter.py`
- Create: `experiments/run_baseline_once.py`

- [ ] **Step 1: Create `experiments/__init__.py`**

```python
"""Experiment runners and result exporters."""
```

- [ ] **Step 2: Implement `result_exporter.py`**

```python
import csv


def summarize_metrics(simulator):
    metrics = simulator.metrics
    arrived = len(metrics.datapacket_arrived)
    generated = max(metrics.datapacket_generated_num, 1)
    mean = metrics._safe_mean
    return {
        "generated": metrics.datapacket_generated_num,
        "arrived": arrived,
        "pdr": arrived / generated * 100,
        "e2e_delay_ms": mean(metrics.deliver_time_dict.values()) / 1e3,
        "throughput_kbps": mean(metrics.throughput_dict.values()) / 1e3,
        "hop_count": mean(metrics.hop_cnt_dict.values()),
        "mac_delay_ms": mean(metrics.mac_delay),
        "avg_queue_length": mean(metrics.queue_length_samples),
        "max_queue_length": metrics.max_queue_length_observed,
        "collision_num": metrics.collision_num,
        "ack_timeout_num": metrics.ack_timeout_num,
        "packet_drop_num": metrics.packet_drop_num,
        "link_break_num": metrics.link_break_num,
    }


def export_summary(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
```

- [ ] **Step 3: Implement one-run experiment script**

Create `experiments/run_baseline_once.py`:

```python
import simpy
from utils import config
from simulator.simulator import Simulator
from experiments.result_exporter import summarize_metrics, export_summary


def run_once(seed=2025, routing_protocol="dsdv", urban=False, sim_time=5 * 1e6):
    config.ROUTING_PROTOCOL = routing_protocol
    config.ENABLE_URBAN_SCENARIO = urban
    env = simpy.Environment()
    channel_states = {i: simpy.Resource(env, capacity=1) for i in range(config.NUMBER_OF_DRONES)}
    sim = Simulator(seed=seed, env=env, channel_states=channel_states, n_drones=config.NUMBER_OF_DRONES,
                    total_simulation_time=sim_time)
    env.run(until=sim_time)
    row = summarize_metrics(sim)
    row["seed"] = seed
    row["routing_protocol"] = routing_protocol
    row["urban"] = urban
    return row


if __name__ == "__main__":
    rows = [
        run_once(seed=2025, routing_protocol="dsdv", urban=False),
        run_once(seed=2025, routing_protocol="slrf_greedy", urban=True),
    ]
    export_summary("baseline_smoke_results.csv", rows)
    for row in rows:
        print(row)
```

- [ ] **Step 4: Run smoke experiment**

Run:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; python experiments\run_baseline_once.py
```

Expected:

- Script exits with code 0.
- `baseline_smoke_results.csv` is created.
- Printed rows include `pdr`, `e2e_delay_ms`, `avg_queue_length`, and `max_queue_length`.

## Task 6: Documentation Update

**Files:**
- Modify: `docs/superpowers/specs/2026-05-23-sdn-ddqn-uav-routing-experiment-framework.md`

- [ ] **Step 1: Add Phase 1 completion note**

Append a section:

```markdown
## 第一阶段实验底座开发验收

第一阶段完成后，应先运行 `experiments/run_baseline_once.py`，确认 DSDV 与 SLRF-Greedy 都能导出基础结果。

只有当 SLRF-Greedy 在至少一个高遮挡或高负载场景中表现出相对距离路由的优势后，才进入 DDQN 开发阶段。
```

- [ ] **Step 2: Check docs for incomplete markers**

Run:

```powershell
rg -n "待补|未定|占位" docs\superpowers
```

Expected: no output.

## Self-Review Checklist

- Spec coverage:
  - Metrics stability: Task 1.
  - Urban obstacles: Task 2.
  - SLRF features: Task 3.
  - Non-learning SLRF baseline: Task 4.
  - Result export: Task 5.
  - Experiment framework alignment: Task 6.
- Excluded by design:
  - DDQN training implementation.
  - SDN control outage model.
  - Multi-seed batch runner.
  - Plot generation.
  - OpenFlow, multi-controller, real map import, energy co-optimization.
- Next plan after this one:
  - `sdn-ddqn-routing-training.md`, only after Phase 1 validates useful SLRF signal.
