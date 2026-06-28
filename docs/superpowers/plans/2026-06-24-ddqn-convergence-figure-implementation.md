# DDQN Convergence Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a reproducible three-panel convergence figure from five-seed DDQN training, separate training rewards from no-exploration evaluation PDR, and report quantitative convergence episodes.

**Architecture:** Extend `graphsim/train_ddqn.py` into a configurable multi-algorithm experiment runner that writes separate training and evaluation CSV files. Put epsilon scheduling and convergence calculations in a small analysis module with unit tests. Replace the existing single-panel PDR plot with a three-panel plotting script that only reads measured CSV records.

**Tech Stack:** Python 3, PyTorch, pandas, NumPy, matplotlib, unittest.

---

### Task 1: Add training schedule and convergence analysis utilities

**Files:**
- Create: `graphsim/convergence.py`
- Create: `tests/test_graphsim_convergence.py`

- [ ] **Step 1: Write failing tests**

Test that:

```python
epsilon_at(episode=0, episodes=100, start=0.9, end=0.05, decay_ratio=0.7) == 0.9
epsilon_at(episode=70, episodes=100, start=0.9, end=0.05, decay_ratio=0.7) == 0.05
epsilon_at(episode=100, episodes=100, start=0.9, end=0.05, decay_ratio=0.7) == 0.05
```

Test that `convergence_metrics()` returns finite `e90_episode` and `estable_episode` for a synthetic rising-then-flat reward curve, and returns `NaN` for `estable_episode` when the curve never stabilizes.

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
python -m unittest tests.test_graphsim_convergence -v
```

Expected: import failure because `graphsim.convergence` does not exist.

- [ ] **Step 3: Implement the minimal utility module**

Implement:

```python
def epsilon_at(episode, episodes, start=0.9, end=0.05, decay_ratio=0.7): ...
def smooth(values, window=50): ...
def convergence_metrics(episodes, rewards, stable_tail=200, e90_hold=20,
                        stable_window=50, tolerance_ratio=0.03,
                        min_tolerance=0.05, slope_tolerance=1e-3): ...
```

- [ ] **Step 4: Run tests and verify GREEN**

Run the same unittest command and require all tests to pass.

### Task 2: Add algorithm variants and structured experiment logs

**Files:**
- Modify: `graphsim/ddqn.py`
- Modify: `graphsim/train_ddqn.py`
- Create: `tests/test_graphsim_training_protocol.py`

- [ ] **Step 1: Write failing tests**

Test that:

- DQN target calculation uses target-network maximum;
- DDQN target calculation uses online-network selection and target-network evaluation;
- agent training statistics expose reward transition count and reward sum;
- the runner writes the required training/evaluation CSV columns;
- evaluation runs with `training=False`, `epsilon=0`, and does not grow replay memory.

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
python -m unittest tests.test_graphsim_training_protocol -v
```

Expected: failures for missing algorithm mode, training statistics, and experiment runner API.

- [ ] **Step 3: Implement minimal training protocol**

Add `double_q` and `grad_clip` configuration to `DDQNAgent`. Record emitted transition rewards so each episode can report `avg_step_reward`.

Refactor `train_ddqn.py` to:

- support `dqn`, `ddqn`, and `ddqn_slrf`;
- use feature masks rather than SLRF hard action gates;
- start every run from a new network;
- use five training seeds;
- evaluate every 20 episodes on five non-training seeds;
- write `graphsim/ddqn_convergence_train.csv`;
- write `graphsim/ddqn_convergence_eval.csv`;
- save one final main-method model without overwriting during tests.

- [ ] **Step 4: Run tests and verify GREEN**

Run the training protocol tests and the existing graphsim tests.

### Task 3: Build the three-panel journal figure

**Files:**
- Create: `graphsim/plot_convergence.py`
- Create: `tests/test_graphsim_convergence_plot.py`
- Modify: `graphsim/make_figures.py`

- [ ] **Step 1: Write failing plotting test**

Create small temporary train/eval CSV fixtures and assert that `build_figure()`:

- creates exactly three axes;
- labels panels as average step reward, independent evaluation PDR, and epsilon;
- writes PNG, SVG, PDF, and TIFF files;
- contains no error-bar collection.

- [ ] **Step 2: Run plotting test and verify RED**

Run:

```powershell
python -m unittest tests.test_graphsim_convergence_plot -v
```

Expected: import failure because `graphsim.plot_convergence` does not exist.

- [ ] **Step 3: Implement the plotting module**

Plot five-seed means with 50-episode smoothing for reward. Plot only measured evaluation points. Add vertical markers for DDQN-SLRF `E90`, `Estable`, and epsilon-decay completion. Do not draw confidence bands or error bars.

- [ ] **Step 4: Run plotting test and verify GREEN**

Run the plotting test and confirm all four formats are non-empty.

### Task 4: Run a smoke experiment and verify the complete data path

**Files:**
- Generated: `graphsim/ddqn_convergence_train_smoke.csv`
- Generated: `graphsim/ddqn_convergence_eval_smoke.csv`
- Generated: `figures/fig_drl_convergence_three_panel_smoke.*`

- [ ] **Step 1: Run a short smoke training**

```powershell
python -m graphsim.train_ddqn --episodes 20 --train-seeds 2025 --eval-seeds 9001 --algorithms dqn ddqn ddqn_slrf --eval-every 10 --updates 2 --output-prefix graphsim/ddqn_convergence_smoke --no-save-model
```

Expected: 60 training rows and 6 evaluation rows.

- [ ] **Step 2: Generate the smoke figure**

```powershell
python -m graphsim.plot_convergence --train-csv graphsim/ddqn_convergence_smoke_train.csv --eval-csv graphsim/ddqn_convergence_smoke_eval.csv --output figures/fig_drl_convergence_three_panel_smoke
```

- [ ] **Step 3: Run focused regression tests**

```powershell
python -m unittest tests.test_graphsim_convergence tests.test_graphsim_training_protocol tests.test_graphsim_convergence_plot -v
```

- [ ] **Step 4: Inspect generated CSV and figure**

Verify:

- no pretrained weights were loaded;
- training and evaluation rows are separate;
- epsilon starts at 0.9 and reaches 0.05 at 70% of training;
- evaluation does not alter replay size;
- the figure has three readable panels and no error bars.

### Task 5: Run the final five-seed experiment

**Files:**
- Generated: `graphsim/ddqn_convergence_train.csv`
- Generated: `graphsim/ddqn_convergence_eval.csv`
- Generated: `graphsim/ddqn_convergence_summary.csv`
- Generated: `figures/fig_drl_convergence_three_panel.*`

- [ ] **Step 1: Run final training**

```powershell
python -m graphsim.train_ddqn --episodes 2000 --train-seeds 2025 2026 2027 2028 2029 --eval-seeds 9001 9002 9003 9004 9005 --algorithms dqn ddqn ddqn_slrf --eval-every 20 --updates 30 --output-prefix graphsim/ddqn_convergence
```

- [ ] **Step 2: Generate final figure and summary**

```powershell
python -m graphsim.plot_convergence --train-csv graphsim/ddqn_convergence_train.csv --eval-csv graphsim/ddqn_convergence_eval.csv --output figures/fig_drl_convergence_three_panel --summary-csv graphsim/ddqn_convergence_summary.csv
```

- [ ] **Step 3: Verify final evidence**

Run focused tests again, inspect CSV row counts, and visually inspect the PNG. If `Estable` is missing, extend training rather than changing the criterion or plot scale.
