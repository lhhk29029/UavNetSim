"""Train the DDQN router and evaluate against GPSR/OLSR/AODV.

Mirrors train_drl's cross-regime sampling, but learns by DDQN (experience replay,
target network, double-Q). Saves graphsim/ddqn_policy.pt and a dense convergence
log graphsim/_ddqn_convergence.csv.
"""
import argparse
import csv
import random
import statistics as st
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet
from graphsim.ddqn import DDQNAgent
from graphsim.baselines import GPSRRouter, OLSRRouter, AODVRouter
from graphsim.convergence import epsilon_at

N = 60
BASE = dict(sim_time=120.0, break_loss_prob=0.35)
TRAIN_RATES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TRAIN_PG2B = [0.03, 0.05, 0.08, 0.12, 0.18, 0.25]
EVAL_REGIMES = [(0.4, 0.05), (0.5, 0.15)]
EVAL_SEEDS = [9001, 9002, 9003]
CONV_REGIME = (0.4, 0.08)
CONV_EVERY = 5
CONV_SEEDS = [9001, 9002, 9003]
NO_SLRF_MASK = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]

TRAIN_FIELDS = [
    "algorithm", "seed", "episode", "total_reward", "step_count",
    "avg_step_reward", "mean_loss", "epsilon", "learning_rate",
    "replay_size", "train_pdr", "train_delay", "train_hops",
    "train_max_queue",
]
EVAL_FIELDS = [
    "algorithm", "seed", "episode", "eval_seed_count", "eval_pdr",
    "eval_delay", "eval_hops", "eval_max_queue", "replay_size_before",
    "replay_size_after",
]


@dataclass(frozen=True)
class ExperimentResult:
    train_csv: Path
    eval_csv: Path


def env_for(rate, pg2b, seed):
    return GraphEnv(N, seed=seed, packet_rate=rate, topo_kwargs={"ge_p_g2b": pg2b}, **BASE)


def eval_pdr(maker, rate, pg2b, seeds=EVAL_SEEDS):
    return st.mean([env_for(rate, pg2b, s).run(maker())["pdr"] for s in seeds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--target-sync", type=int, default=8)   # episodes
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hop-cost", type=float, default=0.05)
    ap.add_argument("--w-queue", type=float, default=0.0)
    ap.add_argument("--out", default="graphsim/ddqn_policy.pt")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    online, target = PolicyNet(), PolicyNet()
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=args.lr)
    agent = DDQNAgent(online, target, training=True, eps=0.3)
    agent.hop_cost = args.hop_cost
    agent.w_queue = args.w_queue

    cr, cp = CONV_REGIME
    conv, log = [], []
    eps0, eps1 = 0.3, 0.05
    for ep in range(1, args.episodes + 1):
        agent.eps = eps1 + (eps0 - eps1) * max(0.0, 1 - ep / (0.7 * args.episodes))
        rate = random.choice(TRAIN_RATES); pg2b = random.choice(TRAIN_PG2B)
        seed = random.randint(1, 10_000_000)
        agent.training = True
        agent.pending.clear()
        env = env_for(rate, pg2b, seed); env.hook = agent
        env.run(agent)
        agent.flush_pending()
        loss = 0.0
        for _ in range(args.updates):
            loss = agent.train_step(opt, args.batch)
        if ep % args.target_sync == 0:
            agent.sync_target()
        if ep == 1 or ep % CONV_EVERY == 0:
            ev = DDQNAgent(online, target, training=False, eps=0.0)
            pdr = st.mean([env_for(cr, cp, s).run(ev)["pdr"] for s in CONV_SEEDS])
            conv.append((ep, pdr))
        if ep % args.eval_every == 0 or ep == 1:
            ev = DDQNAgent(online, target, training=False, eps=0.0)
            line = "[ep %4d] eps=%.2f loss=%.3f replay=%d" % (ep, agent.eps, loss, len(agent.replay))
            for (rt, pg) in EVAL_REGIMES:
                d = eval_pdr(lambda: DDQNAgent(online, target, training=False, eps=0.0), rt, pg)
                g = eval_pdr(lambda: GPSRRouter(), rt, pg)
                a = eval_pdr(lambda: AODVRouter(), rt, pg)
                line += " | (%.1f,%.2f) ddqn=%.1f gpsr=%.1f aodv=%.1f" % (rt, pg, d, g, a)
            print(line, flush=True); log.append(line)

    torch.save(online.state_dict(), args.out)
    print("saved ->", args.out)
    g = eval_pdr(lambda: GPSRRouter(), cr, cp, CONV_SEEDS)
    a = eval_pdr(lambda: AODVRouter(), cr, cp, CONV_SEEDS)
    with open("graphsim/_ddqn_convergence.csv", "w", encoding="utf-8") as f:
        f.write("ep,ddqn_pdr\n")
        for ep, p in conv:
            f.write("%d,%.3f\n" % (ep, p))
        f.write("# gpsr=%.3f aodv=%.3f regime=%s/%s\n" % (g, a, cr, cp))
    with open("graphsim/_ddqn_train_out.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + f"\nsaved -> {args.out}\n")


def experiment_env_for(rate, pg2b, seed, sim_time=120.0):
    base = dict(BASE)
    base["sim_time"] = sim_time
    return GraphEnv(
        N,
        seed=seed,
        packet_rate=rate,
        topo_kwargs={"ge_p_g2b": pg2b},
        **base,
    )


def algorithm_config(name):
    if name == "dqn":
        return {"double_q": False, "feat_mask": NO_SLRF_MASK}
    if name == "ddqn":
        return {"double_q": True, "feat_mask": NO_SLRF_MASK}
    if name == "ddqn_slrf":
        return {"double_q": True, "feat_mask": None}
    raise ValueError(f"unsupported algorithm: {name}")


def make_experiment_agent(name, online, target, training, epsilon):
    config = algorithm_config(name)
    return DDQNAgent(
        online,
        target,
        training=training,
        eps=epsilon,
        feat_mask=config["feat_mask"],
        double_q=config["double_q"],
        grad_clip=5.0,
    )


def evaluate_experiment(algorithm, online, target, seeds, sim_time):
    metrics = []
    for seed in seeds:
        evaluator = make_experiment_agent(
            algorithm, online, target, training=False, epsilon=0.0
        )
        metrics.append(
            experiment_env_for(0.4, 0.08, seed, sim_time).run(evaluator)
        )
    return {
        key: float(np.mean([row[key] for row in metrics]))
        for key in ("pdr", "delay", "hops", "max_queue")
    }


def _write_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(
    episodes=2000,
    train_seeds=(2025, 2026, 2027, 2028, 2029),
    eval_seeds=(9001, 9002, 9003, 9004, 9005),
    algorithms=("dqn", "ddqn", "ddqn_slrf"),
    eval_every=20,
    updates=30,
    batch=128,
    learning_rate=5e-4,
    target_sync=10,
    sim_time=120.0,
    eval_sim_time=None,
    output_prefix=Path("graphsim/ddqn_convergence"),
    save_model=True,
):
    output_prefix = Path(output_prefix)
    eval_sim_time = sim_time if eval_sim_time is None else eval_sim_time
    train_rows = []
    eval_rows = []

    for algorithm in algorithms:
        for seed_index, seed in enumerate(train_seeds):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            online = PolicyNet()
            target = PolicyNet()
            target.load_state_dict(online.state_dict())
            optimizer = torch.optim.Adam(online.parameters(), lr=learning_rate)
            agent = make_experiment_agent(
                algorithm, online, target, training=True, epsilon=0.9
            )

            for episode_index in range(episodes):
                episode = episode_index + 1
                agent.eps = epsilon_at(episode_index, episodes)
                agent.training = True
                agent.pending.clear()
                agent.drain_episode_stats()

                rate = random.choice(TRAIN_RATES)
                pg2b = random.choice(TRAIN_PG2B)
                env_seed = random.randint(1, 10_000_000)
                env = experiment_env_for(rate, pg2b, env_seed, sim_time)
                env.hook = agent
                train_metrics = env.run(agent)
                agent.flush_pending()
                reward_stats = agent.drain_episode_stats()

                losses = []
                for _ in range(updates):
                    loss = agent.train_step(optimizer, batch)
                    if loss:
                        losses.append(loss)
                if episode % target_sync == 0:
                    agent.sync_target()

                transition_count = reward_stats["transition_count"]
                train_rows.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "episode": episode,
                    "total_reward": reward_stats["reward_sum"],
                    "step_count": transition_count,
                    "avg_step_reward": (
                        reward_stats["reward_sum"] / transition_count
                        if transition_count else 0.0
                    ),
                    "mean_loss": float(np.mean(losses)) if losses else 0.0,
                    "epsilon": agent.eps,
                    "learning_rate": learning_rate,
                    "replay_size": len(agent.replay),
                    "train_pdr": train_metrics["pdr"],
                    "train_delay": train_metrics["delay"],
                    "train_hops": train_metrics["hops"],
                    "train_max_queue": train_metrics["max_queue"],
                })

                if episode == 1 or episode % eval_every == 0:
                    replay_before = len(agent.replay)
                    eval_metrics = evaluate_experiment(
                        algorithm, online, target, eval_seeds, eval_sim_time
                    )
                    replay_after = len(agent.replay)
                    eval_rows.append({
                        "algorithm": algorithm,
                        "seed": seed,
                        "episode": episode,
                        "eval_seed_count": len(eval_seeds),
                        "eval_pdr": eval_metrics["pdr"],
                        "eval_delay": eval_metrics["delay"],
                        "eval_hops": eval_metrics["hops"],
                        "eval_max_queue": eval_metrics["max_queue"],
                        "replay_size_before": replay_before,
                        "replay_size_after": replay_after,
                    })

            if save_model and algorithm == "ddqn_slrf" and seed_index == 0:
                model_path = output_prefix.with_name(output_prefix.name + "_model.pt")
                torch.save(online.state_dict(), model_path)

    train_csv = output_prefix.with_name(output_prefix.name + "_train.csv")
    eval_csv = output_prefix.with_name(output_prefix.name + "_eval.csv")
    _write_rows(train_csv, TRAIN_FIELDS, train_rows)
    _write_rows(eval_csv, EVAL_FIELDS, eval_rows)
    return ExperimentResult(train_csv=train_csv, eval_csv=eval_csv)


def convergence_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--train-seeds", type=int, nargs="+",
                        default=[2025, 2026, 2027, 2028, 2029])
    parser.add_argument("--eval-seeds", type=int, nargs="+",
                        default=[9001, 9002, 9003, 9004, 9005])
    parser.add_argument("--algorithms", nargs="+",
                        default=["dqn", "ddqn", "ddqn_slrf"])
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--target-sync", type=int, default=10)
    parser.add_argument("--sim-time", type=float, default=120.0)
    parser.add_argument("--eval-sim-time", type=float)
    parser.add_argument("--output-prefix", type=Path,
                        default=Path("graphsim/ddqn_convergence"))
    parser.add_argument("--no-save-model", action="store_true")
    args = parser.parse_args()
    result = run_experiment(
        episodes=args.episodes,
        train_seeds=args.train_seeds,
        eval_seeds=args.eval_seeds,
        algorithms=args.algorithms,
        eval_every=args.eval_every,
        updates=args.updates,
        batch=args.batch,
        learning_rate=args.lr,
        target_sync=args.target_sync,
        sim_time=args.sim_time,
        eval_sim_time=args.eval_sim_time,
        output_prefix=args.output_prefix,
        save_model=not args.no_save_model,
    )
    print(f"train_csv={result.train_csv}")
    print(f"eval_csv={result.eval_csv}")


if __name__ == "__main__":
    convergence_main()
