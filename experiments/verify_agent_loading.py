"""Diagnostic: does the trained DDQN/DQN-SLRF model actually load and get used at inference?

Run:  python -m experiments.verify_agent_loading

This script does NOT modify any production code. It only constructs the real
DdqnSlrfAgent exactly as DdqnSlrf/DqnSlrf do, and reports whether .loaded is True.
"""
import traceback
from pathlib import Path

import numpy as np

from routing.slrf.ddqn_agent import DdqnSlrfAgent
from routing.slrf.ddqn_state import DEFAULT_TOP_K, FEATURES_PER_CANDIDATE


def report(name, model_filename):
    root = Path(__file__).resolve().parents[1]
    model_path = root / model_filename
    state_dim = DEFAULT_TOP_K * FEATURES_PER_CANDIDATE + 1
    print(f"\n=== {name} ===")
    print(f"model path        : {model_path}")
    print(f"model file exists : {model_path.exists()}")
    print(f"expected state_dim: {state_dim} (top_k={DEFAULT_TOP_K} x feat={FEATURES_PER_CANDIDATE} + 1)")
    try:
        agent = DdqnSlrfAgent(state_dim=state_dim, action_dim=DEFAULT_TOP_K, model_path=model_path)
        print(f"agent.loaded      : {agent.loaded}")
        if agent.loaded:
            action = agent.select_action(np.zeros(state_dim, dtype=np.float32), [True] * DEFAULT_TOP_K)
            print(f"sample action     : {action}  -> RL path is ACTIVE")
    except Exception:
        print("LOAD RAISED AN EXCEPTION (agent construction failed):")
        traceback.print_exc()


if __name__ == "__main__":
    report("DDQN-SLRF", "minimal_ddqn_model.pt")
    report("DQN-SLRF", "minimal_dqn_slrf_model.pt")
