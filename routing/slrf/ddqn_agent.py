from pathlib import Path

import numpy as np
import torch
from torch import nn


class DdqnQNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Linear(96, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DdqnSlrfAgent:
    def __init__(self, state_dim, action_dim, model_path=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model = DdqnQNet(state_dim, action_dim)
        self.model.eval()
        self.loaded = False
        if model_path is not None:
            self.load(model_path)

    def load(self, model_path):
        path = Path(model_path)
        if not path.exists():
            return False
        state = torch.load(path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()
        self.loaded = True
        return True

    def select_action(self, state, mask):
        valid = [idx for idx, enabled in enumerate(mask) if enabled]
        if not valid:
            return None
        with torch.no_grad():
            state_tensor = torch.tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
            q_values = self.model(state_tensor).squeeze(0).numpy()
        masked_q = np.full(self.action_dim, -np.inf, dtype=np.float32)
        for idx in valid:
            masked_q[idx] = q_values[idx]
        return int(np.argmax(masked_q))
