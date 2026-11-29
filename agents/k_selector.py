"""DQN over the ordered horizons supported by a frozen TeLAWM."""

from copy import deepcopy
import os
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F


class KSelector:
    def __init__(self, cfg, k_values, device, h_dim=None, activation=nn.GELU):
        self.cfg = cfg
        self.device = device

        self.obs_dim = cfg.obs_shape[-1]
        self.k_values = list(k_values)

        #### Hyperparameters ####
        self.h_dim = cfg.online["h_dim"] if h_dim is None else h_dim
        self.target_update_freq = cfg.online["target_update_freq"]

        self.dqn = nn.Sequential(
            nn.Linear(2 * self.obs_dim, self.h_dim, device=device),
            activation(),
            nn.Linear(self.h_dim, self.h_dim, device=device),
            activation(),
            nn.Linear(self.h_dim, len(self.k_values), device=device),
        )
        self.optimizer = torch.optim.Adam(self.dqn.parameters(), lr=cfg.online["lr"])
        self.target = deepcopy(self.dqn).requires_grad_(False)

        self.updates = 0

    @torch.no_grad()
    def select(self, x, epsilon=0.0):
        """Return the index of a horizon in k_values."""
        if epsilon and random.random() < epsilon:
            return random.randrange(len(self.k_values))
        return self.dqn(x.to(self.device)).argmax().item()

    def update(self, batch):
        batch = batch.to(self.device)
        with torch.no_grad():
            next_q = self.target(batch["next_x"]).max(dim=-1).values
            # Gamma is one, so the interval length does not scale the bootstrap.
            target = batch["reward"] + torch.where(batch["terminal"], 0.0, next_q)
        q_taken = self.dqn(batch["x"]).gather(1, batch["k_index"][:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q_taken, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update_freq == 0:
            self.target.load_state_dict(self.dqn.state_dict())
        return dict(td_loss=loss.item(), mean_q_taken=q_taken.detach().mean().item())

    def save(self, path, subgoal_steps):
        path = Path(path)
        temp_path = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(dict(online=self.dqn.state_dict(), k_values=self.k_values,
                        hidden_dim=self.h_dim, activation=type(self.dqn[1]).__name__,
                        subgoal_steps=subgoal_steps), temp_path)
        temp_path.replace(path)

    @classmethod
    def load(cls, path, cfg, device):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        # Checkpoints from before GELU used ReLU and did not store the activation.
        activation = {"GELU": nn.GELU, "ReLU": nn.ReLU}[checkpoint.get("activation", "ReLU")]
        selector = cls(cfg, checkpoint["k_values"], device, h_dim=checkpoint["hidden_dim"], activation=activation)
        selector.dqn.load_state_dict(checkpoint["online"])
        selector.target.load_state_dict(checkpoint["online"])
        return selector, checkpoint["subgoal_steps"]
