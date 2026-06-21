"""TransitionDataset — tensors + minibatching + a held-out split for M2 metrics."""

from __future__ import annotations

import numpy as np
import torch


class TransitionDataset:
    """Holds (obs, action, next_obs, reward, done) as tensors on a device.

    ``split(holdout_frac)`` returns (train, val) datasets so we can report
    *held-out* next-state / reward / done error — the honest measure of whether
    the synthetic environment is faithful enough to roll out in.
    """

    def __init__(self, data: dict, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.obs = torch.as_tensor(data["obs"], dtype=torch.float32, device=self.device)
        self.action = torch.as_tensor(data["action"], dtype=torch.long, device=self.device)
        self.next_obs = torch.as_tensor(data["next_obs"], dtype=torch.float32, device=self.device)
        self.reward = torch.as_tensor(data["reward"], dtype=torch.float32, device=self.device)
        self.done = torch.as_tensor(data["done"], dtype=torch.float32, device=self.device)
        self.n = self.obs.shape[0]
        self.obs_dim = self.obs.shape[1]

    def __len__(self) -> int:
        return self.n

    def split(self, holdout_frac: float, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(self.n, generator=g)
        n_val = int(self.n * holdout_frac)
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        return self._subset(train_idx), self._subset(val_idx)

    def _subset(self, idx) -> "TransitionDataset":
        idx = idx.to(self.obs.device)
        sub = TransitionDataset.__new__(TransitionDataset)
        sub.device = self.device
        sub.obs = self.obs[idx]
        sub.action = self.action[idx]
        sub.next_obs = self.next_obs[idx]
        sub.reward = self.reward[idx]
        sub.done = self.done[idx]
        sub.n = sub.obs.shape[0]
        sub.obs_dim = self.obs_dim
        return sub

    def batches(self, batch_size: int, shuffle: bool = True, seed: int | None = None):
        if shuffle:
            g = torch.Generator().manual_seed(seed) if seed is not None else None
            perm = torch.randperm(self.n, generator=g).to(self.obs.device)
        else:
            perm = torch.arange(self.n, device=self.obs.device)
        for i in range(0, self.n, batch_size):
            idx = perm[i : i + batch_size]
            yield (
                self.obs[idx],
                self.action[idx],
                self.next_obs[idx],
                self.reward[idx],
                self.done[idx],
            )

    def sample_obs(self, n: int, seed: int | None = None) -> torch.Tensor:
        """Random observations — used to seed imagination rollouts."""
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        idx = torch.randint(0, self.n, (n,), generator=g)
        return self.obs[idx.to(self.obs.device)]
