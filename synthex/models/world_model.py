"""Stage 3 / M2 — the world model (the *synthetic* environment).

Two variants, sharing one rollout interface so the agent and the ImaginedEnv
don't care which is in use:

ObservationWorldModel   predicts the next observation directly (residual).
                        Simple to debug; this is the baseline (M2-M4).

LatentWorldModel        predicts in a learned embedding space, JEPA / LeWM style
                        (online encoder + EMA target encoder + latent predictor).
                        The "interesting research variant" for the M5 ablation.

Both carry a reward head and a done head — the one addition the spec calls for on
top of the encoder->predictor skeleton.

Shared rollout interface (used by ImaginedEnv / PPO)
----------------------------------------------------
    state_kind   "obs" | "latent"  — what the agent observes
    state_dim    int                — dimensionality of that state
    obs_to_state(obs)               -> agent-facing state tensor
    rollout_step(state, action_idx) -> (next_state, reward, done_prob)
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(sizes: list[int], act=nn.ReLU, out_act=None) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)


def onehot_actions(action_idx: torch.Tensor, n_actions: int) -> torch.Tensor:
    return F.one_hot(action_idx.long(), num_classes=n_actions).float()


class ObservationWorldModel(nn.Module):
    state_kind = "obs"

    def __init__(self, obs_dim: int, n_actions: int, cfg):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.state_dim = obs_dim
        h = cfg.hidden_dim
        trunk_sizes = [obs_dim + n_actions] + [h] * cfg.n_layers
        self.trunk = mlp(trunk_sizes, out_act=nn.ReLU)
        self.delta_head = nn.Linear(h, obs_dim)
        self.reward_head = nn.Linear(h, 1)
        self.done_head = nn.Linear(h, 1)

    def forward(self, obs: torch.Tensor, action_idx: torch.Tensor):
        a = onehot_actions(action_idx, self.n_actions)
        z = self.trunk(torch.cat([obs, a], dim=-1))
        next_obs = obs + self.delta_head(z)          # residual prediction
        reward = self.reward_head(z).squeeze(-1)
        done_logit = self.done_head(z).squeeze(-1)
        return next_obs, reward, done_logit

    # -- shared rollout interface --
    def obs_to_state(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    @torch.no_grad()
    def rollout_step(self, state: torch.Tensor, action_idx: torch.Tensor):
        next_obs, reward, done_logit = self.forward(state, action_idx)
        return next_obs, reward, torch.sigmoid(done_logit)


class LatentWorldModel(nn.Module):
    state_kind = "latent"

    def __init__(self, obs_dim: int, n_actions: int, cfg):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.latent_dim = cfg.latent_dim
        self.state_dim = cfg.latent_dim
        self.ema_decay = cfg.ema_decay
        h = cfg.hidden_dim
        d = cfg.latent_dim

        enc_sizes = [obs_dim] + [h] * cfg.n_layers + [d]
        self.encoder = mlp(enc_sizes)
        # EMA target encoder provides stop-gradient prediction targets (BYOL-style),
        # which — together with the variance/covariance regularizer — stops the
        # representation from collapsing to a constant.
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = mlp([d + n_actions] + [h] * cfg.n_layers + [d])
        self.reward_head = mlp([d + n_actions, h, 1])
        self.done_head = mlp([d + n_actions, h, 1])

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    @torch.no_grad()
    def encode_target(self, obs: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(obs)

    def predict(self, z: torch.Tensor, action_idx: torch.Tensor):
        a = onehot_actions(action_idx, self.n_actions)
        za = torch.cat([z, a], dim=-1)
        z_next = z + self.predictor(za)              # residual in latent space
        reward = self.reward_head(za).squeeze(-1)
        done_logit = self.done_head(za).squeeze(-1)
        return z_next, reward, done_logit

    def forward(self, obs: torch.Tensor, action_idx: torch.Tensor, next_obs: torch.Tensor):
        z = self.encode(obs)
        z_next_pred, reward, done_logit = self.predict(z, action_idx)
        z_target = self.encode_target(next_obs)      # stop-grad target
        return {
            "z": z,
            "z_next_pred": z_next_pred,
            "z_target": z_target,
            "reward": reward,
            "done_logit": done_logit,
        }

    @torch.no_grad()
    def update_target(self):
        d = self.ema_decay
        for pt, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.mul_(d).add_(p, alpha=1 - d)

    # -- shared rollout interface --
    @torch.no_grad()
    def obs_to_state(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encode(obs)

    @torch.no_grad()
    def rollout_step(self, state: torch.Tensor, action_idx: torch.Tensor):
        z_next, reward, done_logit = self.predict(state, action_idx)
        return z_next, reward, torch.sigmoid(done_logit)


def build_world_model(obs_dim: int, n_actions: int, cfg) -> nn.Module:
    if cfg.kind == "obs":
        return ObservationWorldModel(obs_dim, n_actions, cfg)
    if cfg.kind == "latent":
        return LatentWorldModel(obs_dim, n_actions, cfg)
    raise ValueError(f"unknown world-model kind: {cfg.kind!r}")
