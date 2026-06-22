"""Stage 4 / M3 — roll the world model out as a synthetic environment.

ImaginedEnv exposes the *same* Gym-like interface as the real GridWorld, so the
PPO code is byte-for-byte identical whether it trains in reality or in
imagination — which is the whole conceptual point: imagination is just another
environment.

reset() samples a seed state (the real start, a real dataset state, or a mix),
and step() advances it purely through the world model's predictions. The agent
never touches the real environment here.

Two compounding-error controls, both from the spec:
  * a short ``horizon`` before re-seeding from a real state, and
  * optional ``snap`` (observation models only): project the predicted
    observation back onto a valid one-hot grid state so prediction noise can't
    accumulate. Turning snap *off* and lengthening the horizon is exactly how
    the M5 ablation surfaces the "looks great in imagination, collapses in
    reality" failure mode.
"""

from __future__ import annotations

import numpy as np
import torch

from synthex.envs.gridworld import AGENT_CH


class ImaginedEnv:
    def __init__(self, world_model, seed_pool, start_obs, cfg_imag,
                 grid_size, n_channels, n_actions, snappable, device, seed: int = 0):
        self.wm = world_model
        self.state_kind = world_model.state_kind
        self.state_dim = world_model.state_dim
        self.obs_dim = self.state_dim          # what the agent sees
        self.n_actions = n_actions
        self.cfg = cfg_imag
        self.horizon = cfg_imag.horizon
        # snapping is only valid for snappable envs (full-obs, single dynamic channel);
        # under partial observability the model must generate the whole next obs
        self.snap = bool(cfg_imag.snap and self.state_kind == "obs" and snappable)
        self.size = grid_size
        self.n_channels = n_channels
        self.device = device
        self._rng = np.random.default_rng(seed)

        self.seed_pool = seed_pool.to(device)              # [M, obs_dim] real observations
        self.start_obs = None if start_obs is None else start_obs.to(device).reshape(1, -1)

        self._cur_obs = None      # obs-kind: current full observation [1, obs_dim]
        self._static = None       # obs-kind: seed's non-agent channels [1, C, H, W]
        self._cur_state = None    # latent-kind: current latent [1, latent_dim]
        self.t = 0

    # ------------------------------------------------------------------ seeding
    def _pick_seed_obs(self) -> torch.Tensor:
        strat = self.cfg.seed_strategy
        use_start = (
            self.start_obs is not None
            and (strat == "start" or (strat == "mixed" and self._rng.random() < self.cfg.start_frac))
        )
        if use_start:
            return self.start_obs.clone()
        idx = int(self._rng.integers(self.seed_pool.shape[0]))
        return self.seed_pool[idx : idx + 1].clone()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        seed_obs = self._pick_seed_obs()
        self.t = 0

        if self.state_kind == "obs":
            self._cur_obs = seed_obs
            if self.snap:
                static = seed_obs.reshape(1, self.n_channels, self.size, self.size).clone()
                static[:, AGENT_CH] = 0.0   # everything except the agent channel is static
                self._static = static
            state = self._cur_obs
        else:
            self._cur_state = self.wm.obs_to_state(seed_obs)
            state = self._cur_state

        return state.squeeze(0).cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------ snapping
    def _snap_obs(self, obs_pred: torch.Tensor) -> torch.Tensor:
        hw = self.size * self.size
        a0 = AGENT_CH * hw                       # agent channel is first; flat offset 0
        agent_slice = obs_pred.reshape(-1)[a0 : a0 + hw]
        cell = int(agent_slice.argmax().item())
        snapped = self._static.reshape(1, -1).clone()   # static channels; agent channel is zeroed
        snapped[0, a0 + cell] = 1.0
        return snapped

    # ------------------------------------------------------------------ gymapi
    def step(self, action: int):
        a = torch.as_tensor([int(action)], device=self.device)

        if self.state_kind == "obs":
            next_obs, reward, done_prob = self.wm.rollout_step(self._cur_obs, a)
            if self.snap:
                next_obs = self._snap_obs(next_obs)
            self._cur_obs = next_obs
            state = next_obs
        else:
            next_z, reward, done_prob = self.wm.rollout_step(self._cur_state, a)
            self._cur_state = next_z
            state = next_z

        reward = float(reward.item())
        model_done = bool(done_prob.item() > 0.5)
        self.t += 1
        truncated = (not model_done) and self.t >= self.horizon
        done = model_done or truncated
        # "imagined success": the model thinks this episode ended at the goal.
        info = {"success": bool(model_done and reward > 0.5), "truncated": bool(truncated)}

        return state.squeeze(0).cpu().numpy().astype(np.float32), reward, done, info
