"""A compact, self-contained PPO (Stage 4-5 / M3-M4).

Deliberately small and dependency-free so the imagination loop, the
warm-start->transfer loop, and per-interaction accounting are all under our
control. It operates on any object exposing the Gym-like ``reset``/``step``
contract, so the real GridWorld and the ImaginedEnv are interchangeable.

``train_until(env, budget, eval_fn, eval_every)`` is the workhorse used by every
experiment: it trains until a real-interaction budget is spent, periodically
calling ``eval_fn`` to record (interactions, success) for the headline plot.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from synthex.models.world_model import mlp


class PolicyValueNet(nn.Module):
    def __init__(self, input_dim: int, n_actions: int, cfg):
        super().__init__()
        h = cfg.hidden_dim
        self.trunk = mlp([input_dim] + [h] * cfg.n_layers, out_act=nn.Tanh)
        self.pi = nn.Linear(h, n_actions)
        self.v = nn.Linear(h, 1)

    def forward(self, x: torch.Tensor):
        z = self.trunk(x)
        return self.pi(z), self.v(z).squeeze(-1)


class PPO:
    def __init__(self, input_dim: int, n_actions: int, cfg, device, seed: int | None = None):
        self.cfg = cfg
        self.device = device
        self.n_actions = n_actions
        self.input_dim = input_dim
        if seed is not None:
            torch.manual_seed(seed)
        self.net = PolicyValueNet(input_dim, n_actions, cfg).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self._env_ref = None
        self._cur_obs = None

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, obs: np.ndarray):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, value = self.net(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item())

    @torch.no_grad()
    def value_of(self, obs: np.ndarray) -> float:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        _, value = self.net(x)
        return float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, _ = self.net(x)
        return int(logits.argmax(dim=-1).item())

    # ------------------------------------------------------------------ collect
    def _collect(self, env, rollout_steps: int):
        if self._env_ref is not env:
            self._env_ref = env
            self._cur_obs = env.reset()

        obs_b, act_b, logp_b, val_b = [], [], [], []
        rew_b, done_b, boot_b = [], [], []
        ep_returns, ep_succ, ep_len = [], [], []
        cur_ret, cur_len = 0.0, 0

        for _ in range(rollout_steps):
            a, logp, v = self.act(self._cur_obs)
            next_obs, r, done, info = env.step(a)

            obs_b.append(np.asarray(self._cur_obs, dtype=np.float32))
            act_b.append(a)
            logp_b.append(logp)
            val_b.append(v)
            rew_b.append(r)

            truncated = bool(info.get("truncated", False))
            done_b.append(1.0 if done else 0.0)
            # bootstrap value for truncated steps (episode cut short, not a true end);
            # exactly 0.0 for both non-boundary steps and true terminals
            boot_b.append(self.value_of(next_obs) if (done and truncated) else 0.0)

            cur_ret += r
            cur_len += 1
            self._cur_obs = next_obs

            if done:
                ep_returns.append(cur_ret)
                ep_succ.append(bool(info.get("success", False)))
                ep_len.append(cur_len)
                cur_ret, cur_len = 0.0, 0
                self._cur_obs = env.reset()

        last_val = self.value_of(self._cur_obs)
        batch = {
            "obs": np.asarray(obs_b, dtype=np.float32),
            "action": np.asarray(act_b, dtype=np.int64),
            "logp": np.asarray(logp_b, dtype=np.float32),
            "value": np.asarray(val_b, dtype=np.float32),
            "reward": np.asarray(rew_b, dtype=np.float32),
            "done": np.asarray(done_b, dtype=np.float32),
            "boot": np.asarray(boot_b, dtype=np.float32),
            "last_val": float(last_val),
        }
        stats = {
            "episodes": len(ep_returns),
            "train_return": float(np.mean(ep_returns)) if ep_returns else float("nan"),
            "train_success": float(np.mean(ep_succ)) if ep_succ else float("nan"),
            "train_len": float(np.mean(ep_len)) if ep_len else float("nan"),
        }
        return batch, stats

    # ------------------------------------------------------------------ GAE
    def _gae(self, batch):
        gamma, lam = self.cfg.gamma, self.cfg.gae_lambda
        rew, val, done_arr, boot = (
            batch["reward"], batch["value"], batch["done"], batch["boot"]
        )
        T = len(rew)
        adv = np.zeros(T, dtype=np.float32)
        lastgaelam = 0.0
        for t in reversed(range(T)):
            if done_arr[t] > 0.5:                   # episode boundary (terminal or truncation)
                next_value = boot[t]                # 0 for true terminals, V(s') for truncations
                delta = rew[t] + gamma * next_value - val[t]
                lastgaelam = delta                  # boundary stops GAE propagation
            else:
                next_value = val[t + 1] if t + 1 < T else batch["last_val"]
                delta = rew[t] + gamma * next_value - val[t]
                lastgaelam = delta + gamma * lam * lastgaelam
            adv[t] = lastgaelam
        returns = adv + val
        return adv, returns

    # ------------------------------------------------------------------ update
    def _update(self, batch, adv, returns):
        d = self.device
        obs = torch.as_tensor(batch["obs"], device=d)
        act = torch.as_tensor(batch["action"], device=d)
        old_logp = torch.as_tensor(batch["logp"], device=d)
        adv_t = torch.as_tensor(adv, device=d)
        ret_t = torch.as_tensor(returns, device=d)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = obs.shape[0]
        idx = np.arange(n)
        c = self.cfg
        last = {}
        for _ in range(c.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, c.minibatch_size):
                mb = idx[start : start + c.minibatch_size]
                mb_t = torch.as_tensor(mb, device=d)
                logits, value = self.net(obs[mb_t])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(act[mb_t])
                ratio = torch.exp(logp - old_logp[mb_t])

                a_mb = adv_t[mb_t]
                clipped = torch.clamp(ratio, 1 - c.clip_eps, 1 + c.clip_eps)
                pi_loss = -torch.min(ratio * a_mb, clipped * a_mb).mean()
                v_loss = (value - ret_t[mb_t]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + c.value_coef * v_loss - c.entropy_coef * ent

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                last = {
                    "pi_loss": float(pi_loss.detach()),
                    "v_loss": float(v_loss.detach()),
                    "entropy": float(ent.detach()),
                }
        return last

    def run_iteration(self, env, rollout_steps: int | None = None):
        rollout_steps = rollout_steps or self.cfg.rollout_steps
        batch, stats = self._collect(env, rollout_steps)
        adv, returns = self._gae(batch)
        upd = self._update(batch, adv, returns)
        stats.update(upd)
        stats["env_steps"] = rollout_steps
        return stats

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, env, episodes: int, seed: int | None = None) -> dict:
        # Reseeding fixes the sequence of evaluation start states, so every call
        # (and both conditions) measures success on the identical set of episodes.
        if seed is not None:
            env.reset(seed=seed)
        succ, rets, lens = [], [], []
        for _ in range(episodes):
            obs = env.reset()
            done, ret, length, info = False, 0.0, 0, {}
            while not done:
                a = self.act_greedy(obs)
                obs, r, done, info = env.step(a)
                ret += r
                length += 1
            succ.append(bool(info.get("success", False)))
            rets.append(ret)
            lens.append(length)
        return {
            "success_rate": float(np.mean(succ)),
            "return": float(np.mean(rets)),
            "ep_len": float(np.mean(lens)),
        }

    # ------------------------------------------------------------------ driver
    def train_until(self, env, budget_steps: int, eval_fn=None, eval_every: int = 4096,
                    start_steps: int = 0, log_prefix: str = "", verbose: bool = True,
                    history: list | None = None):
        """Train until ``budget_steps`` env interactions are consumed.

        ``eval_fn(steps)`` is called every ~``eval_every`` steps and must return a
        metrics dict; (cumulative_real_steps, metrics) pairs are appended to and
        returned as ``history``. ``start_steps`` offsets the x-axis (e.g. by the
        offline dataset size charged to the synthetic condition).
        """
        history = [] if history is None else history
        steps = 0

        def measure(cum_steps):
            x = start_steps + cum_steps
            # avoid logging two points at the same x (e.g. a pre-seeded start point)
            if history and history[-1][0] == x:
                return
            m = eval_fn(x)
            history.append((x, m))
            if verbose:
                print(f"  [{log_prefix}] steps={x:>7d}  "
                      + " ".join(f"{k}={v:.3f}" for k, v in m.items()))

        # baseline measurement at the start, unless the caller already seeded one
        if eval_fn is not None and not history:
            measure(0)

        next_eval = eval_every
        while steps < budget_steps:
            stats = self.run_iteration(env)
            steps += stats["env_steps"]
            if eval_fn is not None and steps >= next_eval:
                measure(steps)
                while next_eval <= steps:
                    next_eval += eval_every

        # always capture the final policy at the budget endpoint
        if eval_fn is not None:
            measure(steps)
        return history
