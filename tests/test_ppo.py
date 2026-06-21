"""PPO sanity: acts, computes advantages, and learns the easy real task."""

import numpy as np
import torch

from synthex.config import Config
from synthex.envs import GridWorld
from synthex.agent import PPO


def test_act_and_evaluate_shapes():
    cfg = Config()
    env = GridWorld(cfg.env)
    agent = PPO(env.obs_dim, env.n_actions, cfg.ppo, torch.device("cpu"), seed=0)
    obs = env.reset()
    a, logp, v = agent.act(obs)
    assert a in range(env.n_actions)
    assert isinstance(logp, float) and isinstance(v, float)
    m = agent.evaluate(env, episodes=3)
    assert set(m) == {"success_rate", "return", "ep_len"}


def test_gae_terminal_vs_truncated():
    cfg = Config()
    agent = PPO(4, 4, cfg.ppo, torch.device("cpu"), seed=0)
    # a 2-step batch: step0 ends in a true terminal, step1 is non-terminal (bootstraps)
    batch = {
        "reward": np.array([1.0, 0.0], dtype=np.float32),
        "value": np.array([0.5, 0.2], dtype=np.float32),
        "done": np.array([1.0, 0.0], dtype=np.float32),
        "boot": np.array([0.0, 0.0], dtype=np.float32),
        "last_val": 0.7,
    }
    adv, ret = agent._gae(batch)
    # terminal step advantage ignores future value entirely
    assert abs(adv[0] - (1.0 - 0.5)) < 1e-5
    # non-terminal last step bootstraps from last_val
    expected = 0.0 + cfg.ppo.gamma * 0.7 - 0.2
    assert abs(adv[1] - expected) < 1e-5


def test_gae_truncation_bootstraps():
    cfg = Config()
    agent = PPO(4, 4, cfg.ppo, torch.device("cpu"), seed=0)
    # single truncated step: done=1 but boot carries V(s') -> advantage uses it
    batch = {
        "reward": np.array([0.5], dtype=np.float32),
        "value": np.array([0.1], dtype=np.float32),
        "done": np.array([1.0], dtype=np.float32),
        "boot": np.array([0.9], dtype=np.float32),
        "last_val": 0.0,
    }
    adv, _ = agent._gae(batch)
    expected = 0.5 + cfg.ppo.gamma * 0.9 - 0.1   # truncation bootstraps from boot, not 0
    assert abs(adv[0] - expected) < 1e-5


def test_ppo_learns_easy_task():
    cfg = Config()
    cfg.ppo.rollout_steps = 1024
    env = GridWorld(cfg.env)  # randomize_start navigation
    agent = PPO(env.obs_dim, env.n_actions, cfg.ppo, torch.device("cpu"), seed=0)
    before = agent.evaluate(env, 30, seed=0)["success_rate"]
    for _ in range(40):
        agent.run_iteration(env)
    after = agent.evaluate(env, 30, seed=0)["success_rate"]
    assert after > before + 0.1   # PPO measurably improves on the easy task
    assert after > 0.3            # and clearly beats an untrained policy
