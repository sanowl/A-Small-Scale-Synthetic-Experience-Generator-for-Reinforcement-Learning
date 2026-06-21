"""M3 sanity: the imagined env is a drop-in for the real env."""

import numpy as np
import torch

from synthex.config import Config
from synthex.envs import GridWorld
from synthex.data import collect_dataset, TransitionDataset
from synthex.models import train_world_model, ImaginedEnv
from synthex.envs.gridworld import N_CHANNELS, AGENT_CH


def _build(kind="obs", snap=True):
    cfg = Config()
    cfg.wm.kind = kind
    cfg.wm.epochs = 5
    cfg.imag.snap = snap
    env = GridWorld(cfg.env)
    data, _ = collect_dataset(env, 2000, cfg.data.scripted_frac, seed=1)
    ds = TransitionDataset(data)
    tr, va = ds.split(0.1, seed=0)
    wm, _ = train_world_model(tr, va, cfg.wm, env.n_actions,
                              torch.device("cpu"), grid_size=env.size, verbose=False)
    start = torch.as_tensor(env.reset(), dtype=torch.float32)
    ienv = ImaginedEnv(wm, ds.obs, start, cfg.imag, env.size, env.n_actions,
                       torch.device("cpu"), seed=0)
    return env, ienv


def test_imagined_env_matches_gym_interface():
    env, ienv = _build("obs")
    s = ienv.reset()
    assert s.shape == (ienv.obs_dim,)
    s2, r, d, info = ienv.step(1)
    assert s2.shape == (ienv.obs_dim,)
    assert isinstance(r, float) and isinstance(d, bool)
    assert "success" in info and "truncated" in info


def test_snapping_produces_valid_grid_state():
    env, ienv = _build("obs", snap=True)
    ienv.reset()
    for _ in range(10):
        s, _, d, _ = ienv.step(np.random.randint(4))
        grid = s.reshape(N_CHANNELS, env.size, env.size)
        # snapped agent channel is exactly one-hot
        assert abs(grid[AGENT_CH].sum() - 1.0) < 1e-5
        if d:
            ienv.reset()


def test_horizon_truncation():
    env, ienv = _build("obs")
    ienv.cfg.horizon = 4
    ienv.horizon = 4
    ienv.reset()
    steps, done = 0, False
    while not done and steps < 10:
        _, _, done, info = ienv.step(0)
        steps += 1
    assert steps <= 4


def test_latent_imagined_env_runs():
    env, ienv = _build("latent")
    s = ienv.reset()
    assert s.shape == (ienv.obs_dim,)
    assert ienv.state_kind == "latent"
    s2, r, d, info = ienv.step(2)
    assert s2.shape == (ienv.obs_dim,)
