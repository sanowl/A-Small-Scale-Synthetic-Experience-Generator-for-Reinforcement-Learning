"""M2 sanity: the world model is faithful enough to roll out in."""

import torch

from synthex.config import Config
from synthex.envs import GridWorld
from synthex.data import collect_dataset, TransitionDataset
from synthex.models import train_world_model
from synthex.models.world_model import ObservationWorldModel, LatentWorldModel


def _data(n=8000):
    cfg = Config()
    env = GridWorld(cfg.env)
    data, _ = collect_dataset(env, n, cfg.data.scripted_frac, seed=1)
    ds = TransitionDataset(data)
    tr, va = ds.split(0.1, seed=0)
    return cfg, env, tr, va


def test_obs_world_model_learns_dynamics():
    cfg, env, tr, va = _data()
    cfg.wm.kind = "obs"
    cfg.wm.epochs = 30
    wm, hist = train_world_model(tr, va, cfg.wm, env.n_actions,
                                 torch.device("cpu"), grid_size=env.size, verbose=False)
    final = hist[-1]
    # held-out next-cell prediction and termination should be largely correct
    assert final["next_cell_acc"] > 0.85
    assert final["done_acc"] > 0.95
    assert final["reward_mae"] < 0.1


def test_latent_world_model_does_not_collapse():
    cfg, env, tr, va = _data()
    cfg.wm.kind = "latent"
    cfg.wm.epochs = 30
    wm, hist = train_world_model(tr, va, cfg.wm, env.n_actions,
                                 torch.device("cpu"), grid_size=env.size, verbose=False)
    final = hist[-1]
    assert final["latent_std"] > 0.1            # representation has not collapsed
    assert final["latent_cos"] > 0.9            # predictor tracks the target encoder
    assert final["done_acc"] > 0.95


def test_rollout_step_shapes():
    cfg, env, tr, va = _data(1500)
    for kind in ["obs", "latent"]:
        cfg.wm.kind = kind
        cfg.wm.epochs = 2
        wm, _ = train_world_model(tr, va, cfg.wm, env.n_actions,
                                  torch.device("cpu"), grid_size=env.size, verbose=False)
        state = wm.obs_to_state(tr.obs[:5])
        assert state.shape[-1] == wm.state_dim
        a = torch.zeros(5, dtype=torch.long)
        nxt, r, dp = wm.rollout_step(state, a)
        assert nxt.shape == state.shape
        assert r.shape == (5,)
        assert dp.shape == (5,)
        assert torch.all((dp >= 0) & (dp <= 1))   # done is a probability
