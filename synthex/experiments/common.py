"""Reusable building blocks shared by the M4 comparison and the M5 ablations.

These wrap the per-stage primitives (env, data, world model, imagined env, agent)
into the few composite operations every experiment needs, so the experiment
scripts read like the pipeline in the spec rather than plumbing.
"""

from __future__ import annotations

import torch

from synthex.envs import GridWorld, EncodeWrapper
from synthex.data import collect_dataset, TransitionDataset
from synthex.models import build_world_model, train_world_model, ImaginedEnv
from synthex.models.world_model import LatentWorldModel


def prepare_data(cfg, device, verbose=True):
    """Stages 1-2: build the real env and collect the offline dataset.

    Returns (env, full_dataset, train_ds, val_ds, data_stats). The dataset size
    is the real-interaction cost charged to the synthetic condition at plot time.
    """
    env = GridWorld(cfg.env)
    data, stats = collect_dataset(
        env, cfg.data.n_transitions, cfg.data.scripted_frac, seed=cfg.data.seed
    )
    if verbose:
        print(f"[data] collected {stats['n_transitions']} transitions "
              f"({stats['n_episodes']} eps, {stats['frac_goal_transitions']*100:.1f}% goal-reward, "
              f"{stats['n_goal_reaching_episodes']} goal episodes)")
    ds = TransitionDataset(data, device)
    train_ds, val_ds = ds.split(cfg.data.holdout_frac, seed=cfg.data.seed)
    return env, ds, train_ds, val_ds, stats


def train_wm_stage(cfg, train_ds, val_ds, env, device, verbose=True):
    """Stage 3 / M2: train the world model, return (model, history, final_metrics)."""
    if verbose:
        print(f"[wm] training {cfg.wm.kind}-space world model "
              f"({cfg.wm.epochs} epochs over {len(train_ds)} transitions)")
    wm, history = train_world_model(
        train_ds, val_ds, cfg.wm, env.n_actions, device,
        grid_size=env.size, obs_mode=env.obs_mode, verbose=verbose,
    )
    return wm, history, history[-1]


def build_imagined_env(cfg, wm, dataset, env, device, seed=0):
    """Stage 4 setup: wrap the trained world model as a synthetic environment."""
    seed_pool = dataset.obs
    start_obs = torch.as_tensor(env.reset(seed=cfg.env.seed), dtype=torch.float32)
    return ImaginedEnv(
        wm, seed_pool, start_obs, cfg.imag, env.size, env.n_channels,
        env.n_actions, env.snappable, device, seed=seed,
    )


def real_env_for_agent(env, wm, device):
    """The real env as the agent sees it: raw for obs models, encoded for latent.

    A latent-trained agent expects latent vectors, so transferring it to reality
    means encoding each real observation with the world model's encoder.
    """
    if isinstance(wm, LatentWorldModel):
        def encode(o):
            x = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
            return wm.obs_to_state(x).squeeze(0).cpu().numpy()
        return EncodeWrapper(env, encode)
    return env


EVAL_SEED = 12345  # fixed so both conditions are scored on the same eval episodes


def make_eval_fn(agent, eval_env, episodes, seed=EVAL_SEED):
    """Closure returning real-env success/return; NOT counted as training steps."""
    def eval_fn(_steps):
        return agent.evaluate(eval_env, episodes, seed=seed)
    return eval_fn


def interactions_to_target(history, target, key="success_rate"):
    """First x (real interactions) at which the metric reaches ``target``.

    Linearly interpolates between the two bracketing measurements for a fairer
    crossing point. Returns None if the target is never reached.
    """
    prev_x, prev_v = None, None
    for x, m in history:
        v = m[key]
        if v >= target:
            if prev_x is not None and prev_v is not None and v != prev_v:
                frac = (target - prev_v) / (v - prev_v)
                return prev_x + frac * (x - prev_x)
            return x
        prev_x, prev_v = x, v
    return None
