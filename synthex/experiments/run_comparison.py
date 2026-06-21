"""Stage 5 / M4 — the headline experiment.

Runs both conditions and produces the single plot that settles the hypothesis:

  synthetic warm-start : train the agent entirely inside the world model, then
                         fine-tune briefly in the real env. Real-interaction cost
                         starts at the offline-dataset size.
  real-only baseline   : train the same agent from scratch in the real env.

x-axis = real-environment interactions (offline data + on-policy training steps).
y-axis = task success rate (held-out eval; eval interactions are NOT counted,
both conditions pay them equally).

Outputs (under cfg.exp.outdir): comparison.png, comparison.csv, summary.json,
wm_metrics.json, and checkpoints for the world model and both agents.
"""

from __future__ import annotations

import os

import torch

from synthex.agent import PPO
from synthex.envs import GridWorld
from synthex.experiments.common import (
    prepare_data,
    train_wm_stage,
    build_imagined_env,
    real_env_for_agent,
    make_eval_fn,
    interactions_to_target,
)
from synthex.experiments.plotting import plot_comparison
from synthex.utils import set_seed, get_device, save_json, CSVLogger, Timer


def _history_to_rows(condition, history):
    rows = []
    for x, m in history:
        rows.append({
            "condition": condition,
            "interactions": int(x),
            "success_rate": m["success_rate"],
            "return": m["return"],
            "ep_len": m["ep_len"],
        })
    return rows


def run_comparison(cfg, device=None, verbose=True):
    set_seed(cfg.data.seed)
    device = get_device(cfg.exp.device) if device is None else device
    outdir = cfg.exp.outdir
    os.makedirs(outdir, exist_ok=True)
    save_json(os.path.join(outdir, "config.json"), cfg)

    # ---- Stages 1-2: real env + offline dataset --------------------------------
    env, full_ds, train_ds, val_ds, data_stats = prepare_data(cfg, device, verbose)
    offline_size = cfg.data.n_transitions

    # ---- Stage 3 / M2: world model ---------------------------------------------
    with Timer("train world model", verbose):
        wm, wm_history, wm_metrics = train_wm_stage(cfg, train_ds, val_ds, env, device, verbose)
    save_json(os.path.join(outdir, "wm_metrics.json"),
              {"final": wm_metrics, "history": wm_history})
    torch.save(wm.state_dict(), os.path.join(outdir, "world_model.pt"))

    eval_episodes = cfg.exp.eval_episodes
    target = cfg.exp.target_success

    # A dedicated evaluation env, never trained on. Evaluating on the very env an
    # agent is mid-rollout in would reset/step it underneath the agent and desync
    # the rollout; a separate instance keeps measurement and training independent.
    eval_env = GridWorld(cfg.env)

    # ---- Condition A: synthetic warm-start -------------------------------------
    if verbose:
        print("\n=== Condition A: synthetic warm-start ===")
    imag_env = build_imagined_env(cfg, wm, full_ds, env, device, seed=cfg.ppo.seed)
    syn_agent = PPO(imag_env.obs_dim, imag_env.n_actions, cfg.ppo, device, seed=cfg.ppo.seed)
    real_for_syn = real_env_for_agent(env, wm, device)            # fine-tune target
    syn_eval = make_eval_fn(syn_agent, real_env_for_agent(eval_env, wm, device), eval_episodes)

    # M3: train purely in imagination (costs ZERO real interactions)
    with Timer("imagination training", verbose):
        steps = 0
        while steps < cfg.imag.total_steps:
            st = syn_agent.run_iteration(imag_env)
            steps += st["env_steps"]
        imag_only = syn_eval(offline_size)
    if verbose:
        print(f"  [M3 sanity] after imagination-only: real success={imag_only['success_rate']:.3f} "
              f"(random ~0.0)  return={imag_only['return']:.3f}")

    # warm-start curve begins at x = offline_size with the imagination-only policy,
    # then fine-tunes in the real env
    syn_history = [(offline_size, imag_only)]
    with Timer("synthetic fine-tune", verbose):
        syn_agent.train_until(
            real_for_syn, cfg.exp.finetune_budget, syn_eval, cfg.exp.eval_every,
            start_steps=offline_size, log_prefix="syn", verbose=verbose, history=syn_history,
        )
    torch.save(syn_agent.net.state_dict(), os.path.join(outdir, "agent_synthetic.pt"))

    # ---- Condition B: real-only baseline ---------------------------------------
    if verbose:
        print("\n=== Condition B: real-only baseline ===")
    real_agent = PPO(env.obs_dim, env.n_actions, cfg.ppo, device, seed=cfg.ppo.seed)
    real_eval = make_eval_fn(real_agent, eval_env, eval_episodes)   # eval on the dedicated env
    with Timer("real-only training", verbose):
        real_history = real_agent.train_until(
            env, cfg.exp.real_only_budget, real_eval, cfg.exp.eval_every,
            start_steps=0, log_prefix="real", verbose=verbose,
        )
    torch.save(real_agent.net.state_dict(), os.path.join(outdir, "agent_real.pt"))

    # ---- Stage 5: measure, log, plot -------------------------------------------
    syn_to_target = interactions_to_target(syn_history, target)
    real_to_target = interactions_to_target(real_history, target)
    speedup = (real_to_target / syn_to_target) if (real_to_target and syn_to_target) else None

    csv = CSVLogger(os.path.join(outdir, "comparison.csv"),
                    ["condition", "interactions", "success_rate", "return", "ep_len"])
    for row in _history_to_rows("real_only", real_history) + _history_to_rows("synthetic", syn_history):
        csv.log(**row)

    plot_path = plot_comparison(
        real_history, syn_history, target, offline_size,
        os.path.join(outdir, "comparison.png"),
        real_to_target=real_to_target, syn_to_target=syn_to_target,
    )

    syn_final = syn_history[-1][1]["success_rate"]
    real_final = real_history[-1][1]["success_rate"]
    summary = {
        "hypothesis": "synthetic warm-start reaches target with fewer real interactions",
        "target_success": target,
        "offline_dataset_size": offline_size,
        "world_model_kind": cfg.wm.kind,
        "wm_metrics": wm_metrics,
        "imagination_only_real_success": imag_only["success_rate"],
        "synthetic_final_success": syn_final,
        "real_only_final_success": real_final,
        "synthetic_interactions_to_target": syn_to_target,
        "real_only_interactions_to_target": real_to_target,
        "speedup_to_target": speedup,
        "result": _verdict(syn_to_target, real_to_target),
        "plot": plot_path,
        "data_stats": data_stats,
    }
    save_json(os.path.join(outdir, "summary.json"), summary)

    if verbose:
        print("\n=== M4 RESULT ===")
        print(f"  imagination-only real success : {imag_only['success_rate']:.3f}")
        print(f"  synthetic -> target  at        : {_fmt(syn_to_target)} real interactions")
        print(f"  real-only -> target  at        : {_fmt(real_to_target)} real interactions")
        print(f"  speedup to target              : {('%.1fx' % speedup) if speedup else 'n/a'}")
        print(f"  verdict                        : {summary['result']}")
        print(f"  plot                           : {plot_path}")
    return summary


def _fmt(x):
    return f"{x:,.0f}" if x is not None else "not reached"


def _verdict(syn, real):
    if syn is None and real is None:
        return "INCONCLUSIVE: neither condition reached target within budget"
    if syn is not None and real is None:
        return "HYPOTHESIS SUPPORTED: synthetic reached target; real-only did not within budget"
    if syn is None and real is not None:
        return "HYPOTHESIS REJECTED: real-only reached target; synthetic did not within budget"
    if syn < real:
        return f"HYPOTHESIS SUPPORTED: synthetic reached target with {real/syn:.1f}x fewer interactions"
    return "HYPOTHESIS REJECTED: synthetic did not reduce real interactions to target"
