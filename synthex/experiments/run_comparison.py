"""Stage 5 / M4 — the headline experiment (multi-seed, snap-honest).

Runs both conditions across several seeds and produces the plot that settles the
hypothesis, with mean ± std bands so the verdict survives PPO's seed variance:

  synthetic warm-start : train the agent entirely inside the world model, then
                         fine-tune briefly in the real env. Real-interaction cost
                         starts at the offline-dataset size.
  real-only baseline   : train the same agent from scratch in the real env.

Two design points that keep the measurement honest:

* Multi-seed. A single PPO run per condition is inside the noise band, so each
  condition is repeated over ``cfg.exp.n_seeds`` seeds (distinct seeds threaded
  into data, world model, and PPO init) and reported as mean ± std.

* Snap accounting. With ``snap`` on, the static channels of every imagined state
  (walls / goal / lava) are copied from a *real* seed observation — a real-data
  subsidy the world model is not paying for. So the synthetic condition is run
  BOTH with snap on and snap off, and the honest snap-off curve is what the
  verdict is based on. (Snap is observation-model-only; latent runs ignore it.)

x-axis = real-environment interactions (offline data + on-policy training steps).
y-axis = task success rate (held-out eval; eval interactions are NOT counted).
"""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import torch

from synthex.agent import PPO
from synthex.envs import GridWorld
from synthex.models.world_model import ObservationWorldModel
from synthex.experiments.common import (
    prepare_data,
    train_wm_stage,
    build_imagined_env,
    real_env_for_agent,
    make_eval_fn,
    interactions_to_target,
)
from synthex.experiments.plotting import plot_comparison_bands
from synthex.utils import set_seed, get_device, save_json, CSVLogger, Timer


# --------------------------------------------------------------------- helpers
def _per_seed_config(base_cfg, seed):
    """Thread DISTINCT seeds into data, world model and PPO for this repeat."""
    return replace(
        base_cfg,
        env=replace(base_cfg.env, seed=seed),
        data=replace(base_cfg.data, seed=1000 + seed),
        wm=replace(base_cfg.wm, seed=2000 + seed),
        ppo=replace(base_cfg.ppo, seed=3000 + seed),
    )


def _success_curve(history):
    return [(x, m["success_rate"]) for x, m in history]


def _interp(curves, grid):
    """Interpolate each seed's success curve onto a common x-grid; return mean,std."""
    ys = []
    for h in curves:
        xs = np.array([p[0] for p in h], dtype=float)
        vs = np.array([p[1] for p in h], dtype=float)
        order = np.argsort(xs)
        xs, vs = xs[order], vs[order]
        ys.append(np.interp(grid, xs, vs, left=vs[0], right=vs[-1]))
    Y = np.stack(ys, axis=0)
    return Y.mean(axis=0), Y.std(axis=0)


def _stat(vals):
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "n_reached": 0, "n_total": len(vals)}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)),
            "n_reached": len(arr), "n_total": len(vals)}


def _snap_label(snap):
    return "on" if snap else "off"


# --------------------------------------------------------------------- one seed
def _run_single_seed(base_cfg, seed, device, snap_settings, save_ckpt, outdir, verbose):
    cfg = _per_seed_config(base_cfg, seed)
    set_seed(seed)

    env, full_ds, tr, va, data_stats = prepare_data(cfg, device, verbose=verbose)
    offline_size = cfg.data.n_transitions

    wm, wm_hist, wm_metrics = train_wm_stage(cfg, tr, va, env, device, verbose=verbose)
    is_obs = isinstance(wm, ObservationWorldModel)
    eff_snaps = list(snap_settings) if is_obs else [False]  # snap is obs-only

    if save_ckpt:
        torch.save(wm.state_dict(), os.path.join(outdir, "world_model.pt"))
        save_json(os.path.join(outdir, "wm_metrics.json"),
                  {"final": wm_metrics, "history": wm_hist})

    eval_env = GridWorld(cfg.env)        # dedicated eval env (never trained on)
    eval_episodes = cfg.exp.eval_episodes

    # ---- real-only baseline ----
    if verbose:
        print(f"  --- real-only baseline (seed {seed}) ---")
    real_agent = PPO(env.obs_dim, env.n_actions, cfg.ppo, device, seed=cfg.ppo.seed)
    real_eval = make_eval_fn(real_agent, eval_env, eval_episodes)
    real_history = real_agent.train_until(
        env, cfg.exp.real_only_budget, real_eval, cfg.exp.eval_every,
        start_steps=0, log_prefix=f"s{seed}:real", verbose=verbose)
    if save_ckpt:
        torch.save(real_agent.net.state_dict(), os.path.join(outdir, "agent_real.pt"))

    # ---- synthetic warm-start, for each snap setting ----
    syn = {}
    for snap in eff_snaps:
        c = replace(cfg, imag=replace(cfg.imag, snap=snap))
        imag_env = build_imagined_env(c, wm, full_ds, env, device, seed=c.ppo.seed)
        syn_agent = PPO(imag_env.obs_dim, imag_env.n_actions, c.ppo, device, seed=c.ppo.seed)
        syn_eval = make_eval_fn(
            syn_agent, real_env_for_agent(eval_env, wm, device), eval_episodes)

        # train purely in imagination (ZERO real interactions)
        steps = 0
        while steps < c.imag.total_steps:
            steps += syn_agent.run_iteration(imag_env)["env_steps"]
        imag_only = syn_eval(offline_size)
        if verbose:
            print(f"  [M3] seed {seed} snap={_snap_label(snap)}: imagination-only "
                  f"real success={imag_only['success_rate']:.3f} (random ~0)")

        syn_history = [(offline_size, imag_only)]
        syn_agent.train_until(
            real_env_for_agent(env, wm, device), c.exp.finetune_budget,
            syn_eval, c.exp.eval_every, start_steps=offline_size,
            log_prefix=f"s{seed}:syn[snap={_snap_label(snap)}]", verbose=verbose,
            history=syn_history)
        syn[snap] = {"history": syn_history, "imag_only": imag_only["success_rate"]}
        if save_ckpt:
            torch.save(syn_agent.net.state_dict(),
                       os.path.join(outdir, f"agent_synthetic_snap_{_snap_label(snap)}.pt"))

    return {"seed": seed, "offline_size": offline_size, "wm_metrics": wm_metrics,
            "real_history": real_history, "syn": syn, "data_stats": data_stats}


# --------------------------------------------------------------------- verdict
def _verdict(syn_tts, real_tts, honest_label):
    pairs = list(zip(syn_tts, real_tts))
    support = sum(1 for s, r in pairs if s is not None and r is not None and s < r)
    both = sum(1 for s, r in pairs if s is not None and r is not None)
    syn_only = sum(1 for s, r in pairs if s is not None and r is None)
    n = len(pairs)
    speedups = [r / s for s, r in pairs if s and r]
    med_speedup = float(np.median(speedups)) if speedups else None

    if both == 0 and syn_only > 0:
        msg = (f"HYPOTHESIS SUPPORTED ({honest_label}): synthetic reached target in "
               f"{syn_only}/{n} seeds; real-only never did within budget")
    elif support >= int(np.ceil(0.6 * n)):
        msg = (f"HYPOTHESIS SUPPORTED ({honest_label}): synthetic reached target with "
               f"fewer interactions in {support}/{n} seeds"
               + (f", median speedup {med_speedup:.1f}x" if med_speedup else ""))
    elif support == 0:
        msg = (f"HYPOTHESIS REJECTED ({honest_label}): synthetic did not beat real-only "
               f"in any of {n} seeds")
    else:
        msg = (f"INCONCLUSIVE ({honest_label}): synthetic faster in only {support}/{n} "
               f"seeds — within noise")
    return msg, support, n, med_speedup


# --------------------------------------------------------------------- driver
def run_comparison(cfg, seeds=None, snap_settings=None, device=None, verbose=True):
    device = get_device(cfg.exp.device) if device is None else device
    outdir = cfg.exp.outdir
    os.makedirs(outdir, exist_ok=True)
    save_json(os.path.join(outdir, "config.json"), cfg)

    if seeds is None:
        seeds = list(range(cfg.exp.n_seeds))
    if snap_settings is None:
        snap_settings = [True, False] if cfg.exp.report_snap_off else [cfg.imag.snap]

    per_seed = []
    with Timer("full multi-seed comparison", verbose):
        for i, s in enumerate(seeds):
            if verbose:
                print(f"\n########## SEED {s}  ({i + 1}/{len(seeds)}) ##########")
            per_seed.append(_run_single_seed(
                cfg, s, device, snap_settings, save_ckpt=(i == 0),
                outdir=outdir, verbose=verbose))

    offline_size = per_seed[0]["offline_size"]
    target = cfg.exp.target_success
    GRID = cfg.exp.curve_points
    ran_snaps = sorted({k for ps in per_seed for k in ps["syn"]}, reverse=True)  # True first

    # ---- aggregate curves ----
    grid_real = np.linspace(0, cfg.exp.real_only_budget, GRID)
    real_mean, real_std = _interp([_success_curve(ps["real_history"]) for ps in per_seed], grid_real)
    real_tts = [interactions_to_target(ps["real_history"], target) for ps in per_seed]

    ft = cfg.exp.finetune_budget
    grid_syn = np.linspace(offline_size, offline_size + ft, GRID) if ft > 0 else np.array([offline_size])

    series = [{"label": "real-only baseline", "color": "#c0392b",
               "x": grid_real, "mean": real_mean, "std": real_std,
               "to_target": _stat(real_tts)["mean"]}]

    colors = {True: "#2471a3", False: "#27ae60"}
    syn_summary = {}
    snap_tts = {}
    for snap in ran_snaps:
        curves = [_success_curve(ps["syn"][snap]["history"]) for ps in per_seed if snap in ps["syn"]]
        m, sd = _interp(curves, grid_syn)
        tts = [interactions_to_target(ps["syn"][snap]["history"], target)
               for ps in per_seed if snap in ps["syn"]]
        snap_tts[snap] = tts
        finals = [ps["syn"][snap]["history"][-1][1]["success_rate"] for ps in per_seed if snap in ps["syn"]]
        imags = [ps["syn"][snap]["imag_only"] for ps in per_seed if snap in ps["syn"]]
        lbl = f"synthetic (snap={_snap_label(snap)})"
        series.append({"label": lbl, "color": colors[snap], "x": grid_syn,
                       "mean": m, "std": sd, "to_target": _stat(tts)["mean"]})
        syn_summary[f"snap_{_snap_label(snap)}"] = {
            "interactions_to_target": _stat(tts),
            "final_success": _stat(finals),
            "imagination_only_real_success": _stat(imags),
        }

    # ---- verdict from the HONEST (snap-off if available) condition ----
    honest_snap = False if False in ran_snaps else ran_snaps[0]
    honest_label = f"snap={_snap_label(honest_snap)}"
    verdict, support, n, med_speedup = _verdict(snap_tts[honest_snap], real_tts, honest_label)

    # ---- plot ----
    plot_path = plot_comparison_bands(
        series, target, offline_size, os.path.join(outdir, "comparison.png"),
        title=(f"Sample efficiency over {len(seeds)} seeds "
               f"(slip={cfg.env.slip_prob:g}, {cfg.wm.kind} world model)\n{verdict}"))

    # ---- csv (every seed/condition measurement) ----
    csv = CSVLogger(os.path.join(outdir, "comparison.csv"),
                    ["condition", "snap", "seed", "interactions", "success_rate"])
    for ps in per_seed:
        for x, mtr in ps["real_history"]:
            csv.log(condition="real_only", snap="n/a", seed=ps["seed"],
                    interactions=int(x), success_rate=mtr["success_rate"])
        for snap, d in ps["syn"].items():
            for x, mtr in d["history"]:
                csv.log(condition="synthetic", snap=_snap_label(snap), seed=ps["seed"],
                        interactions=int(x), success_rate=mtr["success_rate"])

    # ---- summary ----
    summary = {
        "hypothesis": "synthetic warm-start reaches target with fewer real interactions",
        "verdict": verdict,
        "honest_condition": honest_label,
        "seeds": list(seeds),
        "n_seeds": len(seeds),
        "support_fraction": f"{support}/{n}",
        "median_speedup_to_target": med_speedup,
        "target_success": target,
        "slip_prob": cfg.env.slip_prob,
        "world_model_kind": cfg.wm.kind,
        "offline_dataset_size": offline_size,
        "real_only_interactions_to_target": _stat(real_tts),
        "real_only_final_success": _stat(
            [ps["real_history"][-1][1]["success_rate"] for ps in per_seed]),
        "synthetic": syn_summary,
        "obs_mode": cfg.env.obs_mode,
        "world_model_done_acc_mean": _stat([ps["wm_metrics"].get("done_acc") for ps in per_seed]),
        "world_model_metrics_seed0": per_seed[0]["wm_metrics"],
        "snap_note": ("snap=on copies real static channels into imagined states "
                      "(a real-data subsidy); snap=off is the honest condition."),
        "plot": plot_path,
    }
    save_json(os.path.join(outdir, "summary.json"), summary)

    if verbose:
        print("\n=== M4 RESULT (multi-seed) ===")
        print(f"  seeds                         : {list(seeds)}")
        print(f"  real-only -> target           : {_fmt_stat(_stat(real_tts))}")
        for snap in ran_snaps:
            st = _stat(snap_tts[snap])
            print(f"  synthetic(snap={_snap_label(snap):<3}) -> target : {_fmt_stat(st)}")
        print(f"  median speedup (honest)       : "
              f"{('%.1fx' % med_speedup) if med_speedup else 'n/a'}")
        print(f"  verdict                       : {verdict}")
        print(f"  plot                          : {plot_path}")
    return summary


def _fmt_stat(st):
    if st["mean"] is None:
        return f"not reached ({st['n_reached']}/{st['n_total']} seeds)"
    return (f"{st['mean']:,.0f} ± {st['std']:,.0f}  "
            f"({st['n_reached']}/{st['n_total']} seeds reached)")
