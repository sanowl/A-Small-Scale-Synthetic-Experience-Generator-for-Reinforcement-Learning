"""M5 — research-extension ablations.

Each ablation isolates one of the spec's research questions by measuring how
*transfer* (an imagination-trained agent's real success) responds to one knob:

  latent_vs_obs  : does JEPA-style latent prediction change the gain vs raw
                   observation prediction?
  horizon        : how long can imagined rollouts run before compounding error
                   makes them counterproductive? (also: does snapping help?)
  stochasticity  : how does the benefit degrade as the env gets more random and
                   harder to model?

The key reported signal is the imagination-vs-reality gap: a policy that looks
great in imagination but fails in reality is exploiting the model's errors.
"""

from __future__ import annotations

import os
from dataclasses import replace

import torch

from synthex.agent import PPO
from synthex.envs import GridWorld
from synthex.experiments.common import (
    prepare_data,
    train_wm_stage,
    build_imagined_env,
    real_env_for_agent,
    EVAL_SEED,
)
from synthex.experiments.plotting import plot_bars, plot_curve
from synthex.utils import set_seed, get_device, save_json, Timer


def _train_agent_in_imagination(cfg, wm, full_ds, env, device):
    """Train a fresh PPO agent purely in imagination; return (agent, imagined_success)."""
    imag_env = build_imagined_env(cfg, wm, full_ds, env, device, seed=cfg.ppo.seed)
    agent = PPO(imag_env.obs_dim, imag_env.n_actions, cfg.ppo, device, seed=cfg.ppo.seed)
    steps, imagined_success = 0, float("nan")
    while steps < cfg.imag.total_steps:
        st = agent.run_iteration(imag_env)
        steps += st["env_steps"]
        if st["train_success"] == st["train_success"]:  # not NaN
            imagined_success = st["train_success"]
    return agent, imagined_success


def _transfer_success(cfg, wm, full_ds, env, agent, device):
    # evaluate on a dedicated env with a fixed seed so every sweep point is
    # scored on the identical set of episodes
    real_env = real_env_for_agent(GridWorld(cfg.env), wm, device)
    return agent.evaluate(real_env, cfg.exp.eval_episodes, seed=EVAL_SEED)


def _single_run(cfg, device, verbose=False):
    """One full env->data->WM->imagination->transfer pass; return metrics dict."""
    env, full_ds, tr, va, stats = prepare_data(cfg, device, verbose=False)
    wm, hist, wm_metrics = train_wm_stage(cfg, tr, va, env, device, verbose=False)
    agent, imagined_success = _train_agent_in_imagination(cfg, wm, full_ds, env, device)
    real = _transfer_success(cfg, wm, full_ds, env, agent, device)
    return {
        "wm_metrics": wm_metrics,
        "imagined_success": imagined_success,
        "real_success": real["success_rate"],
        "real_return": real["return"],
        "gap": (imagined_success - real["success_rate"])
        if imagined_success == imagined_success else None,
    }


# --------------------------------------------------------------------- ablations
def _ablate_latent_vs_obs(cfg, device, outdir, verbose):
    results = {}
    for kind in ["obs", "latent"]:
        if verbose:
            print(f"\n[ablation] {kind}-space world model ...")
        c = replace(cfg, wm=replace(cfg.wm, kind=kind))
        results[kind] = _single_run(c, device, verbose)
        if kind == "latent":
            wm = results[kind]["wm_metrics"]
            eff_rank = wm.get("latent_eff_rank", float("nan"))
            mean_cos = wm.get("latent_mean_cos", float("nan"))
            collapsed = (eff_rank < 0.1 * cfg.wm.latent_dim) or (mean_cos > 0.9)
            results[kind]["collapsed"] = bool(collapsed)
            results[kind]["latent_eff_rank"] = eff_rank
            if verbose and collapsed:
                print(f"  [WARN] latent encoder may be COLLAPSED "
                      f"(eff_rank={eff_rank:.1f}/{cfg.wm.latent_dim}, mean_cos={mean_cos:.2f}); "
                      f"the latent-vs-obs comparison is not trustworthy for this run.")
        if verbose:
            # 'imagined' is the model's SELF-ASSESSED success — not real competence
            print(f"  -> imagined(self-assessed)={results[kind]['imagined_success']:.3f} "
                  f"real={results[kind]['real_success']:.3f}")
    labels = ["obs", "latent"]
    plot_bars(
        labels,
        [
            ("imagined success", [results[k]["imagined_success"] for k in labels]),
            ("real success", [results[k]["real_success"] for k in labels]),
        ],
        "success rate",
        os.path.join(outdir, "ablation_latent_vs_obs.png"),
        title="Latent vs observation world model (transfer)",
    )
    return results


def _ablate_horizon(cfg, device, outdir, verbose, horizons=(5, 10, 20, 40, 80)):
    # train the world model ONCE; only the imagination horizon/snap varies
    env, full_ds, tr, va, stats = prepare_data(cfg, device, verbose=False)
    wm, hist, wm_metrics = train_wm_stage(cfg, tr, va, env, device, verbose=False)

    results = {"snap": {}, "no_snap": {}}
    for snap in (True, False):
        key = "snap" if snap else "no_snap"
        for h in horizons:
            c = replace(cfg, imag=replace(cfg.imag, horizon=int(h), snap=snap))
            agent, imagined = _train_agent_in_imagination(c, wm, full_ds, env, device)
            real = _transfer_success(c, wm, full_ds, env, agent, device)
            results[key][int(h)] = {
                "imagined_success": imagined,
                "real_success": real["success_rate"],
                "gap": imagined - real["success_rate"] if imagined == imagined else None,
            }
            if verbose:
                print(f"[ablation] snap={snap} horizon={h:>3}  "
                      f"imagined(self-assessed)={imagined:.3f} real={real['success_rate']:.3f}")

    xs = list(horizons)
    series = [
        ("real success (snap)", xs, [results["snap"][h]["real_success"] for h in xs]),
        ("real success (no snap)", xs, [results["no_snap"][h]["real_success"] for h in xs]),
        ("imagined success (no snap)", xs, [results["no_snap"][h]["imagined_success"] for h in xs]),
    ]
    plot_curve(
        series, "imagination rollout horizon", "success rate",
        os.path.join(outdir, "ablation_horizon.png"),
        title="Rollout horizon vs transfer (compounding error)",
    )
    return {"world_model": wm_metrics, "results": results, "horizons": list(horizons)}


def _ablate_stochasticity(cfg, device, outdir, verbose, slips=(0.0, 0.1, 0.2, 0.3, 0.5)):
    results = {}
    for p in slips:
        c = replace(cfg, env=replace(cfg.env, slip_prob=float(p)))
        run = _single_run(c, device, verbose)
        results[float(p)] = run
        if verbose:
            wm = run["wm_metrics"]
            fidelity = wm.get("next_cell_acc", wm.get("latent_cos", float("nan")))
            print(f"[ablation] slip={p:.2f}  wm_fidelity={fidelity:.3f} "
                  f"imagined(self-assessed)={run['imagined_success']:.3f} real={run['real_success']:.3f}")

    xs = list(slips)
    series = [
        ("real success", xs, [results[p]["real_success"] for p in xs]),
        ("imagined success", xs, [results[p]["imagined_success"] for p in xs]),
    ]
    plot_curve(
        series, "environment slip probability", "success rate",
        os.path.join(outdir, "ablation_stochasticity.png"),
        title="Stochasticity vs transfer (fidelity threshold)",
    )
    return results


_ABLATIONS = {
    "latent_vs_obs": _ablate_latent_vs_obs,
    "horizon": _ablate_horizon,
    "stochasticity": _ablate_stochasticity,
}


def run_ablation(cfg, which, device=None, verbose=True):
    if which not in _ABLATIONS:
        raise ValueError(f"unknown ablation {which!r}; choose from {sorted(_ABLATIONS)}")
    set_seed(cfg.data.seed)
    device = get_device(cfg.exp.device) if device is None else device
    outdir = cfg.exp.outdir
    os.makedirs(outdir, exist_ok=True)

    with Timer(f"ablation:{which}", verbose):
        results = _ABLATIONS[which](cfg, device, outdir, verbose)

    out = {"ablation": which, "results": results}
    save_json(os.path.join(outdir, f"ablation_{which}.json"), out)
    if verbose:
        print(f"\n[ablation] {which} done -> {outdir}/ablation_{which}.png")
    return out
