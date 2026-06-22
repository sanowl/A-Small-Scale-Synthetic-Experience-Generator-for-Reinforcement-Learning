"""Command-line interface for the synthetic-experience pipeline.

Examples
--------
    python -m synthex compare                 # the headline M4 experiment
    python -m synthex compare --quick          # ~1 min smoke run of the whole loop
    python -m synthex compare --wm-kind latent # latent (JEPA-style) world model
    python -m synthex ablate horizon           # an M5 ablation
    python -m synthex collect --n 20000        # just the offline dataset (Stage 2)
    python -m synthex train-wm --wm-kind obs    # just the world model (M2)
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

from synthex.config import Config
from synthex.utils import set_seed, get_device, save_json


def _apply_common(cfg: Config, args) -> Config:
    env = cfg.env
    if args.layout is not None:
        env = replace(env, layout=args.layout)
    if args.size is not None:
        env = replace(env, size=args.size)
    if args.slip is not None:
        env = replace(env, slip_prob=args.slip)
    if args.obs_mode is not None:
        env = replace(env, obs_mode=args.obs_mode)
    if args.view is not None:
        env = replace(env, view_size=args.view)
    if args.frame_stack is not None:
        env = replace(env, frame_stack=args.frame_stack)
    if args.key_door:
        env = replace(env, key_door=True)
    env = replace(env, seed=args.seed)

    data = replace(cfg.data, seed=args.seed + 1)
    if args.n_data is not None:
        data = replace(data, n_transitions=args.n_data)

    wm = replace(cfg.wm, seed=args.seed + 2)
    if getattr(args, "wm_kind", None) is not None:
        wm = replace(wm, kind=args.wm_kind)
    if getattr(args, "epochs", None) is not None:
        wm = replace(wm, epochs=args.epochs)

    ppo = replace(cfg.ppo, seed=args.seed + 3)

    exp = cfg.exp
    if args.outdir is not None:
        exp = replace(exp, outdir=args.outdir)
    if args.device is not None:
        exp = replace(exp, device=args.device)

    return replace(cfg, env=env, data=data, wm=wm, ppo=ppo, exp=exp)


def build_config(args) -> Config:
    cfg = Config()
    if getattr(args, "quick", False):
        cfg = cfg.quick()
    cfg = _apply_common(cfg, args)
    return cfg


# ------------------------------------------------------------------- commands
def cmd_compare(args):
    from synthex.experiments import run_comparison

    cfg = build_config(args)
    if args.target is not None:
        cfg = replace(cfg, exp=replace(cfg.exp, target_success=args.target))
    if args.real_budget is not None:
        cfg = replace(cfg, exp=replace(cfg.exp, real_only_budget=args.real_budget))
    if args.finetune_budget is not None:
        cfg = replace(cfg, exp=replace(cfg.exp, finetune_budget=args.finetune_budget))
    if args.imag_steps is not None:
        cfg = replace(cfg, imag=replace(cfg.imag, total_steps=args.imag_steps))
    if args.seeds is not None:
        cfg = replace(cfg, exp=replace(cfg.exp, n_seeds=args.seeds))
    if args.no_snap_off:
        cfg = replace(cfg, exp=replace(cfg.exp, report_snap_off=False))
    run_comparison(cfg, verbose=not args.quiet)
    return 0


def cmd_ablate(args):
    from synthex.experiments import run_ablation

    cfg = build_config(args)
    if cfg.exp.outdir == Config().exp.outdir:  # default -> namespace by ablation
        cfg = replace(cfg, exp=replace(cfg.exp, outdir=f"runs/m5_{args.which}"))
    run_ablation(cfg, args.which, verbose=not args.quiet)
    return 0


def cmd_collect(args):
    from synthex.envs import GridWorld
    from synthex.data.collect import collect_dataset, save_dataset

    cfg = build_config(args)
    set_seed(cfg.data.seed)
    env = GridWorld(cfg.env)
    data, stats = collect_dataset(env, cfg.data.n_transitions, cfg.data.scripted_frac, cfg.data.seed)
    out = args.out or os.path.join(cfg.exp.outdir, "dataset.npz")
    save_dataset(out, data)
    save_json(os.path.splitext(out)[0] + "_stats.json", stats)
    print(f"[collect] saved {stats['n_transitions']} transitions -> {out}")
    print(f"          {stats}")
    return 0


def cmd_train_wm(args):
    from synthex.experiments.common import prepare_data, train_wm_stage
    import torch

    cfg = build_config(args)
    set_seed(cfg.data.seed)
    device = get_device(cfg.exp.device)
    env, full_ds, tr, va, stats = prepare_data(cfg, device)
    wm, history, metrics = train_wm_stage(cfg, tr, va, env, device)
    os.makedirs(cfg.exp.outdir, exist_ok=True)
    torch.save(wm.state_dict(), os.path.join(cfg.exp.outdir, "world_model.pt"))
    save_json(os.path.join(cfg.exp.outdir, "wm_metrics.json"),
              {"final": metrics, "history": history})
    print(f"\n[train-wm] M2 held-out metrics ({cfg.wm.kind}): {metrics}")
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="synthex", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    def add_common(sp):
        sp.add_argument("--quick", action="store_true", help="tiny config for a fast smoke run")
        sp.add_argument("--quiet", action="store_true")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--outdir", type=str, default=None)
        sp.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])
        sp.add_argument("--layout", type=str, default=None, choices=["empty", "barrier", "lava"])
        sp.add_argument("--size", type=int, default=None)
        sp.add_argument("--slip", type=float, default=None, help="env slip probability")
        sp.add_argument("--obs-mode", type=str, default=None, dest="obs_mode",
                        choices=["full", "egocentric"], help="full grid vs partial egocentric view")
        sp.add_argument("--view", type=int, default=None, help="egocentric window size (odd)")
        sp.add_argument("--frame-stack", type=int, default=None, dest="frame_stack",
                        help="number of stacked frames (cheap memory)")
        sp.add_argument("--key-door", action="store_true", dest="key_door",
                        help="add the key sub-goal (goal reward requires the key)")
        sp.add_argument("--n-data", type=int, default=None, dest="n_data",
                        help="offline dataset size (real-interaction cost)")
        sp.add_argument("--wm-kind", type=str, default=None, dest="wm_kind",
                        choices=["obs", "latent"])
        sp.add_argument("--epochs", type=int, default=None, help="world-model training epochs")

    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("compare", help="run the M4 headline comparison + plot")
    add_common(sp)
    sp.add_argument("--target", type=float, default=None)
    sp.add_argument("--real-budget", type=int, default=None, dest="real_budget")
    sp.add_argument("--finetune-budget", type=int, default=None, dest="finetune_budget")
    sp.add_argument("--imag-steps", type=int, default=None, dest="imag_steps")
    sp.add_argument("--seeds", type=int, default=None,
                    help="number of seeds to average over (mean±std bands)")
    sp.add_argument("--no-snap-off", action="store_true", dest="no_snap_off",
                    help="skip the honest snap=off synthetic curve (faster, less rigorous)")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("ablate", help="run an M5 ablation")
    sp.add_argument("which", choices=["latent_vs_obs", "horizon", "stochasticity"])
    add_common(sp)
    sp.set_defaults(func=cmd_ablate)

    sp = sub.add_parser("collect", help="collect the offline dataset (Stage 2)")
    add_common(sp)
    sp.add_argument("--out", type=str, default=None)
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("train-wm", help="train + evaluate the world model (M2)")
    add_common(sp)
    sp.set_defaults(func=cmd_train_wm)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
