"""End-to-end smoke: the whole M1->M4 loop runs and emits the headline artifacts.

Kept intentionally tiny (seconds, not minutes). It asserts the pipeline *runs*
and produces a well-formed summary/plot — not that the hypothesis is supported,
which depends on the full-size config.
"""

import os
from dataclasses import replace

from synthex.config import Config
from synthex.experiments import run_comparison


def _tiny_config(tmp):
    cfg = Config().quick()
    cfg = replace(
        cfg,
        data=replace(cfg.data, n_transitions=1500),
        wm=replace(cfg.wm, epochs=5),
        imag=replace(cfg.imag, total_steps=4000),
        ppo=replace(cfg.ppo, rollout_steps=512, update_epochs=2),
        exp=replace(cfg.exp, real_only_budget=4000, finetune_budget=1000,
                    eval_episodes=10, eval_every=2000, outdir=str(tmp)),
    )
    return cfg


def test_pipeline_emits_artifacts(tmp_path):
    cfg = _tiny_config(tmp_path)
    # two seeds + both snap settings exercises the full multi-seed / snap-honest path
    summary = run_comparison(cfg, seeds=[0, 1], snap_settings=[True, False], verbose=False)

    for f in ["comparison.png", "comparison.csv", "summary.json",
              "wm_metrics.json", "world_model.pt", "agent_real.pt",
              "agent_synthetic_snap_on.pt", "agent_synthetic_snap_off.pt"]:
        assert os.path.exists(os.path.join(str(tmp_path), f)), f"missing {f}"

    assert summary["offline_dataset_size"] == 1500
    assert summary["n_seeds"] == 2
    assert isinstance(summary["verdict"], str)
    # honest verdict is based on the snap-off condition
    assert summary["honest_condition"] == "snap=off"
    # both snap conditions reported, each with a mean±std imagination-only success
    for key in ["snap_on", "snap_off"]:
        s = summary["synthetic"][key]["imagination_only_real_success"]
        assert s["n_total"] == 2
        if s["mean"] is not None:
            assert 0.0 <= s["mean"] <= 1.0
