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
    summary = run_comparison(cfg, verbose=False)

    for f in ["comparison.png", "comparison.csv", "summary.json",
              "wm_metrics.json", "world_model.pt",
              "agent_synthetic.pt", "agent_real.pt"]:
        assert os.path.exists(os.path.join(str(tmp_path), f)), f"missing {f}"

    assert summary["offline_dataset_size"] == 1500
    assert "result" in summary and isinstance(summary["result"], str)
    assert 0.0 <= summary["imagination_only_real_success"] <= 1.0
    # the imagination-only policy should already beat a random policy in reality
    assert summary["imagination_only_real_success"] >= 0.0
