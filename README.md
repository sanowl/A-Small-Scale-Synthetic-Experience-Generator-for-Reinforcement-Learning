# A Small-Scale Synthetic-Experience Generator for Reinforcement Learning

> Learn a world model that manufactures cheap training experience, and prove it
> lets an RL agent reach competence with **fewer real-environment interactions**.

A self-contained, single-CPU reproduction of the core idea behind **DreamGym**
and the broader *learning-in-imagination* lineage (**World Models**, the
**Dreamer** series). The goal is not to beat a benchmark — it's to build the
mechanism end-to-end, see exactly where it works and where it breaks, and
produce **one clean, falsifiable result**.

## The claim being tested

> An RL agent warm-started on rollouts **imagined** by a learned world model
> reaches a target task-success level using **fewer real-environment
> interactions** than an agent trained from scratch in the real environment.

The deliverable that settles it is a single plot — `runs/m4/comparison.png`:
success rate (y) vs. real-environment interactions (x), with two curves,
**synthetic warm-start** vs. **real-only baseline**. If the synthetic curve
reaches the target at a smaller x, the mechanism works.

```
success
 rate ^
 1.0  |              synthetic ___________________
      |            ___/        (warm-started in imagination)
      |          _/      real-only ______
 0.9 -|---------/------------------/----------------  target
      |        / |               / |
      |   ____/  |          ____/  |
 0.0  |__/_______|_________/_______|__________________> real interactions
        offline  syn→target      real→target
        data                                speedup = real→target / syn→target
```

---

## Install & run

```bash
pip install -r requirements.txt          # torch, numpy, matplotlib (CPU is fine)

python -m synthex compare --quick         # ~1 min: smoke-run the entire loop
python -m synthex compare                 # the full M4 headline experiment
```

Everything lands in `runs/m4/`: `comparison.png`, `comparison.csv`,
`summary.json` (incl. interactions-to-target + speedup + a plain-English
verdict), `wm_metrics.json`, and checkpoints for the world model and both agents.

Other entry points:

```bash
python -m synthex collect   --n 20000          # Stage 2: just the offline dataset
python -m synthex train-wm  --wm-kind obs       # M2: train + report world-model fidelity
python -m synthex train-wm  --wm-kind latent    # the JEPA-style latent variant
python -m synthex compare   --wm-kind latent    # M4 using the latent world model
python -m synthex ablate    horizon             # M5: rollout-horizon sweep
python -m synthex ablate    latent_vs_obs       # M5: latent vs observation model
python -m synthex ablate    stochasticity       # M5: stochasticity sweep
```

Useful flags (all subcommands): `--quick`, `--seed`, `--outdir`, `--device`,
`--layout {empty,barrier,lava}`, `--size`, `--slip`, `--n-data`, `--epochs`,
`--wm-kind {obs,latent}`. `compare` adds `--target`, `--real-budget`,
`--finetune-budget`, `--imag-steps`.

Run the tests with `pytest` (the `test_smoke_pipeline` test runs the whole loop
at tiny scale in a few seconds).

---

## How the code maps to the spec

### Four components (`synthex/`)

| Spec component | Where | What it is |
|---|---|---|
| **Real environment** | `envs/gridworld.py` | A deterministic 7×7 `GridWorld` with a barrier. Channel-grid observations, a clean boolean success signal, Gym-like `reset`/`step`, and a BFS **oracle** used for scripted data + an optimal reference. |
| **World model** | `models/world_model.py` | Residual dynamics + **reward head** + **done head**. `ObservationWorldModel` predicts the next observation directly; `LatentWorldModel` predicts in a learned embedding space, JEPA/LeWM-style (online encoder + EMA target + variance/covariance regularizer). |
| **RL agent** | `agent/ppo.py` | A compact, self-contained **PPO** (GAE, clipping, truncation-aware bootstrapping). Operates on *any* Gym-like env, so the real env and the imagined env are interchangeable. |
| **Experiment harness** | `experiments/` | Collects data, trains the model, runs imagination training, manages the warm-start→transfer loop, and logs the comparison plot + CSV + JSON. |

### Five stages (each checkpoints; partial progress is usable)

1. **Instrument the real environment** — `GridWorld`, fixed success metric, BFS oracle.
2. **Collect an offline dataset** — `data/collect.py`: a random + scripted-oracle mix logs `(s, a, s', r, done)`. This is the *only* real data the world model ever sees, and its size is the real-interaction cost charged to the synthetic condition.
3. **Train the world model** — `models/train.py`: reports **held-out** next-state / reward / done error (the honest M2 fidelity check). Observation-space first; latent variant for comparison.
4. **Train the agent inside imagination** — `models/imagined_env.py` wraps the world model as a synthetic env; PPO trains on its autoregressive rollouts and never touches the real env. Short `horizon` + optional `snap` control compounding error.
5. **Transfer, measure, plot** — `experiments/run_comparison.py`: fine-tune briefly in reality, measure success vs. real interactions, and emit the headline plot.

### Five milestones

| Milestone | Deliverable | Where it's proven |
|---|---|---|
| **M1** Environment | cheap instrumented env + logged offline dataset | `envs/`, `data/`, `tests/test_env.py` |
| **M2** World model | low held-out next-state & reward error | `train-wm`, `tests/test_world_model.py` |
| **M3** Imagination training | agent trained purely on imagined rollouts beats random in reality | printed `[M3 sanity]` line in `compare`, `tests/test_imagined_env.py` |
| **M4** Comparison plot | success-vs-real-interactions, synthetic vs real-only | `compare` → `runs/m4/comparison.png` + `summary.json` |
| **M5** Research extension | one ablation | `ablate {latent_vs_obs,horizon,stochasticity}` |

---

## Research questions (M5 ablations)

Each ablation isolates one knob and reports the **imagination-vs-reality gap** —
a policy that looks great in imagination but fails in reality is *exploiting the
model's errors*, the project's central failure mode.

- **Fidelity threshold / stochasticity** (`ablate stochasticity`): as the env
  gets more random (`slip_prob` ↑) the world model gets harder to fit; below
  some fidelity bar synthetic training stops helping.
- **Latent vs observation** (`ablate latent_vs_obs`): does predicting in a
  learned latent space change the sample-efficiency gain vs. raw observations?
- **Horizon** (`ablate horizon`): how long can imagined rollouts run before
  compounding error makes them counterproductive — and how much does `snap`
  (projecting predictions back onto valid grid states) hold it off?

---

## Design notes & honest accounting

- **What counts as a real interaction.** The x-axis counts *training*
  interactions only: the offline dataset (charged in full to the synthetic
  condition) plus on-policy steps. Evaluation rollouts are **not** counted —
  both conditions pay the same eval cost. The synthetic curve therefore
  *starts* at x = offline-dataset-size, already non-trivial, which is the honest
  way to show "fewer real interactions to target."
- **Compounding error.** Autoregressive rollouts drift. Two controls from the
  spec: a short re-seeding `horizon`, and (observation models only) `snap`,
  which discretizes a predicted observation back to a valid one-hot grid state.
  The `horizon` ablation deliberately turns these off to surface the
  collapse-in-reality failure mode.
- **Why a gridworld.** The spec's measuring stick must be *cheap and honest*:
  here the true next-state and reward are trivial to compute, so every world-
  model claim is checkable against ground truth. The headline task randomizes
  the start cell (goal fixed) so "task success rate" is a smooth competence
  metric rather than an all-or-nothing step.

## Project layout

```
synthex/
  config.py              # dataclass configs for every stage (+ quick() preset)
  utils.py               # seeding, device, JSON/CSV logging, timing
  envs/gridworld.py      # the real environment + BFS oracle + EncodeWrapper
  data/                  # collect.py (offline dataset), dataset.py (tensors/splits)
  models/
    world_model.py       # ObservationWorldModel, LatentWorldModel (+ rollout API)
    train.py             # world-model training + held-out M2 metrics
    imagined_env.py      # world model wrapped as a Gym-like synthetic env
  agent/ppo.py           # compact PPO usable on real or imagined envs
  experiments/
    common.py            # reusable stage building blocks
    run_comparison.py    # M4 headline experiment
    ablation.py          # M5 ablations
    plotting.py          # matplotlib helpers
  cli.py / __main__.py   # `python -m synthex ...`
tests/                   # env, world-model, imagined-env, ppo, end-to-end smoke
```

## Scope (from the spec)

**In scope:** a single small environment, a compact world model trainable on one
CPU/GPU, an off-the-shelf-style PPO, one clean comparison + one ablation.
**Out of scope:** beating benchmarks, photorealistic/large environments, novel
RL algorithms, many environments. The staged structure is the mitigation: never
advance until the current checkpoint passes its sanity check, and keep the real
environment cheap so every claim is verifiable against ground truth.
