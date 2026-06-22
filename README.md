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

python -m synthex compare --quick         # smoke-run the entire loop (2 seeds, tiny)
python -m synthex compare                 # the full M4 headline experiment (5 seeds)
python -m synthex compare --slip 0.1      # the non-trivial regime — recommended headline
```

The comparison is **multi-seed by default** (`--seeds N`, default 5): each
condition is repeated over distinct seeds and plotted as **mean ± std bands**, so
the verdict survives PPO's seed variance rather than resting on one lucky run.

The synthetic condition is run **both with `snap` on and off**, and the verdict
is based on the honest **snap-off** curve (see *honest accounting* below).
`--no-snap-off` skips it (faster, less rigorous).

Everything lands in `runs/m4/`: `comparison.png` (banded), `comparison.csv` (every
seed/condition measurement), `summary.json` (per-condition mean±std
interactions-to-target, median speedup, support fraction, and a plain-English
verdict), `wm_metrics.json`, and checkpoints (from seed 0).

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

### Partial-observability regime (where the world model can't be a lookup table)

A 7×7 deterministic grid is the *easy* regime: with full observations the world
model is essentially a lookup and `snap` does the rest. The interesting science
starts when the model **can't** be near-perfect. Turn on an egocentric view and
stochastic dynamics:

```bash
# the agent sees only a 5×5 window around itself (4 stacked frames for memory),
# the world scrolls, and 10% of actions slip — the model must GENERATE the next
# observation, not look it up. Snapping is automatically disabled here.
python -m synthex compare --obs-mode egocentric --view 5 --frame-stack 4 --slip 0.1

python -m synthex compare --obs-mode egocentric --key-door   # + a key sub-goal
```

Under partial observability the model cannot see what the agent can't, so
imagined rollouts genuinely drift — this is where the horizon / fidelity-threshold
questions stop being trivial and model exploitation actually bites. The
`--key-door` flag adds a key sub-goal (the goal is unrewarded until the key is
picked up); `has_key` is observed, so it's a sub-goal task rather than a memory
test — a hidden key requiring a recurrent policy/model is the next rung.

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
  both conditions pay the same eval cost, on a dedicated eval env with a fixed
  seed so both are scored on the identical episodes. The synthetic curve
  *starts* at x = offline-dataset-size.
- **Multi-seed or it didn't happen.** A single PPO run per condition is inside
  the noise band, so a one-seed "speedup" is not a result. The comparison
  repeats every condition over `n_seeds` seeds (distinct seeds threaded into
  data, world model, *and* PPO init) and reports mean ± std; the verdict is
  cross-seed (support fraction + median speedup), not a single number.
- **The `snap` subsidy — why snap-off is the headline.** With `snap` on, the
  static channels of every imagined state (walls / goal / lava) are copied from
  a **real** seed observation; the world model only has to predict the agent's
  next cell. That is a real-data subsidy the synthetic condition isn't charged
  for, and it inflates the result. So the comparison reports **both** snap-on and
  snap-off curves and bases the verdict on **snap-off**, where the model must
  generate the entire next state. The snap-on/snap-off gap *is* the size of the
  subsidy, shown on the plot.
- **Run the non-trivial regime.** With `slip_prob = 0` the dynamics are
  deterministic and the obs world model becomes a near-perfect lookup, so the
  mechanism is barely tested. The interesting result is at `slip_prob > 0`
  (`--slip 0.1`), where the model must actually generalize — treat that as the
  headline, not the footnote.
- **Compounding error.** Autoregressive rollouts drift. Controls: a short
  re-seeding `horizon` and (obs models only) `snap`. The `horizon` ablation
  turns them off to surface the collapse-in-reality failure mode.

### Known limitations (read before trusting a number)

- **"Imagined success" is self-assessed.** During imagination, an episode's
  success is defined by the world model's *own* done+reward prediction — logs
  labelled `imagined(self-assessed)` are the model grading itself, exactly the
  "great in imagination, collapses in reality" mirage. Only the real-env eval
  curves are trustworthy.
- **Seed-state bias.** Imagination is seeded from dataset states, and the dataset
  is `scripted_frac` (default 30%) BFS-oracle, so seed states skew toward the
  optimal-path manifold. The imagination-trained agent may under-learn recovery
  from the off-path states a real learning policy visits early — a plausible
  reason transfer can underperform what M2 fidelity suggests. Sweep
  `seed_strategy` / `scripted_frac` before drawing strong conclusions.
- **Latent collapse.** Per-dim variance can look healthy while the encoder
  collapses to a low-rank subspace. `wm_metrics.json` reports `latent_eff_rank`
  and `latent_mean_cos`, and the `latent_vs_obs` ablation flags a collapsed run
  so you don't compare against a degenerate encoder.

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
