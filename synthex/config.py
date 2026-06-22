"""Configuration dataclasses for every stage of the pipeline.

Defaults are tuned to produce a clear, fast result on a single CPU in a few
minutes. The ``quick()`` helper shrinks everything further for smoke tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass
class EnvConfig:
    size: int = 7
    layout: str = "barrier"          # "empty" | "barrier" | "lava"
    max_steps: int = 60
    step_penalty: float = 0.01       # subtracted each step (encourages short paths)
    goal_reward: float = 1.0
    lava_penalty: float = 1.0
    slip_prob: float = 0.0           # >0 makes dynamics stochastic (M5 ablation)
    randomize_start: bool = True     # random start each episode (goal fixed) -> smooth success metric
    randomize_start_goal: bool = False  # randomize BOTH (harder, goal-conditioned)
    # --- partial observability (the regime where the world model can't be a lookup) ---
    obs_mode: str = "full"           # "full" | "egocentric"
    view_size: int = 5               # egocentric window (odd); must be < size to be partial
    frame_stack: int = 1             # stack last N frames (cheap memory, no recurrence)
    key_door: bool = False           # key sub-goal: goal reward requires picking up the key first
    seed: int = 0


@dataclass
class DataConfig:
    n_transitions: int = 15000       # the ONLY real interactions the WM ever sees
    scripted_frac: float = 0.3       # fraction of actions from the BFS oracle
    holdout_frac: float = 0.1
    seed: int = 1


@dataclass
class WorldModelConfig:
    kind: str = "obs"                # "obs" (observation-space) | "latent" (JEPA-style)
    hidden_dim: int = 256
    latent_dim: int = 64             # only used when kind == "latent"
    n_layers: int = 2
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    reward_loss_weight: float = 1.0
    done_loss_weight: float = 1.0
    # latent-only regularizers (prevent representation collapse, BYOL/VICReg-style)
    ema_decay: float = 0.99
    var_loss_weight: float = 1.0
    cov_loss_weight: float = 0.04
    seed: int = 2


@dataclass
class PPOConfig:
    hidden_dim: int = 128
    n_layers: int = 2
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 2048
    update_epochs: int = 6
    minibatch_size: int = 256
    seed: int = 3


@dataclass
class ImaginationConfig:
    horizon: int = 40                # max imagined rollout length before reseed
    snap: bool = True                # project predicted obs back to a valid grid state
    seed_strategy: str = "dataset"   # "start" | "dataset" | "mixed" (real-state seeding)
    start_frac: float = 0.5          # P(seed from real start) when seed_strategy == "mixed"
    total_steps: int = 120000        # imagined steps of training (costs 0 real interactions)


@dataclass
class ExperimentConfig:
    target_success: float = 0.9      # the bar both conditions race to reach
    real_only_budget: int = 150000   # real-env training steps for the baseline
    finetune_budget: int = 12000     # real-env fine-tune steps after warm-start
    eval_episodes: int = 100         # eval rollouts (NOT counted as training interactions)
    eval_every: int = 4096           # log a measurement every N real training steps
    n_seeds: int = 5                 # repeats per condition -> mean±std bands (anti-noise)
    report_snap_off: bool = True     # also run the honest snap=False synthetic condition
    curve_points: int = 41           # resolution of the interpolated mean±std curves
    outdir: str = "runs/m4"
    device: str = "auto"


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    data: DataConfig = field(default_factory=DataConfig)
    wm: WorldModelConfig = field(default_factory=WorldModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    imag: ImaginationConfig = field(default_factory=ImaginationConfig)
    exp: ExperimentConfig = field(default_factory=ExperimentConfig)

    def quick(self) -> "Config":
        """A much smaller config for smoke testing the whole loop (~1 min)."""
        return Config(
            env=self.env,
            data=replace(self.data, n_transitions=4000),
            wm=replace(self.wm, epochs=15),
            ppo=replace(self.ppo, rollout_steps=1024, update_epochs=4),
            imag=replace(self.imag, total_steps=20000),
            exp=replace(
                self.exp,
                real_only_budget=30000,
                finetune_budget=4000,
                eval_episodes=40,
                eval_every=2048,
                n_seeds=2,
            ),
        )
