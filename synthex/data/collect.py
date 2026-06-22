"""Stage 2 / M2 input — collect an offline transition dataset.

Run a behaviour policy in the real environment and log transitions. This is the
*only* real-environment data the world model ever sees during training, so its
size is the real-interaction cost we charge the synthetic condition at plot time.

The behaviour policy is a mix of random exploration and the BFS oracle
(``scripted_frac``). The random part covers the state space; the scripted part
guarantees the dataset actually contains goal-reaching transitions, without
which the reward head would never see a +goal_reward example.
"""

from __future__ import annotations

import numpy as np

from synthex.envs import GridWorld


def collect_dataset(env: GridWorld, n_transitions: int, scripted_frac: float, seed: int):
    """Roll a mixed random/scripted policy and return a dict of stacked arrays."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)

    obs_buf, act_buf, next_buf, rew_buf, done_buf = [], [], [], [], []
    n_episodes = 0
    n_goal = 0
    obs = env.reset()

    while len(obs_buf) < n_transitions:
        if rng.random() < scripted_frac:
            action = env.oracle_action()
        else:
            action = int(rng.integers(env.n_actions))

        next_obs, reward, done, info = env.step(action)

        # Store TERMINAL-only done (goal / lava), excluding timeout truncation.
        # Timeout depends on the step counter, not on (obs, action), so it is
        # unpredictable from a transition and would only inject label noise into
        # the done head — which the imagined env then reads as a real termination.
        terminal = bool(done and not info.get("truncated", False))

        obs_buf.append(obs)
        act_buf.append(action)
        next_buf.append(next_obs)
        rew_buf.append(reward)
        done_buf.append(terminal)

        if done:
            n_episodes += 1
            n_goal += int(info["success"])
            obs = env.reset()
        else:
            obs = next_obs

    data = {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "action": np.asarray(act_buf, dtype=np.int64),
        "next_obs": np.asarray(next_buf, dtype=np.float32),
        "reward": np.asarray(rew_buf, dtype=np.float32),
        "done": np.asarray(done_buf, dtype=np.float32),
    }
    data = {k: v[:n_transitions] for k, v in data.items()}

    stats = {
        "n_transitions": int(n_transitions),
        "n_episodes": int(n_episodes),
        "n_goal_reaching_episodes": int(n_goal),
        "frac_goal_transitions": float((data["reward"] > 0.5).mean()),
        "frac_done_transitions": float(data["done"].mean()),
        "scripted_frac": float(scripted_frac),
    }
    return data, stats


def save_dataset(path: str, data: dict) -> None:
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **data)


def load_dataset(path: str) -> dict:
    raw = np.load(path)
    return {k: raw[k] for k in raw.files}
