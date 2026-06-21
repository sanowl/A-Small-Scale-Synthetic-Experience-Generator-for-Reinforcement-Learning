"""M1 sanity: the real environment is an honest measuring stick."""

import numpy as np

from synthex.config import EnvConfig
from synthex.envs import GridWorld


def _fixed_cfg(**kw):
    return EnvConfig(randomize_start=False, randomize_start_goal=False, **kw)


def test_obs_shape_and_channels():
    env = GridWorld(_fixed_cfg(size=7, layout="barrier"))
    obs = env.reset()
    assert obs.shape == (4 * 7 * 7,)
    assert obs.dtype == np.float32
    # exactly one agent cell and one goal cell are active
    grid = obs.reshape(4, 7, 7)
    assert grid[0].sum() == 1.0
    assert grid[1].sum() == 1.0


def test_oracle_solves_every_layout_optimally():
    for layout in ["empty", "barrier", "lava"]:
        env = GridWorld(_fixed_cfg(layout=layout))
        env.reset(seed=0)
        done, steps, success = False, 0, False
        while not done:
            _, _, done, info = env.step(env.oracle_action())
            steps += 1
            success = info["success"]
        assert success, f"oracle failed on {layout}"
        assert steps == env.optimal_steps(), f"oracle suboptimal on {layout}"


def test_walls_block_movement():
    env = GridWorld(_fixed_cfg(layout="barrier"))
    env.reset()
    # stepping into the barrier column should sometimes be a no-op; position stays valid
    for a in range(4):
        before = env.agent
        env.step(a)
        assert 0 <= env.agent[0] < env.size and 0 <= env.agent[1] < env.size
        # if blocked, agent did not move into a wall
        assert env.agent not in env.walls
        env.agent = before  # reset position for next probe


def test_timeout_is_truncated_not_terminal():
    env = GridWorld(_fixed_cfg(layout="empty", max_steps=3))
    env.reset()
    info = {}
    done = False
    while not done:
        # spin in place by bouncing off the top wall
        _, _, done, info = env.step(0)
    assert info["truncated"] is True
    assert info["success"] is False


def test_decode_roundtrip():
    env = GridWorld(_fixed_cfg(layout="barrier"))
    obs = env.reset(seed=1)
    agent, goal = env.decode_obs(obs)
    assert agent == env.agent
    assert goal == env.goal


def test_randomize_start_keeps_goal_fixed():
    env = GridWorld(EnvConfig(randomize_start=True, layout="barrier", seed=0))
    goals = set()
    for _ in range(20):
        env.reset()
        goals.add(env.goal)
    assert len(goals) == 1  # goal never moves when only the start is randomized
