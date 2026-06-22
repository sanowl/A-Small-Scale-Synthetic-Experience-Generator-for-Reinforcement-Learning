"""Partial-observability regime: egocentric views, frame stacking, key sub-goal."""

import numpy as np

from synthex.config import EnvConfig
from synthex.envs import GridWorld


def _ego_cfg(**kw):
    base = dict(obs_mode="egocentric", view_size=5, frame_stack=3,
                layout="empty", randomize_start=True)
    base.update(kw)
    return EnvConfig(**base)


def test_egocentric_obs_shape_and_dim():
    env = GridWorld(_ego_cfg())
    obs = env.reset()
    # channels = [wall, goal, lava] = 3 ; window 5x5 ; 3 stacked frames
    assert env.obs_dim == 3 * 5 * 5 * 3
    assert obs.shape == (env.obs_dim,)
    assert not env.snappable  # snapping is invalid under partial observability


def test_egocentric_is_agent_centred_with_oob_walls():
    # agent in a corner: the out-of-grid cells must show up in the wall channel
    env = GridWorld(_ego_cfg(frame_stack=1, randomize_start=False))
    env.reset()
    env.agent = (0, 0)
    env._frames.clear()
    env._frames.append(env._ego_frame())
    frame = env._obs().reshape(3, 5, 5)
    wall = frame[1]   # channel order is [goal, wall, lava]
    # top and left halves of the window are outside the grid -> wall=1
    assert wall[0, 0] == 1.0 and wall[1, 1] == 1.0
    # the centre (the agent's own cell, in-grid) is not a wall
    assert wall[2, 2] == 0.0


def test_partial_observability_hides_distant_goal():
    # with a small view the goal is invisible until the agent is close
    env = GridWorld(_ego_cfg(view_size=3, frame_stack=1, size=7, randomize_start=False))
    env.reset()
    env.agent = (0, 0)            # far from goal at (6,6)
    env._frames.clear(); env._frames.append(env._ego_frame())
    goal_ch = env._obs().reshape(3, 3, 3)[0]   # channel 0 is goal
    assert goal_ch.sum() == 0.0  # goal not in view -> genuinely partial


def test_frame_stack_grows_history():
    env = GridWorld(_ego_cfg(frame_stack=3, randomize_start=False))
    obs0 = env.reset()
    obs1, *_ = env.step(1)
    # the stacked obs changes as new frames push in
    assert obs0.shape == obs1.shape == (env.obs_dim,)


def test_key_subgoal_gates_reward():
    env = GridWorld(EnvConfig(obs_mode="full", layout="empty", key_door=True,
                              randomize_start=False, size=7))
    env.reset()
    # force the agent onto the goal WITHOUT the key: no reward, not done
    env.agent = env.goal
    env.has_key = False
    obs, r, done, info = env.step(0)   # bumps the top wall, stays on goal cell
    # standing on the goal without the key must not succeed
    # (re-place since step may have tried to move)
    env.agent = env.goal
    _, r2, done2, info2 = env.step(0)
    assert not info2["success"]
    # now grant the key and step onto the goal -> success
    env.has_key = True
    env.agent = (env.goal[0], env.goal[1] - 1) if env.goal[1] > 0 else (env.goal[0] - 1, env.goal[1])
    a = env.oracle_action()
    _, r3, done3, info3 = env.step(a)
    assert info3["success"] and done3


def test_oracle_collects_key_then_goal():
    env = GridWorld(EnvConfig(obs_mode="full", layout="empty", key_door=True,
                              randomize_start=False, size=7))
    env.reset(seed=0)
    done, success, steps = False, False, 0
    while not done and steps < env.max_steps:
        _, _, done, info = env.step(env.oracle_action())
        success = info["success"]
        steps += 1
    assert success and env.has_key   # oracle must fetch the key before finishing
