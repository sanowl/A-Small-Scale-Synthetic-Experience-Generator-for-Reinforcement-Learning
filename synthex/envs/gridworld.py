"""GridWorld — the cheap, instrumented *real* environment (Stage 1 / M1).

This is the ground-truth task and the honest measuring stick. It is deliberately
trivial so that every claim about the world model can be checked against truth.

Observation
-----------
A multi-channel grid, flattened to a float32 vector. Channels:

    0  agent position   (the only channel that changes within an episode)
    1  goal  position
    2  walls
    3  lava

Only channel 0 is dynamic, which makes the dynamics-learning problem clean:
"given where I am and which way I push, where do I end up?"

Interface (Gym-like)
--------------------
    reset(seed=None) -> obs
    step(action)     -> (obs, reward, done, info)   # info["success"] is the boolean

Rewards
-------
    reach goal : +goal_reward, done, success=True
    step lava  : -lava_penalty, done, success=False
    otherwise  : -step_penalty
    timeout    : done, success=False

The env also exposes a BFS ``oracle_action`` used (a) to inject goal-reaching
transitions into the offline dataset and (b) as an optimal reference policy.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

N_ACTIONS = 4
# action -> (drow, dcol):  0 up, 1 down, 2 left, 3 right
_MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)
N_CHANNELS = 4
AGENT_CH, GOAL_CH, WALL_CH, LAVA_CH = 0, 1, 2, 3


def _build_layout(size: int, layout: str):
    """Return (start, goal, walls_set, lava_set) for a named layout.

    Layouts are chosen to be solvable and to give the world model something
    non-trivial to learn (e.g. "moving into a wall keeps you put").
    """
    walls: set[tuple[int, int]] = set()
    lava: set[tuple[int, int]] = set()

    if layout == "empty":
        start = (0, 0)
        goal = (size - 1, size - 1)

    elif layout == "barrier":
        # Vertical wall down column size//2, with a gap in the bottom row, so the
        # agent must detour: down, around the barrier, and back up to the goal.
        start = (0, 0)
        goal = (0, size - 1)
        c = size // 2
        for r in range(0, size - 1):
            walls.add((r, c))

    elif layout == "lava":
        # A lava river across the middle row with a single safe crossing.
        start = (0, 0)
        goal = (size - 1, size - 1)
        r = size // 2
        gap = size // 2
        for c in range(size):
            if c != gap:
                lava.add((r, c))

    else:
        raise ValueError(f"unknown layout: {layout!r}")

    walls.discard(start)
    walls.discard(goal)
    lava.discard(start)
    lava.discard(goal)
    return start, goal, walls, lava


class GridWorld:
    """A small deterministic (optionally slippery) gridworld."""

    n_actions = N_ACTIONS

    def __init__(self, cfg):
        self.cfg = cfg
        self.size = cfg.size
        self.max_steps = cfg.max_steps
        self.slip_prob = cfg.slip_prob
        self.randomize = cfg.randomize_start_goal
        self.randomize_start = getattr(cfg, "randomize_start", False)

        self._start, self._goal, self.walls, self.lava = _build_layout(cfg.size, cfg.layout)
        self._blocked = self.walls | self.lava  # impassable for BFS / static map

        self.obs_dim = N_CHANNELS * self.size * self.size
        self._rng = np.random.default_rng(cfg.seed)

        # static channels are reused every step to avoid reallocation
        self._static = np.zeros((N_CHANNELS, self.size, self.size), dtype=np.float32)
        for (r, c) in self.walls:
            self._static[WALL_CH, r, c] = 1.0
        for (r, c) in self.lava:
            self._static[LAVA_CH, r, c] = 1.0

        self.agent = self._start
        self.goal = self._goal
        self.t = 0

    # ------------------------------------------------------------------ obs
    def _make_obs(self, agent, goal) -> np.ndarray:
        grid = self._static.copy()
        grid[GOAL_CH, goal[0], goal[1]] = 1.0
        grid[AGENT_CH, agent[0], agent[1]] = 1.0
        return grid.reshape(-1)

    def _obs(self) -> np.ndarray:
        return self._make_obs(self.agent, self.goal)

    # ---------------------------------------------------------------- gymapi
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.randomize:
            # randomize BOTH start and goal (goal-conditioned navigation)
            free = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
                if (r, c) not in self._blocked
            ]
            i, j = self._rng.choice(len(free), size=2, replace=False)
            self.agent, self.goal = free[i], free[j]
        elif self.randomize_start:
            # random start, fixed goal -> success rate is a smooth competence metric
            self.goal = self._goal
            free = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
                if (r, c) not in self._blocked and (r, c) != self.goal
            ]
            i = int(self._rng.integers(len(free)))
            self.agent = free[i]
        else:
            self.agent, self.goal = self._start, self._goal
        self.t = 0
        return self._obs()

    def step(self, action: int):
        action = int(action)
        if self.slip_prob > 0 and self._rng.random() < self.slip_prob:
            action = int(self._rng.integers(N_ACTIONS))

        dr, dc = _MOVES[action]
        nr, nc = self.agent[0] + dr, self.agent[1] + dc

        # walls and grid edges block movement (agent stays put)
        if not (0 <= nr < self.size and 0 <= nc < self.size) or (nr, nc) in self.walls:
            nr, nc = self.agent

        self.agent = (nr, nc)
        self.t += 1

        reward = -self.cfg.step_penalty
        done = False
        success = False
        truncated = False

        if self.agent == self.goal:
            reward = self.cfg.goal_reward
            done = True
            success = True
        elif self.agent in self.lava:
            reward = -self.cfg.lava_penalty
            done = True
        elif self.t >= self.max_steps:
            done = True
            truncated = True       # timeout, not a true terminal -> bootstrap value

        return self._obs(), float(reward), bool(done), {"success": success, "truncated": truncated}

    # ---------------------------------------------------------------- oracle
    def _bfs_dist(self, goal):
        """Shortest-path distance from every free cell to ``goal`` (BFS)."""
        dist = -np.ones((self.size, self.size), dtype=np.int64)
        dist[goal[0], goal[1]] = 0
        q = deque([goal])
        while q:
            r, c = q.popleft()
            for dr, dc in _MOVES:
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.size
                    and 0 <= nc < self.size
                    and (nr, nc) not in self._blocked
                    and dist[nr, nc] < 0
                ):
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))
        return dist

    def oracle_action(self, agent=None, goal=None) -> int:
        """A BFS-optimal action from ``agent`` toward ``goal`` (random if stuck)."""
        agent = self.agent if agent is None else agent
        goal = self.goal if goal is None else goal
        dist = self._bfs_dist(goal)
        best_a, best_d = None, np.inf
        for a, (dr, dc) in enumerate(_MOVES):
            nr, nc = agent[0] + dr, agent[1] + dc
            if 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in self.walls:
                d = dist[nr, nc]
                if d >= 0 and d < best_d:
                    best_d, best_a = d, a
        if best_a is None:
            return int(self._rng.integers(N_ACTIONS))
        return int(best_a)

    def optimal_steps(self) -> int:
        """BFS distance from start to goal (length of the optimal path)."""
        dist = self._bfs_dist(self._goal)
        d = dist[self._start[0], self._start[1]]
        return int(d) if d >= 0 else -1

    # --------------------------------------------------------------- helpers
    def decode_obs(self, obs: np.ndarray):
        """Inverse of ``_make_obs``: pull (agent, goal) cells out of a vector."""
        grid = np.asarray(obs, dtype=np.float32).reshape(N_CHANNELS, self.size, self.size)
        a = np.unravel_index(int(grid[AGENT_CH].argmax()), (self.size, self.size))
        g = np.unravel_index(int(grid[GOAL_CH].argmax()), (self.size, self.size))
        return (int(a[0]), int(a[1])), (int(g[0]), int(g[1]))


class EncodeWrapper:
    """Wrap an env so observations are passed through an encoder before the agent.

    Used to transfer a *latent*-trained agent back to the real environment: the
    agent expects latent vectors, so we encode each real observation with the
    world model's encoder. Transparently forwards ``info`` (incl. success).
    """

    def __init__(self, env, encode_fn):
        self.env = env
        self.encode_fn = encode_fn
        self.n_actions = env.n_actions
        self.obs_dim = None  # determined by encoder output; set lazily

    def reset(self, seed: Optional[int] = None):
        z = self.encode_fn(self.env.reset(seed))
        self.obs_dim = z.shape[-1]
        return z

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        return self.encode_fn(obs), r, done, info

    def __getattr__(self, name):
        return getattr(self.env, name)
