"""GridWorld — the cheap, instrumented *real* environment (Stage 1 / M1).

The ground-truth task and honest measuring stick. The simulator always holds the
full global state, so success / reward / the BFS oracle stay exact; what the
*agent* sees is controlled by ``obs_mode``.

Observation modes
-----------------
``full``        the whole grid as channels [agent, goal, wall, lava (, key,
                door, has_key)], flattened. Fully observed and (without slip)
                effectively a lookup table — the easy regime.

``egocentric``  a ``view_size`` × ``view_size`` window centred on the agent,
                channels [goal, wall/out-of-bounds, lava (, key, has_key)] — the
                full-mode features minus the (now redundant) agent channel —
                with the last ``frame_stack`` frames concatenated. The agent is
                always at the centre and the world scrolls; cells beyond the
                window are unseen, so the world model genuinely *cannot* be
                perfect — which is the point. Snapping is undefined here (the
                view has no fixed static structure), so it is disabled and the
                model must generate the whole next observation.

Interface (Gym-like): ``reset(seed)`` -> obs, ``step(action)`` -> (obs, reward,
done, info) with ``info["success"]`` and ``info["truncated"]``.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

N_ACTIONS = 4
# action -> (drow, dcol):  0 up, 1 down, 2 left, 3 right
_MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)

# full-mode channel order (agent first, so the WM next-cell metric can slice [0:hw])
AGENT_CH, GOAL_CH, WALL_CH, LAVA_CH = 0, 1, 2, 3
N_CHANNELS = 4  # base full-mode channels (without the key sub-goal)


def _build_layout(size: int, layout: str):
    """Return (start, goal, walls_set, lava_set) for a named layout."""
    walls: set[tuple[int, int]] = set()
    lava: set[tuple[int, int]] = set()

    if layout == "empty":
        start, goal = (0, 0), (size - 1, size - 1)
    elif layout == "barrier":
        start, goal = (0, 0), (0, size - 1)
        c = size // 2
        for r in range(0, size - 1):
            walls.add((r, c))
    elif layout == "lava":
        start, goal = (0, 0), (size - 1, size - 1)
        r, gap = size // 2, size // 2
        for c in range(size):
            if c != gap:
                lava.add((r, c))
    else:
        raise ValueError(f"unknown layout: {layout!r}")

    for s in (start, goal):
        walls.discard(s)
        lava.discard(s)
    return start, goal, walls, lava


class GridWorld:
    n_actions = N_ACTIONS

    def __init__(self, cfg):
        self.cfg = cfg
        self.size = cfg.size
        self.max_steps = cfg.max_steps
        self.slip_prob = cfg.slip_prob
        self.randomize = cfg.randomize_start_goal
        self.randomize_start = getattr(cfg, "randomize_start", False)

        self.obs_mode = getattr(cfg, "obs_mode", "full")
        self.view_size = getattr(cfg, "view_size", 5)
        self.frame_stack = max(1, getattr(cfg, "frame_stack", 1))
        self.key_door = getattr(cfg, "key_door", False)
        if self.obs_mode == "egocentric" and self.view_size % 2 == 0:
            raise ValueError("view_size must be odd")

        self._start, self._goal, self.walls, self.lava = _build_layout(cfg.size, cfg.layout)
        self._blocked = self.walls | self.lava
        self._rng = np.random.default_rng(cfg.seed)

        # key sub-goal placement (fixed): a cell far from the goal, not blocked
        self.key_start = None
        if self.key_door:
            self.key_start = self._choose_key_cell()
        self.key_pos = self.key_start

        # feature channels present in the observation (key sub-goal adds a key plane;
        # the "door" is virtual — the goal simply stays unrewarded until the key is held)
        self._features = ["goal", "wall", "lava"] + (["key"] if self.key_door else [])
        self.has_key_plane = self.key_door

        # channel counts per mode (used for snapping + reshaping)
        if self.obs_mode == "full":
            # [agent] + features + [has_key]
            self.n_channels = 1 + len(self._features) + (1 if self.has_key_plane else 0)
            self.obs_dim = self.n_channels * self.size * self.size
        else:
            # [features] + [has_key], windowed and frame-stacked (no agent channel)
            self.n_channels = len(self._features) + (1 if self.has_key_plane else 0)
            self.obs_dim = self.n_channels * self.view_size * self.view_size * self.frame_stack

        # Snapping is only valid for fully-observed grids whose ONLY dynamic channel
        # is the agent. Egocentric views scroll, and the key channel changes, so both
        # disable snapping — the world model must predict the full next observation.
        self.snappable = (self.obs_mode == "full") and (not self.key_door)

        self.agent = self._start
        self.goal = self._goal
        self.has_key = False
        self.t = 0
        self._frames: deque = deque(maxlen=self.frame_stack)

    # ------------------------------------------------------------- placement
    def _choose_key_cell(self):
        free = [
            (r, c) for r in range(self.size) for c in range(self.size)
            if (r, c) not in self._blocked and (r, c) != self._goal and (r, c) != self._start
        ]
        # pick the free cell farthest (Manhattan) from the goal for a real detour
        return max(free, key=lambda p: abs(p[0] - self._goal[0]) + abs(p[1] - self._goal[1]))

    # ------------------------------------------------------------- features
    def _feature_planes(self):
        """Current global feature planes (reflect key pickup)."""
        N = self.size
        planes = {
            "goal": np.zeros((N, N), np.float32),
            "wall": np.zeros((N, N), np.float32),
            "lava": np.zeros((N, N), np.float32),
        }
        planes["goal"][self.goal] = 1.0
        for (r, c) in self.walls:
            planes["wall"][r, c] = 1.0
        for (r, c) in self.lava:
            planes["lava"][r, c] = 1.0
        if self.key_door:
            planes["key"] = np.zeros((N, N), np.float32)
            if not self.has_key and self.key_pos is not None:
                planes["key"][self.key_pos] = 1.0
        return planes

    # ------------------------------------------------------------- obs
    def _full_obs(self) -> np.ndarray:
        N = self.size
        planes = self._feature_planes()
        grid = np.zeros((self.n_channels, N, N), np.float32)
        grid[AGENT_CH, self.agent[0], self.agent[1]] = 1.0
        ch = 1
        for name in self._features:
            grid[ch] = planes[name]
            ch += 1
        if self.has_key_plane:
            grid[ch] = float(self.has_key)
        return grid.reshape(-1)

    def _ego_frame(self) -> np.ndarray:
        """One egocentric window: features cropped around the agent (OOB = wall)."""
        rad = self.view_size // 2
        ar, ac = self.agent
        planes = self._feature_planes()
        chans = []
        for name in self._features:
            fill = 1.0 if name == "wall" else 0.0  # out-of-grid reads as wall
            padded = np.pad(planes[name], rad, constant_values=fill)
            chans.append(padded[ar : ar + self.view_size, ac : ac + self.view_size])
        if self.has_key_plane:
            chans.append(np.full((self.view_size, self.view_size), float(self.has_key), np.float32))
        return np.stack(chans, axis=0)

    def _stacked_ego_obs(self) -> np.ndarray:
        return np.concatenate([f.reshape(-1) for f in self._frames]).astype(np.float32)

    def _obs(self) -> np.ndarray:
        if self.obs_mode == "full":
            return self._full_obs()
        return self._stacked_ego_obs()

    # ------------------------------------------------------------- gymapi
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.randomize:
            free = [(r, c) for r in range(self.size) for c in range(self.size)
                    if (r, c) not in self._blocked]
            i, j = self._rng.choice(len(free), size=2, replace=False)
            self.agent, self.goal = free[i], free[j]
        elif self.randomize_start:
            self.goal = self._goal
            free = [(r, c) for r in range(self.size) for c in range(self.size)
                    if (r, c) not in self._blocked and (r, c) != self.goal
                    and (r, c) != self.key_start]
            self.agent = free[int(self._rng.integers(len(free)))]
        else:
            self.agent, self.goal = self._start, self._goal

        self.has_key = False
        self.key_pos = self.key_start
        self.t = 0

        if self.obs_mode == "egocentric":
            frame = self._ego_frame()
            self._frames = deque([frame.copy() for _ in range(self.frame_stack)],
                                 maxlen=self.frame_stack)
        return self._obs()

    def step(self, action: int):
        action = int(action)
        if self.slip_prob > 0 and self._rng.random() < self.slip_prob:
            action = int(self._rng.integers(N_ACTIONS))

        dr, dc = _MOVES[action]
        nr, nc = int(self.agent[0] + dr), int(self.agent[1] + dc)

        # grid edges and walls block movement (agent stays put)
        if not (0 <= nr < self.size and 0 <= nc < self.size) or (nr, nc) in self.walls:
            nr, nc = self.agent

        self.agent = (nr, nc)
        self.t += 1

        # key pickup
        if self.key_door and not self.has_key and self.agent == self.key_pos:
            self.has_key = True

        reward = -self.cfg.step_penalty
        done = False
        success = False
        truncated = False

        at_goal = self.agent == self.goal
        goal_open = (not self.key_door) or self.has_key
        if at_goal and goal_open:
            reward = self.cfg.goal_reward
            done = True
            success = True
        elif self.agent in self.lava:
            reward = -self.cfg.lava_penalty
            done = True
        elif self.t >= self.max_steps:
            done = True
            truncated = True

        if self.obs_mode == "egocentric":
            self._frames.append(self._ego_frame())
        return self._obs(), float(reward), bool(done), {"success": success, "truncated": truncated}

    # ---------------------------------------------------------------- oracle
    def _bfs_dist(self, goal):
        dist = -np.ones((self.size, self.size), dtype=np.int64)
        dist[goal[0], goal[1]] = 0
        q = deque([goal])
        while q:
            r, c = q.popleft()
            for dr, dc in _MOVES:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.size and 0 <= nc < self.size
                        and (nr, nc) not in self._blocked and dist[nr, nc] < 0):
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))
        return dist

    def oracle_action(self, agent=None, goal=None) -> int:
        """BFS-optimal action toward the current sub-goal (key first, then goal)."""
        agent = self.agent if agent is None else agent
        if self.key_door and not self.has_key:
            target = self.key_pos
        else:
            target = self.goal if goal is None else goal
        dist = self._bfs_dist(target)
        best_a, best_d = None, np.inf
        for a, (dr, dc) in enumerate(_MOVES):
            nr, nc = agent[0] + dr, agent[1] + dc
            if (0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in self.walls):
                d = dist[nr, nc]
                if 0 <= d < best_d:
                    best_d, best_a = d, a
        if best_a is None:
            return int(self._rng.integers(N_ACTIONS))
        return int(best_a)

    def optimal_steps(self) -> int:
        dist = self._bfs_dist(self._goal)
        d = dist[self._start[0], self._start[1]]
        return int(d) if d >= 0 else -1

    # --------------------------------------------------------------- helpers
    def decode_obs(self, obs: np.ndarray):
        """Pull (agent, goal) cells from a FULL-mode observation vector."""
        if self.obs_mode != "full":
            raise ValueError("decode_obs is only defined for obs_mode='full'")
        grid = np.asarray(obs, np.float32).reshape(self.n_channels, self.size, self.size)
        a = np.unravel_index(int(grid[AGENT_CH].argmax()), (self.size, self.size))
        g = np.unravel_index(int(grid[GOAL_CH].argmax()), (self.size, self.size))
        return (int(a[0]), int(a[1])), (int(g[0]), int(g[1]))


class EncodeWrapper:
    """Wrap an env so observations pass through an encoder before the agent.

    Used to transfer a latent-trained agent back to the real environment.
    """

    def __init__(self, env, encode_fn):
        self.env = env
        self.encode_fn = encode_fn
        self.n_actions = env.n_actions
        self.obs_dim = None

    def reset(self, seed: Optional[int] = None):
        z = self.encode_fn(self.env.reset(seed))
        self.obs_dim = z.shape[-1]
        return z

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        return self.encode_fn(obs), r, done, info

    def __getattr__(self, name):
        return getattr(self.env, name)
