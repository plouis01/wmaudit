"""9x9 Grid World L0-L5 Exactly-Solvable Physical World-Model Benchmark Suite.

Levels:
  L0 (empty):      9x9 empty board, 1-step cardinal + stay movement, uniform policy.
  L1 (maze):       9x9 S-maze with two interior walls & 1-cell doorways, uniform policy.
  L2 (distractor): L1 maze + fast random background flicker + large slow drifting red distractor.
  L3 (push):       9x9 board + pushable green block (sparse contact, irreversible corners).
  L4 (stochastic): 9x9 board with 50/50 bimodal perpendicular slip on non-stay actions.
  L5 (biased_po):  9x9 board with hidden episode-constant wind (partial obs) + 80% biased policy.

All levels render crisp 72x72x3 uint8 RGB frames (8x8 pixels per cell) and accept
2D continuous actions in [-1, 1]^2 (mapped to nearest cardinal direction or stay)
so standard continuous-action planners (e.g. LeWM CEM) run natively.
"""

from __future__ import annotations

import numpy as np

GRID_SIZE = 9
CELL_PX = 8
IMG_SIZE = GRID_SIZE * CELL_PX  # 72

# 5 discrete actions: 0=stay, 1=up(-1,0), 2=down(+1,0), 3=left(0,-1), 4=right(0,+1)
ACTION_DELTAS = np.array(
    [
        [0, 0],
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
    ],
    dtype=np.int32,
)
ACTION_VECS = ACTION_DELTAS.astype(np.float32)  # (5, 2) in {-1, 0, 1}

# Clockwise 90-deg rotation for L4 bimodal slip: up->right, right->down, down->left, left->up
CW_ACTION = {0: 0, 1: 4, 4: 2, 2: 3, 3: 1}


def make_l1_walls() -> np.ndarray:
    """Boolean (9, 9) mask of S-maze interior walls (True = wall)."""
    w = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    # Wall at col 3 with 1-cell doorway at row 1
    w[:, 3] = True
    w[1, 3] = False
    # Wall at col 5 with 1-cell doorway at row 7
    w[:, 5] = True
    w[7, 5] = False
    return w


L1_WALLS = make_l1_walls()


def continuous_to_discrete_action(act_vec: np.ndarray, deadzone: float = 0.25) -> int:
    """Map continuous 2D action (dr, dc) in [-1, 1]^2 to discrete action index 0..4."""
    dr, dc = float(act_vec[0]), float(act_vec[1])
    if max(abs(dr), abs(dc)) < deadzone:
        return 0
    if abs(dr) >= abs(dc):
        return 1 if dr < 0 else 2
    return 3 if dc < 0 else 4


class Grid9Env:
    """Unified 9x9 physical benchmark supporting levels L0..L5."""

    LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")

    def __init__(self, level: str = "l0", seed: int = 0):
        level = level.lower()
        assert level in self.LEVELS, f"Unknown level {level}; expected one of {self.LEVELS}"
        self.level = level
        self.rng = np.random.default_rng(seed)
        self.walls = L1_WALLS.copy() if level in ("l1", "l2") else np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        self.free_cells = np.argwhere(~self.walls)  # (N_free, 2)

        # Dynamic state
        self.agent = np.array([4, 4], dtype=np.int32)
        self.block = np.array([4, 5], dtype=np.int32)
        self.slow_pos = np.array([1.0, 1.0], dtype=np.float32)  # continuous slow distractor (L2)
        self.slow_vel = np.array([0.2, 0.15], dtype=np.float32)
        self.fast_pattern = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.int16)
        self.wind_idx = 0  # 1..4 for L5
        self.waypoint = np.array([4, 4], dtype=np.int32)  # for L5 biased policy
        self.step_count = 0
        self.last_slipped = 0

        # Precompute circle mask inside an 8x8 cell
        yy, xx = np.mgrid[0:CELL_PX, 0:CELL_PX]
        self._circle_mask = ((yy - 3.5) ** 2 + (xx - 3.5) ** 2) <= 3.1 ** 2

    def _in_bounds_and_free(self, r: int, c: int) -> bool:
        return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE and (not self.walls[r, c])

    def reset(self, seed: int | None = None, state: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.last_slipped = 0

        if state is not None:
            self.agent = np.array(state["agent"], dtype=np.int32)
            if "block" in state:
                self.block = np.array(state["block"], dtype=np.int32)
            if "wind_idx" in state:
                self.wind_idx = int(state["wind_idx"])
        else:
            if self.level == "l3":
                # Sample distinct interior cell for block so it's not immediately corner-locked
                b_r = int(self.rng.integers(1, GRID_SIZE - 1))
                b_c = int(self.rng.integers(1, GRID_SIZE - 1))
                self.block = np.array([b_r, b_c], dtype=np.int32)
                while True:
                    idx = int(self.rng.integers(len(self.free_cells)))
                    pos = self.free_cells[idx]
                    if not np.array_equal(pos, self.block):
                        self.agent = pos.copy()
                        break
            else:
                idx = int(self.rng.integers(len(self.free_cells)))
                self.agent = self.free_cells[idx].copy()

            if self.level == "l5":
                self.wind_idx = int(self.rng.integers(1, 5))
                self.waypoint = self.free_cells[int(self.rng.integers(len(self.free_cells)))].copy()

        # Exogenous distractors for L2
        if self.level == "l2":
            self.slow_pos = self.rng.uniform(0.5, GRID_SIZE - 1.5, size=2).astype(np.float32)
            ang = float(self.rng.uniform(0, 2 * np.pi))
            self.slow_vel = np.array([0.22 * np.cos(ang), 0.22 * np.sin(ang)], dtype=np.float32)
            self._update_fast_pattern()

        return self.render(), self.get_state_vec()

    def _update_fast_pattern(self):
        # Fast exogenous background flicker: random tint per cell every step
        self.fast_pattern = self.rng.integers(-45, 46, size=(GRID_SIZE, GRID_SIZE, 3), dtype=np.int16)

    def _step_exogenous(self):
        if self.level != "l2":
            return
        # Slow smooth drifting distractor with soft bounce + tiny angular jitter
        ang_jitter = float(self.rng.normal(0.0, 0.12))
        c, s = np.cos(ang_jitter), np.sin(ang_jitter)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        self.slow_vel = rot @ self.slow_vel
        nxt = self.slow_pos + self.slow_vel
        for axis in (0, 1):
            if nxt[axis] < 0.0 or nxt[axis] > GRID_SIZE - 2.0:
                self.slow_vel[axis] *= -1.0
                nxt[axis] = np.clip(nxt[axis], 0.0, GRID_SIZE - 2.0)
        self.slow_pos = nxt
        self._update_fast_pattern()

    def sample_behavior_action(self) -> int:
        """Sample discrete action from the level's reference behavior policy mu(a|s)."""
        if self.level == "l3":
            # Mildly block-seeking exploration so ~6-8% of transitions push the block
            # while keeping the block in the interior and covering the full 9x9 board.
            if self.rng.random() < 0.25:
                dr = int(self.block[0] - self.agent[0])
                dc = int(self.block[1] - self.agent[1])
                cands = []
                if dr < 0:
                    cands.append(1)
                elif dr > 0:
                    cands.append(2)
                if dc < 0:
                    cands.append(3)
                elif dc > 0:
                    cands.append(4)
                if cands:
                    return int(cands[int(self.rng.integers(len(cands)))])
            return int(self.rng.integers(0, 5))
        if self.level == "l5":
            # 80% greedy toward current waypoint, 20% uniform exploration
            if np.array_equal(self.agent, self.waypoint):
                self.waypoint = self.free_cells[int(self.rng.integers(len(self.free_cells)))].copy()
            if self.rng.random() < 0.80:
                dr = int(self.waypoint[0] - self.agent[0])
                dc = int(self.waypoint[1] - self.agent[1])
                cands = []
                if dr < 0:
                    cands.append(1)
                elif dr > 0:
                    cands.append(2)
                if dc < 0:
                    cands.append(3)
                elif dc > 0:
                    cands.append(4)
                if cands:
                    return int(cands[int(self.rng.integers(len(cands)))])
            return int(self.rng.integers(0, 5))
        return int(self.rng.integers(0, 5))

    def step(self, action: int | np.ndarray):
        if isinstance(action, np.ndarray):
            a = continuous_to_discrete_action(action)
        else:
            a = int(action)
        self.step_count += 1
        self.last_slipped = 0

        eff_a = a
        if self.level == "l4" and a != 0:
            if self.rng.random() < 0.5:
                eff_a = CW_ACTION[a]
                self.last_slipped = 1

        dr, dc = int(ACTION_DELTAS[eff_a, 0]), int(ACTION_DELTAS[eff_a, 1])
        nr, nc = int(self.agent[0] + dr), int(self.agent[1] + dc)

        if self.level == "l3":
            if nr == self.block[0] and nc == self.block[1]:
                br, bc = int(self.block[0] + dr), int(self.block[1] + dc)
                if self._in_bounds_and_free(br, bc):
                    self.block[0], self.block[1] = br, bc
                    self.agent[0], self.agent[1] = nr, nc
            elif self._in_bounds_and_free(nr, nc):
                self.agent[0], self.agent[1] = nr, nc
        else:
            if self._in_bounds_and_free(nr, nc):
                self.agent[0], self.agent[1] = nr, nc

        # L5 hidden episode-constant wind drift: i.i.d. Bernoulli(p=0.3) each step (no parity clock)
        if self.level == "l5" and (self.rng.random() < 0.30):
            wdr, wdc = int(ACTION_DELTAS[self.wind_idx, 0]), int(ACTION_DELTAS[self.wind_idx, 1])
            wr, wc = int(self.agent[0] + wdr), int(self.agent[1] + wdc)
            if self._in_bounds_and_free(wr, wc):
                self.agent[0], self.agent[1] = wr, wc

        self._step_exogenous()
        return self.render(), self.get_state_vec()

    def get_state_vec(self) -> np.ndarray:
        """Ground-truth state vector for exact diagnostics (always 6D float32)."""
        # [agent_r, agent_c, aux1, aux2, aux3, aux4]
        ar, ac = float(self.agent[0]), float(self.agent[1])
        if self.level == "l2":
            fast_mean = float(self.fast_pattern.mean())
            fast_std = float(self.fast_pattern.std())
            return np.array([ar, ac, float(self.slow_pos[0]), float(self.slow_pos[1]), fast_mean, fast_std], dtype=np.float32)
        if self.level == "l3":
            return np.array([ar, ac, float(self.block[0]), float(self.block[1]), 0.0, 0.0], dtype=np.float32)
        if self.level == "l4":
            return np.array([ar, ac, float(self.last_slipped), 0.0, 0.0, 0.0], dtype=np.float32)
        if self.level == "l5":
            wdr, wdc = float(ACTION_DELTAS[self.wind_idx, 0]), float(ACTION_DELTAS[self.wind_idx, 1])
            return np.array([ar, ac, wdr, wdc, float(self.waypoint[0]), float(self.waypoint[1])], dtype=np.float32)
        return np.array([ar, ac, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def render(self) -> np.ndarray:
        """Render crisp 72x72x3 uint8 RGB image."""
        img = np.full((IMG_SIZE, IMG_SIZE, 3), 235, dtype=np.int16)

        # Subtle grid lines
        img[::CELL_PX, :, :] = 210
        img[:, ::CELL_PX, :] = 210

        # L2 fast exogenous background flicker
        if self.level == "l2":
            fp = np.repeat(np.repeat(self.fast_pattern, CELL_PX, axis=0), CELL_PX, axis=1)
            img = np.clip(img + fp, 0, 255)

        # L1/L2 walls
        if self.level in ("l1", "l2"):
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    if self.walls[r, c]:
                        r0, c0 = r * CELL_PX, c * CELL_PX
                        img[r0 : r0 + CELL_PX, c0 : c0 + CELL_PX] = (45, 52, 64)

        # L2 large slow red-orange exogenous distractor (2x2 cells = 16x16 px, drawn behind agent)
        if self.level == "l2":
            sr = int(round(float(self.slow_pos[0]) * CELL_PX))
            sc = int(round(float(self.slow_pos[1]) * CELL_PX))
            sr = max(0, min(IMG_SIZE - 2 * CELL_PX, sr))
            sc = max(0, min(IMG_SIZE - 2 * CELL_PX, sc))
            img[sr : sr + 2 * CELL_PX, sc : sc + 2 * CELL_PX] = (230, 75, 55)

        # L3 pushable green block
        if self.level == "l3":
            br0, bc0 = int(self.block[0]) * CELL_PX, int(self.block[1]) * CELL_PX
            img[br0 + 1 : br0 + CELL_PX - 1, bc0 + 1 : bc0 + CELL_PX - 1] = (46, 175, 92)

        # Agent: crisp blue circle
        ar0, ac0 = int(self.agent[0]) * CELL_PX, int(self.agent[1]) * CELL_PX
        patch = img[ar0 : ar0 + CELL_PX, ac0 : ac0 + CELL_PX]
        patch[self._circle_mask] = (38, 110, 235)
        img[ar0 : ar0 + CELL_PX, ac0 : ac0 + CELL_PX] = patch

        return np.clip(img, 0, 255).astype(np.uint8)


# ============================================================================
# Exact Analytical Ground-Truth Solvers (for L0, L1, L2, L3, L4)
# ============================================================================

def exact_shortest_path_matrix(level: str) -> tuple[np.ndarray, dict]:
    """Compute exact shortest-path distance matrix D[i, j] via BFS for L0/L1/L2/L4 (N<=81)."""
    assert level in ("l0", "l1", "l2", "l4"), "Use sparse BFS for L3"
    walls = L1_WALLS if level in ("l1", "l2") else np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    free = [tuple(x) for x in np.argwhere(~walls)]
    idx_map = {pos: i for i, pos in enumerate(free)}
    n = len(free)
    dist = np.full((n, n), np.inf, dtype=np.float32)
    for i, (r, c) in enumerate(free):
        dist[i, i] = 0.0
        q = [(r, c)]
        head = 0
        while head < len(q):
            cr, cc = q[head]
            head += 1
            ci = idx_map[(cr, cc)]
            for a in range(1, 5):
                nr, nc = cr + int(ACTION_DELTAS[a, 0]), cc + int(ACTION_DELTAS[a, 1])
                if (nr, nc) in idx_map:
                    ni = idx_map[(nr, nc)]
                    if dist[i, ni] > dist[i, ci] + 1:
                        dist[i, ni] = dist[i, ci] + 1
                        q.append((nr, nc))
    return dist, idx_map


def exact_transition_matrix(level: str) -> tuple[np.ndarray, dict]:
    """Exact 1-step base transition matrix P[i, j] = P(s'=j | s=i) under uniform policy."""
    assert level in ("l0", "l1", "l2", "l4")
    walls = L1_WALLS if level in ("l1", "l2") else np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    free = [tuple(x) for x in np.argwhere(~walls)]
    idx_map = {pos: i for i, pos in enumerate(free)}
    n = len(free)
    P = np.zeros((n, n), dtype=np.float64)
    for i, (r, c) in enumerate(free):
        for a in range(5):
            if level == "l4" and a != 0:
                effs = [(a, 0.5), (CW_ACTION[a], 0.5)]
            else:
                effs = [(a, 1.0)]
            for ea, prob in effs:
                nr, nc = r + int(ACTION_DELTAS[ea, 0]), c + int(ACTION_DELTAS[ea, 1])
                j = idx_map[(nr, nc)] if (nr, nc) in idx_map else i
                P[i, j] += (1.0 / 5.0) * prob
    return P, idx_map
