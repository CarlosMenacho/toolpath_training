import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..dataset import LoadDataset
from .observation import Observation
from .actions import ActionSpace, Cell
from .rewards import Rewards


class Environment:
    """Coverage of one grid: the agent moves one cell per step and fills the
    free cells it visits. The episode ends when every free cell is filled
    (terminated), after max_steps, or after max_idle steps in a row without
    a new cell (both truncated).

    Usage:
        env = Environment(cfg)              # samples from the train split
        obs, info = env.reset()             # random grid of the split
        obs, info = env.reset(grid=my_grid) # a given grid, e.g. for evaluation
        obs, reward, terminated, truncated, info = env.step(action)
        env.loader.data["val"]              # the loaded splits

    info (Gymnasium style) holds:
        "coverage"     float, fraction of free cells filled
        "n_steps"      int, steps taken this episode
        "action_mask"  np.ndarray[bool], shape (4,), moves that stay on grid
        "stuck"        bool, True if max_idle ended the episode

    Config read from cfg:
        cfg.dataset            LoadDataset             (required)
        cfg.rewards            Rewards(**cfg.rewards)  (default Rewards())
        cfg.env.pad_to         Observation padding     (default None)
        cfg.env.centered       agent-centred view      (True / False)
        cfg.env.max_steps      step limit              (default None)
        cfg.env.max_idle       stuck limit, 0 = off    (default None)
        cfg.env.sample_seed    shape sampler seed      (default None)
    """

    def __init__(self, cfg: DictConfig, split: str = "train") -> None:
        """
        Args:
            cfg: the full run config (configs/config.yaml).
            split: split reset() samples from, "train", "val" or "test".

        Missing optional keys use the defaults:
            max_steps None -> 4 x the number of free cells of the grid.
            max_idle None -> H + W of the grid, enough to walk to any cell.
            sample_seed None -> new seed every run (logged by LoadDataset).
        """

        rewards_cfg = cfg.rewards
        self.split = split
        self.loader = LoadDataset(cfg.dataset, sample_seed=cfg.env.sample_seed)
        self.loader.load_dataset()
        self.rewards = Rewards(**rewards_cfg) if rewards_cfg else Rewards()
        self.obs_fn = Observation(pad_to=cfg.env.pad_to)
        self.actions = ActionSpace()
        self.centered = cfg.env.centered
        self.max_steps = cfg.env.max_steps
        self.max_idle = cfg.env.max_idle

        # Episode state, set by reset()
        self.grid: np.ndarray  # (H, W) bool, 1 = occupied
        self.covered: np.ndarray  # (H, W) bool, 1 = free cell filled
        self.pos: Cell  # (row, col) of the agent
        self.obs: np.ndarray  # (3, H, W) float32, last one, not centred
        self.n_steps = 0
        self.idle_steps = 0  # steps in a row without filling a new cell
        self.step_limit = 0
        self.idle_limit = 0  # 0 = off

    def reset(self,
              grid: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Start a new episode, agent on the first free cell (already filled).

        Args:
            grid: grid to cover; None samples one from self.split.

        Returns:
            observation: np.ndarray[float32], shape (3, H, W), or
                (3, 2H - 1, 2W - 1) if centred (H, W after padding).
            info: dict, see the class docstring.
        """
        self.grid = self.loader.sample(self.split) if grid is None else grid
        free_cells = np.argwhere(~self.grid)  # (n_free, 2), (row, col)
        if len(free_cells) == 0:
            raise ValueError("grid has no free cells")

        self.pos = (int(free_cells[0][0]), int(free_cells[0][1]))
        self.covered = np.zeros_like(self.grid, dtype=bool)
        self.covered[self.pos] = True
        self.n_steps = 0
        self.idle_steps = 0
        self.step_limit = self.max_steps or 4 * len(free_cells)
        self.idle_limit = (
            sum(self.grid.shape) if self.max_idle is None else self.max_idle
        )

        self.obs = self.obs_fn(self.grid, self.covered, self.pos)
        return self._agent_view(), self._info()

    def step(self,
             action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Move the agent one cell.

        Args:
            action: Action or its int value (0 to 3).

        Returns:
            observation: np.ndarray[float32], shape (3, H, W), or
                (3, 2H - 1, 2W - 1) if centred (H, W after padding).
            reward: float, see Rewards.
            terminated: bool, True if every free cell is filled.
            truncated: bool, True if the step limit was reached first, or
                the agent is stuck.
            info: dict, see the class docstring.
        """
        self.pos, _ = self.actions.move(self.pos, action, self.grid.shape)
        new_cell = not self.grid[self.pos] and not self.covered[self.pos]
        if new_cell:
            self.covered[self.pos] = True
        self.idle_steps = 0 if new_cell else self.idle_steps + 1
        self.n_steps += 1

        prev_obs = self.obs
        self.obs = self.obs_fn(self.grid, self.covered, self.pos)
        reward = self.rewards.get_reward(prev_obs, self.obs, self.idle_steps)

        terminated = self.coverage() == 1.0
        truncated = not terminated and (
            self.n_steps >= self.step_limit or self.is_stuck()
        )
        return (
            self._agent_view(), reward, terminated, truncated, self._info()
        )

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        """Shape of the observations the agent gets; needs cfg.env.pad_to."""
        side = self.obs_fn.pad_to
        if side is None:
            raise ValueError("set env.pad_to to get a fixed observation shape")
        if self.centered:
            side = 2 * side - 1
        return (self.obs_fn.n_channels, side, side)

    def is_stuck(self) -> bool:
        """True if no new cell was filled in the last idle_limit steps."""
        return 0 < self.idle_limit <= self.idle_steps

    def _agent_view(self) -> np.ndarray:
        """Observation given to the agent: self.obs, centred if set."""
        if self.centered:
            return self.obs_fn.center(self.obs, self.pos)
        return self.obs

    def _info(self) -> dict:
        """Extra episode state returned by reset() and step()."""
        return {
            "coverage": self.coverage(),
            "n_steps": self.n_steps,
            "action_mask": self.action_mask(),
            "stuck": self.is_stuck(),
        }

    def coverage(self) -> float:
        """Fraction of free cells filled so far, in [0, 1]."""
        return float(self.covered.sum() / (~self.grid).sum())

    def action_mask(self) -> np.ndarray:
        """Which actions keep the agent on the grid.

        Returns:
            np.ndarray[bool], shape (4,), True = allowed, indexed by Action.
        """
        return self.actions.mask(self.pos, self.grid.shape)
