from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from ..utils import TensorBoardLogger


class Agent(ABC):
    """Interface shared by DQN, PPO and SAC.

    Each algorithm owns its training loop (off-policy and on-policy loops
    differ too much to share one); what is shared is how an agent is built,
    asked for an action, and saved.

    Usage:
        agent = make_agent(cfg, obs_shape, n_actions, device)
        agent.train(env, total_steps=100_000, log_every=1_000, out_dir=out)
        action = agent.act(obs, mask, deterministic=True)
        agent.save(out / "agent.pt")
    """

    def __init__(
        self,
        cfg: DictConfig,
        obs_shape: tuple[int, int, int],
        n_actions: int,
        device: str,
        seed: int = 0,
    ):
        """
        Args:
            cfg: the algorithm's config (cfg.algo).
            obs_shape: (C, H, W) of one observation.
            n_actions: size of the discrete action space.
            device: "cpu" or "cuda".
            seed: seed of the agent's own rng (exploration, minibatches).
        """
        self.cfg = cfg
        self.obs_shape = obs_shape
        self.n_actions = n_actions
        self.device = device
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False
    ) -> int:
        """Action for one observation.

        Args:
            obs: np.ndarray[float32], shape obs_shape.
            mask: np.ndarray[bool], shape (n_actions,), True = allowed.
            deterministic: True for evaluation (greedy), False for training
                (with exploration).

        Returns:
            int, action index.
        """

    @abstractmethod
    def train(
        self,
        env,
        total_steps: int,
        log_every: int,
        out_dir: Path,
        tb: TensorBoardLogger | None = None,
    ) -> None:
        """Run the algorithm's training loop on env for total_steps steps.

        Args:
            tb: TensorBoard logger; None logs to the console and CSV only.
                Tags shared by every algorithm, x axis = env steps:
                    episode/return, episode/coverage, episode/length,
                    episode/complete       one point per finished episode
                    train/loss, train/sps  every log_every steps
                Each algorithm adds its own train/* tags.
        """

    @abstractmethod
    def state_dict(self) -> dict:
        """Everything needed to restore the agent (networks, optimizers)."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Restore what state_dict() returned."""

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.load_state_dict(torch.load(path, map_location=self.device))

    def to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        """One observation -> (1, C, H, W) float tensor on the device."""
        return torch.as_tensor(obs, device=self.device).unsqueeze(0)
