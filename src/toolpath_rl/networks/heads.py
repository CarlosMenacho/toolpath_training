import torch
from torch import nn

from .encoder import GridEncoder

MASK_VALUE = -1e9  # stands in for -inf on actions that leave the grid


def apply_mask(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Push the outputs of forbidden actions to MASK_VALUE.

    Args:
        values: torch.Tensor[float32], shape (B, n_actions), Q-values or logits.
        mask: torch.Tensor[bool], shape (B, n_actions), True = allowed.

    Returns:
        torch.Tensor[float32], shape (B, n_actions).
    """
    return values.masked_fill(~mask, MASK_VALUE)


class QNetwork(nn.Module):
    """Q(s, .) for every action, used by DQN (and by discrete SAC's critics).

    Usage:
        q = QNetwork(obs_shape=(3, 64, 64), n_actions=4)
        values = q(obs)     # (B, 4)
    """

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        n_actions: int,
        features: int = 256
    ):
        super().__init__()
        self.encoder = GridEncoder(obs_shape, features)
        self.head = nn.Linear(features, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: torch.Tensor[float32], shape (B, C, H, W).

        Returns:
            torch.Tensor[float32], shape (B, n_actions).
        """
        return self.head(self.encoder(obs))


class PolicyNetwork(nn.Module):
    """Logits of pi(. | s), the actor of PPO (and of discrete SAC).

    Usage:
        policy = PolicyNetwork(obs_shape=(3, 64, 64), n_actions=4)
        logits = apply_mask(policy(obs), mask)     # (B, 4)
        dist = torch.distributions.Categorical(logits=logits)
    """

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        n_actions: int,
        features: int = 256
    ):
        super().__init__()
        self.encoder = GridEncoder(obs_shape, features)
        self.head = nn.Linear(features, n_actions)
        # Small weights: training starts from a nearly uniform policy
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: torch.Tensor[float32], shape (B, C, H, W).

        Returns:
            torch.Tensor[float32], shape (B, n_actions), not masked.
        """
        return self.head(self.encoder(obs))


class ValueNetwork(nn.Module):
    """V(s), the critic of PPO.

    Usage:
        critic = ValueNetwork(obs_shape=(3, 64, 64))
        values = critic(obs)     # (B,)
    """

    def __init__(self, obs_shape: tuple[int, int, int], features: int = 256):
        super().__init__()
        self.encoder = GridEncoder(obs_shape, features)
        self.head = nn.Linear(features, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: torch.Tensor[float32], shape (B, C, H, W).

        Returns:
            torch.Tensor[float32], shape (B,).
        """
        return self.head(self.encoder(obs)).squeeze(1)
