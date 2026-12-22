import torch
from torch import nn


class GridEncoder(nn.Module):
    """CNN shared by every algorithm: observation -> feature vector.

    Input is the (3, pad_to, pad_to) observation of Observation. The conv
    stack keeps the spatial layout (no global pooling), so the features
    still know where the agent is relative to the uncovered cells.

    Usage:
        enc = GridEncoder(obs_shape=(3, 64, 64), features=256)
        z = enc(obs)        # obs (B, 3, 64, 64) float -> z (B, 256)
    """

    def __init__(self, obs_shape: tuple[int, int, int], features: int = 256):
        """
        Args:
            obs_shape: (C, H, W) of one observation.
            features: size of the output vector.
        """
        super().__init__()
        c = obs_shape[0]
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, *obs_shape)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n_flat, features), nn.ReLU())
        self.features = features

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: torch.Tensor[float32], shape (B, C, H, W).

        Returns:
            torch.Tensor[float32], shape (B, features).
        """
        return self.fc(self.conv(obs))
