from omegaconf import DictConfig

from .base import Agent
from .buffers import ReplayBuffer, RolloutBuffer
from .dqn import DQN
from .ppo import PPO
from .sac import SAC

# cfg.algo.name picks the class.
ALGOS: dict[str, type[Agent]] = {
    "dqn": DQN,
    "ppo": PPO,
    "sac": SAC,
}


def make_agent(
    cfg: DictConfig,
    obs_shape: tuple[int, int, int],
    n_actions: int,
    device: str,
) -> Agent:
    """Build the agent named by cfg.algo.name.

    Args:
        cfg: the full run config; the agent gets cfg.algo, seeded by cfg.seed.
        obs_shape: (C, H, W) of one observation.
        n_actions: size of the discrete action space.
        device: "cpu" or "cuda".
    """
    name = cfg.algo.name
    if name not in ALGOS:
        raise ValueError(f"unknown algo {name!r}, choose from {list(ALGOS)}")
    return ALGOS[name](cfg.algo, obs_shape, n_actions, device, seed=cfg.seed)
