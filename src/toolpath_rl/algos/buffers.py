from collections.abc import Iterator

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-size FIFO of transitions, for off-policy algorithms (DQN, SAC).

    Observations are 0/1, so they are stored bit-packed (np.packbits): a
    (3, 64, 64) observation takes 1.5 KB instead of 48 KB as float32. A
    100k buffer then needs about 300 MB for obs and next_obs.

    Usage:
        buf = ReplayBuffer(100_000, obs_shape=(3, 64, 64), n_actions=4)
        buf.add(obs, action, reward, next_obs, terminated, next_mask)
        batch = buf.sample(64, rng, device)   # dict of torch tensors
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, int, int],
        n_actions: int,
    ):
        """
        Args:
            capacity: number of transitions kept; the oldest are overwritten.
            obs_shape: (C, H, W) of one observation.
            n_actions: size of the action space, for the masks.
        """
        self.capacity = capacity
        self.obs_shape = obs_shape
        self.obs_size = int(np.prod(obs_shape))
        packed = (self.obs_size + 7) // 8

        self.obs = np.zeros((capacity, packed), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, packed), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.zeros((capacity, n_actions), dtype=bool)
        self.masks = np.ones((capacity, n_actions), dtype=bool)
        self.idx = 0
        self.full = False

    def __len__(self) -> int:
        return self.capacity if self.full else self.idx

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        next_mask: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> None:
        """Store one transition.

        Args:
            obs, next_obs: np.ndarray[float32], shape obs_shape, values 0/1.
            terminated: True only if the episode really ended (all cells
                covered). Pass False on truncation, so the target still
                bootstraps from next_obs.
            next_mask: np.ndarray[bool], shape (n_actions,), allowed actions
                in next_obs.
            mask: same for obs. Only SAC needs it (its policy loss is taken
                in obs).
        """
        i = self.idx
        self.obs[i] = np.packbits(obs.astype(bool).ravel())
        self.next_obs[i] = np.packbits(next_obs.astype(bool).ravel())
        self.actions[i] = int(action)
        self.rewards[i] = reward
        self.terminated[i] = float(terminated)
        self.next_masks[i] = next_mask
        self.masks[i] = True if mask is None else mask
        self.idx = (i + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: str
    ) -> dict[str, torch.Tensor]:
        """Uniform random minibatch.

        Returns:
            dict of torch tensors on device:
                obs, next_obs  float32 (B, C, H, W)
                actions        int64   (B,)
                rewards        float32 (B,)
                terminated     float32 (B,)
                next_masks     bool    (B, n_actions)
                masks          bool    (B, n_actions), of obs; all True
                               if add() got no mask
        """
        ids = rng.integers(len(self), size=batch_size)
        return {
            "obs": self._unpack(self.obs[ids], device),
            "next_obs": self._unpack(self.next_obs[ids], device),
            "actions": torch.as_tensor(self.actions[ids], device=device),
            "rewards": torch.as_tensor(self.rewards[ids], device=device),
            "terminated": torch.as_tensor(self.terminated[ids], device=device),
            "next_masks": torch.as_tensor(self.next_masks[ids], device=device),
            "masks": torch.as_tensor(self.masks[ids], device=device),
        }

    def _unpack(self, packed: np.ndarray, device: str) -> torch.Tensor:
        """Bit-packed rows -> float32 observations on device."""
        bits = np.unpackbits(packed, axis=1, count=self.obs_size)
        obs = bits.reshape(len(packed), *self.obs_shape).astype(np.float32)
        return torch.as_tensor(obs, device=device)


class RolloutBuffer:
    """One rollout of n_steps in n_envs environments, for PPO.

    Refilled from scratch for every update. Kept on the device, observations
    as bool (they are 0/1): 2048 steps at 64 cells centred take about 100 MB.

    Usage:
        buf = RolloutBuffer(256, 8, obs_shape, n_actions, device)
        for t in range(256):
            buf.add(t, obs, masks, actions, log_probs, values, rewards, dones)
        buf.compute_advantages(last_values, gamma=0.99, gae_lambda=0.95)
        for batch in buf.minibatches(256, rng):   # dict of torch tensors
            ...
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        obs_shape: tuple[int, int, int],
        n_actions: int,
        device: str,
    ):
        size = (n_steps, n_envs)
        self.n_steps = n_steps
        self.device = device
        self.obs = torch.zeros(
            (*size, *obs_shape), dtype=torch.bool, device=device
        )
        self.masks = torch.zeros(
            (*size, n_actions), dtype=torch.bool, device=device
        )
        self.actions = torch.zeros(size, dtype=torch.int64, device=device)
        self.log_probs = torch.zeros(size, device=device)
        self.values = torch.zeros(size, device=device)
        self.rewards = torch.zeros(size, device=device)
        self.dones = torch.zeros(size, device=device)
        self.advantages = torch.zeros(size, device=device)
        self.returns = torch.zeros(size, device=device)

    def add(
        self,
        t: int,
        obs: torch.Tensor,
        masks: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        values: torch.Tensor,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """Store step t of every environment.

        Args:
            obs, masks, actions, log_probs, values: first axis n_envs, the
                state before the step and what the agent did in it.
            rewards: np.ndarray[float32], shape (n_envs,). For a truncated
                episode it must already include gamma * V(last observation).
            dones: np.ndarray[float32], shape (n_envs,), 1 if the episode
                ended with this step, terminated or truncated.
        """
        self.obs[t] = obs.bool()
        self.masks[t] = masks
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = torch.as_tensor(rewards, device=self.device)
        self.dones[t] = torch.as_tensor(dones, device=self.device)

    def compute_advantages(
        self, last_values: torch.Tensor, gamma: float, gae_lambda: float
    ) -> None:
        """Fill advantages (GAE) and returns (the critic's targets).

        delta_t = r_t + gamma * V(s_t+1) * (1 - done_t) - V(s_t)
        A_t     = delta_t + gamma * lambda * (1 - done_t) * A_t+1

        Args:
            last_values: torch.Tensor[float32], shape (n_envs,), V of the
                observations that follow the last step.
        """
        advantage = torch.zeros_like(last_values)
        next_values = last_values
        for t in reversed(range(self.n_steps)):
            alive = 1.0 - self.dones[t]
            delta = (
                self.rewards[t] + gamma * next_values * alive - self.values[t]
            )
            advantage = delta + gamma * gae_lambda * alive * advantage
            self.advantages[t] = advantage
            next_values = self.values[t]
        self.returns = self.advantages + self.values

    def minibatches(
        self, batch_size: int, rng: np.random.Generator
    ) -> Iterator[dict[str, torch.Tensor]]:
        """One pass over the rollout in random order.

        Yields:
            dict of torch tensors on the device:
                obs         float32 (B, C, H, W)
                masks       bool    (B, n_actions)
                actions     int64   (B,)
                log_probs   float32 (B,), of the policy that acted
                advantages  float32 (B,), normalised over the rollout
                returns     float32 (B,)
        """
        adv = self.advantages.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs, masks = self.obs.flatten(0, 1), self.masks.flatten(0, 1)
        actions, log_probs = self.actions.flatten(), self.log_probs.flatten()
        returns = self.returns.flatten()

        order = torch.as_tensor(rng.permutation(len(adv)), device=self.device)
        for ids in order.split(batch_size):
            yield {
                "obs": obs[ids].float(),
                "masks": masks[ids],
                "actions": actions[ids],
                "log_probs": log_probs[ids],
                "advantages": adv[ids],
                "returns": returns[ids],
            }
