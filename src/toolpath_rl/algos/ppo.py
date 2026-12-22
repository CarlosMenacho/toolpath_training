import copy
import csv
import logging
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.distributions import Categorical

from ..networks import PolicyNetwork, ValueNetwork, apply_mask
from ..utils import TensorBoardLogger
from .base import Agent
from .buffers import RolloutBuffer

log = logging.getLogger(__name__)


class PPO(Agent):
    """PPO (clipped objective) with action masking and GAE.

    Plays n_envs grids side by side for n_steps, then makes n_epochs passes
    over that rollout and throws it away. Actor and critic are separate
    networks: returns reach tens of points, so with a shared encoder the
    critic's loss would drown the actor's.

    Forbidden actions get probability 0 both when acting and when learning.
    Truncated episodes still bootstrap from their last observation, as in DQN.

    Config (configs/algo/ppo.yaml):
        lr, anneal_lr, gamma, gae_lambda, n_envs, n_steps, n_epochs,
        batch_size, clip, ent_coef, max_grad_norm, features
    """

    def __init__(
        self,
        cfg: DictConfig,
        obs_shape: tuple[int, int, int],
        n_actions: int,
        device: str,
        seed: int = 0,
    ):
        super().__init__(cfg, obs_shape, n_actions, device, seed)
        self.actor = PolicyNetwork(obs_shape, n_actions, cfg.features)
        self.actor.to(device)
        self.critic = ValueNetwork(obs_shape, cfg.features).to(device)
        self.optim = torch.optim.Adam(
            [*self.actor.parameters(), *self.critic.parameters()],
            lr=cfg.lr,
            eps=1e-5
        )

    # Acting

    def policy(self, obs: torch.Tensor, masks: torch.Tensor) -> Categorical:
        """Distribution over the allowed actions, for a batch."""
        return Categorical(logits=apply_mask(self.actor(obs), masks))

    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False
    ) -> int:
        """Most likely allowed action; sampled from the policy if training."""
        with torch.no_grad():
            m = torch.as_tensor(mask, device=self.device).unsqueeze(0)
            dist = self.policy(self.to_tensor(obs), m)
            if deterministic:
                return int(dist.probs.argmax(1).item())
            return int(dist.sample().item())

    # Learning

    def update(self, buf: RolloutBuffer) -> dict[str, float]:
        """n_epochs passes over the rollout.

        Returns:
            dict[str, float], means over the minibatches:
                loss         policy_loss - ent_coef * entropy + value_loss
                policy_loss  clipped objective (negated)
                value_loss   squared error of the critic
                entropy      of the policy, at most ln(4) = 1.39
                approx_kl    size of the policy change; above about 0.05 the
                             updates are too aggressive (lower lr or n_epochs)
                clip_frac    share of samples where the clipping was active
        """
        cfg = self.cfg
        stats = []
        for _ in range(cfg.n_epochs):
            for batch in buf.minibatches(cfg.batch_size, self.rng):
                dist = self.policy(batch["obs"], batch["masks"])
                log_ratio = (
                    dist.log_prob(batch["actions"]) - batch["log_probs"]
                )
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
                adv = batch["advantages"]
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                entropy = dist.entropy().mean()
                value_loss = F.mse_loss(
                    self.critic(batch["obs"]), batch["returns"]
                )
                loss = policy_loss - cfg.ent_coef * entropy + value_loss

                self.optim.zero_grad()
                loss.backward()
                # Clipped apart, so a large critic gradient does not shrink
                # the actor's
                for net in (self.actor, self.critic):
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), cfg.max_grad_norm
                    )
                self.optim.step()

                with torch.no_grad():
                    stats.append(torch.stack([
                        loss, policy_loss, value_loss, entropy,
                        ((ratio - 1.0) - log_ratio).mean(),
                        ((ratio - 1.0).abs() > cfg.clip).float().mean(),
                    ]))
        names = (
            "loss", "policy_loss", "value_loss", "entropy", "approx_kl",
            "clip_frac"
        )
        means = torch.stack(stats).mean(0).tolist()
        return dict(zip(names, means))

    def train(
        self,
        env,
        total_steps: int,
        log_every: int,
        out_dir: Path,
        tb: TensorBoardLogger | None = None,
    ) -> None:
        """On-policy loop: play a rollout, learn from it, repeat.

        total_steps counts the steps of all environments together, so runs
        are comparable with DQN. Rollouts are always completed: training can
        run over by less than n_envs * n_steps steps.

        Writes one row per finished episode to out_dir/train_episodes.csv.
        TensorBoard tags, besides the shared ones (see Agent.train): the
        values of update() and explained_variance (1 = the critic predicts
        the returns perfectly, 0 or less = useless) and lr.
        """
        cfg = self.cfg
        # Shallow copies share the dataset and its sampler; reset() gives
        # each one its own grid and episode state
        envs = [copy.copy(env) for _ in range(cfg.n_envs)]
        buf = RolloutBuffer(
            cfg.n_steps, cfg.n_envs, self.obs_shape, self.n_actions,
            self.device
        )
        recent = deque(maxlen=20)  # (return, coverage, length) of episodes

        csv_path = Path(out_dir) / "train_episodes.csv"
        with open(csv_path, "w", newline="") as f:
            episodes_csv = csv.writer(f)
            episodes_csv.writerow([
                "step", "episode", "return", "length", "coverage",
                "terminated"
            ])

            starts = [e.reset() for e in envs]
            obs = [o for o, _ in starts]
            masks = [info["action_mask"] for _, info in starts]
            ep_returns = [0.0] * cfg.n_envs
            step, episode = 0, 0
            log.info(
                f"{cfg.n_envs} envs, learning every "
                f"{cfg.n_envs * cfg.n_steps} steps"
            )
            t_last, step_last = time.perf_counter(), 0

            while step < total_steps:
                lr = cfg.lr
                if cfg.anneal_lr:
                    lr *= 1.0 - step / total_steps
                self.optim.param_groups[0]["lr"] = lr

                # Play one rollout
                for t in range(cfg.n_steps):
                    obs_t = self._batch(obs)
                    masks_t = self._batch(masks)
                    with torch.no_grad():
                        dist = self.policy(obs_t, masks_t)
                        actions = dist.sample()
                        log_probs = dist.log_prob(actions)
                        values = self.critic(obs_t)

                    rewards = np.zeros(cfg.n_envs, dtype=np.float32)
                    dones = np.zeros(cfg.n_envs, dtype=np.float32)
                    for i, action in enumerate(actions.tolist()):
                        step += 1
                        next_obs, reward, terminated, truncated, info = (
                            envs[i].step(action)
                        )
                        ep_returns[i] += reward
                        rewards[i] = reward
                        if terminated or truncated:
                            dones[i] = 1.0
                            if truncated:
                                rewards[i] += cfg.gamma * self._value(next_obs)
                            episodes_csv.writerow((
                                step, episode, ep_returns[i], info["n_steps"],
                                info["coverage"], terminated
                            ))
                            if tb is not None:
                                tb.log_episode(
                                    step, ep_returns[i], info, terminated
                                )
                            recent.append((
                                ep_returns[i], info["coverage"],
                                info["n_steps"]
                            ))
                            end = (
                                "complete" if terminated else
                                "stuck" if info["stuck"] else "hit step limit"
                            )
                            log.info(
                                f"episode {episode} {end}: "
                                f"coverage {info['coverage']:.1%}, "
                                f"steps {info['n_steps']}, "
                                f"return {ep_returns[i]:.2f}"
                            )
                            next_obs, info = envs[i].reset()
                            episode, ep_returns[i] = episode + 1, 0.0
                        obs[i], masks[i] = next_obs, info["action_mask"]
                    buf.add(
                        t, obs_t, masks_t, actions, log_probs, values,
                        rewards, dones
                    )

                # Learn from it
                with torch.no_grad():
                    last_values = self.critic(self._batch(obs))
                buf.compute_advantages(last_values, cfg.gamma, cfg.gae_lambda)
                stats = self.update(buf)

                if step - step_last < log_every and step < total_steps:
                    continue
                f.flush()
                now = time.perf_counter()
                sps = (step - step_last) / (now - t_last)
                t_last, step_last = now, step
                eta_min = max(total_steps - step, 0) / sps / 60
                var = buf.returns.var()
                explained = float(1.0 - buf.advantages.var() / (var + 1e-8))
                log.info(
                    f"step {step}/{total_steps} ({step / total_steps:.0%}, "
                    f"{sps:.0f} steps/s, {eta_min:.1f} min left): "
                    f"entropy {stats['entropy']:.3f}, "
                    f"KL {stats['approx_kl']:.4f}, "
                    f"value loss {stats['value_loss']:.2f}, "
                    f"explained variance {explained:.2f}"
                )
                if recent:
                    ret, cov, length = np.mean(np.array(recent), axis=0)
                    log.info(
                        f"  mean of last {len(recent)} episodes: "
                        f"coverage {cov:.1%}, steps {length:.0f}, "
                        f"return {ret:.2f}"
                    )
                if tb is not None:
                    extra = {"sps": sps, "lr": lr, "explained_variance": explained}
                    tb.log_scalars("train", {**stats, **extra}, step)

        log.info("Episode log: %s", csv_path)

    def _batch(self, arrays: list[np.ndarray]) -> torch.Tensor:
        """One array per environment -> one tensor, first axis n_envs."""
        return torch.as_tensor(np.stack(arrays), device=self.device)

    def _value(self, obs: np.ndarray) -> float:
        """V of one observation."""
        with torch.no_grad():
            return float(self.critic(self.to_tensor(obs)).item())

    # Saving

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optim": self.optim.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.optim.load_state_dict(state["optim"])
