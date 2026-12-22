import csv
import logging
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from ..networks import PolicyNetwork, QNetwork, apply_mask
from ..utils import TensorBoardLogger
from .base import Agent
from .buffers import ReplayBuffer

log = logging.getLogger(__name__)


class SAC(Agent):
    """Soft Actor-Critic for discrete actions, with action masking.

    With 4 actions the expectations over the policy are exact sums, so no
    action is sampled in the losses:
        V(s')       = sum_a pi(a|s') * (min(Q1, Q2)(s', a) - alpha * log pi(a|s'))
        critic loss : Q1, Q2 -> r + gamma * (1 - terminated) * V_target(s')
        actor loss  = sum_a pi(a|s) * (alpha * log pi(a|s) - min(Q1, Q2)(s, a))
    alpha is tuned so that the policy's entropy stays near target_entropy.
    Taking the smaller of two critics counters the overestimation that can
    make DQN diverge. Truncated episodes still bootstrap, as in DQN.

    Config (configs/algo/sac.yaml):
        lr, gamma, buffer_size, batch_size, learning_starts, train_freq,
        tau, max_grad_norm, alpha_init, target_entropy, features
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
        self.critics = self._twin_critics()
        self.targets = self._twin_critics()
        self.targets.load_state_dict(self.critics.state_dict())
        self.targets.requires_grad_(False)
        self.log_alpha = torch.tensor(
            math.log(cfg.alpha_init), device=device, requires_grad=True
        )
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_optim = torch.optim.Adam(
            self.critics.parameters(), lr=cfg.lr
        )
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    def _twin_critics(self) -> torch.nn.ModuleList:
        return torch.nn.ModuleList([
            QNetwork(self.obs_shape, self.n_actions, self.cfg.features)
            for _ in range(2)
        ]).to(self.device)

    # Acting

    def policy(
        self, obs: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Probabilities and log-probabilities of every action, for a batch.

        Returns:
            tuple of torch.Tensor[float32], both (B, n_actions). Forbidden
            actions have probability 0.
        """
        log_probs = F.log_softmax(apply_mask(self.actor(obs), masks), dim=1)
        return log_probs.exp(), log_probs

    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False
    ) -> int:
        """Most likely allowed action; sampled from the policy if training."""
        with torch.no_grad():
            m = torch.as_tensor(mask, device=self.device).unsqueeze(0)
            probs, _ = self.policy(self.to_tensor(obs), m)
            if deterministic:
                return int(probs.argmax(1).item())
            return int(torch.multinomial(probs, 1).item())

    # Learning

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """One gradient step on the critics, the actor and alpha.

        Returns:
            dict[str, float]:
                loss         critic loss, summed over both critics
                policy_loss  actor loss
                q_mean       mean Q1(s, a) of the batch (steady growth is the
                             usual sign of divergence)
                entropy      of the policy, at most ln(4) = 1.39
                alpha        entropy weight
                grad_norm    of the critics, before clipping
        """
        cfg = self.cfg
        alpha = self.log_alpha.exp().detach()

        # Critics
        with torch.no_grad():
            next_probs, next_log_probs = self.policy(
                batch["next_obs"], batch["next_masks"]
            )
            q_next = torch.min(*(q(batch["next_obs"]) for q in self.targets))
            v_next = (next_probs * (q_next - alpha * next_log_probs)).sum(1)
            y = batch["rewards"] + cfg.gamma * (
                1.0 - batch["terminated"]
            ) * v_next
        q1, q2 = (q(batch["obs"]) for q in self.critics)
        actions = batch["actions"].unsqueeze(1)
        q1_a = q1.gather(1, actions).squeeze(1)
        q2_a = q2.gather(1, actions).squeeze(1)
        critic_loss = F.smooth_l1_loss(q1_a, y) + F.smooth_l1_loss(q2_a, y)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.critics.parameters(), cfg.max_grad_norm
        )
        self.critic_optim.step()

        # Actor; reuses the Q-values above instead of running the critics again
        probs, log_probs = self.policy(batch["obs"], batch["masks"])
        q_min = torch.min(q1, q2).detach()
        policy_loss = (probs * (alpha * log_probs - q_min)).sum(1).mean()
        self.actor_optim.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), cfg.max_grad_norm
        )
        self.actor_optim.step()

        # Alpha: grows while the entropy is below its target, else shrinks
        entropy = -(probs * log_probs).sum(1).detach()
        target = cfg.target_entropy * batch["masks"].sum(1).float().log()
        alpha_loss = self.log_alpha * (entropy - target).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        # Target critics
        with torch.no_grad():
            for p, p_target in zip(
                self.critics.parameters(), self.targets.parameters()
            ):
                p_target.lerp_(p, cfg.tau)

        names = (
            "loss", "policy_loss", "q_mean", "entropy", "alpha", "grad_norm"
        )
        values = torch.stack([
            critic_loss.detach(), policy_loss.detach(), q1_a.detach().mean(),
            entropy.mean(), alpha, grad_norm
        ])
        return dict(zip(names, values.tolist()))

    def train(
        self,
        env,
        total_steps: int,
        log_every: int,
        out_dir: Path,
        tb: TensorBoardLogger | None = None,
    ) -> None:
        """Off-policy loop: act, store, learn every train_freq steps.

        Writes one row per finished episode to out_dir/train_episodes.csv.
        TensorBoard tags, besides the shared ones (see Agent.train): the
        values of update() and buffer_size.
        """
        cfg = self.cfg
        buf = ReplayBuffer(cfg.buffer_size, self.obs_shape, self.n_actions)
        recent = deque(maxlen=20)  # (return, coverage, length) of episodes
        stats = deque(maxlen=100)  # results of the last updates
        t_last, step_last = time.perf_counter(), 0

        csv_path = Path(out_dir) / "train_episodes.csv"
        with open(csv_path, "w", newline="") as f:
            episodes_csv = csv.writer(f)
            episodes_csv.writerow([
                "step", "episode", "return", "length", "coverage",
                "terminated"
            ])

            obs, info = env.reset()
            mask = info["action_mask"]
            episode, ep_return = 0, 0.0
            log.info(
                f"Filling the buffer with {cfg.learning_starts} random steps "
                f"before learning starts, logging every {log_every} steps"
            )
            if cfg.learning_starts > total_steps:
                log.warning("learning_starts > total_steps: no learning")

            for step in range(1, total_steps + 1):
                if step <= cfg.learning_starts:
                    action = int(self.rng.choice(np.flatnonzero(mask)))
                else:
                    action = self.act(obs, mask)
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_mask = info["action_mask"]
                buf.add(
                    obs, action, reward, next_obs, terminated, next_mask, mask
                )
                ep_return += reward
                obs, mask = next_obs, next_mask

                if terminated or truncated:
                    episodes_csv.writerow((
                        step, episode, ep_return, info["n_steps"],
                        info["coverage"], terminated
                    ))
                    if tb is not None:
                        tb.log_episode(step, ep_return, info, terminated)
                    recent.append((ep_return, info["coverage"], info["n_steps"]))
                    end = (
                        "complete" if terminated else
                        "stuck" if info["stuck"] else "hit step limit"
                    )
                    log.info(
                        f"episode {episode} {end}: "
                        f"coverage {info['coverage']:.1%}, "
                        f"steps {info['n_steps']}, return {ep_return:.2f}"
                    )
                    obs, info = env.reset()
                    mask = info["action_mask"]
                    episode, ep_return = episode + 1, 0.0

                if step == cfg.learning_starts:
                    log.info(f"step {step}: learning starts")
                if step >= cfg.learning_starts and step % cfg.train_freq == 0:
                    batch = buf.sample(cfg.batch_size, self.rng, self.device)
                    stats.append(self.update(batch))

                if step % log_every == 0:
                    f.flush()
                    now = time.perf_counter()
                    sps = (step - step_last) / (now - t_last)
                    t_last, step_last = now, step
                    eta_min = (total_steps - step) / sps / 60
                    means = {
                        k: float(np.mean([s[k] for s in stats]))
                        for k in (stats[0] if stats else ())
                    }
                    learning = (
                        f"loss {means['loss']:.4f}, Q {means['q_mean']:.2f}, "
                        f"entropy {means['entropy']:.3f}, "
                        f"alpha {means['alpha']:.4f}"
                        if means else "not learning yet"
                    )
                    log.info(
                        f"step {step}/{total_steps} ({step / total_steps:.0%}, "
                        f"{sps:.0f} steps/s, {eta_min:.1f} min left): "
                        f"{learning}"
                    )
                    if recent:
                        ret, cov, length = np.mean(np.array(recent), axis=0)
                        log.info(
                            f"  mean of last {len(recent)} episodes: "
                            f"coverage {cov:.1%}, steps {length:.0f}, "
                            f"return {ret:.2f}"
                        )
                    if tb is not None:
                        extra = {"sps": sps, "buffer_size": len(buf)}
                        tb.log_scalars("train", {**means, **extra}, step)

        log.info("Episode log: %s", csv_path)

    # Saving

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "targets": self.targets.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "alpha_optim": self.alpha_optim.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critics.load_state_dict(state["critics"])
        self.targets.load_state_dict(state["targets"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.actor_optim.load_state_dict(state["actor_optim"])
        self.critic_optim.load_state_dict(state["critic_optim"])
        self.alpha_optim.load_state_dict(state["alpha_optim"])
