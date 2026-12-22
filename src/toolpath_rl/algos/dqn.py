import csv
import logging
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from ..networks import QNetwork, apply_mask
from ..utils import TensorBoardLogger
from .base import Agent
from .buffers import ReplayBuffer

log = logging.getLogger(__name__)


class DQN(Agent):
    """Double DQN with action masking, a replay buffer and a target network.

    Target:  y = r + gamma * (1 - terminated) * Q_target(s', argmax_a Q(s', a))
    where the argmax is over the actions allowed in s'. Truncated episodes
    still bootstrap (terminated is False for them).

    Config (configs/algo/dqn.yaml):
        lr, gamma, buffer_size, batch_size, learning_starts, train_freq,
        target_update, eps_start, eps_end, eps_decay_steps, max_grad_norm,
        features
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
        self.q = QNetwork(obs_shape, n_actions, cfg.features).to(device)
        self.q_target = QNetwork(obs_shape, n_actions, cfg.features).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.optim = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.epsilon = cfg.eps_start

    # Acting

    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False
    ) -> int:
        """Greedy over allowed actions; epsilon-greedy when training."""
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        with torch.no_grad():
            q = self.q(self.to_tensor(obs))
            m = torch.as_tensor(mask, device=self.device).unsqueeze(0)
            return int(apply_mask(q, m).argmax(1).item())

    def _epsilon_at(self, step: int) -> float:
        """Linear decay from eps_start to eps_end over eps_decay_steps."""
        frac = min(step / self.cfg.eps_decay_steps, 1.0)
        return self.cfg.eps_start + frac * (
            self.cfg.eps_end - self.cfg.eps_start
        )

    # Learning

    def update(self, batch: dict[str, torch.Tensor]) -> tuple[float, float]:
        """One gradient step on a minibatch.

        Returns:
            tuple[float, float], loss and mean Q(s, a) of the batch (a
            steadily growing mean Q is the usual sign of divergence).
        """
        q = self.q(batch["obs"])
        q = q.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_mask = batch["next_masks"]
            a_star = apply_mask(self.q(batch["next_obs"]), next_mask)
            a_star = a_star.argmax(1, keepdim=True)
            q_next = self.q_target(batch["next_obs"])
            q_next = q_next.gather(1, a_star).squeeze(1)
            y = batch["rewards"] + self.cfg.gamma * (
                1.0 - batch["terminated"]
            ) * q_next

        loss = F.smooth_l1_loss(q, y)
        self.optim.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.q.parameters(), self.cfg.max_grad_norm
        )
        self.optim.step()
        self._last_grad_norm = float(grad_norm)
        return float(loss.item()), float(q.mean().item())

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
        TensorBoard tags, besides the shared ones (see Agent.train):
            train/q_mean, train/grad_norm, train/epsilon, train/buffer_size
        """
        cfg = self.cfg
        buf = ReplayBuffer(cfg.buffer_size, self.obs_shape, self.n_actions)
        recent = deque(maxlen=20)  # (return, coverage, length) of episodes
        losses = deque(maxlen=100)
        q_means = deque(maxlen=100)
        self._last_grad_norm = 0.0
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
                f"Filling the buffer for {cfg.learning_starts} steps before "
                f"learning starts, logging every {log_every} steps"
            )
            if cfg.learning_starts > total_steps:
                log.warning("learning_starts > total_steps: no learning")

            for step in range(1, total_steps + 1):
                self.epsilon = self._epsilon_at(step)
                action = self.act(obs, mask)
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_mask = info["action_mask"]
                buf.add(obs, action, reward, next_obs, terminated, next_mask)
                ep_return += reward
                obs, mask = next_obs, next_mask

                if terminated or truncated:
                    row = (
                        step, episode, ep_return, info["n_steps"],
                        info["coverage"], terminated
                    )
                    episodes_csv.writerow(row)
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
                    loss, q_mean = self.update(batch)
                    losses.append(loss)
                    q_means.append(q_mean)

                if step % cfg.target_update == 0:
                    self.q_target.load_state_dict(self.q.state_dict())

                if step % log_every == 0:
                    f.flush()
                    now = time.perf_counter()
                    sps = (step - step_last) / (now - t_last)
                    t_last, step_last = now, step
                    eta_min = (total_steps - step) / sps / 60
                    loss_str = f"{np.mean(losses):.4f}" if losses else "-"
                    q_str = f"{np.mean(q_means):.2f}" if q_means else "-"
                    log.info(
                        f"step {step}/{total_steps} ({step / total_steps:.0%}, "
                        f"{sps:.0f} steps/s, {eta_min:.1f} min left): "
                        f"eps {self.epsilon:.3f}, loss {loss_str}, Q {q_str}"
                    )
                    log.info(
                        f"  now: episode {episode}, "
                        f"step {info['n_steps']}/{env.step_limit}, "
                        f"coverage {info['coverage']:.1%}, "
                        f"return {ep_return:.2f}, "
                        f"{env.idle_steps} steps since last new cell"
                    )
                    if recent:
                        ret, cov, length = np.mean(np.array(recent), axis=0)
                        log.info(
                            f"  mean of last {len(recent)} episodes: "
                            f"coverage {cov:.1%}, steps {length:.0f}, "
                            f"return {ret:.2f}"
                        )
                    if tb is not None:
                        values = {
                            "epsilon": self.epsilon,
                            "sps": sps,
                            "buffer_size": len(buf),
                        }
                        if losses:
                            values["loss"] = np.mean(losses)
                            values["q_mean"] = np.mean(q_means)
                            values["grad_norm"] = self._last_grad_norm
                        tb.log_scalars("train", values, step)

        log.info("Episode log: %s", csv_path)

    # Saving

    def state_dict(self) -> dict:
        return {
            "q": self.q.state_dict(),
            "q_target": self.q_target.state_dict(),
            "optim": self.optim.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.q.load_state_dict(state["q"])
        self.q_target.load_state_dict(state["q_target"])
        self.optim.load_state_dict(state["optim"])
