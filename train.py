import csv
import logging
import random
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from src.toolpath_rl.algos import Agent, make_agent
from src.toolpath_rl.envs import ActionSpace, Environment
from src.toolpath_rl.utils import RerunVisualizer, TensorBoardLogger

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(
    agent: Agent,
    env: Environment,
    split: str,
    n_episodes: int,
    out_dir: Path,
    viz: RerunVisualizer | None = None,
    log_every: int = 1_000,
    break_loops: bool = False,
) -> dict[str, float]:
    """Run the greedy policy on the first n_episodes usable grids of a split.

    The same grids are used every run (the split order is fixed by
    dataset.split.seed and env.sample_seed), so runs are comparable.
    Writes one row per episode to out_dir/eval_<split>.csv.

    A greedy policy that returns to a cell without having filled a new one
    sees the same observation and repeats the same move forever. With
    break_loops, each move is tried only once per cell until a new cell is
    filled, so the agent falls back to its next best move. This changes the
    policy: report results with and without it separately.

    Returns:
        dict[str, float], mean coverage, steps and return, and the fraction
        of episodes that covered every cell.
    """
    grids = env.loader.data[split]
    n = min(n_episodes, len(grids))
    rows = []
    for i in range(len(grids)):
        if len(rows) == n:
            break
        try:
            obs, info = env.reset(grid=grids[i])
        except ValueError as e:  # no grid, or no free cells at this n_cells
            log.warning(f"Skipped {split} mesh {grids.ids[i]}: {e}")
            continue
        ep_return, terminated, truncated = 0.0, False, False
        log.info(
            f"eval {split} {len(rows) + 1}/{n}: mesh {grids.ids[i]}, "
            f"up to {env.step_limit} steps"
        )
        if viz is not None:
            viz.start_episode(f"{split}_{grids.ids[i]}", env.grid)
            viz.log_step(0, env.grid, env.covered, env.pos)

        tried = {}  # cell -> moves made from it since the last new cell
        while not (terminated or truncated):
            mask = info["action_mask"]
            if break_loops:
                if env.idle_steps == 0:
                    tried = {}
                used = tried.setdefault(env.pos, np.zeros_like(mask))
                if (mask & ~used).any():  # else every move was tried
                    mask = mask & ~used
            action = agent.act(obs, mask, deterministic=True)
            if break_loops:
                tried[env.pos][action] = True
            prev_pos, n_covered = env.pos, int(env.covered.sum())
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            if env.n_steps % log_every == 0:
                log.info(
                    f"  step {env.n_steps}/{env.step_limit}, "
                    f"coverage {info['coverage']:.1%}, "
                    f"{env.idle_steps} steps since last new cell"
                )
            if viz is not None:
                viz.log_step(
                    env.n_steps,
                    env.grid,
                    env.covered,
                    env.pos,
                    prev_pos=prev_pos,
                    new_cell=int(env.covered.sum()) > n_covered,
                    reward=reward
                )

        rows.append((
            grids.ids[i], info["coverage"], info["n_steps"], ep_return,
            terminated
        ))
        log.info(
            f"eval {split} {grids.ids[i]}: coverage {info['coverage']:.1%}, "
            f"steps {info['n_steps']}, return {ep_return:.2f}"
        )

    with open(out_dir / f"eval_{split}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mesh", "coverage", "steps", "return", "complete"])
        writer.writerows(rows)

    cov, steps, ret, done = (np.mean([r[k] for r in rows]) for k in (1, 2, 3, 4))
    return {"coverage": cov, "steps": steps, "return": ret, "complete": done}


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    log.info("Config:\n%s", OmegaConf.to_yaml(cfg))
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    log.info("Output dir: %s", out_dir)
    set_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    if device != cfg.device:
        log.warning("CUDA not available, falling back to %s", device)

    log.info("Loading the dataset")
    env = Environment(cfg=cfg, split="train")

    tb = TensorBoardLogger(out_dir / "tb")
    tb.log_config(cfg)
    log.info("TensorBoard: tensorboard --logdir %s", tb.log_dir)

    agent = make_agent(cfg, env.obs_shape, ActionSpace.n, device)
    log.info("Training %s for %d steps", cfg.algo.name, cfg.train.total_steps)
    agent.train(env, cfg.train.total_steps, cfg.train.log_every, out_dir, tb)
    agent.save(out_dir / "agent.pt")
    log.info("Saved agent: %s", out_dir / "agent.pt")

    viz = None
    if cfg.eval.record:
        viz = RerunVisualizer(spawn=False, save_path=out_dir / "eval.rrd")
        log.info("Rerun recording: %s", out_dir / "eval.rrd")
    metrics = evaluate(
        agent, env, "val", cfg.eval.n_episodes, out_dir, viz,
        cfg.train.log_every
    )
    log.info(
        f"val: coverage {metrics['coverage']:.1%}, "
        f"steps {metrics['steps']:.0f}, return {metrics['return']:.2f}, "
        f"complete {metrics['complete']:.0%}"
    )
    tb.log_scalars("eval_val", metrics, cfg.train.total_steps)
    tb.close()


if __name__ == "__main__":
    main()
