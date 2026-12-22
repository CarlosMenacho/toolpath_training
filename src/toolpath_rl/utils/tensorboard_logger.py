from collections.abc import Mapping
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    """Writes the metrics of one run to TensorBoard.

    The only place that touches SummaryWriter, so every algorithm uses the
    same tags and their curves can be compared. x axis = env steps.

    Usage:
        with TensorBoardLogger(out_dir / "tb") as tb:
            tb.log_config(cfg)
            tb.log_episode(step, ep_return, info, terminated)
            tb.log_scalars("train", {"loss": 0.1, "epsilon": 0.5}, step)

    View all runs: tensorboard --logdir outputs
    """

    def __init__(self, log_dir: str | Path):
        """
        Args:
            log_dir: folder for the event files, created if missing.
        """
        self.log_dir = Path(log_dir)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_config(self, cfg: DictConfig) -> None:
        """Save the run config as YAML in the Text tab."""
        self._writer.add_text("config", f"```\n{OmegaConf.to_yaml(cfg)}\n```")

    def log_scalars(
        self, group: str, values: Mapping[str, float], step: int
    ) -> None:
        """Write each value as its own chart, tagged group/name.

        Args:
            group: tag prefix, e.g. "train" or "eval".
            values: name -> value.
            step: env steps so far.
        """
        for name, value in values.items():
            self._writer.add_scalar(f"{group}/{name}", float(value), step)

    def log_episode(
        self, step: int, ep_return: float, info: dict, terminated: bool
    ) -> None:
        """Write the episode/* tags for one finished episode.

        Args:
            step: env steps so far.
            ep_return: sum of the episode's rewards.
            info: info dict of the episode's last env.step().
            terminated: True if every free cell was covered.
        """
        self.log_scalars(
            "episode", {
                "return": ep_return,
                "coverage": info["coverage"],
                "length": info["n_steps"],
                "complete": terminated,
                "stuck": info["stuck"],
            }, step
        )

    def close(self) -> None:
        """Flush pending events and close the file."""
        self._writer.close()

    def __enter__(self) -> "TensorBoardLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
