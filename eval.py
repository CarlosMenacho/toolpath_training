import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import DictConfig, OmegaConf

from src.toolpath_rl.algos import Agent, make_agent
from src.toolpath_rl.baselines.zigzag import Zigzag
from src.toolpath_rl.dataset import GridDataset
from src.toolpath_rl.envs import ActionSpace, Environment
from src.toolpath_rl.utils import RerunVisualizer
from train import evaluate, set_seed

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a trained agent.")
    parser.add_argument(
        "run_dir",
        type=Path,
        nargs="?",
        help="run folder with agent.pt (default: the newest one)"
    )
    parser.add_argument(
        "--split", choices=["train", "val", "test"], default="val"
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="picks the meshes; keep it fixed to compare agents"
    )
    parser.add_argument(
        "--record", action="store_true", help="save the paths for Rerun"
    )
    parser.add_argument(
        "--break-loops",
        action="store_true",
        help="never repeat a move from a cell until a new cell is filled"
    )
    parser.add_argument(
        "--mesh",
        nargs="+",
        metavar="ID_OR_FILE",
        help="test on these meshes instead of a split: Thingi10K ids or "
        "mesh files (.stl, .obj, ...); --split and --episodes are ignored"
    )
    parser.add_argument(
        "--save-paths",
        type=Path,
        metavar="DIR",
        help="write each path, and the Zigzag path on the same grid, as "
        "tables for the report figures (pgfplots) to DIR"
    )
    parser.add_argument("--device", help="cpu or cuda (default: as trained)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    return args


class PathWriter:
    """Writes the path of every evaluated episode as plain tables.

    Takes the place of a RerunVisualizer in evaluate() (same start_episode /
    log_step calls). For an episode named e.g. "mesh_32770" it writes to
    out_dir:
        mesh_32770_cells.dat    x y blocked, one row per cell; a blank line
                                ends each grid row (pgfplots matrix plot)
        mesh_32770_path.dat     step x y new, the agent's cell at every step
        mesh_32770_new.dat      x y, steps that filled a new cell, as
        mesh_32770_wasted.dat   2-point segments separated by blank lines
        mesh_32770_stats.tex    steps, wasted steps and coverage, as text
    and the same _path/_new/_wasted/_stats files for the Zigzag path on the
    same grid, named zigzag_32770_*. x = column + 0.5, y = H - row - 0.5, so row 0 is
    at the top as in the other figures.
    """

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self._name: str | None = None
        self._grid: np.ndarray = np.zeros((0, 0), dtype=bool)
        self._steps: list[tuple[int, int, bool]] = []  # row, col, new cell

    def start_episode(self, name: str, grid) -> None:
        self.close()
        self._name, self._grid, self._steps = name, grid, []

    def log_step(
        self,
        t,
        grid,
        covered,
        pos,
        prev_pos=None,
        new_cell=True,
        reward=None
    ) -> None:
        self._steps.append((pos[0], pos[1], bool(new_cell)))

    def close(self) -> None:
        """Write the episode in progress, if any."""
        if self._name is None:
            return
        grid, name = self._grid, self._name
        mesh = name.split("_", 1)[-1]
        self._write_cells(name, grid)
        self._write_path(name, grid, self._steps)

        zigzag = Zigzag()(~grid)
        covered = np.zeros_like(grid, dtype=bool)
        steps = []
        for r, c in zigzag:
            new = not grid[r, c] and not covered[r, c]
            covered[r, c] |= new
            steps.append((int(r), int(c), new))
        self._write_path(f"zigzag_{mesh}", grid, steps)
        log.info(f"Paths of {name}: {self.out_dir}")
        self._name = None

    def _write_cells(self, name: str, grid) -> None:
        h, w = grid.shape
        with open(self.out_dir / f"{name}_cells.dat", "w") as f:
            f.write("x y blocked\n")
            for r in reversed(range(h)):  # y increasing
                for c in range(w):
                    f.write(f"{c + 0.5} {h - r - 0.5} {int(grid[r, c])}\n")
                f.write("\n")

    def _write_path(self, name: str, grid, steps) -> None:
        h = grid.shape[0]
        xy = [(c + 0.5, h - r - 0.5) for r, c, _ in steps]
        with open(self.out_dir / f"{name}_path.dat", "w") as f:
            f.write("step x y new\n")
            for t, ((x, y), (_, _, new)) in enumerate(zip(xy, steps)):
                f.write(f"{t} {x} {y} {int(new and t > 0)}\n")
        # One 2-point segment per step, split by whether it filled a new cell;
        # blank lines separate the segments (pgfplots: empty line=jump)
        for kind, keep in (("new", True), ("wasted", False)):
            with open(self.out_dir / f"{name}_{kind}.dat", "w") as f:
                f.write("x y\n")
                for t in range(1, len(steps)):
                    if steps[t][2] == keep:
                        (x0, y0), (x1, y1) = xy[t - 1], xy[t]
                        f.write(f"{x0} {y0}\n{x1} {y1}\n\n")
        n_free = int((~grid).sum())
        n_steps = len(steps) - 1
        filled = 1 + sum(new for _, _, new in steps[1:])
        wasted = n_steps - (filled - 1)
        (self.out_dir / f"{name}_stats.tex").write_text(
            f"$T={n_steps}$, $R={wasted}$, {100 * filled / n_free:.0f}\\,\\%"
        )


class Both:
    """Sends evaluate()'s calls to a RerunVisualizer and a PathWriter."""

    def __init__(self, *targets):
        self.targets = targets

    def start_episode(self, *args, **kwargs) -> None:
        for t in self.targets:
            t.start_episode(*args, **kwargs)

    def log_step(self, *args, **kwargs) -> None:
        for t in self.targets:
            t.log_step(*args, **kwargs)


class MeshFiles(GridDataset):
    """GridDataset of given mesh files, so evaluate() can run on them.

    ids are the file names without extension, used in the logs and CSV.
    """

    def __init__(self, paths: list[Path], env: Environment):
        super().__init__([p.stem for p in paths], paths[0].parent,
                         env.loader.data["train"].builder)
        self.paths = paths

    def __getitem__(self, i: int):
        mesh = trimesh.load(self.paths[i], force="mesh")
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f"{self.paths[i]} did not load as a mesh")
        return self.builder.from_mesh(mesh)


def find_meshes(names: list[str], env: Environment) -> list[Path]:
    """Mesh files of --mesh: existing files as given, else Thingi10K ids.

    Logs the split of each Thingi10K mesh: results on train meshes say
    little about new parts.
    """
    raw_dir = Path(env.loader.cfg.raw_dir)
    split_of = {
        mesh_id: split
        for split, data in env.loader.data.items()
        for mesh_id in data.ids
    }
    paths = []
    for name in names:
        path = Path(name).expanduser()
        if not path.is_file():
            found = sorted(raw_dir.glob(f"{name}.*"))
            if not found:
                raise SystemExit(
                    f"--mesh {name}: no such file or id in {raw_dir}"
                )
            path = found[0]
        where = split_of.get(path.stem, "not in the dataset")
        if path.parent != raw_dir:
            where = "own file"
        log.info(f"Mesh {path.stem} ({where}): {path}")
        if where == "train":
            log.warning(f"Mesh {path.stem} was used for training")
        paths.append(path)
    return paths


def newest_run() -> Path:
    """Run folder with the most recently saved agent."""
    agents = list((ROOT / "outputs").glob("*/*/agent.pt"))
    if not agents:
        raise SystemExit("no trained agent in outputs/, run train.py first")
    return max(agents, key=lambda p: p.stat().st_mtime).parent


def load_config(run_dir: Path) -> DictConfig:
    """Config the run was trained with.

    Runs older than env.centered and env.max_idle get them switched off,
    which is how those agents were trained.
    """
    # The saved config uses ${hydra:runtime.cwd}, which only Hydra can fill in
    OmegaConf.register_new_resolver(
        "hydra", lambda key: {"runtime.cwd": str(ROOT)}[key], replace=True
    )
    defaults = OmegaConf.create({"env": {"centered": False, "max_idle": 0}})
    saved = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    cfg = OmegaConf.merge(defaults, saved)
    assert isinstance(cfg, DictConfig)
    return cfg


def inference_ms(agent: Agent, env: Environment, split: str) -> float:
    """Mean time of one agent.act() call in ms, on a grid of the split."""
    obs, info = env.reset(grid=env.loader.sample(split))
    mask = info["action_mask"]
    for _ in range(20):  # warm-up, the first calls are slower
        agent.act(obs, mask, deterministic=True)
    n = 200
    start = time.perf_counter()
    for _ in range(n):
        agent.act(obs, mask, deterministic=True)
    return (time.perf_counter() - start) / n * 1000


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )
    args = parse_args()
    run_dir = args.run_dir or newest_run()
    if not (run_dir / "agent.pt").exists():
        raise SystemExit(f"no agent.pt in {run_dir}")

    cfg = load_config(run_dir)
    cfg.env.sample_seed = args.seed
    set_seed(args.seed)
    device = args.device or cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA not available, falling back to cpu")
        device = "cpu"

    log.info(f"Run: {run_dir}")
    env = Environment(cfg, split=args.split)
    agent = make_agent(cfg, env.obs_shape, ActionSpace.n, device)
    agent.load(run_dir / "agent.pt")
    log.info(f"Loaded {cfg.algo.name}, {cfg.dataset.n_cells} cells, {device}")

    split, n_episodes = args.split, args.episodes
    if args.mesh:  # evaluate() reads its meshes from env.loader.data
        paths = find_meshes(args.mesh, env)
        split, n_episodes = "mesh", len(paths)
        env.loader.data[split] = MeshFiles(paths, env)

    out_dir = run_dir / ("eval_break_loops" if args.break_loops else "eval")
    out_dir.mkdir(exist_ok=True)
    rrd_path = out_dir / f"eval_{split}.rrd"
    viz = None
    if args.record:
        viz = RerunVisualizer(spawn=False, save_path=rrd_path)
    paths = None
    if args.save_paths:
        paths = PathWriter(args.save_paths)
        viz = paths if viz is None else Both(viz, paths)

    metrics = evaluate(
        agent,
        env,
        split,
        n_episodes,
        out_dir,
        viz,  # type: ignore[arg-type]
        break_loops=args.break_loops
    )
    if paths is not None:
        paths.close()  # the last episode
    act_ms = inference_ms(agent, env, split)

    log.info(f"--- {split} results ---")
    log.info(f"coverage   {metrics['coverage']:.1%}")
    log.info(f"complete   {metrics['complete']:.0%} of episodes")
    log.info(f"steps      {metrics['steps']:.0f}")
    log.info(f"return     {metrics['return']:.2f}")
    log.info(f"inference  {act_ms:.2f} ms per action")
    log.info(f"Per mesh: {out_dir / f'eval_{split}.csv'}")
    if args.record:
        log.info(f"Watch it: rerun {rrd_path}")


if __name__ == "__main__":
    main()
