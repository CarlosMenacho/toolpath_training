import logging
import sys
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Point, Polygon, box

sys.path.insert(0, str(Path.cwd()))
from eval import PathWriter, load_config
from src.toolpath_rl.algos import make_agent
from src.toolpath_rl.envs import ActionSpace, Environment
from src.toolpath_rl.geometry import GridBuilder
from train import evaluate, set_seed

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def synthetic_shapes():
    comb = box(0, 0, 10, 2).union(
        box(0, 0, 10, 10).difference(
            box(1, 2, 3, 10).union(box(4, 2, 6, 10)).union(box(7, 2, 9, 10))
        )
    )
    return {
        "square": [box(0, 0, 10, 10)],
        "L-shape": [box(0, 0, 10, 4).union(box(0, 0, 4, 10))],
        "ring": [Point(0, 0).buffer(5).difference(Point(0, 0).buffer(2.5))],
        "comb": [comb],
        "star": [
            Polygon([((5 if k % 2 == 0 else 2) * np.cos(np.pi * k / 5),
                      (5 if k % 2 == 0 else 2) * np.sin(np.pi * k / 5))
                     for k in range(10)])
        ],
    }


class Shapes:
    """Minimal stand-in for GridDataset: ids, len and grid by index."""

    def __init__(self, grids: dict[str, np.ndarray]):
        self.ids = list(grids)
        self._grids = list(grids.values())

    def __len__(self):
        return len(self._grids)

    def __getitem__(self, i):
        return self._grids[i]


def main():
    out_root = Path(sys.argv[1])
    for run_dir in map(Path, sys.argv[2:]):
        cfg = load_config(run_dir)
        cfg.env.sample_seed = 0
        set_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        env = Environment(cfg, split="val")
        builder = GridBuilder(n_cells=cfg.dataset.n_cells)
        grids = {
            k: builder.from_polygons(v)
            for k, v in synthetic_shapes().items()
        }
        for k, g in grids.items():
            print(f"{k}: {g.shape[1]}x{g.shape[0]}, n={(~g).sum()}")
        env.loader.data["shape"] = Shapes(grids)
        agent = make_agent(cfg, env.obs_shape, ActionSpace.n, device)
        agent.load(run_dir / "agent.pt")
        out = out_root / cfg.algo.name
        out.mkdir(parents=True, exist_ok=True)
        writer = PathWriter(out)
        evaluate(agent, env, "shape", len(grids), out, writer)
        writer.close()
        print(f"=== {cfg.algo.name}: {out}")


if __name__ == "__main__":
    main()
