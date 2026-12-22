# Toolpath training project

Deep reinforcement learning for coverage toolpath planning on sliced
3D-printing layers. A layer of a Thingi10K mesh is turned into a binary grid,
and an agent moves one cell per step until every cell of the part is filled.
Three algorithms share one environment, network and reward: Double DQN
(DDQN), PPO and discrete SAC. They are compared with a Zigzag baseline.

## Install

Create the conda environment, then install PyTorch and the other packages:

```sh
conda env create -f environment.yml
conda activate toolpath
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt tensorboard
```

`tensorboard` is not in `requirements.txt` yet, so it is installed separately.

## Data

The meshes come from Thingi10K ([paper](https://arxiv.org/abs/1605.04797),
[download](https://pypi.org/project/thingi10k/)). Use the **raw** variant
of the dataset, not the default npz one, and put the raw files in
`~/Thingi10K/raw_meshes` (one file per model, named by its id). `data/meta.csv` lists every mesh and whether it loads. Meshes that
load and have at most 200,000 faces are split by part into 80 % train, 10 %
validation and 10 % test, with a fixed seed. Paths, grid size and split are
set in `configs/dataset/thingi10k.yaml`.

## Project layout

```
train.py                      train an agent, then evaluate it on validation grids
eval.py                       evaluate a trained agent (other splits, meshes, recordings)
eval_shapes.py                evaluate trained agents on the five synthetic shapes
configs/                      Hydra configuration
  config.yaml                 seed, device, training steps, evaluation
  algo/{dqn,ppo,sac}.yaml     algorithm hyperparameters
  env/env.yaml                observation, step and stuck limits
  rewards/reward_weights.yaml reward weights
  dataset/thingi10k.yaml      mesh folder, grid size, split
src/toolpath_rl/
  dataset/                    meshes -> grids, train/val/test split
  geometry/grid.py            slicing and rasterising a mesh
  envs/                       coverage environment, observation, actions, reward
  networks/                   CNN encoder, Q / policy / value heads
  algos/                      DDQN (dqn.py), PPO, SAC, replay and rollout buffers
  baselines/zigzag.py         Zigzag (boustrophedon) planner
  utils/                      TensorBoard logger, Rerun visualizer, plots
document/project_proposal/    LaTeX report (ieee_report.tex) and its figure data
outputs/                      one folder per training run
```

## Train

```sh
python train.py                    # DDQN with the defaults in configs/
python train.py algo=ppo
python train.py algo=sac
```

Any config value can be changed on the command line:

```sh
python train.py algo=ppo dataset.n_cells=16 train.total_steps=1000000 eval.record=false
```

Each run writes to `outputs/<date>/<algo>_<time>/`: the trained agent
(`agent.pt`), the log (`train.log`), one row per training episode
(`train_episodes.csv`), validation results (`eval_val.csv`) and TensorBoard
files (`tb/`). `eval.record=true` also saves the validation episodes for
Rerun (`eval.rrd`); these files get large on big grids.

### Several runs with one command

Hydra's multirun (`-m`) runs every combination of the listed values, one
after another:

```sh
python train.py -m algo=dqn,ppo,sac seed=1,2,3 env.sample_seed='${seed}' \
    dataset.n_cells=16 rewards.w_stuck=0 train.total_steps=300000 eval.record=false \
    hydra.sweep.dir=outputs/compare hydra.sweep.subdir='${algo.name}_seed${seed}'
```

Keys that exist for one algorithm only, such as `algo.eps_decay_steps` (DDQN),
cannot be set in a sweep over several algorithms.

### Watch training

```sh
tensorboard --logdir outputs
```

## Evaluate

`eval.py` loads a run's config and agent, and runs the greedy policy:

```sh
python eval.py                                     # newest run, 10 validation grids
python eval.py outputs/sac_300k/cells16_seed1 --split test --episodes 100
python eval.py RUN --mesh 32770 1716283            # given Thingi10K meshes
python eval.py RUN --mesh ~/parts/bracket.stl      # any mesh file
python eval.py RUN --episodes 5 --record           # save for Rerun
```

| Option | Meaning |
|---|---|
| `--split train\|val\|test` | split to evaluate on (default `val`) |
| `--episodes N` | number of grids (default 10) |
| `--seed S` | order of the meshes; keep it fixed to compare agents |
| `--mesh ID_OR_FILE ...` | Thingi10K ids or mesh files instead of a split |
| `--record` | save the episodes to `.rrd`; open with `rerun <file>` |
| `--break-loops` | never repeat a move from a cell until a new cell is filled |
| `--save-paths DIR` | write the paths, and Zigzag on the same grids, for the report |
| `--device cpu\|cuda` | default: as trained |

Results go to `<run>/eval/` (or `<run>/eval_break_loops/`):
`eval_<split>.csv` with one row per mesh. Running the same split again
overwrites it. An agent only works on the grid size it was trained on.

### Synthetic shapes

`eval_shapes.py` runs trained agents on the five synthetic shapes of the
Zigzag baseline (square, L-shape, ring, comb, star), at the grid size each
run was trained on. It writes paths in the same format as
`eval.py --save-paths`, into one folder per algorithm under `OUT_DIR`:

```sh
python eval_shapes.py OUT_DIR RUN_DIR [RUN_DIR ...]
```

To summarise every test evaluation in one table:

```sh
bash -c 'for f in outputs/*/*/eval/eval_test.csv; do awk -F, -v r="$f" "NR>1{c+=\$2; d+=(\$5==\"True\"); n++} END{printf \"%-50s coverage %5.1f%%  complete %3.0f%%  (%d meshes)\n\", r, 100*c/n, 100*d/n, n}" "$f"; done'
```

## Report

The report is `document/project_proposal/ieee_report.tex` (IEEE conference
format). Its graphs are drawn by pgfplots from the tables in
`document/project_proposal/data/`. After new training runs, rebuild them and
the PDF:

```sh
bash document/project_proposal/data/make_plot_data.sh
cd document/project_proposal && latexmk -pdf ieee_report.tex
```

The toolpath figure needs the paths of each agent:

```sh
python eval.py outputs/dqn_300k/cells16_seed1 --mesh 32770 1716283 --save-paths document/project_proposal/data/paths/ddqn
python eval.py outputs/ppo_short/cells16_seed1 --mesh 32770 1716283 --save-paths document/project_proposal/data/paths/ppo
python eval.py outputs/sac_300k/cells16_seed1 --mesh 32770 1716283 --save-paths document/project_proposal/data/paths/sac
```
