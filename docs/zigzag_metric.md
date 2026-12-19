# Coverage speed metric (Zigzag baseline)

How the coverage speed metrics in `outputs/zigzag_metrics.csv` are computed.
Every value follows from three things: the grid, the agent's path, and the
step at which coverage is complete.

Code:

- `src/toolpath_rl/envs/grid.py`: slicing and rasterization
- `src/toolpath_rl/baselines/zigzag.py`: Zigzag policy and metrics
- `eval_zigzag.py`: evaluation over the test geometries, CSV and figures

---

## 1. The grid: which cells must be filled

Let the slice be a region $P \subset \mathbb{R}^2$ with bounding box
$[x_0,x_1]\times[y_0,y_1]$. With $N = 64$ cells on the longest side, the cell
size is

$$
h = \frac{\max(x_1-x_0,\; y_1-y_0)}{N}.
$$

Cell $(r,c)$ has its centre at

$$
\mathbf{x}_{rc} = \big(x_0 + (c+\tfrac12)h,\; y_1 - (r+\tfrac12)h\big).
$$

A cell is free (white, must be filled) when its centre lies in $P$:

$$
F = \{(r,c) : \mathbf{x}_{rc} \in P\}, \qquad n = |F|.
$$

Code (`src/toolpath_rl/envs/grid.py`, `rasterize`):

```python
cell = max(x1 - x0, y1 - y0) / n_cells                     # h
xs = x0 + (np.arange(...) + 0.5) * cell                    # centre x of each column
ys = y0 + (np.arange(...) + 0.5) * cell                    # centre y of each row
gx, gy = np.meshgrid(xs, ys[::-1])                         # row 0 = top
return shapely.contains_xy(region, gx, gy)                 # True where centre ∈ P  →  F
```

`free.sum()` is $n$. For the ring, $n = 2400$.

---

## 2. The agent's path and the filled cells

The agent's path is a sequence of cells $p_0, p_1, \dots, p_T$. Each move
goes to one of the four neighbours:

$$
\|p_{t+1} - p_t\|_1 = 1 .
$$

The set of cells filled after $t$ steps is the set of free cells visited so
far:

$$
C_t = \{p_0, p_1, \dots, p_t\} \cap F, \qquad f_t = |C_t|.
$$

Each step either fills a new cell or fills nothing:

$$
f_{t+1} = f_t + \mathbb{1}\big[p_{t+1} \in F \setminus C_t\big], \qquad f_0 = 1.
$$

Code (`src/toolpath_rl/baselines/zigzag.py`, `zigzag`). `covered` is $C_t$
and `filled` is the list $[f_0, f_1, \dots]$:

```python
covered[pos] = True; filled = [1]                  # f_0 = 1 (start cell)
for pos in path:                                   # each loop iteration = one step
    if free[pos] and not covered[pos]:             # p_{t+1} ∈ F \ C_t ?
        covered[pos] = True
        filled.append(filled[-1] + 1)              # f_{t+1} = f_t + 1
    else:
        filled.append(filled[-1])                  # f_{t+1} = f_t  (wasted step)
```

---

## 3. The Zigzag rule: which path is taken

**Order.** The snake order $\sigma = (\sigma_1, \dots, \sigma_n)$ lists every
cell of $F$ row by row, left→right on even rows and right→left on odd rows
(`snake_order`).

**Moving.** The agent goes through $\sigma$ and skips any target it already
filled on the way somewhere else. To reach the next unfilled target $q$ from
its current cell $p$, it follows a shortest 4-neighbour path. The length of
that path is

$$
d(p, q) = \text{length of the shortest path from } p \text{ to } q \text{ through cells of } F.
$$

If no such path exists (separate islands), it uses the shortest path through
any grid cell instead. `shortest_path` is a breadth-first search, so the path
really is the shortest one.

```python
for target in order[1:]:                               # σ_2, σ_3, …
    if covered[target]: continue                       # already filled in passing
    path = shortest_path(free, pos, target)            # through F
    if path is None:
        path = shortest_path(everywhere, pos, target)  # islands: cross empty space
```

So the total number of steps is the sum of these distances:

$$
T = \sum_{k} d(q_{k-1}, q_k),
$$

where $q_0 = \sigma_1$ and $q_1, q_2, \dots$ are the targets that were still
unfilled when the agent headed for them. When the next target is a neighbour,
$d = 1$. When a hole is in the way, $d > 1$, and the extra cells on that
detour are usually already filled.

---

## 4. Completion time and the two speed metrics

The run ends when every free cell is filled:

$$
T^* = \min\{t : f_t = n\} = \texttt{len(filled)} - 1.
$$

The two metrics are

$$
\text{speed}_{\%} = \frac{100\,\%}{T^*}
\qquad\qquad
\text{cells/step} = \frac{n - 1}{T^*}.
$$

Code (`src/toolpath_rl/baselines/zigzag.py`, `speed_metrics`):

```python
steps = len(filled) - 1                       # T*
"speed_pct_per_step": 100.0 / steps,          # 100 / T*
"cells_per_step":     (n_free - 1) / steps,   # (n-1) / T*
```

Why these formulas:

- **%/step**: after $T^*$ steps 100 % of the area is covered, so the average
  gain per step is $100/T^*$.
- **cells/step**: the start cell is filled at $t = 0$ without moving, so
  $n-1$ cells have to be filled by moves. Dividing by the moves made gives the
  share of steps that were useful.

---

## 5. Upper bound and wasted steps

Each step fills at most one cell, so $f_t \le 1 + t$. To reach
$f_{T^*} = n$ you need

$$
T^* \ge n - 1
\quad\Longrightarrow\quad
\text{cells/step} \le 1,
\qquad
\text{speed}_{\%} \le \frac{100}{n-1}.
$$

Write the completion time as the minimum plus the steps that filled nothing,
$R$:

$$
T^* = (n - 1) + R, \qquad R = \#\{t : f_{t+1} = f_t\},
$$

which gives

$$
\text{cells/step} = \frac{n-1}{n-1+R}.
$$

So the metric depends only on how many steps were wasted on cells that were
already filled or outside the part. Zigzag scores exactly 1 when $R = 0$.

---

## 6. Worked numbers

| geometry       |  $n$ | $T^*$ | $R = T^* - (n-1)$ | $100/T^*$ | $(n-1)/T^*$ |
|----------------|-----:|------:|------------------:|----------:|------------:|
| square         | 4096 |  4095 |                 0 |    0.0244 |       1.000 |
| L-shape        | 2652 |  2651 |                 0 |    0.0377 |       1.000 |
| ring           | 2400 |  3809 |              1410 |    0.0263 |       0.630 |
| comb           | 2158 |  3543 |              1386 |    0.0282 |       0.609 |
| star           | 1340 |  1723 |               384 |    0.0580 |       0.777 |
| thingi_32770   | 1613 |  1641 |                29 |    0.0609 |       0.982 |
| thingi_1716283 | 1562 |  3164 |              1603 |    0.0316 |       0.493 |

Ring, step by step: $100/3809 = 0.0263$ %/step and $2399/3809 = 0.630$. Of the
3809 steps, 1410 (37 %) filled nothing. They were spent going around the
central hole.

---

## 7. Why %/step can't be compared across geometries

$$
\text{speed}_{\%} = \frac{100}{n-1+R}.
$$

This depends on both $R$ (the planner's quality) **and** $n$ (the part's
size). The square has $R = 0$, which is perfect, but because $n = 4096$ it
still gets the lowest %/step. cells/step $= \frac{n-1}{n-1+R}$ only falls
when $R$ grows, so it is the fair number for comparing geometries. %/step is
fair only when comparing Zigzag against RL **on the same geometry**, because
$n$ is then the same for both.

---

## 8. Reproduce

```sh
~/miniconda3/envs/toolpath/bin/python eval_zigzag.py
~/miniconda3/envs/toolpath/bin/python eval_zigzag.py --plot-only --metric cells_per_step
```

Outputs: `outputs/zigzag_metrics.csv`,
`outputs/speed_vs_geometry_<metric>.svg/.png`, `outputs/grids.svg/.png`.

An RL agent is compared fairly only if its environment uses the same rules:
the same grid (`rasterize`, $N = 64$), one 4-neighbour move per step, a
revisited cell counted as a step, and the same start cell. Append its rows to
the CSV with `method=RL` and rerun with `--plot-only`.
