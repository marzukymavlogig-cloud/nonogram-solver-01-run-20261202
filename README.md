# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/marzukymavlogig-cloud/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/marzukymavlogig-cloud/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

An exact nonogram solver: one program answers all 10 instances of a set in a
single run, finding a grid that satisfies every row and column clue.

[Bounty page](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it works

The puzzles are planted grids whose clues are filtered so line-solving alone
cannot finish them — search is essential. The solver:

1. **Exact line solving.** Each row/column is solved by a forward/backward DP
   over its clue blocks; a cell is forced only when every consistent
   placement agrees on it. Propagation runs dirty rows/columns to a fixed
   point.
2. **Loopy belief propagation.** Row and column clues are the factors of a
   factor graph over the cells. Proper factor messages (cavity: a factor
   never feeds its own message back) give per-cell fill probabilities that
   reach 98.5–99.2% accuracy against the planted grid after ~30 sweeps.
   Messages are damped (0.5 in log-odds) and beliefs are clamped to
   [1e-4, 1-1e-4].
3. **Depth-first search.** Branch on the unknown cell with the most extreme
   belief, likelier value first; BP is refreshed 15 sweeps at the root and 3
   warm-started sweeps every fourth depth deeper down. All budgets are
   counts of work and search nodes — no clock, no randomness — so two runs
   write byte-identical output.

A hard instance that cannot be solved inside its work budget is answered
with an all-empty grid (valid format, 0 points) so the run still finishes
well inside the 60 s wall.

## Local grade (practice set, official `grade-local`, `--driver process`)

| | Score |
|---|---|
| This solver | **900,000** (9/10 instances) |
| House baseline line-guess 1.0.0 | 200,000 (2/10 instances) |

Solved: i001–i007, i009, i010. Unsolved: i008 (60×67) — the search reaches
depth ~444 but cannot close the last decisions inside the work budget.
Total run time: **13.5 s** (limit 60 s). Two runs byte-identical.

## Usage

```sh
node main.ts   # reads $MAKEFUN_INPUT_DIR (default /input), writes $MAKEFUN_OUTPUT_DIR (default /output)
```

Node 22 stdlib only, no dependencies, no network. See `BUILD_LOG.md` for the
full design, verification, and grading record.
