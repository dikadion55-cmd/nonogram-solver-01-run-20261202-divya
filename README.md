[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/dikadion55-cmd/nonogram-solver-01-run-20261202-divya/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/dikadion55-cmd/nonogram-solver-01-run-20261202-divya/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Divya Gridlock — nonogram solver

A from-scratch nonogram solver in a single `main.ts` (Node 22, builtins
only), written for the make.fun `nonogram-solver-01-run-20261202`
competition. One run answers all 10 instances of a set.

## How it works

1. **Exact DP line solving.** Each row and column is solved by a
   forward/backward feasibility DP over its clue blocks (gap states plus
   in-block states). A cell is forced filled or forced empty only when
   every placement consistent with the cells known so far agrees on it.
   Forced cells propagate through a dirty-line worklist to a fixpoint.
2. **Probing.** Every unknown cell is tried both ways with propagation: a
   side that contradicts forces the other value, and cells both trial
   grids agree on are adopted. Passes repeat until a full pass makes no
   progress. This is what cracks the mid-size random puzzles that plain
   line solving leaves almost untouched (on the practice set it cut one
   44×43 puzzle from 1,874 unknowns to 26).
3. **Depth-first search.** When probing stalls, the solver branches on the
   most constrained unknown cell (smallest row-unknown + column-unknown
   sum, ties broken by row then column), trying filled first, then empty.

## Budgets

All budgets are counted in work, never wall-clock time, so two runs write
identical bytes: at most 4,000 DFS nodes per small puzzle (1,200 per
large one), 20,000 probe trials per small puzzle (6,000 per large one,
50,000 for the whole set), and 400,000 line solves for the whole set. A
puzzle that exhausts its budget still writes a valid-format grid (best
partial result, unknowns as `.`), so the run always completes. The dense
60–70 puzzles resist search by design and are left to bail cleanly.

## Practice result

6/10 solved (600,000): i001–i006 solved, i007–i010 unsolved. Full run
takes ~47s of the 60s wall budget.

## Run

```sh
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

Reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (`W H`, then row clues, then
column clues) and writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (one line
per row of `#`/`.`). Set `DIVYA_DEBUG=1` for per-puzzle progress on
stderr.
