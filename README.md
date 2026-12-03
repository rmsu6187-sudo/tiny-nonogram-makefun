# Tiny Nonogram Solver

A deterministic solver for nonogram (数织 / picross) puzzles, built for
make.fun's "Build the best nonogram solver" bounty
(`nonogram-solver-01-run-20261202`).

## How it runs

The grader executes `node main.ts`. The program reads every puzzle id under
`/input` (overridable with `MAKEFUN_INPUT_DIR`), where `<id>/puzzle.txt`
holds `W H`, then the H row clues, then the W column clues (space-separated
block lengths; `0` means an empty line). For each id it writes
`/output/<id>/solution.txt` (overridable with `MAKEFUN_OUTPUT_DIR`): one
line per row, `#` for a filled cell and `.` for an empty one. Any grid that
satisfies every row and column clue scores; the puzzles may have many
solutions.

## Approach

The generator keeps only puzzles that exact line solving cannot finish, so
propagation alone barely bites — at density near one half a fresh line's
placements overlap almost nowhere. The solver therefore pairs exact
propagation with focused search:

- **Propagation.** For every row and column, a pair of placement DPs
  (forward: which blocks can still fit in a suffix; backward: which fit in
  a prefix) decides for each cell whether some placement of the line's
  blocks consistent with the known cells covers it, and whether some
  consistent placement leaves it empty. A cell for which only one outcome
  survives is forced. Lines are re-solved to a fixed point across the grid.
- **Branching.** A counting version of the same DPs counts the placements
  of every line. The search picks the unfinished line with the fewest
  placements left (the most constrained line) and guesses its most evenly
  split unknown cell, trying first the outcome more placements support.
  Guesses stay concentrated in one line until it collapses, and its cells
  then constrain every crossing line; a wrong guess is refuted by exact
  propagation and the search backtracks.

Placement counts are cached per line and recomputed only for lines that
changed. The search is bounded by a node budget counted in work, never by
the clock, and every choice is made in a fixed order, so two runs on the
same input write byte-identical output.

## Practice result

On the kit's practice set the solver completes 5 of 10 puzzles (the two
small tiers and one of the mid-size ones) for **500,000** points against
the house baseline line-guess 1.0.0's 200,000, in about 16 seconds for the
whole set.
