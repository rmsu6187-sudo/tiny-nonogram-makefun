// Deterministic nonogram solver.
//
// These puzzles are planted at random and kept only when exact line solving
// cannot finish them, so propagation alone barely bites: at density near one
// half a fresh line's placements overlap almost nowhere, and the work is
// search. The search therefore has to ignite one line at a time:
//
// - Propagation: for every row and column, a pair of placement DPs (forward:
//   which blocks can still fit in a suffix; backward: which blocks fit in a
//   prefix) decides for each cell whether some placement of the line's blocks
//   consistent with the known cells covers it, and whether some consistent
//   placement leaves it empty. A cell that only one outcome survives is
//   forced. Lines are re-solved to a fixed point across the whole grid.
// - Branching: a counting version of the same DPs counts the placements of
//   every line. The search picks the unfinished line with the fewest
//   placements left (the most constrained line) and guesses its most evenly
//   split unknown cell, trying first the outcome more placements support.
//   Guesses stay concentrated in one line until it collapses, and its cells
//   then constrain every crossing line. A wrong guess is refuted by exact
//   propagation and the search backtracks.
//
// Placement counts are cached per line and recomputed only for lines that
// changed. The search is bounded by a node budget counted in work, never by
// the clock, and every choice is made in a fixed order, so two runs of this
// program on the same input write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

interface LineDP {
  n: number;
  k: number;
  bodyOk: (j: number, s: number) => boolean;
  F: (j: number, pos: number) => boolean;
  G: (j: number, i: number) => boolean;
  fPref: Int32Array;
}

// Build the placement DPs of one line against its clue.
function lineDP(cells: Int8Array, blocks: number[]): LineDP {
  const n = cells.length;
  const k = blocks.length;
  const ePref = new Int32Array(n + 1);
  const fPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    ePref[i + 1] = ePref[i]! + (cells[i] === EMPTY ? 1 : 0);
    fPref[i + 1] = fPref[i]! + (cells[i] === FILLED ? 1 : 0);
  }
  // Block j may occupy [s, s + blocks[j]) when it covers no known-empty cell.
  const bodyOk = (j: number, s: number): boolean =>
    s + blocks[j]! <= n && ePref[s + blocks[j]!]! - ePref[s]! === 0;
  // F(j, pos): blocks j..k-1 can be placed inside [pos, n) covering every
  // known-filled cell there.
  const fMemo = new Int8Array((k + 1) * (n + 1)).fill(-1);
  const F = (j: number, pos: number): boolean => {
    if (pos >= n) return j === k;
    if (j === k) return fPref[n]! - fPref[pos]! === 0;
    const idx = j * (n + 1) + pos;
    const m = fMemo[idx]!;
    if (m !== -1) return m === 1;
    let ok = false;
    if (cells[pos] !== FILLED && F(j, pos + 1)) ok = true;
    if (
      !ok &&
      bodyOk(j, pos) &&
      (pos + blocks[j]! === n || cells[pos + blocks[j]!] !== FILLED) &&
      F(j + 1, pos + blocks[j]! + 1)
    ) {
      ok = true;
    }
    fMemo[idx] = ok ? 1 : 0;
    return ok;
  };
  // G(j, i): blocks 0..j-1 can be placed inside [0, i) covering every
  // known-filled cell there.
  const gMemo = new Int8Array((k + 1) * (n + 1)).fill(-1);
  const G = (j: number, i: number): boolean => {
    if (j === 0) return fPref[i]! === 0;
    if (i <= 0) return false;
    const idx = j * (n + 1) + i;
    const m = gMemo[idx]!;
    if (m !== -1) return m === 1;
    let ok = false;
    if (cells[i - 1] !== FILLED && G(j, i - 1)) ok = true;
    if (!ok) {
      const s = i - blocks[j - 1]!;
      if (
        s >= 0 &&
        bodyOk(j - 1, s) &&
        (s === 0 ? j - 1 === 0 : cells[s - 1] !== FILLED && G(j - 1, s - 1))
      ) {
        ok = true;
      }
    }
    gMemo[idx] = ok ? 1 : 0;
    return ok;
  };
  return { n, k, bodyOk, F, G, fPref };
}

// Solve one line exactly against its clue. Returns a new array with every
// forced cell set, or null when no placement is consistent with the known
// cells.
function solveLine(cells: Int8Array, blocks: number[]): Int8Array | null {
  const { n, k, bodyOk, F, G } = lineDP(cells, blocks);
  if (!F(0, 0)) return null;
  const out = new Int8Array(cells);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    // Can some consistent placement cover cell i?
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const b = blocks[j]!;
      for (let s = Math.max(0, i - b + 1); s <= i && s + b <= n; s++) {
        if (!bodyOk(j, s)) continue;
        const before = s === 0 ? j === 0 : cells[s - 1] !== FILLED && G(j, s - 1);
        if (!before) continue;
        const after =
          (s + b === n || cells[s + b] !== FILLED) && F(j + 1, s + b + 1);
        if (after) {
          canFill = true;
          break;
        }
      }
    }
    // Can some consistent placement leave cell i empty?
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (G(j, i) && F(j, i + 1)) {
        canEmpty = true;
        break;
      }
    }
    if (!canFill && !canEmpty) return null;
    if (!canFill) out[i] = EMPTY;
    else if (!canEmpty) out[i] = FILLED;
  }
  return out;
}

const COUNT_CAP = 1e15;

interface LineCounts {
  total: number;
  fillWays: Float64Array;
  emptyWays: Float64Array;
  unknowns: number;
}

// Counting twin of lineDP: how many placements of the line's blocks are
// consistent with the known cells, and for each unknown cell how many of
// them fill it and how many leave it empty. Counts are capped; only their
// comparisons guide the search.
function lineCounts(cells: Int8Array, blocks: number[]): LineCounts {
  const n = cells.length;
  const k = blocks.length;
  const ePref = new Int32Array(n + 1);
  const fPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    ePref[i + 1] = ePref[i]! + (cells[i] === EMPTY ? 1 : 0);
    fPref[i + 1] = fPref[i]! + (cells[i] === FILLED ? 1 : 0);
  }
  const bodyOk = (j: number, s: number): boolean =>
    s + blocks[j]! <= n && ePref[s + blocks[j]!]! - ePref[s]! === 0;
  const cap = (x: number): number => (x > COUNT_CAP ? COUNT_CAP : x);
  // cF(j, pos): number of placements of blocks j..k-1 inside [pos, n)
  // covering every known-filled cell there.
  const fMemo = new Float64Array((k + 1) * (n + 1)).fill(-1);
  const cF = (j: number, pos: number): number => {
    if (pos >= n) return j === k ? 1 : 0;
    if (j === k) return fPref[n]! - fPref[pos]! === 0 ? 1 : 0;
    const idx = j * (n + 1) + pos;
    const m = fMemo[idx]!;
    if (m !== -1) return m;
    let total = 0;
    if (cells[pos] !== FILLED) total += cF(j, pos + 1);
    if (
      bodyOk(j, pos) &&
      (pos + blocks[j]! === n || cells[pos + blocks[j]!] !== FILLED)
    ) {
      total += cF(j + 1, pos + blocks[j]! + 1);
    }
    const v = cap(total);
    fMemo[idx] = v;
    return v;
  };
  // cG(j, i): number of placements of blocks 0..j-1 inside [0, i) covering
  // every known-filled cell there.
  const gMemo = new Float64Array((k + 1) * (n + 1)).fill(-1);
  const cG = (j: number, i: number): number => {
    if (j === 0) return fPref[i]! === 0 ? 1 : 0;
    if (i <= 0) return 0;
    const idx = j * (n + 1) + i;
    const m = gMemo[idx]!;
    if (m !== -1) return m;
    let total = 0;
    if (cells[i - 1] !== FILLED) total += cG(j, i - 1);
    const s = i - blocks[j - 1]!;
    if (s >= 0 && bodyOk(j - 1, s)) {
      if (s === 0) {
        if (j - 1 === 0) total += 1;
      } else if (cells[s - 1] !== FILLED) {
        total += cG(j - 1, s - 1);
      }
    }
    const v = cap(total);
    gMemo[idx] = v;
    return v;
  };
  const fillWays = new Float64Array(n);
  const emptyWays = new Float64Array(n);
  let unknowns = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === UNKNOWN) {
      unknowns++;
      let fw = 0;
      for (let j = 0; j < k; j++) {
        const b = blocks[j]!;
        for (let s = Math.max(0, i - b + 1); s <= i && s + b <= n; s++) {
          if (!bodyOk(j, s)) continue;
          const before =
            s === 0
              ? j === 0
                ? 1
                : 0
              : cells[s - 1] !== FILLED
                ? cG(j, s - 1)
                : 0;
          if (before === 0) continue;
          const after =
            s + b === n || cells[s + b] !== FILLED ? cF(j + 1, s + b + 1) : 0;
          fw += before * after;
        }
      }
      fillWays[i] = fw;
      let ew = 0;
      for (let j = 0; j <= k; j++) ew += cG(j, i) * cF(j, i + 1);
      emptyWays[i] = ew;
    }
  }
  return { total: cF(0, 0), fillWays, emptyWays, unknowns };
}

// Iterate line solving over the dirty rows and columns until a fixed point.
// Mutates `grid` and the dirty sets, and records in `changedRows` /
// `changedCols` every line in which a cell changed. Returns false on
// contradiction.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  changedRows: Uint8Array,
  changedCols: Uint8Array,
): boolean {
  const { w, h } = p;
  const line = new Int8Array(Math.max(w, h));
  let any = true;
  while (any) {
    any = false;
    for (let r = 0; r < h; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      any = true;
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c]!;
      const out = solveLine(line.subarray(0, w), p.rows[r]!);
      if (out === null) return false;
      for (let c = 0; c < w; c++) {
        if (out[c] !== line[c]) {
          grid[r * w + c] = out[c]!;
          colDirty[c] = 1;
          changedRows[r] = 1;
          changedCols[c] = 1;
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      any = true;
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c]!;
      const out = solveLine(line.subarray(0, h), p.cols[c]!);
      if (out === null) return false;
      for (let r = 0; r < h; r++) {
        if (out[r] !== line[r]) {
          grid[r * w + c] = out[r]!;
          rowDirty[r] = 1;
          changedRows[r] = 1;
          changedCols[c] = 1;
        }
      }
    }
  }
  return true;
}

let nodeBudget = 0;

interface CountCache {
  rows: (LineCounts | null)[];
  cols: (LineCounts | null)[];
}

// Propagate, then guess within the most constrained unfinished line.
// Returns a completed grid, or null when this branch (or the node budget)
// is exhausted.
function search(
  p: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  cache: CountCache,
): Int8Array | null {
  const { w, h } = p;
  // Lines whose cells the incoming assignment touched need fresh counts
  // even if propagation changes nothing else in them.
  const staleRows = new Uint8Array(rowDirty);
  const staleCols = new Uint8Array(colDirty);
  const changedRows = new Uint8Array(h);
  const changedCols = new Uint8Array(w);
  if (!propagate(p, grid, rowDirty, colDirty, changedRows, changedCols)) {
    return null;
  }
  for (let r = 0; r < h; r++) if (changedRows[r]) staleRows[r] = 1;
  for (let c = 0; c < w; c++) if (changedCols[c]) staleCols[c] = 1;
  const line = new Int8Array(Math.max(w, h));
  let totalUnknowns = 0;
  for (let r = 0; r < h; r++) {
    if (cache.rows[r] === null || staleRows[r]) {
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c]!;
      cache.rows[r] = lineCounts(line.subarray(0, w), p.rows[r]!);
    }
    totalUnknowns += cache.rows[r]!.unknowns;
  }
  if (totalUnknowns === 0) return grid;
  for (let c = 0; c < w; c++) {
    if (cache.cols[c] === null || staleCols[c]) {
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c]!;
      cache.cols[c] = lineCounts(line.subarray(0, h), p.cols[c]!);
    }
  }
  // Most constrained unfinished line: fewest placements, then fewest
  // unknowns, rows before columns, lowest index first.
  let bestIsRow = true;
  let bestIndex = -1;
  let bestTotal = Infinity;
  let bestUnknowns = Infinity;
  for (let r = 0; r < h; r++) {
    const lc = cache.rows[r]!;
    if (lc.unknowns === 0) continue;
    if (
      lc.total < bestTotal ||
      (lc.total === bestTotal && lc.unknowns < bestUnknowns)
    ) {
      bestTotal = lc.total;
      bestUnknowns = lc.unknowns;
      bestIsRow = true;
      bestIndex = r;
    }
  }
  for (let c = 0; c < w; c++) {
    const lc = cache.cols[c]!;
    if (lc.unknowns === 0) continue;
    if (
      lc.total < bestTotal ||
      (lc.total === bestTotal && lc.unknowns < bestUnknowns)
    ) {
      bestTotal = lc.total;
      bestUnknowns = lc.unknowns;
      bestIsRow = false;
      bestIndex = c;
    }
  }
  if (bestIndex < 0) return grid;
  const lc = bestIsRow ? cache.rows[bestIndex]! : cache.cols[bestIndex]!;
  // Most evenly split unknown cell of that line.
  let branchPos = -1;
  let bestScore = Infinity;
  let fillFirst = true;
  const len = bestIsRow ? w : h;
  for (let i = 0; i < len; i++) {
    const cell = bestIsRow ? grid[bestIndex * w + i]! : grid[i * w + bestIndex]!;
    if (cell !== UNKNOWN) continue;
    const fw = lc.fillWays[i]!;
    const ew = lc.emptyWays[i]!;
    const score = Math.abs(Math.log(fw) - Math.log(ew));
    if (score < bestScore) {
      bestScore = score;
      branchPos = i;
      fillFirst = fw >= ew;
    }
  }
  if (branchPos < 0) return grid;
  if (nodeBudget <= 0) return null;
  nodeBudget--;
  const order = fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  const br = bestIsRow ? bestIndex : branchPos;
  const bc = bestIsRow ? branchPos : bestIndex;
  for (const v of order) {
    const copy = new Int8Array(grid);
    copy[br * w + bc] = v;
    const rd = new Uint8Array(h);
    const cd = new Uint8Array(w);
    rd[br] = 1;
    cd[bc] = 1;
    const childCache: CountCache = {
      rows: cache.rows.slice(),
      cols: cache.cols.slice(),
    };
    const res = search(p, copy, rd, cd, childCache);
    if (res !== null) return res;
  }
  return null;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (s: string): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(clue(lines[1 + r]!));
  for (let c = 0; c < w; c++) cols.push(clue(lines[1 + h + c]!));
  return { w, h, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
  const area = p.w * p.h;
  nodeBudget = area <= 1000 ? 20000 : area <= 2500 ? 3000 : 500;
  const rowDirty = new Uint8Array(p.h).fill(1);
  const colDirty = new Uint8Array(p.w).fill(1);
  const cache: CountCache = {
    rows: new Array(p.h).fill(null),
    cols: new Array(p.w).fill(null),
  };
  const solved = search(p, grid, rowDirty, colDirty, cache);
  const finalGrid = solved ?? grid;
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) {
      s += finalGrid[r * p.w + c] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
