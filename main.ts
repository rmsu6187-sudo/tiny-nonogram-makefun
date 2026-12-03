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

class SatSolver {
  nVars = 0;
  assigns: Int8Array = new Int8Array(0); // 0 undef, 1 true, -1 false
  polarity: Int8Array = new Int8Array(0);
  activity: Float64Array = new Float64Array(0);
  level: Int32Array = new Int32Array(0);
  reason: Int32Array = new Int32Array(0); // clause id or -1
  seen: Uint8Array = new Uint8Array(0);
  clauses: (Int32Array | null)[] = []; // problem + learnt, id = index
  learntFlag: Uint8Array = new Uint8Array(0);
  learntIds: number[] = [];
  watches: number[][] = [];
  trail: number[] = [];
  trailLim: number[] = [];
  qhead = 0;
  varInc = 1;
  heap: number[] = [];
  inHeap: Uint8Array = new Uint8Array(0);
  heapPos: Int32Array = new Int32Array(0);
  conflicts = 0;
  ok = true;

  newVar(): number {
    const v = this.nVars++;
    const grow8 = (a: Int8Array): Int8Array => {
      if (a.length >= this.nVars) return a;
      const b = new Int8Array(Math.max(this.nVars, a.length * 2 + 16));
      b.set(a);
      return b;
    };
    const growU8 = (a: Uint8Array): Uint8Array => {
      if (a.length >= this.nVars) return a;
      const b = new Uint8Array(Math.max(this.nVars, a.length * 2 + 16));
      b.set(a);
      return b;
    };
    this.assigns = grow8(this.assigns);
    this.polarity = grow8(this.polarity);
    this.seen = growU8(this.seen);
    this.inHeap = growU8(this.inHeap);
    if (this.activity.length < this.nVars) {
      const b = new Float64Array(Math.max(this.nVars, this.activity.length * 2 + 16));
      b.set(this.activity);
      this.activity = b;
    }
    if (this.level.length < this.nVars) {
      const b = new Int32Array(Math.max(this.nVars, this.level.length * 2 + 16));
      b.set(this.level);
      this.level = b;
    }
    if (this.reason.length < this.nVars) {
      const b = new Int32Array(Math.max(this.nVars, this.reason.length * 2 + 16)).fill(-1);
      b.set(this.reason);
      this.reason = b;
    }
    if (this.heapPos.length < this.nVars) {
      const b = new Int32Array(Math.max(this.nVars, this.heapPos.length * 2 + 16)).fill(-1);
      b.set(this.heapPos);
      this.heapPos = b;
    }
    while (this.watches.length < 2 * this.nVars) this.watches.push([]);
    this.heapPush(v);
    return v;
  }

  static lit(v: number, neg: boolean): number { return (v << 1) | (neg ? 1 : 0); }

  heapPush(v: number): void {
    if (this.inHeap[v]) return;
    this.inHeap[v] = 1;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapUp(this.heap.length - 1);
  }
  heapUp(i: number): void {
    const v = this.heap[i]!;
    const act = this.activity;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (act[this.heap[parent]!]! >= act[v]!) break;
      this.heap[i] = this.heap[parent]!;
      this.heapPos[this.heap[i]!] = i;
      i = parent;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapDown(i: number): void {
    const v = this.heap[i]!;
    const act = this.activity;
    const n = this.heap.length;
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let best = i;
      if (l < n && act[this.heap[l]!]! > act[this.heap[best]!]!) best = l;
      if (r < n && act[this.heap[r]!]! > act[this.heap[best]!]!) best = r;
      if (best === i) break;
      this.heap[i] = this.heap[best]!;
      this.heapPos[this.heap[i]!] = i;
      i = best;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapRemove(v: number): void {
    if (!this.inHeap[v]) return;
    const i = this.heapPos[v]!;
    const last = this.heap.pop()!;
    this.inHeap[v] = 0;
    this.heapPos[v] = -1;
    if (i < this.heap.length) {
      this.heap[i] = last;
      this.heapPos[last] = i;
      this.heapUp(i);
      this.heapDown(this.heapPos[last]!);
    }
  }

  decisionLevel(): number { return this.trailLim.length; }

  enqueue(l: number, reasonClause: number): boolean {
    const v = l >> 1;
    const a = this.assigns[v]!;
    if (a !== 0) {
      const litTrue = (l & 1) === 0 ? a === 1 : a === -1;
      return litTrue;
    }
    this.assigns[v] = (l & 1) === 0 ? 1 : -1;
    this.polarity[v] = this.assigns[v]!;
    this.level[v] = this.decisionLevel();
    this.reason[v] = reasonClause;
    this.trail.push(l);
    return true;
  }

  newDecisionLevel(): void { this.trailLim.push(this.trail.length); }

  cancelUntil(lvl: number): void {
    if (this.decisionLevel() <= lvl) return;
    const target = this.trailLim[lvl]!;
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i]! >> 1;
      this.assigns[v] = 0;
      this.reason[v] = -1;
      this.heapPush(v);
    }
    this.trail.length = target;
    this.trailLim.length = lvl;
    if (this.qhead > target) this.qhead = target;
  }

  attachClause(id: number): void {
    const c = this.clauses[id]!;
    if (c.length === 1) return;
    this.watches[c[0]!]!.push(id);
    this.watches[c[1]!]!.push(id);
  }

  addClause(lits: number[]): boolean {
    if (!this.ok) return false;
    if (lits.length === 1) {
      if (!this.enqueue(lits[0]!, -1)) this.ok = false;
      return this.ok;
    }
    const id = this.clauses.length;
    this.clauses.push(Int32Array.from(lits));
    this.attachClause(id);
    return true;
  }

  propagate(): number {
    const assigns = this.assigns;
    const watches = this.watches;
    const clauses = this.clauses;
    let confl = -1;
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++]!;
      const falseLit = p ^ 1;
      const ws = watches[falseLit]!;
      let i = 0, j = 0;
      while (i < ws.length) {
        const id = ws[i++]!;
        const c = clauses[id];
        if (c === null) continue; // tombstone: drop from watch list
        if (c[0] === falseLit) { c[0] = c[1]!; c[1] = falseLit; }
        const a0 = assigns[c[0]! >> 1]!;
        if (a0 !== 0 && ((c[0]! & 1) === 0 ? a0 === 1 : a0 === -1)) { ws[j++] = id; continue; }
        let found = false;
        for (let k = 2; k < c.length; k++) {
          const lk = c[k]!;
          const ak = assigns[lk >> 1]!;
          if (ak === 0 || ((lk & 1) === 0 ? ak === 1 : ak === -1)) {
            c[k] = c[1]!;
            c[1] = lk;
            watches[lk]!.push(id);
            found = true;
            break;
          }
        }
        if (found) continue;
        ws[j++] = id;
        if (a0 !== 0) {
          // c[0] is false -> conflict
          confl = id;
          while (i < ws.length) ws[j++] = ws[i++]!;
          ws.length = j;
          return confl;
        }
        if (!this.enqueue(c[0]!, id)) {
          confl = id;
          while (i < ws.length) ws[j++] = ws[i++]!;
          ws.length = j;
          return confl;
        }
      }
      ws.length = j;
    }
    return -1;
  }

  bumpVar(v: number): void {
    this.activity[v] = this.activity[v]! + this.varInc;
    if (this.activity[v]! > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] = this.activity[i]! * 1e-100;
      this.varInc *= 1e-100;
    }
    if (this.inHeap[v]) this.heapUp(this.heapPos[v]!);
  }

  analyze(conflId: number): { clause: Int32Array; btLevel: number } {
    const learnt: number[] = [0];
    let idx = this.trail.length - 1;
    let pathC = 0;
    let cId = conflId;
    let bt = 0;
    const dl = this.decisionLevel();
    do {
      const c = this.clauses[cId]!;
      for (let j = cId === conflId ? 0 : 1; j < c.length; j++) {
        const l = c[j]!;
        const v = l >> 1;
        if (!this.seen[v] && this.level[v]! > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          if (this.level[v]! >= dl) pathC++;
          else {
            learnt.push(l);
            if (this.level[v]! > bt) bt = this.level[v]!;
          }
        }
      }
      while (!this.seen[this.trail[idx]! >> 1]) idx--;
      const p = this.trail[idx--]!;
      this.seen[p >> 1] = 0;
      pathC--;
      if (pathC > 0) cId = this.reason[p >> 1]!;
      else learnt[0] = p ^ 1;
    } while (pathC > 0);
    for (let i = 1; i < learnt.length; i++) this.seen[learnt[i]! >> 1] = 0;
    return { clause: Int32Array.from(learnt), btLevel: bt };
  }

  pickBranchLit(): number {
    while (this.heap.length > 0) {
      const v = this.heap[0]!;
      this.heapRemove(v);
      if (this.assigns[v] === 0) return SatSolver.lit(v, this.polarity[v] === -1);
    }
    return -1;
  }

  luby(x: number): number {
    let k = 1;
    while ((1 << k) - 1 < x) k++;
    if (x === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(x - (1 << (k - 1)) + 1);
  }

  reduceDB(): void {
    // only called at decision level 0
    const reasonIds = new Set<number>();
    for (const l of this.trail) {
      const r = this.reason[l >> 1]!;
      if (r >= 0 && this.learntFlag[r]) reasonIds.add(r);
    }
    const target = Math.floor(this.learntIds.length / 2);
    const keep: number[] = [];
    let removed = 0;
    for (const id of this.learntIds) {
      const c = this.clauses[id]!;
      if (removed < target && c.length > 2 && !reasonIds.has(id)) {
        this.clauses[id] = null; // tombstone; watch entries dropped lazily
        removed++;
      } else keep.push(id);
    }
    this.learntIds = keep;
  }

  search(conflictBudget: number): number {
    // returns 1 SAT, 0 UNSAT, -1 budget exhausted
    if (!this.ok) return 0;
    if (this.propagate() !== -1) { this.ok = false; return 0; }
    let restarts = 0;
    let conflictsInRun = 0;
    let learntLimit = 3000;
    for (;;) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        conflictsInRun++;
        if (this.conflicts > conflictBudget) return -1;
        if (this.decisionLevel() === 0) { this.ok = false; return 0; }
        const { clause, btLevel } = this.analyze(confl);
        this.cancelUntil(btLevel);
        if (clause.length === 1) {
          if (!this.enqueue(clause[0]!, -1)) { this.ok = false; return 0; }
        } else {
          const id = this.clauses.length;
          this.clauses.push(clause);
          if (this.learntFlag.length <= id) {
            const b = new Uint8Array(Math.max(id + 1, this.learntFlag.length * 2 + 16));
            b.set(this.learntFlag);
            this.learntFlag = b;
          }
          this.learntFlag[id] = 1;
          this.learntIds.push(id);
          this.attachClause(id);
          this.enqueue(clause[0]!, id);
        }
        this.varInc *= 1 / 0.95;
        if (conflictsInRun >= 100 * this.luby(restarts + 1)) {
          restarts++;
          conflictsInRun = 0;
          this.cancelUntil(0);
          if (this.propagate() !== -1) { this.ok = false; return 0; }
          if (this.learntIds.length > learntLimit) {
            this.reduceDB();
            learntLimit = Math.floor(learntLimit * 1.15) + 500;
          }
        }
      } else {
        if (this.trail.length === this.nVars) return 1;
        const lit = this.pickBranchLit();
        if (lit < 0) return 1;
        this.newDecisionLevel();
        this.enqueue(lit, -1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// SAT phase for instances the exact search cannot finish. Each line is
// encoded with one Boolean variable per feasible block start: exactly-one
// start per block, separation clauses between consecutive blocks, and
// coverage channeling between start variables and cell variables. The
// encoding is solved by the CDCL solver above (watched literals, VSIDS,
// 1-UIP learning). Budgets are counted in conflicts, never in time, so
// runs are byte-identical.
// ---------------------------------------------------------------------------

const SL = SatSolver.lit;

function encodeLine(s: SatSolver, cells: number[], blocks: number[]): void {
  const n = cells.length;
  const k = blocks.length;
  if (k === 0) {
    for (const c of cells) s.addClause([SL(c, true)]);
    return;
  }
  const pref: number[] = [0];
  for (let j = 0; j < k; j++) pref.push(pref[j]! + blocks[j]! + 1);
  const slack = n - (pref[k]! - 1);
  const starts: number[][] = [];
  for (let j = 0; j < k; j++) {
    const e = pref[j]!;
    const sj: number[] = [];
    for (let i = e; i <= e + slack; i++) sj.push(s.newVar());
    starts.push(sj);
    s.addClause(sj.map((v) => SL(v, false)));
    for (let a = 0; a < sj.length; a++)
      for (let b = a + 1; b < sj.length; b++)
        s.addClause([SL(sj[a]!, true), SL(sj[b]!, true)]);
  }
  for (let j = 0; j < k - 1; j++) {
    const e = pref[j]!;
    for (let a = 0; a < starts[j]!.length; a++) {
      const i = e + a;
      for (let b = 0; b < starts[j + 1]!.length; b++) {
        const i2 = pref[j + 1]! + b;
        if (i2 < i + blocks[j]! + 1)
          s.addClause([SL(starts[j]![a]!, true), SL(starts[j + 1]![b]!, true)]);
      }
    }
  }
  for (let i = 0; i < n; i++) {
    const covering: number[] = [];
    for (let j = 0; j < k; j++) {
      const e = pref[j]!;
      for (let a = 0; a < starts[j]!.length; a++) {
        const st = e + a;
        if (st <= i && i < st + blocks[j]!) covering.push(starts[j]![a]!);
      }
    }
    if (covering.length === 0) {
      s.addClause([SL(cells[i]!, true)]);
    } else {
      s.addClause([SL(cells[i]!, true), ...covering.map((v) => SL(v, false))]);
      for (const v of covering) s.addClause([SL(v, true), SL(cells[i]!, false)]);
    }
  }
}

function solveWithSat(p: Puzzle, conflictBudget: number): Int8Array | null {
  const { w, h } = p;
  const s = new SatSolver();
  const cellVar: number[] = [];
  for (let i = 0; i < w * h; i++) cellVar.push(s.newVar());
  for (let r = 0; r < h; r++) encodeLine(s, cellVar.slice(r * w, (r + 1) * w), p.rows[r]!);
  for (let c = 0; c < w; c++) {
    const col: number[] = [];
    for (let r = 0; r < h; r++) col.push(cellVar[r * w + c]!);
    encodeLine(s, col, p.cols[c]!);
  }
  if (s.search(conflictBudget) !== 1) return null;
  const grid = new Int8Array(w * h);
  for (let i = 0; i < w * h; i++) grid[i] = s.assigns[cellVar[i]!] === 1 ? FILLED : EMPTY;
  return grid;
}

// A complete grid solves the puzzle when every row's and column's run
// lengths equal its clue.
function gridSolves(p: Puzzle, g: Int8Array): boolean {
  const { w, h } = p;
  const runs: number[] = [];
  for (let r = 0; r < h; r++) {
    runs.length = 0;
    let run = 0;
    for (let c = 0; c < w; c++) {
      if (g[r * w + c] === FILLED) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    const clue = p.rows[r]!;
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < clue.length; i++) if (runs[i] !== clue[i]) return false;
  }
  for (let c = 0; c < w; c++) {
    runs.length = 0;
    let run = 0;
    for (let r = 0; r < h; r++) {
      if (g[r * w + c] === FILLED) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    const clue = p.cols[c]!;
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < clue.length; i++) if (runs[i] !== clue[i]) return false;
  }
  return true;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
  const area = p.w * p.h;
  nodeBudget = area <= 1000 ? 20000 : area <= 2500 ? 1500 : 100;
  const rowDirty = new Uint8Array(p.h).fill(1);
  const colDirty = new Uint8Array(p.w).fill(1);
  const cache: CountCache = {
    rows: new Array(p.h).fill(null),
    cols: new Array(p.w).fill(null),
  };
  let solved = search(p, grid, rowDirty, colDirty, cache);
  if (solved === null && area > 1000) {
    const conflictBudget = area <= 2500 ? 200000 : 8000;
    const sat = solveWithSat(p, conflictBudget);
    if (sat !== null && gridSolves(p, sat)) solved = sat;
  }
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
