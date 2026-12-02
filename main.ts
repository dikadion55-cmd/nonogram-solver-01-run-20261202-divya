// Divya's nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Single file, Node 22, builtins only. Written from scratch.
//
// Method:
//  1. Exact line solving. For each row/column a forward/backward feasibility
//     DP over the clue blocks (gap states + in-block states) finds every cell
//     that is forced filled or forced empty in ALL placements consistent with
//     the cells known so far. Forced cells propagate through a dirty-line
//     worklist until a fixpoint.
//  2. Probing. Every unknown cell is tried both ways with propagation: a
//     side that contradicts forces the other value, and cells both trial
//     grids agree on are adopted. Passes repeat until nothing moves.
//  3. Depth-first search. When probing stalls, branch on the most
//     constrained unknown cell (smallest row-unknown + column-unknown sum,
//     ties broken by row then column, so the order is deterministic), trying
//     filled first, then empty. Each branch re-propagates from the changed
//     cell's row and column only.
//  3. Deterministic work budgets only (no randomness, no wall-clock
//     decisions): a per-puzzle DFS node cap and a whole-set line-solve cap.
//     A puzzle that exhausts its budget still writes a valid-format grid
//     (best partial result, unknowns as '.'), so the run always completes.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt — "W H", then H row-clue lines,
//         then W column-clue lines ("0" or blank = no blocks).
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt — H lines of W '#' / '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- budgets (work counted, never time) ------------------------------------
const MAX_NODES_SMALL = 4000; // DFS nodes per puzzle, area <= 2500 cells
const MAX_NODES_LARGE = 1200; // DFS nodes per puzzle, area > 2500 cells
const MAX_LINE_SOLVES = 400000; // line-solve calls across the whole set
const MAX_PROBE_SMALL = 20000; // probe trials per puzzle, area <= 2500 cells
const MAX_PROBE_LARGE = 6000; // probe trials per puzzle, area > 2500 cells
const MAX_PROBE_TOTAL = 50000; // probe trials across the whole set
const MAX_PROBE_PASSES = 8; // passes over the unknown cells per puzzle

let probeTrials = 0;

let lineSolves = 0;
const DEBUG = process.env.DIVYA_DEBUG === '1';
function debugLog(msg: string): void {
  if (DEBUG) console.error(msg);
}

// --- puzzle parsing ----------------------------------------------------------
type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.replace(/\r$/, ''));
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// --- exact line solver -------------------------------------------------------
// Cells: -1 unknown, 0 empty, 1 filled.
// States: G_j (j = 0..k) = gap after j blocks placed; I_{j,s} = inside block j
// having placed s of its cells. solveLine returns null on contradiction,
// otherwise the list of forced [index, value] assignments (possibly empty).
function solveLine(cells: Int8Array, clue: number[]): [number, number][] | null {
  lineSolves++;
  const n = cells.length;
  const k = clue.length;
  // State indexing: G_j -> j; I_{j,s} -> (k + 1) + prefixBlocks[j] + (s - 1).
  const prefixBlocks: number[] = [0];
  for (let j = 0; j < k; j++) prefixBlocks.push(prefixBlocks[j]! + clue[j]!);
  const totalBlocks = prefixBlocks[k]!;
  const S = k + 1 + totalBlocks;
  const inBlock = (j: number, s: number): number => k + 1 + prefixBlocks[j]! + (s - 1);

  // Forward reachable states after i cells.
  const F: boolean[][] = [];
  F.push(new Array<boolean>(S).fill(false));
  F[0]![0] = true; // G_0
  for (let i = 0; i < n; i++) {
    const cur = F[i]!;
    const nxt = new Array<boolean>(S).fill(false);
    const known = cells[i]!;
    for (let a = 0; a < S; a++) {
      if (!cur[a]) continue;
      // Empty transition.
      if (known !== 1) {
        if (a <= k) {
          // G_j stays G_j on empty.
          nxt[a] = true;
        } else {
          // I_{j,s}: only the completed block (s == clue[j]) may close on empty.
          const j = blockOf(a, clue, prefixBlocks, k);
          const s = a - (k + 1 + prefixBlocks[j]!) + 1;
          if (s === clue[j]) nxt[j + 1] = true; // -> G_{j+1}
        }
      }
      // Filled transition.
      if (known !== 0) {
        if (a <= k) {
          // G_j starts block j.
          if (a < k) nxt[inBlock(a, 1)] = true;
        } else {
          const j = blockOf(a, clue, prefixBlocks, k);
          const s = a - (k + 1 + prefixBlocks[j]!) + 1;
          if (s < clue[j]!) nxt[inBlock(j, s + 1)] = true;
        }
      }
    }
    F.push(nxt);
  }
  // Backward: states from which the suffix can still complete.
  const B: boolean[][] = [];
  const end = new Array<boolean>(S).fill(false);
  end[k] = true; // G_k
  if (k > 0) end[inBlock(k - 1, clue[k - 1]!)] = true; // last block ends at n
  B[n] = end;
  for (let i = n - 1; i >= 0; i--) {
    const nxtB = B[i + 1]!;
    const curB = new Array<boolean>(S).fill(false);
    const known = cells[i]!;
    for (let a = 0; a < S; a++) {
      // Empty transition a -> a'.
      if (known !== 1) {
        let dest = -1;
        if (a <= k) dest = a; // G_j -> G_j
        else {
          const j = blockOf(a, clue, prefixBlocks, k);
          const s = a - (k + 1 + prefixBlocks[j]!) + 1;
          if (s === clue[j]) dest = j + 1; // -> G_{j+1}
        }
        if (dest >= 0 && nxtB[dest]) curB[a] = true;
      }
      // Filled transition a -> a'.
      if (!curB[a] && known !== 0) {
        let dest = -1;
        if (a <= k) {
          if (a < k) dest = inBlock(a, 1);
        } else {
          const j = blockOf(a, clue, prefixBlocks, k);
          const s = a - (k + 1 + prefixBlocks[j]!) + 1;
          if (s < clue[j]!) dest = inBlock(j, s + 1);
        }
        if (dest >= 0 && nxtB[dest]) curB[a] = true;
      }
    }
    B[i] = curB;
  }
  // Feasible iff some end state is forward-reachable.
  let feasible = false;
  for (let a = 0; a < S; a++) if (F[n]![a] && B[n]![a]) feasible = true;
  if (!feasible) return null;

  // Per cell, which values occur in some feasible completion.
  const forced: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    if (cells[i] !== -1) continue;
    let canEmpty = false;
    let canFill = false;
    const fwd = F[i]!;
    const bwd = B[i + 1]!;
    for (let a = 0; a < S; a++) {
      if (!fwd[a]) continue;
      // Empty dest.
      let dest = -1;
      if (a <= k) dest = a;
      else {
        const j = blockOf(a, clue, prefixBlocks, k);
        const s = a - (k + 1 + prefixBlocks[j]!) + 1;
        if (s === clue[j]) dest = j + 1;
      }
      if (dest >= 0 && bwd[dest]) canEmpty = true;
      // Filled dest.
      dest = -1;
      if (a <= k) {
        if (a < k) dest = inBlock(a, 1);
      } else {
        const j = blockOf(a, clue, prefixBlocks, k);
        const s = a - (k + 1 + prefixBlocks[j]!) + 1;
        if (s < clue[j]!) dest = inBlock(j, s + 1);
      }
      if (dest >= 0 && bwd[dest]) canFill = true;
      if (canEmpty && canFill) break;
    }
    if (canFill && !canEmpty) forced.push([i, 1]);
    else if (canEmpty && !canFill) forced.push([i, 0]);
    else if (!canEmpty && !canFill) return null; // should not happen
  }
  return forced;
}

// Which block index a state >= k+1 belongs to (binary search over prefixes).
function blockOf(state: number, clue: number[], prefixBlocks: number[], k: number): number {
  const off = state - (k + 1);
  let lo = 0;
  let hi = k - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (prefixBlocks[mid]! <= off) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// --- propagation -------------------------------------------------------------
// Grid is height rows of width cells, row-major Int8Array. Line id: rows
// 0..H-1, columns H..H+W-1. propagate applies forced cells until fixpoint or
// contradiction; dirty lists line ids to (re)check. Returns false on
// contradiction, true otherwise. Mutates grid in place.
function propagate(p: Puzzle, grid: Int8Array, dirty: number[]): boolean {
  const { width: W, height: H } = p;
  const queue = [...dirty];
  const inQueue = new Array<boolean>(H + W).fill(false);
  for (const d of queue) inQueue[d] = true;
  const lineCells = new Int8Array(Math.max(W, H));
  while (queue.length > 0) {
    if (lineSolves >= MAX_LINE_SOLVES) return true; // budget spent: stop deducing
    const id = queue.shift()!;
    inQueue[id] = false;
    const isRow = id < H;
    const len = isRow ? W : H;
    const clue = isRow ? p.rows[id]! : p.cols[id - H]!;
    for (let i = 0; i < len; i++) {
      lineCells[i] = isRow ? grid[id * W + i]! : grid[i * W + (id - H)]!;
    }
    const forced = solveLine(lineCells.subarray(0, len), clue);
    if (forced === null) return false;
    for (const [i, v] of forced) {
      const y = isRow ? id : i;
      const x = isRow ? i : id - H;
      if (grid[y * W + x] === -1) {
        grid[y * W + x] = v;
        const rowId = y;
        const colId = H + x;
        if (!inQueue[rowId]) {
          queue.push(rowId);
          inQueue[rowId] = true;
        }
        if (!inQueue[colId]) {
          queue.push(colId);
          inQueue[colId] = true;
        }
      }
    }
  }
  return true;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

// Most-constrained unknown cell: minimise row-unknown + col-unknown.
function pickCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  const rowUnknown = new Array<number>(H).fill(0);
  const colUnknown = new Array<number>(W).fill(0);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === -1) {
        rowUnknown[y]++;
        colUnknown[x]++;
      }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === -1) {
        const s = rowUnknown[y]! + colUnknown[x]!;
        if (s < bestScore) {
          bestScore = s;
          best = y * W + x;
        }
      }
    }
  }
  return best;
}

// --- probing ---------------------------------------------------------------
// Try every unknown cell both ways with propagation. A side that contradicts
// forces the other value; cells both trial grids agree on are adopted.
// Repeats until a full pass makes no progress or a trial budget is spent.
// Returns false if the grid itself is contradictory. Deterministic: fixed
// row-major cell order, work-counted trial budgets only.
function probe(p: Puzzle, grid: Int8Array, trialsLeft: { n: number }): boolean {
  const { width: W, height: H } = p;
  const N = W * H;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    if (trialsLeft.n <= 0 || probeTrials >= MAX_PROBE_TOTAL) return true;
    if (lineSolves >= MAX_LINE_SOLVES) return true;
    let progress = false;
    for (let cell = 0; cell < N; cell++) {
      if (grid[cell] !== -1) continue;
      if (trialsLeft.n <= 0 || probeTrials >= MAX_PROBE_TOTAL) return true;
      if (lineSolves >= MAX_LINE_SOLVES) return true;
      const y = Math.floor(cell / W);
      const x = cell % W;
      const lines = [y, H + x];
      // Trial filled.
      probeTrials++;
      trialsLeft.n--;
      const t1 = Int8Array.from(grid);
      t1[cell] = 1;
      const ok1 = propagate(p, t1, lines);
      if (!ok1) {
        grid[cell] = 0;
        if (!propagate(p, grid, lines)) return false;
        progress = true;
        continue;
      }
      // Trial empty.
      probeTrials++;
      trialsLeft.n--;
      const t0 = Int8Array.from(grid);
      t0[cell] = 0;
      const ok0 = propagate(p, t0, lines);
      if (!ok0) {
        grid[cell] = 1;
        if (!propagate(p, grid, lines)) return false;
        progress = true;
        continue;
      }
      // Adopt cells both trials agree on.
      const changedRows = new Set<number>();
      const changedCols = new Set<number>();
      for (let i = 0; i < N; i++) {
        if (grid[i] === -1 && t1[i] !== -1 && t1[i] === t0[i]) {
          grid[i] = t1[i];
          changedRows.add(Math.floor(i / W));
          changedCols.add(H + (i % W));
          progress = true;
        }
      }
      if (changedRows.size > 0) {
        if (!propagate(p, grid, [...changedRows, ...changedCols])) return false;
      }
      if (isSolved(grid)) return true;
    }
    if (!progress) break;
    if (isSolved(grid)) return true;
  }
  return true;
}

// --- DFS ----------------------------------------------------------------------
function search(p: Puzzle, grid: Int8Array, nodesLeft: { n: number }): boolean {
  if (nodesLeft.n <= 0 || lineSolves >= MAX_LINE_SOLVES) return false;
  nodesLeft.n--;
  if (isSolved(grid)) return true;
  const cell = pickCell(p, grid);
  if (cell < 0) return true;
  const { width: W, height: H } = p;
  const y = Math.floor(cell / W);
  const x = cell % W;
  for (const v of [1, 0]) {
    const next = Int8Array.from(grid);
    next[cell] = v;
    if (!propagate(p, next, [y, H + x])) continue;
    if (search(p, next, nodesLeft)) {
      grid.set(next);
      return true;
    }
    if (nodesLeft.n <= 0 || lineSolves >= MAX_LINE_SOLVES) return false;
  }
  return false;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const { width: W, height: H } = p;
  const grid = new Int8Array(W * H).fill(-1);
  const allLines: number[] = [];
  for (let i = 0; i < H + W; i++) allLines.push(i);
  const t0 = Date.now();
  const ls0 = lineSolves;
  if (!propagate(p, grid, allLines)) {
    debugLog(`propagate: contradiction on input`);
    return grid; // inconsistent input: best effort
  }
  const unknownAfterProp = grid.filter((v) => v === -1).length;
  debugLog(`after propagate: unknown=${unknownAfterProp} lineSolves=${lineSolves - ls0}`);
  if (isSolved(grid)) {
    debugLog(`solved by propagation in ${Date.now() - t0}ms`);
    return grid;
  }
  const probeLeft = { n: W * H > 2500 ? MAX_PROBE_LARGE : MAX_PROBE_SMALL };
  const probeBudget = probeLeft.n;
  if (!probe(p, grid, probeLeft)) {
    debugLog(`probe: contradiction on input`);
    return grid;
  }
  debugLog(
    `after probe: solved=${isSolved(grid)} unknown=${grid.filter((v) => v === -1).length} ` +
      `trialsUsed=${probeBudget - probeLeft.n} lineSolves=${lineSolves - ls0} ms=${Date.now() - t0}`,
  );
  if (isSolved(grid)) return grid;
  const nodesLeft = { n: W * H > 2500 ? MAX_NODES_LARGE : MAX_NODES_SMALL };
  const nodesBudget = nodesLeft.n;
  search(p, grid, nodesLeft);
  debugLog(
    `after search: solved=${isSolved(grid)} unknown=${grid.filter((v) => v === -1).length} ` +
      `nodesUsed=${nodesBudget - nodesLeft.n} lineSolves=${lineSolves - ls0} ms=${Date.now() - t0}`,
  );
  return grid;
}

// --- driver -------------------------------------------------------------------
function gridText(p: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = p;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === 1 ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  debugLog(`== ${id} ==`);
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
