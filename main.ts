// Divya's nonogram solver, round 2 (fresh rewrite).
// Node 22, builtins only, single file, deterministic: every budget is a
// work count, never a wall-clock read and never randomness.
//
// Method:
//  1. Line analysis by forward/backward DP over the clue blocks. One pass
//     yields feasibility, the number of consistent placements (capped),
//     and every forced cell. All DP tables live in shared scratch buffers
//     so a line solve allocates nothing.
//  2. Propagation: a worklist of dirty lines, re-solving a line only when
//     one of its cells changed, until a fixpoint or a contradiction.
//  3. Probing: every unknown cell is tried both ways under propagation; a
//     side that contradicts forces the other value, and cells both trial
//     grids agree on are adopted. Capped by trial counts.
//  4. DFS: branch on the most constrained line (fewest consistent
//     placements > 1). When that line admits at most 64 placements, try
//     whole placements, best-fitting first; otherwise branch on the most
//     constrained single cell, filled first. Each branch re-propagates
//     from the changed lines only.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt — "W H", then H row-clue lines,
//         then W column-clue lines ("0" or blank = no blocks).
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt — H lines of W '#' / '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- budgets: work counts only, shared across the whole set -----------------
const COUNT_CAP = 1000000;
const MAX_PROPAGATE_CALLS = 60000; // propagate() invocations, whole set
const MAX_PROBE_TRIALS = 30000; // probe trials per puzzle
const MAX_PROBE_TOTAL = 120000; // probe trials across the whole set
const MAX_PROBE_PASSES = 8;
const MAX_NODES_SMALL = 3000; // DFS nodes per puzzle, area <= 2500
const MAX_NODES_LARGE = 1500; // DFS nodes per puzzle, area > 2500
const MAX_PLACEMENT_BRANCH = 64;

let propagateCalls = 0;
let probeTrials = 0;
const DEBUG = process.env.DIVYA_DEBUG === '1';
function debugLog(msg: string): void {
  if (DEBUG) console.error(msg);
}

// --- line DP scratch (reused; sized for lines up to 128 cells / 64 blocks) --
let SCR_N = 128;
let SCR_K = 64;
let SCR_W = SCR_K + 1;
let pref = new Uint8Array((SCR_N + 1) * SCR_W);
let prefCnt = new Int32Array((SCR_N + 1) * SCR_W);
let suff = new Uint8Array((SCR_N + 1) * SCR_W);
let suffCnt = new Int32Array((SCR_N + 1) * SCR_W);
let canFillScr = new Uint8Array(SCR_N);
let canEmptyScr = new Uint8Array(SCR_N);
let forcedVal = new Int8Array(SCR_N);
let forcedIdx = new Int32Array(SCR_N);
let noFillPref = new Int32Array(SCR_N + 1); // prefix count of known-empty cells
let noEmptyPref = new Int32Array(SCR_N + 1); // prefix count of known-filled cells

function ensureScratch(n: number, k: number): void {
  if (n <= SCR_N && k <= SCR_K) return;
  SCR_N = Math.max(SCR_N, n);
  SCR_K = Math.max(SCR_K, k);
  SCR_W = SCR_K + 1;
  pref = new Uint8Array((SCR_N + 1) * SCR_W);
  prefCnt = new Int32Array((SCR_N + 1) * SCR_W);
  suff = new Uint8Array((SCR_N + 1) * SCR_W);
  suffCnt = new Int32Array((SCR_N + 1) * SCR_W);
  canFillScr = new Uint8Array(SCR_N);
  canEmptyScr = new Uint8Array(SCR_N);
  forcedVal = new Int8Array(SCR_N);
  forcedIdx = new Int32Array(SCR_N);
  noFillPref = new Int32Array(SCR_N + 1);
  noEmptyPref = new Int32Array(SCR_N + 1);
}

type LineOut = {
  ok: boolean;
  placements: number; // consistent placements, capped at COUNT_CAP + 1
  forcedCount: number; // forcedIdx[0..forcedCount) / forcedVal[...] valid
};

// Analyse one line. cells: Int8Array of -1 unknown / 0 empty / 1 filled.
// Result lives in the shared scratch (forcedIdx/forcedVal) until the next
// analyseLine call, so the caller must consume it first.
function analyseLine(cells: Int8Array, clue: number[]): LineOut {
  const n = cells.length;
  const k = clue.length;
  ensureScratch(n, k);
  const W = SCR_W;
  const cap = COUNT_CAP + 1;

  noFillPref[0] = 0;
  noEmptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    noFillPref[i + 1] = noFillPref[i] + (cells[i] === 0 ? 1 : 0);
    noEmptyPref[i + 1] = noEmptyPref[i] + (cells[i] === 1 ? 1 : 0);
  }
  const fillOk = (s: number, e: number): boolean => noFillPref[e] - noFillPref[s] === 0;
  const emptyOk = (s: number, e: number): boolean => noEmptyPref[e] - noEmptyPref[s] === 0;

  // Forward counts: prefCnt[i * W + j] = placements of first j blocks in
  // the first i cells, capped at cap.
  prefCnt[0] = 1;
  pref[0] = 1;
  for (let j = 1; j <= k; j++) {
    prefCnt[j] = 0;
    pref[j] = 0;
  }
  for (let i = 1; i <= n; i++) {
    const known = cells[i - 1]!;
    // j = 0: all empty so far.
    const p0 = known !== 1 && pref[(i - 1) * W] === 1 ? 1 : 0;
    prefCnt[i * W] = p0;
    pref[i * W] = p0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (known !== 1) v = prefCnt[(i - 1) * W + j]; // cell i-1 empty
      const len = clue[j - 1]!;
      const s = i - len;
      if (s >= 0 && fillOk(s, i) && (s === 0 || cells[s - 1] !== 1)) {
        const base = s === 0 ? prefCnt[j - 1] : prefCnt[(s - 1) * W + (j - 1)];
        v += base;
        if (v > cap) v = cap;
      }
      prefCnt[i * W + j] = v;
      pref[i * W + j] = v > 0 ? 1 : 0;
    }
  }
  const placements = prefCnt[n * W + k];
  if (placements === 0) return { ok: false, placements: 0, forcedCount: 0 };

  // Backward counts: suffCnt[i * W + j] = placements of blocks j..k-1 in
  // cells [i, n), capped at cap.
  suffCnt[n * W + k] = 1;
  suff[n * W + k] = 1;
  for (let j = 0; j < k; j++) {
    suffCnt[n * W + j] = 0;
    suff[n * W + j] = 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    const known = cells[i]!;
    // j = k: trailing empties.
    const s0 = known !== 1 && suff[(i + 1) * W + k] === 1 ? 1 : 0;
    suffCnt[i * W + k] = s0;
    suff[i * W + k] = s0;
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (known !== 1) v = suffCnt[(i + 1) * W + j]; // cell i empty
      const len = clue[j]!;
      const e = i + len;
      if (e <= n && fillOk(i, e) && (e === n || cells[e] !== 1)) {
        const after = e === n ? n : e + 1;
        v += suffCnt[after * W + (j + 1)];
        if (v > cap) v = cap;
      }
      suffCnt[i * W + j] = v;
      suff[i * W + j] = v > 0 ? 1 : 0;
    }
  }

  // Forced cells.
  let fc = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== -1) continue;
    canFillScr[p] = 0;
    canEmptyScr[p] = 0;
    // Empty: j blocks before p, the rest after p.
    for (let j = 0; j <= k; j++) {
      if (prefCnt[p * W + j] > 0 && suffCnt[(p + 1) * W + j] > 0) {
        canEmptyScr[p] = 1;
        break;
      }
    }
    // Filled: some block j starts at s, covers p.
    outer: for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const sMin = Math.max(0, p - len + 1);
      const sMax = Math.min(p, n - len);
      for (let s = sMin; s <= sMax; s++) {
        if (!fillOk(s, s + len)) continue;
        if (s > 0 && cells[s - 1] === 1) continue;
        const before = s === 0 ? (j === 0 ? 1 : 0) : prefCnt[(s - 1) * W + j];
        if (before === 0) continue;
        const e = s + len;
        const after = e === n ? n : e + 1;
        if (e < n && cells[e] === 1) continue;
        if (suffCnt[after * W + (j + 1)] === 0) continue;
        canFillScr[p] = 1;
        break outer;
      }
    }
    if (canFillScr[p] === 1 && canEmptyScr[p] === 0) {
      forcedIdx[fc] = p;
      forcedVal[fc] = 1;
      fc++;
    } else if (canFillScr[p] === 0 && canEmptyScr[p] === 1) {
      forcedIdx[fc] = p;
      forcedVal[fc] = 0;
      fc++;
    } else if (canFillScr[p] === 0 && canEmptyScr[p] === 0) {
      return { ok: false, placements, forcedCount: 0 };
    }
  }
  return { ok: true, placements, forcedCount: fc };
}

// Enumerate every placement of a line consistent with its known cells,
// as Uint8Array rows (1 filled / 0 empty), capped at `cap` entries.
// Returns the placements and a flag saying whether the cap was hit.
function enumPlacements(
  cells: Int8Array,
  clue: number[],
  cap: number,
): { list: Uint8Array[]; capped: boolean } {
  const n = cells.length;
  const k = clue.length;
  const list: Uint8Array[] = [];
  let capped = false;
  const cur = new Uint8Array(n);
  const suffixMin: number[] = new Array<number>(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j]! + 1;
  const rec = (j: number, pos: number): void => {
    if (capped) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === 1) return;
      list.push(Uint8Array.from(cur));
      if (list.length >= cap) capped = true;
      return;
    }
    const len = clue[j]!;
    const maxStart = n - len - (suffixMin[j + 1] > 0 ? suffixMin[j + 1] - 1 : 0);
    for (let s = pos; s <= maxStart; s++) {
      // Gap [pos, s) must be empty-compatible.
      let ok = true;
      for (let i = pos; i < s; i++) if (cells[i] === 1) { ok = false; break; }
      if (!ok) break;
      // Block [s, s+len) must be filled-compatible.
      for (let i = s; i < s + len; i++) if (cells[i] === 0) { ok = false; break; }
      if (!ok) continue;
      // Separator after the block.
      const e = s + len;
      if (e < n && cells[e] === 1) continue;
      for (let i = s; i < e; i++) cur[i] = 1;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = 0;
      if (capped) return;
    }
  };
  rec(0, 0);
  return { list, capped };
}

// --- puzzle ---------------------------------------------------------------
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

type Grid = {
  cells: Int8Array;
  rowPlace: Int32Array; // placements per row, from the last solve of that line
  colPlace: Int32Array;
};

function newGrid(p: Puzzle): Grid {
  return {
    cells: new Int8Array(p.width * p.height).fill(-1),
    rowPlace: new Int32Array(p.height).fill(-1),
    colPlace: new Int32Array(p.width).fill(-1),
  };
}

function cloneGrid(g: Grid): Grid {
  return {
    cells: Int8Array.from(g.cells),
    rowPlace: Int32Array.from(g.rowPlace),
    colPlace: Int32Array.from(g.colPlace),
  };
}

// Propagate from the seeded lines. Returns false on contradiction, true
// otherwise (including when the global propagate budget is spent, in which
// case it stops deducing and leaves the grid as-is).
function propagate(
  p: Puzzle,
  g: Grid,
  seedRows: number[],
  seedCols: number[],
): boolean {
  if (propagateCalls >= MAX_PROPAGATE_CALLS) return true;
  propagateCalls++;
  const { width: W, height: H } = p;
  const queue: number[] = [];
  const inQueue = new Uint8Array(H + W);
  const push = (id: number): void => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  for (const r of seedRows) push(r);
  for (const c of seedCols) push(H + c);
  const lineCells = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    inQueue[id] = 0;
    const isRow = id < H;
    const len = isRow ? W : H;
    const clue = isRow ? p.rows[id]! : p.cols[id - H]!;
    for (let i = 0; i < len; i++) {
      lineCells[i] = isRow ? g.cells[id * W + i]! : g.cells[i * W + (id - H)]!;
    }
    const out = analyseLine(lineCells.subarray(0, len), clue);
    if (!out.ok) return false;
    if (isRow) g.rowPlace[id] = out.placements;
    else g.colPlace[id - H] = out.placements;
    for (let f = 0; f < out.forcedCount; f++) {
      const i = forcedIdx[f]!;
      const v = forcedVal[f]!;
      const y = isRow ? id : i;
      const x = isRow ? i : id - H;
      if (g.cells[y * W + x] === -1) {
        g.cells[y * W + x] = v;
        push(y);
        push(H + x);
      }
    }
    if (propagateCalls >= MAX_PROPAGATE_CALLS) return true;
  }
  return true;
}

function isSolved(g: Grid): boolean {
  for (let i = 0; i < g.cells.length; i++) if (g.cells[i] === -1) return false;
  return true;
}

function allLines(p: Puzzle): { rows: number[]; cols: number[] } {
  const rows: number[] = [];
  const cols: number[] = [];
  for (let i = 0; i < p.height; i++) rows.push(i);
  for (let i = 0; i < p.width; i++) cols.push(i);
  return { rows, cols };
}

// Most-constrained unknown cell: minimise row-unknown + col-unknown.
function pickCell(p: Puzzle, g: Grid): number {
  const { width: W, height: H } = p;
  const rowUnknown = new Int32Array(H);
  const colUnknown = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (g.cells[y * W + x] === -1) {
        rowUnknown[y]++;
        colUnknown[x]++;
      }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (g.cells[y * W + x] === -1) {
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

// Probing: try every unknown cell both ways under propagation. A side that
// contradicts forces the other value; cells both trial grids agree on are
// adopted. Deterministic row-major order, trial-count budgets only.
function probe(p: Puzzle, g: Grid, trialsLeft: { n: number }): boolean {
  const { width: W, height: H } = p;
  const N = W * H;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    if (trialsLeft.n <= 0 || probeTrials >= MAX_PROBE_TOTAL) return true;
    let progress = false;
    let resolvedThisPass = 0;
    const unknownBefore = g.cells.filter((v) => v === -1).length;
    const trialsBefore = probeTrials;
    // Probe the most constrained cells first: order unknown cells by the
    // smaller of their row/column placement counts, then row-major.
    const order: number[] = [];
    for (let cell = 0; cell < N; cell++) if (g.cells[cell] === -1) order.push(cell);
    order.sort((a, b) => {
      const ca = Math.min(g.rowPlace[Math.floor(a / W)]!, g.colPlace[a % W]!);
      const cb = Math.min(g.rowPlace[Math.floor(b / W)]!, g.colPlace[b % W]!);
      return ca - cb || a - b;
    });
    for (const cell of order) {
      if (g.cells[cell] !== -1) continue;
      // Unproductive pass: nothing resolved in the first 2000 trials.
      if (probeTrials - trialsBefore > 2000 && resolvedThisPass === 0) return true;
      if (trialsLeft.n <= 0 || probeTrials >= MAX_PROBE_TOTAL) return true;
      const y = Math.floor(cell / W);
      const x = cell % W;
      probeTrials++;
      trialsLeft.n--;
      const t1 = cloneGrid(g);
      t1.cells[cell] = 1;
      const ok1 = propagate(p, t1, [y], [x]);
      if (!ok1) {
        g.cells[cell] = 0;
        resolvedThisPass++;
        if (!propagate(p, g, [y], [x])) return false;
        progress = true;
        continue;
      }
      probeTrials++;
      trialsLeft.n--;
      const t0 = cloneGrid(g);
      t0.cells[cell] = 0;
      const ok0 = propagate(p, t0, [y], [x]);
      if (!ok0) {
        g.cells[cell] = 1;
        resolvedThisPass++;
        if (!propagate(p, g, [y], [x])) return false;
        progress = true;
        continue;
      }
      const changedRows = new Set<number>();
      const changedCols = new Set<number>();
      for (let i = 0; i < N; i++) {
        if (g.cells[i] === -1 && t1.cells[i] !== -1 && t1.cells[i] === t0.cells[i]) {
          g.cells[i] = t1.cells[i];
          resolvedThisPass++;
          changedRows.add(Math.floor(i / W));
          changedCols.add(i % W);
          progress = true;
        }
      }
      if (changedRows.size > 0) {
        if (!propagate(p, g, [...changedRows], [...changedCols])) return false;
      }
      if (isSolved(g)) return true;
    }
    debugLog(
      `probe pass ${pass}: resolved=${unknownBefore - g.cells.filter((v) => v === -1).length} ` +
        `trials=${probeTrials - trialsBefore} unknown=${g.cells.filter((v) => v === -1).length}`,
    );
    // A pass that resolves under 2% of the unknown cells will not cascade:
    // stop probing this puzzle and save the work for the others.
    if (resolvedThisPass * 50 < unknownBefore) return true;
    if (!progress) break;
    if (isSolved(g)) return true;
  }
  return true;
}

// DFS with line-placement branching.
function dfs(
  p: Puzzle,
  g: Grid,
  seedRows: number[],
  seedCols: number[],
  nodesLeft: { n: number },
): boolean {
  if (nodesLeft.n <= 0 || propagateCalls >= MAX_PROPAGATE_CALLS) return false;
  nodesLeft.n--;
  if (!propagate(p, g, seedRows, seedCols)) return false;
  if (isSolved(g)) return true;
  const { width: W, height: H } = p;

  // Most constrained line (fewest placements > 1), from cached counts.
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    const c = g.rowPlace[y]!;
    if (c > 1 && c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    const c = g.colPlace[x]!;
    if (c > 1 && c < bestCount) {
      bestCount = c;
      bestIsRow = false;
      bestIdx = x;
    }
  }

  if (bestIdx >= 0 && bestCount <= MAX_PLACEMENT_BRANCH) {
    const len = bestIsRow ? W : H;
    const clue = bestIsRow ? p.rows[bestIdx]! : p.cols[bestIdx]!;
    const lineCells = new Int8Array(len);
    for (let i = 0; i < len; i++) {
      lineCells[i] = bestIsRow ? g.cells[bestIdx * W + i]! : g.cells[i * W + bestIdx]!;
    }
    const { list } = enumPlacements(lineCells, clue, MAX_PLACEMENT_BRANCH + 1);
    if (list.length > 1) {
      // Order placements by agreement with the per-cell majority.
      const fillCount = new Int32Array(len);
      for (const pl of list) {
        for (let i = 0; i < len; i++) if (pl[i] === 1) fillCount[i]++;
      }
      const scored = list.map((pl) => {
        let disagree = 0;
        for (let i = 0; i < len; i++) {
          const majorityFilled = fillCount[i]! * 2 > list.length;
          if ((pl[i] === 1) !== majorityFilled) disagree++;
        }
        return { pl, disagree };
      });
      scored.sort((a, b) => a.disagree - b.disagree);
      for (const { pl } of scored) {
        const next = cloneGrid(g);
        const sRows = new Set<number>();
        const sCols = new Set<number>();
        for (let i = 0; i < len; i++) {
          const y = bestIsRow ? bestIdx : i;
          const x = bestIsRow ? i : bestIdx;
          if (next.cells[y * W + x] === -1) {
            next.cells[y * W + x] = pl[i]!;
            sRows.add(y);
            sCols.add(x);
          }
        }
        if (bestIsRow) sRows.add(bestIdx);
        else sCols.add(bestIdx);
        if (dfs(p, next, [...sRows], [...sCols], nodesLeft)) {
          g.cells.set(next.cells);
          g.rowPlace.set(next.rowPlace);
          g.colPlace.set(next.colPlace);
          return true;
        }
        if (nodesLeft.n <= 0 || propagateCalls >= MAX_PROPAGATE_CALLS) return false;
      }
      return false;
    }
  }

  // Fallback: branch on a single most-constrained cell, filled first.
  const cell = pickCell(p, g);
  if (cell < 0) return true;
  const y = Math.floor(cell / W);
  const x = cell % W;
  for (const v of [1, 0]) {
    const next = cloneGrid(g);
    next.cells[cell] = v;
    if (dfs(p, next, [y], [x], nodesLeft)) {
      g.cells.set(next.cells);
      g.rowPlace.set(next.rowPlace);
      g.colPlace.set(next.colPlace);
      return true;
    }
    if (nodesLeft.n <= 0 || propagateCalls >= MAX_PROPAGATE_CALLS) return false;
  }
  return false;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const { width: W, height: H } = p;
  const g = newGrid(p);
  const { rows, cols } = allLines(p);
  const pc0 = propagateCalls;
  const pt0 = probeTrials;
  if (!propagate(p, g, rows, cols)) return g.cells;
  debugLog(
    `after propagate: unknown=${g.cells.filter((v) => v === -1).length} ` +
      `propCalls=${propagateCalls - pc0}`,
  );
  if (isSolved(g)) return g.cells;
  const trialsLeft = { n: MAX_PROBE_TRIALS };
  const tb = trialsLeft.n;
  if (!probe(p, g, trialsLeft)) return g.cells;
  debugLog(
    `after probe: solved=${isSolved(g)} unknown=${g.cells.filter((v) => v === -1).length} ` +
      `trialsUsed=${tb - trialsLeft.n} probeTrialsTotal=${probeTrials - pt0} propCalls=${propagateCalls - pc0}`,
  );
  if (isSolved(g)) return g.cells;
  const nodesLeft = { n: W * H > 2500 ? MAX_NODES_LARGE : MAX_NODES_SMALL };
  const nb = nodesLeft.n;
  dfs(p, g, rows, cols, nodesLeft);
  debugLog(
    `after dfs: solved=${isSolved(g)} unknown=${g.cells.filter((v) => v === -1).length} ` +
      `nodesUsed=${nb - nodesLeft.n} propCalls=${propagateCalls - pc0}`,
  );
  return g.cells;
}

// --- driver -----------------------------------------------------------------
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
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
