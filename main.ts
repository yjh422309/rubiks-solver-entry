// Build the best Rubik's Cube solver — entry for make.fun rubiks-cube-solver-01.
//
// A two-phase solver in the spirit of Kociemba's algorithm, implemented from
// scratch for this competition:
//   phase 1 brings the cube into the subgroup <U, D, R2, F2, L2, B2>
//     (corner twist = 0, edge flip = 0, the four slice edges in the slice),
//   phase 2 solves inside that subgroup (corner permutation, U/D edge
//     permutation, slice permutation).
// Coordinate move tables and BFS pruning tables are built at start-up from the
// cubie model below; the search is IDA* driven purely by node counts (never
// the clock), so two runs of the program produce byte-identical output.
// The solver searches all three diagonal orientations of the cube and keeps
// the shortest solution found within a fixed per-cube node budget.
//
// Interface (program/v1): reads $MAKEFUN_INPUT_DIR/<id>/cube.txt for every
// instance directory and writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt with a
// space-separated move string in the half-turn metric.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model. Corners: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edges: 0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB, 8 FR, 9 FL, 10 BL,
// 11 BR. A state is {cp, co, ep, eo}: cp[i] is the cubie sitting at corner
// position i, co[i] its twist; ep/eo the same for edges. Moves are numbered
// face * 3 + kind with faces U R F D L B = 0..5 and kind 0 = clockwise
// quarter, 1 = half, 2 = counter-clockwise quarter.
// ---------------------------------------------------------------------------

// The six clockwise quarter turns as cubie states (the state a solved cube is
// in after the turn). Half and counter-clockwise turns are composed at init.
const BASIC = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

const SOLVED = {
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

// compose(a, b): the state after doing a's transformation first, then b's.
function compose(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = b.cp[i]; cp[i] = a.cp[j]; co[i] = (a.co[j] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = b.ep[i]; ep[i] = a.ep[j]; eo[i] = (a.eo[j] + b.eo[i]) & 1; }
  return { cp, co, ep, eo };
}

function invert(a) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[a.cp[i]] = i; co[a.cp[i]] = (3 - a.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[a.ep[i]] = i; eo[a.ep[i]] = a.eo[i]; }
  return { cp, co, ep, eo };
}

// The 18 moves as cubie states.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const q = BASIC[f];
  const h = compose(q, q);
  MOVES.push(q, h, compose(h, q));
}
const MOVE_FACE = MOVES.map((_, m) => (m / 3) | 0);

// ---------------------------------------------------------------------------
// Facelet string -> cubie state. The facelet string is Kociemba's: faces
// U, R, F, D, L, B, nine facelets each, row by row as the net in the task
// statement shows. Corner/edge facelet positions follow that net.
// ---------------------------------------------------------------------------
const FIDX = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
const fl = (face, n) => 9 * FIDX[face] + n - 1;
const CORNER_FACELET = [
  [fl('U', 9), fl('R', 1), fl('F', 3)], [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)], [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)], [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)], [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELET = [
  [fl('U', 6), fl('R', 2)], [fl('U', 8), fl('F', 2)], [fl('U', 4), fl('L', 2)], [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)], [fl('D', 2), fl('F', 8)], [fl('D', 4), fl('L', 8)], [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)], [fl('F', 4), fl('L', 6)], [fl('B', 6), fl('L', 4)], [fl('B', 4), fl('R', 6)],
];
const CORNER_COLORS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLORS = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const faces = CORNER_FACELET[i];
    let ori = -1;
    for (let j = 0; j < 3; j++) {
      const c = s[faces[j]];
      if (c === 'U' || c === 'D') { ori = j; break; }
    }
    const cubieColors = [s[faces[ori]], s[faces[(ori + 1) % 3]], s[faces[(ori + 2) % 3]]].join('');
    cp[i] = CORNER_COLORS.indexOf(cubieColors);
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const faces = EDGE_FACELET[i];
    const a = s[faces[0]], b = s[faces[1]];
    let cubie = EDGE_COLORS.indexOf(a + b);
    let ori = 0;
    if (cubie < 0) { cubie = EDGE_COLORS.indexOf(b + a); ori = 1; }
    ep[i] = cubie;
    // Orientation is 0 when the cubie's primary colour (its U/D colour, or
    // its F/B colour for the slice edges — in both cases the first letter of
    // its name) sits on the position's first facelet.
    eo[i] = a === EDGE_COLORS[cubie][0] ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

function isSolved(s) {
  for (let i = 0; i < 8; i++) if (s.cp[i] !== i || s.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (s.ep[i] !== i || s.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Coordinates. Phase 1: twist (0..2186), flip (0..2047), slice (0..494; the
// value 494 is "the four slice edges are on the four slice positions").
// Phase 2: corner permutation (0..40319), U/D edge permutation (0..40319),
// slice permutation (0..23).
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(n < k ? 0 : FACT[n] / (FACT[k] * FACT[n - k])); }

function twistOf(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function flipOf(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
function sliceOf(ep) {
  let s = 0, seen = 0;
  for (let p = 0; p < 12; p++) if (ep[p] >= 8) { seen++; s += BINOM[p][seen]; }
  return s;
}
const SLICE_GOAL = 494; // C(8,1)+C(9,2)+C(10,3)+C(11,4)

function rankPerm(p) {
  let r = 0;
  for (let i = 0; i < p.length; i++) {
    let c = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) c++;
    r += c * FACT[p.length - 1 - i];
  }
  return r;
}
function unrankPerm(r, n) {
  const p = [], avail = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i], idx = (r / f) | 0;
    r -= idx * f;
    p.push(avail.splice(idx, 1)[0]);
  }
  return p;
}
function slicePositions(s) {
  // Invert sliceOf: positions p1<p2<p3<p4 with s = sum C(p_j, j).
  const pos = [0, 0, 0, 0];
  let rem = s;
  for (let j = 4; j >= 1; j--) {
    let p = j - 1;
    while (BINOM[p + 1][j] <= rem) p++;
    pos[j - 1] = p;
    rem -= BINOM[p][j];
  }
  return pos;
}

function cloneSolved() {
  return { cp: SOLVED.cp.slice(), co: SOLVED.co.slice(), ep: SOLVED.ep.slice(), eo: SOLVED.eo.slice() };
}

// Representative states, one per coordinate value, used to build move tables.
function twistRep(t) {
  const s = cloneSolved();
  let sum = 0;
  for (let i = 6; i >= 0; i--) { s.co[i] = t % 3; sum += s.co[i]; t = (t / 3) | 0; }
  s.co[7] = (3 - (sum % 3)) % 3;
  return s;
}
function flipRep(f) {
  const s = cloneSolved();
  let sum = 0;
  for (let i = 10; i >= 0; i--) { s.eo[i] = f & 1; sum += s.eo[i]; f >>= 1; }
  s.eo[11] = sum & 1;
  return s;
}
function sliceRep(s) {
  const st = cloneSolved();
  const pos = slicePositions(s);
  const rest = [];
  for (let p = 0; p < 12; p++) if (!pos.includes(p)) rest.push(p);
  st.ep = new Array(12);
  pos.forEach((p, j) => { st.ep[p] = 8 + j; });
  rest.forEach((p, j) => { st.ep[p] = j; });
  return st;
}
function cpRep(r) { const s = cloneSolved(); s.cp = unrankPerm(r, 8); return s; }
function udEpRep(r) { const s = cloneSolved(); const p = unrankPerm(r, 8); for (let i = 0; i < 8; i++) s.ep[i] = p[i]; return s; }
function slicePermRep(r) { const s = cloneSolved(); const p = unrankPerm(r, 4); for (let i = 0; i < 4; i++) s.ep[8 + i] = 8 + p[i]; return s; }

// Move tables per coordinate.
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2
const P2_FACE = P2_MOVES.map((m) => MOVE_FACE[m]);
const cpMove2 = new Uint16Array(40320 * 10);
const udEpMove2 = new Uint16Array(40320 * 10);
const slicePermMove2 = new Uint8Array(24 * 10);

function buildMoveTables() {
  for (let t = 0; t < 2187; t++) {
    const rep = twistRep(t);
    for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = twistOf(compose(rep, MOVES[m]).co);
  }
  for (let f = 0; f < 2048; f++) {
    const rep = flipRep(f);
    for (let m = 0; m < 18; m++) flipMove[f * 18 + m] = flipOf(compose(rep, MOVES[m]).eo);
  }
  for (let s = 0; s < 495; s++) {
    const rep = sliceRep(s);
    for (let m = 0; m < 18; m++) sliceMove[s * 18 + m] = sliceOf(compose(rep, MOVES[m]).ep);
  }
  for (let r = 0; r < 40320; r++) {
    const repC = cpRep(r), repE = udEpRep(r);
    for (let k = 0; k < 10; k++) {
      cpMove2[r * 10 + k] = rankPerm(compose(repC, MOVES[P2_MOVES[k]]).cp);
      udEpMove2[r * 10 + k] = rankPerm(compose(repE, MOVES[P2_MOVES[k]]).ep.slice(0, 8));
    }
  }
  for (let r = 0; r < 24; r++) {
    const rep = slicePermRep(r);
    for (let k = 0; k < 10; k++) {
      const ep = compose(rep, MOVES[P2_MOVES[k]]).ep;
      slicePermMove2[r * 10 + k] = rankPerm([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]);
    }
  }
}

// BFS pruning tables (distance in moves, 255 = unvisited).
function bfsPairs(sizeA, sizeB, moveA, moveB, movesPerState, startA, startB) {
  const table = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  const start = startA * sizeB + startB;
  table[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = table[cur] + 1;
    for (let m = 0; m < movesPerState; m++) {
      const na = moveA[a * movesPerState + m], nb = moveB[b * movesPerState + m];
      const ni = na * sizeB + nb;
      if (table[ni] === 255) { table[ni] = d; queue[tail++] = ni; }
    }
  }
  return table;
}

let pruneTwistSlice, pruneFlipSlice, pruneCpSlice, pruneEpSlice;
function buildPruningTables() {
  pruneTwistSlice = bfsPairs(2187, 495, twistMove, sliceMove, 18, 0, SLICE_GOAL);
  pruneFlipSlice = bfsPairs(2048, 495, flipMove, sliceMove, 18, 0, SLICE_GOAL);
  pruneCpSlice = bfsPairs(40320, 24, cpMove2, slicePermMove2, 10, 0, 0);
  pruneEpSlice = bfsPairs(40320, 24, udEpMove2, slicePermMove2, 10, 0, 0);
}

// ---------------------------------------------------------------------------
// Search. Everything is budgeted by node counts, never by the clock, so the
// output is deterministic. `budget.left` is shared across one cube's search.
// ---------------------------------------------------------------------------
const budget = { left: 0 };
const searchStop = { stop: false };
const MOVE_INV = MOVES.map((m) => invert(m));

function applyInPlace(s, M) {
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = M.cp[i]; ncp[i] = s.cp[j]; nco[i] = (s.co[j] + M.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = M.ep[i]; nep[i] = s.ep[j]; neo[i] = (s.eo[j] + M.eo[i]) & 1; }
  s.cp = ncp; s.co = nco; s.ep = nep; s.eo = neo;
}

// Phase 2 IDA*: fill path2 with a solution of the phase-2 coordinates within
// `depth` moves; return true on success.
function dfs2(cpR, epR, spR, depth, prevFace, prevPrevFace, path2) {
  if (budget.left <= 0) return false;
  budget.left--;
  if (cpR === 0 && epR === 0 && spR === 0) return true;
  if (depth === 0) return false;
  const h = Math.max(pruneCpSlice[cpR * 24 + spR], pruneEpSlice[epR * 24 + spR]);
  if (h > depth) return false;
  for (let k = 0; k < 10; k++) {
    const face = P2_FACE[k];
    if (face === prevFace) continue;
    if (face === prevPrevFace && prevFace === (face + 3) % 6) continue;
    path2.push(P2_MOVES[k]);
    if (dfs2(cpMove2[cpR * 10 + k], udEpMove2[epR * 10 + k], slicePermMove2[spR * 10 + k], depth - 1, face, prevFace, path2)) return true;
    path2.pop();
    if (budget.left <= 0) return false;
  }
  return false;
}

// Phase 1 DFS: enumerate every move sequence of exactly `depth` moves that
// reaches the phase-1 goal coordinates, calling cb(state, path1) on each.
function dfs1(tw, fl, sl, depth, prevFace, prevPrevFace, state, path1, cb) {
  if (budget.left <= 0 || searchStop.stop) return;
  budget.left--;
  if (depth === 0) {
    if (tw === 0 && fl === 0 && sl === SLICE_GOAL) cb(state, path1);
    return;
  }
  const h = Math.max(pruneTwistSlice[tw * 495 + sl], pruneFlipSlice[fl * 495 + sl]);
  if (h > depth) return;
  for (let m = 0; m < 18; m++) {
    const face = MOVE_FACE[m];
    if (face === prevFace) continue;
    if (face === prevPrevFace && prevFace === (face + 3) % 6) continue;
    applyInPlace(state, MOVES[m]);
    path1.push(m);
    dfs1(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth - 1, face, prevFace, state, path1, cb);
    path1.pop();
    applyInPlace(state, MOVE_INV[m]);
    if (budget.left <= 0 || searchStop.stop) return;
  }
}

// Search one orientation of the cube; return the best move list found in that
// orientation's frame with length < bestLen, or null. Phase-2 is attempted
// the moment each phase-1 solution is enumerated, so improvements bank early
// and shrink the limits of everything that follows.
function searchOrientation(s, bestLen) {
  const tw = twistOf(s.co), fl = flipOf(s.eo), sl = sliceOf(s.ep);
  const lb1 = Math.max(pruneTwistSlice[tw * 495 + sl], pruneFlipSlice[fl * 495 + sl]);
  let localBest = bestLen;
  let found = null;
  for (let d1 = lb1; d1 < localBest && budget.left > 0; d1++) {
    searchStop.stop = false;
    const state = { cp: s.cp.slice(), co: s.co.slice(), ep: s.ep.slice(), eo: s.eo.slice() };
    dfs1(tw, fl, sl, d1, -1, -1, state, [], (st, p1) => {
      const cpR = rankPerm(st.cp);
      const epR = rankPerm(st.ep.slice(0, 8));
      const spR = rankPerm([st.ep[8] - 8, st.ep[9] - 8, st.ep[10] - 8, st.ep[11] - 8]);
      const lb2 = Math.max(pruneCpSlice[cpR * 24 + spR], pruneEpSlice[epR * 24 + spR]);
      for (let lim = lb2; lim <= localBest - p1.length - 1 && budget.left > 0; lim++) {
        const path2 = [];
        if (dfs2(cpR, epR, spR, lim, -1, -1, path2)) {
          localBest = p1.length + path2.length;
          found = p1.concat(path2);
          if (localBest <= d1) searchStop.stop = true; // phase 2 added 0: unbeatable at this d1
          break;
        }
      }
    });
    if (found && localBest <= lb1) break; // matches the orientation's lower bound
  }
  return found;
}

// The three diagonal orientations: relabel faces by sigma (U->R->F->U,
// D->L->B->D) and its square. SIGMA_FACE maps a face index under sigma.
const SIGMA_FACE = [1, 2, 0, 4, 5, 3];
const SIGMA_FACE_INV = [2, 0, 1, 5, 3, 4];
function relabelSolvedString(faceMap) {
  // The solved facelet string with every colour renamed by the letter map.
  const LET = ['U', 'R', 'F', 'D', 'L', 'B'];
  let out = '';
  for (let f = 0; f < 6; f++) out += LET[faceMap[f]].repeat(9);
  return out;
}
const ROT1 = fromFacelets(relabelSolvedString(SIGMA_FACE));
const ROTATIONS = [null, ROT1, compose(ROT1, ROT1)]; // null = identity

function translateMoves(moves, faceMap) {
  return moves.map((m) => faceMap[MOVE_FACE[m]] * 3 + (m % 3));
}

function stateAfter(s, moves) {
  let st = { cp: s.cp.slice(), co: s.co.slice(), ep: s.ep.slice(), eo: s.eo.slice() };
  for (const m of moves) st = compose(st, MOVES[m]);
  return st;
}

const NODE_BUDGET = 6000000;

function solveState(s0) {
  if (isSolved(s0)) return [];
  let best = null;
  let bestLen = 23; // only solutions of at most 22 moves can matter
  budget.left = NODE_BUDGET;
  for (let o = 0; o < 3; o++) {
    if (budget.left <= 0) break;
    const rot = ROTATIONS[o];
    const s = rot === null ? s0 : compose(compose(invert(rot), s0), rot);
    const sliceBudget = o === 2 ? budget.left : Math.floor(budget.left * (o === 0 ? 0.5 : 0.5));
    const saved = budget.left;
    budget.left = sliceBudget;
    const found = searchOrientation(s, bestLen);
    budget.left = saved - (sliceBudget - budget.left);
    if (found) {
      const backMap = o === 0 ? [0, 1, 2, 3, 4, 5] : o === 1 ? SIGMA_FACE_INV : SIGMA_FACE;
      let candidate = translateMoves(found, backMap);
      if (!isSolved(stateAfter(s0, candidate))) {
        candidate = translateMoves(found, o === 1 ? SIGMA_FACE : SIGMA_FACE_INV);
      }
      if (isSolved(stateAfter(s0, candidate)) && candidate.length < bestLen) {
        best = candidate;
        bestLen = candidate.length;
      }
    }
    if (bestLen <= 15) break; // at or under every par in this competition
  }
  if (best === null) {
    // Fallback: a plain first-solution two-phase search in the plain
    // orientation with a fresh budget, so the entry always answers.
    budget.left = NODE_BUDGET;
    const found = searchOrientation(s0, 100);
    if (found && isSolved(stateAfter(s0, found))) best = found;
  }
  return best ?? [];
}

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------
const FACE_LETTERS = 'URFDLB';
function moveName(m) {
  const kind = m % 3;
  return FACE_LETTERS[MOVE_FACE[m]] + (kind === 0 ? '' : kind === 1 ? '2' : "'");
}

buildMoveTables();
buildPruningTables();

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const state = fromFacelets(text);
  const moves = solveState(state);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
