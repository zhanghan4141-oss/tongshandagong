/* =========================================================
 * tests/solver.test.js — 残局精确求解器 αβ 正确性回归
 * 用小残局（每家 1~2 张）暴力 minimax 对照，验证 αβ 与暴力数值完全一致。
 * ========================================================= */
"use strict";
const TS = require('../js/engine.js');
const MC = require('../js/mc.js');
const SOLVER = require('../js/solver.js');

let pass = 0, fail = 0;
function T(name, cond, detail){
  if(cond){ pass++; console.log('PASS ' + name); }
  else { fail++; console.log('FAIL ' + name + (detail !== undefined ? ' => ' + JSON.stringify(detail) : '')); }
}

// 暴力 minimax（无剪枝，作金标准）
function bruteValue(G, rootSeat){
  if(G.ended) return TS.settleRound(G).perSeat[rootSeat];
  const seat = G.turn;
  const rootTeam = TS.teamOf(G, rootSeat);
  const isRoot = rootTeam.includes(seat);
  const acts = SOLVER.actionsOf(G, seat);
  let best = isRoot ? -Infinity : Infinity;
  for(const a of acts){
    const Gd = MC.cloneG(G);
    SOLVER.applyAction(Gd, seat, a);
    const v = bruteValue(Gd, rootSeat);
    if(isRoot) best = Math.max(best, v); else best = Math.min(best, v);
  }
  return best;
}

// 构造小残局：每家手牌截断到 k 张
function makeEndgame(seed, k){
  const G = TS.newGame(seed);
  while(G.confirming) TS.confirmChoice(G, G.turn, 'pass');
  for(let i = 0; i < 4; i++){
    G.seats[i].hand = G.seats[i].hand.slice(0, k);
    G.seats[i].kings = G.seats[i].hand.filter(c => c.j).length;
  }
  return G;
}

// 对若干种子 × 根队（rootSeat 取 0..3）比对
let mismatches = 0, checked = 0;
for(const k of [1, 2]){
  for(let seed = 0; seed < 40; seed++){
    const G = makeEndgame(seed * 7919 + k, k);
    for(let rootSeat = 0; rootSeat < 4; rootSeat++){
      // 只对"根队 = 座位 rootSeat 所在队"的 max 视角求解；两个队视角都会覆盖到
      const b = bruteValue(MC.cloneG(G), rootSeat);
      const s = SOLVER.solveExact(MC.cloneG(G), rootSeat, { maxNodes: 2000000 });
      checked++;
      if(s.value === null || Math.abs(s.value - b) > 1e-9){
        mismatches++;
        if(mismatches <= 5) console.log('  mismatch k=' + k + ' seed=' + seed + ' root=' + rootSeat + ' brute=' + b + ' solver=' + s.value);
      }
    }
  }
}
T(`αβ 与暴力 minimax 一致（${checked} 局面，0 处不一致）`, mismatches === 0, { checked, mismatches });

// 剪枝确实减少节点（对 k=2 残局，αβ 节点应 ≤ 暴力节点）
{
  let abNodes = 0, bruteNodes = 0;
  function countBrute(G, rootSeat){
    if(G.ended) { bruteNodes++; return 0; }
    bruteNodes++;
    const seat = G.turn;
    for(const a of SOLVER.actionsOf(G, seat)){
      const Gd = MC.cloneG(G);
      SOLVER.applyAction(Gd, seat, a);
      countBrute(Gd, rootSeat);
    }
    return 0;
  }
  const G = makeEndgame(777, 2);
  SOLVER.solveExact(MC.cloneG(G), G.turn, { maxNodes: 2000000 });
  const s = SOLVER.solveExact(MC.cloneG(G), G.turn, { maxNodes: 2000000 });
  abNodes = s.nodes;
  countBrute(MC.cloneG(G), G.turn);
  T('αβ 剪枝有效（节点数 ≤ 暴力）', abNodes <= bruteNodes, { abNodes, bruteNodes });
}

console.log(`\n结果：${pass} 通过, ${fail} 失败`);
process.exit(fail ? 1 : 0);
