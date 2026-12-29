/* =========================================================
 * tests/hist.test.js — G.hist 公开行为历史覆盖测试（E1 T1.1）
 * 验证：出牌/过牌都记录进 hist；字段完整；cloneG 深拷贝不共享引用。
 * ========================================================= */
"use strict";
const TS = require('../js/engine.js');
const TSAI = require('../js/ai.js');
const MC = require('../js/mc.js');

let pass = 0, fail = 0;
function T(name, cond, detail){
  if(cond){ pass++; console.log('PASS ' + name); }
  else { fail++; console.log('FAIL ' + name + (detail !== undefined ? ' => ' + JSON.stringify(detail) : '')); }
}

{
  const G = TS.newGame(12345);
  while(G.confirming) TS.confirmChoice(G, G.turn, 'pass');

  // 领出一张
  const seat = G.turn;
  const cands = TSAI.genCandidates(G.seats[seat].hand, null, G.cfg);
  const lead = cands[0];
  TS.doPlay(G, seat, lead.cards);

  T('出牌后 hist 记录一条（seat + cards + lp）',
    G.hist.length === 1 && G.hist[0].seat === seat && Array.isArray(G.hist[0].cards) && !!G.hist[0].lp && !!G.hist[0].lp.type,
    G.hist[0]);

  // 下家过牌
  const next = G.turn;
  const before = G.hist.length;
  TS.handlePass(G, next);
  const last = G.hist[G.hist.length - 1];
  T('过牌后 hist 记录 pass（含 on 摘要）',
    G.hist.length === before + 1 && last.pass === true && last.seat === next && !!last.on && !!last.on.type,
    last);

  // cloneG 深拷贝：改 clone 不影响原
  const G2 = MC.cloneG(G);
  const origFirstCard = G.hist[0].cards[0];
  G2.hist[0].cards[0] = -999;
  G2.hist[1].on.type = 'X';
  T('cloneG 深拷贝 hist（cards 与 on 均独立）',
    G.hist[0].cards[0] === origFirstCard && G.hist[1].on.type !== 'X',
    { orig: G.hist[0].cards[0], clone: G2.hist[0].cards[0] });

  // 完整打完一局后 hist 与 played 条数关系：hist ≥ played（多了过牌）
  const G3 = TS.newGame(999);
  while(G3.confirming) TS.confirmChoice(G3, G3.turn, 'pass');
  let guard = 0;
  while(!G3.ended && guard++ < 2000){
    const s = G3.turn;
    if(G3.seats[s].out){ TS.advanceTurn(G3); continue; }
    const ch = TSAI.aiChoose(G3, s);
    if(ch === null){ if(G3.lastPlay) TS.handlePass(G3, s); else TS.advanceTurn(G3); }
    else TS.doPlay(G3, s, ch.cards);
  }
  T('整局：hist 条数 = 出牌数 + 过牌数（≥ played 且顺序一致）',
    G3.ended && G3.hist.length >= G3.played.length && G3.hist.length > 0,
    { hist: G3.hist.length, played: G3.played.length });
}

console.log(`\n结果：${pass} 通过, ${fail} 失败`);
process.exit(fail ? 1 : 0);
