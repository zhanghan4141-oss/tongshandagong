/* =========================================================
 * tests/cands.test.js — 候选生成完备性回归测试
 * 验证：genCandidates 能生成同花五十K（按花色枚举）、整手跑完；
 *       curateCandidates 在 K 很小时不丢掉炸弹/同花五十K 等关键候选。
 * ========================================================= */
"use strict";
const TS = require('../js/engine.js');
const TSAI = require('../js/ai.js');

let pass = 0, fail = 0;
function T(name, cond, detail){
  if(cond){ pass++; console.log('PASS ' + name); }
  else { fail++; console.log('FAIL ' + name + (detail !== undefined ? ' => ' + JSON.stringify(detail) : '')); }
}
function mk(id, r, s){ return { id, r, s, j: false }; }
function jk(id){ return { id, r: -1, s: -1, j: true }; }

// 1. 同花五十K：手里有两门同花（♠ s=0、♥ s=1），应枚举出两门同花
{
  const hand = [
    mk(1, 2, 0), mk(2, 7, 0), mk(3, 10, 0),  // 5♠ 10♠ K♠
    mk(4, 2, 1), mk(5, 7, 1), mk(6, 10, 1),  // 5♥ 10♥ K♥
    mk(7, 0, 2), mk(8, 1, 3), mk(9, 3, 2), mk(10, 4, 3), // 杂牌
  ];
  const cands = TSAI.genCandidates(hand, null, {});
  const tonghua = cands.filter(c => c.play.type === 'fiftyK' && c.play.tonghua);
  const suits = new Set(tonghua.map(c => c.play.suit));
  T('同花五十K：枚举出 ♠♥ 两门花色', suits.size === 2 && suits.has(0) && suits.has(1), [...suits]);
}

// 2. 无同花时，仍兜底生成一种非同花五十K（当炸弹用）
{
  const hand = [
    mk(1, 2, 0), mk(2, 7, 1), mk(3, 10, 2), // 5♠ 10♥ K♣ 不同花
    mk(4, 0, 0), mk(5, 1, 1),
  ];
  const cands = TSAI.genCandidates(hand, null, {});
  const fiftyK = cands.filter(c => c.play.type === 'fiftyK');
  T('非同花五十K：兜底生成（且 tonghua=false）', fiftyK.length >= 1 && fiftyK.every(c => !c.play.tonghua), fiftyK.map(c => c.play.tonghua));
}

// 3. 整手一次跑完候选存在
{
  const hand = [mk(1, 5, 0), mk(2, 5, 1), mk(3, 5, 2), mk(4, 5, 3)]; // 4×8 炸
  const cands = TSAI.genCandidates(hand, null, {});
  const whole = cands.filter(c => c.cards.length === hand.length);
  T('整手一次出完候选存在', whole.length >= 1, whole.length);
}

// 4. curateCandidates：K 很小仍保留炸弹 + 同花五十K + 整手跑完
{
  const hand = [
    mk(1, 2, 0), mk(2, 7, 0), mk(3, 10, 0),          // 同花五十K ♠
    mk(4, 5, 0), mk(5, 5, 1), mk(6, 5, 2), mk(7, 5, 3), // 4×8 炸
    mk(8, 0, 0), mk(9, 1, 0), mk(10, 3, 0), mk(11, 4, 0),
    mk(12, 6, 0), mk(13, 8, 0), mk(14, 9, 0), mk(15, 11, 0), // 普通杂牌
  ];
  const cands = TSAI.genCandidates(hand, null, {});
  const cur = TSAI.curateCandidates(cands, hand, null, 4);
  const types = cur.map(c => c.play.type + (c.play.tonghua ? '✓' : ''));
  const hasTonghua = cur.some(c => c.play.type === 'fiftyK' && c.play.tonghua);
  const hasBomb = cur.some(c => TS.isBomb(c.play));
  T('curate(K=4)：保留同花五十K 与炸弹', hasTonghua && hasBomb, types);
  T('curate(K=4)：候选数 ≤ K', cur.length <= 4, cur.length);
}

// 5. curateCandidates 不重复、不丢 fair 首选
{
  const hand = [
    mk(1, 2, 0), mk(2, 7, 0), mk(3, 10, 0),
    mk(4, 0, 0), mk(5, 1, 0), mk(6, 3, 0), mk(7, 4, 0), mk(8, 6, 0),
  ];
  const cands = TSAI.genCandidates(hand, null, {});
  const fair = cands[0];
  const cur = TSAI.curateCandidates(cands, hand, fair, 8);
  const keys = cur.map(c => c.cards.map(x => x.id).sort((a, b) => a - b).join(','));
  T('curate 无重复候选', new Set(keys).size === keys.length, keys.length);
  T('curate 保留 fair 首选', cur.some(c => c.cards[0].id === fair.cards[0].id), null);
}

console.log(`\n结果：${pass} 通过, ${fail} 失败`);
process.exit(fail ? 1 : 0);
