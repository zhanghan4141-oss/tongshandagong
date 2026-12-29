/* =========================================================
 * tests/fair-info.test.js — 公平档信息保真回归测试
 * 验证：明鸡未公开(revealed=false)前，公平 AI 不偷看队友身份
 *（此前 fair 用 teamOf 直接拿到 partner，导致「未公开前就对家配合」的
 *  不公平信息泄露 + 评测虚高；修复后 fair 用 knownMates，只能知道公开可确定的队友）。
 * ========================================================= */
"use strict";
const TS = require('../js/engine.js');
const TSAI = require('../js/ai.js');

let pass = 0, fail = 0;
function T(name, cond, detail){
  if(cond){ pass++; console.log('PASS ' + name); }
  else { fail++; console.log('FAIL ' + name + (detail !== undefined ? ' => ' + JSON.stringify(detail) : '')); }
}

function eqChoice(a, b){
  if(a === null && b === null) return true;
  if(a === null || b === null) return false;
  if(a.cards.length !== b.cards.length) return false;
  const sa = a.cards.map(c => c.id).sort((x, y) => x - y).join(',');
  const sb = b.cards.map(c => c.id).sort((x, y) => x - y).join(',');
  return sa === sb;
}

// ---------- 1. knownMates 单元测试 ----------
{
  const G = TS.newGame(1234567);
  while(G.confirming) TS.confirmChoice(G, G.turn, 'pass');
  const L = G.landlord, P = G.partner;
  const other = [0,1,2,3].find(i => i !== L && i !== P);

  // 未 revealed
  T('未revealed：landlord 不确定队友（knownMates 空）', TSAI.knownMates(G, L).length === 0, TSAI.knownMates(G, L));
  T('未revealed：partner 知道队友是 landlord', (TSAI.knownMates(G, P).length === 1 && TSAI.knownMates(G, P)[0] === L), TSAI.knownMates(G, P));
  T('未revealed：非庄非对家不确定队友（knownMates 空）', TSAI.knownMates(G, other).length === 0, TSAI.knownMates(G, other));

  // revealed 后：teamOf 去掉自己 = 队友
  G.revealed = true;
  const expectL = TS.teamOf(G, L).filter(i => i !== L);
  T('revealed：landlord 队友 = teamOf 去掉自己', JSON.stringify(TSAI.knownMates(G, L).sort()) === JSON.stringify(expectL.sort()), TSAI.knownMates(G, L));
}

// hard 模式
{
  const G = TS.newGame(7654321);
  if(TS.declareHard(G, G.landlord)){ // confirming 阶段 landlord 声明明独 → mode=hard
    const H = G.hardSeat;
    T('hard：明独者无队友', TSAI.knownMates(G, H).length === 0, TSAI.knownMates(G, H));
    const m = [0,1,2,3].find(i => i !== H);
    const expect = [0,1,2,3].filter(i => i !== H && i !== m);
    T('hard：非明独者队友 = 其余两家', JSON.stringify(TSAI.knownMates(G, m).sort()) === JSON.stringify(expect.sort()), TSAI.knownMates(G, m));
  } else {
    T('hard：明独声明成功（跳过其余断言）', false);
  }
}

// ---------- 2. 泄露检测：未 revealed 时 fair 决策不依赖 partner 字段 ----------
// 构造「未 revealed + 跟牌 + turn 非 landlord 非 partner」的局面，
// 改 G.partner 后 fair 决策必须不变（否则说明 fair 仍在偷看队友身份）。
{
  function makeFollowNotPartner(seed){
    for(let s = seed; s < seed + 200; s++){
      const G = TS.newGame(s);
      while(G.confirming) TS.confirmChoice(G, G.turn, 'pass');
      const L = G.landlord;
      // landlord 领出一张「非 called 牌」的最小单张（避免 reveal）
      const lead = G.seats[L].hand.filter(c => !c.j && !(c.r === G.called.r && c.s === G.called.s))
        .sort((a, b) => a.r - b.r || a.s - b.s)[0];
      if(!lead) continue;
      const r = TS.doPlay(G, L, [lead]);
      if(!r || !r.ok) continue;
      if(G.revealed) continue;
      const turn = G.turn;
      if(turn !== G.partner && turn !== G.landlord) return G;
    }
    return null;
  }

  let caught = 0, checked = 0;
  for(let seed = 100; seed < 200; seed++){
    const G = makeFollowNotPartner(seed);
    if(!G) continue;
    checked++;
    const seat = G.turn;
    const oldP = G.partner;
    const d1 = TSAI.aiChoose(G, seat, { level: 'fair' });
    const newP = [0,1,2,3].find(i => i !== seat && i !== G.landlord && i !== oldP);
    G.partner = newP;
    const d2 = TSAI.aiChoose(G, seat, { level: 'fair' });
    G.partner = oldP;
    if(!eqChoice(d1, d2)) caught++;
  }
  T(`未revealed 跟牌：fair 决策不随 partner 字段改变（${checked} 局面，0 例泄露）`, caught === 0, { checked, caught });
}

console.log(`\n结果：${pass} 通过, ${fail} 失败`);
process.exit(fail ? 1 : 0);
