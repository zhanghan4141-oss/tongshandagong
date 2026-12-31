/* =========================================================
 * analyze-winloss.js — 把「真人 vs AI」的分歧关联到局级胜负
 *
 * 逻辑：对每条真人决策（h=1 且带 alt），关联其所属局（gid:rn）的结算行 win，
 *   判断「这条决策的真人座位（r.seat）所在的队是赢还是输」。
 *   再按分歧类别（乱炸 / 普通压 / 该压却过 / 一致）分组，看各类决策所在局的
 *   真人胜率是否有系统差异。
 *
 * 注意：一局的输赢是整局所有决策的合结果，单条决策不能严格因果归因；
 *   这里给的是「方向性信号」——若「AI 乱炸」的决策集中出现在「真人赢」的局，
 *   说明真人在这些局面过牌没吃亏，AI 的乱炸是过度激进。
 *
 * 用法：node ml/analyze-winloss.js [data/plays-alt.jsonl]
 * ========================================================= */
'use strict';
const fs = require('fs'), path = require('path');
const TS = require('../js/engine.js');
const LOG = process.argv[2] || path.join(__dirname, '..', 'data', 'plays-alt.jsonl');
if (!fs.existsSync(LOG)) { console.log('无日志：' + LOG); process.exit(0); }

const lines = fs.readFileSync(LOG, 'utf8').split('\n').filter(Boolean)
  .map(l => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);

// 结算行：gid:rn -> win(座位数组)
const endByKey = new Map();
for (const r of lines) {
  if (!r.e) continue;
  endByKey.set(r.gid + ':' + (r.rn || 1), r.win || []);
}

const deck = TS.buildDeck(8);
function idsToCards(ids) { return ids.map(id => deck.find(c => c.id === id)).filter(Boolean); }
const BOMB_TYPES = new Set(['bomb', 'kingBomb', 'rollcage', 'fiftyCage', 'fiftyK']);
function isBombAct(a) { if (a && a.p) return false; const p = TS.analyzePlay(idsToCards(a.cards), {kings:8,jokerValue:3,fanCap:32,halfFan:1}); return p && BOMB_TYPES.has(p.type); }

// 分组：{ cat -> { win, lose, noEnd } }
const cats = {
  passVsBomb: { label: '真人过·AI乱炸', win: 0, lose: 0, noEnd: 0 },
  passVsNormal: { label: '真人过·AI普通压', win: 0, lose: 0, noEnd: 0 },
  playVsPass: { label: '真人压·AI过', win: 0, lose: 0, noEnd: 0 },
  diffCards: { label: '都出但不同牌', win: 0, lose: 0, noEnd: 0 },
  same: { label: '一致', win: 0, lose: 0, noEnd: 0 },
};

function tally(cat, r) {
  const win = endByKey.get(r.gid + ':' + (r.rn || 1));
  if (win === undefined) { cat.noEnd++; return; }
  if (win.indexOf(r.seat) >= 0) cat.win++; else cat.lose++;
}

for (const r of lines) {
  if (r.e || r.h !== 1 || r.alt === undefined) continue;
  const hp = !!(r.a && r.a.p), ap = !!(r.alt && r.alt.p);
  if (hp && !ap) {
    if (isBombAct(r.alt)) tally(cats.passVsBomb, r);
    else tally(cats.passVsNormal, r);
  } else if (!hp && ap) {
    tally(cats.playVsPass, r);
  } else if (!hp && !ap) {
    const ha = (r.a.cards || []).slice().sort((x, y) => x - y).join(',');
    const aa = (r.alt.cards || []).slice().sort((x, y) => x - y).join(',');
    if (ha === aa) tally(cats.same, r); else tally(cats.diffCards, r);
  } else {
    tally(cats.same, r);
  }
}

console.log('各类决策所在局的「真人队」胜负（noEnd=该局无结算行，多为打到一半/被顶替）：\n');
console.log('类别'.padEnd(20) + '赢'.padStart(6) + '输'.padStart(6) + '无结算'.padStart(6) + '胜率'.padStart(8));
for (const c of Object.values(cats)) {
  const tot = c.win + c.lose;
  const rate = tot ? (100 * c.win / tot).toFixed(1) + '%' : '—';
  console.log(c.label.padEnd(20) + String(c.win).padStart(6) + String(c.lose).padStart(6) + String(c.noEnd).padStart(6) + rate.padStart(8));
}
console.log('\n解读：若「真人过·AI乱炸」所在局真人的胜率明显高于其它类 → 真人在这些局面过牌是对的，AI 乱炸是过度激进（傻点）。');
console.log('     若反而显著更低 → 真人该压不压（保守），AI 的压牌方向是对的。');
