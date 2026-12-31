/* =========================================================
 * analyze-aggression.js — 量化「真人过·AI压」里 AI 反事实的激进程度
 * 读 data/plays-alt.jsonl（recompute-alt 产物），对每条 h=1 且真人过、AI 压的：
 *   - AI 反事实牌型是炸弹/王炸/滚笼/五十K 大炸 → 「乱炸」
 *   - AI 反事实是普通牌（单/对/三/顺/飞机）→ 「正常压」
 *   - 上手（lastPlay）牌型细分
 * 用法：node ml/analyze-aggression.js [data/plays-alt.jsonl]
 * ========================================================= */
'use strict';
const fs = require('fs'), path = require('path');
const TS = require('../js/engine.js');
const LOG = process.argv[2] || path.join(__dirname, '..', 'data', 'plays-alt.jsonl');
if (!fs.existsSync(LOG)) { console.log('无日志：' + LOG); process.exit(0); }

const lines = fs.readFileSync(LOG, 'utf8').split('\n').filter(Boolean)
  .map(l => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);

const deck = TS.buildDeck(8);
function idsToCards(ids) { return ids.map(id => deck.find(c => c.id === id)).filter(Boolean); }
function typeOf(a) { if (a && a.p) return '过'; const p = TS.analyzePlay(idsToCards(a.cards), {kings:8,jokerValue:3,fanCap:32,halfFan:1}); return p ? p.type : '?'; }
const BOMB_TYPES = new Set(['bomb', 'kingBomb', 'rollcage', 'fiftyCage', 'fiftyK']);

let passVsPlay = 0, bombPress = 0, normalPress = 0;
const byPrevType = new Map();   // 上手牌型 -> { n, bomb }
const bombByPrev = new Map();    // 上手牌型 -> 乱炸数
const examples = { bomb: [], normal: [] };

for (const r of lines) {
  if (r.e || r.h !== 1 || r.alt === undefined) continue;
  const hp = !!(r.a && r.a.p), ap = !!(r.alt && r.alt.p);
  if (!hp || ap) continue; // 只看「真人过·AI压」
  passVsPlay++;
  const prevType = r.lp ? r.lp.ty : '领出';
  const altType = typeOf(r.alt);
  const isBomb = BOMB_TYPES.has(altType);
  if (isBomb) bombPress++; else normalPress++;

  let b = byPrevType.get(prevType); if (!b) { b = { n: 0, bomb: 0 }; byPrevType.set(prevType, b); }
  b.n++; if (isBomb) b.bomb++;
  if (isBomb && examples.bomb.length < 6) examples.bomb.push({ prevType, altType, hand: r.hand.length, lp: r.lp, alt: r.alt });
  if (!isBomb && examples.normal.length < 4) examples.normal.push({ prevType, altType, lp: r.lp, alt: r.alt });
}

console.log(`「真人过·AI压」共 ${passVsPlay} 条`);
console.log(`  ├─ AI 用炸弹/王炸/滚笼/五十K 压（乱炸）：${bombPress} 条（${(100*bombPress/passVsPlay).toFixed(1)}%）`);
console.log(`  └─ AI 用普通牌压：${normalPress} 条（${(100*normalPress/passVsPlay).toFixed(1)}%）`);

console.log('\n按上手牌型细分（乱炸占比）：');
for (const [prev, b] of [...byPrevType.entries()].sort((a, b) => b[1].bomb - a[1].bomb)) {
  console.log(`  ${prev.padEnd(10)} 共${String(b.n).padStart(4)} 条，乱炸 ${String(b.bomb).padStart(4)} 条（${(100*b.bomb/b.n).toFixed(0)}%）`);
}

console.log('\n乱炸示例（上手 → AI 反事实）：');
for (const e of examples.bomb) {
  console.log(`  上手 ${JSON.stringify(e.lp)} → AI ${e.altType}（alt cards=${(e.alt.cards||[]).join(',')}）`);
}
