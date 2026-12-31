/* =========================================================
 * compute-regret.js — 用高预算 MC 当 oracle，验证「AI 乱炸」是否误判
 *
 * 思路：recompute-alt 用的是 samples=16 的 MC（线上同预算）。若「真人过、AI 乱炸」
 *   是因为低预算把「炸弹压牌」的收益估高了，那么换成更高预算（samples=HIGH）后，
 *   「过牌收益」应反超「压牌收益」。本脚本对抽样的乱炸决策重新估值，统计
 *   「高预算下过牌更优」的比例——比例越高，说明低预算的乱炸越像是采样噪声/高估。
 *
 * 用法：
 *   node ml/compute-regret.js [plays-alt.jsonl] [抽样数] [高预算样本]
 * 默认抽样 300 条乱炸决策，HIGH=64。
 * ========================================================= */
'use strict';
const fs = require('fs'), path = require('path');
const TS = require('../js/engine.js');
const MC = require('../js/mc.js');

const LOG = process.argv[2] || path.join(__dirname, '..', 'data', 'plays-alt.jsonl');
const N = Number(process.argv[3] || 300);
const HIGH = Number(process.argv[4] || 64);

if (!fs.existsSync(LOG)) { console.error('无日志：' + LOG); process.exit(1); }
const lines = fs.readFileSync(LOG, 'utf8').split('\n').filter(Boolean)
  .map(l => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);

function defaultCfg() { return { kings: 8, jokerValue: 3, tailBonus: false, fanCap: 32, halfFan: 1 }; }
function rebuildMyHand(handArr, playedIds, deck) {
  const used = new Set(playedIds); const out = [];
  for (const [r, s, j] of handArr) {
    const c = deck.find(x => !used.has(x.id) && x.r === r && x.s === s && (x.j ? 1 : 0) === (j ? 1 : 0));
    if (!c) return null; used.add(c.id); out.push({ id: c.id, r: c.r, s: c.s, j: c.j });
  }
  return out;
}
function rebuildLastPlay(r, deck, cfg) {
  if (!r.lp) return { lastPlay: null, lastSeat: -1 };
  const played = r.played || []; if (!played.length) return { lastPlay: null, lastSeat: -1 };
  const last = played[played.length - 1];
  const cards = last[1].map(id => deck.find(x => x.id === id)).filter(Boolean).map(c => ({ id: c.id, r: c.r, s: c.s, j: c.j }));
  const p = cards.length ? TS.analyzePlay(cards, cfg) : null;
  return { lastPlay: p || null, lastSeat: last[0] };
}
function makeFairG(r, cfg) {
  const deck = TS.buildDeck(cfg.kings || 8);
  const playedIds = new Set(); for (const h of (r.played || [])) for (const id of h[1]) playedIds.add(id);
  const myHand = rebuildMyHand(r.hand, playedIds, deck); if (!myHand) return null;
  const seats = [];
  for (let i = 0; i < 4; i++) {
    const outFlag = !!(r.out && r.out[i]), isLandlord = i === r.ld, isPartner = i === r.pt;
    if (i === r.seat) {
      seats.push({ name: ['A家','B家','C家','D家'][i], hand: myHand, caught: 0, out: outFlag, outOrder: 0,
        isLandlord, isPartner, rollcages: [], lastCards: [], passed: false, choice: null,
        kings: myHand.filter(c => c.j).length, kingPlayed: false, hardBombBonus: TS.hardBombBonusOf(myHand) });
    } else {
      const n = (r.cnt && r.cnt[i]) || 0;
      seats.push({ name: ['A家','B家','C家','D家'][i], hand: new Array(n).fill(0).map((_, k) => ({ id: -(k+1)-i*1000, r:0, s:0, j:false })),
        caught: 0, out: outFlag, outOrder: 0, isLandlord, isPartner, rollcages: [], lastCards: [], passed: false, choice: null,
        kings: 0, kingPlayed: false, hardBombBonus: 0 });
    }
  }
  const { lastPlay, lastSeat } = rebuildLastPlay(r, deck, cfg);
  return { seats, rnd: null, seed: Number(r.gid) || 0, cfg, mode: r.md || '2v2', hardSeat: r.hs != null ? r.hs : -1,
    landlord: r.ld != null ? r.ld : -1, partner: r.pt != null ? r.pt : -1, called: { r: 0, s: 0 }, revealed: !!r.rv,
    turn: r.seat, leader: r.ld != null ? r.ld : 0, lastPlay, lastCards: [], lastSeat,
    passes: 0, passSeq: 0, trickPoints: r.tp || 0, roundNo: r.rn || 1, firstOut: -1, ended: false, started: true, log: [],
    playNo: r.pn || 0, confirming: false, mingduSeat: -1, confirms: [],
    played: (r.played || []).map(h => ({ seat: h[0], cards: h[1] })), hist: [] };
}

const BOMB_TYPES = new Set(['bomb', 'kingBomb', 'rollcage', 'fiftyCage', 'fiftyK']);
function isBombAct(a, deck) {
  if (a && a.p) return false;
  const cards = (a.cards || []).map(id => deck.find(c => c.id === id)).filter(Boolean);
  const p = TS.analyzePlay(cards, {kings:8,jokerValue:3,fanCap:32,halfFan:1});
  return p && BOMB_TYPES.has(p.type);
}

// 筛「真人过·AI乱炸」的决策
const deck = TS.buildDeck(8);
const bombRows = [];
for (const r of lines) {
  if (r.e || r.h !== 1 || r.alt === undefined) continue;
  const hp = !!(r.a && r.a.p), ap = !!(r.alt && r.alt.p);
  if (hp && !ap && isBombAct(r.alt, deck)) bombRows.push(r);
}
console.log(`「真人过·AI乱炸」共 ${bombRows.length} 条，抽样 ${Math.min(N, bombRows.length)} 条，HIGH=${HIGH}`);

// 确定性抽样（均匀间隔）
const sample = [];
const step = Math.max(1, Math.floor(bombRows.length / N));
for (let i = 0; i < bombRows.length && sample.length < N; i += step) sample.push(bombRows[i]);

let passBetter = 0, playBetter = 0, tie = 0, fail = 0;
let passSum = 0, playSum = 0, nValid = 0;
const t0 = Date.now();

for (let si = 0; si < sample.length; si++) {
  const r = sample[si];
  const G = makeFairG(r, defaultCfg());
  if (!G) { fail++; continue; }
  const v = MC.mcValues(G, r.seat, { samples: HIGH, topK: 8, rollout: 'god', seed: G.seed });
  if (!v || !v.list.length) { fail++; continue; }
  const best = Math.max(...v.values);
  const pv = v.hasPass ? v.passValue : null;
  if (pv == null) { fail++; continue; }
  nValid++;
  passSum += pv; playSum += best;
  const d = pv - best;
  if (d > 0.05) passBetter++;
  else if (d < -0.05) playBetter++;
  else tie++;
  if (si % 50 === 0 && si > 0) console.log(`  进度 ${si}/${sample.length}（${((Date.now()-t0)/1000).toFixed(0)}s）`);
}

const el = ((Date.now() - t0) / 1000).toFixed(1);
console.log(`\n有效 ${nValid} 条（失败 ${fail} 条），耗时 ${el}s\n`);
console.log(`高预算下（samples=${HIGH}）：`);
console.log(`  ├─ 过牌收益 > 压牌收益（低预算乱炸=高估/噪声）：${passBetter} 条（${nValid?(100*passBetter/nValid).toFixed(1):0}%）`);
console.log(`  ├─ 压牌收益 > 过牌收益（AI 压牌方向对）：${playBetter} 条（${nValid?(100*playBetter/nValid).toFixed(1):0}%）`);
console.log(`  └─ 接近（|差|≤0.05）：${tie} 条`);
console.log(`平均 过牌收益 ${(passSum/nValid).toFixed(3)} vs 压牌收益 ${(playSum/nValid).toFixed(3)}`);
console.log('\n解读：若「过牌更优」占比高 → 低预算 MC 把炸弹压牌估高了，乱炸是采样/策略噪声，可修；');
console.log('     若「压牌更优」占比高 → AI 乱炸方向其实是对的（真人才是保守），不该修。');
