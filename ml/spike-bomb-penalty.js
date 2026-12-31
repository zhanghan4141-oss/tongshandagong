/* =========================================================
 * spike-bomb-penalty.js — bombPenalty 剂量-反应测试
 * 抽「真人过·AI乱炸」的决策，用不同 bombPenalty 值重算 MC 选择，
 * 看「仍炸 / 改普通牌 / 改过牌」的比例随 penalty 变化，定一个合适剂量。
 * 用法：node ml/spike-bomb-penalty.js [plays-alt.jsonl] [抽样数]
 * ========================================================= */
'use strict';
const fs = require('fs'), path = require('path');
const TS = require('../js/engine.js');
const MC = require('../js/mc.js');

const LOG = process.argv[2] || path.join(__dirname, '..', 'data', 'plays-alt.jsonl');
const N = Number(process.argv[3] || 300);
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
function actKind(ch) {
  if (!ch || !ch.cards || !ch.cards.length) return '过';
  const p = ch.play || TS.analyzePlay(ch.cards, {kings:8,jokerValue:3,fanCap:32,halfFan:1});
  return p && BOMB_TYPES.has(p.type) ? '炸' : '普通';
}

const deck = TS.buildDeck(8);
const bombRows = [];
for (const r of lines) {
  if (r.e || r.h !== 1 || r.alt === undefined) continue;
  const hp = !!(r.a && r.a.p), ap = !!(r.alt && r.alt.p);
  if (hp && !ap) {
    const cards = (r.alt.cards || []).map(id => deck.find(c => c.id === id)).filter(Boolean);
    const p = TS.analyzePlay(cards, {kings:8,jokerValue:3,fanCap:32,halfFan:1});
    if (p && BOMB_TYPES.has(p.type)) bombRows.push(r);
  }
}
const step = Math.max(1, Math.floor(bombRows.length / N));
const sample = [];
for (let i = 0; i < bombRows.length && sample.length < N; i += step) sample.push(bombRows[i]);
console.log(`「真人过·AI乱炸」共 ${bombRows.length} 条，抽样 ${sample.length} 条\n`);

const PENS = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
const t0 = Date.now();
for (const pen of PENS) {
  let stay = 0, toNormal = 0, toPass = 0;
  for (const r of sample) {
    const G = makeFairG(r, defaultCfg());
    if (!G) { toPass++; continue; }
    const ch = MC.mcChoose(G, r.seat, { samples: 16, topK: 8, rollout: 'god', seed: G.seed, bombPenalty: pen });
    const k = actKind(ch);
    if (k === '炸') stay++; else if (k === '普通') toNormal++; else toPass++;
  }
  const el = ((Date.now() - t0) / 1000).toFixed(0);
  console.log(`penalty=${pen.toFixed(1)}：仍炸 ${stay}（${(100*stay/sample.length).toFixed(0)}%） 改普通牌 ${toNormal}（${(100*toNormal/sample.length).toFixed(0)}%） 改过牌 ${toPass}（${(100*toPass/sample.length).toFixed(0)}%）  [${el}s]`);
}
console.log('\n目标：找一个「仍炸」明显下降、但没把炸弹全禁掉的 penalty（保留真正该炸的）。');
