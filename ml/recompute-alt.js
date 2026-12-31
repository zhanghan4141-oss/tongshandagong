/* =========================================================
 * recompute-alt.js — 离线为每条真人决策算「AI 反事实」
 *
 * 背景：线上不热路径算 MC（见 server.js），plays.jsonl 因此无 alt。
 *  本脚本离线补算：对每条真人决策（h=1），用「公平视角」重建局面，
 *  再用 MC（god 模式全信息 rollout）算 AI 会怎么出，写回 alt。
 *
 * 为什么是「公平视角重建」而非「全信息重放」：
 *   playlog 的手牌只存 [r,s,j]（丢了牌 id）。两副牌里同花色同点数的「等价牌」
 *   其 id 是发牌时随机分配的，无法从 [r,s,j] 唯一反推 → 全信息重放会对不上
 *   played 里的真实 id。但 MC 本来就是公平视角：只需「自己手牌 + 已出牌 id +
 *   各家手数」，其他家手牌由 sampleHidden 随机确定化。等价牌歧义不影响 MC——
 *   因为 MC 只关心「未出牌的多重集」而非具体哪张 id。
 *
 * 用法：
 *   node ml/recompute-alt.js [输入] [输出]
 *   ALT_SAMPLES=32 ALT_TOPK=8 node ml/recompute-alt.js
 * 默认输入 data/plays.jsonl，输出 data/plays-alt.jsonl（每条 h=1 追加 alt）。
 * ========================================================= */
'use strict';
const fs = require('fs'), path = require('path');
const TS = require('../js/engine.js');
const MC = require('../js/mc.js');

const LOG = process.argv[2] || path.join(__dirname, '..', 'data', 'plays.jsonl');
const OUT = process.argv[3] || path.join(__dirname, '..', 'data', 'plays-alt.jsonl');
const SAMPLES = Number(process.env.ALT_SAMPLES || 16);
const TOPK = Number(process.env.ALT_TOPK || 8);

if (!fs.existsSync(LOG)) { console.error('无日志：' + LOG); process.exit(1); }

const lines = fs.readFileSync(LOG, 'utf8').split('\n').filter(Boolean)
  .map(l => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);

// 线上默认设置（playlog v1 未落 cfg，用默认近似）
function defaultCfg() { return { kings: 8, jokerValue: 3, tailBonus: false, fanCap: 32, halfFan: 1 }; }

// 重建决策者自己的手牌：给每个 [r,s,j] 分一个「(r,s,j) 匹配 + 不在已出牌 + 未用」的 deck id。
// 等价牌（两副同点同花色）id 标签可能和真实不同，但不影响 MC（MC 只看多重集）。
function rebuildMyHand(handArr, playedIds, deck) {
  const used = new Set(playedIds);
  const out = [];
  for (const [r, s, j] of handArr) {
    const c = deck.find(x => !used.has(x.id) && x.r === r && x.s === s && (x.j ? 1 : 0) === (j ? 1 : 0));
    if (!c) return null;
    used.add(c.id);
    out.push({ id: c.id, r: c.r, s: c.s, j: c.j });
  }
  return out;
}

// 从 played 最后一条（真实 id）重建 lastPlay（精确牌型）与 lastSeat
function rebuildLastPlay(r, deck, cfg) {
  if (!r.lp) return { lastPlay: null, lastSeat: -1 };
  const played = r.played || [];
  if (!played.length) return { lastPlay: null, lastSeat: -1 };
  const last = played[played.length - 1]; // [seat, cards]
  const cards = last[1].map(id => {
    const c = deck.find(x => x.id === id);
    return c ? { id: c.id, r: c.r, s: c.s, j: c.j } : null;
  }).filter(Boolean);
  if (!cards.length) return { lastPlay: null, lastSeat: -1 };
  const p = TS.analyzePlay(cards, cfg);
  return { lastPlay: p || null, lastSeat: last[0] };
}

// 构造公平视角 G（只自己手牌真实，其他家占位；MC 会 sampleHidden 覆盖）
function makeFairG(r, cfg) {
  const deck = TS.buildDeck(cfg.kings || 8);
  const playedIds = new Set();
  for (const h of (r.played || [])) for (const id of h[1]) playedIds.add(id);
  const myHand = rebuildMyHand(r.hand, playedIds, deck);
  if (!myHand) return null;

  const seats = [];
  for (let i = 0; i < 4; i++) {
    const outFlag = !!(r.out && r.out[i]);
    const isLandlord = i === r.ld, isPartner = i === r.pt;
    if (i === r.seat) {
      seats.push({
        name: ['A家', 'B家', 'C家', 'D家'][i],
        hand: myHand, caught: 0, out: outFlag, outOrder: 0,
        isLandlord, isPartner, rollcages: [], lastCards: [], passed: false, choice: null,
        kings: myHand.filter(c => c.j).length, kingPlayed: false,
        hardBombBonus: TS.hardBombBonusOf(myHand),
      });
    } else {
      const n = (r.cnt && r.cnt[i]) || 0;
      seats.push({
        name: ['A家', 'B家', 'C家', 'D家'][i],
        hand: new Array(n).fill(0).map((_, k) => ({ id: -(k + 1) - i * 1000, r: 0, s: 0, j: false })),
        caught: 0, out: outFlag, outOrder: 0,
        isLandlord, isPartner, rollcages: [], lastCards: [], passed: false, choice: null,
        kings: 0, kingPlayed: false, hardBombBonus: 0,
      });
    }
  }
  const { lastPlay, lastSeat } = rebuildLastPlay(r, deck, cfg);
  return {
    seats, rnd: null, seed: Number(r.gid) || 0, cfg,
    mode: r.md || '2v2', hardSeat: r.hs != null ? r.hs : -1,
    landlord: r.ld != null ? r.ld : -1, partner: r.pt != null ? r.pt : -1,
    called: { r: 0, s: 0 }, revealed: !!r.rv,
    turn: r.seat, leader: r.ld != null ? r.ld : 0,
    lastPlay, lastCards: [], lastSeat,
    passes: 0, passSeq: 0, trickPoints: r.tp || 0, roundNo: r.rn || 1,
    firstOut: -1, ended: false, started: true, log: [], playNo: r.pn || 0,
    confirming: false, mingduSeat: -1, confirms: [],
    played: (r.played || []).map(h => ({ seat: h[0], cards: h[1] })),
    hist: [],
  };
}

// 算 AI 反事实：god 模式全信息 MC；返回 {cards:[id]} 或 {p:1}
function computeAlt(G, seat) {
  const ch = MC.mcChoose(G, seat, { samples: SAMPLES, topK: TOPK, rollout: 'god', seed: G.seed });
  if (!ch || !ch.cards || !ch.cards.length) return { p: 1 };
  return { cards: ch.cards.map(c => c.id) };
}

const out = fs.createWriteStream(OUT);
let humanTotal = 0, altTotal = 0, failTotal = 0;
const t0 = Date.now();

for (const r of lines) {
  if (r.e || r.h !== 1) { out.write(JSON.stringify(r) + '\n'); continue; }
  humanTotal++;
  const cfg = defaultCfg();
  const G = makeFairG(r, cfg);
  if (!G) { out.write(JSON.stringify(r) + '\n'); failTotal++; continue; }
  let alt;
  try { alt = computeAlt(G, r.seat); }
  catch (e) { alt = null; failTotal++; }
  out.write(JSON.stringify(Object.assign({}, r, { alt })) + '\n');
  altTotal++;
  if (altTotal % 100 === 0) {
    const el = ((Date.now() - t0) / 1000).toFixed(1);
    console.log(`进度 ${altTotal}/${humanTotal} 条真人决策 | ${el}s`);
  }
}

out.end(() => {
  const el = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`\n完成：真人决策 ${humanTotal} 条，算 alt ${altTotal} 条（失败 ${failTotal} 条）`);
  console.log(`输出 → ${OUT}（samples=${SAMPLES}, topK=${TOPK}，耗时 ${el}s）`);
});
