/* =========================================================
 * plays.jsonl 探索性统计（不依赖 alt，看现有数据能告诉我们什么）
 * 用法：node ml/explore-plays.js [data/plays.jsonl]
 * ========================================================= */
'use strict';
const fs = require('fs'), path = require('path');
const LOG = process.argv[2] || path.join(__dirname, '..', 'data', 'plays.jsonl');
if (!fs.existsSync(LOG)) { console.log('无日志：' + LOG); process.exit(0); }

const lines = fs.readFileSync(LOG, 'utf8').split('\n').filter(Boolean)
  .map(l => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);

const decs = lines.filter(r => !r.e);
const ends = lines.filter(r => r.e);

console.log('总行数', lines.length, '| 决策行', decs.length, '| 结算行', ends.length);

// 决策行按 gid 分组
const byGid = new Map();
for (const r of decs) {
  if (!byGid.has(r.gid)) byGid.set(r.gid, []);
  byGid.get(r.gid).push(r);
}
const gids = [...byGid.keys()];
console.log('覆盖局数(gid)', gids.length);

// 决策归属
let human = 0, ai = 0;
for (const r of decs) { if (r.h === 1) human++; else ai++; }
console.log('真人决策(h=1)', human, '| AI决策(h=0)', ai, '| 含alt', decs.filter(r => r.alt !== undefined).length);

// 模式分布
const modes = new Map();
for (const r of decs) modes.set(r.md, (modes.get(r.md) || 0) + 1);
console.log('模式分布', [...modes.entries()].map(([k, v]) => k + '=' + v).join(' '));

// 每局各座位是否为 AI（h=0 出现过即 AI），以及初始手牌张数
let rebuildable = 0, total = 0;
const aiSeatCount = new Map();
const firstHand = {}; // gid -> seat -> 初始手牌张数
for (const [gid, rows] of byGid) {
  total++;
  const aiSeats = new Set();
  const seatFirst = {};
  for (const r of rows) {
    if (r.h === 0) aiSeats.add(r.seat);
    if (seatFirst[r.seat] === undefined) seatFirst[r.seat] = r.hand.length;
  }
  firstHand[gid] = seatFirst;
  // 4 个座位都有初始手牌 → 可完整重建全信息局面
  const seats = new Set(rows.map(r => r.seat));
  if (seats.size === 4 && Object.keys(seatFirst).length === 4) rebuildable++;
  for (const s of aiSeats) aiSeatCount.set(s, (aiSeatCount.get(s) || 0) + 1);
}
console.log('可完整重建全信息局(4座都有手牌)', rebuildable, '/', total);
console.log('各座位当 AI 的局数', [...aiSeatCount.entries()].map(([k, v]) => 'seat' + k + '=' + v).join(' '));

// 初始手牌张数分布（取第一个 gid 的四个座位）
{
  const g = gids[0];
  console.log('示例局', g, '各座初始手牌张数', Object.entries(firstHand[g]).map(([k, v]) => 'seat' + k + '=' + v).join(' '));
}

// 王(j=1)数量：看全牌张数
{
  let wangTotal = 0, handTotal = 0, maxHand = 0;
  for (const [gid, rows] of byGid) {
    const sf = firstHand[gid];
    for (const s in sf) {
      const rowsOfSeat = rows.filter(r => r.seat === +s);
      if (!rowsOfSeat.length) continue;
      const hand = rowsOfSeat[0].hand;
      handTotal += hand.length;
      maxHand = Math.max(maxHand, hand.length);
      for (const c of hand) if (c[2]) wangTotal++;
    }
  }
  console.log('初始手牌总张数(跨所有决策首行)', handTotal, '| 王总数', wangTotal, '| 单家最大张数', maxHand);
}

// 结算：按 gid 关联决策推断 AI 座位，算 AI 胜率与每座净番
{
  const endByGid = new Map();
  for (const r of ends) endByGid.set(r.gid + ':' + r.rn, r);
  let aiWin = 0, aiLose = 0, humanWin = 0, humanLose = 0, mixed = 0;
  let aiFenSum = 0, aiFenN = 0;
  for (const [gid, rows] of byGid) {
    const aiSeats = new Set();
    for (const r of rows) if (r.h === 0) aiSeats.add(r.seat);
    if (aiSeats.size === 0 || aiSeats.size === 4) continue; // 纯人局或纯AI局，不算人机对比
    const end = endByGid.get(gid + ':' + (rows[0].rn || 1));
    if (!end) continue;
    const winSeats = new Set(end.win || []);
    let aiW = 0, aiL = 0, aiFen = 0;
    for (const s of aiSeats) {
      if (winSeats.has(s)) aiW++; else aiL++;
      aiFen += (end.fen && end.fen[s]) || 0;
    }
    if (aiW > 0 && aiL > 0) mixed++;
    if (aiW > 0) aiWin++; else aiLose++;
    aiFenSum += aiFen; aiFenN += aiSeats.size;
    // 人机混合局里，只要 AI 一方在赢队就算 AI 胜
  }
  console.log('\n【人机混合局结算】AI 一方所在的队赢', aiWin, '局 / 输', aiLose, '局（AI 与人类同队', mixed, '局混队）');
  console.log('AI 座位平均净番(perFen)', aiFenN ? (aiFenSum / aiFenN).toFixed(2) : 'n/a');
}
