/* =========================================================
 * tests/ai-eval.js — 通用 AI 配对自对弈评估器（镜像换边 + 多 worker）
 *
 * 对比任意两个「策略」（policy = 决策函数 (G, seat) => {cards}|null）。
 * 采用牌类评估的标准镜像配对（duplicate）：
 *   对每个种子 i 发一副牌（固定 landlord/partner 队伍结构），
 *   局1：策略 A 控制「庄队(landlord+partner)」，B 控制另一队；
 *   局2：同一副牌换边，A 控制另一队，B 控制庄队。
 *   delta_i = (A 局1 每座 perSeat + A 局2 每座 perSeat) / 2   —— A 相对中立 0 的每座净番。
 *   delta_i > 0 表示 A 强于 B（B 相对基准即 -delta_i）。
 * 换边保证发牌/座位/队伍结构性偏差完全抵消，剩纯策略差，且无信号稀释。
 *
 * 用法：
 *   node tests/ai-eval.js --policyA b0 --policyB fair --sets 200 --jobs 8
 *   node tests/ai-eval.js --quick                 # 50 配对局，快速回归
 *   node tests/ai-eval.js --full                  # 400 配对局，正式
 *
 * 策略 spec（policyA/policyB）：
 *   fair        公平记牌启发式
 *   god         神级全信息启发式
 *   ai          TSAI.aiChoose 默认（全信息则 god）
 *   b0          线上基线 = MC 16 样本 / topK 8 / god rollout
 *   b0-god      god 房 = MC 32 样本 / topK 8
 *   mc[:S[:K]]  MC，样本 S(默认16)、候选 K(默认8)
 *               后缀 :god/:fair 选 rollout，:solver[:T] 开残局精确求解，:sh/:seq 开 sequential halving
 * ========================================================= */
"use strict";
const path = require('path');
const os = require('os');
// 顶层 require：makePolicy/playGame/runPairing 的闭包都需要引用（worker 与主进程均加载，主进程加载无害）
const TS = require('../js/engine.js');
const TSAI = require('../js/ai.js');
const MC = require('../js/mc.js');

const ARGV = (() => {
  const a = process.argv.slice(2); const o = {};
  for(let i = 0; i < a.length; i++){
    const k = a[i];
    if(k.startsWith('--')){
      const key = k.slice(2);
      const nx = a[i + 1];
      if(nx != null && !nx.startsWith('--')){ o[key] = nx; i++; }
      else o[key] = true;
    }
  }
  return o;
})();

const POLICY_A = ARGV.policyA || 'b0';
const POLICY_B = ARGV.policyB || 'fair';
const MODE = ARGV.mode || '2v2';
let SETS = Number(ARGV.sets || (ARGV.quick ? 50 : ARGV.full ? 400 : 50));
let JOBS = Number(ARGV.jobs || Math.min(8, Math.max(1, (os.cpus().length - 2))));
const SEED_BASE = Number(ARGV.seedBase || 0);

/* ---------- 策略解析 ---------- */
function makePolicy(spec){
  const s = String(spec);
  let name = s, fn;
  if(s === 'fair'){ fn = (G, seat) => TSAI.aiChoose(G, seat, { level: 'fair' }); }
  else if(s === 'god'){ fn = (G, seat) => TSAI.aiChoose(G, seat, { level: 'god' }); }
  else if(s === 'ai'){ fn = (G, seat) => TSAI.aiChoose(G, seat); }
  else if(s === 'b0'){ fn = (G, seat) => MC.mcChoose(G, seat, { samples: 16, topK: 8 }); name = 'b0(mc:16:8)'; }
  else if(s === 'b0-god'){ fn = (G, seat) => MC.mcChoose(G, seat, { samples: 32, topK: 8 }); name = 'b0-god(mc:32:8)'; }
  else if(s === 'mc' || /^mc(:\d+){0,2}(:(god|fair))?(:(solver)(:\d+)?)?(:sh|:seq)?(:bp\d+(\.\d+)?)?$/.test(s)){
    const p = s.split(':');
    const samples = Number(p[1] || 16);
    const topK = Number(p[2] || 8);
    const roll = (p[3] === 'god' || p[3] === 'fair') ? p[3] : 'god';
    let solver = null;
    const si = p.indexOf('solver');
    if(si >= 0){
      const tc = Number(p[si + 1] || 8);
      solver = { on: true, totalCards: tc, maxNodes: 60000 };
    }
    const sequential = p.includes('sh') || p.includes('seq');
    const bp = p.find(x => typeof x === 'string' && x.startsWith('bp'));
    const bombPenalty = bp ? Number(bp.slice(2)) : 0;
    fn = (G, seat) => MC.mcChoose(G, seat, { samples, topK, rollout: roll, solver, sequential, bombPenalty });
    name = `mc(${samples}s/${topK}k/${roll}${solver ? '/es' + solver.totalCards : ''}${sequential ? '/sh' : ''}${bombPenalty ? '/bp' + bombPenalty : ''})`;
  } else {
    throw new Error('未知策略 spec: ' + s);
  }
  return { name, fn };
}

/* ---------- 单局推进 ---------- */
// assign(seat) -> 'A'|'B'
function playGame(seed, policyA, policyB, assign){
  const G = TS.newGame(seed);
  let guard = 0;
  while(!G.ended && guard++ < 4000){
    if(G.confirming){
      // M0 聚焦纯 2v2 出牌强度：确认轮统一 pass（不测明独决策）
      TS.confirmChoice(G, G.turn, 'pass');
      continue;
    }
    const seat = G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const p = assign(seat) === 'A' ? policyA : policyB;
    let ch = null;
    try { ch = p(G, seat); } catch(e) { ch = null; }
    if(!ch || !ch.cards){
      if(G.lastPlay) TS.handlePass(G, seat); else TS.advanceTurn(G);
    } else {
      const r = TS.doPlay(G, seat, ch.cards);
      if(!r || !r.ok){ if(G.lastPlay) TS.handlePass(G, seat); else TS.advanceTurn(G); }
    }
  }
  if(!G.ended) return null;
  return { G, s: TS.settleRound(G) };
}

/* ---------- 一个种子的配对（两局换边） ---------- */
function runPairing(seed, policyA, policyB){
  // 队伍结构由发牌决定；先发一局拿到 landlord/partner
  const probe = TS.newGame(seed);
  const landlord = probe.landlord;
  const teamOf = s => TS.teamOf(probe, s);
  const Ateam = teamOf(landlord);           // 庄队座位
  const Bteam = [0,1,2,3].filter(i => !Ateam.includes(i));
  const inArr = (arr, s) => arr.includes(s);

  const r1 = playGame(seed, policyA, policyB, s => inArr(Ateam, s) ? 'A' : 'B');
  const r2 = playGame(seed, policyA, policyB, s => inArr(Bteam, s) ? 'A' : 'B');
  if(!r1 || !r2) return null;

  // 队内 perSeat 同号：取队伍第一个座位即代表该队每座净番
  const aSeat1 = Ateam[0], aSeat2 = Bteam[0];
  const d1 = r1.s.perSeat[aSeat1];   // A 打庄队的每座净番
  const d2 = r2.s.perSeat[aSeat2];   // A 打农队的每座净番
  const delta = (d1 + d2) / 2;       // A 相对中立 0 的每座净番（两局平均）

  const aWon1 = r1.s.winnerSeats.includes(aSeat1) ? 1 : 0;
  const aWon2 = r2.s.winnerSeats.includes(aSeat2) ? 1 : 0;

  return { delta, d1, d2, aWon1, aWon2 };
}

/* ---------- worker 分支 ---------- */
if(require('worker_threads').isMainThread === false){
  const { parentPort, workerData } = require('worker_threads');
  const A = makePolicy(workerData.policyA);
  const B = makePolicy(workerData.policyB);
  const deltas = [], d1s = [], d2s = [];
  let wins = 0, games = 0, guardFail = 0;
  for(let seed = workerData.seedStart; seed < workerData.seedEnd; seed++){
    const r = runPairing(seed, A.fn, B.fn);
    if(!r){ guardFail++; continue; }
    deltas.push(r.delta); d1s.push(r.d1); d2s.push(r.d2);
    wins += r.aWon1 + r.aWon2; games += 2;
  }
  parentPort.postMessage({ deltas, d1s, d2s, wins, games, guardFail });
  process.exit(0);
}

/* ---------- 主进程 ---------- */
const { Worker } = require('worker_threads');
const METRICS = require('../ml/metrics.js');

async function main(){
  const specA = POLICY_A, specB = POLICY_B;
  if(SETS <= 0) SETS = 50;
  if(JOBS <= 0) JOBS = 1;
  const per = Math.ceil(SETS / JOBS);
  const chunks = [];
  for(let j = 0; j < JOBS; j++){
    const start = SEED_BASE + j * per;
    const end = Math.min(SEED_BASE + SETS, start + per);
    if(start < end) chunks.push({ start, end });
  }

  console.log(`=== AI 配对自对弈（镜像换边）===`);
  console.log(`策略 A: ${specA}    策略 B: ${specB}`);
  console.log(`配对局数(种子): ${SETS}    worker: ${chunks.length}    seedBase: ${SEED_BASE}`);

  const t0 = Date.now();
  const results = await Promise.all(chunks.map(c => new Promise((res, rej) => {
    const w = new Worker(__filename, { workerData: { seedStart: c.start, seedEnd: c.end, policyA: specA, policyB: specB } });
    w.on('message', res);
    w.on('error', rej);
    w.on('exit', code => { if(code !== 0) rej(new Error('worker exit ' + code)); });
  })));
  const dt = Date.now() - t0;

  const deltas = [], d1s = [], d2s = [];
  let wins = 0, games = 0, guardFail = 0;
  for(const r of results){ deltas.push(...r.deltas); d1s.push(...r.d1s); d2s.push(...r.d2s); wins += r.wins; games += r.games; guardFail += r.guardFail; }

  const sum = METRICS.summarizePairing(deltas, wins, games);
  const d1 = METRICS.bootstrapMean(d1s, { seed: 1 });
  const d2 = METRICS.bootstrapMean(d2s, { seed: 2 });

  const sig = (x) => x >= 0 ? ('+' + x.toFixed(3)) : x.toFixed(3);
  console.log(`\n完成 ${sum.pairs} 配对局（${sum.games} 局），guardFail ${guardFail}，耗时 ${(dt/1000).toFixed(1)}s`);
  console.log('');
  console.log('指标                          A(' + specA + ')        相对 B');
  console.log(`每座平均净番(相对中立0)      ${sig(sum.deltaPerSeat.mean)}    95%CI [${sig(sum.deltaPerSeat.lo)}, ${sig(sum.deltaPerSeat.hi)}]`);
  console.log(`A 相对 B 每座净番差            ${sig(sum.edgeVsB)}`);
  console.log(`A 胜率                         ${(sum.winRate.rate*100).toFixed(1)}%   95%CI [${(sum.winRate.lo*100).toFixed(1)}%, ${(sum.winRate.hi*100).toFixed(1)}%]`);
  console.log('');
  console.log('角色拆解（A 视角）:');
  console.log(`  A 打庄队(landlord+partner) 每座净番  ${sig(d1.mean)}   [${sig(d1.lo)}, ${sig(d1.hi)}]`);
  console.log(`  A 打农队(对家)             每座净番  ${sig(d2.mean)}   [${sig(d2.lo)}, ${sig(d2.hi)}]`);

  const verdict = sum.deltaPerSeat.lo > 0 ? 'A 显著强于 B（CI 下界>0）'
    : sum.deltaPerSeat.hi < 0 ? 'A 显著弱于 B（CI 上界<0）'
    : '无显著差异（CI 跨 0）';
  console.log(`\n结论: ${verdict}`);
  process.exit(0);
}

main().catch(e => { console.error(e); process.exit(1); });
