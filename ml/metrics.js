/* =========================================================
 * ml/metrics.js — AI 评测统计库（纯函数、确定性、可复现）
 * 用于配对自对弈 / 真人基准报告。
 * 关键：bootstrap 用本地 LCG 种子，同输入必同输出，保证回归可比。
 * ========================================================= */
"use strict";

// 确定性 PRNG（LCG，与发牌无关，仅用于 bootstrap 重采样索引）
function lcg(seed){
  let s = (seed >>> 0) || 1;
  return function(){
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function mean(arr){
  if(!arr.length) return 0;
  let s = 0; for(const x of arr) s += x;
  return s / arr.length;
}

function std(arr){
  if(arr.length < 2) return 0;
  const m = mean(arr);
  let s = 0; for(const x of arr) s += (x - m) * (x - m);
  return Math.sqrt(s / (arr.length - 1));
}

function percentile(arr, p){
  if(!arr.length) return 0;
  const a = arr.slice().sort((x, y) => x - y);
  const k = Math.min(a.length - 1, Math.max(0, Math.floor(p * (a.length - 1))));
  return a[k];
}

// 均值 + 95% bootstrap 置信区间（分位法）。返回 {mean, lo, hi, n}
function bootstrapMean(arr, opts){
  opts = opts || {};
  const n = arr.length;
  if(!n) return { mean: 0, lo: 0, hi: 0, n: 0 };
  const R = opts.resamples || 2000;
  const alpha = opts.alpha != null ? opts.alpha : 0.05;
  const rnd = lcg(opts.seed == null ? 12345 : opts.seed);
  const m = mean(arr);
  const boots = new Array(R);
  for(let r = 0; r < R; r++){
    let s = 0;
    for(let i = 0; i < n; i++) s += arr[(rnd() * n) | 0];
    boots[r] = s / n;
  }
  boots.sort((a, b) => a - b);
  const lo = percentile(boots, alpha / 2);
  const hi = percentile(boots, 1 - alpha / 2);
  return { mean: m, lo, hi, n };
}

// 胜率 + 95% bootstrap CI（对 0/1 序列）。返回 {rate, lo, hi, wins, total}
function bootstrapWinRate(wins, total, opts){
  opts = opts || {};
  if(!total) return { rate: 0, lo: 0, hi: 0, wins: 0, total: 0 };
  const R = opts.resamples || 2000;
  const alpha = opts.alpha != null ? opts.alpha : 0.05;
  const rnd = lcg(opts.seed == null ? 98765 : opts.seed);
  const p = wins / total;
  const boots = new Array(R);
  for(let r = 0; r < R; r++){
    let w = 0;
    for(let i = 0; i < total; i++) if(rnd() < p) w++;
    boots[r] = w / total;
  }
  boots.sort((a, b) => a - b);
  const lo = percentile(boots, alpha / 2);
  const hi = percentile(boots, 1 - alpha / 2);
  return { rate: p, lo, hi, wins, total };
}

// 汇总一次配对评测的结果。
// deltas: 每配对局 A 队（相对中立 0）的每座平均净番（已换边平均），A>0 表示 A 强于 B。
// wins: A 队赢的局数（game1+game2 合计）；total: 完成的局数（2×配对局数）。
// 返回可供打印的汇总对象。
function summarizePairing(deltas, wins, total, opts){
  opts = opts || {};
  const d = bootstrapMean(deltas, { seed: opts.seed == null ? 12345 : opts.seed });
  const w = bootstrapWinRate(wins, total, { seed: opts.seed == null ? 98765 : opts.seed });
  return {
    pairs: deltas.length,
    games: total,
    deltaPerSeat: d,          // A 相对中立 0 的每座净番（>0 = A 强）
    edgeVsB: d.mean * 2,      // A 相对 B 的每座净番差（B = -A）
    winRate: w,
  };
}

module.exports = { mean, std, percentile, bootstrapMean, bootstrapWinRate, summarizePairing, lcg };
