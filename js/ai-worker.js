/* =========================================================
 * js/ai-worker.js — AI 决策 worker 线程
 * 主进程通过 postMessage 传入 {id, G(已去 rnd 的序列化快照), seat, opts}，
 * 本线程重建 rnd、跑 MC.mcChoose，回传 {id, ch} 或 {id, error}。
 * ========================================================= */
"use strict";
const { parentPort } = require('worker_threads');
const TS = require('./engine.js');
const MC = require('./mc.js');

parentPort.on('message', (msg) => {
  const { id, G, seat, opts } = msg;
  try{
    // 重建 rnd（MC 决策本身不依赖它；个别启发式防御性读取需存在）
    if(!G.rnd) G.rnd = TS.mulberry32((G.seed >>> 0) || 1);
    const ch = MC.mcChoose(G, seat, opts || {});
    // ch = {cards,play} 或 null（过牌）；cards 是 {id,r,s,j} 普通对象，可结构化克隆
    parentPort.postMessage({ id, ch: ch ? { cards: ch.cards, play: ch.play } : null });
  }catch(e){
    parentPort.postMessage({ id, error: (e && e.message) || String(e) });
  }
});
