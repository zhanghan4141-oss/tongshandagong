/* =========================================================
 * js/ai-pool.js — AI worker 线程池
 * 把 MC 决策（同步、~百毫秒级）移到 worker 线程，主线程 await 不阻塞事件循环。
 *
 * 用法：
 *   const AIPool = require('./js/ai-pool.js');
 *   AIPool.initPool(n);                          // n 个 worker（默认 min(4, cpus-1)）
 *   const ch = await AIPool.choose(G, seat, opts); // {cards,play} | null
 *
 * 关键：postMessage 结构化克隆不能传函数 → choose 时浅拷贝去掉 G.rnd，
 *   worker 侧用 seed 重建 rnd（MC 决策本身不依赖 rnd）。
 * ========================================================= */
"use strict";
const { Worker } = require('worker_threads');
const os = require('os');
const path = require('path');

let workers = [];
let rr = 0;
let taskSeq = 0;
const pending = new Map();

function initPool(size){
  size = size || Math.min(4, Math.max(1, (os.cpus().length || 2) - 1));
  if(workers.length) return workers.length;
  for(let i = 0; i < size; i++){
    const w = new Worker(path.join(__dirname, 'ai-worker.js'));
    w.on('message', (msg) => {
      const p = pending.get(msg.id);
      if(!p) return;
      pending.delete(msg.id);
      if(msg.error) p.reject(new Error(msg.error));
      else p.resolve(msg.ch);
    });
    w.on('error', (err) => { console.error('[ai-pool] worker error:', err && err.message); });
    w.on('exit', (code) => {
      const idx = workers.indexOf(w);
      if(idx >= 0) workers.splice(idx, 1);
      for(const [id, p] of pending){ if(p.worker === w){ pending.delete(id); p.reject(new Error('worker exit ' + code)); } }
    });
    workers.push(w);
  }
  return workers.length;
}

function choose(G, seat, opts){
  if(!workers.length) initPool();
  // 浅拷贝去 rnd（函数不可结构化克隆）
  const sG = {};
  for(const k in G){ if(k !== 'rnd') sG[k] = G[k]; }
  const id = ++taskSeq;
  return new Promise((resolve, reject) => {
    const w = workers[rr % workers.length];
    rr++;
    pending.set(id, { resolve, reject, worker: w });
    w.postMessage({ id, G: sG, seat, opts });
  });
}

function shutdown(){
  for(const w of workers){ try{ w.terminate(); }catch(e){} }
  workers = [];
  pending.clear();
}

module.exports = { initPool, choose, shutdown };
