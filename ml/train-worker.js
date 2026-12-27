/* =========================================================
 * 训练 worker：独立线程跑对弈产数据。
 *  - mode 'bc'   ：启发式 fair 自对弈（行为克隆数据）
 *  - mode 'dmc'  ：混合对弈——模型 2 席 vs 启发式 2 席（换边），
 *                  只学模型座位样本，训练目标与「NN vs 启发式」评估对齐
 * 主线程负责训练并广播新权重（transferable ArrayBuffer）。
 * ========================================================= */
'use strict';
const {parentPort, workerData}=require('worker_threads');
const TS=require('../js/engine.js');
const SP=require('./selfplay.js');
const M=require('./model.js');

const mode=workerData.mode||'bc';
const K=workerData.K||32;
const eps=workerData.eps||0.02;
const bcRatio=workerData.bcRatio||0.15;
let model=workerData.weights?M.deserialize(Buffer.from(workerData.weights)):null;
let stopped=false;

parentPort.on('message', msg=>{
  if(msg.t==='w'){ model=M.deserialize(Buffer.from(msg.buf)); }
  else if(msg.t==='stop'){ stopped=true; }
});

let games=0, samples=0;
function loop(){
  try{
    while(!stopped){
      let r;
      if(mode==='bc' || !model){
        r=SP.playBCTeachGame(K);
      }else{
        // 跟牌专用：模型座领出用启发式、跟牌用模型；只记录跟牌样本
        const nnSeats=(Math.random()<0.5)?[0,2]:[1,3];
        r=SP.playFollowGame(model, nnSeats, K, eps);
      }
      if(r&&r.ended&&r.n>0){
        games++; samples+=r.n;
        parentPort.postMessage(
          {t:'g', n:r.n, feat:r.feat.buffer, rew:r.rew.buffer, games, samples},
          [r.feat.buffer, r.rew.buffer]
        );
      }
    }
    parentPort.postMessage({t:'bye'});
    process.exit(0);
  }catch(e){
    parentPort.postMessage({t:'err', msg:(e&&e.stack)||String(e)});
    process.exit(1);
  }
}
setImmediate(loop);
