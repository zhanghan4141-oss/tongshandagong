/* =========================================================
 * 服务器推理：加载训练好的权重，对当前局面选牌。
 * 用法（server.js / 任何 Node 侧调用）：
 *   const NN=require('./ml/infer.js');
 *   NN.loadNN('./ml/model.bin');        // 未加载或加载失败时 nnChoose 返回 undefined
 *   const ch=NN.nnChoose(G, seat);      // {cards,play} | null(过牌) | undefined(未启用)
 * 设计：与训练严格同源（features/actions/model 全部复用 ml/ 模块），
 *       模型缺文件/异常时调用方回退到现有启发式 aiChoose。
 * ========================================================= */
'use strict';
const fs=require('fs');
const FEAT=require('./features.js');
const ACT=require('./actions.js');
const M=require('./model.js');

let MODEL=null, SCRATCH=null;
let loadedPath=null;

function loadNN(file){
  try{
    MODEL=M.deserialize(fs.readFileSync(file));
    SCRATCH=M.makeScratch(MODEL);
    loadedPath=file;
    return true;
  }catch(e){
    MODEL=null; loadedPath=null;
    return false;
  }
}
function isLoaded(){ return !!MODEL; }

const K=32; // 与训练一致
const _st=new Float32Array(FEAT.S_DIM);
const _ax=new Float32Array(FEAT.A_DIM);
const _tmp=new Float32Array(FEAT.S_DIM+FEAT.A_DIM);

/* 返回 {cards,play}、null=过牌、undefined=模型未加载（调用方回退启发式） */
function nnChoose(G, seat){
  if(!MODEL) return undefined;
  try{
    const acts=ACT.legalActions(G, seat, K);
    if(acts.length===1) return acts[0].pass?null:acts[0];
    FEAT.stateFeatures(G, seat, _st);
    let best=-Infinity, pick=-1;
    for(let k=0;k<acts.length;k++){
      const a=acts[k];
      if(a.pass) FEAT.actionFeatures(G, seat, null,null,_ax);
      else FEAT.actionFeatures(G, seat, a.cards,a.play,_ax);
      for(let i=0;i<FEAT.S_DIM;i++) _tmp[i]=_st[i];
      for(let i=0;i<FEAT.A_DIM;i++) _tmp[FEAT.S_DIM+i]=_ax[i];
      const v=M.forward1(MODEL,_tmp,SCRATCH);
      if(!Number.isFinite(v)) return undefined; // 数值异常 → 回退
      if(v>best){ best=v; pick=k; }
    }
    const a=acts[pick];
    return a.pass?null:{cards:a.cards, play:a.play};
  }catch(e){
    return undefined;
  }
}

module.exports={loadNN,nnChoose,isLoaded,loadedPath:()=>loadedPath};
