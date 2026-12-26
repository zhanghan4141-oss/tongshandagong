/* =========================================================
 * 自对弈环境：直接驱动 js/engine.js（规则零漂移）。
 *  - playModelGame    四座全用模型（DMC 自对弈 / 评估）
 *  - playHeuristicGame 四座全用现有启发式 fair 档（BC 数据）
 *  - playMixedGame    指定座位用模型、其余用启发式（基准对局）
 * 每个决策记录 (状态,动作) 样本；终局用 settleRound 的 perSeat 作为回报。
 * ========================================================= */
'use strict';
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');
const FEAT=require('./features.js');
const ACT=require('./actions.js');
const M=require('./model.js');

const S=FEAT.S_DIM, A=FEAT.A_DIM, F=S+A;

// 确认轮固定策略（与 runSim 一致）：庄家 12% 概率明独，其余不明独
function confirmStep(G, firstMove){
  if(firstMove && G.mode==='2v2' && G.turn===G.landlord && G.rnd()<0.12){
    if(TS.declareHard(G, G.turn)) return true;
  }
  TS.confirmAdvance(G, G.turn);
  return false;
}

function clampReward(v){
  if(v>8) v=8; else if(v<-8) v=-8;
  if(Number.isNaN(v)) v=0;
  return v/8;
}

/* 通用对局：chooser(G,seat) → {cards,play}|null(过)
 * keepSeats：可选 Set；提供时只记录这些座位的样本（其余座位照样出牌推进，但不入样）
 * 返回 {feat:Float32Array(n*F), rew:Float32Array(n), n, ended, settle} */
function playGame(chooser, K, keepSeats){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  const st=new Float32Array(S), ax=new Float32Array(A), tmp=new Float32Array(F);
  const rows=[];
  const pushRow=(seat, act)=>{
    if(keepSeats && !keepSeats.has(seat)) return;
    rows.push(recordRow(G, seat, act, st, ax));
  };
  let guard=0, n=0, firstMove=true;
  while(!G.ended && guard++<3000){
    if(G.confirming){ confirmStep(G, firstMove); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const act=chooser(G, seat);
    if(act===null || act===undefined){
      // 过牌：仅当有上手牌时才合法记录
      if(G.lastPlay){
        pushRow(seat, {pass:true});
        TS.handlePass(G, seat);
      }else{
        // 理论不可达（领出必有牌）；兜底避免死循环
        const acts=ACT.legalActions(G, seat, K);
        if(!acts.length){ TS.handlePass(G, seat); continue; }
        pushRow(seat, acts[0]);
        const r=TS.doPlay(G, seat, acts[0].cards);
        if(!(r&&r.ok)) TS.handlePass(G, seat);
      }
    }else{
      pushRow(seat, act);
      const r=TS.doPlay(G, seat, act.cards);
      if(!(r&&r.ok)){
        // 不可达兜底：出牌被引擎拒绝时按过处理，样本已记录但该局丢弃标记
        if(G.lastPlay) TS.handlePass(G, seat); else TS.advanceTurn(G);
      }
    }
    firstMove=false;
    n++;
  }
  if(!G.ended) return {feat:null, rew:null, n:0, ended:false}; // 异常局丢弃
  const settle=TS.settleRound(G);
  const feat=new Float32Array(rows.length*F);
  const rew=new Float32Array(rows.length);
  for(let i=0;i<rows.length;i++){
    feat.set(rows[i].subarray(0,F), i*F);
    const seat=rows[i][F];
    rew[i]=clampReward(settle.perSeat[seat]!==undefined?settle.perSeat[seat]:0);
  }
  return {feat, rew, n:rows.length, ended:true, settle};
}

// 记录一行样本（状态+所选动作），行末多存一个 seat，打包时剥离
// rows 元素为 Float32Array(F+1)，末位=seat
function recordRow(G, seat, act, st, ax){
  FEAT.stateFeatures(G, seat, st);
  if(act.pass){ FEAT.actionFeatures(G, seat, null, null, ax); }
  else FEAT.actionFeatures(G, seat, act.cards, act.play, ax);
  const row=new Float32Array(F+1); // 末位存 seat（打包时剥掉）
  row.set(st,0); row.set(ax,S); row[F]=seat;
  return row;
}

/* 模型选牌：argmax（eps>0 时按概率随机探索） */
function modelChooserFactory(m, K, eps){
  const st=new Float32Array(S), ax=new Float32Array(A), tmp=new Float32Array(F);
  const scratch=M.makeScratch(m);
  return function(G, seat){
    const acts=ACT.legalActions(G, seat, K);
    if(eps>0 && Math.random()<eps) return acts[(Math.random()*acts.length)|0];
    if(acts.length===1) return acts[0];
    FEAT.stateFeatures(G, seat, st);
    let best=-Infinity, pick=0;
    for(let k=0;k<acts.length;k++){
      const a=acts[k];
      if(a.pass) FEAT.actionFeatures(G, seat, null,null,ax);
      else FEAT.actionFeatures(G, seat, a.cards,a.play,ax);
      for(let i=0;i<S;i++) tmp[i]=st[i];
      for(let i=0;i<A;i++) tmp[S+i]=ax[i];
      const v=M.forward1(m, tmp, scratch);
      if(Number.isNaN(v)) return acts[0]; // 数值异常兜底
      if(v>best){ best=v; pick=k; }
    }
    return acts[pick];
  };
}

/* 启发式选牌（fair 档） */
function heuristicChooser(G, seat){
  return TSAI.aiChoose(G, seat, {level:'fair'});
}

function playModelGame(m, K, eps){
  return playGame(modelChooserFactory(m,K,eps||0), K);
}
function playHeuristicGame(K){
  return playGame(heuristicChooser, K);
}
/* 混合局：nnSeats 里的座位用模型，其余用启发式。
 * 只记录模型座位（nnSeats）的样本——模型只学「面对启发式对手时自己的决策」。
 * eps：模型探索率（训练时传入以保留探索；评估/基准用 0=argmax） */
function playMixedGame(m, nnSeats, K, eps){
  const set=new Set(nnSeats);
  const mc=modelChooserFactory(m,K,eps||0);
  const chooser=(G,seat)=> set.has(seat)? mc(G,seat) : heuristicChooser(G,seat);
  return playGame(chooser, K, set);
}

module.exports={playModelGame,playHeuristicGame,playMixedGame,clampReward,S_DIM:S,A_DIM:A,F};
