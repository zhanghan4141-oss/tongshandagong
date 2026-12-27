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
// 奖励塑形权重：圈分差分（本队之后抓到的分）叠加到终局回报上的强度。
// 实测 0.3 会导致训练震荡（-0.25→-0.525），暂关；置 0 等价于纯 perSeat 回报。
const REW_SHAPE=0;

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
    const base=clampReward(settle.perSeat[seat]!==undefined?settle.perSeat[seat]:0);
    // 奖励塑形：本动作之后本队抓到的分（圈分差分）——给「压牌抢分」密集的短程信号，
    // 缓解 perSeat 终局回报的信用分配稀疏问题。
    const team=TS.teamOf(G, seat);
    const mate=team.length>1?team.find(i=>i!==seat):-1;
    const finalCaught=G.seats[seat].caught + (mate>=0?G.seats[mate].caught:0);
    const pts=(finalCaught - rows[i][F+1])/200;
    rew[i]=base + REW_SHAPE*pts;
  }
  return {feat, rew, n:rows.length, ended:true, settle};
}

// 记录一行样本（状态+所选动作），行末多存 seat、本队当前抓分，打包时剥离
// rows 元素为 Float32Array(F+2)，末2位=seat、teamCaught
function recordRow(G, seat, act, st, ax){
  FEAT.stateFeatures(G, seat, st);
  if(act.pass){ FEAT.actionFeatures(G, seat, null, null, ax); }
  else FEAT.actionFeatures(G, seat, act.cards, act.play, ax);
  const row=new Float32Array(F+2);
  row.set(st,0); row.set(ax,S); row[F]=seat;
  const team=TS.teamOf(G, seat);
  const mate=team.length>1?team.find(i=>i!==seat):-1;
  row[F+1]=G.seats[seat].caught + (mate>=0?G.seats[mate].caught:0);
  return row;
}

/* 领出行为克隆教学：只在「领出」决策记录对比样本
 *   正样本 (s,a*) +1，负样本 (s,a_neg) -1（牌型不同、非炸弹、强度最高的候选）。
 * 跟牌（含过牌）不记录——跟牌的「该不该压」留给 DMC 的回报信号学，
 * 避免 pass 只记正样本带来的「乱压」偏差污染跟牌学习。
 * 目标：只把启发式「领出散牌优先」这条难学的牌型策略作为先验注入。
 * 返回 {feat, rew, n, ended}，rew 为 ±1 标签。 */
function playBCTeachGame(K){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  const st=new Float32Array(S), ax=new Float32Array(A);
  const rows=[], labels=[];
  let guard=0, firstMove=true;
  while(!G.ended && guard++<3000){
    if(G.confirming){ confirmStep(G, firstMove); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const isLead=!G.lastPlay;
    const aStar=TSAI.aiChoose(G, seat, {level:'fair'});
    if(aStar===null||aStar===undefined){
      if(G.lastPlay){ TS.handlePass(G, seat); }
      else TS.advanceTurn(G);
    }else{
      if(isLead){
        rows.push(recordRow(G, seat, aStar, st, ax)); labels.push(1);
        // 负样本：同场景下牌型不同、非炸弹、强度最高的候选。
        // 排除炸弹——炸弹的高强度/高分值特征会污染（模型反而学到「炸弹→高Q」），
        // 炸弹的时机交给 DMC 的「打炸未跑完」惩罚去学；这里只纠正「散牌 vs 结构牌」。
        const acts=ACT.legalActions(G, seat, K);
        let neg=null, negStr=-1;
        for(const a of acts){
          if(a.pass||!a.play) continue;
          if(a.play.type===aStar.play.type) continue;
          if(TS.isBomb(a.play)) continue;
          const s=TSAI.playStrength(a.play);
          if(s>negStr){ negStr=s; neg=a; }
        }
        if(!neg){ // 兜底：无非炸弹的不同牌型候选时，任取一个不同牌型
          for(const a of acts){ if(!a.pass&&a.play&&a.play.type!==aStar.play.type){ neg=a; break; } }
        }
        if(neg){ rows.push(recordRow(G, seat, neg, st, ax)); labels.push(-1); }
      }
      const r=TS.doPlay(G, seat, aStar.cards);
      if(!(r&&r.ok)){ if(G.lastPlay) TS.handlePass(G, seat); else TS.advanceTurn(G); }
    }
    firstMove=false;
  }
  if(!G.ended) return {feat:null, rew:null, n:0, ended:false};
  const feat=new Float32Array(rows.length*F);
  const rew=new Float32Array(rows.length);
  for(let i=0;i<rows.length;i++){
    feat.set(rows[i].subarray(0,F), i*F);
    rew[i]=labels[i];
  }
  return {feat, rew, n:rows.length, ended:true};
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

/* 跟牌专用对局：模型座的「领出」一律用启发式（领出不学），「跟牌」用模型。
 * 只记录模型座的跟牌样本（isLead=false）。目标：NN 专注学「跟牌时机」，
 * 领出这个启发式已做对的策略不再被 DMC 的稀疏回报洗掉。部署时领出启发式 + 跟牌 NN。 */
function playFollowGame(m, nnSeats, K, eps){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  const st=new Float32Array(S), ax=new Float32Array(A);
  const set=new Set(nnSeats);
  const mc=modelChooserFactory(m,K,eps||0);
  const rows=[];
  let guard=0, firstMove=true;
  while(!G.ended && guard++<3000){
    if(G.confirming){ confirmStep(G, firstMove); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const isNN=set.has(seat);
    const isLead=!G.lastPlay;
    const act = (isLead || !isNN) ? heuristicChooser(G,seat) : mc(G,seat);
    if(isNN && !isLead){
      rows.push(recordRow(G, seat, act||{pass:true}, st, ax));
    }
    if(act===null||act===undefined){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,act.cards); if(!(r&&r.ok)){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); } }
    firstMove=false;
  }
  if(!G.ended) return {feat:null, rew:null, n:0, ended:false};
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

module.exports={playModelGame,playHeuristicGame,playMixedGame,playBCTeachGame,playFollowGame,clampReward,S_DIM:S,A_DIM:A,F};
