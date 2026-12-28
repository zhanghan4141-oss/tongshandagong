/* =========================================================
 * 全信息价值数据生成器（配合 ml/train-value-full.py）
 * MC 内层 rollout 在「确定化世界」（四家手牌全知）里用 god 启发式打到终局。
 * 本脚本产出「全信息中盘状态 → god 推演到终局的各家最终番数」训练对，
 * 供训练一个全信息价值网，用它替代昂贵的 rollout（一个前向 ≈ 一局推演）。
 *
 * 生成方式：随机发牌 → 随机走 0~30 步到中盘（探索离线局面）→ god rollout 算各家番数。
 * 用法：node ml/gen-value-full.js [N=100000] [out=ml/value-full.jsonl]
 * ========================================================= */
'use strict';
const fs=require('fs'), path=require('path');
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');
const MC=require('../js/mc.js');

const N=parseInt(process.argv[2] || '100000', 10);
const OUT=process.argv[3] || path.join(__dirname,'value-full.jsonl');

const cardArr=c=>[c.r, c.s, c.j?1:0];
const playArr=p=>p?{ty:p.type, val:p.val, size:p.size, fan:p.fan, top:p.top}:null;
function idToCard(id){ const m=id%54; return m>=52?[0,0,1]:[(m/4)|0, m%4, 0]; }

// god 推演到终局，返回各家 perSeat（数组4）
function rolloutPerSeat(G){
  let guard=0;
  while(!G.ended && guard++<2000){
    if(G.confirming){ TS.confirmAdvance(G,G.turn); continue; }
    const s=G.turn;
    if(G.seats[s].out){ TS.advanceTurn(G); continue; }
    const ch=TSAI.aiChoose(G,s); // 默认档 hasFullInfo → god
    if(ch===null) TS.handlePass(G,s); else TS.doPlay(G,s,ch.cards);
  }
  if(!G.ended) return null;
  return TS.settleRound(G).perSeat;
}

function randomMove(G, seat){
  const cands=TSAI.genCandidates(G.seats[seat].hand, G.lastPlay||null, G.cfg);
  if(!cands.length) return null;
  return cands[(Math.random()*cands.length)|0];
}

let n=0; const t0=Date.now();
while(n<N){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  while(G.confirming) TS.confirmAdvance(G,G.turn);
  let K=(Math.random()*30)|0, guard=0;
  while(K>0 && !G.ended && guard++<3000){
    if(G.confirming){ TS.confirmAdvance(G,G.turn); continue; }
    const s=G.turn;
    if(G.seats[s].out){ TS.advanceTurn(G); continue; }
    const mv=randomMove(G,s);
    if(mv===null){ if(G.lastPlay) TS.handlePass(G,s); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,s,mv.cards); if(!(r&&r.ok)){ if(G.lastPlay) TS.handlePass(G,s); else TS.advanceTurn(G); } }
    K--;
  }
  if(G.ended) continue;
  const Gd=MC.cloneG(G);
  const perSeat=rolloutPerSeat(Gd);
  if(!perSeat) continue;
  const rec={
    hands: G.seats.map(s=>s.hand.map(cardArr)),
    played: (G.played||[]).flatMap(h=>h.cards.map(idToCard)),
    turn: G.turn, lp: playArr(G.lastPlay), ls: G.lastSeat,
    tp: G.trickPoints||0, ld: G.landlord, pt: G.partner, hs: G.hardSeat, mode: G.mode,
    out: [0,1,2,3].map(i=>G.seats[i].out?1:0),
    cnt: [0,1,2,3].map(i=>G.seats[i].hand.length),
    v: [0,1,2,3].map(i=>perSeat[i]),
  };
  fs.appendFileSync(OUT, JSON.stringify(rec)+'\n');
  n++;
  if(n%1000===0) process.stdout.write(`\r${n}/${N}（${((Date.now()-t0)/1000).toFixed(0)}s）`);
}
process.stdout.write(`\n完成 ${n} 状态 → ${OUT}\n`);
