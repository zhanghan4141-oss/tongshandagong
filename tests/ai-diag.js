/* 临时诊断：全旧 AI 局 vs 全新 AI 局的结算构成对比 */
"use strict";
const { execFileSync } = require('child_process');
const fs = require('fs'), path = require('path');
const ROOT = path.resolve(__dirname, '..');
const BASE_SRC = execFileSync('git', ['show', 'HEAD:js/ai.js'], { cwd: ROOT, encoding: 'utf8' });
const TMP = path.join(ROOT, 'js', '_ai_baseline.js');
fs.writeFileSync(TMP, BASE_SRC);
const BASE = require('../js/_ai_baseline.js');
const NEW = require('../js/ai.js');
const TS = require('../js/engine.js');

function playAll(seed, ai){
  const G=TS.newGame(seed);
  let guard=0;
  while(!G.ended && guard++<3000){
    if(G.confirming){
      if(G.mode==='2v2'&&G.turn===G.landlord&&G.rnd()<0.12){ if(TS.declareHard(G,G.turn)) continue; }
      TS.confirmAdvance(G,G.turn); continue;
    }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const ch=ai.aiChoose(G,seat);
    if(ch===null){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,ch.cards); if(!r.ok) TS.advanceTurn(G); }
  }
  if(!G.ended) return null;
  return {G,s:TS.settleRound(G)};
}
function stats(name, ai, N){
  let acc={games:0, hard:0, bombs:0, fan:0, bombUnrunFan:0, base:0, delta:0, W:0, L:0, caught0:0, catch100:0};
  for(let seed=0;seed<N;seed++){
    const r=playAll(seed,ai); if(!r) continue;
    const {G,s}=r; acc.games++;
    if(G.mode==='hard') acc.hard++;
    acc.base+=Math.abs(s.basePer||0);
    acc.delta+=Math.abs(s.delta||0);
    acc.W+=s.W||0; acc.L+=s.L||0;
    // 各家炸弹（rollcages）统计
    for(let i=0;i<4;i++){
      const st=G.seats[i];
      for(const rc of st.rollcages){
        acc.bombs++; acc.fan+=rc.fan;
        if(!st.out) acc.bombUnrunFan+=rc.fan; // 打炸未跑完 → 番归对方
      }
    }
    const losers=s.loserSeats||[];
    const lc=losers.reduce((a,i)=>a+(s.effCaught?s.effCaught[i]:0),0);
    if(lc===0) acc.caught0++;
    if(lc>100) acc.catch100++;
  }
  const g=acc.games;
  console.log(`\n=== ${name}（${g} 局，明独 ${acc.hard}）===`);
  console.log(`  |basePer|均值 ${ (acc.base/g).toFixed(3) }   |Δ|均值 ${(acc.delta/g).toFixed(3)}   W ${ (acc.W/g).toFixed(2) }  L ${(acc.L/g).toFixed(2) }`);
  console.log(`  炸弹 ${ (acc.bombs/g).toFixed(2) } 个/局，总番 ${(acc.fan/g).toFixed(2) }/局，其中打炸未跑完的番 ${(acc.bombUnrunFan/g).toFixed(2) }/局`);
  console.log(`  输方 0 分局占比 ${(acc.caught0/g*100).toFixed(1)}%   输方抓超100分局占比 ${(acc.catch100/g*100).toFixed(1)}%`);
}
stats('全旧 AI（HEAD）', BASE, 400);
stats('全新 AI（oracle）', NEW, 400);
try{ fs.unlinkSync(TMP); }catch(e){}
