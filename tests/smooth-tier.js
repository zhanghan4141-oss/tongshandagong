/* 顺牌分层基准：逐层开关组合 × fair-new vs fair-HEAD 隔离对比 */
"use strict";
const { execFileSync } = require('child_process');
const fs = require('fs'), path = require('path');
const ROOT = path.resolve(__dirname, '..');
fs.writeFileSync(path.join(ROOT,'js','_ai_base.js'), execFileSync('git',['show','HEAD:js/ai.js'],{cwd:ROOT,encoding:'utf8'}));
const BASE = require('../js/_ai_base.js');
const NEW = require('../js/ai.js');
const TS = require('../js/engine.js');
const N = Number(process.argv[2]||200);

function playAll(seed, newSeats){
  const G=TS.newGame(seed);
  let guard=0;
  while(!G.ended && guard++<3000){
    if(G.confirming){
      if(G.mode==='2v2'&&G.turn===G.landlord&&G.rnd()<0.12){ if(TS.declareHard(G,G.turn)) continue; }
      TS.confirmAdvance(G,G.turn); continue;
    }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const isNew=newSeats.includes(seat);
    const ch=isNew ? NEW.aiChoose(G,seat,{level:'fair'}) : BASE.aiChoose(G,seat,{level:'fair'});
    if(ch===null){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,ch.cards); if(!r.ok) TS.advanceTurn(G); }
  }
  if(!G.ended) return null;
  return TS.settleRound(G);
}
function bench(t1,t2,t3,t3gate){
  NEW.SMOOTH.t1=t1; NEW.SMOOTH.t2=t2; NEW.SMOOTH.t3=t3; NEW.SMOOTH.t3gate=(t3gate!==false);
  let accNew=0, accBase=0, done=0;
  for(let seed=0;seed<N;seed++){
    for(const swap of [[0,2],[1,3]]){
      const newSeats = seed%2===0 ? swap : [0,1,2,3].filter(i=>!swap.includes(i));
      const s=playAll(seed,newSeats); if(!s) continue;
      done++;
      for(let i=0;i<4;i++){ if(newSeats.includes(i)) accNew+=s.perSeat[i]; else accBase+=s.perSeat[i]; }
    }
  }
  const d=(accNew-accBase)/done;
  const tag=`t1=${t1?1:0} t2=${t2?1:0} t3=${t3?1:0}${t3gate===false?' 无门槛':''}`;
  console.log(`${tag} → Δ=${d.toFixed(3)} 番/席 ${d>0.02?'✓':(d<-0.02?'✗':'~')}`);
  return d;
}
bench(true,false,false);
bench(false,true,false);
bench(false,false,true);
bench(true,true,false);
bench(true,true,true);
// t3 无门槛变体（小牌任何时候都顺）
bench(true,false,true,false);
try{ fs.unlinkSync(path.join(ROOT,'js','_ai_base.js')); }catch(e){}
