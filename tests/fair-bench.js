/* =========================================================
 * 通山打拱 · 公平 AI vs 旧 AI（HEAD）自对弈基准
 * 验证「高手档」相对现有 AI 的强度提升（换边消除座位偏差）。
 * 用法：node tests/fair-bench.js [N=200]
 * ========================================================= */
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
const N = Number(process.argv[2] || 200);

function playAll(seed, seatIsFair){
  const G=TS.newGame(seed);
  let guard=0;
  while(!G.ended && guard++<3000){
    if(G.confirming){
      if(G.mode==='2v2'&&G.turn===G.landlord&&G.rnd()<0.12){ if(TS.declareHard(G,G.turn)) continue; }
      TS.confirmAdvance(G,G.turn); continue;
    }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const isFair=seatIsFair(seat);
    const ch=isFair ? NEW.aiChoose(G,seat,{level:'fair'}) : BASE.aiChoose(G,seat);
    if(ch===null){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,ch.cards); if(!r.ok) TS.advanceTurn(G); }
  }
  if(!G.ended) return null;
  return TS.settleRound(G);
}
function runPass(baseSeats){
  const seatIsFair=s=>!baseSeats.includes(s);
  const acc={fair:0,base:0,done:0};
  for(let seed=0;seed<N;seed++){
    const s=playAll(seed,seatIsFair); if(!s) continue;
    acc.done++;
    for(let i=0;i<4;i++) acc[seatIsFair(i)?'fair':'base']+=s.perSeat[i];
  }
  return acc;
}
const p1=runPass([0,2]), p2=runPass([1,3]);
const fair=p1.fair+p2.fair, base=p1.base+p2.base, done=p1.done+p2.done;
console.log(`=== 公平AI(fair) vs 旧AI（各 ${done/2} 局×换边）===`);
console.log(`fair 平均得分/席 ${(fair/(done)).toFixed(3)}`);
console.log(`base 平均得分/席 ${(base/(done)).toFixed(3)}`);
console.log(`fair - base = ${( (fair-base)/done ).toFixed(3)} 番/席 ${fair>base?'（fair 强）✓':'（fair 弱）✗'}`);
try{ fs.unlinkSync(TMP); }catch(e){}
