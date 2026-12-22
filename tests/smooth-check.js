/* 顺队友行为验证：统计新 fair 档里「顺队友」分支的触发情况 */
"use strict";
const NEW = require('../js/ai.js');
const TS = require('../js/engine.js');
const N = Number(process.argv[2]||200);

let mateChances=0, mateSmoothed=0, games=0;
// 包一层：hook chooseFollow 不好做，直接数局面——用 fair 档自对弈并观察
// 「队友出牌后 fair AI 出了非整手牌」的次数（旧逻辑此处必过牌）
for(let seed=0;seed<N;seed++){
  const G=TS.newGame(seed);
  let guard=0;
  while(!G.ended && guard++<3000){
    if(G.confirming){
      if(G.mode==='2v2'&&G.turn===G.landlord&&G.rnd()<0.12){ if(TS.declareHard(G,G.turn)) continue; }
      TS.confirmAdvance(G,G.turn); continue;
    }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    if(G.lastPlay && G.lastSeat>=0 && TS.teamOf(G,seat).includes(G.lastSeat) && seat!==G.lastSeat){
      // 队友出牌、轮到我：这是顺牌机会
      mateChances++;
      const before=G.seats[seat].hand.length;
      const ch=NEW.aiChoose(G,seat,{level:'fair'});
      if(ch && ch.cards.length<before){ mateSmoothed++; } // 没整手跑完却出了牌 = 顺牌
    }
    const ch=NEW.aiChoose(G,seat,{level:'fair'});
    if(ch===null){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,ch.cards); if(!r.ok) TS.advanceTurn(G); }
  }
  if(G.ended) games++;
}
console.log(`局数 ${games}，队友出牌轮到我 ${mateChances} 次，其中顺牌 ${mateSmoothed} 次（${(100*mateSmoothed/Math.max(1,mateChances)).toFixed(1)}%）`);
