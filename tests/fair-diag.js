/* 公平AI归因诊断：分支触发统计 + 分数流 */
"use strict";
const { execFileSync } = require('child_process');
const fs = require('fs'), path = require('path');
const ROOT = path.resolve(__dirname, '..');
fs.writeFileSync(path.join(ROOT,'js','_ai_baseline.js'), execFileSync('git',['show','HEAD:js/ai.js'],{cwd:ROOT,encoding:'utf8'}));
const BASE = require('../js/_ai_baseline.js');
const NEW = require('../js/ai.js');
const TS = require('../js/engine.js');
const N = Number(process.argv[2]||200);

const stats={games:0, hard:0, fairWin:0, baseWin:0,
  fairBombs:0, baseBombs:0, fairBomb0pts:0, baseBomb0pts:0,
  fairFan:0, baseFan:0, fairUnrunFan:0, baseUnrunFan:0,
  fairCaught:0, baseCaught:0, fairFo:0, baseFo:0,
  fairPlays:0, basePlays:0, fairPasses:0, basePasses:0};

function playAll(seed, fairSeats){
  const G=TS.newGame(seed);
  let guard=0;
  while(!G.ended && guard++<3000){
    if(G.confirming){
      if(G.mode==='2v2'&&G.turn===G.landlord&&G.rnd()<0.12){ if(TS.declareHard(G,G.turn)) continue; }
      TS.confirmAdvance(G,G.turn); continue;
    }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const isF=fairSeats.includes(seat);
    const before={pts:G.trickPoints};
    const ch=isF ? NEW.aiChoose(G,seat,{level:'fair'}) : BASE.aiChoose(G,seat);
    if(ch===null){ if(G.lastPlay){ TS.handlePass(G,seat); if(isF)stats.fairPasses++; else stats.basePasses++; } else TS.advanceTurn(G); }
    else {
      const r=TS.doPlay(G,seat,ch.cards);
      if(!r.ok){ TS.advanceTurn(G); continue; }
      if(isF){ stats.fairPlays++; if(TS.isBomb(ch.play)){ stats.fairBombs++; if(before.pts===0)stats.fairBomb0pts++; } }
      else { stats.basePlays++; if(TS.isBomb(ch.play)){ stats.baseBombs++; if(before.pts===0)stats.baseBomb0pts++; } }
    }
  }
  if(!G.ended) return null;
  const s=TS.settleRound(G);
  return {G,s,fairSeats};
}
for(let seed=0;seed<N;seed++){
  const fairSeats = seed%2===0 ? [1,3] : [0,2];
  const r=playAll(seed,fairSeats); if(!r) continue;
  const {G,s}=r; stats.games++; if(G.mode==='hard')stats.hard++;
  for(let i=0;i<4;i++){
    const isF=fairSeats.includes(i);
    const st=G.seats[i];
    if(isF){ stats.fairFan+=st.rollcages.reduce((a,x)=>a+x.fan,0); if(!st.out)stats.fairUnrunFan+=st.rollcages.reduce((a,x)=>a+x.fan,0); stats.fairCaught+=st.caught; if(G.firstOut===i)stats.fairFo++; }
    else { stats.baseFan+=st.rollcages.reduce((a,x)=>a+x.fan,0); if(!st.out)stats.baseUnrunFan+=st.rollcages.reduce((a,x)=>a+x.fan,0); stats.baseCaught+=st.caught; if(G.firstOut===i)stats.baseFo++; }
  }
  const fairScore=fairSeats.reduce((a,i)=>a+s.perSeat[i],0);
  if(fairScore>0)stats.fairWin++; else if(fairScore<0)stats.baseWin++;
}
const g=stats.games, per=v=>(v/g).toFixed(2);
console.log(`局数 ${g}（明独 ${stats.hard}）  队胜：fair ${stats.fairWin} vs base ${stats.baseWin}`);
console.log(`出牌手数  fair ${per(stats.fairPlays)} / base ${per(stats.basePlays)}   过牌  fair ${per(stats.fairPasses)} / base ${per(stats.basePasses)}`);
console.log(`炸弹数    fair ${per(stats.fairBombs)} / base ${per(stats.baseBombs)}   其中0分圈开炸  fair ${per(stats.fairBomb0pts)} / base ${per(stats.baseBomb0pts)}`);
console.log(`炸弹总番  fair ${per(stats.fairFan)} / base ${per(stats.baseFan)}   打炸未跑的番  fair ${per(stats.fairUnrunFan)} / base ${per(stats.baseUnrunFan)}`);
console.log(`抓分      fair ${per(stats.fairCaught)} / base ${per(stats.baseCaught)}`);
console.log(`一游      fair ${per(stats.fairFo)} / base ${per(stats.baseFo)}`);
try{ fs.unlinkSync(path.join(ROOT,'js','_ai_baseline.js')); }catch(e){}
