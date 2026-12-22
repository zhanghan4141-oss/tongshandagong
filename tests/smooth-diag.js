/* 顺牌门槛归因 + fair-new vs fair-HEAD 隔离基准 */
"use strict";
const { execFileSync } = require('child_process');
const fs = require('fs'), path = require('path');
const ROOT = path.resolve(__dirname, '..');
fs.writeFileSync(path.join(ROOT,'js','_ai_base.js'), execFileSync('git',['show','HEAD:js/ai.js'],{cwd:ROOT,encoding:'utf8'}));
const BASE = require('../js/_ai_base.js');   // HEAD 的 fair 档（无顺牌）
const NEW = require('../js/ai.js');          // 工作区 fair 档（含顺牌）
const TS = require('../js/engine.js');
const N = Number(process.argv[2]||300);

// —— Part 1: gate 归因（与 chooseFollow A2 三层逻辑对齐）——
let chances=0, runOut=0, safe=0, tiers=[0,0,0,0,0,0,0], games=0;
const isCheap=p=>(p.type==='single'&&p.val<=8)||(p.type==='pair'&&p.val<=7)||(p.type==='triple'&&p.val<=7);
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
    if(G.lastPlay && G.lastSeat>=0 && G.lastSeat!==seat && TS.teamOf(G,seat).includes(G.lastSeat)){
      const hand=G.seats[seat].hand;
      const whole=TS.analyzePlay(hand,G.cfg);
      if(whole) runOut++;
      else{
        chances++;
        const opps=oppOf(G,seat);
        if(!opps.length || NEW.mateTrickSafe(G,seat,opps,G.lastPlay,true)) safe++;
        else{
          const cands=NEW.genCandidates(hand, G.lastPlay, G.cfg);
          const beats=cands.filter(it=>TS.canBeat(G.lastPlay,it.play));
          if(!beats.length) tiers[0]++;                    // 完全压不过
          else{
            const noWild=beats.filter(it=>it.cards.filter(c=>c.j).length===0);
            if(!noWild.length) tiers[4]++;                 // 只能费王压
            else{
              const cand=noWild.filter(it=>!TS.isBomb(it.play));
              if(!cand.length) tiers[5]++;                 // 只能炸压
              else{
                const nearOut=opps.some(i=>G.seats[i].hand.length<=3);
                const pts=G.trickPoints;
                const covered=cand.filter(it=>NEW.canCover(G,seat,opps,it.play,true));
                const t1=covered.filter(it=>isCheap(it.play));
                if(t1.length) tiers[1]++;                    // 层1 小牌+确定接得住
                else if((pts>=5||nearOut||hand.length<=4)&&covered.length) tiers[2]++; // 层2
                else if((pts>=5||nearOut)&&cand.some(it=>isCheap(it.play))) tiers[3]++; // 层3
                else tiers[6]++;                             // 有候选但不值得/接不住
              }
            }
          }
        }
      }
    }
    const ch=NEW.aiChoose(G,seat,{level:'fair'});
    if(ch===null){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,ch.cards); if(!r.ok) TS.advanceTurn(G); }
  }
  if(G.ended) games++;
}
function oppOf(G,seat){
  const team=TS.teamOf(G,seat);
  return [0,1,2,3].filter(i=>!team.includes(i)&&!G.seats[i].out);
}
console.log(`局数 ${games}  队友跟牌机会 ${chances}（另整手跑完 ${runOut}）`);
console.log(`  A1 队友稳拿圈      ${safe}`);
console.log(`  完全压不过        ${tiers[0]}`);
console.log(`  只能费王压        ${tiers[4]}`);
console.log(`  只能炸压          ${tiers[5]}`);
console.log(`  层1 小牌确定接→顺 ${tiers[1]}`);
console.log(`  层2 大牌确定接→顺 ${tiers[2]}`);
console.log(`  层3 小牌可能被压  ${tiers[3]}`);
console.log(`  有候选但被 gate   ${tiers[6]}`);
console.log(`  顺牌率 = ${((tiers[1]+tiers[2]+tiers[3])/Math.max(1,chances)*100).toFixed(1)}% of 机会`);

// —— Part 2: fair-new vs fair-HEAD 隔离基准（换边消除座位偏差）——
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
    const ch=isF ? NEW.aiChoose(G,seat,{level:'fair'}) : BASE.aiChoose(G,seat,{level:'fair'});
    if(ch===null){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,ch.cards); if(!r.ok) TS.advanceTurn(G); }
  }
  if(!G.ended) return null;
  return TS.settleRound(G);
}
let accNew=0, accBase=0, done=0;
for(let seed=0;seed<N;seed++){
  for(const swap of [[0,2],[1,3]]){
    const fairSeats = seed%2===0 ? swap : [0,1,2,3].filter(i=>!swap.includes(i));
    const s=playAll(seed,fairSeats); if(!s) continue;
    done++;
    for(let i=0;i<4;i++){ if(fairSeats.includes(i)) accNew+=s.perSeat[i]; else accBase+=s.perSeat[i]; }
  }
}
console.log(`\n=== fair-new vs fair-HEAD（${done} 局换边）===`);
console.log(`fair-new  ${ (accNew/done).toFixed(3)} 番/席`);
console.log(`fair-HEAD ${(accBase/done).toFixed(3)} 番/席`);
console.log(`Δ = ${ ((accNew-accBase)/done).toFixed(3)} 番/席`);
try{ fs.unlinkSync(path.join(ROOT,'js','_ai_base.js')); }catch(e){}
