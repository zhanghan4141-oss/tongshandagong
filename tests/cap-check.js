/* =========================================================
 * 通山打拱 · AI 能力索引等价性校验
 * oracle 的快速判定 capCanBeat 必须「从宽」：
 *   凡精确枚举（genCandidates + canBeat）判「能压」的，快速判定也必须判「能压」
 *   （快速判可以多报 —— 多报只是少判"不可压"，方向安全；
 *    漏报会误判必胜计划，属于事故。本测试专防漏报。）
 * 运行：node tests/cap-check.js
 * ========================================================= */
"use strict";
const TS = require('../js/engine.js');
const TSAI = require('../js/ai.js');

let checked=0, miss=0, over=0;
const missSamples=[];
for(let seed=0; seed<400; seed++){
  const G=TS.newGame(seed);
  for(let seat=0; seat<4; seat++){
    const hand=G.seats[seat].hand;
    const plays=TSAI.genCandidates(hand,null,G.cfg);
    const cap=TSAI.seatCap(hand);
    for(const it of plays){
      const P=it.play;
      const exact=plays.some(x=>TS.canBeat(P,x.play));
      const fast=TSAI.capCanBeat(cap,P);
      checked++;
      if(exact&&!fast){
        miss++;
        if(missSamples.length<8) missSamples.push({seed,seat,P});
      } else if(!exact&&fast){
        over++; // 从宽多报：允许，仅统计
      }
    }
  }
}
console.log(`检查 ${checked} 个牌型：漏报 ${miss}，多报(从宽) ${over}`);
if(miss){
  for(const m of missSamples) console.log('MISS', JSON.stringify(m));
  process.exit(1);
}
console.log('PASS 能力索引无漏报（必胜计划判定安全）');
