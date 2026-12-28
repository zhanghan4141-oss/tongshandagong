/* =========================================================
 * 搜索蒸馏 · 原始牌面数据生成器（配合 ml/train-distill-gpu.py）
 * 与 distill.js 的区别：不把局面压成 56 维手工特征，而是把「原始牌面」
 * （自己手牌 / 已出牌 / 各家手数 / 上手 / 局面元信息）+ 每个候选动作 + MC 期望收益
 * 完整落盘成 JSONL，让 Python 端用更丰富的表示（花色×点数网格）在 GPU 上训练。
 *
 * 用法：node ml/gen-distill-raw.js [--positions 10000 --mc-samples 8 --topk 8 --out ...]
 * ========================================================= */
'use strict';
const fs=require('fs'), path=require('path');
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');
const MC=require('../js/mc.js');

const args=process.argv.slice(2);
function arg(name,def){ const i=args.indexOf('--'+name); if(i<0) return def; const v=args[i+1]; return (v&&!v.startsWith('--'))?v:true; }
const POSITIONS=parseInt(arg('positions', 10000),10);
const MC_SAMPLES=parseInt(arg('mc-samples', 8),10);
const TOPK=parseInt(arg('topk', 8),10);
const EPS=parseFloat(arg('eps', 0.15),10);
const OUT=arg('out', path.join(__dirname,'distill-raw.jsonl'));

const cardArr=c=>[c.r, c.s, c.j?1:0];
// 已出牌里存的 id 转 [r,s,j]（与 features.js 一致：id%54<52 普通，>=52 王）
function idToCard(id){ const m=id%54; if(m>=52) return [0,0,1]; return [(m/4)|0, m%4, 0]; }
const playArr=p=>p?{ty:p.type, val:p.val, size:p.size, fan:p.fan, top:p.top}:null;

// 同步逐行落盘（同步循环里 appendFileSync 每次直接写盘，进程被杀/崩溃也不丢已生成的数据）
function dumpLine(rec){
  fs.appendFileSync(OUT, JSON.stringify(rec)+'\n');
}

let posCount=0, games=0;
const t0=Date.now();
while(posCount<POSITIONS){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  let guard=0, first=true;
  while(!G.ended && guard++<3000 && posCount<POSITIONS){
    if(G.confirming){ if(first && G.mode==='2v2' && G.turn===G.landlord && G.rnd()<0.12) TS.declareHard(G,G.turn); TS.confirmAdvance(G,G.turn); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const mc=MC.mcValues(G,seat,{samples:MC_SAMPLES, topK:TOPK});
    if(mc && mc.list.length){
      const rec={
        gid: String(G.seed!=null?G.seed:0),
        hand: G.seats[seat].hand.map(cardArr),
        played: (G.played||[]).flatMap(h=>h.cards.map(idToCard)),
        cnt:[0,1,2,3].map(i=>G.seats[i].hand.length),
        out:[0,1,2,3].map(i=>G.seats[i].out?1:0),
        lp: playArr(G.lastPlay),
        ls: G.lastSeat,
        tp: G.trickPoints||0,
        turn: G.turn,
        ld: G.landlord, pt: G.partner, hs: G.hardSeat, mode: G.mode,
        cands: mc.list.map((it,ci)=>({ c:it.cards.map(cardArr), p:playArr(it.play), v:mc.values[ci] })),
        passv: mc.hasPass ? mc.passValue : null,
      };
      dumpLine(rec);
      posCount++;
      // 推进：老师 argmax 或 ε-随机
      const nActs=mc.list.length+(mc.hasPass?1:0);
      let pick=0;
      if(Math.random()<EPS){ pick=(Math.random()*nActs)|0; }
      else{
        let bv=-Infinity;
        for(let ci=0;ci<mc.list.length;ci++) if(mc.values[ci]>bv){ bv=mc.values[ci]; pick=ci; }
        if(mc.hasPass && mc.passValue>bv) pick=mc.list.length;
      }
      if(mc.hasPass && pick===mc.list.length){ TS.handlePass(G,seat); }
      else { const it=mc.list[pick]; const r=TS.doPlay(G,seat,it.cards); if(!(r&&r.ok)){ if(G.lastPlay)TS.handlePass(G,seat); else TS.advanceTurn(G); } }
    } else {
      const ch=TSAI.aiChoose(G,seat,{level:'fair'});
      if(ch===null){ if(G.lastPlay)TS.handlePass(G,seat); else TS.advanceTurn(G); }
      else { const r=TS.doPlay(G,seat,ch.cards); if(!(r&&r.ok)){ if(G.lastPlay)TS.handlePass(G,seat); else TS.advanceTurn(G); } }
    }
    first=false;
  }
  games++;
  if(posCount%500===0) process.stdout.write(`\r生成 ${posCount}/${POSITIONS}（${((Date.now()-t0)/1000).toFixed(0)}s，${games} 局）`);
}
process.stdout.write(`\n完成：${posCount} 局面 → ${OUT}\n`);
