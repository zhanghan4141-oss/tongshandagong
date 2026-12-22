/* =========================================================
 * 合法动作枚举 + 廉价预筛（控制模型前向的候选数）
 * 领出（无上手）不允许过牌；跟牌永远可过。
 * 预筛：按「便宜分」升序保留 K-6 个（最小压法/廉价顺牌），
 *       再按强度降序补 6 个大杀器（大炸/大牌），过牌始终保留。
 * ========================================================= */
'use strict';
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');

function wildsOf(cards){ let n=0; for(const c of cards) if(c.j) n++; return n; }

function cheapScore(a){
  // 过牌固定 1 分（不参与大小排序语义）
  if(a.pass) return 1;
  const bomb=TS.isBomb(a.play);
  const s=TSAI.playStrength(a.play);
  const b=bomb?1e6+((a.play.fan||0)*1e4):0;
  const w=wildsOf(a.cards)*1e5;
  return s+b+w;
}

function legalActions(G, seat, K){
  const mustBeat=G.lastPlay;
  const raw=TSAI.genCandidates(G.seats[seat].hand, mustBeat||null, G.cfg);
  const plays=[];
  for(const it of raw) plays.push({cards:it.cards, play:it.play});
  const passAct=mustBeat?{pass:true,cards:null,play:null}:null;
  const cap=K-(passAct?1:0);
  plays.sort((a,b)=>cheapScore(a)-cheapScore(b));
  const keep=plays.slice(0,Math.max(1,cap-6));
  const tail=plays.slice(keep.length)
    .sort((a,b)=>TSAI.playStrength(b.play)-TSAI.playStrength(a.play))
    .slice(0,6);
  const out=keep.concat(tail);
  if(passAct) out.push(passAct);
  return out;
}

function isPass(a){ return !!a.pass; }

module.exports={legalActions,cheapScore,isPass,wildsOf};
