/* =========================================================
 * 合法动作枚举 + 牌型覆盖预筛（控制模型前向的候选数）
 * 领出（无上手）不允许过牌；跟牌永远可过。
 *
 * 预筛原则（修复「按便宜一刀切」导致五十K/飞机/连对被挤掉的问题）：
 *   1. 按牌型分组，组内按强度升序
 *   2. 第一轮：每种牌型取「最弱」1 个（跟牌=最小压法，领出=该牌型最小出法）
 *   3. 第二轮：每种牌型再取「最强」1 个（保证进攻上限：大炸/大牌）
 *   4. 剩余额度按强度升序补「中等」候选
 *   5. 核心牌型（五十K/炸/飞机/连对）优先进入，杜绝丢失
 * ========================================================= */
'use strict';
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');

/* 牌型优先级：越小越先进入候选（核心得分/压制牌型靠前） */
const TYPE_PRIO={
  fiftyK:0, fiftyCage:0,
  kingBomb:1, bomb:1, rollcage:1,
  airplane:2, seqPair:2,
  triple:3, pair:3,
  single:4,
};

function legalActions(G, seat, K){
  const mustBeat=G.lastPlay;
  const raw=TSAI.genCandidates(G.seats[seat].hand, mustBeat||null, G.cfg);
  const plays=[];
  for(const it of raw) plays.push({cards:it.cards, play:it.play});

  // 按牌型分组，组内按强度升序（最弱在前 = 最小压法）
  const groups=new Map();
  for(const a of plays){
    if(!groups.has(a.play.type)) groups.set(a.play.type, []);
    groups.get(a.play.type).push(a);
  }
  for(const g of groups.values()) g.sort((a,b)=>TSAI.playStrength(a.play)-TSAI.playStrength(b.play));

  // 牌型顺序：核心牌型优先
  const order=[...groups.keys()].sort((a,b)=>(TYPE_PRIO[a]??9)-(TYPE_PRIO[b]??9));

  const out=[];
  const used=new Set();
  const slot=K-1; // 跟牌时给过牌留 1 位

  // 第一轮：每种牌型最弱 1 个
  for(const t of order){
    if(out.length>=slot) break;
    const g=groups.get(t);
    if(!used.has(g[0])){ out.push(g[0]); used.add(g[0]); }
  }
  // 第二轮：每种牌型最强 1 个（进攻上限）
  for(const t of order){
    if(out.length>=slot) break;
    const g=groups.get(t);
    const a=g[g.length-1];
    if(g.length>1 && !used.has(a)){ out.push(a); used.add(a); }
  }
  // 第三轮：中等候选（按强度升序，跟牌时优先最小压法）
  for(const t of order){
    if(out.length>=slot) break;
    const g=groups.get(t);
    for(let i=1;i<g.length-1;i++){
      if(out.length>=slot) break;
      const a=g[i];
      if(!used.has(a)){ out.push(a); used.add(a); }
    }
  }
  // 兜底：仍不足则按强度补剩余（极少发生）
  if(out.length<slot){
    const rest=plays.filter(a=>!used.has(a))
      .sort((a,b)=>TSAI.playStrength(a.play)-TSAI.playStrength(b.play));
    for(const a of rest){ if(out.length>=slot) break; out.push(a); used.add(a); }
  }

  if(mustBeat) out.push({pass:true, cards:null, play:null});
  return out;
}

function isPass(a){ return !!a.pass; }

module.exports={legalActions, isPass};
