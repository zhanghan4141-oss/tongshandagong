/* =========================================================
 * 通山打拱 · NN 语义特征（训练与服务器推理共用，严格一致）
 *
 * 方向修正：不再让模型从「原始牌面计数」端到端学出牌，
 * 而是用规则算好的「语义特征」——强度、分值、拆炸代价、顺队友等。
 * 模型只学这些特征的加权，样本效率高几个数量级。
 *
 * 只含「公平档」合法信息：自己手牌 + 已出牌推得的未见池 + 公开信息。
 *
 * 状态 S_DIM=26：领出/上手牌型/上手强度/是否炸弹/是否队友/座位相对/
 *               圈分/各家手数/我方对手总手数/庄家/明独
 * 动作 A_DIM=17：牌型/强度/抓到的分/拆炸代价/用王数/是否炸弹/张数/是否过牌
 * ========================================================= */
'use strict';
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');

const TYPES=['single','pair','triple','seqPair','airplane','fiftyK','bomb','rollcage','kingBomb','fiftyCage'];
const TYPE_IDX={}; TYPES.forEach((t,i)=>TYPE_IDX[t]=i);

const S_DIM=56;
const A_DIM=21;

function handLen(s){ return (s&&s.handCount!=null)?s.handCount:(s?s.hand.length:0); }
function wildsOf(cards){ let n=0; for(const c of cards) if(c.j) n++; return n; }
function scoreOf(cards){ let s=0; for(const c of cards) s+=TS.pointOf(c); return s; }

/* 状态特征 */
function stateFeatures(G, seat, out){
  const f=out||new Float32Array(S_DIM);
  let p=0;
  const me=G.seats[seat];
  const mb=G.lastPlay;

  f[p++]=mb?0:1;                          // 是否领出
  { const ti=mb?TYPE_IDX[mb.type]:-1;     // 上手牌型 one-hot（10）
    for(let i=0;i<10;i++) f[p+i]=(ti===i)?1:0; p+=10; }
  f[p++]=mb?(TSAI.playStrength(mb)/50000):0;  // 上手强度
  f[p++]=mb?TS.isBomb(mb):0;               // 上手是否炸弹
  const team=TS.teamOf(G,seat);
  f[p++]=mb&&G.lastSeat>=0&&team.includes(G.lastSeat)?1:0; // 上手是队友
  { const rel=mb?(G.lastSeat-seat+4)%4:0;  // 上手座位相对（1下/2对/3上）
    for(let i=1;i<=3;i++) f[p+i-1]=(rel===i)?1:0; p+=3; }
  f[p++]=(G.trickPoints||0)/200;           // 当前圈分

  const opps=[0,1,2,3].filter(i=>!team.includes(i));
  f[p++]=me.hand.length/28;                // 我
  f[p++]=((team.length>1) ? handLen(G.seats[team.find(i=>i!==seat)]) : 0)/28; // 队友
  f[p++]=handLen(G.seats[opps[0]]||{hand:[]})/28;  // 对手1
  f[p++]=handLen(G.seats[opps[1]]||{hand:[]})/28;  // 对手2
  f[p++]=team.reduce((s,i)=>s+handLen(G.seats[i]),0)/56;   // 我方总手数
  f[p++]=opps.reduce((s,i)=>s+handLen(G.seats[i]),0)/56;   // 对手总手数

  f[p++]=G.landlord===seat?1:0;
  f[p++]=G.hardSeat===seat?1:0;
  // 记牌推理（启发式核心，NN 此前缺失）：
  // 对手（未见牌池）能否压过当前上手——跟牌时「这圈稳不稳 / 会不会被反压」的关键信号
  f[p++]= (mb && G.played) ? (TSAI.poolCanBeat(G, seat, mb) ? 1 : 0) : 0;
  // 当前上手是队友时，队友是否稳拿圈（对手确定压不过）——「该不该让」的信号
  f[p++]= (mb && G.lastSeat>=0 && team.includes(G.lastSeat) && G.played) ? (TSAI.mateTrickSafe(G, seat, opps, mb, true) ? 1 : 0) : 0;

  // —— 原始牌面计数（每点 0-12 张数 + 王数），让网络自做记牌推理、发现启发式没写出的规律 ——
  // 已出牌：G.played 只存 id；id 由 buildDeck 确定性生成（每副 54 张：52 普通 + 2 王），
  //   id%54<52 普通（r=⌊m/4⌋, s=m%4），>=52 为王。
  {
    const hcnt=new Array(13).fill(0), pcnt=new Array(13).fill(0); let hj=0, pj=0;
    for(const c of me.hand){ if(c.j) hj++; else hcnt[c.r]++; }
    if(G.played) for(const h of G.played) for(const id of h.cards){
      const m=id%54;
      if(m>=52) pj++; else pcnt[(m/4)|0]++;
    }
    for(let r=0;r<13;r++) f[p++]=hcnt[r]/8;
    f[p++]=hj/8;
    for(let r=0;r<13;r++) f[p++]=pcnt[r]/8;
    f[p++]=pj/8;
  }

  if(p!==S_DIM) throw new Error('state dim mismatch '+p+' vs '+S_DIM);
  return f;
}

/* 动作特征。cards=null 表示过牌。需要 G/seat 以计算拆炸代价（依赖手牌）。 */
function actionFeatures(G, seat, cards, play, out){
  const f=out||new Float32Array(A_DIM);
  let p=0;
  if(play){
    f[p+TYPE_IDX[play.type]]=1;
    p+=10;
    f[p++]=TSAI.playStrength(play)/50000;
    f[p++]=scoreOf(cards)/200;
    f[p++]=TSAI.breakPenalty(cards, G.seats[seat].hand)/12;
    f[p++]=wildsOf(cards)/4;
    f[p++]=TS.isBomb(play)?1:0;
    f[p++]=cards.length/12;
    const remain=Math.max(0, G.seats[seat].hand.length-cards.length);
    f[p++]=remain/28;                          // 出后剩余手数（炸能不能跑完）
    f[p++]=remain===0?1:0;                     // 是否出完跑掉
    const mb=G.lastPlay;
    f[p++]=mb ? Math.max(0, TSAI.playStrength(play)-TSAI.playStrength(mb))/50000 : 0; // 超出上手的代价（0=最小压法，大=浪费）
    f[p++]=G.played ? (TSAI.poolCanBeat(G, seat, play) ? 1 : 0) : 0; // 出了这手，对手能否压过（这手稳不稳）
    f[p++]=0; // 非过牌
  }else{
    for(let i=0;i<10;i++) f[p++]=0;
    f[p++]=0; f[p++]=0; f[p++]=0; f[p++]=0; f[p++]=0; f[p++]=0;
    f[p++]=0; f[p++]=0;                        // 出后剩余/是否跑完（过牌置 0）
    f[p++]=0;                                  // 超出上手代价（过牌置 0）
    f[p++]=0;                                  // 这手对手能否压过（过牌置 0）
    f[p++]=1; // 过牌
  }
  if(p!==A_DIM) throw new Error('action dim mismatch '+p+' vs '+A_DIM);
  return f;
}

module.exports={S_DIM,A_DIM,stateFeatures,actionFeatures,TYPES,TYPE_IDX};
