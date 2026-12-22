/* =========================================================
 * 通山打拱 · NN 特征编码（训练与服务器推理共用，严格一致）
 * 只含「公平档」合法信息：自己手牌 + 已出牌推得的未见池 + 公开信息。
 * 布局（S_DIM=119 / A_DIM=31）：
 *   状态：14 手牌计数 + 42 结构旗标(≥2/≥3/≥4) + 14 已出计数
 *         + 14 未见池计数 + 6 他家手数/出局 + 1 桌分 + 11 上手牌型
 *         + 3 上手值/番/张数 + 4 上手座位(相对) + 1 上手是队友
 *         + 6 角色(庄/对家/明鸡公开/明独局/明独者本人/场次)
 *         + 1 手数 + 1 出牌序
 *   动作：14 组成计数 + 11 牌型(10 种出法+过) + 6 值/番/张数/王数/是炸/是过
 * ========================================================= */
'use strict';
const TS=require('../js/engine.js');

const TYPES=['single','pair','triple','seqPair','airplane','fiftyK','bomb','rollcage','kingBomb','fiftyCage'];
const NR=TS.RANKS.length+1; // 13 点数 + 王

const S_DIM=118;
const A_DIM=31;

// buildDeck 的 id → 点数列（0..12 真牌，13 王）
function idCol(id){
  if(id>=108) return NR-1;          // 额外王
  const k=id%54;
  if(k>=52) return NR-1;            // 每副末两张王
  return Math.floor(k/4);
}
function handLen(s){ return (s&&s.handCount!=null)?s.handCount:(s?s.hand.length:0); }

function playSizeOf(p){
  switch(p.type){
    case 'single': return 1;
    case 'pair': return 2;
    case 'triple': return 3;
    case 'fiftyK': return 3;
    case 'seqPair': return p.len*2;
    case 'airplane': return p.len*3;
    case 'bomb': return p.size;
    case 'rollcage': return p.s*p.k;
    case 'kingBomb': return p.size;
    case 'fiftyCage': return p.size;
  }
  return 0;
}
function playVal(p){
  return p.val!=null?p.val:(p.top!=null?p.top:(p.rank!=null?p.rank:0));
}

function stateFeatures(G, seat, out){
  const f=out||new Float32Array(S_DIM);
  let p=0;
  const me=G.seats[seat];
  const cnt=new Array(NR).fill(0);
  for(const c of me.hand) cnt[c.j?NR-1:c.r]++;
  for(let i=0;i<NR;i++) f[p++]=cnt[i]/8;
  for(let i=0;i<NR;i++) f[p++]=cnt[i]>=2?1:0;
  for(let i=0;i<NR;i++) f[p++]=cnt[i]>=3?1:0;
  for(let i=0;i<NR;i++) f[p++]=cnt[i]>=4?1:0;
  const pc=new Array(NR).fill(0);
  if(G.played) for(const h of G.played) for(const id of h.cards) pc[idCol(id)]++;
  for(let i=0;i<NR;i++) f[p++]=pc[i]/8;
  const kings=(G.cfg&&G.cfg.kings)||8;
  for(let i=0;i<NR;i++){
    const full=i<NR-1?8:kings, den=i<NR-1?8:kings;
    f[p++]=(full-cnt[i]-pc[i])/den;
  }
  for(let k=1;k<=3;k++){
    const s2=G.seats[(seat+k)%4];
    f[p++]=handLen(s2)/28;
    f[p++]=s2.out?1:0;
  }
  f[p++]=(G.trickPoints||0)/200;
  const mb=G.lastPlay;
  { const ti=mb?TYPES.indexOf(mb.type):-1;
    if(ti>=0) f[p+ti]=1; p+=10; }
  f[p++]=mb?0:1; // 无上手（领出）
  f[p++]=mb?(playVal(mb)/12):0;
  f[p++]=mb?((mb.fan||0)/32):0;
  f[p++]=mb?(playSizeOf(mb)/12):0;
  if(G.lastSeat>=0) f[p+((G.lastSeat-seat+4)%4)]=1;
  p+=4;
  const team=TS.teamOf(G,seat);
  f[p++]=(G.lastSeat>=0&&G.lastSeat!==seat&&team.includes(G.lastSeat))?1:0;
  f[p++]=G.landlord===seat?1:0;
  f[p++]=G.partner===seat?1:0;
  f[p++]=G.revealed?1:0;
  f[p++]=G.mode==='hard'?1:0;
  f[p++]=G.hardSeat===seat?1:0;
  f[p++]=(G.roundNo||1)/10;
  f[p++]=me.hand.length/28;
  f[p++]=(G.playNo||0)/200;
  if(p!==S_DIM) throw new Error('state dim mismatch '+p+' vs '+S_DIM);
  return f;
}

/* cards+play 出牌特征；pass=true 记过牌 */
function actionFeatures(cards, play, out){
  const f=out||new Float32Array(A_DIM);
  let p=0;
  let j=0;
  if(play){
    const cc=new Array(NR).fill(0);
    for(const c of cards){ if(c.j){ j++; cc[NR-1]++; } else cc[c.r]++; }
    for(let i=0;i<NR;i++) f[p++]=cc[i]/4;
    const ti=TYPES.indexOf(play.type);
    if(ti<0) throw new Error('unknown play type '+play.type);
    f[p+ti]=1; p+=10;
    f[p++]=0;
  }else{
    for(let i=0;i<NR;i++) f[p++]=0;
    p+=10;
    f[p++]=1;
  }
  f[p++]=play?(playVal(play)/12):0;
  f[p++]=play?((play.fan||0)/32):0;
  f[p++]=play?(playSizeOf(play)/12):0;
  f[p++]=j/4;
  f[p++]=(play&&TS.isBomb(play))?1:0;
  f[p++]=play?0:1;
  if(p!==A_DIM) throw new Error('action dim mismatch '+p+' vs '+A_DIM);
  return f;
}

module.exports={S_DIM,A_DIM,stateFeatures,actionFeatures,idCol,playSizeOf,playVal,TYPES,NR};
