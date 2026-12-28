/* =========================================================
 * 牌局复盘分析：diff「真人 vs AI 反事实」定位傻点
 * 读 data/plays.jsonl（playlog），对每条真人决策（h=1 且带 alt）比较：
 *   真人实际出的 a  vs  服务端 AI 在同一局面会出的 alt（反事实）
 * 分类：真人过·AI压 / 真人压·AI过 / 都出但不同牌 / 一致
 * 输出：汇总占比 + 每类抽几条示例（手牌、上手、真人出法、AI 出法）
 * 用法：node ml/analyze-plays.js [data/plays.jsonl]
 * ========================================================= */
'use strict';
const fs=require('fs'), path=require('path');
const TS=require('../js/engine.js');

const LOG=process.argv[2] || path.join(__dirname,'..','data','plays.jsonl');
if(!fs.existsSync(LOG)){ console.log('无日志：'+LOG+'（等有真实对局后再跑）'); process.exit(0); }

const lines=fs.readFileSync(LOG,'utf8').split('\n').filter(Boolean)
  .map(l=>{ try{ return JSON.parse(l); }catch(e){ return null; } }).filter(Boolean);

// 卡名：hand 存 [r,s,j]，王 r=-1
function cname(c){ const [r,s,j]=c; if(j) return '王'; return TS.RANKS[r]+TS.SUIT_CH[s]; }
function cardsName(ids){ return (ids||[]).map(id=>{ const m=id%54; return m>=52?'王':TS.RANKS[(m/4)|0]+TS.SUIT_CH[m%4]; }).join(''); }
function actName(a){ return (a&&a.p)?'过':cardsName(a.cards); }

const cat={
  passVsPlay:{n:0, label:'真人过·AI压（可能太保守/该接不接）', ex:[]},
  playVsPass:{n:0, label:'真人压·AI过（可能太激进/乱压）', ex:[]},
  diffCards:{n:0, label:'都出但不同牌（选牌分歧）', ex:[]},
  same:{n:0, label:'一致', ex:[]},
};
let humanTotal=0, humanWithAlt=0;

function push(c, r, name){ if(c.ex.length<3) c.ex.push({hand:r.hand.map(cname).join(''), lp:r.lp?JSON.stringify(r.lp):'领出', human:actName(r.a), ai:actName(r.alt), tp:r.tp}); c.n++; }

for(const r of lines){
  if(r.e) continue;
  if(r.h!==1) continue;
  humanTotal++;
  if(r.alt===undefined) continue;
  humanWithAlt++;
  const hp=!!(r.a&&r.a.p), ap=!!(r.alt&&r.alt.p);
  if(hp && !ap) push(cat.passVsPlay, r);
  else if(!hp && ap) push(cat.playVsPass, r);
  else if(!hp && !ap){
    const ha=(r.a.cards||[]).slice().sort((x,y)=>x-y).join(',');
    const aa=(r.alt.cards||[]).slice().sort((x,y)=>x-y).join(',');
    if(ha===aa) cat.same.n++; else push(cat.diffCards, r);
  } else cat.same.n++;
}

console.log(`真人决策 ${humanTotal} 条（含反事实 ${humanWithAlt} 条）\n`);
for(const k of ['passVsPlay','playVsPass','diffCards','same']){
  const c=cat[k];
  const pct=humanWithAlt? (100*c.n/humanWithAlt).toFixed(1)+'%' : '0%';
  console.log(`【${c.label}】${c.n} 条（${pct}）`);
  for(const e of c.ex){
    console.log(`  手牌:${e.hand} | 上手:${e.lp} | 圈分:${e.tp}`);
    console.log(`    真人 ${e.human}  ←→  AI ${e.ai}`);
  }
}
console.log(`\n提示：diff 例子里「真人更对」的那类，就是 AI 的傻点；结合结算行(win/fen)可进一步按输赢过滤。`);
