/* =========================================================
 * 通山打拱 · 搜索蒸馏（search distillation）
 * 老师 = MC 前瞻（js/mc.js 的 mcValues，已证明比 fair/god 两个启发式强）。
 * 学生 = 小型 MLP Q 网络（state+action → 每候选期望收益），用监督回归学 MC 的价值函数。
 *
 * 闭环（最小验证）：自对弈产生局面 → mcValues 标注每个候选的期望收益 →
 *   MSE 回归拟合 Q(s,a) → 测「学生 argmax 与老师 MC argmax 的一致率」。
 * 一致率高 → 快模型学出了 MC 的选牌；后续可当 rollout 让 MC 搜得更深。
 *
 * 用法：node ml/distill.js [--positions 4000 --mc-samples 8 --topk 8 --epochs 30 ...]
 * ========================================================= */
'use strict';
const fs=require('fs'), path=require('path');
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');
const FEAT=require('./features.js');
const M=require('./model.js');
const MC=require('../js/mc.js');

const S=FEAT.S_DIM, A=FEAT.A_DIM, F=S+A;

/* ---------- 参数 ---------- */
const args=process.argv.slice(2);
function arg(name,def){ const i=args.indexOf('--'+name); if(i<0) return def; const v=args[i+1]; return (v&&!v.startsWith('--'))?v:true; }
const POSITIONS=parseInt(arg('positions', 4000),10);
const MC_SAMPLES=parseInt(arg('mc-samples', 8),10);
const TOPK=parseInt(arg('topk', 8),10);
const HIDDEN=(arg('hidden','128,128')+'').split(',').map(Number);
const LR=parseFloat(arg('lr', 0.0003));
const BATCH=parseInt(arg('batch', 128),10);
const EPOCHS=parseInt(arg('epochs', 30),10);
const EPS=parseFloat(arg('eps', 0.15),10);        // 局面生成时的探索率（保证分布多样性）
const TEST_POS=parseInt(arg('test-pos', 400),10);
const CKPT_DIR=path.join(__dirname,'ckpt-distill');
const SIZES=[F,...HIDDEN,1];

const logStream=fs.createWriteStream(path.join(__dirname,'distill.log'),{flags:'a'});
function log(msg){ const line=`[${new Date().toISOString()}] ${msg}`; console.log(line); logStream.write(line+'\n'); }

function clampV(v){ if(Number.isNaN(v))v=0; if(v>8)v=8; else if(v<-8)v=-8; return v; }

/* ---------- 数据：X(n×F) + Y(n) ---------- */
const rows=[]; // Float32Array(F)
const targets=[];
function addRow(sFeat, aFeat, y){
  const x=new Float32Array(F); x.set(sFeat); x.set(aFeat,S);
  rows.push(x); targets.push(clampV(y));
}

/* 生成局面：ε-探索自对弈，每个决策点用 mcValues 标注所有候选的期望收益 */
function genPositions(count, label){
  let posCount=0, games=0;
  const t0=Date.now();
  while(posCount<count){
    const G=TS.newGame((Math.random()*0x7fffffff)|0);
    let guard=0, first=true;
    while(!G.ended && guard++<3000 && posCount<count){
      if(G.confirming){ if(first && G.mode==='2v2' && G.turn===G.landlord && G.rnd()<0.12) TS.declareHard(G,G.turn); TS.confirmAdvance(G,G.turn); continue; }
      const seat=G.turn;
      if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
      const mc=MC.mcValues(G,seat,{samples:MC_SAMPLES, topK:TOPK});
      if(mc && mc.list.length){
        if(label){
          const sFeat=FEAT.stateFeatures(G,seat);
          for(let ci=0;ci<mc.list.length;ci++){
            const aFeat=FEAT.actionFeatures(G,seat,mc.list[ci].cards,mc.list[ci].play);
            addRow(sFeat,aFeat,mc.values[ci]);
          }
          if(mc.hasPass){
            addRow(sFeat, FEAT.actionFeatures(G,seat,null,null), mc.passValue);
          }
          posCount++;
        }
        // 实际出牌（推进局面）：老师 argmax，或 ε-随机探索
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
    if(posCount%200===0 && posCount>0) log(`  生成 ${posCount}/${count} 局面（${((Date.now()-t0)/1000).toFixed(0)}s，${games} 局）`);
  }
}

/* ---------- 训练：MSE 回归 Q(s,a) ≈ MC 期望收益 ---------- */
function train(model, adam, X, Y, n){
  const idx=new Array(n); for(let i=0;i<n;i++) idx[i]=i;
  const bx=new Float32Array(BATCH*F), by=new Float32Array(BATCH);
  for(let ep=0;ep<EPOCHS;ep++){
    for(let i=n-1;i>0;i--){ const j=(Math.random()*(i+1))|0; const t=idx[i]; idx[i]=idx[j]; idx[j]=t; }
    let lossSum=0, nb=0;
    for(let s0=0;s0<n;s0+=BATCH){
      const b=Math.min(BATCH,n-s0);
      for(let k=0;k<b;k++){ const r=idx[s0+k]; bx.set(X[r],k*F); by[k]=Y[r]; }
      const loss=M.trainBatch(model,bx,by,b,adam,LR);
      lossSum+=loss*b; nb+=b;
    }
    if((ep+1)%5===0 || ep===0) log(`  epoch ${ep+1}/${EPOCHS}  MSE=${(lossSum/nb).toFixed(5)}`);
  }
}

/* ---------- 评估：一致率（学生 argmax vs 老师 MC argmax） ---------- */
function qOf(model, sFeat, aFeat, tmp){
  for(let i=0;i<S;i++) tmp[i]=sFeat[i];
  for(let i=0;i<A;i++) tmp[S+i]=aFeat[i];
  return M.forward1(model,tmp);
}
function evalAgreement(model, count){
  const tmp=new Float32Array(F);
  let agree=0, total=0, posCount=0, games=0;
  const t0=Date.now();
  while(posCount<count){
    const G=TS.newGame((Math.random()*0x7fffffff)|0);
    let guard=0, first=true;
    while(!G.ended && guard++<3000 && posCount<count){
      if(G.confirming){ if(first && G.mode==='2v2' && G.turn===G.landlord && G.rnd()<0.12) TS.declareHard(G,G.turn); TS.confirmAdvance(G,G.turn); continue; }
      const seat=G.turn;
      if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
      const mc=MC.mcValues(G,seat,{samples:MC_SAMPLES, topK:TOPK});
      if(mc && mc.list.length){
        const sFeat=FEAT.stateFeatures(G,seat);
        // 老师 argmax
        let tBest=0, tBv=-Infinity;
        for(let ci=0;ci<mc.list.length;ci++) if(mc.values[ci]>tBv){ tBv=mc.values[ci]; tBest=ci; }
        if(mc.hasPass && mc.passValue>tBv) tBest=-1; // -1 = 过牌
        // 学生 argmax（同一候选集）
        let sBest=0, sBv=-Infinity;
        for(let ci=0;ci<mc.list.length;ci++){
          const v=qOf(model,sFeat,FEAT.actionFeatures(G,seat,mc.list[ci].cards,mc.list[ci].play),tmp);
          if(v>sBv){ sBv=v; sBest=ci; }
        }
        if(mc.hasPass){ const v=qOf(model,sFeat,FEAT.actionFeatures(G,seat,null,null),tmp); if(v>sBv) sBest=-1; }
        if(sBest===tBest) agree++;
        total++; posCount++;
      }
      // 推进：直接按公平启发式（评估只关注「当前局面」的一致率，推进方式不影响）
      const ch=TSAI.aiChoose(G,seat,{level:'fair'});
      if(ch===null){ if(G.lastPlay)TS.handlePass(G,seat); else TS.advanceTurn(G); }
      else { const r=TS.doPlay(G,seat,ch.cards); if(!(r&&r.ok)){ if(G.lastPlay)TS.handlePass(G,seat); else TS.advanceTurn(G); } }
      first=false;
    }
    games++;
  }
  return { agree, total, rate: total?agree/total:0, secs:(Date.now()-t0)/1000 };
}

/* ---------- 主流程 ---------- */
function main(){
  log(`=== 搜索蒸馏启动：positions=${POSITIONS} mcSamples=${MC_SAMPLES} topK=${TOPK} hidden=${HIDDEN.join('x')} lr=${LR} epochs=${EPOCHS} eps=${EPS} ===`);
  const model=M.makeMLP(SIZES, 20261228);
  const adam={};
  log(`模型参数量：${M.nParams(model)}，输入维度 ${F}（状态 ${S} + 动作 ${A}）`);

  log(`[1/3] 生成 ${POSITIONS} 个带 MC 标签的局面…`);
  genPositions(POSITIONS, true);
  const n=rows.length;
  log(`  共 ${n} 条 (状态,候选,收益) 样本，平均每局面 ${(n/POSITIONS).toFixed(1)} 个候选`);
  const X=new Float32Array(n*F), Y=new Float32Array(n);
  for(let i=0;i<n;i++){ X.set(rows[i],i*F); Y[i]=targets[i]; }
  rows.length=0; targets.length=0;

  log(`[2/3] 训练 ${EPOCHS} 轮（监督回归拟合 MC 价值）…`);
  train(model, adam, X, Y, n);

  log(`[3/3] 评估：学生 vs 老师 MC 的选牌一致率（${TEST_POS} 局面）…`);
  const ev=evalAgreement(model, TEST_POS);
  log(`>>> 一致率 = ${(ev.rate*100).toFixed(1)}%（${ev.agree}/${ev.total}，耗时 ${ev.secs.toFixed(0)}s）`);

  if(!fs.existsSync(CKPT_DIR)) fs.mkdirSync(CKPT_DIR,{recursive:true});
  fs.writeFileSync(path.join(CKPT_DIR,'latest.bin'), M.serialize(model));
  fs.writeFileSync(path.join(CKPT_DIR,'latest.json'), JSON.stringify({hidden:HIDDEN, positions:POSITIONS, mcSamples:MC_SAMPLES, topK:TOPK, epochs:EPOCHS, lr:LR, agreement:+ev.rate.toFixed(4), n, ts:Date.now()},null,2));
  log(`检查点已保存到 ${CKPT_DIR}/latest.bin（一致率 ${(ev.rate*100).toFixed(1)}%）`);
  log('完成');
}

main();
