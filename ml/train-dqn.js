/* =========================================================
 * 通山打拱 · DQN 自对弈强化学习（DouZero 路线）
 * 与旧 train.js 的 DMC 关键区别（修「策略塌缩」/高方差）：
 *   1) TD bootstrapping：Q(s,a) ← r + γ·max_a' Q_target(s',a')，而非整局 MC 回报
 *   2) 目标网络：冻结副本定期同步，稳定 TD 目标
 *   3) 回放池 + 均匀采样（去相关、离策略容忍）
 * 状态视角：单智能体 MDP——s' = 同一座位下一次决策的状态（对手动作折进环境），
 *   max_a' 只对本座自己的合法动作取，天然规避多人符号翻转。
 * 用法：node ml/train-dqn.js [--games N --lr 0.0003 --hidden 128,128 ...]
 * ========================================================= */
'use strict';
const fs=require('fs'), path=require('path');
const TS=require('../js/engine.js');
const TSAI=require('../js/ai.js');
const FEAT=require('./features.js');
const ACT=require('./actions.js');
const M=require('./model.js');

const S=FEAT.S_DIM, A=FEAT.A_DIM, F=S+A;

/* ---------- 参数 ---------- */
const args=process.argv.slice(2);
function arg(name, def){ const i=args.indexOf('--'+name); if(i<0) return def; const v=args[i+1]; return (v&&!v.startsWith('--'))?v:true; }
const GAMES=parseInt(arg('games', 3000000),10);
const BC_GAMES=parseInt(arg('bc-games', 20000),10);
const BC_EPOCHS=parseFloat(arg('bc-epochs', 3),10);
const HIDDEN=(arg('hidden','128,128')+'').split(',').map(x=>parseInt(x,10));
const LR=parseFloat(arg('lr', 0.0003));
const BATCH=parseInt(arg('batch', 128),10);
const K=parseInt(arg('k', 16),10);
const EPS_START=parseFloat(arg('eps', 0.1));
const EPS_MIN=parseFloat(arg('eps-min', 0.02));
const GAMMA=parseFloat(arg('gamma', 0.99));
const BUF_MAX=parseInt(arg('buffer', 1000000),10);
const TARGET_SYNC=parseInt(arg('target-sync', 2000),10);
const EVAL_MIN=parseFloat(arg('eval-min', 10),10);
const CKPT_MIN=parseFloat(arg('ckpt-min', 15),10);
const RESUME=!!arg('resume', false);
const CKPT_DIR=path.join(__dirname,'ckpt-dqn');
const LOG_FILE=path.join(__dirname,'train-dqn.log');
const SIZES=[F, ...HIDDEN, 1];

/* ---------- 日志 ---------- */
const logStream=fs.createWriteStream(LOG_FILE,{flags:'a'});
function log(msg){ const line=`[${new Date().toISOString()}] ${msg}`; console.log(line); logStream.write(line+'\n'); }

/* ---------- 模型 / 目标网络 ---------- */
let model=null, target=null, adam={};
function syncTarget(){ target=M.deserialize(M.serialize(model)); }
function saveCkpt(tag){
  try{
    if(!fs.existsSync(CKPT_DIR)) fs.mkdirSync(CKPT_DIR,{recursive:true});
    fs.writeFileSync(path.join(CKPT_DIR,'latest.bin'), M.serialize(model));
    fs.writeFileSync(path.join(CKPT_DIR,'latest-adam.bin'), M.serializeAdam(adam));
    fs.writeFileSync(path.join(CKPT_DIR,'latest.json'), JSON.stringify({tag, phase, games, samples, steps, hidden:HIDDEN, evalHistory, ts:Date.now()},null,2));
  }catch(e){ log('检查点保存失败: '+e.message); }
}
function loadCkpt(){
  const p=path.join(CKPT_DIR,'latest.bin');
  if(!fs.existsSync(p)) return null;
  model=M.deserialize(fs.readFileSync(p));
  const ap=path.join(CKPT_DIR,'latest-adam.bin');
  if(fs.existsSync(ap)){ try{ adam=M.deserializeAdam(model, fs.readFileSync(ap)); }catch(e){ adam={}; } }
  const mp=path.join(CKPT_DIR,'latest.json');
  let meta=null;
  if(fs.existsSync(mp)){ try{ meta=JSON.parse(fs.readFileSync(mp,'utf8')); }catch(e){} }
  syncTarget();
  return meta;
}

/* ---------- 状态 ---------- */
let games=0, samples=0, steps=0, lossEMA=null;
let evalHistory=[]; let bestEval=-Infinity;
let lastEvalT=Date.now(), lastCkptT=Date.now();
let stopping=false;
let phase='bc', bcStartSteps=0;

/* ---------- 回放池（环形） ---------- */
const buf=new Array(BUF_MAX);
let bufHead=0, bufLen=0;
function pushTrans(t){ buf[bufHead]=t; bufHead=(bufHead+1)%BUF_MAX; if(bufLen<BUF_MAX) bufLen++; }
function sampleOne(){ return buf[(Math.random()*bufLen)|0]; }

/* ---------- BC 缓冲（分块环形，标签 ±1） ---------- */
const bcBlocks=[];
let bcTotal=0;
function pushBC(feat, labels, n){
  bcBlocks.push({f:new Float32Array(feat), y:new Float32Array(labels), n});
  bcTotal+=n;
  while(bcTotal>BUF_MAX && bcBlocks.length>1){ bcTotal-=bcBlocks[0].n; bcBlocks.shift(); }
}
function sampleBCBatch(){
  for(let b=0;b<BATCH;b++){
    let idx=(Math.random()*bcTotal)|0, bi=0;
    while(bi<bcBlocks.length-1 && idx>=bcBlocks[bi].n){ idx-=bcBlocks[bi].n; bi++; }
    const blk=bcBlocks[bi];
    bx.set(blk.f.subarray(idx*F,(idx+1)*F), b*F);
    by[b]=blk.y[idx];
  }
}

/* ---------- 前向：Q(s,a)，concat 状态+动作 ---------- */
const _tmp=new Float32Array(F);
const _scratch=null; // 动态分配（训练主进程里 forward 用）
function qOf(m, sFeat, aFeat){
  for(let i=0;i<S;i++) _tmp[i]=sFeat[i];
  for(let i=0;i<A;i++) _tmp[S+i]=aFeat[i];
  return M.forward1(m, _tmp, _scratch);
}

/* ---------- 自对弈一局：产出转移 ---------- */
const _st=new Float32Array(S);
function confirmStep(G, first){
  if(first && G.mode==='2v2' && G.turn===G.landlord && G.rnd()<0.12){ if(TS.declareHard(G,G.turn)) return true; }
  TS.confirmAdvance(G, G.turn);
  return false;
}
function clampReward(v){ if(v>8)v=8; else if(v<-8)v=-8; if(Number.isNaN(v))v=0; return v/8; }

function playOneGame(eps){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  const pending={}; // seat -> {s:Float32Array(S), a:Float32Array(A)}
  const trans=[];
  let guard=0, first=true;
  while(!G.ended && guard++<3000){
    if(G.confirming){ confirmStep(G, first); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    // 当前状态（本座下一次决策状态）
    FEAT.stateFeatures(G, seat, _st);
    const acts=ACT.legalActions(G, seat, K);
    // 打包所有合法动作特征 + 算 Q（argmax 用，也供前序转移的 max-Q 目标复用）
    const packed=new Float32Array(acts.length*A);
    const vals=new Float32Array(acts.length);
    for(let k=0;k<acts.length;k++){
      const a=acts[k];
      if(a.pass) FEAT.actionFeatures(G, seat, null, null, packed.subarray(k*A,(k+1)*A));
      else FEAT.actionFeatures(G, seat, a.cards, a.play, packed.subarray(k*A,(k+1)*A));
      vals[k]=qOf(model, _st, packed.subarray(k*A,(k+1)*A));
    }
    // 结清本座上一次转移：s' = 当前状态，sActs = 当前合法动作
    if(pending[seat]){
      trans.push({s:pending[seat].s, a:pending[seat].a, r:0, sp:_st.slice(), sActs:packed, sActsN:acts.length, done:false});
    }
    // ε-greedy 选动作
    let pick;
    if(Math.random()<eps){ pick=(Math.random()*acts.length)|0; }
    else{ pick=0; for(let k=1;k<acts.length;k++) if(vals[k]>vals[pick]) pick=k; }
    // 记录新 pending
    pending[seat]={ s:_st.slice(), a:packed.slice(pick*A,(pick+1)*A) };
    // 执行
    const act=acts[pick];
    if(act.pass || !act.cards){ TS.handlePass(G, seat); }
    else { const r=TS.doPlay(G, seat, act.cards); if(!(r&&r.ok)){ if(G.lastPlay) TS.handlePass(G, seat); else TS.advanceTurn(G); } }
    first=false;
  }
  if(!G.ended) return null; // 异常局丢弃
  const settle=TS.settleRound(G);
  // 终局结清所有 pending（r=本座 perSeat）
  for(const seat in pending){
    trans.push({s:pending[seat].s, a:pending[seat].a, r:clampReward(settle.perSeat[seat]!==undefined?settle.perSeat[seat]:0), sp:null, sActs:null, sActsN:0, done:true});
  }
  return trans;
}

/* ---------- 行为克隆（BC 热启动）：抄公平启发式每一手 ---------- */
function packRow(G, seat, act, out){
  const f = out || new Float32Array(F);
  FEAT.stateFeatures(G, seat, f);
  if(act.pass || !act.cards) FEAT.actionFeatures(G, seat, null, null, f.subarray(S));
  else FEAT.actionFeatures(G, seat, act.cards, act.play, f.subarray(S));
  return f;
}
function sameAct(a, b){
  const pa=!!(a.pass||!a.cards), pb=!!(b.pass||!b.cards);
  if(pa||pb) return pa&&pb;
  if(a.cards.length!==b.cards.length) return false;
  const ids=new Set(a.cards.map(c=>c.id));
  return b.cards.every(c=>ids.has(c.id));
}
function bcGame(K){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  const rows=[], labels=[];
  let guard=0, first=true;
  while(!G.ended && guard++<3000){
    if(G.confirming){ confirmStep(G, first); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const aStar=TSAI.aiChoose(G, seat, {level:'fair'});
    if(aStar===null||aStar===undefined){
      if(G.lastPlay){
        // 启发式选择过牌：把「过牌」也作为正样本教（跟牌时「该不该压」是关键）
        rows.push(packRow(G, seat, {pass:true})); labels.push(1);
        const acts=ACT.legalActions(G, seat, K);
        let neg=0;
        for(let k=0;k<acts.length && neg<3;k++){
          const a=acts[k];
          if(a.pass || !a.cards) continue;
          rows.push(packRow(G, seat, a)); labels.push(-1); neg++;
        }
        TS.handlePass(G, seat);
      } else { TS.advanceTurn(G); }
      continue;
    }
    rows.push(packRow(G, seat, aStar)); labels.push(1);
    const acts=ACT.legalActions(G, seat, K);
    let neg=0;
    for(let k=0;k<acts.length && neg<3;k++){
      const a=acts[k];
      if(sameAct(a, aStar)) continue;
      rows.push(packRow(G, seat, a)); labels.push(-1); neg++;
    }
    const r=TS.doPlay(G, seat, aStar.cards);
    if(!(r&&r.ok)){ if(G.lastPlay) TS.handlePass(G, seat); else TS.advanceTurn(G); }
    first=false;
  }
  if(!G.ended) return null;
  const feat=new Float32Array(rows.length*F);
  const lab=new Float32Array(rows.length);
  for(let i=0;i<rows.length;i++){ feat.set(rows[i], i*F); lab[i]=labels[i]; }
  return {feat, n:rows.length, labels:lab};
}

/* ---------- 训练一步（TD 目标 + 反传） ---------- */
const bx=new Float32Array(BATCH*F), by=new Float32Array(BATCH);
const tSt=new Float32Array(S), tAf=new Float32Array(A);
function trainStep(){
  for(let b=0;b<BATCH;b++){
    const t=sampleOne();
    const off=b*F;
    bx.set(t.s, off); bx.set(t.a, off+S);
    if(t.done){ by[b]=t.r; continue; }
    // max_a' Q_target(s', a')
    let mx=-Infinity;
    const sp=t.sp, acts=t.sActs, n=t.sActsN;
    for(let k=0;k<n;k++){
      for(let i=0;i<S;i++) tSt[i]=sp[i];
      const af=acts.subarray(k*A,(k+1)*A);
      for(let i=0;i<A;i++) tAf[i]=af[i];
      const v=qOf(target, tSt, tAf);
      if(v>mx) mx=v;
    }
    by[b]=t.r + GAMMA*mx;
  }
  const loss=M.trainBatch(model, bx, by, BATCH, adam, LR);
  if(Number.isNaN(loss)) return null;
  steps++;
  if(steps%TARGET_SYNC===0) syncTarget();
  return loss;
}

/* ---------- 评估：模型 2 座 vs 启发式 2 座（换边） ---------- */
function evalChooseFactory(m){
  const st=new Float32Array(S), ax=new Float32Array(A);
  return function(G, seat){
    const acts=ACT.legalActions(G, seat, K);
    if(acts.length===1) return acts[0];
    FEAT.stateFeatures(G, seat, st);
    let best=-Infinity, pick=0;
    for(let k=0;k<acts.length;k++){
      const a=acts[k];
      if(a.pass) FEAT.actionFeatures(G, seat, null,null,ax);
      else FEAT.actionFeatures(G, seat, a.cards,a.play,ax);
      const v=qOf(m, st, ax);
      if(v>best){ best=v; pick=k; }
    }
    const a=acts[pick];
    return a.pass?null:a;
  };
}
function evalMixedGame(m, nnSeats){
  const G=TS.newGame((Math.random()*0x7fffffff)|0);
  const set=new Set(nnSeats);
  const chooser=evalChooseFactory(m);
  let guard=0, first=true;
  while(!G.ended && guard++<3000){
    if(G.confirming){ confirmStep(G, first); continue; }
    const seat=G.turn;
    if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
    const act = set.has(seat) ? chooser(G,seat) : TSAI.aiChoose(G,seat,{level:'fair'});
    if(act===null||act===undefined){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); }
    else { const r=TS.doPlay(G,seat,act.cards); if(!(r&&r.ok)){ if(G.lastPlay) TS.handlePass(G,seat); else TS.advanceTurn(G); } }
    first=false;
  }
  if(!G.ended) return null;
  return TS.settleRound(G);
}
function runEval(){
  const N=120;
  let delta=0, nnWin=0, cnt=0;
  const t0=Date.now();
  for(let g=0; g<N; g++){
    const nnSeats=(g%2===0)?[0,2]:[1,3];
    const s=evalMixedGame(model, nnSeats);
    if(!s) continue;
    let d=0;
    for(const seat of nnSeats) d+=s.perSeat[seat];
    for(const seat of [0,1,2,3]) if(!nnSeats.includes(seat)) d-=s.perSeat[seat];
    delta+=d/4;
    if(d>0) nnWin++;
    cnt++;
  }
  if(cnt>0){
    const avg=delta/cnt;
    evalHistory.push({games, steps, avgPerSeat:+avg.toFixed(3), winRate:+(nnWin/cnt).toFixed(3)});
    log(`[评估] ${cnt} 局 DQN vs 启发式(fair)：Δ=${avg.toFixed(3)} 番/席，胜率=${(nnWin/cnt*100).toFixed(1)}%，耗时${((Date.now()-t0)/1000).toFixed(0)}s`);
    if(avg>bestEval){ bestEval=avg; saveCkpt('best'); log(`>>> 新最佳 ${avg.toFixed(3)} 番/席 <<<`); }
    if(avg>0.15) log('>>> 已达晋级门槛 +0.15 番/席 <<<');
  }
}

/* ---------- 主循环 ---------- */
function tick(){
  if(stopping) return;
  const now=Date.now();
  if(phase==='bc'){
    // 生成 BC 样本（抄启发式）
    let genT=Date.now();
    for(let i=0;i<8 && Date.now()-genT<1500; i++){
      const r=bcGame(K);
      if(!r) continue;
      pushBC(r.feat, r.labels, r.n);
      games++; samples+=r.n;
    }
    // BC 训练
    if(bcTotal>=BATCH){
      for(let i=0;i<4;i++){
        sampleBCBatch();
        const loss=M.trainBatch(model, bx, by, BATCH, adam, LR);
        if(Number.isNaN(loss)){ log('BC loss NaN，重建模型'); model=M.makeMLP(SIZES,(Date.now()%1e9)|0); syncTarget(); adam={}; bcBlocks.length=0; bcTotal=0; return; }
        lossEMA=lossEMA==null?loss:(lossEMA*0.99+loss*0.01); steps++;
      }
      if(steps%100===0) log(`[bc] 局=${games} 样本=${samples} 步=${steps} loss=${lossEMA.toFixed(5)}`);
    }
    const bcTargetSteps=Math.ceil(BC_GAMES*60*BC_EPOCHS/BATCH);
    if(games>=BC_GAMES && steps-bcStartSteps>=bcTargetSteps){
      log(`BC 完成：局=${games} 步=${steps} loss=${lossEMA&&lossEMA.toFixed(5)}`);
      saveCkpt('bc');
      runEval();
      phase='dqn'; bcBlocks.length=0; bcTotal=0;
      log('进入 DQN 自对弈阶段');
    }
  } else {
    // DQN 自对弈 + TD 训练
    const eps=Math.max(EPS_MIN, EPS_START*(1 - steps/200000));
    let genT=Date.now();
    for(let i=0;i<8 && Date.now()-genT<1500; i++){
      const trans=playOneGame(eps);
      if(!trans) continue;
      for(const t of trans){ pushTrans(t); samples++; }
      games++;
    }
    if(bufLen>=BATCH){
      for(let i=0;i<4;i++){
        const loss=trainStep();
        if(loss===null){ log('loss NaN，回退到上个检查点'); restoreSafe(); return; }
        lossEMA=lossEMA==null?loss:(lossEMA*0.99+loss*0.01);
      }
      if(steps%100===0) log(`局=${games} 样本=${samples} 步=${steps} loss=${lossEMA.toFixed(5)} eps=${eps.toFixed(3)}`);
    }
  }
  if(now-lastEvalT>EVAL_MIN*60000){ lastEvalT=now; runEval(); }
  if(now-lastCkptT>CKPT_MIN*60000){ lastCkptT=now; saveCkpt('auto'); }
  setImmediate(tick);
}
function restoreSafe(){
  bufHead=0; bufLen=0;
  const meta=loadCkpt();
  if(!meta){ model=M.makeMLP(SIZES, (Date.now()%1e9)|0); syncTarget(); }
  log('已回退最近检查点并清空回放池');
}

/* ---------- 启动 ---------- */
process.on('SIGINT', ()=>{ stopping=true; log('保存检查点退出…'); saveCkpt('sigint'); setTimeout(()=>process.exit(0),1500); });
process.on('SIGTERM', ()=>process.exit(0));
try{
  if(process.platform==='win32'){
    const {exec}=require('child_process');
    exec(`powershell -NoProfile -Command "(Get-Process -Id ${process.pid}).PriorityClass='BelowNormal'"`,{windowsHide:true,timeout:15000},()=>{});
  }
}catch(e){}

function main(){
  log(`=== DQN 训练启动：hidden=${HIDDEN.join('x')} lr=${LR} batch=${BATCH} K=${K} eps=${EPS_START}→${EPS_MIN} γ=${GAMMA} buffer=${BUF_MAX} ===`);
  log(`阶段：BC 热启动 ${BC_GAMES} 局×${BC_EPOCHS} 轮 → DQN 自对弈 ${GAMES} 局`);
  if(RESUME){
    const meta=loadCkpt();
    if(!meta){ log('未找到检查点，从头开始'); }
    else{
      games=meta.games||0; samples=meta.samples||0; steps=meta.steps||0; evalHistory=meta.evalHistory||[];
      if(meta.phase==='dqn'){ phase='dqn'; log('续训：跳过 BC，直接 DQN（阶段=dqn）'); }
      log(`续训：局=${games} 步=${steps} 阶段=${phase}`);
    }
  }
  if(!model){ model=M.makeMLP(SIZES, 20261227); syncTarget(); }
  bcStartSteps=steps;
  log(`模型参数量：${M.nParams(model)}，输入维度 ${F}`);
  tick();
}
main();
