/* =========================================================
 * 训练主程序（actor-learner）
 * 用法：
 *   node ml/train.js                          # 默认过夜：BC 3万局 → DMC 300万局
 *   node ml/train.js --workers 12 --bc-games 30000 --dmc-games 3000000
 *   node ml/train.js --resume                 # 从 ml/ckpt/latest 续训（跳过已完成阶段）
 *   node ml/train.js --hidden 64 --lr 0.001 --buffer 600000
 * Ctrl-C 安全：自动存检查点退出。
 * 日志：控制台 + ml/train.log
 * ========================================================= */
'use strict';
const {Worker}=require('worker_threads');
const os=require('os'), fs=require('fs'), path=require('path');
const M=require('./model.js');
const SP=require('./selfplay.js');
const FEAT=require('./features.js');

/* ---------- 参数 ---------- */
const args=process.argv.slice(2);
function arg(name, def){
  const i=args.indexOf('--'+name);
  if(i<0) return def;
  const v=args[i+1];
  return (v&&!v.startsWith('--'))?v:true;
}
const WORKERS=Math.max(2, parseInt(arg('workers', String(Math.max(4, os.cpus().length-4))),10)||12);
const BC_GAMES=parseInt(arg('bc-games', 30000),10);
const DMC_GAMES=parseInt(arg('dmc-games', 3000000),10);
const HIDDEN=(arg('hidden','64')+'').split(',').map(x=>parseInt(x,10));
const LR=parseFloat(arg('lr', 0.001));
const BATCH=parseInt(arg('batch', 256),10);
const K=parseInt(arg('k', 32),10);
const EPS=parseFloat(arg('eps', 0.02));
const BC_RATIO=parseFloat(arg('bc-ratio', 0.15)); // DMC 阶段持续混入 BC 教学的比例（防先验被洗掉）
const FOLLOW_ONLY=!!arg('follow-only', false);   // 跟牌专用：跳过 BC，直接 DMC 学跟牌（领出用启发式）
const BUF_MAX=parseInt(arg('buffer', 2000000),10);
const EVAL_MIN=parseFloat(arg('eval-min', 30));   // 评估间隔（分钟）
const CKPT_MIN=parseFloat(arg('ckpt-min', 20));   // 检查点间隔（分钟）
const RESUME=!!arg('resume', false);
const BC_EPOCHS=parseFloat(arg('bc-epochs', 2));   // BC 数据至少过的轮数
const CKPT_DIR=path.join(__dirname,'ckpt');
const LOG_FILE=path.join(__dirname,'train.log');

const SIZES=[FEAT.S_DIM+FEAT.A_DIM, ...HIDDEN, 1];
const F=FEAT.S_DIM+FEAT.A_DIM;

/* ---------- 日志 ---------- */
const logStream=fs.createWriteStream(LOG_FILE,{flags:'a'});
function log(msg){
  const line=`[${new Date().toISOString()}] ${msg}`;
  console.log(line);
  logStream.write(line+'\n');
}

/* ---------- 回放池（按局分块，环形淘汰） ---------- */
const blocks=[];
let totalSamples=0;
function pushGame(feat, rew, n){
  blocks.push({f:new Float32Array(feat), r:new Float32Array(rew), n});
  totalSamples+=n;
  while(totalSamples>BUF_MAX && blocks.length>1){ totalSamples-=blocks[0].n; blocks.shift(); }
}
const bx=new Float32Array(BATCH*F), by=new Float32Array(BATCH);
function sampleBatch(){
  for(let b=0;b<BATCH;b++){
    let idx=(Math.random()*totalSamples)|0, bi=0;
    while(bi<blocks.length-1 && idx>=blocks[bi].n){ idx-=blocks[bi].n; bi++; }
    const blk=blocks[bi];
    const off=idx*F, ro=b*F;
    for(let i=0;i<F;i++) bx[ro+i]=blk.f[off+i];
    by[b]=blk.r[idx];
  }
}

/* ---------- 模型 / Adam ---------- */
let model=null, adam={};
function saveCkpt(tag){
  try{
    if(!fs.existsSync(CKPT_DIR)) fs.mkdirSync(CKPT_DIR,{recursive:true});
    const buf=M.serialize(model);
    fs.writeFileSync(path.join(CKPT_DIR,'latest.bin'), buf);
    fs.writeFileSync(path.join(CKPT_DIR,`step-${tag}.bin`), buf);
    fs.writeFileSync(path.join(CKPT_DIR,'latest-adam.bin'), M.serializeAdam(adam));
    const meta={tag, phase, games, samples, steps, hidden:HIDDEN, evalHistory, ts:Date.now()};
    fs.writeFileSync(path.join(CKPT_DIR,'latest.json'), JSON.stringify(meta,null,2));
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
  return meta;
}

/* ---------- 状态 ---------- */
let phase='init', games=0, samples=0, steps=0, lossEMA=null;
let evalHistory=[];
let bestEval=-Infinity;
let evalDownCount=0; // 连续显著退化次数（策略塌缩早停用）
let lastEvalT=Date.now(), lastCkptT=Date.now();
let dmcStartGames=0, dmcStartT=Date.now(), dmcReady=false;
let bcModelBuf=null; // BC 完成时的权重快照（对比用）

/* ---------- worker 管理 ---------- */
const workers=[];
function broadcastWeights(){
  if(!model || phase!=='dmc') return;
  for(const w of workers){
    if(!w.alive) continue;
    // 每个 worker 独立拷贝 ArrayBuffer 并 transfer（同一 buffer 不能 transfer 两次）
    const src=M.serialize(model);
    const ab=new ArrayBuffer(src.byteLength);
    new Uint8Array(ab).set(src);
    w.ref.postMessage({t:'w', buf:Buffer.from(ab)}, [ab]);
  }
}
function spawnWorkers(mode){
  for(let i=0;i<WORKERS;i++){
    const w={alive:true, ref:new Worker(path.join(__dirname,'train-worker.js'), {
      workerData:{mode, K, eps:EPS, bcRatio:BC_RATIO, weights:(mode==='dmc'&&model)?M.serialize(model):null}
    })};
    w.ref.on('message', msg=>{
      if(msg.t==='g'){
        pushGame(msg.feat, msg.rew, msg.n);
        games+=1; samples+=msg.n;
        if(phase==='bc' && games>=BC_GAMES) finishBC();
        if(phase==='dmc' && dmcReady && games-dmcStartGames>=DMC_GAMES) finishDMC();
      }else if(msg.t==='err'){
        log(`worker 异常退出: ${msg.msg.split('\n')[0]}`);
        w.alive=false;
        if(!stopping && phase!=='done'){
          log('重启 worker…');
          respawnOne(mode);
        }
      }else if(msg.t==='bye'){ w.alive=false; }
    });
    w.ref.on('error', e=>{ w.alive=false; log('worker error: '+e.message); });
    workers.push(w);
  }
  log(`已启动 ${WORKERS} 个 ${mode} worker`);
}
function respawnOne(mode){
  const w={alive:true, ref:new Worker(path.join(__dirname,'train-worker.js'), {
    workerData:{mode, K, eps:EPS, bcRatio:BC_RATIO, weights:(mode==='dmc'&&model)?M.serialize(model):null}
  })};
  // 复用同样的消息处理（简化：只处理数据与错误）
  w.ref.on('message', msg=>{
    if(msg.t==='g'){ pushGame(msg.feat,msg.rew,msg.n); games+=1; samples+=msg.n;
      if(phase==='bc'&&games>=BC_GAMES) finishBC();
      if(phase==='dmc'&&dmcReady&&games-dmcStartGames>=DMC_GAMES) finishDMC();
    } else if(msg.t==='err'){ w.alive=false; }
  });
  w.ref.on('error', ()=>{ w.alive=false; });
  workers.push(w);
}
function stopWorkers(){
  for(const w of workers){ if(w.alive){ try{ w.ref.postMessage({t:'stop'}); }catch(e){} } }
}

/* ---------- 学习循环 ---------- */
function trainTick(){
  if(stopping||phase==='done') return;
  if(totalSamples>=BATCH){
    sampleBatch();
    const loss=M.trainBatch(model, bx, by, BATCH, adam, LR);
    if(Number.isNaN(loss)){ log('警告：loss NaN，回退到上个检查点'); restoreSafe(); return; }
    lossEMA=lossEMA==null?loss:(lossEMA*0.99+loss*0.01);
    steps++;
    if(steps%20===0) broadcastWeights();
    if(steps%50===0) log(`[${phase}] 局=${games} 样本=${samples} 步=${steps} loss=${lossEMA.toFixed(4)}`);
  }
  // 定时评估 / 检查点
  const now=Date.now();
  if(model && (phase==='dmc') && now-lastEvalT>EVAL_MIN*60000){ lastEvalT=now; runEval(); }
  if(model && now-lastCkptT>CKPT_MIN*60000){ lastCkptT=now; saveCkpt('auto'); }
  setTimeout(trainTick, 5);
}

/* NaN 回退：重新加载最近检查点并清空回放池（脏数据防御） */
function restoreSafe(){
  blocks.length=0; totalSamples=0;
  const meta=loadCkpt();
  if(!meta) model=M.makeMLP(SIZES, (Date.now()%1e9)|0);
  log('已回退到最近检查点并清空回放池');
}

/* ---------- 评估：NN 2 座 vs 启发式 2 座，换边 ---------- */
function runEval(){
  const N=80;
  let delta=0, nnWin=0, cnt=0;
  const t0=Date.now();
  for(let g=0; g<N; g++){
    const nnSeats=(g%2===0)?[0,2]:[1,3];
    const r = FOLLOW_ONLY ? SP.playFollowGame(model, nnSeats, K, 0) : SP.playMixedGame(model, nnSeats, K);
    if(!r||!r.ended) continue;
    const s=r.settle;
    let d=0;
    for(const seat of nnSeats) d+=s.perSeat[seat];
    for(const seat of [0,1,2,3]) if(!nnSeats.includes(seat)) d-=s.perSeat[seat];
    delta+=d/4; // 折到 NN 单席平均（perSeat 零和：d=4×单席值）
    if(d>0) nnWin++;
    cnt++;
  }
  if(cnt>0){
    const avg=delta/cnt;
    evalHistory.push({games, steps, avgPerSeat:+avg.toFixed(3), winRate:+(nnWin/cnt).toFixed(3)});
    log(`[评估] ${cnt} 局 NN vs 启发式(fair)：Δ=${avg.toFixed(3)} 番/席，胜率(净番>0)=${(nnWin/cnt*100).toFixed(1)}%，耗时${((Date.now()-t0)/1000).toFixed(0)}s`);
    if(avg>bestEval){
      bestEval=avg;
      evalDownCount=0;
      saveCkpt('best');
      log(`>>> 新最佳评估 ${avg.toFixed(3)} 番/席（局=${games} 步=${steps}）<<<`);
    }else if(bestEval>-Infinity && avg < bestEval - 0.08){
      evalDownCount++;
      log(`>>> 退化 ${evalDownCount}/2（最佳 ${bestEval.toFixed(3)} → 当前 ${avg.toFixed(3)}）<<<`);
      if(evalDownCount>=2 && FOLLOW_ONLY && phase==='dmc' && dmcReady){
        log(`>>> 策略塌缩早停，保留最佳 ${bestEval.toFixed(3)} 番/席（step-best.bin）<<<`);
        saveCkpt('final');
        phase='done';
        stopWorkers();
        setTimeout(()=>{ log('早停完成。'); process.exit(0); }, 1500);
      }
    }else{
      evalDownCount=0;
    }
    if(avg>0.15) log('>>> 已达晋级门槛 +0.15 番/席 <<<');
    saveCkpt('eval');
  }
}

/* ---------- 阶段控制 ---------- */
let stopping=false;
/* BC 完成条件：局数达标 且 学习器至少跑满 bc-epochs 轮（按 ~75 样本/局估） */
let bcStartSteps=0, bcTargetSteps=Infinity;
function finishBC(){
  if(phase!=='bc') return;
  if(games>=BC_GAMES && steps-bcStartSteps<bcTargetSteps) return; // 继续训练
  log(`BC 阶段完成：局=${games} 样本=${samples} 步=${steps}/${bcTargetSteps|0} loss=${lossEMA&&lossEMA.toFixed(4)}`);
  saveCkpt('bc');
  runEval();
  phase='dmc';
  dmcStartGames=games; dmcStartT=Date.now();
  blocks.length=0; totalSamples=0; // 换新策略数据，旧回放清空
  stopWorkers();
  setTimeout(()=>{ // 等 worker 收尾
    spawnWorkers('dmc');
    broadcastWeights();
    dmcStartGames=games; dmcReady=true; // 目标局数从 DMC worker 真正启动起算
    log(`DMC 阶段开始：目标 ${DMC_GAMES} 局（Ctrl-C 随时中断，自动存档）`);
  }, 1500);
}
function finishDMC(){
  if(phase!=='dmc'||!dmcReady) return;
  log(`DMC 目标局数达成：+${games-dmcStartGames} 局，样本=${samples}，步=${steps}`);
  saveCkpt('final');
  runEval();
  phase='done';
  stopWorkers();
  setTimeout(()=>{ log('训练完成。'); process.exit(0); }, 2000);
}

/* ---------- 启动 ---------- */
process.on('SIGINT', ()=>{
  if(stopping) process.exit(0);
  stopping=true;
  log('收到中断信号，保存检查点…');
  try{ if(model) saveCkpt('sigint'); }catch(e){}
  stopWorkers();
  setTimeout(()=>process.exit(0), 1500);
});
process.on('SIGTERM', ()=>process.exit(0));
// 后台训练自我降级：只吃空闲 CPU，用户工作程序需要时立即让路
// （Node 无 setPriority API，Windows 用 PowerShell 设置自身进程优先级）
try{
  if(process.platform==='win32'){
    const {exec}=require('child_process');
    exec(`powershell -NoProfile -Command "(Get-Process -Id ${process.pid}).PriorityClass='BelowNormal'"`,
      {windowsHide:true, timeout:15000}, ()=>{});
    log(`进程优先级 → BelowNormal（PID ${process.pid}，仅吃空闲 CPU）`);
  }
}catch(e){}

function main(){
  log(`=== 训练启动：workers=${WORKERS} hidden=${HIDDEN.join('x')} lr=${LR} batch=${BATCH} K=${K} eps=${EPS} buffer=${BUF_MAX} ===`);
  log(`参数：BC ${BC_GAMES} 局 ×${BC_EPOCHS} 轮 → DMC ${DMC_GAMES} 局；评估每 ${EVAL_MIN} 分钟`);
  let resumePhase=null;
  if(RESUME){
    const meta=loadCkpt();
    if(!meta){ log('未找到检查点，从头开始'); }
    else{
      games=meta.games||0; samples=meta.samples||0; steps=meta.steps||0;
      evalHistory=meta.evalHistory||[];
      resumePhase=meta.phase||null;
      log(`续训：从 ${meta.tag} 恢复（阶段=${resumePhase} 局=${games} 步=${steps}）`);
    }
  }
  if(!model) model=M.makeMLP(SIZES, 20261222);
  log(`模型参数量：${M.nParams(model)}，输入维度 ${F}`);

  // 已完成 BC（续训且阶段已是 dmc/done）则直接进 DMC
  if(RESUME && (resumePhase==='dmc'||resumePhase==='done')){
    phase='dmc';
    dmcStartGames=games; dmcStartT=Date.now(); dmcReady=true;
    spawnWorkers('dmc'); broadcastWeights();
    log('跳过 BC（已完成），直接 DMC 续训');
  }else if(FOLLOW_ONLY){
    // 跟牌专用：领出用启发式（不学），直接 DMC 学跟牌时机
    phase='dmc';
    dmcStartGames=0; dmcStartT=Date.now(); dmcReady=true;
    spawnWorkers('dmc'); broadcastWeights();
    log('跟牌专用训练：跳过 BC，直接 DMC 学跟牌（领出用启发式）');
  }else{
    phase='bc';
    bcStartSteps=steps;
    bcTargetSteps=Math.ceil(BC_GAMES*15*BC_EPOCHS/BATCH);
    spawnWorkers('bc');
    log(`BC 阶段开始：目标 ${BC_GAMES} 局启发式(fair)自对弈数据，至少训练 ${bcTargetSteps} 步（约 ${BC_EPOCHS} 轮）`);
  }
  trainTick();
}
main();
