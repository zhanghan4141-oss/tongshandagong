/* =========================================================
 * NN vs 启发式(fair) 换边基准（晋级门槛判定）
 * 用法：node ml/nn-bench.js ml/ckpt/latest.bin [局数=400]
 * 口径：每局 NN 方 2 座 vs 启发式 2 座，奇偶局换边；
 *       Δ = NN 单席平均番差（正=NN 强）。门槛 ≥ +0.15 番/席。
 * ========================================================= */
'use strict';
const fs=require('fs');
const path=require('path');
const M=require('./model.js');
const SP=require('./selfplay.js');

const file=process.argv[2]||path.join(__dirname,'ckpt','latest.bin');
const N=parseInt(process.argv[3]||'400',10);
const K=32;

if(!fs.existsSync(file)){ console.error('找不到模型文件: '+file); process.exit(1); }
const model=M.deserialize(fs.readFileSync(file));
console.log(`模型: ${file}（参数量 ${M.nParams(model)}，结构 ${model.sizes.join('x')}）`);
console.log(`对局: ${N} 局换边（NN 2 席 vs 启发式 fair 2 席）…`);

const t0=Date.now();
let delta=0, nnWin=0, cnt=0, nnHard=0, hardCnt=0;
for(let g=0; g<N; g++){
  const nnSeats=(g%2===0)?[0,2]:[1,3];
  const r=SP.playMixedGame(model, nnSeats, K);
  if(!r||!r.ended){ console.error(`第 ${g} 局异常结束`); process.exit(1); }
  const s=r.settle;
  let d=0;
  for(const seat of nnSeats) d+=s.perSeat[seat];
  for(let seat=0;seat<4;seat++) if(!nnSeats.includes(seat)) d-=s.perSeat[seat];
  delta+=d/4;
  if(d>0) nnWin++;
  if(s.mode==='hard'){ hardCnt++; if(nnSeats.includes(s.hardSeat)) nnHard++; }
  cnt++;
}
const avg=delta/cnt;
console.log(`完成 ${cnt} 局，耗时 ${((Date.now()-t0)/1000).toFixed(0)}s（明独局 ${hardCnt}）`);
console.log(`Δ = ${avg>=0?'+':''}${avg.toFixed(3)} 番/席（NN 方）`);
console.log(`NN 方净胜局占比: ${(nnWin/cnt*100).toFixed(1)}%`);
if(avg>=0.15) console.log('>>> 达到晋级门槛（≥ +0.15 番/席）<<<');
else if(avg>=0.05) console.log('接近门槛，建议继续训练');
else console.log('未达门槛（< +0.05），继续训练');
